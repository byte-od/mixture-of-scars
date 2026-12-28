/*
 * native/src/ai/poc/v1/scar_qw4_metal_lru_v1.mm
 *
 * Wave 2C Isolated Legacy v1 Translation Unit (compiled strictly when SCAR_ENABLE_V1 == 1):
 *   - Multi-Pool Budgeted MoE S3-FIFO Wave-LRU Cache (Hit-Wave / Miss-Wave overlap via MTLSharedEvent)
 *   - Double-Buffered Async F_NOCACHE LayerMoESlab Prefetch Streaming + Tail-Pool Aliasing + Top-K Warm-Up
 *
 * Full-ZC (including Apex RAW_FP16 embed_host_pread over F_NOCACHE) lives cleanly in
 * native/src/ai/poc/metal/scar_qw4_metal.mm with 0 #if SCAR_ENABLE_V1 directives.
 */

#include "../metal/scar_qw4_metal_priv.h"
#if !SCAR_ENABLE_V1
#error "scar_qw4_metal_lru_v1.mm must only be compiled when SCAR_ENABLE_V1=1"
#endif
#include <dispatch/dispatch.h>
#include <sched.h>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <new>

static constexpr uint32_t kQw4LruEmpty               = 0xFFFFFFFFu;
static constexpr uint64_t kQw4MoeLruAutoMinPoolBytes = 512ULL << 20;

static inline uint32_t qw4_find_next_moe_layer(const ScarQw4MetalEngine* eng, uint32_t start_l) {
    for (uint32_t l = start_l; l < eng->info.num_layers; ++l) {
        if (eng->layers[(size_t)l].has_moe) return l;
    }
    return UINT32_MAX;
}

struct SCAR_MTL_INTERNAL Qw4MoeLruCache {
    uint32_t              num_experts     = 0u;
    uint32_t              pool_slots      = 0u;
    uint32_t              slots_per_pool  = 0u;
    uint32_t              num_pools       = 0u;
    uint64_t              slot_stride     = 0ULL;
    uint64_t              pool_bytes      = 0ULL;
    uint64_t              pool_buf_bytes[SCAR_METAL_MOE_MAX_POOLS] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t              cur_pin_epoch   = 0ULL;
    uint32_t              pinned_layer_idx = UINT32_MAX; /* Active Layer-First prefill soft-pin (prevents s_cap < E self-eviction!) */
    uint64_t              cache_hits      = 0ULL;
    uint64_t              cache_misses    = 0ULL;
    uint64_t              cache_evictions = 0ULL;

    /* Intrusive FIFO queues S (qid=1) and M (qid=2) */
    uint32_t              s_head          = kQw4LruEmpty;
    uint32_t              s_tail          = kQw4LruEmpty;
    uint32_t              s_len           = 0u;
    uint32_t              s_cap           = 0u;
    uint32_t              m_head          = kQw4LruEmpty;
    uint32_t              m_tail          = kQw4LruEmpty;
    uint32_t              m_len           = 0u;
    uint32_t              m_cap           = 0u;
    uint32_t              g_cap           = 0u;
    uint32_t              g_head          = 0u;
    uint32_t              aliased_reserved_count = 0u; /* Wave 2M-1: quarantined slots during active aliased Slab-Stream prefill */

    std::vector<uint32_t> free_stack;     /* Unoccupied slots */
    std::vector<uint32_t> expert_to_slot; /* [num_layers * num_experts] -> slot or kQw4LruEmpty */
    std::vector<uint32_t> slot_to_expert; /* [pool_slots] -> flat key or kQw4LruEmpty */
    std::vector<uint32_t> prev_slot;      /* intrusive DLL prev */
    std::vector<uint32_t> next_slot;      /* intrusive DLL next */
    std::vector<uint8_t>  slot_queue;     /* 0=free/detached, 1=S, 2=M, 3=aliased_quarantined */
    std::vector<uint8_t>  slot_freq;      /* saturating [0..3] */
    std::vector<uint64_t> slot_pin_epoch; /* cur_pin_epoch while pinned in current layer */
    std::vector<uint32_t> slot_gu_pad;    /* Wave 2L-1: [pool_slots] 4 KiB DMA head_pad (0 for slab warmup/split/fallback) */
    std::vector<uint32_t> ghost_ring;     /* [g_cap] metadata-only ghost FIFO */
    std::vector<uint32_t> ghost_pos;      /* [num_layers * num_experts] -> ring idx or kQw4LruEmpty */

    void clear() {
        num_experts = 0u; pool_slots = 0u; slots_per_pool = 0u; num_pools = 0u;
        slot_stride = 0ULL; pool_bytes = 0ULL; cur_pin_epoch = 0ULL; pinned_layer_idx = UINT32_MAX;
        for (uint32_t p = 0u; p < (uint32_t)SCAR_METAL_MOE_MAX_POOLS; ++p) pool_buf_bytes[p] = 0ULL;
        cache_hits = 0ULL; cache_misses = 0ULL; cache_evictions = 0ULL;
        s_head = kQw4LruEmpty; s_tail = kQw4LruEmpty; s_len = 0u; s_cap = 0u;
        m_head = kQw4LruEmpty; m_tail = kQw4LruEmpty; m_len = 0u; m_cap = 0u;
        g_cap = 0u; g_head = 0u; aliased_reserved_count = 0u;
        free_stack.clear(); expert_to_slot.clear(); slot_to_expert.clear();
        prev_slot.clear(); next_slot.clear(); slot_queue.clear();
        slot_freq.clear(); slot_pin_epoch.clear(); slot_gu_pad.clear();
        ghost_ring.clear(); ghost_pos.clear();
    }

    void slot_pool_and_off(uint32_t s, uint32_t* out_pool, uint64_t* out_off) const {
        const uint32_t pidx  = s / slots_per_pool;
        const uint32_t lslot = s % slots_per_pool;
        *out_pool = pidx;
        *out_off  = (uint64_t)lslot * slot_stride;
    }

    void push_back_q(uint32_t s, uint8_t qid) {
        uint32_t& qh = (qid == 1u) ? s_head : m_head;
        uint32_t& qt = (qid == 1u) ? s_tail : m_tail;
        uint32_t& ql = (qid == 1u) ? s_len  : m_len;
        prev_slot[s] = qt;
        next_slot[s] = kQw4LruEmpty;
        if (qt != kQw4LruEmpty) next_slot[qt] = s;
        else qh = s;
        qt = s;
        slot_queue[s] = qid;
        ql++;
    }

    uint32_t pop_front_q(uint8_t qid) {
        const uint32_t s = (qid == 1u) ? s_head : m_head;
        if (s == kQw4LruEmpty) return kQw4LruEmpty;
        unlink_from_q(s);
        return s;
    }

    void ghost_insert(uint32_t key) {
        if (g_cap == 0u || key >= ghost_pos.size()) return;
        if (ghost_pos[key] != kQw4LruEmpty) return;
        const uint32_t old = ghost_ring[g_head];
        if (old != kQw4LruEmpty && old < ghost_pos.size()) {
            ghost_pos[old] = kQw4LruEmpty;
        }
        ghost_ring[g_head] = key;
        ghost_pos[key]     = g_head;
        g_head = (g_head + 1u) % g_cap;
    }

    bool ghost_take(uint32_t key) {
        if (g_cap == 0u || key >= ghost_pos.size()) return false;
        const uint32_t pos = ghost_pos[key];
        if (pos == kQw4LruEmpty) return false;
        ghost_ring[pos] = kQw4LruEmpty;
        ghost_pos[key]  = kQw4LruEmpty;
        return true;
    }

    void detach_victim(uint32_t s, bool push_ghost) {
        const uint32_t old_key = slot_to_expert[s];
        if (old_key != kQw4LruEmpty) {
            if (old_key < expert_to_slot.size()) {
                expert_to_slot[old_key] = kQw4LruEmpty;
            }
            if (push_ghost) ghost_insert(old_key);
            cache_evictions++;
        }
        slot_to_expert[s] = kQw4LruEmpty;
        slot_queue[s]     = 0u;
        slot_freq[s]      = 0u;
        slot_gu_pad[s]    = 0u;
        prev_slot[s]      = kQw4LruEmpty;
        next_slot[s]      = kQw4LruEmpty;
    }

    void unlink_from_q(uint32_t s) {
        const uint8_t qid = slot_queue[s];
        if (qid != 1u && qid != 2u) return;
        uint32_t& qh = (qid == 1u) ? s_head : m_head;
        uint32_t& qt = (qid == 1u) ? s_tail : m_tail;
        uint32_t& ql = (qid == 1u) ? s_len  : m_len;
        const uint32_t p = prev_slot[s];
        const uint32_t n = next_slot[s];
        if (p != kQw4LruEmpty) next_slot[p] = n;
        else qh = n;
        if (n != kQw4LruEmpty) prev_slot[n] = p;
        else qt = p;
        prev_slot[s]  = kQw4LruEmpty;
        next_slot[s]  = kQw4LruEmpty;
        slot_queue[s] = 0u;
        if (ql > 0u) ql--;
    }

    void acquire_slab_alias_slots(const ScarQw4SlabAliasPlan& plan) {
        if (!plan.valid || aliased_reserved_count != 0u) return;
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t s0 = plan.slot_start[k];
            const uint32_t s1 = s0 + plan.slab_slots;
            for (uint32_t s = s0; s < s1 && s < pool_slots; ++s) {
                unlink_from_q(s);
                detach_victim(s, true);
                slot_queue[s] = 3u;
            }
        }
        size_t wr = 0u;
        for (size_t i = 0u; i < free_stack.size(); ++i) {
            const uint32_t s = free_stack[i];
            if (s < pool_slots && slot_queue[s] != 3u) {
                free_stack[wr++] = s;
            }
        }
        free_stack.resize(wr);
        aliased_reserved_count = 2u * plan.slab_slots;
    }

    void release_slab_alias_slots(const ScarQw4SlabAliasPlan& plan) {
        if (!plan.valid || aliased_reserved_count == 0u) return;
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t s0 = plan.slot_start[k];
            const uint32_t s1 = s0 + plan.slab_slots;
            for (uint32_t s = s0; s < s1 && s < pool_slots; ++s) {
                if (slot_queue[s] == 3u) {
                    slot_queue[s] = 0u;
                    free_stack.push_back(s);
                }
            }
        }
        aliased_reserved_count = 0u;
    }

    bool slot_is_protected(uint32_t s, bool respect_layer) const {
        if (slot_pin_epoch[s] == cur_pin_epoch) return true;
        if (respect_layer && pinned_layer_idx != UINT32_MAX && num_experts > 0u) {
            const uint32_t key = slot_to_expert[s];
            if (key != kQw4LruEmpty && (key / num_experts) == pinned_layer_idx) return true;
        }
        return false;
    }

    uint32_t evict_from_S_bounded(bool ignore_freq, bool respect_layer) {
        uint32_t steps = s_len;
        bool m_exhausted = false;
        while (steps-- > 0u && s_len > 0u) {
            const uint32_t s = pop_front_q(1u);
            if (slot_is_protected(s, respect_layer)) {
                push_back_q(s, 1u);
                continue;
            }
            if (!ignore_freq && slot_freq[s] > 0u) {
                if (m_cap > 0u) {
                    if (m_len < m_cap) {
                        slot_freq[s] = 0u;
                        push_back_q(s, 2u);
                        continue;
                    }
                    if (!m_exhausted) {
                        /* Canonical S3-FIFO steady-state promotion: evict 1 cold victim from M, promote hot s -> M! */
                        const uint32_t m_vic = evict_from_M_bounded(false, respect_layer);
                        if (m_vic != kQw4LruEmpty) {
                            slot_freq[s] = 0u;
                            push_back_q(s, 2u);
                            return m_vic;
                        }
                        m_exhausted = true;
                    }
                }
                slot_freq[s]--;
                push_back_q(s, 1u);
                continue;
            }
            detach_victim(s, true);
            return s;
        }
        return kQw4LruEmpty;
    }

    uint32_t evict_from_M_bounded(bool ignore_freq, bool respect_layer) {
        uint32_t max_steps = ignore_freq ? m_len : (4u * m_len);
        uint32_t pinned_streak = 0u;
        while (max_steps-- > 0u && m_len > 0u) {
            const uint32_t s = pop_front_q(2u);
            if (slot_is_protected(s, respect_layer)) {
                push_back_q(s, 2u);
                if (++pinned_streak >= m_len) break;
                continue;
            }
            pinned_streak = 0u;
            if (!ignore_freq && slot_freq[s] > 0u) {
                slot_freq[s]--;
                push_back_q(s, 2u);
                continue;
            }
            detach_victim(s, false);
            return s;
        }
        return kQw4LruEmpty;
    }

    uint32_t reserve_victim_from_queues(bool respect_layer) {
        if (s_cap > 0u && s_len >= s_cap) {
            const uint32_t s = evict_from_S_bounded(false, respect_layer);
            if (s != kQw4LruEmpty) return s;
        }
        if (m_len > 0u) {
            const uint32_t s = evict_from_M_bounded(false, respect_layer);
            if (s != kQw4LruEmpty) return s;
        }
        if (s_len > 0u) {
            const uint32_t s = evict_from_S_bounded(true, respect_layer);
            if (s != kQw4LruEmpty) return s;
        }
        if (m_len > 0u) {
            return evict_from_M_bounded(true, respect_layer);
        }
        return kQw4LruEmpty;
    }

    /* Bounded pin-safe victim reservation (evicts non-pinned layers first, falls back cleanly when pool_slots < E). */
    uint32_t reserve_victim_slot() {
        if (!free_stack.empty()) {
            const uint32_t s = free_stack.back();
            free_stack.pop_back();
            slot_to_expert[s] = kQw4LruEmpty;
            slot_queue[s]     = 0u;
            slot_freq[s]      = 0u;
            slot_gu_pad[s]    = 0u;
            prev_slot[s]      = kQw4LruEmpty;
            next_slot[s]      = kQw4LruEmpty;
            return s;
        }
        if (pinned_layer_idx != UINT32_MAX) {
            const uint32_t s = reserve_victim_from_queues(true);
            if (s != kQw4LruEmpty) return s;
        }
        return reserve_victim_from_queues(false);
    }
};

/* Plain-C miss job executed in parallel via dispatch_apply_f (ZERO ObjC/ARC calls in workers!). */
struct SCAR_MTL_INTERNAL Qw4MoeMissJob {
    int                  io_fd;
    size_t               file_len;
    uint8_t*             dst_base;      /* Wave 2L-1: 4 KiB-aligned slot base for direct DMA contiguous read */
    uint8_t*             dst_gu;        /* dst_base + gu_pad (64B-aligned gate_up payload) */
    uint8_t*             dst_dn;        /* dst_base + gu_pad + down_rel (64B-aligned down payload) */
    size_t               read_off;      /* Contiguous pread file offset (4 KiB-aligned when DMA active) */
    size_t               read_len;      /* Contiguous pread byte length (clamped to file_len - read_off) */
    size_t               gu_off;
    size_t               dn_off;
    uint32_t             gu_len;
    uint32_t             dn_len;
    uint32_t             gu_pad;        /* Saved to lru.slot_gu_pad[slot] on commit */
    bool                 is_contig;     /* Single-source contiguity flag shared by Phase A & Phase B */
    uint32_t             eid;
    uint32_t             key;
    uint32_t             slot;
    uint32_t             d_model;
    uint32_t             moe_inter;
    uint32_t             scratch_stride;
    uint32_t             tile_stride;
    int                  verify_crc;
    bool                 need_validate;
    /* Worker outputs (separate ints for race-free split-blob GCD; committed serially in Phase C) */
    int                  ok_gu;
    int                  ok_dn;
    ScarGpuMoeExpertSlot gu_slot;
    ScarGpuMoeExpertSlot dn_slot;
};

/* Plain-C split-blob read task for dispatch_apply_f (allows parallel gu & dn preads even when num_misses == 1!). */
struct SCAR_MTL_INTERNAL Qw4MoeReadTask {
    Qw4MoeMissJob* job;
    uint8_t        kind; /* 0 = contiguous (gu+dn), 1 = gu only, 2 = dn only */
};

/* Stage 2F-3: Plain-C per-expert validation output & async LayerMoESlab prefetch job (zero ObjC/ARC in GCD workers!). */
struct SCAR_MTL_INTERNAL Qw4SlabExpertValOut {
    uint8_t              ok;
    ScarGpuMoeExpertSlot gu_slot;
    ScarGpuMoeExpertSlot dn_slot;
};

struct SCAR_MTL_INTERNAL Qw4SlabPrefetchJob {
    int                                     io_fd;
    size_t                                  file_len;
    size_t                                  slab_off;
    uint32_t                                slab_len;
    uint8_t*                                dst_slab;
    const Qw4MtlLayer::Qw4MoeLruExpertMeta* experts;
    uint32_t                                num_experts;
    uint32_t                                d_model;
    uint32_t                                moe_inter;
    uint32_t                                scratch_stride;
    uint32_t                                tile_stride;
    int                                     verify_crc;
    bool                                    need_validate;
    Qw4SlabExpertValOut*                    val_out;
    std::atomic<int>*                       cancel_flag;
    int                                     ok;
};

/* Wave C/B2: Host grouped MoE plan stored on ScarQw4MetalEngine (zero 32 KiB stack frame at B_max = 128!). */
struct SCAR_MTL_INTERNAL Qw4MoeBatchPlan {
    struct Pair { uint32_t eid; uint32_t b; uint32_t k; };
    uint32_t num_uniq = 0u;
    uint32_t num_hits = 0u;
    Pair     pairs[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t uniq_eids[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t uniq_start[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t uniq_cnt[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t assign_tok[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t assign_dst[SCAR_QW4_MOE_MAX_ASSIGN];
};

struct SCAR_MTL_INTERNAL Qw4SharedEventWaiter {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t signaled_val = 0ULL;
    uint64_t failed_sig   = 0ULL;
};


/* Private Phase 9a-9c sizing scratch (owned strictly by v1 TU inside Qw4MtlLruState). */
struct SCAR_MTL_INTERNAL Qw4MtlLruSizing {
    uint32_t K_req             = 0u;
    uint32_t slots_per_pool    = 0u;
    uint32_t min_alias_keep    = 0u;
    uint64_t max_single_pool   = 0ULL;
    uint64_t max_total_slots64 = 0ULL;
    uint64_t max_slot_stride   = 0ULL;
    uint64_t max_slab_bytes    = 0ULL;
    size_t   min_pool_sz       = 0u;
    size_t   total_keys_sz     = 0u;
    size_t   moe_keys_sz       = 0u;
    size_t   slab_slots_sz     = 0u;
    size_t   warm_cnt_sz       = 0u;
    uint64_t slab_deduct_bytes = 0ULL;
};

struct SCAR_MTL_INTERNAL Qw4MtlLruState {
    Qw4MtlLruSizing                       sizing;
    Qw4MoeLruCache                        moe_lru;
    id<MTLBuffer>                         moe_lru_pool_bufs[SCAR_METAL_MOE_MAX_POOLS] = {nil, nil, nil, nil};
    id<MTLBuffer>                         d_moe_active_slots[2] = {nil, nil};
    id<MTLBuffer>                         d_iota_k              = nil;
    uint32_t                              moe_lru_max_wave      = 0u;
    std::vector<Qw4MoeMissJob>            moe_miss_jobs;
    std::vector<Qw4MoeReadTask>           moe_read_tasks;
    std::unique_ptr<Qw4MoeBatchPlan>      moe_batch_plan;
    size_t                                moe_slab_stream_cap     = 0u;
    id<MTLBuffer>                         moe_slab_stream_bufs[2] = {nil, nil};
    NSUInteger                            moe_slab_stream_off[2]  = {0u, 0u};
    ScarQw4SlabAliasPlan                  moe_slab_alias_plan     = {};
    id<MTLBuffer>                         d_moe_slab_slots[2]     = {nil, nil};
    id<MTLBuffer>                         d_moe_warm_cnt[2]       = {nil, nil};
    dispatch_queue_t                      moe_prefetch_queue      = nil;
    std::atomic<int>                      moe_prefetch_cancel{0};
    Qw4SlabPrefetchJob                    moe_prefetch_job        = {};
    std::vector<Qw4SlabExpertValOut>      moe_slab_val_tmp;
    id<MTLSharedEvent>                    moe_shared_ev           = nil;
    MTLSharedEventListener*               moe_ev_listener         = nil;
    dispatch_queue_t                      moe_ev_queue            = nil;
    uint64_t                              moe_ev_val              = 0ULL;
    std::shared_ptr<Qw4SharedEventWaiter> moe_ev_waiter;
};

namespace {

static bool qw4_lru_compute_pool_geom(
    const Qw4MtlLruOpenPolicy& pol,
    const Qw4MtlLruSizing& sz,
    uint64_t avail_bytes,
    uint32_t* out_slots,
    uint32_t* out_np
) {
    const uint64_t max_pool_total_bytes = sz.max_total_slots64 * sz.max_slot_stride;
    const uint64_t target = std::min<uint64_t>(
        std::max<uint64_t>(avail_bytes, (uint64_t)sz.min_pool_sz), max_pool_total_bytes);
    uint64_t slots64 = target / sz.max_slot_stride;
    if (slots64 > sz.max_total_slots64) slots64 = sz.max_total_slots64;
    if (slots64 > (uint64_t)sz.moe_keys_sz) slots64 = (uint64_t)sz.moe_keys_sz;
    if (pol.max_slots_rc == 1 && pol.max_slots_ov < slots64) slots64 = pol.max_slots_ov;
    if (slots64 < (uint64_t)sz.K_req || slots64 >= (uint64_t)kQw4LruEmpty) return false;
    const uint32_t ps = (uint32_t)slots64;
    const uint32_t np = (ps + sz.slots_per_pool - 1u) / sz.slots_per_pool;
    if (np == 0u || np > (uint32_t)SCAR_METAL_MOE_MAX_POOLS) return false;
    *out_slots = ps;
    *out_np    = np;
    return true;
}

static bool qw4_lru_can_alias_for_avail(
    const Qw4MtlLruOpenPolicy& pol,
    const Qw4MtlLruSizing& sz,
    uint64_t pool_avail_b
) {
    uint32_t ps = 0u, np = 0u;
    ScarQw4SlabAliasPlan probe = {};
    return qw4_lru_compute_pool_geom(pol, sz, pool_avail_b, &ps, &np) &&
           scar_qw4_plan_slab_alias(ps, sz.slots_per_pool, np,
                                    sz.max_slot_stride, sz.max_slab_bytes, sz.min_alias_keep, &probe) == 0;
}

static bool qw4_lru_init_slab_stream(
    ScarQw4MetalEngine* eng,
    const ScarQw4HeaderV1* h,
    id<MTLBuffer> sb0,
    NSUInteger off0,
    id<MTLBuffer> sb1,
    NSUInteger off1,
    size_t ss_sz,
    size_t wc_sz,
    uint64_t cap_b,
    const ScarQw4SlabAliasPlan* plan_opt
) {
    if (eng == nullptr || eng->lru == nullptr || sb0 == nil || sb1 == nil) return false;
    MTLResourceOptions shr = MTLResourceStorageModeShared;
    id<MTLBuffer> ss0 = [eng->device newBufferWithLength:(NSUInteger)ss_sz options:shr];
    id<MTLBuffer> ss1 = (ss0 != nil) ? [eng->device newBufferWithLength:(NSUInteger)ss_sz options:shr] : nil;
    id<MTLBuffer> wc0 = (ss1 != nil) ? [eng->device newBufferWithLength:(NSUInteger)wc_sz options:shr] : nil;
    id<MTLBuffer> wc1 = (wc0 != nil) ? [eng->device newBufferWithLength:(NSUInteger)wc_sz options:shr] : nil;
    dispatch_queue_t pq = (wc1 != nil) ? dispatch_queue_create("com.scar.qw4.moe.prefetch", DISPATCH_QUEUE_SERIAL) : nil;
    if (ss0 == nil || ss1 == nil || wc0 == nil || wc1 == nil || pq == nil) {
        ss0 = nil; ss1 = nil; wc0 = nil; wc1 = nil; pq = nil;
        return false;
    }
    eng->lru->moe_slab_stream_bufs[0] = sb0;
    eng->lru->moe_slab_stream_bufs[1] = sb1;
    eng->lru->moe_slab_stream_off[0]  = off0;
    eng->lru->moe_slab_stream_off[1]  = off1;
    eng->lru->d_moe_slab_slots[0]     = ss0;
    eng->lru->d_moe_slab_slots[1]     = ss1;
    eng->lru->d_moe_warm_cnt[0]       = wc0;
    eng->lru->d_moe_warm_cnt[1]       = wc1;
    eng->lru->moe_prefetch_queue      = pq;
    eng->lru->moe_slab_stream_cap     = (size_t)cap_b;
    eng->lru->moe_slab_val_tmp.resize((size_t)h->num_experts);
    if (plan_opt != nullptr) eng->lru->moe_slab_alias_plan = *plan_opt;
    else                     memset(&eng->lru->moe_slab_alias_plan, 0, sizeof(eng->lru->moe_slab_alias_plan));
    eng->moe_slab_stream_enabled = true;
    return true;
}

static void qw4_moe_read_task_one(Qw4MoeReadTask* t) {
    Qw4MoeMissJob* j = t->job;
    if (t->kind == 0u) {
        /* Fast path: 1 contiguous pread (4 KiB-aligned direct DMA into dst_base when enabled; dst_gu = dst_base + gu_pad). */
        if (scar_pread_exact_fd(j->io_fd, j->dst_base, j->read_len, (uint64_t)j->read_off, (uint64_t)j->file_len) != 0) return;
        if (j->need_validate) {
            uint32_t inter_chk = j->moe_inter;
            if (inter_chk == 0u) return;
            if (qw4_validate_and_build_routed_slot(
                    j->dst_gu, (size_t)j->gu_len, j->eid, 0u, j->d_model,
                    j->scratch_stride, j->tile_stride, j->verify_crc, &inter_chk, &j->gu_slot) != 0) {
                return;
            }
            if (qw4_validate_and_build_routed_slot(
                    j->dst_dn, (size_t)j->dn_len, j->eid, 1u, j->d_model,
                    j->scratch_stride, j->tile_stride, j->verify_crc, &inter_chk, &j->dn_slot) != 0) {
                return;
            }
        }
        j->ok_gu = 1;
        j->ok_dn = 1;
    } else if (t->kind == 1u) {
        if (scar_pread_exact_fd(j->io_fd, j->dst_gu, (size_t)j->gu_len, (uint64_t)j->gu_off, (uint64_t)j->file_len) != 0) return;
        if (j->need_validate) {
            uint32_t inter_chk = j->moe_inter;
            if (inter_chk == 0u) return;
            if (qw4_validate_and_build_routed_slot(
                    j->dst_gu, (size_t)j->gu_len, j->eid, 0u, j->d_model,
                    j->scratch_stride, j->tile_stride, j->verify_crc, &inter_chk, &j->gu_slot) != 0) {
                return;
            }
        }
        j->ok_gu = 1;
    } else if (t->kind == 2u) {
        if (scar_pread_exact_fd(j->io_fd, j->dst_dn, (size_t)j->dn_len, (uint64_t)j->dn_off, (uint64_t)j->file_len) != 0) return;
        if (j->need_validate) {
            uint32_t inter_chk = j->moe_inter;
            if (inter_chk == 0u) return;
            if (qw4_validate_and_build_routed_slot(
                    j->dst_dn, (size_t)j->dn_len, j->eid, 1u, j->d_model,
                    j->scratch_stride, j->tile_stride, j->verify_crc, &inter_chk, &j->dn_slot) != 0) {
                return;
            }
        }
        j->ok_dn = 1;
    }
}

static void qw4_moe_read_dispatch_fn(void* ctx, size_t idx) {
    Qw4MoeReadTask* tasks = static_cast<Qw4MoeReadTask*>(ctx);
    qw4_moe_read_task_one(&tasks[idx]);
}

/* Wave B2: Single-source MTLSharedEvent overlap helper shared by single-token decode & batched prefill.
 * Registers addCompletedHandler BEFORE commit, polls signaledValue with bounded Law-10 sched_yield() + ARM64 acquire fence,
 * falls back to notifyListener + cv.wait, and drains prev_done + hit_cmd cleanly. */
static int qw4_commit_and_wait_moe_shared_event(
    ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t batch_size,
    __strong id<MTLCommandBuffer>& cmd,
    __strong id<MTLCommandBuffer>& prev_done,
    __strong id<MTLCommandBuffer>& in_flight_cmd,
    __strong id<MTLCommandBuffer>& hit_cmd,
    bool* io_committed_any_cb,
    NSUInteger norm_in_off = 0u
) {
    if (eng == nullptr || cmd == nil || io_committed_any_cb == nullptr) return -1;
    if (ly.moe_has_shared != 0u && eng->lru->moe_shared_ev != nil &&
        eng->lru->moe_ev_listener != nil && eng->lru->moe_ev_waiter != nullptr) {
        if (eng->lru->moe_ev_val == UINT64_MAX) return -1;
        const uint64_t sig = ++eng->lru->moe_ev_val;
        [cmd encodeSignalEvent:eng->lru->moe_shared_ev value:sig];

        /* Encode shared expert body into the SAME CB -> runs on GPU while CPU resolves S3-FIFO misses! */
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) return -1;
        qw4_encode_moe_shared_body(eng, enc, ly, norm_in, batch_size, norm_in_off);
        [enc endEncoding];
        enc = nil;

        id<MTLSharedEvent> ev = eng->lru->moe_shared_ev;
        std::shared_ptr<Qw4SharedEventWaiter> waiter = eng->lru->moe_ev_waiter;
        /* Register error/completed-without-signal handler strictly BEFORE [cmd commit]! */
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status != MTLCommandBufferStatusCompleted || ev.signaledValue < sig) {
                std::lock_guard<std::mutex> lk(waiter->mu);
                if (sig > waiter->failed_sig) waiter->failed_sig = sig;
                waiter->cv.notify_all();
            }
        }];

        *io_committed_any_cb = true;
        [cmd commit];
        prev_done = in_flight_cmd;
        in_flight_cmd = cmd;
        cmd = nil;

        /* Brief Law-10 bounded spin-yield avoids GCD listener wakeup latency when router finishes quickly. */
        bool signaled = false;
        for (uint32_t sp = 0u; sp < 256u; ++sp) {
            if (ev.signaledValue >= sig) {
                std::atomic_thread_fence(std::memory_order_acquire);
                signaled = true;
                break;
            }
            const MTLCommandBufferStatus st = in_flight_cmd.status;
            if (st == MTLCommandBufferStatusError) return -1;
            if (st == MTLCommandBufferStatusCompleted) {
                if (ev.signaledValue >= sig) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    signaled = true;
                    break;
                }
                return -1;
            }
            sched_yield();
        }
        if (!signaled) {
            [ev notifyListener:eng->lru->moe_ev_listener atValue:sig block:^(id<MTLSharedEvent> sev, uint64_t val) {
                (void)sev;
                std::lock_guard<std::mutex> lk(waiter->mu);
                if (val > waiter->signaled_val) waiter->signaled_val = val;
                waiter->cv.notify_all();
            }];
            {
                std::unique_lock<std::mutex> lk(waiter->mu);
                waiter->cv.wait(lk, [&]() {
                    return ev.signaledValue >= sig || waiter->signaled_val >= sig || waiter->failed_sig >= sig;
                });
                if (waiter->failed_sig >= sig || ev.signaledValue < sig) return -1;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
        }
        /* Previous layer's overlapped CB & Hit-Wave ran strictly before this router signal -> instant status check */
        if (!qw4_drain_cb(prev_done)) return -1;
        if (!qw4_drain_cb(hit_cmd)) return -1;
        return 0;
    }

    *io_committed_any_cb = true;
    if (scar_metal_commit_and_wait_common(cmd, -1) != 0) return -1;
    cmd = nil;
    if (!qw4_drain_cb(hit_cmd)) return -1;
    if (!qw4_drain_cb(in_flight_cmd)) return -1;
    return 0;
}

/* Single-source 3-phase atomic pin-safe S3-FIFO-MoE loader for any unique expert set (1 <= num_uniq <= moe_lru_max_wave).
 * Shared by single-token qw4_moe_lru_partition_decode_layer (decode Hit/Miss waves) AND batched prefill sub-waves (zero duplication!).
 * Wave B1/B2: advance_pin_epoch=false preserves the in-flight Hit-Wave's slot pins during overlapped Miss-Wave 1 pread(). */
static int qw4_moe_lru_load_expert_set(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    Qw4MtlLayer& ly,
    const uint32_t* uniq_eids,
    uint32_t num_uniq,
    bool advance_pin_epoch,
    uint32_t stage_idx,
    uint32_t* out_max_tiles_gu,
    uint32_t* out_max_tiles_dn,
    uint32_t* out_max_scar_gu,
    uint32_t* out_max_scar_dn,
    bool* out_all_blk64_gu,
    bool* out_all_blk64_dn,
    bool* out_all_i4_sgm = nullptr
) {
    if (out_max_tiles_gu != nullptr) *out_max_tiles_gu = 1u;
    if (out_max_tiles_dn != nullptr) *out_max_tiles_dn = 1u;
    if (out_max_scar_gu  != nullptr) *out_max_scar_gu  = 0u;
    if (out_max_scar_dn  != nullptr) *out_max_scar_dn  = 0u;
    if (out_all_blk64_gu != nullptr) *out_all_blk64_gu = false;
    if (out_all_blk64_dn != nullptr) *out_all_blk64_dn = false;
    if (out_all_i4_sgm   != nullptr) *out_all_i4_sgm   = false;

    if (eng == nullptr || !eng->moe_lru_enabled || stage_idx >= 2u || eng->lru->d_moe_active_slots[stage_idx] == nil ||
        uniq_eids == nullptr || num_uniq == 0u || num_uniq > eng->lru->moe_lru_max_wave) {
        return -1;
    }
    const int io_fd = (eng->moe_io_fd >= 0) ? eng->moe_io_fd : eng->qw4_zc.fd;
    if (io_fd < 0) return -1;

    Qw4MoeLruCache& lru = eng->lru->moe_lru;
    if (num_uniq > lru.pool_slots || num_uniq > (uint32_t)eng->lru->moe_miss_jobs.size() ||
        eng->lru->moe_read_tasks.size() < 2u * (size_t)num_uniq ||
        lru.num_pools == 0u || lru.num_pools > (uint32_t)SCAR_METAL_MOE_MAX_POOLS ||
        lru.slots_per_pool == 0u || ly.moe_num_experts == 0u ||
        ly.moe_num_experts != lru.num_experts ||
        ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) {
        return -1;
    }

    ScarGpuMoeExpertSlot* act_slots = static_cast<ScarGpuMoeExpertSlot*>([eng->lru->d_moe_active_slots[stage_idx] contents]);
    uint8_t* pool_ptrs[SCAR_METAL_MOE_MAX_POOLS] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t p = 0u; p < lru.num_pools; ++p) {
        if (eng->lru->moe_lru_pool_bufs[p] == nil) return -1;
        pool_ptrs[p] = static_cast<uint8_t*>([eng->lru->moe_lru_pool_bufs[p] contents]);
        if (pool_ptrs[p] == nullptr) return -1;
    }
    if (act_slots == nullptr) return -1;

    /* Phase A: Fresh per-wave pin epoch (or keep Hit-Wave pin epoch when overlapping Miss-Wave 1!) */
    if (advance_pin_epoch || lru.cur_pin_epoch == 0ULL) {
        lru.cur_pin_epoch++;
        if (lru.cur_pin_epoch == 0ULL) {
            std::fill(lru.slot_pin_epoch.begin(), lru.slot_pin_epoch.end(), 0ULL);
            lru.cur_pin_epoch = 1ULL;
        }
    }

    for (uint32_t u = 0u; u < num_uniq; ++u) {
        const uint32_t eid = uniq_eids[u];
        if (eid >= ly.moe_num_experts) return -1;
        const uint64_t key64 = (uint64_t)layer_idx * (uint64_t)lru.num_experts + (uint64_t)eid;
        if (key64 >= (uint64_t)lru.expert_to_slot.size()) return -1;
        const uint32_t s = lru.expert_to_slot[(size_t)key64];
        if (s != kQw4LruEmpty) {
            if (s >= lru.pool_slots || !ly.moe_lru_experts[eid].validated) return -1;
            if (lru.slot_pin_epoch[s] != lru.cur_pin_epoch) {
                if (lru.slot_freq[s] < 3u) lru.slot_freq[s]++;
                lru.slot_pin_epoch[s] = lru.cur_pin_epoch;
                lru.cache_hits++;
            }
        }
    }

    Qw4MoeMissJob* jobs = eng->lru->moe_miss_jobs.data();
    uint32_t num_misses = 0u;
    const int vc = eng->cfg.verify_crc ? 1 : 0;

    for (uint32_t u = 0u; u < num_uniq; ++u) {
        const uint32_t eid = uniq_eids[u];
        const uint32_t key = (uint32_t)((uint64_t)layer_idx * (uint64_t)lru.num_experts + (uint64_t)eid);
        if (lru.expert_to_slot[key] != kQw4LruEmpty) continue;
        bool already_queued = false;
        for (uint32_t j = 0u; j < num_misses; ++j) {
            if (jobs[j].key == key) { already_queued = true; break; }
        }
        if (already_queued) continue;

        const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[eid];
        const uint64_t down_rel64 = SCAR_ALIGN64_U64((uint64_t)meta.gu_byte_len);
        if (meta.gu_byte_len == 0u || meta.dn_byte_len == 0u ||
            down_rel64 > lru.slot_stride ||
            (uint64_t)meta.dn_byte_len > lru.slot_stride - down_rel64 ||
            meta.gu_file_off > eng->qw4_zc.file_len ||
            (size_t)meta.gu_byte_len > eng->qw4_zc.file_len - meta.gu_file_off ||
            meta.dn_file_off > eng->qw4_zc.file_len ||
            (size_t)meta.dn_byte_len > eng->qw4_zc.file_len - meta.dn_file_off) {
            for (uint32_t r = 0u; r < num_misses; ++r) lru.free_stack.push_back(jobs[r].slot);
            return -1;
        }

        const uint32_t s = lru.reserve_victim_slot();
        if (s == kQw4LruEmpty || s >= lru.pool_slots) {
            for (uint32_t r = 0u; r < num_misses; ++r) lru.free_stack.push_back(jobs[r].slot);
            return -1;
        }
        uint32_t pidx = 0u;
        uint64_t local_off = 0ULL;
        lru.slot_pool_and_off(s, &pidx, &local_off);
        if (pidx >= lru.num_pools ||
            local_off > lru.pool_buf_bytes[pidx] ||
            lru.slot_stride > lru.pool_buf_bytes[pidx] - local_off ||
            local_off + down_rel64 > (uint64_t)UINT32_MAX) {
            lru.free_stack.push_back(s);
            for (uint32_t r = 0u; r < num_misses; ++r) lru.free_stack.push_back(jobs[r].slot);
            return -1;
        }
        lru.slot_pin_epoch[s] = lru.cur_pin_epoch;

        uint8_t* const dst_base = pool_ptrs[pidx] + (size_t)local_off;
        const bool is_contig = (meta.gu_file_off <= eng->qw4_zc.file_len &&
                                down_rel64 <= (uint64_t)(eng->qw4_zc.file_len - meta.gu_file_off) &&
                                meta.dn_file_off == meta.gu_file_off + (size_t)down_rel64 &&
                                (uint64_t)meta.dn_byte_len <= lru.slot_stride - down_rel64);
        uint32_t gu_pad = 0u;
        size_t   read_off = meta.gu_file_off;
        size_t   read_len = (size_t)(down_rel64 + (uint64_t)meta.dn_byte_len);
        if (is_contig && eng->moe_direct_io_active &&
            (((uintptr_t)dst_base & 4095u) == 0u) && ((meta.gu_file_off & 63u) == 0u)) {
            const uint32_t hp = (uint32_t)(meta.gu_file_off & 4095u);
            const size_t   a_off = meta.gu_file_off - (size_t)hp;
            uint64_t raw_need = (uint64_t)hp;
            uint64_t a_len64  = 0ULL;
            if (scar_checked_add_u64(&raw_need, down_rel64) == 0 &&
                scar_checked_add_u64(&raw_need, (uint64_t)meta.dn_byte_len) == 0 &&
                scar_checked_align_pow2_u64(raw_need, 4096ULL, &a_len64) == 0) {
                const uint64_t file_rem = (uint64_t)(eng->qw4_zc.file_len - a_off);
                if (a_len64 > file_rem) a_len64 = file_rem;
                uint64_t dn_end_off = local_off;
                if (a_len64 >= raw_need &&
                    a_len64 <= lru.slot_stride &&
                    a_len64 <= (lru.pool_buf_bytes[pidx] - local_off) &&
                    scar_checked_add_u64(&dn_end_off, (uint64_t)hp) == 0 &&
                    scar_checked_add_u64(&dn_end_off, down_rel64) == 0 &&
                    dn_end_off <= (uint64_t)UINT32_MAX) {
                    gu_pad   = hp;
                    read_off = a_off;
                    read_len = (size_t)a_len64;
                }
            }
        }
        Qw4MoeMissJob& jb = jobs[num_misses++];
        memset(&jb, 0, sizeof(jb));
        jb.io_fd          = io_fd;
        jb.file_len       = eng->qw4_zc.file_len;
        jb.dst_base       = dst_base;
        jb.dst_gu         = dst_base + (size_t)gu_pad;
        jb.dst_dn         = dst_base + (size_t)gu_pad + (size_t)down_rel64;
        jb.read_off       = read_off;
        jb.read_len       = read_len;
        jb.gu_off         = meta.gu_file_off;
        jb.dn_off         = meta.dn_file_off;
        jb.gu_len         = meta.gu_byte_len;
        jb.dn_len         = meta.dn_byte_len;
        jb.gu_pad         = gu_pad;
        jb.is_contig      = is_contig;
        jb.eid            = eid;
        jb.key            = key;
        jb.slot           = s;
        jb.d_model        = eng->info.d_model;
        jb.moe_inter      = ly.moe_inter;
        jb.scratch_stride = eng->moe_gemm_scratch_stride;
        jb.tile_stride    = eng->moe_gemm_tile_stride;
        jb.verify_crc     = vc;
        jb.need_validate  = !meta.validated;
    }

    /* Phase B: Split-blob parallel pread + lazy Law-1 validation (even M==1 non-contiguous runs gu & dn concurrently!). */
    Qw4MoeReadTask* tasks = eng->lru->moe_read_tasks.data();
    size_t num_tasks = 0u;
    for (uint32_t j = 0u; j < num_misses; ++j) {
        Qw4MoeMissJob& jb = jobs[j];
        if (jb.is_contig) {
            tasks[num_tasks++] = { &jb, 0u };
        } else {
            tasks[num_tasks++] = { &jb, 1u };
            tasks[num_tasks++] = { &jb, 2u };
        }
    }
    if (num_tasks == 1u) {
        qw4_moe_read_task_one(&tasks[0]);
    } else if (num_tasks > 1u) {
        /* Sort split/contiguous pread tasks monotonically by file offset (strict weak ordering; avoids ±276 MiB gu/dn bouncing). */
        std::sort(tasks, tasks + num_tasks, [](const Qw4MoeReadTask& a, const Qw4MoeReadTask& b) {
            const size_t oa = (a.kind == 2u) ? a.job->dn_off : a.job->gu_off;
            const size_t ob = (b.kind == 2u) ? b.job->dn_off : b.job->gu_off;
            if (oa != ob) return oa < ob;
            if (a.job->eid != b.job->eid) return a.job->eid < b.job->eid;
            return a.kind < b.kind;
        });
        dispatch_apply_f(num_tasks,
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         tasks, qw4_moe_read_dispatch_fn);
    }

    /* Phase C: Serial atomic commit / rollback preserving bijection across reset_state() */
    bool any_err = false;
    for (uint32_t j = 0u; j < num_misses; ++j) {
        const Qw4MoeMissJob& jb = jobs[j];
        bool job_ok = (jb.ok_gu != 0 && jb.ok_dn != 0);
        if (job_ok && jb.need_validate) {
            if (jb.gu_slot.gemv.rows != 2u * jb.dn_slot.gemv.cols) job_ok = false;
        }
        if (job_ok) {
            Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[jb.eid];
            if (jb.need_validate) {
                meta.gu_slot   = jb.gu_slot;
                meta.dn_slot   = jb.dn_slot;
                meta.validated = true;
                Qw4RoutedSlotCaps lcaps;
                lcaps.max_tiles_gu    = ly.moe_max_tiles_gu;
                lcaps.max_tiles_dn    = ly.moe_max_tiles_dn;
                lcaps.max_scar_gu     = ly.moe_max_scar_gu;
                lcaps.max_scar_dn     = ly.moe_max_scar_dn;
                lcaps.all_blk64_gu    = ly.moe_all_blk64_gu;
                lcaps.all_blk64_dn    = ly.moe_all_blk64_dn;
                lcaps.all_i4_sgm      = ly.moe_all_i4_sgm;
                lcaps.any_needs_x_col = ly.moe_any_needs_x_col;
                qw4_merge_routed_slot_caps(meta.gu_slot.gemv, 0u, eng->prep_tg_64, eng->prep_tg_256, &lcaps);
                qw4_merge_routed_slot_caps(meta.dn_slot.gemv, 1u, eng->prep_tg_64, eng->prep_tg_256, &lcaps);
                qw4_layer_apply_routed_caps(ly, lcaps);
            }
            lru.slot_to_expert[jb.slot] = jb.key;
            lru.expert_to_slot[jb.key]  = jb.slot;
            const bool was_ghost = lru.ghost_take(jb.key);
            /* Wave 2L-1: Ghost-confirmed recurring experts enter M with 1 second-chance clock credit (freq=1). */
            lru.slot_freq[jb.slot]      = was_ghost ? 1u : 0u;
            lru.slot_gu_pad[jb.slot]    = jb.gu_pad;
            const uint8_t dst_q = (was_ghost || lru.s_cap == 0u) ? 2u : 1u;
            lru.push_back_q(jb.slot, dst_q);
            lru.cache_misses++;
        } else {
            lru.slot_to_expert[jb.slot] = kQw4LruEmpty;
            lru.slot_queue[jb.slot]     = 0u;
            lru.slot_freq[jb.slot]      = 0u;
            lru.slot_gu_pad[jb.slot]    = 0u;
            lru.free_stack.push_back(jb.slot);
            any_err = true;
        }
    }
    if (any_err) return -1;

    /* Populate d_moe_active_slots[stage_idx][0..2*num_uniq-1] & compute tight per-wave max_tiles/max_scar/blk64/sgm */
    Qw4RoutedSlotCaps wcaps;
    for (uint32_t u = 0u; u < num_uniq; ++u) {
        const uint32_t eid = uniq_eids[u];
        const uint32_t key = (uint32_t)((uint64_t)layer_idx * (uint64_t)lru.num_experts + (uint64_t)eid);
        const uint32_t s = lru.expert_to_slot[key];
        if (s == kQw4LruEmpty || s >= lru.pool_slots) return -1;
        const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[eid];
        if (!meta.validated) return -1;
        uint32_t pidx = 0u;
        uint64_t local_off = 0ULL;
        lru.slot_pool_and_off(s, &pidx, &local_off);
        const uint64_t down_rel64 = SCAR_ALIGN64_U64((uint64_t)meta.gu_byte_len);
        uint64_t gu_off64 = local_off;
        uint64_t dn_off64 = 0ULL;
        if (pidx >= lru.num_pools ||
            scar_checked_add_u64(&gu_off64, (uint64_t)lru.slot_gu_pad[s]) != 0 ||
            (dn_off64 = gu_off64, scar_checked_add_u64(&dn_off64, down_rel64) != 0) ||
            gu_off64 > (uint64_t)UINT32_MAX || dn_off64 > (uint64_t)UINT32_MAX ||
            gu_off64 > lru.pool_buf_bytes[pidx] || (uint64_t)meta.gu_byte_len > lru.pool_buf_bytes[pidx] - gu_off64 ||
            dn_off64 > lru.pool_buf_bytes[pidx] || (uint64_t)meta.dn_byte_len > lru.pool_buf_bytes[pidx] - dn_off64) {
            return -1;
        }

        act_slots[u * 2u + 0u]                 = meta.gu_slot;
        act_slots[u * 2u + 0u].blob_rel_offset = (uint32_t)gu_off64;
        act_slots[u * 2u + 0u].pool_idx        = pidx;

        act_slots[u * 2u + 1u]                 = meta.dn_slot;
        act_slots[u * 2u + 1u].blob_rel_offset = (uint32_t)dn_off64;
        act_slots[u * 2u + 1u].pool_idx        = pidx;

        qw4_merge_routed_slot_caps(meta.gu_slot.gemv, 0u, eng->prep_tg_64, eng->prep_tg_256, &wcaps);
        qw4_merge_routed_slot_caps(meta.dn_slot.gemv, 1u, eng->prep_tg_64, eng->prep_tg_256, &wcaps);
    }
    if (out_max_tiles_gu != nullptr) *out_max_tiles_gu = wcaps.max_tiles_gu;
    if (out_max_tiles_dn != nullptr) *out_max_tiles_dn = wcaps.max_tiles_dn;
    if (out_max_scar_gu  != nullptr) *out_max_scar_gu  = wcaps.max_scar_gu;
    if (out_max_scar_dn  != nullptr) *out_max_scar_dn  = wcaps.max_scar_dn;
    if (out_all_blk64_gu != nullptr) *out_all_blk64_gu = wcaps.all_blk64_gu;
    if (out_all_blk64_dn != nullptr) *out_all_blk64_dn = wcaps.all_blk64_dn;
    if (out_all_i4_sgm   != nullptr) *out_all_i4_sgm   = wcaps.all_i4_sgm;
    return 0;
}

/* Wave B2: Single-token MoE LRU hit-first partitioner (packs cached hits [0..h_cnt-1] before misses [h_cnt..k_eff-1]).
 * Preserves exact original router order in d_moe_topk_w[0..k_eff-1] and emits perm[orig_k] -> wave_slot in out_perm
 * so k_qw4_elem_op mode 3 sums in 0.0-ULP cache-order-invariant router order! */
static int qw4_moe_lru_partition_decode_layer(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    const Qw4MtlLayer& ly,
    uint32_t K,
    uint32_t* out_eids,
    uint32_t* out_perm,
    uint32_t* out_k_eff,
    uint32_t* out_h_cnt
) {
    if (out_k_eff != nullptr) *out_k_eff = 0u;
    if (out_h_cnt != nullptr) *out_h_cnt = 0u;
    if (eng == nullptr || !eng->moe_lru_enabled || eng->d_moe_topk_ids == nil || eng->d_moe_topk_w == nil ||
        out_eids == nullptr || out_perm == nullptr || out_k_eff == nullptr || out_h_cnt == nullptr) {
        return -1;
    }
    if (K == 0u || K > (uint32_t)SCAR_MOE_MAX_TOPK || K > eng->lru->moe_lru.pool_slots) return -1;

    const uint32_t* topk_ids = static_cast<const uint32_t*>([eng->d_moe_topk_ids contents]);
    float* topk_w = static_cast<float*>([eng->d_moe_topk_w contents]);
    if (topk_ids == nullptr || topk_w == nullptr) return -1;

    const Qw4MoeLruCache& lru = eng->lru->moe_lru;
    const uint64_t layer_base = (uint64_t)layer_idx * (uint64_t)lru.num_experts;

    uint32_t hit_eids[SCAR_MOE_MAX_TOPK], miss_eids[SCAR_MOE_MAX_TOPK];
    uint32_t hit_orig[SCAR_MOE_MAX_TOPK], miss_orig[SCAR_MOE_MAX_TOPK];
    float    act_w[SCAR_MOE_MAX_TOPK];
    uint32_t k_eff = 0u, h_cnt = 0u, m_cnt = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t eid = topk_ids[k];
        if (eid >= ly.moe_num_experts) return -1;
        const float w = topk_w[k];
        if (scar_isfinite_f32(w) && w > 0.0f) {
            const uint64_t key = layer_base + (uint64_t)eid;
            if (key >= (uint64_t)lru.expert_to_slot.size()) return -1;
            const uint32_t orig_idx = k_eff;
            act_w[k_eff++] = w;
            if (lru.expert_to_slot[(size_t)key] != kQw4LruEmpty) {
                hit_eids[h_cnt] = eid;
                hit_orig[h_cnt] = orig_idx;
                h_cnt++;
            } else {
                miss_eids[m_cnt] = eid;
                miss_orig[m_cnt] = orig_idx;
                m_cnt++;
            }
        }
    }
    for (uint32_t i = 0u; i < k_eff; ++i) topk_w[i] = act_w[i];
    for (uint32_t i = k_eff; i < K; ++i)  topk_w[i] = 0.0f;
    for (uint32_t i = 0u; i < h_cnt; ++i) {
        out_eids[i]          = hit_eids[i];
        out_perm[hit_orig[i]] = i;
    }
    for (uint32_t i = 0u; i < m_cnt; ++i) {
        out_eids[h_cnt + i]          = miss_eids[i];
        out_perm[miss_orig[i]]       = h_cnt + i;
    }
    *out_k_eff = k_eff;
    *out_h_cnt = h_cnt;
    return 0;
}

static int qw4_moe_lru_build_batch_plan(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    const Qw4MtlLayer& ly,
    uint32_t B,
    uint32_t K,
    Qw4MoeBatchPlan* out_plan
) {
    if (eng == nullptr || out_plan == nullptr || eng->d_moe_topk_ids == nil || eng->d_moe_topk_w == nil) return -1;
    out_plan->num_uniq = 0u;
    out_plan->num_hits = 0u;
    if (B == 0u || B > SCAR_QW4_PREFILL_MAX_BATCH || K == 0u || K > (uint32_t)SCAR_MOE_MAX_TOPK) return -1;

    const uint32_t* topk_ids = static_cast<const uint32_t*>([eng->d_moe_topk_ids contents]);
    float* topk_w = static_cast<float*>([eng->d_moe_topk_w contents]);
    if (topk_ids == nullptr || topk_w == nullptr) return -1;

    Qw4MoeBatchPlan::Pair* pairs = out_plan->pairs;
    uint32_t n_act = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t eid = topk_ids[b * (uint32_t)SCAR_MOE_MAX_TOPK + k];
            if (eid >= ly.moe_num_experts) return -1;
            const float w = topk_w[b * (uint32_t)SCAR_MOE_MAX_TOPK + k];
            if (scar_isfinite_f32(w) && w > 0.0f) {
                pairs[n_act++] = { eid, b, k };
            } else {
                topk_w[b * (uint32_t)SCAR_MOE_MAX_TOPK + k] = 0.0f;
            }
        }
    }
    if (n_act == 0u) return 0;

    /* Sort by (is_miss, eid, b, k): already-cached hits packed into Wave 0 first! */
    const Qw4MoeLruCache& lru = eng->lru->moe_lru;
    const uint64_t layer_base = (uint64_t)layer_idx * (uint64_t)lru.num_experts;
    auto is_miss = [&](uint32_t eid) -> int {
        const uint64_t key = layer_base + (uint64_t)eid;
        return (key < (uint64_t)lru.expert_to_slot.size() && lru.expert_to_slot[(size_t)key] != kQw4LruEmpty) ? 0 : 1;
    };
    std::sort(pairs, pairs + n_act, [&](const Qw4MoeBatchPlan::Pair& a, const Qw4MoeBatchPlan::Pair& c) {
        int ma = is_miss(a.eid), mc = is_miss(c.eid);
        if (ma != mc) return ma < mc;
        if (a.eid != c.eid) return a.eid < c.eid;
        if (a.b != c.b) return a.b < c.b;
        return a.k < c.k;
    });

    uint32_t u = 0u;
    uint32_t n_hits = 0u;
    uint32_t pos = 0u;
    while (pos < n_act) {
        const uint32_t eid = pairs[pos].eid;
        if (is_miss(eid) == 0) n_hits++;
        const uint32_t st  = pos;
        while (pos < n_act && pairs[pos].eid == eid) {
            out_plan->assign_tok[pos] = pairs[pos].b;
            out_plan->assign_dst[pos] = pairs[pos].b * K + pairs[pos].k;
            pos++;
        }
        out_plan->uniq_eids[u]  = eid;
        out_plan->uniq_start[u] = st;
        out_plan->uniq_cnt[u]   = pos - st;
        u++;
    }
    out_plan->num_uniq = u;
    out_plan->num_hits = n_hits;
    return 0;
}

/* Wave B1: Single-source MoE wave staging populator into double-buffered stage_idx in {0, 1}. */
static int qw4_populate_moe_wave_staging(
    ScarQw4MetalEngine* eng,
    const Qw4MoeBatchPlan& plan,
    uint32_t u_pos,
    uint32_t w_cnt,
    uint32_t stage_idx,
    uint32_t* out_assign,
    uint32_t* out_chunks,
    uint32_t chunk_tm = SCAR_QW4_GEMM_TM
) {
    if (eng == nullptr || stage_idx >= 2u || out_assign == nullptr || out_chunks == nullptr ||
        eng->d_moe_assign_eid[stage_idx] == nil || eng->d_moe_assign_tok[stage_idx] == nil ||
        eng->d_moe_assign_dst[stage_idx] == nil || eng->d_moe_chunks[stage_idx] == nil) {
        return -1;
    }
    uint32_t* ae_p = static_cast<uint32_t*>([eng->d_moe_assign_eid[stage_idx] contents]);
    uint32_t* at_p = static_cast<uint32_t*>([eng->d_moe_assign_tok[stage_idx] contents]);
    uint32_t* ad_p = static_cast<uint32_t*>([eng->d_moe_assign_dst[stage_idx] contents]);
    ScarGpuMoeGemmChunk* ch_p = static_cast<ScarGpuMoeGemmChunk*>([eng->d_moe_chunks[stage_idx] contents]);
    if (ae_p == nullptr || at_p == nullptr || ad_p == nullptr || ch_p == nullptr) return -1;

    const uint32_t eff_tm = (chunk_tm > 0u) ? std::min(chunk_tm, (uint32_t)SCAR_QW4_SGM_TM) : (uint32_t)SCAR_QW4_GEMM_TM;
    uint32_t w_assign = 0u;
    uint32_t w_chunks = 0u;
    for (uint32_t lu = 0u; lu < w_cnt; ++lu) {
        const uint32_t st  = plan.uniq_start[u_pos + lu];
        const uint32_t cnt = plan.uniq_cnt[u_pos + lu];
        const uint32_t a0  = w_assign;
        for (uint32_t c = 0u; c < cnt; ++c) {
            ae_p[w_assign] = lu;
            at_p[w_assign] = plan.assign_tok[st + c];
            ad_p[w_assign] = plan.assign_dst[st + c];
            w_assign++;
        }
        uint32_t off = 0u;
        while (off < cnt) {
            const uint32_t tc = std::min(eff_tm, cnt - off);
            ch_p[w_chunks++] = { lu, a0 + off, tc, 0u };
            off += tc;
        }
    }
    *out_assign = w_assign;
    *out_chunks = w_chunks;
    return 0;
}

/* DRY single-source Law-1/8 slab-relative routed expert offset resolver (non-underflow, 64B aligned, non-zero, <= slab_len). */
static inline bool qw4_slab_resolve_expert_rel_offsets(
    const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta,
    size_t slab_off,
    uint32_t slab_len,
    uint32_t* out_gu_rel,
    uint32_t* out_dn_rel
) {
    if (meta.gu_byte_len == 0u || meta.dn_byte_len == 0u ||
        meta.gu_file_off < slab_off || meta.dn_file_off < slab_off) {
        return false;
    }
    const size_t gu_rel = meta.gu_file_off - slab_off;
    const size_t dn_rel = meta.dn_file_off - slab_off;
    if ((gu_rel & 63u) != 0u || (dn_rel & 63u) != 0u ||
        gu_rel > (size_t)slab_len || (size_t)meta.gu_byte_len > (size_t)slab_len - gu_rel ||
        dn_rel > (size_t)slab_len || (size_t)meta.dn_byte_len > (size_t)slab_len - dn_rel) {
        return false;
    }
    *out_gu_rel = (uint32_t)gu_rel;
    *out_dn_rel = (uint32_t)dn_rel;
    return true;
}

/* Stage 2F-3: Plain-C parallel Law-1 expert validator on RAM-resident LayerMoESlab (zero ObjC/ARC, thread-local inter_chk). */
static void qw4_slab_validate_dispatch_fn(void* ctx, size_t e) {
    Qw4SlabPrefetchJob* job = static_cast<Qw4SlabPrefetchJob*>(ctx);
    if (job->cancel_flag != nullptr && job->cancel_flag->load(std::memory_order_relaxed) != 0) return;
    Qw4SlabExpertValOut& out = job->val_out[e];
    memset(&out, 0, sizeof(out));
    const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = job->experts[e];
    if (meta.validated) {
        out.ok = 1u;
        return;
    }
    uint32_t gu_rel = 0u, dn_rel = 0u;
    if (!qw4_slab_resolve_expert_rel_offsets(meta, job->slab_off, job->slab_len, &gu_rel, &dn_rel)) return;
    uint32_t inter_chk = job->moe_inter;
    if (inter_chk == 0u) return;
    if (qw4_validate_and_build_routed_slot(
            job->dst_slab + (size_t)gu_rel, (size_t)meta.gu_byte_len, (uint32_t)e, 0u, job->d_model,
            job->scratch_stride, job->tile_stride, job->verify_crc, &inter_chk, &out.gu_slot) != 0) {
        return;
    }
    if (qw4_validate_and_build_routed_slot(
            job->dst_slab + (size_t)dn_rel, (size_t)meta.dn_byte_len, (uint32_t)e, 1u, job->d_model,
            job->scratch_stride, job->tile_stride, job->verify_crc, &inter_chk, &out.dn_slot) != 0) {
        return;
    }
    if (out.gu_slot.gemv.rows != 2u * out.dn_slot.gemv.cols) return;
    out.ok = 1u;
}

/* Stage 2F-3: Plain-C serial GCD prefetch worker (1 contiguous F_NOCACHE pread + parallel Law-1 validation). */
static void qw4_slab_prefetch_dispatch_fn(void* ctx) {
    Qw4SlabPrefetchJob* job = static_cast<Qw4SlabPrefetchJob*>(ctx);
    job->ok = 0;
    if (job->cancel_flag != nullptr && job->cancel_flag->load(std::memory_order_relaxed) != 0) return;
    if (scar_pread_exact_fd(job->io_fd, job->dst_slab, (size_t)job->slab_len, (uint64_t)job->slab_off, (uint64_t)job->file_len) != 0) {
        return;
    }
    if (job->cancel_flag != nullptr && job->cancel_flag->load(std::memory_order_relaxed) != 0) return;
    if (job->need_validate) {
        dispatch_apply_f((size_t)job->num_experts,
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         job, qw4_slab_validate_dispatch_fn);
        if (job->cancel_flag != nullptr && job->cancel_flag->load(std::memory_order_relaxed) != 0) return;
        for (uint32_t e = 0u; e < job->num_experts; ++e) {
            if (job->val_out[e].ok == 0u) return;
        }
    }
    job->ok = 1;
}

/* Wave 2M-1 DRY: Bounds-checked UMA host pointer into ping-pong slab staging buffer (dedicated or tail-aliased). */
static uint8_t* qw4_slab_stream_host_ptr(
    const ScarQw4MetalEngine* eng,
    uint32_t slot,
    uint64_t byte_len
) {
    if (eng == nullptr || slot >= 2u || eng->lru->moe_slab_stream_bufs[slot] == nil) return nullptr;
    const NSUInteger slab_off = eng->lru->moe_slab_stream_off[slot];
    const NSUInteger buf_len  = [eng->lru->moe_slab_stream_bufs[slot] length];
    if (slab_off > buf_len || (uint64_t)(buf_len - slab_off) < byte_len) return nullptr;
    uint8_t* base = static_cast<uint8_t*>([eng->lru->moe_slab_stream_bufs[slot] contents]);
    return (base != nullptr) ? (base + (size_t)slab_off) : nullptr;
}

static int qw4_slab_prefetch_dispatch_async(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    uint32_t slot
) {
    if (eng == nullptr || !eng->moe_slab_stream_enabled || slot >= 2u ||
        layer_idx >= eng->layers.size() || eng->lru->moe_prefetch_queue == nil ||
        eng->lru->moe_slab_stream_bufs[slot] == nil) {
        return -1;
    }
    const Qw4MtlLayer& ly = eng->layers[(size_t)layer_idx];
    const int io_fd = (eng->moe_io_fd >= 0) ? eng->moe_io_fd : eng->qw4_zc.fd;
    if (!ly.has_moe || io_fd < 0 || ly.moe_slab_byte_len == 0u ||
        (size_t)ly.moe_slab_byte_len > eng->lru->moe_slab_stream_cap ||
        ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts ||
        eng->lru->moe_slab_val_tmp.size() < (size_t)ly.moe_num_experts) {
        return -1;
    }
    uint8_t* dst_slab = qw4_slab_stream_host_ptr(eng, slot, ly.moe_slab_byte_len);
    if (dst_slab == nullptr) return -1;

    Qw4SlabPrefetchJob& job = eng->lru->moe_prefetch_job;
    memset(&job, 0, sizeof(job));
    job.io_fd          = io_fd;
    job.file_len       = eng->qw4_zc.file_len;
    job.slab_off       = ly.moe_slab_file_off;
    job.slab_len       = ly.moe_slab_byte_len;
    job.dst_slab       = dst_slab;
    job.experts        = ly.moe_lru_experts.data();
    job.num_experts    = ly.moe_num_experts;
    job.d_model        = eng->info.d_model;
    job.moe_inter      = ly.moe_inter;
    job.scratch_stride = eng->moe_gemm_scratch_stride;
    job.tile_stride    = eng->moe_gemm_tile_stride;
    job.verify_crc     = eng->cfg.verify_crc ? 1 : 0;
    job.need_validate  = !ly.moe_all_validated;
    job.val_out        = eng->lru->moe_slab_val_tmp.data();
    job.cancel_flag    = &eng->lru->moe_prefetch_cancel;
    job.ok             = 0;

    dispatch_async_f(eng->lru->moe_prefetch_queue, &job, qw4_slab_prefetch_dispatch_fn);
    return 0;
}

/* Main-thread atomic commit after dispatch_sync(moe_prefetch_queue): merges Law-1 metadata,
 * recomputes all 7 layer-wide dispatch properties, and unconditionally builds slab-relative slots[2*E]. */
static int qw4_slab_commit_and_build_slots(
    ScarQw4MetalEngine* eng,
    Qw4MtlLayer& ly,
    uint32_t slot
) {
    if (eng == nullptr || slot >= 2u || eng->lru->d_moe_slab_slots[slot] == nil) return -1;
    const Qw4SlabPrefetchJob& job = eng->lru->moe_prefetch_job;
    if (job.ok == 0 || job.num_experts != ly.moe_num_experts ||
        ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) {
        return -1;
    }

    if (!ly.moe_all_validated) {
        const Qw4SlabExpertValOut* vout = eng->lru->moe_slab_val_tmp.data();
        for (uint32_t e = 0u; e < ly.moe_num_experts; ++e) {
            Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[(size_t)e];
            if (!meta.validated) {
                if (vout[e].ok == 0u) return -1;
                meta.gu_slot   = vout[e].gu_slot;
                meta.dn_slot   = vout[e].dn_slot;
                meta.validated = true;
            }
        }
        Qw4RoutedSlotCaps lcaps;
        for (uint32_t e = 0u; e < ly.moe_num_experts; ++e) {
            const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[(size_t)e];
            qw4_merge_routed_slot_caps(meta.gu_slot.gemv, 0u, eng->prep_tg_64, eng->prep_tg_256, &lcaps);
            qw4_merge_routed_slot_caps(meta.dn_slot.gemv, 1u, eng->prep_tg_64, eng->prep_tg_256, &lcaps);
        }
        qw4_layer_apply_routed_caps(ly, lcaps);
        ly.moe_all_validated   = true;
    }

    ScarGpuMoeExpertSlot* sl_out = static_cast<ScarGpuMoeExpertSlot*>([eng->lru->d_moe_slab_slots[slot] contents]);
    if (sl_out == nullptr) return -1;
    for (uint32_t e = 0u; e < ly.moe_num_experts; ++e) {
        const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[(size_t)e];
        uint32_t gu_rel = 0u, dn_rel = 0u;
        if (!meta.validated ||
            !qw4_slab_resolve_expert_rel_offsets(meta, ly.moe_slab_file_off, ly.moe_slab_byte_len, &gu_rel, &dn_rel)) {
            return -1;
        }
        sl_out[(size_t)e * 2u + 0u]                 = meta.gu_slot;
        sl_out[(size_t)e * 2u + 0u].blob_rel_offset = gu_rel;
        sl_out[(size_t)e * 2u + 0u].pool_idx        = 0u;
        sl_out[(size_t)e * 2u + 1u]                 = meta.dn_slot;
        sl_out[(size_t)e * 2u + 1u].blob_rel_offset = dn_rel;
        sl_out[(size_t)e * 2u + 1u].pool_idx        = 0u;
    }
    return 0;
}

/* Stage 2F-3: Synchronous decode-friendly Top-K S3-FIFO warm-up from RAM-resident ping-pong slab (0 extra SSD reads!).
 * Invoked on the final slab-streamed super-chunk right after slab_cb[slot] completes and before overwriting moe_slab_stream_bufs[slot]. */
static void qw4_moe_slab_warmup_s3fifo(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    uint32_t slot
) {
    if (eng == nullptr || !eng->moe_lru_enabled || !eng->moe_slab_stream_enabled ||
        slot >= 2u || layer_idx >= eng->layers.size() || eng->info.moe_layers == 0u ||
        eng->lru->moe_slab_stream_bufs[slot] == nil || eng->lru->d_moe_warm_cnt[slot] == nil) {
        return;
    }
    Qw4MoeLruCache& lru = eng->lru->moe_lru;
    if (lru.pool_slots < eng->info.moe_layers || lru.num_pools == 0u ||
        lru.num_pools > (uint32_t)SCAR_METAL_MOE_MAX_POOLS || lru.slots_per_pool == 0u) {
        return;
    }
    const Qw4MtlLayer& ly = eng->layers[(size_t)layer_idx];
    if (!ly.has_moe || !ly.moe_all_validated || ly.moe_num_experts == 0u ||
        ly.moe_num_experts != lru.num_experts || ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) {
        return;
    }
    /* Wave 2L-1 / 2M-1: Size per-layer warm-up quota from min(m_cap, active_slots) so aliased tail slots
     * stay quarantined and final layers 32..39 never self-evict earlier layers during warm-up! */
    const uint32_t active_slots = (lru.pool_slots > lru.aliased_reserved_count)
        ? (lru.pool_slots - lru.aliased_reserved_count) : 0u;
    if (active_slots < eng->info.moe_layers) return;
    const uint32_t eff_m_cap  = std::min(lru.m_cap, active_slots);
    const uint32_t quota_base = (eff_m_cap >= eng->info.moe_layers) ? eff_m_cap : active_slots;
    const uint32_t quota = std::min(ly.moe_num_experts, quota_base / eng->info.moe_layers);
    if (quota == 0u) return;

    const uint32_t* cnt_p = static_cast<const uint32_t*>([eng->lru->d_moe_warm_cnt[slot] contents]);
    const uint8_t* slab_p = qw4_slab_stream_host_ptr(eng, slot, ly.moe_slab_byte_len);
    if (cnt_p == nullptr || slab_p == nullptr) return;

    uint8_t* pool_ptrs[SCAR_METAL_MOE_MAX_POOLS] = {nullptr, nullptr, nullptr, nullptr};
    for (uint32_t p = 0u; p < lru.num_pools; ++p) {
        if (eng->lru->moe_lru_pool_bufs[p] == nil) return;
        pool_ptrs[p] = static_cast<uint8_t*>([eng->lru->moe_lru_pool_bufs[p] contents]);
        if (pool_ptrs[p] == nullptr) return;
    }

    /* Wave 2L-1: Exact GPU-accumulated frequency across ALL B_w windows of the final slab-streamed super-chunk! */
    struct WarmPair { uint32_t cnt; uint32_t eid; };
    std::vector<WarmPair> freq;
    freq.reserve((size_t)ly.moe_num_experts);
    for (uint32_t eid = 0u; eid < ly.moe_num_experts; ++eid) {
        const uint32_t c = cnt_p[eid];
        if (c > 0u) freq.push_back({ c, eid });
    }
    if (freq.empty()) return;
    const size_t n_take = std::min<size_t>((size_t)quota, freq.size());
    std::partial_sort(freq.begin(), freq.begin() + (ptrdiff_t)n_take, freq.end(),
                      [](const WarmPair& a, const WarmPair& b) {
                          return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.eid < b.eid);
                      });

    /* Fresh pin epoch & unpinned layer prevent fresh-engine cur_pin_epoch==0 deadlock in reserve_victim_slot()! */
    lru.pinned_layer_idx = UINT32_MAX;
    lru.cur_pin_epoch++;
    if (lru.cur_pin_epoch == 0ULL) {
        std::fill(lru.slot_pin_epoch.begin(), lru.slot_pin_epoch.end(), 0ULL);
        lru.cur_pin_epoch = 1ULL;
    }

    for (size_t ti = 0u; ti < n_take; ++ti) {
        const uint32_t eid = freq[ti].eid;
        const uint64_t key64 = (uint64_t)layer_idx * (uint64_t)lru.num_experts + (uint64_t)eid;
        if (key64 >= (uint64_t)lru.expert_to_slot.size()) continue;
        const uint32_t key = (uint32_t)key64;
        const uint32_t cur_s = lru.expert_to_slot[(size_t)key];
        if (cur_s != kQw4LruEmpty) {
            if (cur_s < lru.pool_slots) {
                if (lru.slot_freq[cur_s] < 3u) lru.slot_freq[cur_s]++;
                lru.slot_pin_epoch[cur_s] = lru.cur_pin_epoch;
            }
            continue;
        }
        const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[(size_t)eid];
        uint32_t gu_rel = 0u, dn_rel = 0u;
        if (!meta.validated ||
            !qw4_slab_resolve_expert_rel_offsets(meta, ly.moe_slab_file_off, ly.moe_slab_byte_len, &gu_rel, &dn_rel)) {
            continue;
        }
        const uint64_t down_rel64 = SCAR_ALIGN64_U64((uint64_t)meta.gu_byte_len);
        if (down_rel64 > lru.slot_stride || (uint64_t)meta.dn_byte_len > lru.slot_stride - down_rel64) {
            continue;
        }
        const uint32_t s = lru.reserve_victim_slot();
        if (s == kQw4LruEmpty || s >= lru.pool_slots) break;
        uint32_t pidx = 0u;
        uint64_t local_off = 0ULL;
        lru.slot_pool_and_off(s, &pidx, &local_off);
        if (pidx >= lru.num_pools || local_off > lru.pool_buf_bytes[pidx] ||
            lru.slot_stride > lru.pool_buf_bytes[pidx] - local_off) {
            lru.free_stack.push_back(s);
            continue;
        }
        /* Two separate bounds-checked memcpys handle both contiguous and split gu/dn slab layouts! */
        memcpy(pool_ptrs[pidx] + (size_t)local_off, slab_p + (size_t)gu_rel, (size_t)meta.gu_byte_len);
        memcpy(pool_ptrs[pidx] + (size_t)(local_off + down_rel64), slab_p + (size_t)dn_rel, (size_t)meta.dn_byte_len);

        lru.slot_to_expert[s] = key;
        lru.expert_to_slot[(size_t)key] = s;
        lru.slot_freq[s] = 1u;
        lru.slot_gu_pad[s] = 0u;
        lru.slot_pin_epoch[s] = lru.cur_pin_epoch;
        (void)lru.ghost_take(key);
        const uint8_t dst_q = (eff_m_cap > 0u && lru.m_len < eff_m_cap) ? 2u : ((lru.s_cap > 0u) ? 1u : 2u);
        lru.push_back_q(s, dst_q);
    }
}


static int qw4_metal_encode_layer_moe_lru_batch(
    ScarQw4MetalEngine* eng,
    uint32_t l,
    uint32_t m_tok_off,
    uint32_t B_m,
    Qw4PrefillCbState& cbs
) {
    Qw4MtlLayer& ly   = eng->layers[l];
    if (!ly.has_moe) return 0;
    const uint32_t D  = eng->info.d_model;
    const uint32_t hc = eng->info.hc_count;
    const NSUInteger h_off = (NSUInteger)((size_t)m_tok_off * (size_t)hc * (size_t)D * sizeof(float));

    id<MTLBuffer> sub_in_buf = eng->d_batch_h_state;
    NSUInteger    sub_in_off = h_off;
    if (ly.has_hc) {
        qw4_encode_hc_mix_input(eng, cbs.enc, eng->d_batch_h_state, h_off, ly.hc_mlp_norm, ly.hc_mlp_down,
                                ly.hc_mlp_up, &ly.hc_mlp_inject, eng->d_x_in, eng->d_hc_inj, B_m);
        sub_in_buf = eng->d_x_in;
        sub_in_off = 0u;
    }
    if (ly.post_attn_norm.present) {
        qw4_encode_rms_2e(eng, cbs.enc, sub_in_buf, &ly.post_attn_norm, 1u, D, 0u, 1u, eng->d_x_norm, sub_in_off, B_m);
    }
    id<MTLBuffer> norm_in     = ly.post_attn_norm.present ? eng->d_x_norm : sub_in_buf;
    NSUInteger    norm_in_off = ly.post_attn_norm.present ? 0u : sub_in_off;

    uint32_t K = std::min(eng->info.moe_top_k, std::min(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
    if (K == 0u) K = 1u;
    qw4_encode_moe_route(eng, cbs.enc, ly, norm_in, norm_in_off, B_m, 0u, K);
    qw4_encode_moe_shared_gate(eng, cbs.enc, ly, norm_in, B_m, norm_in_off);

    [cbs.enc endEncoding];
    cbs.enc = nil;

    if (qw4_commit_and_wait_moe_shared_event(
            eng, ly, norm_in, B_m, cbs.cmd, cbs.prev_done, cbs.in_flight_cmd, cbs.hit_cmd,
            &cbs.committed_any_cb, norm_in_off) != 0) {
        return -1;
    }

    if (!eng->lru->moe_batch_plan) return -1;
    Qw4MoeBatchPlan& plan = *eng->lru->moe_batch_plan;
    if (qw4_moe_lru_build_batch_plan(eng, l, ly, B_m, K, &plan) != 0) return -1;

    id<MTLBuffer> pb0 = eng->lru->moe_lru_pool_bufs[0];
    id<MTLBuffer> pb1 = (eng->lru->moe_lru_pool_bufs[1] != nil) ? eng->lru->moe_lru_pool_bufs[1] : eng->d_dummy;
    id<MTLBuffer> pb2 = (eng->lru->moe_lru_pool_bufs[2] != nil) ? eng->lru->moe_lru_pool_bufs[2] : eng->d_dummy;
    id<MTLBuffer> pb3 = (eng->lru->moe_lru_pool_bufs[3] != nil) ? eng->lru->moe_lru_pool_bufs[3] : eng->d_dummy;

    if (plan.num_uniq == 0u) {
        cbs.cmd = [eng->queue commandBuffer];
        cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
        if (cbs.cmd == nil || cbs.enc == nil) return -1;
    } else {
        const uint32_t wave_cap = eng->lru->moe_lru_max_wave;
        if (wave_cap == 0u) return -1;
        uint32_t u_pos = 0u;

        const bool can_overlap_hit_miss =
            (plan.num_hits > 0u) &&
            (plan.num_hits < plan.num_uniq) &&
            (eng->lru->moe_lru.pool_slots > plan.num_hits) &&
            (plan.num_hits <= wave_cap);

        if (can_overlap_hit_miss) {
            const uint32_t h_cnt = plan.num_hits;
            const uint32_t free_slots_m1 = eng->lru->moe_lru.pool_slots - h_cnt;
            const uint32_t m1_cnt = std::min(plan.num_uniq - h_cnt, std::min(wave_cap, free_slots_m1));

            uint32_t h_t_gu = 1u, h_t_dn = 1u, h_s_gu = 0u, h_s_dn = 0u;
            bool h_b64_gu = false, h_b64_dn = false, h_i4_sgm = false;
            if (qw4_moe_lru_load_expert_set(
                    eng, l, ly, plan.uniq_eids, h_cnt, true, 0u,
                    &h_t_gu, &h_t_dn, &h_s_gu, &h_s_dn, &h_b64_gu, &h_b64_dn, &h_i4_sgm) != 0) {
                return -1;
            }
            const bool h_use_sgm = qw4_can_use_i4_sgm_moe_batch(eng, B_m, ly.moe_all_i4_sgm && h_i4_sgm);
            uint32_t h_assign = 0u, h_chunks = 0u;
            if (qw4_populate_moe_wave_staging(
                    eng, plan, 0u, h_cnt, 0u, &h_assign, &h_chunks,
                    h_use_sgm ? SCAR_QW4_SGM_TM : SCAR_QW4_GEMM_TM) != 0) {
                return -1;
            }
            id<MTLCommandBuffer> hcb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> hit_enc = (hcb != nil) ? [hcb computeCommandEncoder] : nil;
            if (hcb == nil || hit_enc == nil) return -1;
            qw4_encode_moe_grouped_gemm(
                eng, hit_enc, pb0, 0u, pb1, pb2, pb3, eng->lru->d_moe_active_slots[0],
                D, ly.moe_inter, h_t_gu, h_t_dn, h_s_gu, h_s_dn, h_b64_gu, h_b64_dn,
                h_use_sgm, false, 0u, h_assign, h_chunks, norm_in, norm_in_off);
            [hit_enc endEncoding];
            hit_enc = nil;
            cbs.committed_any_cb = true;
            [hcb commit];
            cbs.hit_cmd = hcb;

            uint32_t m1_t_gu = 1u, m1_t_dn = 1u, m1_s_gu = 0u, m1_s_dn = 0u;
            bool m1_b64_gu = false, m1_b64_dn = false, m1_i4_sgm = false;
            if (qw4_moe_lru_load_expert_set(
                    eng, l, ly, plan.uniq_eids + h_cnt, m1_cnt, false, 1u,
                    &m1_t_gu, &m1_t_dn, &m1_s_gu, &m1_s_dn, &m1_b64_gu, &m1_b64_dn, &m1_i4_sgm) != 0) {
                return -1;
            }
            const bool m1_use_sgm = qw4_can_use_i4_sgm_moe_batch(eng, B_m, ly.moe_all_i4_sgm && m1_i4_sgm);
            uint32_t m1_assign = 0u, m1_chunks = 0u;
            if (qw4_populate_moe_wave_staging(
                    eng, plan, h_cnt, m1_cnt, 1u, &m1_assign, &m1_chunks,
                    m1_use_sgm ? SCAR_QW4_SGM_TM : SCAR_QW4_GEMM_TM) != 0) {
                return -1;
            }
            cbs.cmd = [eng->queue commandBuffer];
            cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
            if (cbs.cmd == nil || cbs.enc == nil) return -1;
            qw4_encode_moe_grouped_gemm(
                eng, cbs.enc, pb0, 0u, pb1, pb2, pb3, eng->lru->d_moe_active_slots[1],
                D, ly.moe_inter, m1_t_gu, m1_t_dn, m1_s_gu, m1_s_dn, m1_b64_gu, m1_b64_dn,
                m1_use_sgm, false, 1u, m1_assign, m1_chunks, norm_in, norm_in_off);

            u_pos = h_cnt + m1_cnt;
            if (u_pos < plan.num_uniq) {
                [cbs.enc endEncoding];
                cbs.enc = nil;
                cbs.committed_any_cb = true;
                if (scar_metal_commit_and_wait_common(cbs.cmd, -1) != 0) return -1;
                cbs.cmd = nil;
                if (!qw4_drain_cb(cbs.hit_cmd)) return -1;
                if (!qw4_drain_cb(cbs.in_flight_cmd)) return -1;
            }
        }

        while (u_pos < plan.num_uniq) {
            const uint32_t w_cnt = std::min(wave_cap, plan.num_uniq - u_pos);
            const bool is_last_wave = (u_pos + w_cnt >= plan.num_uniq);

            uint32_t eff_t_gu = 1u, eff_t_dn = 1u, eff_s_gu = 0u, eff_s_dn = 0u;
            bool eff_b64_gu = false, eff_b64_dn = false, eff_i4_sgm = false;
            if (qw4_moe_lru_load_expert_set(
                    eng, l, ly, plan.uniq_eids + u_pos, w_cnt, true, 0u,
                    &eff_t_gu, &eff_t_dn, &eff_s_gu, &eff_s_dn, &eff_b64_gu, &eff_b64_dn, &eff_i4_sgm) != 0) {
                return -1;
            }
            const bool w_use_sgm = qw4_can_use_i4_sgm_moe_batch(eng, B_m, ly.moe_all_i4_sgm && eff_i4_sgm);
            uint32_t w_assign = 0u, w_chunks = 0u;
            if (qw4_populate_moe_wave_staging(
                    eng, plan, u_pos, w_cnt, 0u, &w_assign, &w_chunks,
                    w_use_sgm ? SCAR_QW4_SGM_TM : SCAR_QW4_GEMM_TM) != 0) {
                return -1;
            }

            cbs.cmd = [eng->queue commandBuffer];
            cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
            if (cbs.cmd == nil || cbs.enc == nil) return -1;

            qw4_encode_moe_grouped_gemm(
                eng, cbs.enc, pb0, 0u, pb1, pb2, pb3, eng->lru->d_moe_active_slots[0],
                D, ly.moe_inter, eff_t_gu, eff_t_dn, eff_s_gu, eff_s_dn, eff_b64_gu, eff_b64_dn,
                w_use_sgm, false, 0u, w_assign, w_chunks, norm_in, norm_in_off);

            if (!is_last_wave) {
                [cbs.enc endEncoding];
                cbs.enc = nil;
                cbs.committed_any_cb = true;
                if (scar_metal_commit_and_wait_common(cbs.cmd, -1) != 0) return -1;
                cbs.cmd = nil;
                if (!qw4_drain_cb(cbs.hit_cmd)) return -1;
                if (!qw4_drain_cb(cbs.in_flight_cmd)) return -1;
            }
            u_pos += w_cnt;
        }
    }

    qw4_encode_moe_accum(eng, cbs.enc, ly, K, B_m, false);
    qw4_encode_res_add(eng, cbs.enc, ly, eng->d_batch_h_state, h_off, B_m);
    return 0;
}


} /* anonymous namespace */

SCAR_MTL_INTERNAL int qw4_metal_lru_resolve_open_policy(
    const ScarQw4EngineConfig& cfg,
    bool has_any_moe,
    uint64_t rwss_bytes,
    uint64_t rwss_thresh,
    uint64_t auto_need_bytes,
    bool auto_overflow,
    Qw4MtlLruOpenPolicy* out_pol,
    bool* out_use_moe_lru
) {
    if (out_pol == nullptr || out_use_moe_lru == nullptr) return -1;
    *out_use_moe_lru = false;
    if (!scar_core_v1_enabled() || !scar_runtime_v1_enabled()) return -1;
    if (qw4_metal_lru_parse_open_env(cfg, out_pol) != 0) return -1;

    if (has_any_moe) {
        if (out_pol->has_explicit_budget) {
            *out_use_moe_lru = (out_pol->eff_budget_mb > 0ULL);
        } else {
            *out_use_moe_lru = (rwss_bytes > 0ULL && (auto_overflow || auto_need_bytes > rwss_thresh));
        }
    }
    return 0;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_release_slab_stream(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol_opt
) {
    if (eng == nullptr) return;
    if (eng->lru != nullptr) {
        eng->lru->moe_prefetch_queue = nil;
        for (uint32_t st = 0u; st < 2u; ++st) {
            eng->lru->moe_slab_stream_bufs[st] = nil;
            eng->lru->moe_slab_stream_off[st]  = 0u;
            eng->lru->d_moe_slab_slots[st]     = nil;
            eng->lru->d_moe_warm_cnt[st]       = nil;
        }
        eng->lru->moe_slab_val_tmp.clear();
        eng->lru->moe_slab_stream_cap = 0u;
        memset(&eng->lru->moe_slab_alias_plan, 0, sizeof(eng->lru->moe_slab_alias_plan));
        eng->lru->sizing.slab_deduct_bytes = 0ULL;
    }
    eng->moe_slab_stream_enabled = false;
    if (pol_opt != nullptr) {
        pol_opt->want_alias_slab = false;
    }
}

SCAR_MTL_INTERNAL int qw4_metal_lru_open_pre_scratch(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan128_total_bytes,
    uint64_t max_slot_stride,
    uint64_t max_slab_bytes,
    size_t def_cap,
    size_t max_buf_len
) {
    if (eng == nullptr || pol == nullptr || h == nullptr) return -1;
    if (!eng->moe_lru_enabled) return 0;
    if (eng->lru == nullptr) {
        eng->lru = new (std::nothrow) Qw4MtlLruState();
        if (eng->lru == nullptr) return -1;
    }
    if (eng->info.moe_layers == 0u || max_slot_stride == 0ULL) return -1;
    Qw4MtlLruSizing& sz = eng->lru->sizing;
    sz = Qw4MtlLruSizing{};
    sz.max_slot_stride = max_slot_stride;
    sz.max_slab_bytes  = max_slab_bytes;
    sz.K_req = std::min(h->moe_top_k, std::min(h->num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
    if (sz.K_req == 0u) return -1;
    sz.min_alias_keep = std::max(sz.K_req, eng->info.moe_layers);
    sz.max_single_pool = std::min<uint64_t>((uint64_t)def_cap, ((uint64_t)UINT32_MAX) & ~63ULL);
    if (pol->pool_cap_rc == 1) {
        if (pol->pool_cap_ov < max_slot_stride) return -1;
        if (pol->pool_cap_ov < sz.max_single_pool) sz.max_single_pool = pol->pool_cap_ov;
    }
    const uint64_t slots_per_pool64 = sz.max_single_pool / max_slot_stride;
    if (slots_per_pool64 == 0ULL || slots_per_pool64 >= (uint64_t)kQw4LruEmpty) return -1;
    sz.slots_per_pool = (uint32_t)slots_per_pool64;
    sz.max_total_slots64 = slots_per_pool64 * (uint64_t)SCAR_METAL_MOE_MAX_POOLS;
    if (sz.max_total_slots64 >= (uint64_t)kQw4LruEmpty) sz.max_total_slots64 = (uint64_t)kQw4LruEmpty - 1ULL;
    if (sz.max_total_slots64 < (uint64_t)sz.K_req) return -1;
#if SIZE_MAX < UINT64_MAX
    if (max_slot_stride > (uint64_t)SIZE_MAX) return -1;
#endif
    if (scar_checked_mul_sz((size_t)sz.K_req, (size_t)max_slot_stride, &sz.min_pool_sz) != 0) return -1;
    if (scar_checked_mul_sz((size_t)h->num_layers, (size_t)h->num_experts, &sz.total_keys_sz) != 0 ||
        scar_checked_mul_sz((size_t)eng->info.moe_layers, (size_t)h->num_experts, &sz.moe_keys_sz) != 0 ||
        sz.total_keys_sz == 0u || sz.total_keys_sz >= (size_t)kQw4LruEmpty || sz.moe_keys_sz == 0u) {
        return -1;
    }
    if (pol->has_explicit_budget && (pol->eff_budget_mb << 20) < (uint64_t)sz.min_pool_sz) return -1;
    if (pol->max_slots_rc == 1 && (pol->max_slots_ov == 0ULL || pol->max_slots_ov < (uint64_t)sz.K_req)) return -1;

    const bool want_slab_stream_cfg =
        ((pol->slab_stream_rc == 1) ? (pol->slab_stream_ov != 0ULL) : true) &&
        (eng->info.moe_layers > 0u) && (max_slab_bytes > 0ULL) &&
        (max_slab_bytes <= (uint64_t)max_buf_len) && (max_slab_bytes <= (uint64_t)UINT32_MAX);
    bool try_slab_stream = want_slab_stream_cfg &&
        (scar_checked_mul3_sz(2u, (size_t)h->num_experts, sizeof(ScarGpuMoeExpertSlot), &sz.slab_slots_sz) == 0) &&
        (scar_checked_mul_sz((size_t)h->num_experts, sizeof(uint32_t), &sz.warm_cnt_sz) == 0) &&
        (sz.slab_slots_sz <= max_buf_len) && (sz.warm_cnt_sz <= max_buf_len);
    if (sz.warm_cnt_sz < 64u) sz.warm_cnt_sz = 64u;
    if (try_slab_stream) {
        uint64_t meta_b = 0ULL;
        uint64_t two_slabs = max_slab_bytes;
        if (scar_checked_add_u64(&meta_b, (uint64_t)sz.slab_slots_sz) == 0 &&
            scar_checked_add_u64(&meta_b, (uint64_t)sz.slab_slots_sz) == 0 &&
            scar_checked_add_u64(&meta_b, (uint64_t)sz.warm_cnt_sz) == 0 &&
            scar_checked_add_u64(&meta_b, (uint64_t)sz.warm_cnt_sz) == 0 &&
            scar_checked_add_u64(&two_slabs, max_slab_bytes) == 0 &&
            scar_checked_add_u64(&two_slabs, meta_b) == 0) {
            uint64_t raw_avail = 0ULL;
            if (pol->has_explicit_budget) {
                raw_avail = pol->eff_budget_mb << 20;
            } else {
                uint64_t scr_est = base_scratch_bytes;
                raw_avail = (scar_checked_add_u64(&scr_est, plan128_total_bytes) == 0)
                    ? scar_qw4_calc_moe_lru_auto_cap_bytes(
                          rwss_bytes, 1, eng->moe_direct_io_active ? 1 : 0,
                          (uint64_t)eng->qw4_zc.total_window_bytes(), state_bytes, scr_est)
                    : 0ULL;
            }
            const uint64_t est_avail = (raw_avail > meta_b) ? (raw_avail - meta_b) : 0ULL;
            if (qw4_lru_can_alias_for_avail(*pol, sz, est_avail)) {
                pol->want_alias_slab = true;
                sz.slab_deduct_bytes = meta_b;
            } else if (raw_avail > two_slabs &&
                       (raw_avail - two_slabs) >= (uint64_t)sz.min_pool_sz) {
                MTLResourceOptions shr = MTLResourceStorageModeShared;
                id<MTLBuffer> sb0 = [eng->device newBufferWithLength:(NSUInteger)max_slab_bytes options:shr];
                id<MTLBuffer> sb1 = (sb0 != nil) ? [eng->device newBufferWithLength:(NSUInteger)max_slab_bytes options:shr] : nil;
                if (qw4_lru_init_slab_stream(eng, h, sb0, 0u, sb1, 0u,
                                             sz.slab_slots_sz, sz.warm_cnt_sz, max_slab_bytes, nullptr)) {
                    sz.slab_deduct_bytes = two_slabs;
                } else {
                    sb0 = nil; sb1 = nil;
                }
            }
        }
    }
    return 0;
}

SCAR_MTL_INTERNAL bool qw4_metal_lru_can_fit_moe_tier(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLruOpenPolicy& pol,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan_total_bytes
) {
    if (eng == nullptr || !eng->moe_lru_enabled) return true;
    if (pol.has_explicit_budget) return true;
    if (eng->lru == nullptr) return false;
    const Qw4MtlLruSizing& sz = eng->lru->sizing;
    uint64_t scr_t = base_scratch_bytes;
    uint64_t req_after_scr = sz.slab_deduct_bytes;
    const uint64_t min_lru_keep = std::max<uint64_t>((uint64_t)sz.min_pool_sz, kQw4MoeLruAutoMinPoolBytes);
    if (scar_checked_add_u64(&scr_t, plan_total_bytes) != 0 ||
        scar_checked_add_u64(&req_after_scr, min_lru_keep) != 0) {
        return false;
    }
    const uint64_t avail_t = scar_qw4_calc_moe_lru_auto_cap_bytes(
        rwss_bytes, 1, eng->moe_direct_io_active ? 1 : 0,
        (uint64_t)eng->qw4_zc.total_window_bytes(), state_bytes, scr_t);
    if (avail_t < req_after_scr) return false;
    if (pol.want_alias_slab && !qw4_lru_can_alias_for_avail(pol, sz, avail_t - sz.slab_deduct_bytes)) {
        return false;
    }
    return true;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_open_alloc_pools(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t total_scratch_bytes
) {
    if (eng == nullptr || pol == nullptr || h == nullptr) return -1;
    if (!eng->moe_lru_enabled) return 0;
    if (eng->lru == nullptr) return -1;
    const Qw4MtlLruSizing& sz = eng->lru->sizing;
    MTLResourceOptions shr = MTLResourceStorageModeShared;

    uint64_t pool_avail = 0ULL;
    if (pol->has_explicit_budget) {
        const uint64_t req_bytes = pol->eff_budget_mb << 20;
        pool_avail = (req_bytes > sz.slab_deduct_bytes) ? (req_bytes - sz.slab_deduct_bytes) : 0ULL;
    } else {
        const uint64_t avail = scar_qw4_calc_moe_lru_auto_cap_bytes(
            rwss_bytes, 1, eng->moe_direct_io_active ? 1 : 0,
            (uint64_t)eng->qw4_zc.total_window_bytes(), state_bytes, total_scratch_bytes);
        pool_avail = (avail > sz.slab_deduct_bytes) ? (avail - sz.slab_deduct_bytes) : 0ULL;
    }

    uint32_t pool_slots = 0u, num_pools = 0u;
    if (!qw4_lru_compute_pool_geom(*pol, sz, pool_avail, &pool_slots, &num_pools)) return -1;

    uint64_t total_pool_bytes = 0ULL;
    uint32_t rem_slots = pool_slots;
    for (uint32_t p = 0u; p < num_pools; ++p) {
        const uint32_t p_slots = (rem_slots > sz.slots_per_pool) ? sz.slots_per_pool : rem_slots;
        size_t p_bytes_sz = 0u;
        if (scar_checked_mul_sz((size_t)p_slots, (size_t)sz.max_slot_stride, &p_bytes_sz) != 0 ||
            (uint64_t)p_bytes_sz > sz.max_single_pool || p_bytes_sz == 0u) {
            return -1;
        }
        eng->lru->moe_lru_pool_bufs[p] = [eng->device newBufferWithLength:(NSUInteger)p_bytes_sz options:shr];
        if (eng->lru->moe_lru_pool_bufs[p] == nil) return -1;
        eng->lru->moe_lru.pool_buf_bytes[p] = (uint64_t)p_bytes_sz;
        if (scar_checked_add_u64(&total_pool_bytes, (uint64_t)p_bytes_sz) != 0) return -1;
        rem_slots -= p_slots;
    }

    if (pol->want_alias_slab) {
        ScarQw4SlabAliasPlan final_plan = {};
        if (scar_qw4_plan_slab_alias(pool_slots, sz.slots_per_pool, num_pools,
                                     sz.max_slot_stride, sz.max_slab_bytes, sz.min_alias_keep, &final_plan) == 0) {
            (void)qw4_lru_init_slab_stream(
                eng, h,
                eng->lru->moe_lru_pool_bufs[final_plan.pool_idx[0]], (NSUInteger)final_plan.byte_off[0],
                eng->lru->moe_lru_pool_bufs[final_plan.pool_idx[1]], (NSUInteger)final_plan.byte_off[1],
                sz.slab_slots_sz, sz.warm_cnt_sz, sz.max_slab_bytes, &final_plan);
        }
    }

    const uint32_t W_max = std::min(pool_slots, std::min(h->num_experts, (uint32_t)SCAR_QW4_MOE_MAX_ASSIGN));
    if (W_max < sz.K_req) return -1;
    eng->lru->moe_lru_max_wave      = W_max;
    eng->lru->d_moe_active_slots[0] = [eng->device newBufferWithLength:(NSUInteger)(2u * (size_t)W_max * sizeof(ScarGpuMoeExpertSlot)) options:shr];
    eng->lru->d_moe_active_slots[1] = [eng->device newBufferWithLength:(NSUInteger)(2u * (size_t)W_max * sizeof(ScarGpuMoeExpertSlot)) options:shr];
    eng->lru->d_iota_k              = [eng->device newBufferWithLength:(NSUInteger)((size_t)SCAR_MOE_MAX_TOPK * sizeof(uint32_t)) options:shr];
    if (!eng->lru->d_moe_active_slots[0] || !eng->lru->d_moe_active_slots[1] || !eng->lru->d_iota_k) return -1;
    eng->lru->moe_miss_jobs.resize((size_t)W_max);
    eng->lru->moe_read_tasks.resize(2u * (size_t)W_max);
    eng->lru->moe_batch_plan = std::make_unique<Qw4MoeBatchPlan>();
    if (!eng->lru->moe_batch_plan) return -1;

    uint32_t* iota_p = static_cast<uint32_t*>([eng->lru->d_iota_k contents]);
    for (uint32_t k = 0u; k < (uint32_t)SCAR_MOE_MAX_TOPK; ++k) iota_p[k] = k;
    memset([eng->lru->d_moe_active_slots[0] contents], 0, 2u * (size_t)W_max * sizeof(ScarGpuMoeExpertSlot));
    memset([eng->lru->d_moe_active_slots[1] contents], 0, 2u * (size_t)W_max * sizeof(ScarGpuMoeExpertSlot));

    eng->lru->moe_lru.num_experts      = h->num_experts;
    eng->lru->moe_lru.pool_slots       = pool_slots;
    eng->lru->moe_lru.slots_per_pool   = sz.slots_per_pool;
    eng->lru->moe_lru.num_pools        = num_pools;
    eng->lru->moe_lru.slot_stride      = sz.max_slot_stride;
    eng->lru->moe_lru.pool_bytes       = total_pool_bytes;
    eng->lru->moe_lru.cur_pin_epoch    = 0ULL;
    eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
    eng->lru->moe_lru.cache_hits       = 0ULL;
    eng->lru->moe_lru.cache_misses     = 0ULL;
    eng->lru->moe_lru.cache_evictions  = 0ULL;

    uint32_t s_cap = 0u, m_cap = 0u, g_cap = 0u;
    scar_qw4_calc_s3fifo_caps(pool_slots, (uint64_t)sz.moe_keys_sz, &s_cap, &m_cap, &g_cap);
    eng->lru->moe_lru.s_head = kQw4LruEmpty; eng->lru->moe_lru.s_tail = kQw4LruEmpty;
    eng->lru->moe_lru.s_len  = 0u;           eng->lru->moe_lru.s_cap  = s_cap;
    eng->lru->moe_lru.m_head = kQw4LruEmpty; eng->lru->moe_lru.m_tail = kQw4LruEmpty;
    eng->lru->moe_lru.m_len  = 0u;           eng->lru->moe_lru.m_cap  = m_cap;
    eng->lru->moe_lru.g_cap  = g_cap;        eng->lru->moe_lru.g_head = 0u;

    eng->lru->moe_lru.free_stack.resize((size_t)pool_slots);
    for (uint32_t i = 0u; i < pool_slots; ++i) {
        eng->lru->moe_lru.free_stack[i] = (pool_slots - 1u) - i;
    }
    eng->lru->moe_lru.expert_to_slot.assign(sz.total_keys_sz, kQw4LruEmpty);
    eng->lru->moe_lru.slot_to_expert.assign((size_t)pool_slots, kQw4LruEmpty);
    eng->lru->moe_lru.prev_slot.assign((size_t)pool_slots, kQw4LruEmpty);
    eng->lru->moe_lru.next_slot.assign((size_t)pool_slots, kQw4LruEmpty);
    eng->lru->moe_lru.slot_queue.assign((size_t)pool_slots, 0u);
    eng->lru->moe_lru.slot_freq.assign((size_t)pool_slots, 0u);
    eng->lru->moe_lru.slot_pin_epoch.assign((size_t)pool_slots, 0ULL);
    eng->lru->moe_lru.slot_gu_pad.assign((size_t)pool_slots, 0u);
    eng->lru->moe_lru.ghost_ring.assign((size_t)g_cap, kQw4LruEmpty);
    eng->lru->moe_lru.ghost_pos.assign(sz.total_keys_sz, kQw4LruEmpty);

    eng->lru->moe_shared_ev = [eng->device newSharedEvent];
    eng->lru->moe_ev_queue  = dispatch_queue_create("com.scar.qw4.moe.ev", DISPATCH_QUEUE_SERIAL);
    if (eng->lru->moe_shared_ev == nil || eng->lru->moe_ev_queue == nil) return -1;
    eng->lru->moe_ev_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eng->lru->moe_ev_queue];
    if (eng->lru->moe_ev_listener == nil) return -1;
    eng->lru->moe_ev_waiter = std::make_shared<Qw4SharedEventWaiter>();
    eng->lru->moe_ev_val = 0ULL;
    return 0;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_close(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return;
    if (eng->lru != nullptr) {
        eng->lru->moe_prefetch_cancel.store(1, std::memory_order_relaxed);
        if (eng->lru->moe_prefetch_queue != nil) {
            dispatch_sync(eng->lru->moe_prefetch_queue, ^{});
        }
        @autoreleasepool {
            qw4_metal_lru_release_slab_stream(eng, nullptr);
            for (uint32_t st = 0u; st < 2u; ++st) {
                eng->lru->d_moe_active_slots[st] = nil;
            }
            for (uint32_t p = 0u; p < (uint32_t)SCAR_METAL_MOE_MAX_POOLS; ++p) {
                eng->lru->moe_lru_pool_bufs[p] = nil;
            }
            eng->lru->d_iota_k = nil;
            eng->lru->moe_miss_jobs.clear();
            eng->lru->moe_read_tasks.clear();
            eng->lru->moe_batch_plan.reset();
            eng->lru->moe_lru_max_wave = 0u;
            eng->lru->moe_shared_ev = nil;
            eng->lru->moe_ev_listener = nil;
            if (eng->lru->moe_ev_queue != nil) {
                dispatch_sync(eng->lru->moe_ev_queue, ^{});
                eng->lru->moe_ev_queue = nil;
            }
            eng->lru->moe_ev_waiter.reset();
            eng->lru->moe_lru.clear();
        }
        delete eng->lru;
        eng->lru = nullptr;
    }
    eng->moe_lru_enabled = false;
    eng->moe_slab_stream_enabled = false;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_reset_pins(ScarQw4MetalEngine* eng) {
    if (eng != nullptr && eng->lru != nullptr) {
        eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
    }
}

SCAR_MTL_INTERNAL void qw4_metal_lru_fill_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats) {
    if (eng == nullptr || out_stats == nullptr || !eng->moe_lru_enabled || eng->lru == nullptr) return;
    out_stats->pool_slots       = eng->lru->moe_lru.pool_slots;
    out_stats->pool_bytes       = eng->lru->moe_lru.pool_bytes;
    out_stats->slot_stride      = eng->lru->moe_lru.slot_stride;
    out_stats->cache_hits       = eng->lru->moe_lru.cache_hits;
    out_stats->cache_misses     = eng->lru->moe_lru.cache_misses;
    out_stats->cache_evictions  = eng->lru->moe_lru.cache_evictions;
    out_stats->num_pools        = eng->lru->moe_lru.num_pools;
    out_stats->direct_io_active = eng->moe_direct_io_active ? 1u : 0u;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_sync_event_on_fail(ScarQw4MetalEngine* eng) {
    if (eng == nullptr || eng->lru == nullptr) return;
    eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
    if (eng->lru->moe_shared_ev != nil) {
        uint64_t sv = eng->lru->moe_shared_ev.signaledValue;
        if (sv > eng->lru->moe_ev_val) eng->lru->moe_ev_val = sv;
    }
}

SCAR_MTL_INTERNAL int qw4_metal_lru_decode_layer(
    ScarQw4MetalEngine* eng,
    uint32_t l,
    Qw4MtlLayer& ly,
    uint32_t K,
    id<MTLBuffer> norm_in,
    __strong id<MTLCommandBuffer>& cmd,
    __strong id<MTLComputeCommandEncoder>& enc,
    __strong id<MTLCommandBuffer>& prev_done,
    __strong id<MTLCommandBuffer>& in_flight_cmd,
    __strong id<MTLCommandBuffer>& hit_cmd,
    bool* io_committed_any_cb,
    uint32_t* out_k_eff,
    bool* out_use_decode_perm
) {
    if (eng == nullptr || eng->lru == nullptr || out_k_eff == nullptr || out_use_decode_perm == nullptr) return -1;
    const uint32_t D = eng->info.d_model;
    [enc endEncoding];
    enc = nil;

    if (qw4_commit_and_wait_moe_shared_event(
            eng, ly, norm_in, 1u, cmd, prev_done, in_flight_cmd, hit_cmd, io_committed_any_cb) != 0) {
        return -1;
    }

    uint32_t act_eids[SCAR_MOE_MAX_TOPK];
    uint32_t dec_perm[SCAR_MOE_MAX_TOPK];
    uint32_t k_eff = K;
    uint32_t h_cnt = 0u;
    if (qw4_moe_lru_partition_decode_layer(eng, l, ly, K, act_eids, dec_perm, &k_eff, &h_cnt) != 0) {
        return -1;
    }
    *out_k_eff = k_eff;
    *out_use_decode_perm = false;

    id<MTLBuffer> pb0 = eng->lru->moe_lru_pool_bufs[0];
    id<MTLBuffer> pb1 = (eng->lru->moe_lru_pool_bufs[1] != nil) ? eng->lru->moe_lru_pool_bufs[1] : eng->d_dummy;
    id<MTLBuffer> pb2 = (eng->lru->moe_lru_pool_bufs[2] != nil) ? eng->lru->moe_lru_pool_bufs[2] : eng->d_dummy;
    id<MTLBuffer> pb3 = (eng->lru->moe_lru_pool_bufs[3] != nil) ? eng->lru->moe_lru_pool_bufs[3] : eng->d_dummy;

    if (h_cnt > 0u && h_cnt < k_eff) {
        uint32_t* perm_p = static_cast<uint32_t*>([eng->d_moe_assign_dst[0] contents]);
        if (perm_p == nullptr) return -1;
        for (uint32_t k = 0u; k < k_eff; ++k) perm_p[k] = dec_perm[k];
        *out_use_decode_perm = true;

        const uint32_t m_cnt = k_eff - h_cnt;
        uint32_t h_t_gu = 1u, h_t_dn = 1u, h_s_gu = 0u, h_s_dn = 0u;
        bool h_b64_gu = false, h_b64_dn = false;
        if (qw4_moe_lru_load_expert_set(
                eng, l, ly, act_eids, h_cnt, true, 0u,
                &h_t_gu, &h_t_dn, &h_s_gu, &h_s_dn, &h_b64_gu, &h_b64_dn) != 0) {
            return -1;
        }
        id<MTLCommandBuffer> hcb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> hit_enc = (hcb != nil) ? [hcb computeCommandEncoder] : nil;
        if (hcb == nil || hit_enc == nil) return -1;
        qw4_encode_moe_decode_wave(
            eng, hit_enc, pb0, 0u, pb1, pb2, pb3,
            eng->lru->d_moe_active_slots[0], eng->lru->d_iota_k,
            D, ly.moe_inter, h_cnt, h_t_gu, h_t_dn, h_s_gu, h_s_dn, h_b64_gu, h_b64_dn,
            norm_in, 0u);
        [hit_enc endEncoding];
        hit_enc = nil;
        *io_committed_any_cb = true;
        [hcb commit];
        hit_cmd = hcb;

        uint32_t m_t_gu = 1u, m_t_dn = 1u, m_s_gu = 0u, m_s_dn = 0u;
        bool m_b64_gu = false, m_b64_dn = false;
        if (qw4_moe_lru_load_expert_set(
                eng, l, ly, act_eids + h_cnt, m_cnt, false, 1u,
                &m_t_gu, &m_t_dn, &m_s_gu, &m_s_dn, &m_b64_gu, &m_b64_dn) != 0) {
            return -1;
        }
        cmd = [eng->queue commandBuffer];
        enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
        if (cmd == nil || enc == nil) return -1;
        const NSUInteger miss_exp_off = (NSUInteger)((size_t)h_cnt * (size_t)D * sizeof(float));
        qw4_encode_moe_decode_wave(
            eng, enc, pb0, 0u, pb1, pb2, pb3,
            eng->lru->d_moe_active_slots[1], eng->lru->d_iota_k,
            D, ly.moe_inter, m_cnt, m_t_gu, m_t_dn, m_s_gu, m_s_dn, m_b64_gu, m_b64_dn,
            norm_in, miss_exp_off);
    } else {
        uint32_t eff_tiles_gu = 1u, eff_tiles_dn = 1u, eff_scar_gu = 0u, eff_scar_dn = 0u;
        bool eff_blk64_gu = false, eff_blk64_dn = false;
        if (k_eff > 0u) {
            if (qw4_moe_lru_load_expert_set(
                    eng, l, ly, act_eids, k_eff, true, 0u,
                    &eff_tiles_gu, &eff_tiles_dn, &eff_scar_gu, &eff_scar_dn,
                    &eff_blk64_gu, &eff_blk64_dn) != 0) {
                return -1;
            }
        }
        cmd = [eng->queue commandBuffer];
        enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
        if (cmd == nil || enc == nil) return -1;
        if (k_eff > 0u) {
            qw4_encode_moe_decode_wave(
                eng, enc, pb0, 0u, pb1, pb2, pb3,
                eng->lru->d_moe_active_slots[0], eng->lru->d_iota_k,
                D, ly.moe_inter, k_eff,
                eff_tiles_gu, eff_tiles_dn, eff_scar_gu, eff_scar_dn,
                eff_blk64_gu, eff_blk64_dn,
                norm_in, 0u);
        }
    }
    return 0;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_encode_layer_batch(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    uint32_t m_tok_off,
    uint32_t B_m,
    Qw4PrefillCbState& cbs
) {
    if (eng == nullptr || eng->lru == nullptr) return -1;
    const uint32_t prev_pin = eng->lru->moe_lru.pinned_layer_idx;
    eng->lru->moe_lru.pinned_layer_idx = layer_idx;
    int rc = qw4_metal_encode_layer_moe_lru_batch(eng, layer_idx, m_tok_off, B_m, cbs);
    eng->lru->moe_lru.pinned_layer_idx = prev_pin;
    return rc;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_prefill_super_chunk_layers(
    ScarQw4MetalEngine* eng,
    uint32_t S,
    uint64_t base_step,
    bool is_last_super,
    bool do_slab_warmup,
    bool skip_readout,
    uint32_t step_flags,
    Qw4PrefillCbState& cbs
) {
    if (eng == nullptr || eng->lru == nullptr) return -1;
    const uint32_t D     = eng->info.d_model;
    const uint32_t hc    = eng->info.hc_count;
    const uint32_t B_max = SCAR_QW4_PREFILL_MAX_BATCH;
    const uint32_t first_moe_l = qw4_find_next_moe_layer(eng, 0u);
    const bool use_slab_stream = eng->moe_slab_stream_enabled &&
        (S >= SCAR_QW4_SLAB_STREAM_MIN_S) && (first_moe_l != UINT32_MAX);

    id<MTLCommandBuffer> slab_cb[2] = {nil, nil};
    uint32_t slab_owner[2]          = {UINT32_MAX, UINT32_MAX};
    uint32_t moe_ord                = 0u;
    int rc = -1;
    eng->lru->moe_prefetch_cancel.store(0, std::memory_order_relaxed);

    if (use_slab_stream) {
        if (eng->lru->moe_slab_alias_plan.valid != 0) {
            eng->lru->moe_lru.acquire_slab_alias_slots(eng->lru->moe_slab_alias_plan);
        }
        if (qw4_slab_prefetch_dispatch_async(eng, first_moe_l, 0u) != 0) goto lru_chunk_fail;
    }

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4MtlLayer& ly = eng->layers[l];
        if (use_slab_stream) {
            for (uint32_t m_tok_off = 0u; m_tok_off < S; m_tok_off += B_max) {
                const uint32_t B_m = std::min(B_max, S - m_tok_off);
                const bool is_last_global_micro = (is_last_super && (m_tok_off + B_m >= S));
                qw4_metal_encode_layer_attn_batch(
                    eng, l, m_tok_off, B_m, base_step + (uint64_t)m_tok_off,
                    is_last_global_micro, step_flags, cbs.enc);
            }
            if (ly.has_moe) {
                const uint32_t raw_moe_win = (ly.moe_num_experts <= SCAR_QW4_MOE_COUNT_SORT_MAX_E) ? eng->moe_group_max_batch : B_max;
                const uint32_t cur_slot  = moe_ord & 1u;
                const uint32_t prev_slot = cur_slot ^ 1u;

                dispatch_sync(eng->lru->moe_prefetch_queue, ^{});
                if (qw4_slab_commit_and_build_slots(eng, ly, cur_slot) != 0) goto lru_chunk_fail;

                const uint32_t moe_win_max = qw4_cap_moe_win_for_x_col(eng, ly, raw_moe_win);
                if (moe_win_max == 0u) goto lru_chunk_fail;
                for (uint32_t w_off = 0u; w_off < S; ) {
                    const uint32_t B_w = qw4_next_moe_indirect_win(S, w_off, moe_win_max, B_max);
                    qw4_metal_encode_layer_moe_indirect_window(
                        eng, ly, w_off, B_w,
                        eng->lru->moe_slab_stream_bufs[cur_slot], eng->lru->moe_slab_stream_off[cur_slot],
                        eng->lru->d_moe_slab_slots[cur_slot], cur_slot, cbs.enc);
                    if (do_slab_warmup && eng->lru->d_moe_warm_cnt[cur_slot] != nil) {
                        ScarGpuQw4ElemParams wep = {};
                        wep.dim       = ly.moe_num_experts;
                        wep.group_dim = eng->moe_group_max_assign;
                        wep.mode      = SCAR_QW4_ELEM_MODE_MOE_WARM_COUNT;
                        wep.aux0      = (w_off == 0u) ? 0u : 1u;
                        const NSUInteger w_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [cbs.enc setComputePipelineState:eng->pso_elem_op];
                        [cbs.enc setBytes:&wep length:sizeof(wep) atIndex:0];
                        [cbs.enc setBuffer:eng->d_moe_assign_eid[cur_slot] offset:0 atIndex:1];
                        [cbs.enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                        [cbs.enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                        [cbs.enc setBuffer:eng->lru->d_moe_warm_cnt[cur_slot] offset:0 atIndex:4];
                        [cbs.enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                        [cbs.enc setBuffer:eng->d_moe_meta[cur_slot] offset:0 atIndex:6];
                        [cbs.enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(w_tg, 1, 1)];
                    }
                    w_off += B_w;
                }

                [cbs.enc endEncoding];
                cbs.enc = nil;
                cbs.committed_any_cb = true;
                [cbs.cmd commit];
                slab_cb[cur_slot]    = cbs.cmd;
                slab_owner[cur_slot] = l;
                cbs.cmd = nil;

                cbs.cmd = [eng->queue commandBuffer];
                cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
                if (cbs.cmd == nil || cbs.enc == nil) goto lru_chunk_fail;

                if (slab_cb[prev_slot] != nil) {
                    if (!qw4_drain_cb(slab_cb[prev_slot])) goto lru_chunk_fail;
                    if (do_slab_warmup && slab_owner[prev_slot] != UINT32_MAX) {
                        qw4_moe_slab_warmup_s3fifo(eng, slab_owner[prev_slot], prev_slot);
                    }
                    slab_owner[prev_slot] = UINT32_MAX;
                }

                const uint32_t next_moe_l = qw4_find_next_moe_layer(eng, l + 1u);
                if (next_moe_l != UINT32_MAX) {
                    if (qw4_slab_prefetch_dispatch_async(eng, next_moe_l, prev_slot) != 0) goto lru_chunk_fail;
                }
                moe_ord++;
            }
        } else {
            if (ly.has_moe) eng->lru->moe_lru.pinned_layer_idx = l;
            for (uint32_t m_tok_off = 0u; m_tok_off < S; m_tok_off += B_max) {
                const uint32_t B_m = std::min(B_max, S - m_tok_off);
                const bool is_last_global_micro = (is_last_super && (m_tok_off + B_m >= S));
                qw4_metal_encode_layer_attn_batch(
                    eng, l, m_tok_off, B_m, base_step + (uint64_t)m_tok_off,
                    is_last_global_micro, step_flags, cbs.enc);
                if (ly.has_moe && qw4_metal_encode_layer_moe_lru_batch(eng, l, m_tok_off, B_m, cbs) != 0) {
                    eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
                    goto lru_chunk_fail;
                }
            }
            eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
        }
    }

    if (!skip_readout) {
        const NSUInteger last_h_off = (NSUInteger)((size_t)(S - 1u) * (size_t)hc * (size_t)D * sizeof(float));
        qw4_encode_final_readout(eng, cbs.enc, eng->d_batch_h_state, last_h_off, base_step + (uint64_t)(S - 1u));
    }

    [cbs.enc endEncoding];
    cbs.enc = nil;
    cbs.committed_any_cb = true;
    rc = scar_metal_commit_and_wait_common(cbs.cmd, -1);
    cbs.cmd = nil;
    if (!qw4_drain_cb(cbs.hit_cmd)) rc = -1;
    if (!qw4_drain_cb(cbs.in_flight_cmd)) rc = -1;
    for (uint32_t di = 0u; di < 2u; ++di) {
        const uint32_t dslot = (moe_ord + di) & 1u;
        if (slab_cb[dslot] != nil) {
            if (!qw4_drain_cb(slab_cb[dslot])) rc = -1;
            if (rc == 0 && do_slab_warmup && slab_owner[dslot] != UINT32_MAX) {
                qw4_moe_slab_warmup_s3fifo(eng, slab_owner[dslot], dslot);
            }
            slab_owner[dslot] = UINT32_MAX;
        }
    }
    if (use_slab_stream && eng->lru->moe_slab_alias_plan.valid != 0) {
        eng->lru->moe_lru.release_slab_alias_slots(eng->lru->moe_slab_alias_plan);
    }
    if (rc == 0) return 0;

lru_chunk_fail:
    eng->lru->moe_lru.pinned_layer_idx = UINT32_MAX;
    eng->lru->moe_prefetch_cancel.store(1, std::memory_order_relaxed);
    if (eng->lru->moe_prefetch_queue != nil) {
        dispatch_sync(eng->lru->moe_prefetch_queue, ^{});
    }
    eng->lru->moe_prefetch_cancel.store(0, std::memory_order_relaxed);
    if (cbs.enc != nil) {
        [cbs.enc endEncoding];
        cbs.enc = nil;
    }
    (void)qw4_drain_cb(cbs.cmd);
    (void)qw4_drain_cb(cbs.prev_done);
    (void)qw4_drain_cb(cbs.hit_cmd);
    (void)qw4_drain_cb(cbs.in_flight_cmd);
    (void)qw4_drain_cb(slab_cb[0]);
    (void)qw4_drain_cb(slab_cb[1]);
    if (eng->lru->moe_slab_alias_plan.valid != 0) {
        eng->lru->moe_lru.release_slab_alias_slots(eng->lru->moe_slab_alias_plan);
    }
    qw4_metal_lru_sync_event_on_fail(eng);
    return -1;
}

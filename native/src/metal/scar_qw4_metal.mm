/*
 * native/src/metal/scar_qw4_metal.mm
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Apple Metal Zero-Copy Engine:
 *   - Multi-window Zero-Copy mmap <= min(maxBufferLength/2, 2 GiB) via ScarMetalZeroCopyFile
 *   - 100% Zero-Sync: single MTLCommandBuffer & single MTLComputeCommandEncoder per token
 *   - GPU-only MoE Top-K (K <= 8, Tsallis-1.5 sparse routing) via pre-indexed ScarGpuMoeExpertSlot[]
 *   - Exact Orthogonal-Adjoint Extended SC2DSCAR v2 Block-GEMV (E8 / E8-MS / D4 / INT4-B64,
 *     FWHT-64/512/1024, COL_SPIKE_FP16, 2-bit & INT4_SCAR)
 *   - Strictly O(1) persistent GPU state (DeltaNet + Transplanted SCache MH + .uscar v2)
 *   - CPU O(1) SCARENG1 lookup (posix_madvise RANDOM) -> 8 KiB shared upload before command buffer
 *   - .uscar v2 opened via single-fd MAP_SHARED mmap + bytesNoCopy for coherent < 1 ms GDPR 0x00 wipe
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC
 *   - Law-10 ARC teardown: release all cached MTLBuffer refs BEFORE zc.release_all() / munmap.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "scar_qw4_engine.h"
#include "scar_metal_loader.h"
#include "scar_operator_core.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <new>
#include <vector>

namespace {

static void scar_qw4_metal_anchor_symbol(void) {}

struct Qw4MtlMatSlot {
    bool                   present = false;
    id<MTLBuffer>          buf     = nil;
    NSUInteger             rel_off = 0u;
    ScarGpuBlockGemvParams gp      = {};
    uint32_t               rows    = 0u;
    uint32_t               cols    = 0u;

    void clear() {
        present = false;
        buf     = nil;
        rel_off = 0u;
        memset(&gp, 0, sizeof(gp));
        rows = 0u;
        cols = 0u;
    }
};

struct Qw4MtlRawSlot {
    bool          present = false;
    id<MTLBuffer> buf     = nil;
    NSUInteger    rel_off = 0u;
    uint32_t      rows    = 0u;
    uint32_t      cols    = 0u;

    void clear() {
        present = false;
        buf     = nil;
        rel_off = 0u;
        rows    = 0u;
        cols    = 0u;
    }
};

struct Qw4MtlLayer {
    bool     has_deltanet = false;
    bool     has_scache   = false;
    bool     has_hc       = false;
    bool     has_ple      = false;
    bool     has_moe      = false;
    uint32_t hc_lowrank   = 0u;

    /* Norms & Hyper-Connections */
    Qw4MtlRawSlot input_norm;
    Qw4MtlRawSlot post_attn_norm;
    Qw4MtlRawSlot hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    Qw4MtlRawSlot hc_mlp_norm, hc_mlp_down, hc_mlp_up, hc_mlp_inject;

    /* DeltaNet */
    Qw4MtlMatSlot dn_in_qkv, dn_in_z, dn_in_a, dn_in_b, dn_out_proj;
    Qw4MtlRawSlot dn_conv1d, dn_a_log, dn_dt_bias, dn_norm;
    uint32_t dn_num_k_heads = 0u;
    uint32_t dn_num_v_heads = 0u;
    uint32_t dn_k_dim       = 0u;
    uint32_t dn_v_dim       = 0u;
    uint32_t dn_conv_k      = 0u;
    uint32_t dn_qkv_total   = 0u;

    /* Transplanted QSA -> Sovereign Native GQA SCache MH O(1) */
    Qw4MtlMatSlot qsa_q, qsa_k, qsa_v, qsa_o;
    Qw4MtlRawSlot qsa_q_norm, qsa_k_norm;
    uint32_t qsa_o_in     = 0u;
    uint32_t qsa_kv_out   = 0u;
    uint32_t qsa_has_gate = 0u;
    uint32_t qsa_hd       = 0u;
    uint32_t qsa_n_q      = 0u;
    uint32_t qsa_n_kv     = 0u;
    uint32_t qsa_sub_d    = 0u;
    uint32_t qsa_h_kv_sub = 0u;

    /* MoE */
    struct Qw4MoeLruExpertMeta {
        size_t               gu_file_off = 0u;
        size_t               dn_file_off = 0u;
        uint32_t             gu_byte_len = 0u;
        uint32_t             dn_byte_len = 0u;
        ScarGpuMoeExpertSlot gu_slot     = {};
        ScarGpuMoeExpertSlot dn_slot     = {};
    };
    Qw4MtlRawSlot moe_gate, moe_shared_gate;
    bool          moe_slab_present    = false;
    id<MTLBuffer> moe_slab_buf        = nil;
    NSUInteger    moe_slab_rel_off    = 0u;
    id<MTLBuffer> moe_slots_buf       = nil; /* Full ZC: ScarGpuMoeExpertSlot[2*E] */
    Qw4MtlMatSlot moe_sh_mats[3];            /* Unified shared expert (gate, up, down) ZC in BOTH modes */
    std::vector<Qw4MoeLruExpertMeta> moe_lru_experts; /* LRU Mode: validated CPU metadata for E routed experts */
    uint32_t      moe_num_experts     = 0u;
    uint32_t      moe_has_shared      = 0u;
    uint32_t      moe_inter           = 0u;
    uint32_t      moe_sh_inter        = 0u;
    uint32_t      moe_max_tiles_gu    = 1u;
    uint32_t      moe_max_tiles_dn    = 1u;
    uint32_t      moe_max_scar_gu     = 0u;
    uint32_t      moe_max_scar_dn     = 0u;

    /* PLE / Engram (Layer 1) */
    Qw4MtlMatSlot ple_key_proj, ple_value_proj;
    Qw4MtlRawSlot ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    uint32_t      ple_conv_k        = 0u;
    uint32_t      ple_conv_dil      = 1u;
    uint32_t      ple_conv_ring_len = 0u;

    /* Strictly O(1) Per-Layer Persistent GPU State Buffers */
    id<MTLBuffer> dn_conv_ring = nil;
    uint32_t      dn_conv_pos  = 0u;
    id<MTLBuffer> dn_state_s   = nil;

    id<MTLBuffer> sc_w_fast     = nil;
    id<MTLBuffer> sc_ring_k     = nil;
    id<MTLBuffer> sc_ring_v     = nil;
    id<MTLBuffer> sc_ring_sal   = nil;
    id<MTLBuffer> sc_biorth_k   = nil;
    id<MTLBuffer> sc_biorth_v   = nil;
    id<MTLBuffer> sc_biorth_p   = nil;
    id<MTLBuffer> sc_biorth_sal = nil;
    id<MTLBuffer> sc_meta_buf   = nil; /* uint32_t[8]: ring_pos, ring_valid, biorth_count, as_uint(innov), evicted_flag */

    id<MTLBuffer> ple_conv_ring = nil;
    uint32_t      ple_conv_pos  = 0u;

    void clear_buffers() {
        input_norm.clear(); post_attn_norm.clear();
        hc_attn_norm.clear(); hc_attn_down.clear(); hc_attn_up.clear(); hc_attn_inject.clear();
        hc_mlp_norm.clear(); hc_mlp_down.clear(); hc_mlp_up.clear(); hc_mlp_inject.clear();
        dn_in_qkv.clear(); dn_in_z.clear(); dn_in_a.clear(); dn_in_b.clear(); dn_out_proj.clear();
        dn_conv1d.clear(); dn_a_log.clear(); dn_dt_bias.clear(); dn_norm.clear();
        qsa_q.clear(); qsa_k.clear(); qsa_v.clear(); qsa_o.clear();
        qsa_q_norm.clear(); qsa_k_norm.clear();
        moe_gate.clear(); moe_shared_gate.clear();
        moe_slab_present = false;
        moe_slab_buf = nil; moe_slots_buf = nil;
        moe_sh_mats[0].clear(); moe_sh_mats[1].clear(); moe_sh_mats[2].clear();
        moe_lru_experts.clear();
        ple_key_proj.clear(); ple_value_proj.clear();
        ple_conv1d.clear(); ple_norm_key.clear(); ple_norm_query.clear(); ple_norm_conv.clear();
        dn_conv_ring = nil; dn_state_s = nil;
        sc_w_fast = nil; sc_ring_k = nil; sc_ring_v = nil; sc_ring_sal = nil;
        sc_biorth_k = nil; sc_biorth_v = nil; sc_biorth_p = nil; sc_biorth_sal = nil;
        sc_meta_buf = nil;
        ple_conv_ring = nil;
    }
};

static inline uint32_t qw4_gemv_num_tiles(const ScarGpuBlockGemvParams& gp) {
    uint32_t tw = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? gp.fwht_width : 64u;
    return (gp.blocks_per_row << 6) / tw;
}

static int qw4_bind_mtl_mat(
    const ScarMetalZeroCopyFile* zc,
    size_t file_off,
    size_t blen,
    uint32_t desc_rows,
    uint32_t desc_cols,
    uint32_t exp_rows,
    uint32_t exp_cols,
    int verify_crc,
    Qw4MtlMatSlot* out_slot
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || out_slot == nullptr) return -1;
    if (out_slot->present) return -1; /* duplicate descriptor */
    if (desc_rows == 0u || desc_cols == 0u) return -1;
    const uint8_t* ptr = static_cast<const uint8_t*>(zc->mmap_ptr) + file_off;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(ptr, blen, verify_crc, &bv) != 0) return -1;
    if (bv.rows != desc_rows || bv.cols != desc_cols) return -1;
    if ((exp_rows != 0u && bv.rows != exp_rows) || (exp_cols != 0u && bv.cols != exp_cols)) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(&bv, &gp) != 0) return -1;
    id<MTLBuffer> mb = nil;
    NSUInteger roff = 0u;
    if (scar_metal_zc_resolve(zc, file_off, blen, &mb, &roff) != 0) return -1;
    out_slot->present = true;
    out_slot->buf     = mb;
    out_slot->rel_off = roff;
    out_slot->gp      = gp;
    out_slot->rows    = bv.rows;
    out_slot->cols    = bv.cols;
    return 0;
}

static int qw4_bind_mtl_raw(
    const ScarMetalZeroCopyFile* zc,
    size_t file_off,
    size_t blen,
    uint32_t rows,
    uint32_t cols,
    size_t elem_sz,
    Qw4MtlRawSlot* out_slot
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || out_slot == nullptr) return -1;
    if (out_slot->present) return -1; /* duplicate descriptor */
    size_t need = 0u;
    if (rows == 0u || cols == 0u ||
        scar_checked_mul3_sz((size_t)rows, (size_t)cols, elem_sz, &need) != 0 || need != blen) {
        return -1;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(zc->mmap_ptr) + file_off;
    uint64_t rc = (uint64_t)rows * (uint64_t)cols;
    if (elem_sz == sizeof(float)) {
        for (uint64_t i = 0ULL; i < rc; ++i) {
            float v = scar_bits_to_f32(scar_ld_le32(ptr + (size_t)(i * 4ULL)));
            if (!scar_isfinite_f32(v)) return -1;
        }
    } else if (elem_sz == 2u) {
        for (uint64_t i = 0ULL; i < rc; ++i) {
            uint16_t h = scar_ld_le16(ptr + (size_t)(i * 2ULL));
            if ((h & 0x7C00u) == 0x7C00u) return -1;
        }
    }
    id<MTLBuffer> mb = nil;
    NSUInteger roff = 0u;
    if (scar_metal_zc_resolve(zc, file_off, blen, &mb, &roff) != 0) return -1;
    out_slot->present = true;
    out_slot->buf     = mb;
    out_slot->rel_off = roff;
    out_slot->rows    = rows;
    out_slot->cols    = cols;
    return 0;
}

static constexpr uint32_t kQw4LruEmpty = 0xFFFFFFFFu;

struct Qw4MoeLruCache {
    uint32_t              num_experts     = 0u;
    uint32_t              pool_slots      = 0u;
    uint64_t              slot_stride     = 0ULL;
    uint64_t              pool_bytes      = 0ULL;
    uint32_t              lru_head        = kQw4LruEmpty;
    uint32_t              lru_tail        = kQw4LruEmpty;
    uint64_t              cache_hits      = 0ULL;
    uint64_t              cache_misses    = 0ULL;
    uint64_t              cache_evictions = 0ULL;
    std::vector<uint32_t> expert_to_slot; /* [num_layers * num_experts] -> pool slot or kQw4LruEmpty */
    std::vector<uint32_t> slot_to_expert; /* [pool_slots] -> flat key or kQw4LruEmpty */
    std::vector<uint32_t> prev_slot;      /* intrusive doubly-linked list prev */
    std::vector<uint32_t> next_slot;      /* intrusive doubly-linked list next */

    void clear() {
        num_experts = 0u; pool_slots = 0u; slot_stride = 0ULL; pool_bytes = 0ULL;
        lru_head = kQw4LruEmpty; lru_tail = kQw4LruEmpty;
        cache_hits = 0ULL; cache_misses = 0ULL; cache_evictions = 0ULL;
        expert_to_slot.clear(); slot_to_expert.clear();
        prev_slot.clear(); next_slot.clear();
    }

    void move_to_head(uint32_t s) {
        if (s == lru_head || pool_slots <= 1u) return;
        uint32_t p = prev_slot[s];
        uint32_t n = next_slot[s];
        if (p != kQw4LruEmpty) next_slot[p] = n;
        if (n != kQw4LruEmpty) prev_slot[n] = p;
        if (s == lru_tail) lru_tail = p;
        prev_slot[s] = kQw4LruEmpty;
        next_slot[s] = lru_head;
        if (lru_head != kQw4LruEmpty) prev_slot[lru_head] = s;
        lru_head = s;
        if (lru_tail == kQw4LruEmpty) lru_tail = s;
    }
};

} /* namespace */

struct ScarQw4MetalEngine {
    ScarQw4EngineConfig   cfg  = {};
    ScarQw4ModelInfo      info = {};

    id<MTLDevice>         device = nil;
    id<MTLCommandQueue>   queue  = nil;
    id<MTLLibrary>        lib    = nil;

    /* Compute pipelines */
    id<MTLComputePipelineState> pso_embed         = nil;
    id<MTLComputePipelineState> pso_prep_tiles    = nil;
    id<MTLComputePipelineState> pso_prep_scar     = nil;
    id<MTLComputePipelineState> pso_block_gemv    = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv  = nil;
    id<MTLComputePipelineState> pso_moe_route     = nil;
    id<MTLComputePipelineState> pso_dn_conv       = nil;
    id<MTLComputePipelineState> pso_dn_recur      = nil;
    id<MTLComputePipelineState> pso_scache_mh     = nil;
    id<MTLComputePipelineState> pso_engram_fuse   = nil;
    id<MTLComputePipelineState> pso_elem_op       = nil;
    id<MTLComputePipelineState> pso_sample        = nil;
    id<MTLComputePipelineState> pso_uscar_query   = nil;

    /* Zero-Copy weight & optional .uscar v2 files */
    ScarMetalZeroCopyFile qw4_zc;
    ScarQw4View           qw4_view = {};

    bool                  has_engram = false;
    bool                  any_ple    = false;
    ScarMmapView          eng_mm     = {nullptr, 0u, -1, 0};
    ScarEngramView        eng_view   = {};

    bool                  has_bpe  = false;
    ScarMmapView          bpe_mm   = {nullptr, 0u, -1, 0};
    ScarBpeView           bpe_view = {};

    bool                  has_uscar         = false;
    ScarMmapView          uscar_rw_mm       = {nullptr, 0u, -1, 0};
    size_t                uscar_aligned_len = 0u;
    UScarHeaderV2         uscar_hdr         = {};
    id<MTLBuffer>         uscar_buf         = nil;

    /* Constant canonical LUTs uploaded once */
    id<MTLBuffer>         d_e8_lut  = nil;
    id<MTLBuffer>         d_d4_lut  = nil;
    id<MTLBuffer>         d_signs64 = nil;
    id<MTLBuffer>         d_dummy   = nil; /* 64 B dummy buffer for optional unused bindings */

    /* Global model tensors */
    Qw4MtlMatSlot         embed_tokens;
    Qw4MtlRawSlot         final_norm;
    Qw4MtlRawSlot         final_hc_norm;
    Qw4MtlRawSlot         final_hc_down;
    Qw4MtlRawSlot         final_hc_up;
    bool                  has_final_hc     = false;
    uint32_t              final_hc_lowrank = 0u;
    Qw4MtlMatSlot         lm_head;
    std::vector<Qw4MtlLayer> layers;

    /* Strictly O(1) persistent global state */
    id<MTLBuffer>         d_h_state       = nil; /* [hc_count * D] */
    id<MTLBuffer>         d_recent_tokens = nil; /* [SCAR_QW4_RECENT_RING_CAP] uint32_t */
    uint32_t              recent_pos      = 0u;
    uint32_t              recent_len      = 0u;
    uint32_t              ple_tok_hist[3] = {0u, 0u, 0u};
    uint64_t              step_idx        = 0ULL;
    uint64_t              state_bytes     = 0ULL;
    uint64_t              init_state_bytes = 0ULL;
    bool                  state_poisoned  = false; /* Set on mid-token CB failure in LRU mode; cleared by reset_state */

    /* Optional Budgeted MoE Expert LRU Cache (for 16 GB Macs running >12 GB MoE models) */
    bool                  moe_lru_enabled    = false;
    Qw4MoeLruCache        moe_lru;
    id<MTLBuffer>         moe_lru_pool_buf   = nil; /* Fixed <= min(2 GiB, maxBuf/2) shared GPU expert pool */
    id<MTLBuffer>         d_moe_active_slots = nil; /* ScarGpuMoeExpertSlot[2 * SCAR_MOE_MAX_TOPK] */
    id<MTLBuffer>         d_iota_k           = nil; /* uint32_t[SCAR_MOE_MAX_TOPK] = {0..7} */

    /* Pre-allocated fixed GPU scratch (ZERO per-token allocations!) */
    uint32_t              gemv_scratch_stride = 0u;
    uint32_t              gemv_tile_stride    = 0u;
    id<MTLBuffer>         d_x_col_m   = nil; /* [8 * gemv_scratch_stride] */
    id<MTLBuffer>         d_x_col_e   = nil; /* [8 * gemv_scratch_stride] */
    id<MTLBuffer>         d_x_rot     = nil; /* [8 * gemv_scratch_stride] */
    id<MTLBuffer>         d_tile_e    = nil; /* [8 * gemv_tile_stride] */
    id<MTLBuffer>         d_z_scar    = nil; /* [8 * 64] */
    id<MTLBuffer>         d_z_e       = nil; /* [8 * 64] */

    id<MTLBuffer>         d_x_in      = nil; /* [D] */
    id<MTLBuffer>         d_x_norm    = nil; /* [D] */
    id<MTLBuffer>         d_sub_out   = nil; /* [D] */
    id<MTLBuffer>         d_h_tmp     = nil; /* [4 * D] */
    id<MTLBuffer>         d_hc_inj    = nil; /* [4] dedicated per-sublayer HC injection weights */
    id<MTLBuffer>         d_work_a    = nil;
    id<MTLBuffer>         d_work_b    = nil;
    id<MTLBuffer>         d_work_c    = nil;
    id<MTLBuffer>         d_work_d    = nil;
    id<MTLBuffer>         d_work_e    = nil;
    id<MTLBuffer>         d_work_sc   = nil; /* [D + 2*max_sc_kv_out + max_sc_hd + 2*SCAR_QW4_MAX_BIORTH_SLOTS^2] */
    id<MTLBuffer>         d_uscar_tmp = nil; /* [D] */
    id<MTLBuffer>         d_uscar_hits = nil; /* [1] uint32_t */
    id<MTLBuffer>         d_engram_cat = nil; /* [e_dim] */

    id<MTLBuffer>         d_moe_scores   = nil; /* [E] */
    id<MTLBuffer>         d_moe_topk_ids = nil; /* [8] */
    id<MTLBuffer>         d_moe_topk_w   = nil; /* [9]: topk_w[0..7] + shared_gate[8] */
    id<MTLBuffer>         d_moe_gu       = nil; /* [8 * 2 * max_inter] */
    id<MTLBuffer>         d_moe_act      = nil; /* [8 * max_inter] */
    id<MTLBuffer>         d_moe_exp_out  = nil; /* [8 * D] */
    id<MTLBuffer>         d_moe_sh_out   = nil; /* [D] */

    id<MTLBuffer>         d_logits      = nil; /* [V] */
    id<MTLBuffer>         d_logits_work = nil; /* [V] */
    id<MTLBuffer>         d_probs_work  = nil; /* [V] */
    id<MTLBuffer>         d_sample_meta = nil; /* [4] uint32_t */
};

static void qw4_encode_block_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlMatSlot& mat,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> y_buf,
    NSUInteger y_off
) {
    uint32_t n_tiles = qw4_gemv_num_tiles(mat.gp);
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = eng->gemv_scratch_stride;
    ep.group_dim = eng->gemv_tile_stride;
    ep.mode      = 0u;

    /* 1. Prep tiles */
    [enc setComputePipelineState:eng->pso_prep_tiles];
    [enc setBytes:&mat.gp length:sizeof(mat.gp) atIndex:0];
    [enc setBuffer:mat.buf offset:mat.rel_off atIndex:1];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:x_buf offset:x_off atIndex:4];
    [enc setBuffer:eng->d_signs64 offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:6];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:7];
    [enc setBuffer:eng->d_x_rot offset:0 atIndex:8];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:9];
    [enc setBytes:&ep length:sizeof(ep) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_prep_tiles), 1, 1)];

    /* 2. Prep scar & ref_e */
    uint32_t sr_tgs = (mat.gp.scar_rank > 0u) ? mat.gp.scar_rank : 1u;
    [enc setComputePipelineState:eng->pso_prep_scar];
    [enc setBytes:&mat.gp length:sizeof(mat.gp) atIndex:0];
    [enc setBuffer:mat.buf offset:mat.rel_off atIndex:1];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:5];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:6];
    [enc setBuffer:eng->d_z_scar offset:0 atIndex:7];
    [enc setBuffer:eng->d_z_e offset:0 atIndex:8];
    [enc setBytes:&ep length:sizeof(ep) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(sr_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_prep_scar, 128u), 1, 1)];

    /* 3. Block-GEMV rows */
    uint32_t row_tgs = std::min((mat.rows + 3u) / 4u, 32768u);
    [enc setComputePipelineState:eng->pso_block_gemv];
    [enc setBytes:&mat.gp length:sizeof(mat.gp) atIndex:0];
    [enc setBuffer:mat.buf offset:mat.rel_off atIndex:1];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_rot offset:0 atIndex:6];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:7];
    [enc setBuffer:eng->d_z_scar offset:0 atIndex:8];
    [enc setBuffer:eng->d_z_e offset:0 atIndex:9];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:11];
    [enc setBuffer:y_buf offset:y_off atIndex:12];
    [enc setBytes:&ep length:sizeof(ep) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

static void qw4_encode_moe_slot_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf,
    NSUInteger blob_off,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    uint32_t mode,      /* 1=moe_gate_up, 2=moe_down */
    uint32_t aux0,
    uint32_t n_slots,
    uint32_t max_tiles,
    uint32_t max_scar,
    uint32_t out_rows,
    uint32_t x_stride,
    uint32_t y_stride,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off
) {
    ScarGpuBlockGemvParams dummy_gp = {};
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = eng->gemv_scratch_stride;
    ep.group_dim = eng->gemv_tile_stride;
    ep.mode      = mode;
    ep.aux0      = aux0;
    ep.aux1      = x_stride;

    [enc setComputePipelineState:eng->pso_prep_tiles];
    [enc setBytes:&dummy_gp length:sizeof(dummy_gp) atIndex:0];
    [enc setBuffer:blob_buf offset:blob_off atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:0 atIndex:3];
    [enc setBuffer:x_buf offset:0 atIndex:4];
    [enc setBuffer:eng->d_signs64 offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:6];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:7];
    [enc setBuffer:eng->d_x_rot offset:0 atIndex:8];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:9];
    [enc setBytes:&ep length:sizeof(ep) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(max_tiles, n_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_prep_tiles), 1, 1)];

    uint32_t sr_tgs = (max_scar > 0u) ? max_scar : 1u;
    [enc setComputePipelineState:eng->pso_prep_scar];
    [enc setBytes:&dummy_gp length:sizeof(dummy_gp) atIndex:0];
    [enc setBuffer:blob_buf offset:blob_off atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:0 atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:5];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:6];
    [enc setBuffer:eng->d_z_scar offset:0 atIndex:7];
    [enc setBuffer:eng->d_z_e offset:0 atIndex:8];
    [enc setBytes:&ep length:sizeof(ep) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(sr_tgs, n_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_prep_scar, 128u), 1, 1)];

    ep.aux1 = y_stride;
    uint32_t row_tgs = std::min((out_rows + 3u) / 4u, 32768u);
    [enc setComputePipelineState:eng->pso_block_gemv];
    [enc setBytes:&dummy_gp length:sizeof(dummy_gp) atIndex:0];
    [enc setBuffer:blob_buf offset:blob_off atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:0 atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_rot offset:0 atIndex:6];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:7];
    [enc setBuffer:eng->d_z_scar offset:0 atIndex:8];
    [enc setBuffer:eng->d_z_e offset:0 atIndex:9];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:11];
    [enc setBuffer:y_buf offset:y_off atIndex:12];
    [enc setBytes:&ep length:sizeof(ep) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, n_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

static void qw4_encode_raw_f16_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t mode,      /* 0=raw, 1=c1_logistic, 2=c1_x_logistic, 3=2*c1_logistic */
    uint32_t use_alpha, /* 1 to apply 2^E pre-activation scaling by alpha */
    float alpha
) {
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = w.rows;
    ep.group_dim = w.cols;
    ep.mode      = mode;
    ep.aux0      = use_alpha;
    ep.alpha     = alpha;
    uint32_t row_tgs = std::min((w.rows + 3u) / 4u, 32768u);
    [enc setComputePipelineState:eng->pso_raw_f16_gemv];
    [enc setBuffer:w.buf offset:w.rel_off atIndex:0];
    [enc setBuffer:x_buf offset:0 atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

static void qw4_encode_moe_shared_expert(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in
) {
    if (ly.moe_has_shared == 0u) return;
    if (ly.moe_shared_gate.present) {
        qw4_encode_raw_f16_gemv(eng, enc, ly.moe_shared_gate, norm_in,
                                eng->d_moe_topk_w, 8u * sizeof(float), 1u, 0u, 1.0f);
    }
    qw4_encode_block_gemv(eng, enc, ly.moe_sh_mats[0], norm_in, 0u, eng->d_moe_gu, 0u);
    qw4_encode_block_gemv(eng, enc, ly.moe_sh_mats[1], norm_in, 0u, eng->d_moe_gu,
                          (NSUInteger)((size_t)ly.moe_sh_inter * sizeof(float)));
    {
        ScarGpuQw4ElemParams ep = {};
        ep.dim  = ly.moe_sh_inter;
        ep.mode = 1u;
        NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
        [enc setComputePipelineState:eng->pso_elem_op];
        [enc setBytes:&ep length:sizeof(ep) atIndex:0];
        [enc setBuffer:eng->d_moe_gu offset:0 atIndex:1];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
        [enc setBuffer:eng->d_moe_act offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.moe_sh_inter + e_tg - 1u) / e_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
    }
    qw4_encode_block_gemv(eng, enc, ly.moe_sh_mats[2], eng->d_moe_act, 0u, eng->d_moe_sh_out, 0u);
}

/* Advise POSIX_MADV_RANDOM strictly on page-aligned interior byte ranges of routed MoE slabs
 * that do NOT overlap any attached Zero-Copy bytesNoCopy window (never MADV_DONTNEED/MADV_FREE). */
static void qw4_madvise_routed_slabs_random(
    const ScarMetalZeroCopyFile* zc,
    const std::vector<ScarMetalZcSpan>& slab_ranges
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || zc->page_sz == 0u) return;
    const size_t page_sz = zc->page_sz;
    uint8_t* base_u8 = static_cast<uint8_t*>(zc->mmap_ptr);
    for (const ScarMetalZcSpan& r : slab_ranges) {
        if (r.len == 0u || r.off > zc->file_len || r.len > zc->file_len - r.off) continue;
        const size_t raw_end = r.off + r.len;
        if (r.off > SIZE_MAX - (page_sz - 1u)) continue;
        size_t s_start = ((r.off + page_sz - 1u) / page_sz) * page_sz;
        size_t s_end   = (raw_end / page_sz) * page_sz;
        if (s_end <= s_start) continue;

        /* Subtract all attached bytesNoCopy windows (sorted by increasing end_off) */
        size_t cur = s_start;
        for (const ScarMetalZcWindow& w : zc->windows) {
            if (w.end_off <= cur) continue;
            if (w.start_off >= s_end) break;
            if (w.start_off > cur) {
                const size_t adv_end = (w.start_off < s_end) ? w.start_off : s_end;
                if (adv_end > cur) {
                    (void)posix_madvise(static_cast<void*>(base_u8 + cur), adv_end - cur, POSIX_MADV_RANDOM);
                }
            }
            if (w.end_off >= s_end) {
                cur = s_end;
                break;
            }
            if (w.end_off > cur) cur = w.end_off;
        }
        if (cur < s_end) {
            (void)posix_madvise(static_cast<void*>(base_u8 + cur), s_end - cur, POSIX_MADV_RANDOM);
        }
    }
}

/* Two-pass O(1) pin-safe LRU fetch for one MoE layer's Top-K routed experts.
 * Pass 1 validates every GPU-returned eid < E and promotes all cache hits to MRU head.
 * Pass 2 fills misses into lru_tail (guaranteed disjoint from Pass-1 hits since pool_slots >= K)
 * and rewrites d_moe_active_slots[0..2*K-1] for both hits and misses. */
static int qw4_moe_lru_resolve_layer(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    const Qw4MtlLayer& ly,
    uint32_t K
) {
    if (eng == nullptr || !eng->moe_lru_enabled || eng->qw4_zc.mmap_ptr == nullptr ||
        eng->moe_lru_pool_buf == nil || eng->d_moe_active_slots == nil || eng->d_moe_topk_ids == nil) {
        return -1;
    }
    Qw4MoeLruCache& lru = eng->moe_lru;
    if (K == 0u || K > (uint32_t)SCAR_MOE_MAX_TOPK || K > lru.pool_slots) return -1;
    if (ly.moe_num_experts == 0u || ly.moe_num_experts != lru.num_experts ||
        ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) {
        return -1;
    }

    const uint32_t* topk_ids = static_cast<const uint32_t*>([eng->d_moe_topk_ids contents]);
    ScarGpuMoeExpertSlot* act_slots = static_cast<ScarGpuMoeExpertSlot*>([eng->d_moe_active_slots contents]);
    uint8_t* pool_u8 = static_cast<uint8_t*>([eng->moe_lru_pool_buf contents]);
    const uint8_t* mmap_u8 = static_cast<const uint8_t*>(eng->qw4_zc.mmap_ptr);
    if (topk_ids == nullptr || act_slots == nullptr || pool_u8 == nullptr) return -1;

    uint32_t eids[SCAR_MOE_MAX_TOPK];
    uint32_t keys[SCAR_MOE_MAX_TOPK];

    /* Pass 1: validate GPU-returned eids and promote all cache hits to MRU head */
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t eid = topk_ids[k];
        if (eid >= ly.moe_num_experts) return -1;
        const uint64_t key64 = (uint64_t)layer_idx * (uint64_t)lru.num_experts + (uint64_t)eid;
        if (key64 >= (uint64_t)lru.expert_to_slot.size()) return -1;
        eids[k] = eid;
        keys[k] = (uint32_t)key64;
        const uint32_t s = lru.expert_to_slot[keys[k]];
        if (s != kQw4LruEmpty) {
            if (s >= lru.pool_slots) return -1;
            lru.move_to_head(s);
            lru.cache_hits++;
        }
    }

    /* Pass 2: admit misses into lru_tail (re-checking expert_to_slot for duplicate-eid safety) & populate active slots */
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t eid = eids[k];
        const uint32_t key = keys[k];
        const Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[eid];
        uint32_t s = lru.expert_to_slot[key];
        if (s == kQw4LruEmpty) {
            s = lru.lru_tail;
            if (s == kQw4LruEmpty || s >= lru.pool_slots) return -1;
            const uint32_t old_key = lru.slot_to_expert[s];
            if (old_key != kQw4LruEmpty && old_key >= lru.expert_to_slot.size()) return -1;
            const uint64_t slot_base64 = (uint64_t)s * lru.slot_stride;
            const uint64_t down_rel64  = SCAR_ALIGN64_U64((uint64_t)meta.gu_byte_len);
            if (meta.gu_byte_len == 0u || meta.dn_byte_len == 0u ||
                down_rel64 > lru.slot_stride ||
                (uint64_t)meta.dn_byte_len > lru.slot_stride - down_rel64 ||
                slot_base64 > lru.pool_bytes ||
                lru.slot_stride > lru.pool_bytes - slot_base64 ||
                slot_base64 + down_rel64 > (uint64_t)UINT32_MAX ||
                meta.gu_file_off > eng->qw4_zc.file_len ||
                (size_t)meta.gu_byte_len > eng->qw4_zc.file_len - meta.gu_file_off ||
                meta.dn_file_off > eng->qw4_zc.file_len ||
                (size_t)meta.dn_byte_len > eng->qw4_zc.file_len - meta.dn_file_off) {
                return -1;
            }
            /* All checks passed: commit eviction + pool copy + bijection update atomically */
            if (old_key != kQw4LruEmpty) {
                lru.expert_to_slot[old_key] = kQw4LruEmpty;
                lru.cache_evictions++;
            }
            memcpy(pool_u8 + (size_t)slot_base64,
                   mmap_u8 + meta.gu_file_off, (size_t)meta.gu_byte_len);
            memcpy(pool_u8 + (size_t)(slot_base64 + down_rel64),
                   mmap_u8 + meta.dn_file_off, (size_t)meta.dn_byte_len);
            lru.slot_to_expert[s]   = key;
            lru.expert_to_slot[key] = s;
            lru.cache_misses++;
            lru.move_to_head(s);
        }
        const uint64_t slot_base64 = (uint64_t)s * lru.slot_stride;
        const uint64_t down_rel64  = SCAR_ALIGN64_U64((uint64_t)meta.gu_byte_len);
        if (slot_base64 + down_rel64 > (uint64_t)UINT32_MAX) return -1;
        act_slots[k * 2u + 0u] = meta.gu_slot;
        act_slots[k * 2u + 0u].blob_rel_offset = (uint32_t)slot_base64;
        act_slots[k * 2u + 1u] = meta.dn_slot;
        act_slots[k * 2u + 1u].blob_rel_offset = (uint32_t)(slot_base64 + down_rel64);
    }
    return 0;
}

static void qw4_encode_rms_2e(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    const Qw4MtlRawSlot* w_opt,
    uint32_t num_groups,
    uint32_t group_dim,
    uint32_t per_group_w,
    uint32_t add_one_w,
    id<MTLBuffer> out_buf
) {
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = group_dim;
    ep.num_groups = num_groups;
    ep.group_dim  = per_group_w;
    ep.mode       = 0u;
    ep.aux0       = (w_opt != nullptr && w_opt->present) ? 1u : 0u;
    ep.aux1       = add_one_w;
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:x_buf offset:0 atIndex:1];
    if (ep.aux0 != 0u) [enc setBuffer:w_opt->buf offset:w_opt->rel_off atIndex:2];
    else               [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:out_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_elem_op), 1, 1)];
}

/* Unified Qwen4MoeTextGatedResidual encoder for ALL 81 HC blocks (attn_hc, mlp_hc, and root FINAL_HC).
 * Preserves d_h_state intact; outputs out_mixed[D] and optional out_inj_opt[4]. */
static void qw4_encode_hc_mix_input(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& hc_norm,
    const Qw4MtlRawSlot& hc_down,
    const Qw4MtlRawSlot& hc_up,
    const Qw4MtlRawSlot* hc_inject_opt,
    id<MTLBuffer> out_mixed,
    id<MTLBuffer> out_inj_opt
) {
    uint32_t D = eng->info.d_model;
    qw4_encode_rms_2e(eng, enc, eng->d_h_state, &hc_norm, 4u, D, 1u, 1u, eng->d_h_tmp);
    qw4_encode_raw_f16_gemv(eng, enc, hc_down, eng->d_h_tmp, eng->d_work_a, 0u, 2u, 1u, 0.25f);
    qw4_encode_raw_f16_gemv(eng, enc, hc_up,   eng->d_work_a, eng->d_work_c, 0u, 0u, 0u, 1.0f);
    if (hc_inject_opt != nullptr && hc_inject_opt->present && out_inj_opt != nil) {
        qw4_encode_raw_f16_gemv(eng, enc, *hc_inject_opt, eng->d_h_tmp, out_inj_opt, 0u, 3u, 1u, 0.25f);
    }
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = D;
    ep.num_groups = 4u;
    ep.mode       = 6u;
    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:eng->d_h_tmp offset:0 atIndex:1];
    [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:out_mixed offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
}

struct Qw4MetalSharedCtx {
    id<MTLDevice>               device           = nil;
    id<MTLCommandQueue>         queue            = nil;
    id<MTLLibrary>              lib              = nil;
    id<MTLComputePipelineState> pso_embed        = nil;
    id<MTLComputePipelineState> pso_prep_tiles   = nil;
    id<MTLComputePipelineState> pso_prep_scar    = nil;
    id<MTLComputePipelineState> pso_block_gemv   = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv = nil;
    id<MTLComputePipelineState> pso_moe_route    = nil;
    id<MTLComputePipelineState> pso_dn_conv      = nil;
    id<MTLComputePipelineState> pso_dn_recur     = nil;
    id<MTLComputePipelineState> pso_scache_mh    = nil;
    id<MTLComputePipelineState> pso_engram_fuse  = nil;
    id<MTLComputePipelineState> pso_elem_op      = nil;
    id<MTLComputePipelineState> pso_sample       = nil;
    id<MTLComputePipelineState> pso_uscar_query  = nil;
    bool                        ready            = false;
};

static const Qw4MetalSharedCtx* qw4_get_shared_metal_ctx(void) {
    static Qw4MetalSharedCtx* g_ctx = nullptr;
    static dispatch_once_t g_once;
    dispatch_once(&g_once, ^{
        @autoreleasepool {
            Qw4MetalSharedCtx* c = new (std::nothrow) Qw4MetalSharedCtx();
            if (c == nullptr) return;
            c->device = MTLCreateSystemDefaultDevice();
            if (c->device == nil) { delete c; return; }
            c->queue = [c->device newCommandQueue];
            if (c->queue == nil) { delete c; return; }
            NSArray<NSString*>* req = @[
                @"k_qw4_embed_lookup",
                @"k_qw4_gemv_prep_tiles",
                @"k_qw4_gemv_prep_scar",
                @"k_qw4_block_gemv",
                @"k_qw4_raw_f16_gemv",
                @"k_qw4_moe_route_tsallis15",
                @"k_qw4_deltanet_conv",
                @"k_qw4_deltanet_recur",
                @"k_qw4_scache_mh_step",
                @"k_qw4_engram_fuse",
                @"k_qw4_elem_op",
                @"k_qw4_tsallis15_sample",
                @"k_uscar_v2_query_o1"
            ];
            c->lib = scar_metal_load_library_common(
                c->device, (const void*)&scar_qw4_metal_anchor_symbol, "ScarQw4Metal", req);
            if (c->lib == nil) { delete c; return; }

            c->pso_embed        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_embed_lookup", "ScarQw4Metal");
            c->pso_prep_tiles   = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_gemv_prep_tiles", "ScarQw4Metal");
            c->pso_prep_scar    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_gemv_prep_scar", "ScarQw4Metal");
            c->pso_block_gemv   = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv", "ScarQw4Metal");
            c->pso_raw_f16_gemv = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_raw_f16_gemv", "ScarQw4Metal");
            c->pso_moe_route    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_moe_route_tsallis15", "ScarQw4Metal");
            c->pso_dn_conv      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_deltanet_conv", "ScarQw4Metal");
            c->pso_dn_recur     = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_deltanet_recur", "ScarQw4Metal");
            c->pso_scache_mh    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_mh_step", "ScarQw4Metal");
            c->pso_engram_fuse  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_engram_fuse", "ScarQw4Metal");
            c->pso_elem_op      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_elem_op", "ScarQw4Metal");
            c->pso_sample       = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_tsallis15_sample", "ScarQw4Metal");
            c->pso_uscar_query  = scar_metal_make_pso_common(c->device, c->lib, "k_uscar_v2_query_o1", "ScarQw4Metal");

            if (!c->pso_embed || !c->pso_prep_tiles || !c->pso_prep_scar || !c->pso_block_gemv ||
                !c->pso_raw_f16_gemv || !c->pso_moe_route || !c->pso_dn_conv || !c->pso_dn_recur ||
                !c->pso_scache_mh || !c->pso_engram_fuse || !c->pso_elem_op ||
                !c->pso_sample || !c->pso_uscar_query) {
                delete c;
                return;
            }
            c->ready = true;
            g_ctx = c;
        }
    });
    return (g_ctx != nullptr && g_ctx->ready) ? g_ctx : nullptr;
}

static int qw4_load_psos(ScarQw4MetalEngine* eng) {
    const Qw4MetalSharedCtx* c = qw4_get_shared_metal_ctx();
    if (c == nullptr) return -1;
    eng->device           = c->device;
    eng->queue            = c->queue;
    eng->lib              = c->lib;
    eng->pso_embed        = c->pso_embed;
    eng->pso_prep_tiles   = c->pso_prep_tiles;
    eng->pso_prep_scar    = c->pso_prep_scar;
    eng->pso_block_gemv   = c->pso_block_gemv;
    eng->pso_raw_f16_gemv = c->pso_raw_f16_gemv;
    eng->pso_moe_route    = c->pso_moe_route;
    eng->pso_dn_conv      = c->pso_dn_conv;
    eng->pso_dn_recur     = c->pso_dn_recur;
    eng->pso_scache_mh    = c->pso_scache_mh;
    eng->pso_engram_fuse  = c->pso_engram_fuse;
    eng->pso_elem_op      = c->pso_elem_op;
    eng->pso_sample       = c->pso_sample;
    eng->pso_uscar_query  = c->pso_uscar_query;
    return 0;
}

extern "C" {

int scar_qw4_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return (dev != nil) ? 1 : 0;
    }
}

int scar_qw4_metal_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
) {
    if (view == nullptr || in_x == nullptr || out_y == nullptr || view->base_ptr == nullptr) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(view, &gp) != 0) return -1;
    if (scar_byte_ranges_overlap(in_x, (size_t)gp.cols * sizeof(float), out_y, (size_t)gp.rows * sizeof(float))) {
        return -1;
    }

    int rc = -1;
    @autoreleasepool {
        ScarQw4MetalEngine tmp;
        if (qw4_load_psos(&tmp) != 0) return -1;
        id<MTLDevice> dev = tmp.device;
        id<MTLCommandQueue> q = tmp.queue;

        scar_ensure_global_luts();
        uint32_t padded_cols = gp.blocks_per_row << 6;
        uint32_t n_tiles = qw4_gemv_num_tiles(gp);
        tmp.gemv_scratch_stride = padded_cols;
        tmp.gemv_tile_stride    = n_tiles;

        MTLResourceOptions shr = MTLResourceStorageModeShared;
        id<MTLBuffer> b_blob = [dev newBufferWithBytes:view->base_ptr length:(NSUInteger)view->byte_len options:shr];
        id<MTLBuffer> b_x    = [dev newBufferWithBytes:in_x length:(NSUInteger)((size_t)gp.cols * sizeof(float)) options:shr];
        id<MTLBuffer> b_y    = [dev newBufferWithLength:(NSUInteger)((size_t)gp.rows * sizeof(float)) options:shr];
        tmp.d_e8_lut  = [dev newBufferWithBytes:scar_get_canonical_e8_lut() length:256u * 8u * sizeof(float) options:shr];
        tmp.d_d4_lut  = [dev newBufferWithBytes:scar_sci_get_default_d4_lut() length:256u * 4u * sizeof(float) options:shr];
        tmp.d_signs64 = [dev newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float) options:shr];
        tmp.d_dummy   = [dev newBufferWithLength:64u options:shr];
        tmp.d_x_col_m = [dev newBufferWithLength:(NSUInteger)((size_t)padded_cols * sizeof(float)) options:shr];
        tmp.d_x_col_e = [dev newBufferWithLength:(NSUInteger)((size_t)padded_cols * sizeof(int32_t)) options:shr];
        tmp.d_x_rot   = [dev newBufferWithLength:(NSUInteger)((size_t)padded_cols * sizeof(float)) options:shr];
        tmp.d_tile_e  = [dev newBufferWithLength:(NSUInteger)((size_t)n_tiles * sizeof(int32_t)) options:shr];
        tmp.d_z_scar  = [dev newBufferWithLength:64u * sizeof(float) options:shr];
        tmp.d_z_e     = [dev newBufferWithLength:64u * sizeof(int32_t) options:shr];

        if (!b_blob || !b_x || !b_y || !tmp.d_e8_lut || !tmp.d_d4_lut || !tmp.d_signs64 ||
            !tmp.d_dummy || !tmp.d_x_col_m || !tmp.d_x_col_e || !tmp.d_x_rot || !tmp.d_tile_e ||
            !tmp.d_z_scar || !tmp.d_z_e) {
            return -1;
        }

        Qw4MtlMatSlot mat;
        mat.present = true;
        mat.buf     = b_blob;
        mat.rel_off = 0u;
        mat.gp      = gp;
        mat.rows    = gp.rows;
        mat.cols    = gp.cols;

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        qw4_encode_block_gemv(&tmp, enc, mat, b_x, 0u, b_y, 0u);
        [enc endEncoding];
        if (scar_metal_commit_and_wait_common(cmd, -1) == 0) {
            memcpy(out_y, [b_y contents], (size_t)gp.rows * sizeof(float));
            rc = 0;
        }
    }
    return rc;
}

int scar_qw4_metal_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4MetalEngine** out_eng
) {
    if (out_eng == nullptr) return -1;
    *out_eng = nullptr;
    if (qw4_path == nullptr || qw4_path[0] == '\0') return -1;
    ScarQw4EngineConfig cfg;
    if (scar_qw4_validate_engine_config(cfg_opt, &cfg) != 0) return -1;

    ScarQw4MetalEngine* eng = new (std::nothrow) ScarQw4MetalEngine();
    if (eng == nullptr) return -1;
    eng->cfg = cfg;

    @autoreleasepool {
        if (qw4_load_psos(eng) != 0) goto fail;

        /* 1. Multi-window Zero-Copy mmap of SCARQW41 (Full ZC vs Auto/Forced Budgeted MoE Expert LRU Mode) */
        if (scar_metal_zc_mmap_open(qw4_path, false, &eng->qw4_zc) != 0) goto fail;
        if (scar_qw4_view_bind(static_cast<const uint8_t*>(eng->qw4_zc.mmap_ptr),
                               eng->qw4_zc.file_len, cfg.verify_crc ? 1 : 0, &eng->qw4_view) != 0) {
            goto fail;
        }
        const ScarQw4HeaderV1* h = &eng->qw4_view.hdr;
        if (h->num_layers == 0u || h->d_model == 0u || (h->d_model & 63u) != 0u || h->vocab_size == 0u) {
            goto fail;
        }

        /* Pass 1 (header-only scan, zero double scar_block_view_v6_bind):
         * Collect all_spans (Full ZC) and non_routed_spans (dense + shared experts only for LRU Mode),
         * plus uniform 64B-aligned routed expert-pair slot_stride across all MoE layers. */
        const uint8_t* base_u8 = static_cast<const uint8_t*>(eng->qw4_zc.mmap_ptr);
        std::vector<ScarMetalZcSpan> all_spans;
        std::vector<ScarMetalZcSpan> non_routed_spans;
        std::vector<ScarMetalZcSpan> routed_slab_spans;
        all_spans.reserve(h->num_descriptors);
        non_routed_spans.reserve(h->num_descriptors);
        uint32_t moe_slab_count  = 0u;
        uint64_t max_slot_stride = 0ULL;

        for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&eng->qw4_view, i, &td) != 0) goto fail;
            if (td.byte_len == 0u) continue;
            const size_t off  = (size_t)td.byte_offset;
            const size_t blen = (size_t)td.byte_len;
            all_spans.push_back({off, blen});

            if (td.layer_idx < h->num_layers &&
                td.sub_id == SCAR_QW4_SUB_MOE_SLAB &&
                td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
                ScarMoeSlabHeaderV1 sh_hdr;
                if (scar_qw4_validate_moe_slab(base_u8 + off, blen, &sh_hdr) != 0) goto fail;
                if (sh_hdr.num_experts == 0u || sh_hdr.num_experts != h->num_experts) goto fail;
                moe_slab_count++;
                routed_slab_spans.push_back({off, blen});

                std::vector<uint32_t> gu_lens(sh_hdr.num_experts, 0u);
                std::vector<uint32_t> dn_lens(sh_hdr.num_experts, 0u);
                const uint8_t* ep_tbl = base_u8 + off + sh_hdr.entries_offset;
                for (uint32_t ei = 0u; ei < sh_hdr.num_entries; ++ei) {
                    ScarMoeExpertEntry ent;
                    memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                    if (ent.proj_kind == 0u && ent.expert_id < sh_hdr.num_experts) {
                        gu_lens[ent.expert_id] = ent.byte_len;
                    } else if (ent.proj_kind == 1u && ent.expert_id < sh_hdr.num_experts) {
                        dn_lens[ent.expert_id] = ent.byte_len;
                    } else if (sh_hdr.has_shared && ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
                        if (ent.byte_len == 0u || (size_t)ent.rel_offset > blen ||
                            (size_t)ent.byte_len > blen - (size_t)ent.rel_offset ||
                            off > eng->qw4_zc.file_len - (size_t)ent.rel_offset) {
                            goto fail;
                        }
                        non_routed_spans.push_back({off + (size_t)ent.rel_offset, (size_t)ent.byte_len});
                    }
                }
                for (uint32_t e = 0u; e < sh_hdr.num_experts; ++e) {
                    if (gu_lens[e] == 0u || dn_lens[e] == 0u) goto fail;
                    uint64_t a_gu = 0ULL, a_dn = 0ULL, pair_sz = 0ULL;
                    if (scar_checked_align_pow2_u64((uint64_t)gu_lens[e], 64ULL, &a_gu) != 0 ||
                        scar_checked_align_pow2_u64((uint64_t)dn_lens[e], 64ULL, &a_dn) != 0) {
                        goto fail;
                    }
                    pair_sz = a_gu;
                    if (scar_checked_add_u64(&pair_sz, a_dn) != 0) {
                        goto fail;
                    }
                    if (pair_sz > max_slot_stride) max_slot_stride = pair_sz;
                }
            } else {
                non_routed_spans.push_back({off, blen});
            }
        }

        /* Strict fail-closed parsing of optional MoE LRU env overrides */
        uint64_t budget_mb = 0ULL;
        uint64_t max_slots_ov = 0ULL;
        const int budget_rc    = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_LRU_BUDGET_MB", &budget_mb);
        const int max_slots_rc = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_LRU_MAX_SLOTS", &max_slots_ov);
        if (budget_rc < 0 || max_slots_rc < 0) goto fail;
        if (budget_rc == 1 && budget_mb > (UINT64_MAX >> 20)) goto fail;

        const bool has_any_moe = (moe_slab_count > 0u && h->num_experts > 0u && h->moe_top_k > 0u);
        const uint64_t rwss_bytes = (uint64_t)[eng->device recommendedMaxWorkingSetSize];
        const uint64_t rwss_thresh = (rwss_bytes / 4ULL) * 3ULL; /* overflow-safe 75% working set */
        bool use_moe_lru = false;
        if (has_any_moe) {
            if (budget_rc == 1) {
                use_moe_lru = (budget_mb > 0ULL);
            } else {
                use_moe_lru = (rwss_bytes > 0ULL && (uint64_t)eng->qw4_zc.file_len > rwss_thresh);
            }
        }

        const size_t def_cap = scar_metal_zc_default_window_cap(eng->device, eng->qw4_zc.page_sz);
        const size_t env_win = scar_metal_zc_parse_env_window_bytes(eng->qw4_zc.page_sz, def_cap);
        if (use_moe_lru) {
            /* Selective sparse bytesNoCopy windows with max_gap_bytes=0: zero pure-routed 16 KiB pages wired! */
            if (scar_metal_zc_attach_windows_ex(eng->device, &eng->qw4_zc,
                                                non_routed_spans.data(), non_routed_spans.size(),
                                                env_win, 0u) != 0 ||
                !eng->qw4_zc.verify_zero_copy()) {
                goto fail;
            }
            eng->moe_lru_enabled = true;
        } else {
            if (scar_metal_zc_attach_windows(eng->device, &eng->qw4_zc,
                                             all_spans.data(), all_spans.size(), env_win) != 0 ||
                !eng->qw4_zc.verify_zero_copy()) {
                goto fail;
            }
        }

        eng->info.num_layers  = h->num_layers;
        eng->info.d_model     = h->d_model;
        eng->info.vocab_size  = h->vocab_size;
        eng->info.num_experts = h->num_experts;
        eng->info.moe_top_k   = h->moe_top_k;
        eng->info.hc_count    = 1u;

        /* 2. Optional CPU-only SCARENG1 (posix_madvise RANDOM, never mapped to Metal!) */
        if (engram_path_opt != nullptr && engram_path_opt[0] != '\0') {
            if (scar_mmap_open(engram_path_opt, 0, &eng->eng_mm) != 0) goto fail;
            (void)posix_madvise(eng->eng_mm.base_ptr, eng->eng_mm.byte_len, POSIX_MADV_RANDOM);
            if (scar_engram_view_bind(static_cast<const uint8_t*>(eng->eng_mm.base_ptr),
                                      eng->eng_mm.byte_len, cfg.verify_crc ? 1 : 0, &eng->eng_view) != 0) {
                goto fail;
            }
            eng->has_engram = true;
            eng->info.has_engram = 1u;
        }

        /* 3. Optional SCARBPE1 */
        if (bpe_path_opt != nullptr && bpe_path_opt[0] != '\0') {
            if (scar_mmap_open(bpe_path_opt, 0, &eng->bpe_mm) != 0) goto fail;
            if (scar_bpe_view_bind(static_cast<const uint8_t*>(eng->bpe_mm.base_ptr),
                                   eng->bpe_mm.byte_len, cfg.verify_crc ? 1 : 0, &eng->bpe_view) != 0) {
                goto fail;
            }
            if (eng->bpe_view.hdr.vocab_size != h->vocab_size) goto fail;
            eng->has_bpe = true;
        }

        /* 4. Optional .uscar v2: single-fd MAP_SHARED mmap + bytesNoCopy (zero TOCTOU, coherent < 1 ms GDPR 0x00 wipe!) */
        if (uscar_path_opt != nullptr && uscar_path_opt[0] != '\0') {
            uint64_t usz64 = 0ULL;
            int ufd = scar_open_regular_fd(uscar_path_opt, 1, &usz64);
            if (ufd < 0) goto fail;
            if (usz64 < (uint64_t)sizeof(UScarHeaderV2)) {
                ::close(ufd);
                goto fail;
            }
#if SIZE_MAX < UINT64_MAX
            if (usz64 > (uint64_t)SIZE_MAX) {
                ::close(ufd);
                goto fail;
            }
#endif
            size_t u_raw_len = (size_t)usz64;
            size_t page_sz   = eng->qw4_zc.page_sz;
            if (page_sz == 0u || u_raw_len > SIZE_MAX - (page_sz - 1u)) {
                ::close(ufd);
                goto fail;
            }
            size_t u_aligned = (u_raw_len + (page_sz - 1u)) & ~(page_sz - 1u);
            if (u_aligned > (size_t)[eng->device maxBufferLength]) {
                ::close(ufd);
                goto fail;
            }
            void* uptr = ::mmap(nullptr, u_aligned, PROT_READ | PROT_WRITE, MAP_SHARED, ufd, 0);
            if (uptr == MAP_FAILED) {
                ::close(ufd);
                goto fail;
            }
            eng->uscar_rw_mm.base_ptr = uptr;
            eng->uscar_rw_mm.byte_len = u_raw_len;
            eng->uscar_rw_mm.fd       = ufd;
            eng->uscar_rw_mm.writable = 1;
            eng->uscar_aligned_len    = u_aligned;

            if (uscar_v2_verify_full_bytes(static_cast<const uint8_t*>(uptr), u_raw_len) != 0) goto fail;
            memcpy(&eng->uscar_hdr, uptr, sizeof(UScarHeaderV2));
            if (eng->uscar_hdr.d_world != h->d_model || eng->uscar_hdr.d_bus != h->d_model) goto fail;
            eng->uscar_buf = [eng->device newBufferWithBytesNoCopy:uptr
                                                            length:(NSUInteger)u_aligned
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
            if (eng->uscar_buf == nil || [eng->uscar_buf contents] != uptr) goto fail;
            eng->has_uscar = true;
            eng->info.has_uscar = 1u;
        }

        /* 5. Upload canonical LUTs once */
        scar_ensure_global_luts();
        MTLResourceOptions shr = MTLResourceStorageModeShared;
        eng->d_e8_lut  = [eng->device newBufferWithBytes:scar_get_canonical_e8_lut()
                                                  length:256u * 8u * sizeof(float) options:shr];
        eng->d_d4_lut  = [eng->device newBufferWithBytes:scar_sci_get_default_d4_lut()
                                                  length:256u * 4u * sizeof(float) options:shr];
        eng->d_signs64 = [eng->device newBufferWithBytes:scar_sci_get_default_signs64()
                                                  length:64u * sizeof(float) options:shr];
        eng->d_dummy   = [eng->device newBufferWithLength:64u options:shr];
        if (!eng->d_e8_lut || !eng->d_d4_lut || !eng->d_signs64 || !eng->d_dummy) goto fail;
        memset([eng->d_dummy contents], 0, 64u);

        /* 6. Bind all model descriptors & build per-layer ScarGpuMoeExpertSlot[] / LRU metadata tables */
        eng->layers.resize(h->num_layers);
        const int vc = cfg.verify_crc ? 1 : 0;
        uint32_t max_padded_cols = (uint32_t)SCAR_ALIGN64_U64(h->d_model);
        uint32_t max_tiles_any   = max_padded_cols >> 6;
        uint32_t max_work_dim    = h->d_model * 4u;
        uint32_t max_moe_inter   = 64u;
        uint32_t max_e_dim       = 64u;
        if (eng->has_engram) {
            uint64_t ed64 = (uint64_t)eng->eng_view.hdr.num_heads * (uint64_t)eng->eng_view.hdr.row_dim;
            if (ed64 == 0ULL || ed64 > (uint64_t)UINT32_MAX) goto fail;
            if ((uint32_t)ed64 > max_e_dim) max_e_dim = (uint32_t)ed64;
        }

        auto track_gemv_only = [&](const Qw4MtlMatSlot& m) {
            uint32_t pc = m.gp.blocks_per_row << 6;
            if (pc > max_padded_cols) max_padded_cols = pc;
            uint32_t nt = qw4_gemv_num_tiles(m.gp);
            if (nt > max_tiles_any) max_tiles_any = nt;
        };

        auto track_mat = [&](const Qw4MtlMatSlot& m) {
            track_gemv_only(m);
            if (m.rows > max_work_dim) max_work_dim = m.rows;
            if (m.cols > max_work_dim) max_work_dim = m.cols;
        };

        for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&eng->qw4_view, i, &td) != 0) goto fail;
            if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
            size_t off = (size_t)td.byte_offset;
            size_t blen = (size_t)td.byte_len;

            if (td.layer_idx == 0xFFFFFFFFu) {
                if (td.sub_id == SCAR_QW4_SUB_EMBED_TOKENS) {
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->vocab_size, h->d_model, vc, &eng->embed_tokens) != 0) goto fail;
                    track_gemv_only(eng->embed_tokens);
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(float), &eng->final_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(float), &eng->final_hc_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_DOWN) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(uint16_t), &eng->final_hc_down) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_UP) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(uint16_t), &eng->final_hc_up) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_LM_HEAD) {
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->vocab_size, h->d_model, vc, &eng->lm_head) != 0) goto fail;
                    track_gemv_only(eng->lm_head);
                } else {
                    goto fail;
                }
                continue;
            }
            if (td.layer_idx >= h->num_layers) goto fail;
            Qw4MtlLayer& ly = eng->layers[td.layer_idx];

            switch (td.sub_id) {
                case SCAR_QW4_SUB_INPUT_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.input_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_POST_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.post_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_IN_QKV:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_qkv) != 0) goto fail;
                    track_mat(ly.dn_in_qkv); break;
                case SCAR_QW4_SUB_DN_IN_Z:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_z) != 0) goto fail;
                    track_mat(ly.dn_in_z); break;
                case SCAR_QW4_SUB_DN_IN_A:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_a) != 0) goto fail;
                    track_mat(ly.dn_in_a); break;
                case SCAR_QW4_SUB_DN_IN_B:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_b) != 0) goto fail;
                    track_mat(ly.dn_in_b); break;
                case SCAR_QW4_SUB_DN_OUT_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.dn_out_proj) != 0) goto fail;
                    track_mat(ly.dn_out_proj); break;
                case SCAR_QW4_SUB_DN_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.dn_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_A_LOG:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_a_log) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_DT_BIAS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_dt_bias) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_Q_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.qsa_q) != 0) goto fail;
                    track_mat(ly.qsa_q); break;
                case SCAR_QW4_SUB_QSA_K_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.qsa_k) != 0) goto fail;
                    track_mat(ly.qsa_k); break;
                case SCAR_QW4_SUB_QSA_V_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.qsa_v) != 0) goto fail;
                    track_mat(ly.qsa_v); break;
                case SCAR_QW4_SUB_QSA_O_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.qsa_o) != 0) goto fail;
                    track_mat(ly.qsa_o); break;
                case SCAR_QW4_SUB_QSA_Q_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.qsa_q_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_K_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.qsa_k_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || td.cols != h->d_model ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.moe_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SHARED_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        !((td.rows == 1u && td.cols == h->d_model) || (td.rows == h->d_model && td.cols == 1u)) ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, 1u, h->d_model, 2u, &ly.moe_shared_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SLAB: {
                    if (td.kind != SCAR_QW4_TKIND_LAYER_MOE_SLAB || ly.moe_slab_present) goto fail;
                    ScarMoeSlabHeaderV1 sh_hdr;
                    if (scar_qw4_validate_moe_slab(base_u8 + off, blen, &sh_hdr) != 0) goto fail;
                    uint32_t E = sh_hdr.num_experts;
                    uint32_t sh = sh_hdr.has_shared ? 1u : 0u;
                    if (E == 0u || E != h->num_experts) goto fail;
                    if (!eng->moe_lru_enabled) {
                        if (scar_metal_zc_resolve(&eng->qw4_zc, off, blen, &ly.moe_slab_buf, &ly.moe_slab_rel_off) != 0) goto fail;
                    }
                    std::vector<ScarGpuMoeExpertSlot> slots;
                    if (!eng->moe_lru_enabled) {
                        slots.resize((size_t)E * 2u);
                    } else {
                        ly.moe_lru_experts.assign((size_t)E, Qw4MtlLayer::Qw4MoeLruExpertMeta{});
                    }
                    std::vector<uint8_t> seen((size_t)E * 2u + (sh ? 3u : 0u), 0u);
                    ly.moe_slab_present = true;
                    ly.moe_num_experts  = E;
                    ly.moe_has_shared   = sh;
                    ly.moe_max_tiles_gu = 1u;
                    ly.moe_max_tiles_dn = 1u;
                    ly.moe_max_scar_gu  = 0u;
                    ly.moe_max_scar_dn  = 0u;

                    const uint8_t* slab_ptr = base_u8 + off;
                    const uint8_t* ep_tbl   = slab_ptr + sh_hdr.entries_offset;
                    for (uint32_t ei = 0u; ei < sh_hdr.num_entries; ++ei) {
                        ScarMoeExpertEntry ent;
                        memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                        ScarBlockViewV6 bv;
                        if (scar_block_view_v6_bind(slab_ptr + (size_t)ent.rel_offset, (size_t)ent.byte_len, vc, &bv) != 0) goto fail;
                        ScarGpuBlockGemvParams gp;
                        if (scar_sci2d_build_block_gemv_params(&bv, &gp) != 0) goto fail;
                        uint32_t pc = gp.blocks_per_row << 6;
                        if (pc > max_padded_cols) max_padded_cols = pc;
                        uint32_t nt = qw4_gemv_num_tiles(gp);
                        if (nt > max_tiles_any) max_tiles_any = nt;

                        size_t slot_idx = 0u;
                        if (ent.proj_kind == 0u) {
                            if (ent.expert_id >= E || bv.cols != h->d_model || (bv.rows & 1u) != 0u) goto fail;
                            if (ly.moe_inter == 0u) ly.moe_inter = bv.rows >> 1;
                            else if (ly.moe_inter != (bv.rows >> 1)) goto fail;
                            if (nt > ly.moe_max_tiles_gu) ly.moe_max_tiles_gu = nt;
                            if (gp.scar_rank > ly.moe_max_scar_gu) ly.moe_max_scar_gu = gp.scar_rank;
                            slot_idx = (size_t)ent.expert_id * 2u + 0u;
                        } else if (ent.proj_kind == 1u) {
                            if (ent.expert_id >= E || bv.rows != h->d_model) goto fail;
                            if (ly.moe_inter == 0u) ly.moe_inter = bv.cols;
                            else if (ly.moe_inter != bv.cols) goto fail;
                            if (nt > ly.moe_max_tiles_dn) ly.moe_max_tiles_dn = nt;
                            if (gp.scar_rank > ly.moe_max_scar_dn) ly.moe_max_scar_dn = gp.scar_rank;
                            slot_idx = (size_t)ent.expert_id * 2u + 1u;
                        } else if (sh && ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
                            if (ent.expert_id != E) goto fail;
                            uint32_t sk = ent.proj_kind - 2u;
                            if (sk < 2u) {
                                if (bv.cols != h->d_model) goto fail;
                                if (ly.moe_sh_inter == 0u) ly.moe_sh_inter = bv.rows;
                                else if (ly.moe_sh_inter != bv.rows) goto fail;
                            } else {
                                if (bv.rows != h->d_model) goto fail;
                                if (ly.moe_sh_inter == 0u) ly.moe_sh_inter = bv.cols;
                                else if (ly.moe_sh_inter != bv.cols) goto fail;
                            }
                            if ((size_t)ent.rel_offset > blen || (size_t)ent.byte_len > blen - (size_t)ent.rel_offset ||
                                off > eng->qw4_zc.file_len - (size_t)ent.rel_offset) {
                                goto fail;
                            }
                            id<MTLBuffer> sh_buf = nil;
                            NSUInteger sh_roff = 0u;
                            if (scar_metal_zc_resolve(&eng->qw4_zc, off + (size_t)ent.rel_offset,
                                                      (size_t)ent.byte_len, &sh_buf, &sh_roff) != 0) {
                                goto fail;
                            }
                            ly.moe_sh_mats[sk].present = true;
                            ly.moe_sh_mats[sk].buf     = sh_buf;
                            ly.moe_sh_mats[sk].rel_off = sh_roff;
                            ly.moe_sh_mats[sk].gp      = gp;
                            ly.moe_sh_mats[sk].rows    = bv.rows;
                            ly.moe_sh_mats[sk].cols    = bv.cols;
                            slot_idx = (size_t)E * 2u + (size_t)sk;
                        } else {
                            goto fail;
                        }
                        if (seen[slot_idx] != 0u) goto fail;
                        seen[slot_idx] = 1u;
                        if (ent.proj_kind <= 1u) {
                            ScarGpuMoeExpertSlot sl = {};
                            sl.blob_rel_offset = ent.rel_offset;
                            sl.expert_id       = ent.expert_id;
                            sl.proj_kind       = ent.proj_kind;
                            sl.pad0            = 0u;
                            sl.gemv            = gp;
                            if (!eng->moe_lru_enabled) {
                                slots[slot_idx] = sl;
                            } else {
                                if ((size_t)ent.rel_offset > blen || (size_t)ent.byte_len > blen - (size_t)ent.rel_offset ||
                                    off > eng->qw4_zc.file_len - (size_t)ent.rel_offset) {
                                    goto fail;
                                }
                                Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[ent.expert_id];
                                if (ent.proj_kind == 0u) {
                                    meta.gu_file_off = off + (size_t)ent.rel_offset;
                                    meta.gu_byte_len = ent.byte_len;
                                    meta.gu_slot     = sl;
                                } else {
                                    meta.dn_file_off = off + (size_t)ent.rel_offset;
                                    meta.dn_byte_len = ent.byte_len;
                                    meta.dn_slot     = sl;
                                }
                            }
                        }
                    }
                    for (uint8_t s_ok : seen) { if (s_ok == 0u) goto fail; }
                    if (sh && (!ly.moe_sh_mats[0].present || !ly.moe_sh_mats[1].present || !ly.moe_sh_mats[2].present)) {
                        goto fail;
                    }
                    if (ly.moe_inter > max_moe_inter) max_moe_inter = ly.moe_inter;
                    if (ly.moe_sh_inter > max_moe_inter) max_moe_inter = ly.moe_sh_inter;
                    if (!eng->moe_lru_enabled) {
                        ly.moe_slots_buf = [eng->device newBufferWithBytes:slots.data()
                                                                    length:(NSUInteger)(slots.size() * sizeof(ScarGpuMoeExpertSlot))
                                                                   options:shr];
                        if (ly.moe_slots_buf == nil) goto fail;
                    }
                    break;
                }
                case SCAR_QW4_SUB_PLE_KEY_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, 0u, vc, &ly.ple_key_proj) != 0) goto fail;
                    track_mat(ly.ple_key_proj);
                    if (ly.ple_key_proj.cols > max_e_dim) max_e_dim = ly.ple_key_proj.cols;
                    break;
                case SCAR_QW4_SUB_PLE_VALUE_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.ple_value_proj) != 0) goto fail;
                    track_mat(ly.ple_value_proj); break;
                case SCAR_QW4_SUB_PLE_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.ple_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_KEY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_key) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_QUERY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_query) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_CONV:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_conv) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_MULTIPLIERS:
                case SCAR_QW4_SUB_PLE_HEAD_OFFSETS:
                case SCAR_QW4_SUB_PLE_HEAD_VOCABS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_I64 || td.rows == 0u || td.cols != 1u ||
                        td.byte_len != (uint64_t)td.rows * 8ULL) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.hc_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_DOWN:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_attn_down) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_UP:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_attn_up) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_attn_inject) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.hc_mlp_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_DOWN:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_mlp_down) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_UP:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_mlp_up) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_mlp_inject) != 0) goto fail;
                    break;
                default:
                    goto fail;
            }
        }

        if (!eng->embed_tokens.present) goto fail;
        if (!eng->lm_head.present) eng->lm_head = eng->embed_tokens; /* tied embeddings */

        /* 7. Validate per-layer topology (exact C99 fail-closed parity) & allocate strictly O(1) GPU state */
        uint64_t state_bytes = 0ULL;
        const uint32_t D = h->d_model;
        uint32_t max_sc_kv_out = D;
        uint32_t max_sc_hd     = 64u;
        for (uint32_t l = 0u; l < h->num_layers; ++l) {
            Qw4MtlLayer& ly = eng->layers[l];

            /* Hyper-Connections: all-or-nothing + uniform hc_count across layers */
            bool any_hc = ly.hc_attn_norm.present || ly.hc_attn_down.present ||
                          ly.hc_attn_up.present || ly.hc_attn_inject.present ||
                          ly.hc_mlp_norm.present || ly.hc_mlp_down.present ||
                          ly.hc_mlp_up.present || ly.hc_mlp_inject.present;
            if (any_hc) {
                if (!ly.hc_attn_norm.present || !ly.hc_attn_down.present || !ly.hc_attn_up.present || !ly.hc_attn_inject.present ||
                    !ly.hc_mlp_norm.present || !ly.hc_mlp_down.present || !ly.hc_mlp_up.present || !ly.hc_mlp_inject.present) {
                    goto fail;
                }
                uint32_t H4 = 4u * D;
                uint32_t r_hc = ly.hc_attn_down.rows;
                if (r_hc == 0u ||
                    ly.hc_attn_norm.rows != H4 || ly.hc_mlp_norm.rows != H4 ||
                    ly.hc_attn_down.cols != H4 || ly.hc_attn_up.rows != H4 || ly.hc_attn_up.cols != r_hc ||
                    ly.hc_attn_inject.rows != 4u || ly.hc_attn_inject.cols != H4 ||
                    ly.hc_mlp_down.rows != r_hc || ly.hc_mlp_down.cols != H4 ||
                    ly.hc_mlp_up.rows != H4 || ly.hc_mlp_up.cols != r_hc ||
                    ly.hc_mlp_inject.rows != 4u || ly.hc_mlp_inject.cols != H4) {
                    goto fail;
                }
                ly.has_hc = true;
                ly.hc_lowrank = r_hc;
                if (r_hc > max_work_dim) max_work_dim = r_hc;
            }
            if (l == 0u) {
                eng->info.hc_count = ly.has_hc ? 4u : 1u;
            } else if ((eng->info.hc_count == 4u) != ly.has_hc) {
                goto fail;
            }

            /* Attention / Recurrence: strictly DeltaNet XOR QSA->SCache MH (reject orphaned optionals) */
            bool any_dn = ly.dn_in_qkv.present || ly.dn_in_z.present || ly.dn_in_a.present ||
                          ly.dn_in_b.present || ly.dn_out_proj.present || ly.dn_conv1d.present ||
                          ly.dn_a_log.present || ly.dn_dt_bias.present || ly.dn_norm.present;
            bool any_qsa = ly.qsa_q.present || ly.qsa_k.present || ly.qsa_v.present ||
                           ly.qsa_o.present || ly.qsa_q_norm.present || ly.qsa_k_norm.present;
            if (any_dn && any_qsa) goto fail;
            if (any_dn) {
                if (!ly.dn_in_qkv.present || !ly.dn_in_a.present || !ly.dn_in_b.present ||
                    !ly.dn_out_proj.present || !ly.dn_conv1d.present || !ly.dn_a_log.present || !ly.dn_dt_bias.present) {
                    goto fail;
                }
                uint32_t nv = ly.dn_a_log.rows;
                uint32_t v_total = ly.dn_out_proj.cols;
                uint32_t qkv_tot = ly.dn_in_qkv.rows;
                uint32_t nk = 0u, kd = 0u, vd = 0u;
                if (scar_qw4_validate_deltanet_geom(nv, v_total, qkv_tot, &nk, &kd, &vd) != 0) goto fail;
                if (ly.dn_dt_bias.rows != nv || ly.dn_in_a.rows != nv || ly.dn_in_b.rows != nv) goto fail;
                if (ly.dn_conv1d.rows != qkv_tot || ly.dn_conv1d.cols == 0u || ly.dn_conv1d.cols > 16u) goto fail;
                if (ly.dn_in_z.present && ly.dn_in_z.rows != v_total) goto fail;
                if (ly.dn_norm.present && ly.dn_norm.rows != vd) goto fail;

                ly.has_deltanet   = true;
                ly.dn_num_k_heads = nk;
                ly.dn_num_v_heads = nv;
                ly.dn_k_dim       = kd;
                ly.dn_v_dim       = vd;
                ly.dn_conv_k      = ly.dn_conv1d.cols;
                ly.dn_qkv_total   = qkv_tot;

                size_t conv_sz = (size_t)ly.dn_conv_k * (size_t)qkv_tot * sizeof(float);
                size_t s_sz    = (size_t)nv * (size_t)kd * (size_t)vd * sizeof(float);
                ly.dn_conv_ring = [eng->device newBufferWithLength:(NSUInteger)conv_sz options:shr];
                ly.dn_state_s   = [eng->device newBufferWithLength:(NSUInteger)s_sz options:shr];
                if (!ly.dn_conv_ring || !ly.dn_state_s) goto fail;
                memset([ly.dn_conv_ring contents], 0, conv_sz);
                memset([ly.dn_state_s contents], 0, s_sz);
                state_bytes += (uint64_t)conv_sz + (uint64_t)s_sz;
                eng->info.deltanet_layers++;
            } else if (any_qsa) {
                if (!ly.qsa_q.present || !ly.qsa_k.present || !ly.qsa_v.present || !ly.qsa_o.present) goto fail;
                uint32_t o_in = ly.qsa_o.cols;
                uint32_t q_out = ly.qsa_q.rows;
                uint32_t kv_out = ly.qsa_k.rows;
                uint32_t qnd = ly.qsa_q_norm.present ? ly.qsa_q_norm.rows : 0u;
                uint32_t knd = ly.qsa_k_norm.present ? ly.qsa_k_norm.rows : 0u;
                uint32_t has_gate = 0u, hd = 0u, n_q = 0u, n_kv = 0u, sub_d = 0u, h_kv_sub = 0u;
                if (scar_qw4_validate_qsa_gqa_geom(
                        D, q_out, kv_out, ly.qsa_v.rows, o_in, qnd, knd,
                        &has_gate, &hd, &n_q, &n_kv, &sub_d, &h_kv_sub) != 0) {
                    goto fail;
                }

                ly.has_scache   = true;
                ly.qsa_o_in     = o_in;
                ly.qsa_kv_out   = kv_out;
                ly.qsa_has_gate = has_gate;
                ly.qsa_hd       = hd;
                ly.qsa_n_q      = n_q;
                ly.qsa_n_kv     = n_kv;
                ly.qsa_sub_d    = sub_d;
                ly.qsa_h_kv_sub = h_kv_sub;

                size_t wf_sz = 0u, rk_sz = 0u, bk_sz = 0u;
                if (scar_checked_mul3_sz((size_t)kv_out, (size_t)sub_d, sizeof(float), &wf_sz) != 0 ||
                    scar_checked_mul3_sz((size_t)cfg.ring_len, (size_t)kv_out, sizeof(float), &rk_sz) != 0 ||
                    scar_checked_mul3_sz((size_t)cfg.biorth_slots, (size_t)kv_out, sizeof(float), &bk_sz) != 0) {
                    goto fail;
                }
                size_t rs_sz = (size_t)cfg.ring_len * sizeof(float);
                size_t bs_sz = (size_t)cfg.biorth_slots * sizeof(float);
                size_t mt_sz = 8u * sizeof(uint32_t);
                ly.sc_w_fast     = [eng->device newBufferWithLength:(NSUInteger)wf_sz options:shr];
                ly.sc_ring_k     = [eng->device newBufferWithLength:(NSUInteger)rk_sz options:shr];
                ly.sc_ring_v     = [eng->device newBufferWithLength:(NSUInteger)rk_sz options:shr];
                ly.sc_ring_sal   = [eng->device newBufferWithLength:(NSUInteger)rs_sz options:shr];
                ly.sc_biorth_k   = [eng->device newBufferWithLength:(NSUInteger)bk_sz options:shr];
                ly.sc_biorth_v   = [eng->device newBufferWithLength:(NSUInteger)bk_sz options:shr];
                ly.sc_biorth_p   = [eng->device newBufferWithLength:(NSUInteger)bk_sz options:shr];
                ly.sc_biorth_sal = [eng->device newBufferWithLength:(NSUInteger)bs_sz options:shr];
                ly.sc_meta_buf   = [eng->device newBufferWithLength:(NSUInteger)mt_sz options:shr];
                if (!ly.sc_w_fast || !ly.sc_ring_k || !ly.sc_ring_v || !ly.sc_ring_sal ||
                    !ly.sc_biorth_k || !ly.sc_biorth_v || !ly.sc_biorth_p || !ly.sc_biorth_sal || !ly.sc_meta_buf) {
                    goto fail;
                }
                memset([ly.sc_w_fast contents], 0, wf_sz);
                memset([ly.sc_ring_k contents], 0, rk_sz);
                memset([ly.sc_ring_v contents], 0, rk_sz);
                memset([ly.sc_ring_sal contents], 0, rs_sz);
                memset([ly.sc_biorth_k contents], 0, bk_sz);
                memset([ly.sc_biorth_v contents], 0, bk_sz);
                memset([ly.sc_biorth_p contents], 0, bk_sz);
                memset([ly.sc_biorth_sal contents], 0, bs_sz);
                memset([ly.sc_meta_buf contents], 0, mt_sz);
                state_bytes += (uint64_t)(wf_sz + 2u * rk_sz + rs_sz + 3u * bk_sz + bs_sz + mt_sz);
                if (q_out > max_work_dim) max_work_dim = q_out;
                if (o_in > max_work_dim) max_work_dim = o_in;
                if (kv_out > max_work_dim) max_work_dim = kv_out;
                if (kv_out > max_sc_kv_out) max_sc_kv_out = kv_out;
                if (hd > max_sc_hd) max_sc_hd = hd;
                eng->info.scache_layers++;
            }

            /* MoE: reject partial MoE or orphaned moe_shared_gate */
            if (ly.moe_gate.present || ly.moe_slab_present || ly.moe_shared_gate.present) {
                if (!ly.moe_gate.present || !ly.moe_slab_present ||
                    ly.moe_gate.rows != ly.moe_num_experts ||
                    h->moe_top_k == 0u || h->moe_top_k > ly.moe_num_experts || h->moe_top_k > SCAR_MOE_MAX_TOPK) {
                    goto fail;
                }
                if (!eng->moe_lru_enabled && (ly.moe_slab_buf == nil || ly.moe_slots_buf == nil)) goto fail;
                if (eng->moe_lru_enabled && ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) goto fail;
                if (ly.moe_shared_gate.present && ly.moe_has_shared == 0u) goto fail;
                if (ly.moe_has_shared != 0u &&
                    (!ly.moe_sh_mats[0].present || !ly.moe_sh_mats[1].present || !ly.moe_sh_mats[2].present)) {
                    goto fail;
                }
                ly.has_moe = true;
                eng->info.moe_layers++;
            }

            /* PLE / Engram: reject orphaned PLE descriptors & mismatched norm dims */
            if (ly.ple_key_proj.present || ly.ple_value_proj.present || ly.ple_conv1d.present ||
                ly.ple_norm_key.present || ly.ple_norm_query.present || ly.ple_norm_conv.present) {
                if (!ly.ple_key_proj.present || !ly.ple_value_proj.present) goto fail;
                uint32_t p_rows = ly.ple_key_proj.rows;
                if (p_rows != D && p_rows != eng->info.hc_count * D) goto fail;
                if (ly.ple_value_proj.rows != D) goto fail;
                if (ly.ple_conv1d.present) {
                    if (ly.ple_conv1d.rows != p_rows || ly.ple_conv1d.cols == 0u || ly.ple_conv1d.cols > 16u) goto fail;
                }
                if (ly.ple_norm_key.present && ly.ple_norm_key.rows != p_rows) goto fail;
                if (ly.ple_norm_query.present && ly.ple_norm_query.rows != p_rows) goto fail;
                if (ly.ple_norm_conv.present && ly.ple_norm_conv.rows != p_rows) goto fail;
                if (eng->has_engram) {
                    uint64_t e_dim = (uint64_t)eng->eng_view.hdr.num_heads * (uint64_t)eng->eng_view.hdr.row_dim;
                    if (e_dim != (uint64_t)ly.ple_key_proj.cols || e_dim != (uint64_t)ly.ple_value_proj.cols) goto fail;
                    ly.has_ple = true;
                    eng->any_ple = true;
                    if (ly.ple_conv1d.present) {
                        uint32_t dil = (eng->eng_view.hdr.ngram_size > 0u) ? eng->eng_view.hdr.ngram_size : 1u;
                        if (dil > 4u) goto fail;
                        ly.ple_conv_k        = ly.ple_conv1d.cols;
                        ly.ple_conv_dil      = dil;
                        ly.ple_conv_ring_len = scar_qw4_ple_conv_ring_len(ly.ple_conv_k, dil);
                        if (ly.ple_conv_ring_len == 0u) goto fail;
                        size_t pc_sz = 0u;
                        if (scar_checked_mul3_sz((size_t)ly.ple_conv_ring_len, (size_t)p_rows, sizeof(float), &pc_sz) != 0) goto fail;
                        ly.ple_conv_ring = [eng->device newBufferWithLength:(NSUInteger)pc_sz options:shr];
                        if (ly.ple_conv_ring == nil) goto fail;
                        memset([ly.ple_conv_ring contents], 0, pc_sz);
                        state_bytes += (uint64_t)pc_sz;
                    }
                }
            }
        }

        /* Validate root hyper_connection_mixer (FINAL_HC) vs final_norm AFTER hc_count is finalized! */
        {
            int has_fhc = 0;
            uint32_t r_fhc = 0u;
            if (scar_qw4_validate_final_hc(
                    D, eng->info.hc_count, eng->final_norm.present ? 1 : 0,
                    eng->final_hc_norm.present ? 1 : 0, eng->final_hc_norm.rows, eng->final_hc_norm.cols,
                    eng->final_hc_down.present ? 1 : 0, eng->final_hc_down.rows, eng->final_hc_down.cols,
                    eng->final_hc_up.present   ? 1 : 0, eng->final_hc_up.rows,   eng->final_hc_up.cols,
                    &has_fhc, &r_fhc) != 0) {
                goto fail;
            }
            eng->has_final_hc     = (has_fhc != 0);
            eng->final_hc_lowrank = r_fhc;
            if (eng->has_final_hc) {
                if (r_fhc > max_work_dim) max_work_dim = r_fhc;
                if (4u * D > max_work_dim) max_work_dim = 4u * D;
            }
        }

        /* 8. Allocate fixed GPU global state & scratch buffers ONCE */
        uint32_t hc_tot = eng->info.hc_count * D;
        eng->d_h_state       = [eng->device newBufferWithLength:(NSUInteger)((size_t)hc_tot * sizeof(float)) options:shr];
        eng->d_recent_tokens = [eng->device newBufferWithLength:SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t) options:shr];
        if (!eng->d_h_state || !eng->d_recent_tokens) goto fail;
        memset([eng->d_h_state contents], 0, (size_t)hc_tot * sizeof(float));
        memset([eng->d_recent_tokens contents], 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
        state_bytes += (uint64_t)hc_tot * sizeof(float) + (uint64_t)SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t);
        eng->state_bytes      = state_bytes;
        eng->init_state_bytes = state_bytes;

        eng->gemv_scratch_stride = max_padded_cols;
        eng->gemv_tile_stride    = max_tiles_any;
        uint32_t k_max = std::max(h->moe_top_k, 1u);
        if (k_max > SCAR_MOE_MAX_TOPK) k_max = SCAR_MOE_MAX_TOPK;

        eng->d_x_col_m = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * max_padded_cols * sizeof(float)) options:shr];
        eng->d_x_col_e = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * max_padded_cols * sizeof(int32_t)) options:shr];
        eng->d_x_rot   = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * max_padded_cols * sizeof(float)) options:shr];
        eng->d_tile_e  = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * max_tiles_any * sizeof(int32_t)) options:shr];
        eng->d_z_scar  = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * 64u * sizeof(float)) options:shr];
        eng->d_z_e     = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * 64u * sizeof(int32_t)) options:shr];

        eng->d_x_in    = [eng->device newBufferWithLength:(NSUInteger)((size_t)D * sizeof(float)) options:shr];
        eng->d_x_norm  = [eng->device newBufferWithLength:(NSUInteger)((size_t)D * sizeof(float)) options:shr];
        eng->d_sub_out = [eng->device newBufferWithLength:(NSUInteger)((size_t)D * sizeof(float)) options:shr];
        eng->d_h_tmp   = [eng->device newBufferWithLength:(NSUInteger)((size_t)4u * D * sizeof(float)) options:shr];
        eng->d_hc_inj  = [eng->device newBufferWithLength:4u * sizeof(float) options:shr];
        eng->d_work_a  = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_work_dim * sizeof(float)) options:shr];
        eng->d_work_b  = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_work_dim * sizeof(float)) options:shr];
        eng->d_work_c  = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_work_dim * sizeof(float)) options:shr];
        eng->d_work_d  = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_work_dim * sizeof(float)) options:shr];
        eng->d_work_e  = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_work_dim * sizeof(float)) options:shr];
        size_t sc_work_elems = (size_t)D + 2u * (size_t)max_sc_kv_out + (size_t)max_sc_hd +
                               2u * (size_t)SCAR_QW4_MAX_BIORTH_SLOTS * (size_t)SCAR_QW4_MAX_BIORTH_SLOTS;
        size_t sc_work_bytes = 0u;
        if (scar_checked_mul_sz(sc_work_elems, sizeof(float), &sc_work_bytes) != 0) goto fail;
        eng->d_work_sc = [eng->device newBufferWithLength:(NSUInteger)sc_work_bytes options:shr];
        eng->d_uscar_tmp  = [eng->device newBufferWithLength:(NSUInteger)((size_t)D * sizeof(float)) options:shr];
        eng->d_uscar_hits = [eng->device newBufferWithLength:sizeof(uint32_t) options:shr];
        eng->d_engram_cat = [eng->device newBufferWithLength:(NSUInteger)((size_t)max_e_dim * sizeof(float)) options:shr];

        uint32_t E_cap = std::max(h->num_experts, 1u);
        eng->d_moe_scores   = [eng->device newBufferWithLength:(NSUInteger)((size_t)E_cap * sizeof(float)) options:shr];
        eng->d_moe_topk_ids = [eng->device newBufferWithLength:8u * sizeof(uint32_t) options:shr];
        eng->d_moe_topk_w   = [eng->device newBufferWithLength:9u * sizeof(float) options:shr];
        eng->d_moe_gu       = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * 2u * max_moe_inter * sizeof(float)) options:shr];
        eng->d_moe_act      = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * max_moe_inter * sizeof(float)) options:shr];
        eng->d_moe_exp_out  = [eng->device newBufferWithLength:(NSUInteger)((size_t)k_max * D * sizeof(float)) options:shr];
        eng->d_moe_sh_out   = [eng->device newBufferWithLength:(NSUInteger)((size_t)D * sizeof(float)) options:shr];

        eng->d_logits      = [eng->device newBufferWithLength:(NSUInteger)((size_t)h->vocab_size * sizeof(float)) options:shr];
        eng->d_logits_work = [eng->device newBufferWithLength:(NSUInteger)((size_t)h->vocab_size * sizeof(float)) options:shr];
        eng->d_probs_work  = [eng->device newBufferWithLength:(NSUInteger)((size_t)h->vocab_size * sizeof(float)) options:shr];
        eng->d_sample_meta = [eng->device newBufferWithLength:4u * sizeof(uint32_t) options:shr];

        if (!eng->d_x_col_m || !eng->d_x_col_e || !eng->d_x_rot || !eng->d_tile_e || !eng->d_z_scar || !eng->d_z_e ||
            !eng->d_x_in || !eng->d_x_norm || !eng->d_sub_out || !eng->d_h_tmp || !eng->d_hc_inj ||
            !eng->d_work_a || !eng->d_work_b || !eng->d_work_c || !eng->d_work_d || !eng->d_work_e || !eng->d_work_sc ||
            !eng->d_uscar_tmp || !eng->d_uscar_hits || !eng->d_engram_cat ||
            !eng->d_moe_scores || !eng->d_moe_topk_ids || !eng->d_moe_topk_w || !eng->d_moe_gu || !eng->d_moe_act ||
            !eng->d_moe_exp_out || !eng->d_moe_sh_out || !eng->d_logits || !eng->d_logits_work ||
            !eng->d_probs_work || !eng->d_sample_meta) {
            goto fail;
        }

        /* 9. Budgeted MoE Expert LRU Pool Allocation (fixed pre-allocated, zero per-token malloc) */
        if (eng->moe_lru_enabled) {
            if (eng->info.moe_layers == 0u || max_slot_stride == 0ULL) goto fail;
            const uint32_t K_req = std::min(h->moe_top_k, std::min(h->num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
            if (K_req == 0u) goto fail;
            const uint64_t max_pool_bytes = std::min<uint64_t>((uint64_t)def_cap, ((uint64_t)UINT32_MAX) & ~63ULL);
#if SIZE_MAX < UINT64_MAX
            if (max_slot_stride > (uint64_t)SIZE_MAX) goto fail;
#endif
            size_t min_pool_sz = 0u;
            if (scar_checked_mul_sz((size_t)K_req, (size_t)max_slot_stride, &min_pool_sz) != 0 ||
                (uint64_t)min_pool_sz > max_pool_bytes) {
                goto fail;
            }
            size_t total_keys_sz = 0u;
            size_t moe_keys_sz = 0u;
            if (scar_checked_mul_sz((size_t)h->num_layers, (size_t)h->num_experts, &total_keys_sz) != 0 ||
                scar_checked_mul_sz((size_t)eng->info.moe_layers, (size_t)h->num_experts, &moe_keys_sz) != 0 ||
                total_keys_sz == 0u || total_keys_sz >= (size_t)kQw4LruEmpty || moe_keys_sz == 0u) {
                goto fail;
            }

            uint64_t target_bytes = 0ULL;
            if (budget_rc == 1) {
                const uint64_t req_bytes = budget_mb << 20;
                if (req_bytes < (uint64_t)min_pool_sz) goto fail;
                target_bytes = std::min<uint64_t>(req_bytes, max_pool_bytes);
            } else {
                const uint64_t wired_bytes = (uint64_t)eng->qw4_zc.total_window_bytes();
                const uint64_t os_headroom = 1024ULL * 1024ULL * 1024ULL; /* 1 GiB headroom for Engram + Metal scratch + OS */
                uint64_t avail = (uint64_t)min_pool_sz;
                if (rwss_thresh > wired_bytes && (rwss_thresh - wired_bytes) > os_headroom) {
                    avail = rwss_thresh - wired_bytes - os_headroom;
                }
                target_bytes = std::min<uint64_t>(std::max<uint64_t>(avail, (uint64_t)min_pool_sz), max_pool_bytes);
            }

            uint64_t cap_slots64 = target_bytes / max_slot_stride;
            if (cap_slots64 > (uint64_t)moe_keys_sz) cap_slots64 = (uint64_t)moe_keys_sz;
            if (max_slots_rc == 1) {
                if (max_slots_ov == 0ULL || max_slots_ov < (uint64_t)K_req) goto fail;
                if (max_slots_ov < cap_slots64) cap_slots64 = max_slots_ov;
            }
            if (cap_slots64 < (uint64_t)K_req || cap_slots64 >= (uint64_t)kQw4LruEmpty) goto fail;
            const uint32_t pool_slots = (uint32_t)cap_slots64;

            size_t pool_bytes_sz = 0u;
            if (scar_checked_mul_sz((size_t)pool_slots, (size_t)max_slot_stride, &pool_bytes_sz) != 0 ||
                (uint64_t)pool_bytes_sz > max_pool_bytes || pool_bytes_sz == 0u) {
                goto fail;
            }

            eng->moe_lru_pool_buf   = [eng->device newBufferWithLength:(NSUInteger)pool_bytes_sz options:shr];
            eng->d_moe_active_slots = [eng->device newBufferWithLength:(NSUInteger)(2u * (size_t)SCAR_MOE_MAX_TOPK * sizeof(ScarGpuMoeExpertSlot))
                                                               options:shr];
            eng->d_iota_k           = [eng->device newBufferWithLength:(NSUInteger)((size_t)SCAR_MOE_MAX_TOPK * sizeof(uint32_t))
                                                               options:shr];
            if (!eng->moe_lru_pool_buf || !eng->d_moe_active_slots || !eng->d_iota_k) goto fail;

            uint32_t* iota_p = static_cast<uint32_t*>([eng->d_iota_k contents]);
            for (uint32_t k = 0u; k < (uint32_t)SCAR_MOE_MAX_TOPK; ++k) iota_p[k] = k;
            memset([eng->d_moe_active_slots contents], 0, 2u * (size_t)SCAR_MOE_MAX_TOPK * sizeof(ScarGpuMoeExpertSlot));

            eng->moe_lru.num_experts     = h->num_experts;
            eng->moe_lru.pool_slots      = pool_slots;
            eng->moe_lru.slot_stride     = max_slot_stride;
            eng->moe_lru.pool_bytes      = (uint64_t)pool_bytes_sz;
            eng->moe_lru.cache_hits      = 0ULL;
            eng->moe_lru.cache_misses    = 0ULL;
            eng->moe_lru.cache_evictions = 0ULL;
            eng->moe_lru.expert_to_slot.assign(total_keys_sz, kQw4LruEmpty);
            eng->moe_lru.slot_to_expert.assign((size_t)pool_slots, kQw4LruEmpty);
            eng->moe_lru.prev_slot.resize((size_t)pool_slots);
            eng->moe_lru.next_slot.resize((size_t)pool_slots);
            for (uint32_t s = 0u; s < pool_slots; ++s) {
                eng->moe_lru.prev_slot[s] = (s > 0u) ? (s - 1u) : kQw4LruEmpty;
                eng->moe_lru.next_slot[s] = (s + 1u < pool_slots) ? (s + 1u) : kQw4LruEmpty;
            }
            eng->moe_lru.lru_head = 0u;
            eng->moe_lru.lru_tail = pool_slots - 1u;

            /* Hint random access strictly on interior non-window pages of routed MoE slabs */
            qw4_madvise_routed_slabs_random(&eng->qw4_zc, routed_slab_spans);
        }

        uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
            eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, h->vocab_size);
        eng->ple_tok_hist[0] = ple_pad_id;
        eng->ple_tok_hist[1] = ple_pad_id;
        eng->ple_tok_hist[2] = ple_pad_id;
    }
    *out_eng = eng;
    return 0;

fail:
    scar_qw4_metal_close(eng);
    return -1;
}

void scar_qw4_metal_close(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return;
    /* Law-10 ARC safety: release ALL cached MTLBuffer references BEFORE zc.release_all()! */
    @autoreleasepool {
        for (Qw4MtlLayer& ly : eng->layers) {
            ly.clear_buffers();
        }
        eng->layers.clear();
        eng->embed_tokens.clear();
        eng->final_norm.clear();
        eng->final_hc_norm.clear();
        eng->final_hc_down.clear();
        eng->final_hc_up.clear();
        eng->lm_head.clear();
        eng->uscar_buf = nil;
        eng->d_e8_lut = nil; eng->d_d4_lut = nil; eng->d_signs64 = nil; eng->d_dummy = nil;
        eng->d_h_state = nil; eng->d_recent_tokens = nil;
        eng->d_x_col_m = nil; eng->d_x_col_e = nil; eng->d_x_rot = nil;
        eng->d_tile_e = nil; eng->d_z_scar = nil; eng->d_z_e = nil;
        eng->d_x_in = nil; eng->d_x_norm = nil; eng->d_sub_out = nil; eng->d_h_tmp = nil; eng->d_hc_inj = nil;
        eng->d_work_a = nil; eng->d_work_b = nil; eng->d_work_c = nil;
        eng->d_work_d = nil; eng->d_work_e = nil; eng->d_work_sc = nil;
        eng->d_uscar_tmp = nil; eng->d_uscar_hits = nil; eng->d_engram_cat = nil;
        eng->d_moe_scores = nil; eng->d_moe_topk_ids = nil; eng->d_moe_topk_w = nil;
        eng->d_moe_gu = nil; eng->d_moe_act = nil; eng->d_moe_exp_out = nil; eng->d_moe_sh_out = nil;
        eng->moe_lru_pool_buf = nil; eng->d_moe_active_slots = nil; eng->d_iota_k = nil;
        eng->moe_lru.clear();
        eng->moe_lru_enabled = false;
        eng->d_logits = nil; eng->d_logits_work = nil; eng->d_probs_work = nil; eng->d_sample_meta = nil;
        eng->pso_embed = nil; eng->pso_prep_tiles = nil; eng->pso_prep_scar = nil;
        eng->pso_block_gemv = nil; eng->pso_raw_f16_gemv = nil; eng->pso_moe_route = nil;
        eng->pso_dn_conv = nil; eng->pso_dn_recur = nil; eng->pso_scache_mh = nil;
        eng->pso_engram_fuse = nil; eng->pso_elem_op = nil;
        eng->pso_sample = nil; eng->pso_uscar_query = nil;
        eng->lib = nil; eng->queue = nil; eng->device = nil;
    }
    if (eng->uscar_rw_mm.base_ptr != nullptr && eng->uscar_aligned_len > 0u) {
        ::munmap(eng->uscar_rw_mm.base_ptr, eng->uscar_aligned_len);
        eng->uscar_rw_mm.base_ptr = nullptr;
        eng->uscar_rw_mm.byte_len = 0u;
        eng->uscar_aligned_len    = 0u;
    }
    if (eng->uscar_rw_mm.fd >= 0) {
        ::close(eng->uscar_rw_mm.fd);
        eng->uscar_rw_mm.fd = -1;
    }
    eng->qw4_zc.release_all();
    scar_mmap_close(&eng->bpe_mm);
    scar_mmap_close(&eng->eng_mm);
    delete eng;
}

int scar_qw4_metal_reset_state(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return -1;
    @autoreleasepool {
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.dn_conv_ring) memset([ly.dn_conv_ring contents], 0, [ly.dn_conv_ring length]);
            if (ly.dn_state_s)   memset([ly.dn_state_s contents], 0, [ly.dn_state_s length]);
            ly.dn_conv_pos = 0u;
            if (ly.sc_w_fast)     memset([ly.sc_w_fast contents], 0, [ly.sc_w_fast length]);
            if (ly.sc_ring_k)     memset([ly.sc_ring_k contents], 0, [ly.sc_ring_k length]);
            if (ly.sc_ring_v)     memset([ly.sc_ring_v contents], 0, [ly.sc_ring_v length]);
            if (ly.sc_ring_sal)   memset([ly.sc_ring_sal contents], 0, [ly.sc_ring_sal length]);
            if (ly.sc_biorth_k)   memset([ly.sc_biorth_k contents], 0, [ly.sc_biorth_k length]);
            if (ly.sc_biorth_v)   memset([ly.sc_biorth_v contents], 0, [ly.sc_biorth_v length]);
            if (ly.sc_biorth_p)   memset([ly.sc_biorth_p contents], 0, [ly.sc_biorth_p length]);
            if (ly.sc_biorth_sal) memset([ly.sc_biorth_sal contents], 0, [ly.sc_biorth_sal length]);
            if (ly.sc_meta_buf)   memset([ly.sc_meta_buf contents], 0, [ly.sc_meta_buf length]);
            if (ly.ple_conv_ring) memset([ly.ple_conv_ring contents], 0, [ly.ple_conv_ring length]);
            ly.ple_conv_pos = 0u;
        }
        memset([eng->d_h_state contents], 0, [eng->d_h_state length]);
    }
    (void)scar_qw4_metal_clear_recent_tokens(eng);
    uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, eng->info.vocab_size);
    eng->ple_tok_hist[0] = ple_pad_id;
    eng->ple_tok_hist[1] = ple_pad_id;
    eng->ple_tok_hist[2] = ple_pad_id;
    eng->step_idx = 0ULL;
    eng->state_poisoned = false;
    return 0;
}

int scar_qw4_metal_clear_recent_tokens(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return -1;
    @autoreleasepool {
        if (eng->d_recent_tokens != nil) {
            memset([eng->d_recent_tokens contents], 0, [eng->d_recent_tokens length]);
        }
    }
    eng->recent_pos = 0u;
    eng->recent_len = 0u;
    return 0;
}

int scar_qw4_metal_get_info(const ScarQw4MetalEngine* eng, ScarQw4ModelInfo* out_info) {
    if (eng == nullptr || out_info == nullptr) return -1;
    *out_info = eng->info;
    return 0;
}

uint64_t scar_qw4_metal_state_bytes(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr) ? eng->state_bytes : 0ULL;
}

size_t scar_qw4_metal_window_count(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr) ? eng->qw4_zc.window_count() : 0u;
}

int scar_qw4_metal_is_zero_copy(const ScarQw4MetalEngine* eng) {
    /* Sovereign transparency: returns 1 iff FULL-model Zero-Copy Mode is active.
     * In Budgeted MoE LRU Mode (dense+shared ZC, routed experts LRU-staged), returns 0;
     * inspect wired_zc_bytes and LRU counters via scar_qw4_metal_get_lru_stats(). */
    return (eng != nullptr && !eng->moe_lru_enabled && eng->qw4_zc.verify_zero_copy()) ? 1 : 0;
}

int scar_qw4_metal_get_lru_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats) {
    if (eng == nullptr || out_stats == nullptr) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->enabled        = eng->moe_lru_enabled ? 1u : 0u;
    out_stats->wired_zc_bytes = (uint64_t)eng->qw4_zc.total_window_bytes();
    out_stats->file_bytes     = (uint64_t)eng->qw4_zc.file_len;
    if (eng->moe_lru_enabled) {
        out_stats->pool_slots      = eng->moe_lru.pool_slots;
        out_stats->pool_bytes      = eng->moe_lru.pool_bytes;
        out_stats->slot_stride     = eng->moe_lru.slot_stride;
        out_stats->cache_hits      = eng->moe_lru.cache_hits;
        out_stats->cache_misses    = eng->moe_lru.cache_misses;
        out_stats->cache_evictions = eng->moe_lru.cache_evictions;
    }
    return 0;
}

const ScarBpeView* scar_qw4_metal_get_bpe(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr && eng->has_bpe) ? &eng->bpe_view : nullptr;
}

int scar_qw4_metal_gdpr_wipe_0x00(ScarQw4MetalEngine* eng, uint64_t cartridge_hash) {
    if (eng == nullptr || !eng->has_uscar) return -1;
    /* Because uscar_zc is MAP_SHARED on the same inode, in-place 0x00 wipe is coherent with GPU immediately! */
    return uscar_v2_wipe_gdpr_0x00(&eng->uscar_rw_mm, cartridge_hash);
}

int scar_qw4_metal_step_token(
    ScarQw4MetalEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == nullptr || eng->state_poisoned || token_id >= eng->info.vocab_size) return -1;
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;

    /* Prepare EOS-safe 3-token PLE history (committed ONLY after GPU command buffer succeeds!) */
    uint32_t step_ple_hist[3];
    uint32_t commit_ple_hist[3];
    scar_qw4_ple_step_hist(
        eng->ple_tok_hist, token_id,
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, V,
        step_ple_hist, commit_ple_hist);

    int rc = -1;
    uint32_t old_recent_pos = eng->recent_pos;
    uint32_t old_recent_len = eng->recent_len;
    uint32_t old_recent_val = 0u;
    bool committed_any_cb = false;

    @autoreleasepool {
        if (eng->has_engram && eng->any_ple) {
            float* dst_cat = static_cast<float*>([eng->d_engram_cat contents]);
            if (scar_qw4_decode_engram_step_f32(&eng->eng_view, step_ple_hist, dst_cat) != 0) {
                return -1;
            }
        }

        /* Record current input token_id BEFORE readout sampling so 1-token self-loops are repulsed immediately */
        uint32_t* rec_p = static_cast<uint32_t*>([eng->d_recent_tokens contents]);
        old_recent_val = rec_p[eng->recent_pos];
        rec_p[eng->recent_pos] = token_id;
        eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
        if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;

        *static_cast<uint32_t*>([eng->d_uscar_hits contents]) = 0u;

        /* Full Zero-Copy: SINGLE MTLCommandBuffer/token (100% Zero-Sync).
         * Budgeted MoE LRU: commits after each MoE layer's router + shared expert to fetch <=K misses. */
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
        if (cmd == nil || enc == nil) {
            goto step_fail;
        }

        /* 1. O(1) embed_tokens single-row decode into h_state[hc_count * D] */
        {
            ScarGpuQw4ElemParams ep = {};
            ep.aux0 = token_id;
            ep.aux1 = eng->info.hc_count;
            uint32_t n_tiles = qw4_gemv_num_tiles(eng->embed_tokens.gp);
            [enc setComputePipelineState:eng->pso_embed];
            [enc setBytes:&eng->embed_tokens.gp length:sizeof(eng->embed_tokens.gp) atIndex:0];
            [enc setBuffer:eng->embed_tokens.buf offset:eng->embed_tokens.rel_off atIndex:1];
            [enc setBuffer:eng->d_e8_lut offset:0 atIndex:2];
            [enc setBuffer:eng->d_d4_lut offset:0 atIndex:3];
            [enc setBuffer:eng->d_signs64 offset:0 atIndex:4];
            [enc setBuffer:eng->d_h_state offset:0 atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_embed), 1, 1)];
        }

        /* 2. All layers inside the SAME command buffer */
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4MtlLayer& ly = eng->layers[l];

            /* Optional Layer-1 PLE/Engram fuse (Qwen4MoeTextPLELayer exact equation) */
            if (ly.has_ple) {
                qw4_encode_block_gemv(eng, enc, ly.ple_key_proj, eng->d_engram_cat, 0u, eng->d_work_b, 0u);
                qw4_encode_block_gemv(eng, enc, ly.ple_value_proj, eng->d_engram_cat, 0u, eng->d_work_c, 0u);

                ScarGpuEngramFuseParams fp = {};
                fp.d_model       = D;
                fp.hc_count      = eng->info.hc_count;
                fp.conv_kernel   = ly.ple_conv_k;
                fp.conv_pos      = ly.ple_conv_pos;
                fp.e_dim         = ly.ple_key_proj.rows;
                fp.batch_size    = 1u;
                fp.flags         = (ly.ple_conv_k > 0u ? 1u : 0u) |
                                   (ly.ple_norm_key.present ? 2u : 0u) |
                                   (ly.ple_norm_query.present ? 4u : 0u) |
                                   (ly.ple_norm_conv.present ? 8u : 0u);
                fp.conv_dilation = (ly.ple_conv_k > 0u && ly.ple_conv_dil > 0u) ? ly.ple_conv_dil : 1u;
                [enc setComputePipelineState:eng->pso_engram_fuse];
                [enc setBytes:&fp length:sizeof(fp) atIndex:0];
                [enc setBuffer:eng->d_work_b offset:0 atIndex:1];
                [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
                if ((fp.flags & 2u) != 0u) [enc setBuffer:ly.ple_norm_key.buf offset:ly.ple_norm_key.rel_off atIndex:3];
                else                       [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                if (ly.ple_conv_k > 0u) {
                    [enc setBuffer:ly.ple_conv1d.buf offset:ly.ple_conv1d.rel_off atIndex:4];
                    [enc setBuffer:ly.ple_conv_ring offset:0 atIndex:5];
                } else {
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                }
                [enc setBuffer:eng->d_h_state offset:0 atIndex:6];
                if ((fp.flags & 4u) != 0u) [enc setBuffer:ly.ple_norm_query.buf offset:ly.ple_norm_query.rel_off atIndex:7];
                else                       [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
                if ((fp.flags & 8u) != 0u) [enc setBuffer:ly.ple_norm_conv.buf offset:ly.ple_norm_conv.rel_off atIndex:8];
                else                       [enc setBuffer:eng->d_dummy offset:0 atIndex:8];
                [enc setBuffer:eng->d_work_a offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_engram_fuse), 1, 1)];
            }

            /* Attention / Recurrence sublayer */
            if (ly.has_deltanet || ly.has_scache) {
                id<MTLBuffer> sub_in_buf = eng->d_h_state;
                if (ly.has_hc) {
                    qw4_encode_hc_mix_input(eng, enc, ly.hc_attn_norm, ly.hc_attn_down,
                                            ly.hc_attn_up, &ly.hc_attn_inject, eng->d_x_in, eng->d_hc_inj);
                    sub_in_buf = eng->d_x_in;
                }
                if (ly.input_norm.present) {
                    qw4_encode_rms_2e(eng, enc, sub_in_buf, &ly.input_norm, 1u, D, 0u, 1u, eng->d_x_norm);
                }
                id<MTLBuffer> norm_in = ly.input_norm.present ? eng->d_x_norm : sub_in_buf;

                if (ly.has_deltanet) {
                    qw4_encode_block_gemv(eng, enc, ly.dn_in_qkv, norm_in, 0u, eng->d_work_a, 0u);
                    if (ly.dn_in_z.present) qw4_encode_block_gemv(eng, enc, ly.dn_in_z, norm_in, 0u, eng->d_work_b, 0u);
                    qw4_encode_block_gemv(eng, enc, ly.dn_in_a, norm_in, 0u, eng->d_work_c, 0u);
                    qw4_encode_block_gemv(eng, enc, ly.dn_in_b, norm_in, 0u, eng->d_work_d, 0u);

                    ScarGpuDeltaNetStepParams dp = {};
                    dp.d_model     = D;
                    dp.num_k_heads = ly.dn_num_k_heads;
                    dp.num_v_heads = ly.dn_num_v_heads;
                    dp.k_head_dim  = ly.dn_k_dim;
                    dp.v_head_dim  = ly.dn_v_dim;
                    dp.conv_kernel = ly.dn_conv_k;
                    dp.conv_pos    = ly.dn_conv_pos;
                    dp.batch_size  = 1u;
                    dp.has_norm    = ly.dn_norm.present ? 1u : 0u;
                    dp.has_z_gate  = ly.dn_in_z.present ? 1u : 0u;

                    [enc setComputePipelineState:eng->pso_dn_conv];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                    [enc setBuffer:eng->d_work_a offset:0 atIndex:1];
                    [enc setBuffer:ly.dn_conv1d.buf offset:ly.dn_conv1d.rel_off atIndex:2];
                    [enc setBuffer:ly.dn_conv_ring offset:0 atIndex:3];
                    [enc setBuffer:eng->d_work_e offset:0 atIndex:4];
                    NSUInteger c_tg = scar_metal_clamped_tg(eng->pso_dn_conv, 64u);
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.dn_qkv_total + c_tg - 1u) / c_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];

                    [enc setComputePipelineState:eng->pso_dn_recur];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                    [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
                    [enc setBuffer:(ly.dn_in_z.present ? eng->d_work_b : eng->d_dummy) offset:0 atIndex:2];
                    [enc setBuffer:eng->d_work_c offset:0 atIndex:3];
                    [enc setBuffer:eng->d_work_d offset:0 atIndex:4];
                    [enc setBuffer:ly.dn_a_log.buf offset:ly.dn_a_log.rel_off atIndex:5];
                    [enc setBuffer:ly.dn_dt_bias.buf offset:ly.dn_dt_bias.rel_off atIndex:6];
                    if (ly.dn_norm.present) [enc setBuffer:ly.dn_norm.buf offset:ly.dn_norm.rel_off atIndex:7];
                    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
                    [enc setBuffer:ly.dn_state_s offset:0 atIndex:8];
                    [enc setBuffer:eng->d_work_a offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(ly.dn_num_v_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_dn_recur, 128u), 1, 1)];

                    qw4_encode_block_gemv(eng, enc, ly.dn_out_proj, eng->d_work_a, 0u, eng->d_sub_out, 0u);
                } else {
                    /* Transplanted Sovereign Native GQA SCache MH O(1) */
                    if (ly.qsa_has_gate != 0u) {
                        qw4_encode_block_gemv(eng, enc, ly.qsa_q, norm_in, 0u, eng->d_work_e, 0u);
                        ScarGpuQw4ElemParams dep = {};
                        dep.dim       = ly.qsa_o_in;
                        dep.group_dim = ly.qsa_hd;
                        dep.mode      = 7u;
                        NSUInteger d_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [enc setComputePipelineState:eng->pso_elem_op];
                        [enc setBytes:&dep length:sizeof(dep) atIndex:0];
                        [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                        [enc setBuffer:eng->d_work_a offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + d_tg - 1u) / d_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(d_tg, 1, 1)];
                    } else {
                        qw4_encode_block_gemv(eng, enc, ly.qsa_q, norm_in, 0u, eng->d_work_a, 0u);
                    }
                    qw4_encode_block_gemv(eng, enc, ly.qsa_k, norm_in, 0u, eng->d_work_b, 0u);
                    qw4_encode_block_gemv(eng, enc, ly.qsa_v, norm_in, 0u, eng->d_work_c, 0u);

                    ScarGpuQw4ScacheParams sp = {};
                    sp.d_model      = D;
                    sp.h_kv_sub     = ly.qsa_h_kv_sub;
                    sp.q_in_dim     = ly.qsa_o_in;
                    sp.kv_in_dim    = ly.qsa_kv_out;
                    sp.ring_len     = eng->cfg.ring_len;
                    sp.biorth_slots = eng->cfg.biorth_slots;
                    sp.sub_d        = ly.qsa_sub_d;
                    sp.q_norm_dim   = ly.qsa_q_norm.present ? ly.qsa_hd : 0u;
                    sp.k_norm_dim   = ly.qsa_k_norm.present ? ly.qsa_hd : 0u;
                    sp.has_uscar    = eng->has_uscar ? 1u : 0u;
                    sp.head_dim     = ly.qsa_hd;
                    sp.n_q_heads    = ly.qsa_n_q;
                    sp.step_idx     = (uint32_t)eng->step_idx;
                    sp.n_kv_heads   = ly.qsa_n_kv;
                    sp.sal_decay    = eng->cfg.sal_decay;
                    sp.surp_thresh  = eng->cfg.surp_thresh;

                    [enc setComputePipelineState:eng->pso_scache_mh];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
                    [enc setBuffer:eng->d_work_a offset:0 atIndex:1];
                    [enc setBuffer:eng->d_work_b offset:0 atIndex:2];
                    [enc setBuffer:eng->d_work_c offset:0 atIndex:3];
                    if (sp.q_norm_dim > 0u) [enc setBuffer:ly.qsa_q_norm.buf offset:ly.qsa_q_norm.rel_off atIndex:4];
                    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
                    if (sp.k_norm_dim > 0u) [enc setBuffer:ly.qsa_k_norm.buf offset:ly.qsa_k_norm.rel_off atIndex:5];
                    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                    [enc setBuffer:ly.sc_w_fast offset:0 atIndex:6];
                    [enc setBuffer:ly.sc_ring_k offset:0 atIndex:7];
                    [enc setBuffer:ly.sc_ring_v offset:0 atIndex:8];
                    [enc setBuffer:ly.sc_ring_sal offset:0 atIndex:9];
                    [enc setBuffer:ly.sc_biorth_k offset:0 atIndex:10];
                    [enc setBuffer:ly.sc_biorth_v offset:0 atIndex:11];
                    [enc setBuffer:ly.sc_biorth_p offset:0 atIndex:12];
                    [enc setBuffer:ly.sc_biorth_sal offset:0 atIndex:13];
                    [enc setBuffer:eng->d_work_sc offset:0 atIndex:14];
                    [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:15];
                    [enc setBuffer:eng->d_work_e offset:0 atIndex:16]; /* y_sc[o_in] output (dead after de-interleave) */
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_scache_mh), 1, 1)];

                    /* Optional .uscar v2 O(1) GPU query reusing canonical k_uscar_v2_query_o1 */
                    if (eng->has_uscar) {
                        ScarGpuUscarQueryParams up = {};
                        up.n_rows               = 1u;
                        up.d_world              = eng->uscar_hdr.d_world;
                        up.d_bus                = eng->uscar_hdr.d_bus;
                        up.uscar_num_buckets    = eng->uscar_hdr.num_buckets;
                        up.uscar_max_leaf_cap   = eng->uscar_hdr.max_leaf_cap;
                        up.uscar_num_cartridges = eng->uscar_hdr.num_cartridges;
                        up.uscar_top_m          = (eng->uscar_hdr.top_m_buckets > 0u) ? eng->uscar_hdr.top_m_buckets : 1u;
                        up.count_hits           = 1u;
                        [enc setComputePipelineState:eng->pso_uscar_query];
                        [enc setBytes:&up length:sizeof(up) atIndex:0];
                        [enc setBuffer:eng->d_work_sc offset:0 atIndex:1]; /* qu_D at offset 0 of d_work_sc */
                        [enc setBuffer:eng->d_e8_lut offset:0 atIndex:2];
                        [enc setBuffer:eng->uscar_buf offset:0 atIndex:3];
                        [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:4];
                        [enc setBuffer:eng->d_uscar_hits offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_uscar_query), 1, 1)];
                    }

                    /* SCache finish: y_sc[o_in] + optional 0.5*uscar_tmp[idx % D] + optional C^1 Q-gate -> d_work_d[o_in] */
                    {
                        ScarGpuQw4ElemParams ep = {};
                        ep.dim       = ly.qsa_o_in;
                        ep.group_dim = D;
                        ep.mode      = 5u;
                        ep.aux0      = eng->has_uscar ? 1u : 0u;
                        ep.aux1      = ly.qsa_has_gate;
                        NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [enc setComputePipelineState:eng->pso_elem_op];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                        [enc setBuffer:eng->d_work_e offset:0 atIndex:1];     /* y_sc[o_in] */
                        [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:2];  /* uscar_tmp[D] */
                        [enc setBuffer:eng->d_work_a offset:0 atIndex:3];     /* q_raw[2*o_in] */
                        [enc setBuffer:eng->d_work_d offset:0 atIndex:4];     /* y_o_in[o_in] */
                        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + e_tg - 1u) / e_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                    }
                    qw4_encode_block_gemv(eng, enc, ly.qsa_o, eng->d_work_d, 0u, eng->d_sub_out, 0u);
                }

                /* Residual add into h_state[hc_count * D] (weighted by d_hc_inj when has_hc) */
                {
                    ScarGpuQw4ElemParams ep = {};
                    ep.dim        = D;
                    ep.num_groups = eng->info.hc_count;
                    ep.mode       = 2u;
                    ep.aux0       = ly.has_hc ? 1u : 0u;
                    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                    [enc setComputePipelineState:eng->pso_elem_op];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                    [enc setBuffer:eng->d_sub_out offset:0 atIndex:1];
                    [enc setBuffer:(ly.has_hc ? eng->d_hc_inj : eng->d_dummy) offset:0 atIndex:2];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                    [enc setBuffer:eng->d_h_state offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                }
            }

            /* GPU-Only Zero-Sync MoE Top-K Sublayer */
            if (ly.has_moe) {
                id<MTLBuffer> sub_in_buf = eng->d_h_state;
                if (ly.has_hc) {
                    qw4_encode_hc_mix_input(eng, enc, ly.hc_mlp_norm, ly.hc_mlp_down,
                                            ly.hc_mlp_up, &ly.hc_mlp_inject, eng->d_x_in, eng->d_hc_inj);
                    sub_in_buf = eng->d_x_in;
                }
                if (ly.post_attn_norm.present) {
                    qw4_encode_rms_2e(eng, enc, sub_in_buf, &ly.post_attn_norm, 1u, D, 0u, 1u, eng->d_x_norm);
                }
                id<MTLBuffer> norm_in = ly.post_attn_norm.present ? eng->d_x_norm : sub_in_buf;

                /* 1. Router scores (raw FP16) + Tsallis-1.5 Top-K selection on GPU */
                qw4_encode_raw_f16_gemv(eng, enc, ly.moe_gate, norm_in, eng->d_moe_scores, 0u, 0u, 0u, 1.0f);
                uint32_t K = std::min(eng->info.moe_top_k, std::min(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
                if (K == 0u) K = 1u;
                {
                    ScarGpuMoeRouteParams mp = {};
                    mp.d_model        = D;
                    mp.moe_inter      = ly.moe_inter;
                    mp.num_experts    = ly.moe_num_experts;
                    mp.top_k          = K;
                    mp.has_shared     = ly.moe_has_shared;
                    mp.norm_topk_prob = 1u;
                    [enc setComputePipelineState:eng->pso_moe_route];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                    [enc setBuffer:eng->d_moe_scores offset:0 atIndex:1];
                    [enc setBuffer:eng->d_moe_topk_ids offset:0 atIndex:2];
                    [enc setBuffer:eng->d_moe_topk_w offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_moe_route, 128u), 1, 1)];
                }

                /* 2. Unified Zero-Copy shared expert (runs BEFORE LRU CB split; zero overlap with d_moe_topk_ids/w[0..7]) */
                qw4_encode_moe_shared_expert(eng, enc, ly, norm_in);

                /* 3. Routed Top-K MoE experts: Full Zero-Copy (0 extra CBs) vs Budgeted MoE Expert LRU */
                id<MTLBuffer> moe_blob_buf  = ly.moe_slab_buf;
                NSUInteger    moe_blob_off  = ly.moe_slab_rel_off;
                id<MTLBuffer> moe_slots_buf = ly.moe_slots_buf;
                id<MTLBuffer> moe_ids_buf   = eng->d_moe_topk_ids;

                if (eng->moe_lru_enabled) {
                    [enc endEncoding];
                    enc = nil;
                    committed_any_cb = true;
                    if (scar_metal_commit_and_wait_common(cmd, -1) != 0) goto step_fail;
                    cmd = nil;
                    if (qw4_moe_lru_resolve_layer(eng, l, ly, K) != 0) goto step_fail;
                    cmd = [eng->queue commandBuffer];
                    enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
                    if (cmd == nil || enc == nil) goto step_fail;
                    moe_blob_buf  = eng->moe_lru_pool_buf;
                    moe_blob_off  = 0u;
                    moe_slots_buf = eng->d_moe_active_slots;
                    moe_ids_buf   = eng->d_iota_k;
                }

                /* Indirect MoE gate_up [K x 2*inter] -> C^1 gated mul -> Indirect MoE down [K x D] */
                qw4_encode_moe_slot_gemv(eng, enc, moe_blob_buf, moe_blob_off, moe_slots_buf, moe_ids_buf,
                                         1u, 0u, K, ly.moe_max_tiles_gu, ly.moe_max_scar_gu, 2u * ly.moe_inter,
                                         0u, 2u * ly.moe_inter, norm_in, eng->d_moe_gu, 0u);
                {
                    ScarGpuQw4ElemParams ep = {};
                    ep.dim  = ly.moe_inter;
                    ep.mode = 1u;
                    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                    [enc setComputePipelineState:eng->pso_elem_op];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                    [enc setBuffer:eng->d_moe_gu offset:0 atIndex:1];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                    [enc setBuffer:eng->d_moe_act offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.moe_inter + e_tg - 1u) / e_tg, K, 1)
                        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                }
                qw4_encode_moe_slot_gemv(eng, enc, moe_blob_buf, moe_blob_off, moe_slots_buf, moe_ids_buf,
                                         2u, 0u, K, ly.moe_max_tiles_dn, ly.moe_max_scar_dn, D,
                                         ly.moe_inter, D, eng->d_moe_act, eng->d_moe_exp_out, 0u);

                /* 4. Weighted accumulate + residual add into h_state */
                {
                    ScarGpuQw4ElemParams ep = {};
                    ep.dim        = D;
                    ep.num_groups = K;
                    ep.mode       = 3u;
                    ep.aux0       = ly.moe_has_shared;
                    ep.aux1       = ly.moe_shared_gate.present ? 1u : 0u;
                    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                    [enc setComputePipelineState:eng->pso_elem_op];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                    [enc setBuffer:eng->d_moe_exp_out offset:0 atIndex:1];
                    [enc setBuffer:eng->d_moe_topk_w offset:0 atIndex:2];
                    [enc setBuffer:eng->d_moe_sh_out offset:0 atIndex:3];
                    [enc setBuffer:eng->d_sub_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                }
                {
                    ScarGpuQw4ElemParams ep = {};
                    ep.dim        = D;
                    ep.num_groups = eng->info.hc_count;
                    ep.mode       = 2u;
                    ep.aux0       = ly.has_hc ? 1u : 0u;
                    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                    [enc setComputePipelineState:eng->pso_elem_op];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                    [enc setBuffer:eng->d_sub_out offset:0 atIndex:1];
                    [enc setBuffer:(ly.has_hc ? eng->d_hc_inj : eng->d_dummy) offset:0 atIndex:2];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                    [enc setBuffer:eng->d_h_state offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                }
            }
        }

        /* 3. Root output contraction (hyper_connection_mixer OR HC collapse) + optional final_norm -> lm_head */
        if (eng->has_final_hc) {
            id<MTLBuffer> fhc_dst = eng->final_norm.present ? eng->d_x_in : eng->d_x_norm;
            qw4_encode_hc_mix_input(eng, enc, eng->final_hc_norm, eng->final_hc_down,
                                    eng->final_hc_up, nullptr, fhc_dst, nil);
            if (eng->final_norm.present) {
                qw4_encode_rms_2e(eng, enc, eng->d_x_in, &eng->final_norm, 1u, D, 0u, 1u, eng->d_x_norm);
            }
        } else {
            id<MTLBuffer> final_in = eng->d_h_state;
            if (eng->info.hc_count > 1u) {
                ScarGpuQw4ElemParams ep = {};
                ep.dim        = D;
                ep.num_groups = eng->info.hc_count;
                ep.mode       = 4u;
                NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                [enc setComputePipelineState:eng->pso_elem_op];
                [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                [enc setBuffer:eng->d_h_state offset:0 atIndex:1];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                [enc setBuffer:eng->d_x_in offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                final_in = eng->d_x_in;
            }
            id<MTLBuffer> lm_in = final_in;
            if (eng->final_norm.present) {
                qw4_encode_rms_2e(eng, enc, final_in, &eng->final_norm, 1u, D, 0u, 1u, eng->d_x_norm);
                lm_in = eng->d_x_norm;
            }
            qw4_encode_block_gemv(eng, enc, eng->lm_head, lm_in, 0u, eng->d_logits, 0u);
        }
        if (eng->has_final_hc) {
            qw4_encode_block_gemv(eng, enc, eng->lm_head, eng->d_x_norm, 0u, eng->d_logits, 0u);
        }

        /* 4. Sovereign Post-Transformer Readout (Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC) */
        {
            ScarGpuQw4SampleParams sp = {};
            sp.vocab_size    = V;
            sp.step_idx      = (uint32_t)eng->step_idx;
            sp.inv_temp      = eng->cfg.inv_temp;
            sp.vacuum_kappa  = eng->cfg.vacuum_kappa;
            sp.u_qmc         = scar_core_noble8_qmc_u01_f32(eng->step_idx, 0, 0);
            sp.anti_loop_pen = eng->cfg.anti_loop_pen;
            sp.recent_len    = eng->recent_len;
            sp.flags         = 0u;
            [enc setComputePipelineState:eng->pso_sample];
            [enc setBytes:&sp length:sizeof(sp) atIndex:0];
            [enc setBuffer:eng->d_logits offset:0 atIndex:1];
            [enc setBuffer:eng->d_logits_work offset:0 atIndex:2];
            [enc setBuffer:eng->d_probs_work offset:0 atIndex:3];
            [enc setBuffer:eng->d_recent_tokens offset:0 atIndex:4];
            [enc setBuffer:eng->d_sample_meta offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_sample, 1024u), 1, 1)];
        }

        [enc endEncoding];
        enc = nil;
        committed_any_cb = true;
        rc = scar_metal_commit_and_wait_common(cmd, -1);
        cmd = nil;
        if (rc != 0) {
            goto step_fail;
        }

        /* Commit PLE token history & circular conv positions ONLY after GPU command buffer succeeds */
        memcpy(eng->ple_tok_hist, commit_ple_hist, sizeof(eng->ple_tok_hist));
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.has_ple && ly.ple_conv_ring_len > 0u) {
                ly.ple_conv_pos = (ly.ple_conv_pos + 1u) % ly.ple_conv_ring_len;
            }
            if (ly.has_deltanet && ly.dn_conv_k > 0u) {
                ly.dn_conv_pos = (ly.dn_conv_pos + 1u) % ly.dn_conv_k;
            }
        }

        if (out_logits_opt != nullptr) {
            memcpy(out_logits_opt, [eng->d_logits contents], (size_t)V * sizeof(float));
        }

        if (out_metrics != nullptr) {
            const uint32_t* sm = static_cast<const uint32_t*>([eng->d_sample_meta contents]);
            double innov_sum = 0.0;
            uint32_t innov_cnt = 0u;
            for (const Qw4MtlLayer& ly : eng->layers) {
                if (ly.has_scache && ly.sc_meta_buf != nil) {
                    const uint32_t* lm = static_cast<const uint32_t*>([ly.sc_meta_buf contents]);
                    float iv = scar_bits_to_f32(lm[3]);
                    innov_sum += (double)iv;
                    innov_cnt++;
                }
            }
            out_metrics->chosen_token      = sm[0];
            out_metrics->is_vacuum         = sm[1];
            out_metrics->support_size      = sm[2];
            out_metrics->uscar_hits        = *static_cast<const uint32_t*>([eng->d_uscar_hits contents]);
            out_metrics->max_prob          = scar_bits_to_f32(sm[3]);
            out_metrics->scache_innovation = (innov_cnt > 0u) ? (float)(innov_sum / (double)innov_cnt) : 0.0f;
            out_metrics->state_bytes       = eng->state_bytes;
            out_metrics->delta_bytes       = (int64_t)eng->state_bytes - (int64_t)eng->init_state_bytes;
            out_metrics->step_idx          = (uint32_t)eng->step_idx; /* 0-based step index matching C99 */
            out_metrics->pad0              = 0u;
        }
        eng->step_idx++;
        return 0;

    step_fail:
        if (enc != nil) {
            [enc endEncoding];
            enc = nil;
        }
        rec_p[old_recent_pos] = old_recent_val;
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        if (committed_any_cb) {
            eng->state_poisoned = true;
        }
        return -1;
    }
}

} /* extern "C" */

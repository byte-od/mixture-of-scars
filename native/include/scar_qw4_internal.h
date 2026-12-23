/*
 * native/include/scar_qw4_internal.h
 *
 * Strictly internal DRY-First Route-1 (Qwen4-35B-SCache) helpers shared by
 * C99 CPU (scar_qw4_engine_cpu.c), Apple Metal (scar_qw4_metal.mm), and
 * NVIDIA CUDA (scar_qw4_cuda.cu). Excluded from SCAR_PUBLIC_HEADERS and
 * Makefile.physics (zero coupling to core SCARFD10 or scientific codecs).
 */

#ifndef SCAR_QW4_INTERNAL_H
#define SCAR_QW4_INTERNAL_H

#include "scar_codec_internal.h"
#include "scar_qw4_engine.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t meta_u32_len;
    size_t   w_fast_bytes;
    size_t   ring_kv_bytes;
    size_t   ring_attn_bytes;
    size_t   ring_aux_bytes;     /* ring_attn_bytes + (K>=2 ? ring_len*4 : 0) co-located in 1 GPU buffer -> 0 extra bindings */
    size_t   sink_kv_bytes;
    size_t   biorth_kv_bytes;
    size_t   biorth_scalar_bytes;
    size_t   biorth_ginv_bytes;
    size_t   meta_bytes;
    uint64_t total_layer_bytes;
} ScarQw4ScacheLayerSizes;

/* Wave 2D-2/2D-3 DRY: Single-source state_v2_flags resolver shared by C99, Metal, CUDA & state_bind_init_common. */
static inline uint32_t scar_qw4_state_v2_flags_from_cfg(const ScarQw4EngineConfig* cfg) {
    if (cfg == NULL) return 0u;
    uint32_t f = 0u;
    if (cfg->ring_fp16    != 0) f |= SCAR_QW4_STATE_FLAG_RING_FP16;
    if (cfg->ring_elastic != 0) f |= SCAR_QW4_STATE_FLAG_RING_ELASTIC;
    if (cfg->num_ring_banks >= 2u &&
        scar_qw4_banks_have_flag(cfg->ring_banks, cfg->num_ring_banks, SCAR_QW4_BANK_SUPERSEDE)) {
        f |= SCAR_QW4_STATE_FLAG_HAS_RING_TAG;
    }
    return f;
}

/* Wave 2D-2 DRY: Single-source host guard deciding whether Kernel 6b (Biorth update) may fire on step_idx
 * (handles FREEZE_ONCE spill into Bank 0 identically across Apple Metal & NVIDIA CUDA). */
static inline int scar_qw4_should_dispatch_biorth(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t write_bank,
    uint32_t ring_len,
    uint32_t sink_len,
    uint32_t biorth_slots,
    uint64_t step_idx
) {
    if (biorth_slots == 0u) return 0;
    uint32_t nb = (num_banks > 0u) ? num_banks : 1u;
    uint32_t wb = (nb >= 2u && write_bank < nb) ? write_bank : 0u;
    uint32_t eff_sink = (sink_len < ring_len) ? sink_len : ring_len;
    if (nb <= 1u || banks == NULL) {
        return (step_idx >= (uint64_t)ring_len + (uint64_t)eff_sink) ? 1 : 0;
    }
    uint32_t pol = banks[wb].policy_flags;
    int wb_promotes = ((pol & SCAR_QW4_BANK_PROMOTE) != 0u) ? 1 : 0;
    int wb_freeze   = ((pol & SCAR_QW4_BANK_FREEZE_ONCE) != 0u) ? 1 : 0;
    int b0_promotes = ((banks[0].policy_flags & SCAR_QW4_BANK_PROMOTE) != 0u) ? 1 : 0;
    if (!wb_promotes && !(wb_freeze && b0_promotes)) return 0;
    uint64_t min_evict = wb_freeze
        ? ((uint64_t)banks[wb].cap + (uint64_t)banks[0].cap + (uint64_t)eff_sink)
        : ((uint64_t)banks[wb].cap + ((wb == 0u) ? (uint64_t)eff_sink : 0ULL));
    return (step_idx >= min_evict) ? 1 : 0;
}

/* Single-source overflow-checked per-layer SCache O(1) persistent buffer sizing
 * (shared across C99 CPU, Apple Metal, and NVIDIA CUDA; max_single_buf == 0u disables per-buffer cap). */
static inline int scar_qw4_calc_scache_layer_sizes(
    uint32_t kv_out,
    uint32_t n_kv,
    uint32_t sub_d,
    const ScarQw4EngineConfig* cfg,
    size_t max_single_buf,
    ScarQw4ScacheLayerSizes* out_sz
) {
    if (cfg == NULL || out_sz == NULL || kv_out == 0u || n_kv == 0u || sub_d == 0u) return -1;
    memset(out_sz, 0, sizeof(*out_sz));
    const uint32_t nb        = (cfg->num_ring_banks > 0u) ? cfg->num_ring_banks : 1u;
    const uint32_t kb        = (cfg->biorth_buckets > 0u) ? cfg->biorth_buckets : 1u;
    if (!scar_core_qw4_biorth_geom_valid(cfg->biorth_slots, kb, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) return -1;
    const uint32_t b_sub     = cfg->biorth_slots / kb;
    const int      is_el     = (cfg->ring_elastic != 0) ? 1 : 0;
    const int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    const int      has_tag   = (nb >= 2u && scar_qw4_banks_have_flag(cfg->ring_banks, nb, SCAR_QW4_BANK_SUPERSEDE)) ? 1 : 0;
    const int      is_fp16   = (cfg->ring_fp16 != 0) ? 1 : 0;
    const size_t   ring_elem_bytes = is_fp16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t aux_rows        = scar_core_qw4_ring_aux_rows(n_kv, has_birth, has_tag, is_fp16);
    const uint32_t meta_u32_len    = scar_core_qw4_sc_meta_len_ex(n_kv, nb, kb);
    size_t bsub_sq = 0u, n_kv_kb = 0u;
    if (meta_u32_len == 0u ||
        scar_checked_mul_sz((size_t)b_sub, (size_t)b_sub, &bsub_sq) != 0 ||
        scar_checked_mul_sz((size_t)n_kv, (size_t)kb, &n_kv_kb) != 0 ||
        scar_checked_mul3_sz((size_t)kv_out, (size_t)sub_d, sizeof(float), &out_sz->w_fast_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->ring_len, (size_t)kv_out, ring_elem_bytes, &out_sz->ring_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->ring_len, sizeof(uint32_t), &out_sz->ring_attn_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)aux_rows, (size_t)cfg->ring_len, sizeof(uint32_t), &out_sz->ring_aux_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->sink_len, (size_t)kv_out, sizeof(float), &out_sz->sink_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->biorth_slots, (size_t)kv_out, sizeof(float), &out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->biorth_slots, sizeof(float), &out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_mul3_sz(n_kv_kb, bsub_sq, sizeof(float), &out_sz->biorth_ginv_bytes) != 0 ||
        scar_checked_mul_sz((size_t)meta_u32_len, sizeof(uint32_t), &out_sz->meta_bytes) != 0) {
        memset(out_sz, 0, sizeof(*out_sz));
        return -1;
    }
    if (max_single_buf > 0u &&
        (out_sz->w_fast_bytes > max_single_buf ||
         out_sz->ring_kv_bytes > max_single_buf ||
         out_sz->ring_aux_bytes > max_single_buf ||
         out_sz->sink_kv_bytes > max_single_buf ||
         out_sz->biorth_kv_bytes > max_single_buf ||
         out_sz->biorth_scalar_bytes > max_single_buf ||
         out_sz->biorth_ginv_bytes > max_single_buf ||
         out_sz->meta_bytes > max_single_buf)) {
        memset(out_sz, 0, sizeof(*out_sz));
        return -1;
    }
    uint64_t tot = 0ULL;
    if (scar_checked_add_u64(&tot, (uint64_t)out_sz->w_fast_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->ring_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->ring_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->ring_aux_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->sink_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->sink_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_ginv_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->meta_bytes) != 0) {
        memset(out_sz, 0, sizeof(*out_sz));
        return -1;
    }
    out_sz->meta_u32_len      = meta_u32_len;
    out_sz->total_layer_bytes = tot;
    return 0;
}

/* Single-source host/UMA O(1) ScarRingBank selective clear for one SCache layer (shared by C99 CPU & Apple Metal UMA).
 * Uses void* ring_k/v + ring_fp16 elem_bytes (Law-8 strict-aliasing safe, zero 2x overflow under --ring-fp16)
 * and clears ring_attn_q15, ring_birth, ring_tag, and ring_kv_exp uniformly. */
static inline void scar_qw4_scache_clear_banks_host(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t bank_mask,
    uint32_t ring_len,
    uint32_t kv_out,
    uint32_t n_kv,
    int ring_fp16,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* ring_birth_opt,
    uint32_t* ring_tag_opt,
    uint32_t* ring_kv_exp_opt,
    uint32_t* bank_state_base_opt,
    uint32_t* legacy_rpos_opt,
    uint32_t* legacy_rval_opt
) {
    if (banks == NULL || bank_mask == 0u || ring_k == NULL || ring_v == NULL || ring_attn_q15 == NULL) return;
    const size_t elem_b = ring_fp16 ? sizeof(uint16_t) : sizeof(float);
    uint8_t* rk_b = (uint8_t*)ring_k;
    uint8_t* rv_b = (uint8_t*)ring_v;
    for (uint32_t b = 0u; b < num_banks; ++b) {
        if ((bank_mask & (1u << b)) == 0u) continue;
        const uint32_t off = banks[b].offset;
        const uint32_t cap = banks[b].cap;
        memset(rk_b + (size_t)off * (size_t)kv_out * elem_b, 0, (size_t)cap * (size_t)kv_out * elem_b);
        memset(rv_b + (size_t)off * (size_t)kv_out * elem_b, 0, (size_t)cap * (size_t)kv_out * elem_b);
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            memset(ring_attn_q15 + (size_t)hkv * (size_t)ring_len + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
            if (ring_kv_exp_opt != NULL) {
                memset(ring_kv_exp_opt + (size_t)hkv * (size_t)ring_len + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
            }
        }
        if (ring_birth_opt != NULL) {
            memset(ring_birth_opt + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
        }
        if (ring_tag_opt != NULL) {
            memset(ring_tag_opt + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
        }
        if (bank_state_base_opt != NULL) {
            memset(bank_state_base_opt + (size_t)b * SCAR_QW4_SC_META_BANK_WORDS, 0,
                   SCAR_QW4_SC_META_BANK_WORDS * sizeof(uint32_t));
        }
        if (b == 0u) {
            if (legacy_rpos_opt != NULL) *legacy_rpos_opt = 0u;
            if (legacy_rval_opt != NULL) *legacy_rval_opt = 0u;
        }
    }
}

/* Wave 2D-2 DRY: Scalar-swap 3-reversal range helper for zero-scratch O(1) chronological linearization. */
static inline void scar_qw4_scache_swap_slot_host(
    uint32_t ga,
    uint32_t gb,
    uint32_t ring_len,
    uint32_t kv_out,
    uint32_t n_kv,
    int ring_fp16,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* ring_birth,
    uint32_t* ring_tag,
    uint32_t* ring_kv_exp_opt
) {
    if (ga == gb) return;
    if (ring_fp16) {
        uint16_t* rka = (uint16_t*)ring_k + (size_t)ga * (size_t)kv_out;
        uint16_t* rkb = (uint16_t*)ring_k + (size_t)gb * (size_t)kv_out;
        uint16_t* rva = (uint16_t*)ring_v + (size_t)ga * (size_t)kv_out;
        uint16_t* rvb = (uint16_t*)ring_v + (size_t)gb * (size_t)kv_out;
        for (uint32_t c = 0u; c < kv_out; ++c) {
            uint16_t tk = rka[c]; rka[c] = rkb[c]; rkb[c] = tk;
            uint16_t tv = rva[c]; rva[c] = rvb[c]; rvb[c] = tv;
        }
    } else {
        float* rka = (float*)ring_k + (size_t)ga * (size_t)kv_out;
        float* rkb = (float*)ring_k + (size_t)gb * (size_t)kv_out;
        float* rva = (float*)ring_v + (size_t)ga * (size_t)kv_out;
        float* rvb = (float*)ring_v + (size_t)gb * (size_t)kv_out;
        for (uint32_t c = 0u; c < kv_out; ++c) {
            float tk = rka[c]; rka[c] = rkb[c]; rkb[c] = tk;
            float tv = rva[c]; rva[c] = rvb[c]; rvb[c] = tv;
        }
    }
    for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
        size_t row = (size_t)hkv * (size_t)ring_len;
        uint32_t ta = ring_attn_q15[row + ga];
        ring_attn_q15[row + ga] = ring_attn_q15[row + gb];
        ring_attn_q15[row + gb] = ta;
        if (ring_kv_exp_opt != NULL) {
            uint32_t te = ring_kv_exp_opt[row + ga];
            ring_kv_exp_opt[row + ga] = ring_kv_exp_opt[row + gb];
            ring_kv_exp_opt[row + gb] = te;
        }
    }
    uint32_t tb = ring_birth[ga]; ring_birth[ga] = ring_birth[gb]; ring_birth[gb] = tb;
    uint32_t tt = ring_tag[ga];   ring_tag[ga]   = ring_tag[gb];   ring_tag[gb]   = tt;
}

static inline void scar_qw4_scache_reverse_range_host(
    uint32_t b_off,
    uint32_t lo,
    uint32_t hi,
    uint32_t ring_len,
    uint32_t kv_out,
    uint32_t n_kv,
    int ring_fp16,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* ring_birth,
    uint32_t* ring_tag,
    uint32_t* ring_kv_exp_opt
) {
    while (lo < hi) {
        scar_qw4_scache_swap_slot_host(
            b_off + lo, b_off + hi, ring_len, kv_out, n_kv, ring_fp16,
            ring_k, ring_v, ring_attn_q15, ring_birth, ring_tag, ring_kv_exp_opt);
        lo++;
        hi--;
    }
}

/* Wave 2D-2 DRY: Zero-scratch O(1)-memory hole-free chronological tag compaction for one SCache layer
 * (shared identically by C99 CPU & Apple Metal UMA; uses 3-reversal when rval == cap && rpos > 0).
 * Pure NO-OP when no active slot matches target_tag. */
static inline void scar_qw4_scache_compact_remove_tag_host(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t bank,
    uint32_t target_tag,
    uint32_t ring_len,
    uint32_t kv_out,
    uint32_t n_kv,
    int ring_fp16,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* ring_birth,
    uint32_t* ring_tag,
    uint32_t* ring_kv_exp_opt,
    uint32_t* bank_state_base
) {
    if (banks == NULL || bank >= num_banks || target_tag == 0u ||
        ring_k == NULL || ring_v == NULL || ring_attn_q15 == NULL ||
        ring_birth == NULL || ring_tag == NULL || bank_state_base == NULL) {
        return;
    }
    const uint32_t b_off = banks[bank].offset;
    const uint32_t b_cap = banks[bank].cap;
    uint32_t* bst = bank_state_base + (size_t)bank * SCAR_QW4_SC_META_BANK_WORDS;
    uint32_t rpos = bst[SCAR_QW4_SC_META_BANK_RPOS_OFF];
    uint32_t rval = bst[SCAR_QW4_SC_META_BANK_RVAL_OFF];
    if (rval == 0u || b_cap == 0u) return;
    if (rval > b_cap) rval = b_cap;
    if (rpos >= b_cap) rpos %= b_cap;

    uint32_t kept = 0u;
    for (uint32_t j = 0u; j < rval; ++j) {
        if (ring_tag[b_off + j] != target_tag) kept++;
    }
    if (kept == rval) return; /* Pure NO-OP: target_tag absent */
    if (kept == 0u) {
        scar_qw4_scache_clear_banks_host(
            banks, num_banks, 1u << bank, ring_len, kv_out, n_kv, ring_fp16,
            ring_k, ring_v, ring_attn_q15, ring_birth, ring_tag, ring_kv_exp_opt,
            bank_state_base, NULL, NULL);
        return;
    }

    /* Phase 1: Linearize wrapped bank via 3-reversal (0 B temp buffer, preserves exact chronological birth order!) */
    if (rval == b_cap && rpos > 0u) {
        scar_qw4_scache_reverse_range_host(b_off, 0u, rpos - 1u, ring_len, kv_out, n_kv, ring_fp16,
                                           ring_k, ring_v, ring_attn_q15, ring_birth, ring_tag, ring_kv_exp_opt);
        scar_qw4_scache_reverse_range_host(b_off, rpos, b_cap - 1u, ring_len, kv_out, n_kv, ring_fp16,
                                           ring_k, ring_v, ring_attn_q15, ring_birth, ring_tag, ring_kv_exp_opt);
        scar_qw4_scache_reverse_range_host(b_off, 0u, b_cap - 1u, ring_len, kv_out, n_kv, ring_fp16,
                                           ring_k, ring_v, ring_attn_q15, ring_birth, ring_tag, ring_kv_exp_opt);
    }

    /* Phase 2: Single-pass forward compaction [0..rval-1] -> [0..kept-1] */
    const size_t elem_b = ring_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t slot_b = (size_t)kv_out * elem_b;
    uint8_t* rk_b = (uint8_t*)ring_k;
    uint8_t* rv_b = (uint8_t*)ring_v;
    uint32_t dst = 0u;
    for (uint32_t s = 0u; s < rval; ++s) {
        uint32_t gs = b_off + s;
        if (ring_tag[gs] == target_tag) continue;
        if (dst != s) {
            uint32_t gd = b_off + dst;
            memcpy(rk_b + (size_t)gd * slot_b, rk_b + (size_t)gs * slot_b, slot_b);
            memcpy(rv_b + (size_t)gd * slot_b, rv_b + (size_t)gs * slot_b, slot_b);
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                size_t row = (size_t)hkv * (size_t)ring_len;
                ring_attn_q15[row + gd] = ring_attn_q15[row + gs];
                if (ring_kv_exp_opt != NULL) ring_kv_exp_opt[row + gd] = ring_kv_exp_opt[row + gs];
            }
            ring_birth[gd] = ring_birth[gs];
            ring_tag[gd]   = ring_tag[gs];
        }
        dst++;
    }

    /* Zero freed tail [dst..rval-1] so SCARQW4S v2 unfilled-slot invariants hold strictly */
    const uint32_t tail = rval - dst;
    memset(rk_b + (size_t)(b_off + dst) * slot_b, 0, (size_t)tail * slot_b);
    memset(rv_b + (size_t)(b_off + dst) * slot_b, 0, (size_t)tail * slot_b);
    for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
        size_t row = (size_t)hkv * (size_t)ring_len + (size_t)(b_off + dst);
        memset(ring_attn_q15 + row, 0, (size_t)tail * sizeof(uint32_t));
        if (ring_kv_exp_opt != NULL) memset(ring_kv_exp_opt + row, 0, (size_t)tail * sizeof(uint32_t));
    }
    memset(ring_birth + (size_t)(b_off + dst), 0, (size_t)tail * sizeof(uint32_t));
    memset(ring_tag   + (size_t)(b_off + dst), 0, (size_t)tail * sizeof(uint32_t));

    bst[SCAR_QW4_SC_META_BANK_RPOS_OFF] = dst;
    bst[SCAR_QW4_SC_META_BANK_RVAL_OFF] = dst;
    bst[SCAR_QW4_SC_META_BANK_WC_OFF]   = dst;
}

/* Single-source common ScarQw4StateEngineBind header/config/CRC initializer
 * (shared across C99 CPU, Apple Metal, and NVIDIA CUDA for exact SCARQW4S v1/v2 parity). */
static inline void scar_qw4_state_bind_init_common(
    ScarQw4StateEngineBind* eb,
    const ScarQw4ModelInfo* info,
    const ScarQw4EngineConfig* cfg,
    int has_final_hc,
    int has_engram,
    int has_bpe,
    uint32_t bpe_eos_id,
    const ScarQw4HeaderV1* qw4_hdr,
    const ScarEngramHeaderV1* eng_hdr_opt,
    uint64_t uscar_fingerprint,
    int dn_state_transposed,
    uint64_t* step_idx_ptr,
    uint32_t* recent_len_ptr,
    uint32_t* recent_pos_ptr,
    uint32_t* recent_tokens,
    uint32_t* ple_tok_hist,
    ScarQw4StateLayerBind* layers
) {
    if (eb == NULL || info == NULL || cfg == NULL || qw4_hdr == NULL) return;
    memset(eb, 0, sizeof(*eb));
    eb->d_model             = info->d_model;
    eb->num_layers          = info->num_layers;
    eb->vocab_size          = info->vocab_size;
    eb->num_experts         = info->num_experts;
    eb->moe_top_k           = info->moe_top_k;
    eb->hc_count            = info->hc_count;
    eb->has_final_hc        = has_final_hc ? 1u : 0u;
    eb->deltanet_layers     = info->deltanet_layers;
    eb->scache_layers       = info->scache_layers;
    eb->has_engram          = has_engram ? 1u : 0u;
    eb->ple_pad_id          = scar_qw4_ple_pad_token_id(has_bpe, bpe_eos_id, info->vocab_size);
    eb->ring_len            = cfg->ring_len;
    eb->biorth_slots        = cfg->biorth_slots;
    eb->sink_len            = cfg->sink_len;
    eb->num_ring_banks      = (cfg->num_ring_banks > 0u) ? cfg->num_ring_banks : 1u;
    eb->biorth_buckets      = (cfg->biorth_buckets > 0u) ? cfg->biorth_buckets : 1u;
    eb->state_v2_flags      = scar_qw4_state_v2_flags_from_cfg(cfg);
    memcpy(eb->ring_banks, cfg->ring_banks, sizeof(eb->ring_banks));
    if (cfg->num_ring_banks == 0u) {
        eb->ring_banks[0].offset       = 0u;
        eb->ring_banks[0].cap          = cfg->ring_len;
        eb->ring_banks[0].policy_flags = SCAR_QW4_BANK_PROMOTE |
                                         (cfg->ring_elastic ? SCAR_QW4_BANK_ELASTIC : 0u);
        eb->ring_banks[0].pad0         = 0u;
    }
    eb->so2_phase_dim       = cfg->so2_phase_dim;
    eb->so2_base_freq       = cfg->so2_base_freq;
    eb->scache_ring_beta    = cfg->scache_ring_beta;
    eb->sal_decay           = cfg->sal_decay;
    eb->surp_thresh         = cfg->surp_thresh;
    eb->qw4_hdr_crc32       = qw4_hdr->hdr_crc32;
    eb->qw4_payload_crc32   = qw4_hdr->payload_crc32;
    eb->qw4_total_bytes     = qw4_hdr->total_bytes;
    eb->qw4_num_descriptors = qw4_hdr->num_descriptors;
    if (has_engram && eng_hdr_opt != NULL) {
        eb->eng_hdr_crc32     = eng_hdr_opt->hdr_crc32;
        eb->eng_payload_crc32 = eng_hdr_opt->payload_crc32;
    }
    eb->uscar_fingerprint   = uscar_fingerprint;
    eb->dn_state_transposed = dn_state_transposed ? 1 : 0;
    eb->step_idx_ptr        = step_idx_ptr;
    eb->recent_len_ptr      = recent_len_ptr;
    eb->recent_pos_ptr      = recent_pos_ptr;
    eb->recent_tokens       = recent_tokens;
    eb->ple_tok_hist        = ple_tok_hist;
    eb->layers              = layers;
}

/* Single-source routed MoE expert Law-1 validator & ScarGpuMoeExpertSlot builder
 * (shared across Apple Metal Full-ZC/LRU and NVIDIA CUDA HBM-resident backends). */
static inline int scar_qw4_validate_and_build_routed_slot(
    const uint8_t* blob_ptr,
    size_t byte_len,
    uint32_t expert_id,
    uint32_t proj_kind,          /* 0=gate_up, 1=down */
    uint32_t d_model,
    uint32_t max_scratch_stride, /* 0 during open-time sizing */
    uint32_t max_tile_stride,    /* 0 during open-time sizing */
    uint32_t pool_idx,
    uint32_t blob_rel_offset,
    int verify_crc,
    uint32_t* io_moe_inter,
    ScarGpuMoeExpertSlot* out_slot
) {
    if (blob_ptr == NULL || byte_len == 0u || io_moe_inter == NULL || out_slot == NULL) return -1;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(blob_ptr, byte_len, verify_crc, &bv) != 0) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(&bv, &gp) != 0) return -1;
    if (gp.scar_rank > 64u) return -1;
    const uint32_t nt = scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width);
    const uint32_t pc = gp.blocks_per_row << 6;
    if (nt == 0u) return -1;
    if (max_scratch_stride > 0u && pc > max_scratch_stride) return -1;
    if (max_tile_stride > 0u && nt > max_tile_stride) return -1;

    if (proj_kind == 0u) {
        if (bv.cols != d_model || (bv.rows & 1u) != 0u || (bv.rows >> 1) == 0u) return -1;
        if (*io_moe_inter == 0u) *io_moe_inter = bv.rows >> 1;
        else if (*io_moe_inter != (bv.rows >> 1)) return -1;
    } else if (proj_kind == 1u) {
        if (bv.rows != d_model || bv.cols == 0u) return -1;
        if (*io_moe_inter == 0u) *io_moe_inter = bv.cols;
        else if (*io_moe_inter != bv.cols) return -1;
    } else {
        return -1;
    }

    memset(out_slot, 0, sizeof(*out_slot));
    out_slot->blob_rel_offset = blob_rel_offset;
    out_slot->expert_id       = expert_id;
    out_slot->proj_kind       = proj_kind;
    out_slot->pool_idx        = pool_idx;
    out_slot->gemv            = gp;
    return 0;
}

static inline void scar_qw4_init_gpu_sample_params(
    ScarGpuQw4SampleParams* sp,
    uint32_t vocab_size,
    const ScarQw4EngineConfig* cfg,
    uint32_t recent_len,
    uint32_t recent_pos,
    const uint32_t* recent_tokens,
    uint64_t readout_step_idx
) {
    memset(sp, 0, sizeof(*sp));
    sp->vocab_size    = vocab_size;
    sp->step_idx      = (uint32_t)readout_step_idx;
    sp->inv_temp      = cfg->inv_temp;
    sp->vacuum_kappa  = cfg->vacuum_kappa;
    sp->u_qmc         = scar_core_noble8_qmc_u01_f32(readout_step_idx, 0, 0);
    sp->anti_loop_pen = cfg->anti_loop_pen;
    sp->recent_len    = recent_len;
    sp->flags         = 0u;
    sp->cap_gain      = cfg->auto_cap_gain;
    sp->reactive_pen  = 0.0f;
    sp->cycle_meta    = 0u;
    sp->loop_next_tok = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    if (cfg->reactive_anti_loop != 0 && recent_tokens != NULL) {
        uint32_t loop_next = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        uint32_t cyc_p = scar_qw4_detect_recent_cycle(recent_tokens, recent_len, recent_pos, &loop_next);
        float r_pen = scar_qw4_reactive_pen_f32(cfg->reactive_anti_loop, cyc_p, cfg->anti_loop_pen);
        if (r_pen > 0.0f) {
            sp->reactive_pen  = r_pen;
            sp->cycle_meta    = scar_core_qw4_pack_samp_cycle_meta(recent_pos, cyc_p);
            sp->loop_next_tok = loop_next;
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_INTERNAL_H */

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
    const uint32_t nb = (cfg->num_ring_banks > 0u) ? cfg->num_ring_banks : 1u;
    const uint32_t meta_u32_len = scar_core_qw4_sc_meta_len_ex(n_kv, nb, 1u);
    size_t bmax_sq = 0u;
    if (meta_u32_len == 0u ||
        scar_checked_mul_sz((size_t)cfg->biorth_slots, (size_t)cfg->biorth_slots, &bmax_sq) != 0 ||
        scar_checked_mul3_sz((size_t)kv_out, (size_t)sub_d, sizeof(float), &out_sz->w_fast_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->ring_len, (size_t)kv_out, sizeof(float), &out_sz->ring_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->ring_len, sizeof(uint32_t), &out_sz->ring_attn_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->sink_len, (size_t)kv_out, sizeof(float), &out_sz->sink_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->biorth_slots, (size_t)kv_out, sizeof(float), &out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->biorth_slots, sizeof(float), &out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, bmax_sq, sizeof(float), &out_sz->biorth_ginv_bytes) != 0 ||
        scar_checked_mul_sz((size_t)meta_u32_len, sizeof(uint32_t), &out_sz->meta_bytes) != 0) {
        memset(out_sz, 0, sizeof(*out_sz));
        return -1;
    }
    size_t ring_birth_bytes = 0u;
    if (nb >= 2u) {
        if (scar_checked_mul_sz((size_t)cfg->ring_len, sizeof(uint32_t), &ring_birth_bytes) != 0) {
            memset(out_sz, 0, sizeof(*out_sz));
            return -1;
        }
    }
    if (out_sz->ring_attn_bytes > SIZE_MAX - ring_birth_bytes) {
        memset(out_sz, 0, sizeof(*out_sz));
        return -1;
    }
    out_sz->ring_aux_bytes = out_sz->ring_attn_bytes + ring_birth_bytes;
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

/* Single-source host/UMA O(1) ScarRingBank selective clear for one SCache layer (shared by C99 CPU & Apple Metal UMA). */
static inline void scar_qw4_scache_clear_banks_host(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t bank_mask,
    uint32_t ring_len,
    uint32_t kv_out,
    uint32_t n_kv,
    float* ring_k,
    float* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* ring_birth_opt,
    uint32_t* bank_state_base_opt,
    uint32_t* legacy_rpos_opt,
    uint32_t* legacy_rval_opt
) {
    if (banks == NULL || bank_mask == 0u || ring_k == NULL || ring_v == NULL || ring_attn_q15 == NULL) return;
    for (uint32_t b = 0u; b < num_banks; ++b) {
        if ((bank_mask & (1u << b)) == 0u) continue;
        const uint32_t off = banks[b].offset;
        const uint32_t cap = banks[b].cap;
        memset(ring_k + (size_t)off * (size_t)kv_out, 0, (size_t)cap * (size_t)kv_out * sizeof(float));
        memset(ring_v + (size_t)off * (size_t)kv_out, 0, (size_t)cap * (size_t)kv_out * sizeof(float));
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            memset(ring_attn_q15 + (size_t)hkv * (size_t)ring_len + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
        }
        if (ring_birth_opt != NULL) {
            memset(ring_birth_opt + (size_t)off, 0, (size_t)cap * sizeof(uint32_t));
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
    eb->biorth_buckets      = 1u;
    eb->state_v2_flags      = 0u;
    memcpy(eb->ring_banks, cfg->ring_banks, sizeof(eb->ring_banks));
    if (cfg->num_ring_banks == 0u) {
        eb->ring_banks[0].offset       = 0u;
        eb->ring_banks[0].cap          = cfg->ring_len;
        eb->ring_banks[0].policy_flags = SCAR_QW4_BANK_PROMOTE;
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

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_INTERNAL_H */

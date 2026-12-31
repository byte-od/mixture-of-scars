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

#define SCAR_METAL_MOE_MAX_POOLS         4u

/* Wave S1 (B4b + R2) DRY: Single-pass hardware-FP64 Pythagorean W_fast surprise in [0, 1] (C99 CPU == CUDA;
 * every finite FP32 squared norm sits strictly inside normal FP64 [2^-298, 2^+256], zero 2-pass amax/ldexp needed). */
SCAR_HD float scar_qw4_wfast_surp_f64(double err2, double vn2, double pn2) {
    if (!scar_isfinite_f64(err2) || !scar_isfinite_f64(vn2) || !scar_isfinite_f64(pn2)) return 0.0f;
    if (!(err2 > 0.0) || vn2 < 0.0 || pn2 < 0.0) return 0.0f;
    if (vn2 == 0.0 && pn2 == 0.0) return 1.0f;
    double den = vn2 + pn2;
    double q = 0.0;
    if (!scar_isfinite_f64(den)) {
        double hd = 0.5 * vn2 + 0.5 * pn2;
        double he = 0.5 * err2;
        if (he >= hd) return 1.0f;
        q = he / hd;
    } else {
        if (err2 >= den) return 1.0f;
        q = err2 / den;
    }
    double s = sqrt(q);
    return (scar_isfinite_f64(s) && s > 0.0) ? scar_core_clamp_unit_f32((float)s) : 0.0f;
}

/* Wave L1 (L-C) R4 DRY: Single-source raw-finite 2^E-FP16 Biorth element decoder (rejects raw NaN/Inf AND post-decode overflow;
 * pure register/thread-local args -> 100% CUDA Law-6 safe; shared across C99 & CUDA pair_cos / unit_cos / row_cos / verify!). */
SCAR_HD int scar_qw4_biorth_try_decode_f16_f32(uint16_t raw16, int ke, float* out_f) {
    if ((raw16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK) {
        *out_f = 0.0f;
        return 0;
    }
    float kf = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)raw16, ke);
    if (!scar_core_isfinite_f32(kf)) {
        *out_f = 0.0f;
        return 0;
    }
    *out_f = kf;
    return 1;
}

/* Wave L1 (L-C) DRY: Single-source Law-7 hardware-FP64 unit cosine between two stored Biorth slots on [gram_c0..hd)
 * (C99 CPU == NVIDIA CUDA; FP32 & 2^E-FP16; returns 0 fail-closed on ANY raw NaN/Inf, 1 with *out_cos in [-1, 1] otherwise). */
SCAR_HD int scar_qw4_biorth_pair_cos_f64(
    const void* bk_h,
    int is_bfp16,
    const uint32_t* bke_h,
    uint32_t ia,
    uint32_t ib,
    uint32_t gram_c0,
    uint32_t hd,
    float* out_cos
) {
    const uint32_t c0 = (gram_c0 < hd) ? gram_c0 : 0u;
    double dot = 0.0, na = 0.0, nb = 0.0;
    if (is_bfp16 != 0) {
        const uint16_t* a16 = ((const uint16_t*)bk_h) + (size_t)ia * (size_t)hd;
        const uint16_t* b16 = ((const uint16_t*)bk_h) + (size_t)ib * (size_t)hd;
        const int ea = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[ia]);
        const int eb = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[ib]);
        for (uint32_t c = c0; c < hd; ++c) {
            float fa = 0.0f, fb = 0.0f;
            if (scar_qw4_biorth_try_decode_f16_f32(a16[c], ea, &fa) == 0 ||
                scar_qw4_biorth_try_decode_f16_f32(b16[c], eb, &fb) == 0) {
                *out_cos = 0.0f;
                return 0;
            }
            double da = (double)fa, db = (double)fb;
            dot += da * db; na += da * da; nb += db * db;
        }
    } else {
        const float* af = ((const float*)bk_h) + (size_t)ia * (size_t)hd;
        const float* bf = ((const float*)bk_h) + (size_t)ib * (size_t)hd;
        for (uint32_t c = c0; c < hd; ++c) {
            float fa = af[c], fb = bf[c];
            if (!scar_core_isfinite_f32(fa) || !scar_core_isfinite_f32(fb)) {
                *out_cos = 0.0f;
                return 0;
            }
            double da = (double)fa, db = (double)fb;
            dot += da * db; na += da * da; nb += db * db;
        }
    }
    double inv_a = scar_safe_inv_sqrt_f64(na, 0.0, 1);
    double inv_b = scar_safe_inv_sqrt_f64(nb, 0.0, 1);
    double cs = 0.0;
    if (inv_a > 0.0 && inv_b > 0.0) {
        cs = dot * (inv_a * inv_b);
        if (!scar_isfinite_f64(cs)) cs = 0.0;
        else if (cs >  1.0) cs =  1.0;
        else if (cs < -1.0) cs = -1.0;
    }
    *out_cos = (float)cs;
    return 1;
}

/* ============================================================================
 * Bounded RFC-8259 JSON Micro-Lexer (External Ingestion & Wire Boundaries)
 * Implemented in scar_safetensors.c (libscar_qw4); strictly isolated from
 * libscar_core, libscar_codec, libscar_titan, and Makefile.physics.
 * ============================================================================ */

typedef struct {
    const uint8_t* ptr;
    size_t         len;
    size_t         pos;
} ScarJsonCursor;

void scar_json_skip_ws(ScarJsonCursor* j);
int  scar_json_parse_string(
    ScarJsonCursor* j,
    char* out_buf,
    size_t out_cap,
    size_t* out_len_opt,
    int allow_nul
);
int  scar_json_parse_u64(ScarJsonCursor* j, uint64_t* out_val);
int  scar_json_parse_i64(ScarJsonCursor* j, int64_t* out_val);
int  scar_json_parse_f64(ScarJsonCursor* j, double* out_val);
int  scar_json_parse_bool(ScarJsonCursor* j, int* out_val);
int  scar_json_parse_null(ScarJsonCursor* j);
int  scar_json_skip_value(ScarJsonCursor* j, int depth);
/* Escapes raw bytes into JSON string interior (without surrounding quotes).
 * Pass dst == NULL to query exact required length (excluding NUL).
 * Returns written/required byte count, or SIZE_MAX on overflow/insufficient dst_cap. */
size_t scar_json_escape_bytes(
    const uint8_t* src,
    size_t src_len,
    char* dst,
    size_t dst_cap
);

/* ============================================================================
 * Single-Source SCARQW4S O(1) State Snapshot Pack/Unpack Adapter
 * Shared identically by C99 (scar_qw4_engine_cpu.c), Apple Metal
 * (scar_qw4_metal.mm), and CUDA (scar_qw4_cuda.cu). Canonical dn_state_s
 * layout is [nv, kd, vd].
 * ============================================================================ */

typedef struct {
    uint32_t  has_deltanet;
    uint32_t  has_scache;
    uint32_t  has_ple_conv;
    uint32_t  dn_num_v_heads;
    uint32_t  dn_k_dim;
    uint32_t  dn_v_dim;
    uint32_t  dn_conv_k;
    uint32_t  dn_qkv_total;
    uint32_t* dn_conv_pos_ptr;
    float*    dn_conv_ring;      /* [dn_conv_k * dn_qkv_total] */
    float*    dn_state_s;        /* [nv * kd * vd] (or [nv * vd * kd] when dn_state_transposed != 0) */

    uint32_t  qsa_kv_out;
    uint32_t  qsa_n_kv;
    uint32_t  qsa_hd;
    uint32_t  qsa_sub_d;
    uint32_t* sc_ring_pos_ptr;
    uint32_t* sc_ring_valid_ptr;
    uint32_t* sc_sink_count_ptr;
    uint32_t* sc_evicted_ptr;
    float*    sc_w_fast;         /* [qsa_kv_out * qsa_sub_d] */
    float*    sc_ring_k;         /* [ring_len * qsa_kv_out] when !RING_FP16 (else NULL) */
    float*    sc_ring_v;         /* [ring_len * qsa_kv_out] when !RING_FP16 (else NULL) */
    uint16_t* sc_ring_k_f16;     /* [ring_len * qsa_kv_out] when RING_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint16_t* sc_ring_v_f16;     /* [ring_len * qsa_kv_out] when RING_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint32_t* sc_ring_attn_q15;  /* [qsa_n_kv * ring_len] (on GPU, tail holds birth/tag/kv_exp) */
    uint32_t* sc_ring_birth;     /* [ring_len] when num_ring_banks >= 2 (else NULL) */
    uint32_t* sc_ring_tag;       /* [ring_len] when HAS_RING_TAG (else NULL) */
    uint32_t* sc_ring_kv_exp;    /* [qsa_n_kv * ring_len] packed (k_exp,v_exp) when RING_FP16 (else NULL) */
    uint32_t* sc_bank_state;     /* CPU direct [4 * num_ring_banks]: (rpos,rval,wc,flags) when K>=2 & sc_meta_buf==NULL */
    float*    sc_sink_k;         /* [sink_len * qsa_kv_out] or NULL when sink_len == 0 */
    float*    sc_sink_v;         /* [sink_len * qsa_kv_out] or NULL when sink_len == 0 */
    float*    sc_biorth_k;       /* [biorth_slots * qsa_kv_out] unit SO(2)-rotated keys when !BIORTH_FP16 (else NULL) */
    uint16_t* sc_biorth_k_f16;   /* [biorth_slots * qsa_kv_out] when BIORTH_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint32_t* sc_biorth_knorm;   /* [qsa_n_kv * biorth_slots] packed 2^E norm (Wave 2H-1; GPU tail holds kv_exp when BIORTH_FP16) */
    uint32_t* sc_biorth_kv_exp;  /* [qsa_n_kv * biorth_slots] packed (k_exp,v_exp) when BIORTH_FP16 (else NULL) */
    float*    sc_biorth_v;       /* [biorth_slots * qsa_kv_out] when !BIORTH_FP16 (else NULL) */
    uint16_t* sc_biorth_v_f16;   /* [biorth_slots * qsa_kv_out] when BIORTH_FP16 (Law-8 strict-aliasing safe, else NULL) */
    float*    sc_biorth_sal;     /* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_birth;   /* [qsa_n_kv * biorth_slots] */
    float*    sc_biorth_u_loo;   /* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_attn_q15;/* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_count;   /* [qsa_n_kv] (direct on C99; NULL if sc_meta_buf != NULL on Metal) */
    float*    sc_span_ema;       /* [qsa_n_kv] (direct on C99; NULL if sc_meta_buf != NULL on Metal) */
    uint32_t* sc_meta_buf;       /* Metal/CUDA unified uint32_t[8 + 2*qsa_n_kv*kb + ...], NULL on C99 */
    uint32_t  sc_meta_u32_len;

    uint32_t  ple_conv_ring_len;
    uint32_t  ple_proj_rows;
    uint32_t* ple_conv_pos_ptr;
    float*    ple_conv_ring;     /* [ple_conv_ring_len * ple_proj_rows] */
} ScarQw4StateLayerBind;

typedef struct {
    uint32_t  d_model;
    uint32_t  num_layers;
    uint32_t  vocab_size;
    uint32_t  num_experts;
    uint32_t  moe_top_k;
    uint32_t  hc_count;
    uint32_t  has_final_hc;
    uint32_t  deltanet_layers;
    uint32_t  scache_layers;
    uint32_t  has_engram;
    uint32_t  ple_pad_id;
    uint32_t  ring_len;
    uint32_t  biorth_slots;
    uint32_t  sink_len;
    uint32_t  num_ring_banks;    /* 1..8 (SCARQW4S v2 | BIORTH_SLIM mandatory from Wave 2H-1) */
    uint32_t  biorth_buckets;    /* 1 in 2D-0..2; 1|2|4 in 2D-3; 1|2|4|8 in 2E-2; 1|2|4|8|16|32 in 2G-2 */
    uint32_t  state_v2_flags;    /* Wave 2H-1: BIORTH_SLIM mandatory + optional RING_FP16|RING_ELASTIC|HAS_RING_TAG */
    ScarQw4RingBankSpec ring_banks[SCAR_QW4_MAX_RING_BANKS];
    uint32_t  so2_phase_dim;
    float     so2_base_freq;
    float     scache_ring_beta;
    float     sal_decay;
    float     surp_thresh;
    uint32_t  qw4_hdr_crc32;
    uint32_t  qw4_payload_crc32;
    uint64_t  qw4_total_bytes;
    uint32_t  qw4_num_descriptors;
    uint32_t  eng_hdr_crc32;
    uint32_t  eng_payload_crc32;
    uint64_t  uscar_fingerprint;   /* 0 when detached; live uscar_v2_compute_state_fingerprint when mounted */
    int       dn_state_transposed; /* 1 on C99 ([nv,vd,kd]); 0 on Metal ([nv,kd,vd]) */
    uint64_t* step_idx_ptr;
    uint32_t* recent_len_ptr;
    uint32_t* recent_pos_ptr;
    uint32_t* recent_tokens;     /* [SCAR_QW4_RECENT_RING_CAP] */
    uint32_t* ple_tok_hist;      /* [3] */
    const ScarQw4StateLayerBind* layers; /* [num_layers] */
} ScarQw4StateEngineBind;

/* Wave 2D-0 DRY: Copy ScarQw4RingBankSpec[0..num_banks-1] directly into GPU d_sc_meta bank_spec tail
 * (ScarQw4RingBankSpec is static_assert'd to 16B == SCAR_QW4_SC_META_BANK_WORDS * sizeof(uint32_t)). */
static inline void scar_qw4_write_bank_specs_to_meta(
    uint32_t* meta_buf,
    uint32_t n_kv,
    uint32_t num_buckets,
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks
) {
    if (meta_buf == NULL || banks == NULL || num_banks < 2u || num_banks > SCAR_QW4_MAX_RING_BANKS) return;
    uint32_t so = scar_core_qw4_sc_meta_bank_spec_off(n_kv, num_buckets, num_banks, 0u);
    memcpy(meta_buf + so, banks, (size_t)num_banks * sizeof(ScarQw4RingBankSpec));
}

uint64_t scar_qw4_state_compute_geom_hash(const ScarQw4StateEngineBind* eb);
size_t   scar_qw4_state_calc_total_bytes(const ScarQw4StateEngineBind* eb);
int      scar_qw4_state_pack_mem(
    const ScarQw4StateEngineBind* eb,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int      scar_qw4_state_unpack_mem(
    const ScarQw4StateEngineBind* eb,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
);
int      scar_qw4_state_save_file_bind(const ScarQw4StateEngineBind* eb, const char* path);
int      scar_qw4_state_load_file_bind(const ScarQw4StateEngineBind* eb, const char* path, int verify_crc);

typedef struct {
    uint32_t meta_u32_len;
    size_t   w_fast_bytes;
    size_t   ring_kv_bytes;
    size_t   ring_attn_bytes;
    size_t   ring_aux_bytes;     /* ring_attn_bytes + (K>=2 ? ring_len*4 : 0) co-located in 1 GPU buffer -> 0 extra bindings */
    size_t   sink_kv_bytes;
    size_t   biorth_kv_bytes;
    size_t   biorth_scalar_bytes;
    size_t   biorth_knorm_bytes; /* [n_kv * biorth_slots * (biorth_fp16 ? 2 : 1) * 4]: GPU co-located knorm + bkvexp */
    size_t   meta_bytes;
    uint64_t total_layer_bytes;
} ScarQw4ScacheLayerSizes;

/* Wave 2D-2/2D-3/2H-2 DRY: Single-source state_v2_flags resolver shared by C99, Metal, CUDA & state_bind_init_common. */
static inline uint32_t scar_qw4_state_v2_flags_from_cfg(const ScarQw4EngineConfig* cfg) {
    if (cfg == NULL) return 0u;
    uint32_t f = SCAR_QW4_STATE_FLAG_BIORTH_SLIM;
    if (cfg->ring_fp16    != 0) f |= SCAR_QW4_STATE_FLAG_RING_FP16;
    if (cfg->ring_elastic != 0) f |= SCAR_QW4_STATE_FLAG_RING_ELASTIC;
    if (cfg->biorth_fp16  != 0) f |= SCAR_QW4_STATE_FLAG_BIORTH_FP16;
    if (scar_qw4_banks_have_supersede(cfg->ring_banks, cfg->num_ring_banks)) {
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
    if (cfg == NULL || out_sz == NULL || kv_out == 0u || n_kv == 0u || sub_d == 0u || (kv_out % n_kv) != 0u) return -1;
    memset(out_sz, 0, sizeof(*out_sz));
    const uint32_t nb        = (cfg->num_ring_banks > 0u) ? cfg->num_ring_banks : 1u;
    const uint32_t kb        = (cfg->biorth_buckets > 0u) ? cfg->biorth_buckets : 1u;
    if (!scar_core_qw4_biorth_geom_valid(cfg->biorth_slots, kb, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) return -1;
    const int      is_el     = (cfg->ring_elastic != 0) ? 1 : 0;
    const int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    const int      has_tag   = scar_qw4_banks_have_supersede(cfg->ring_banks, nb);
    const int      is_fp16        = (cfg->ring_fp16 != 0) ? 1 : 0;
    const int      is_bfp16       = (cfg->biorth_fp16 != 0) ? 1 : 0;
    const size_t   ring_elem_bytes   = is_fp16  ? sizeof(uint16_t) : sizeof(float);
    const size_t   biorth_elem_bytes = is_bfp16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t aux_rows        = scar_core_qw4_ring_aux_rows(n_kv, has_birth, has_tag, is_fp16);
    const uint32_t meta_u32_len    = scar_core_qw4_sc_meta_len_ex(n_kv, nb, kb);
    if (meta_u32_len == 0u ||
        scar_checked_mul3_sz((size_t)kv_out, (size_t)sub_d, sizeof(float), &out_sz->w_fast_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->ring_len, (size_t)kv_out, ring_elem_bytes, &out_sz->ring_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->ring_len, sizeof(uint32_t), &out_sz->ring_attn_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)aux_rows, (size_t)cfg->ring_len, sizeof(uint32_t), &out_sz->ring_aux_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->sink_len, (size_t)kv_out, sizeof(float), &out_sz->sink_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)cfg->biorth_slots, (size_t)kv_out, biorth_elem_bytes, &out_sz->biorth_kv_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n_kv, (size_t)cfg->biorth_slots, sizeof(float), &out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_mul_sz((size_t)scar_core_qw4_biorth_knorm_words(n_kv, cfg->biorth_slots, is_bfp16),
                            sizeof(uint32_t), &out_sz->biorth_knorm_bytes) != 0 ||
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
         out_sz->biorth_knorm_bytes > max_single_buf ||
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
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_knorm_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
        scar_checked_add_u64(&tot, (uint64_t)out_sz->biorth_scalar_bytes) != 0 ||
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

/* Wave 2K-1 R2 DRY: Single-source order-independent routed-expert projection shape validator (proj_kind 0=gate_up, 1=down)
 * shared across scar_qw4_validate_and_build_routed_slot (Metal/CUDA), qw4_bind_moe_slab_cpu, and scar-qw4-convert. */
static inline int scar_qw4_validate_routed_expert_proj_dims(
    uint32_t proj_kind,
    uint32_t rows,
    uint32_t cols,
    uint32_t d_model,
    uint32_t* io_moe_inter
) {
    if (io_moe_inter == NULL || d_model == 0u) return -1;
    uint32_t inter_cand = 0u;
    if (proj_kind == 0u) {
        if (cols != d_model || (rows & 1u) != 0u || (rows >> 1) == 0u) return -1;
        inter_cand = rows >> 1;
    } else if (proj_kind == 1u) {
        if (rows != d_model || cols == 0u) return -1;
        inter_cand = cols;
    } else {
        return -1;
    }
    if (*io_moe_inter == 0u) *io_moe_inter = inter_cand;
    else if (*io_moe_inter != inter_cand) return -1;
    return 0;
}

/* Wave 2C DRY: Single-source PoC edge-dispatch wrapper enforcing scar_core_qw4_codec_enabled()
 * (rejects dominated v1 PoC codecs {0,3,4,8} when SCAR_ENABLE_V1==0 while keeping codec/ 100% live). */
static inline int scar_qw4_build_block_gemv_params(
    const ScarBlockViewV6* view,
    ScarGpuBlockGemvParams* out_p
) {
    if (view == NULL || out_p == NULL) return -1;
    if (scar_core_v1_enabled() != scar_runtime_v1_enabled()) return -1;
    if (!scar_core_qw4_codec_enabled(view->hdr.codec_mode)) return -1;
    return scar_sci2d_build_block_gemv_params(view, out_p);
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
    if (scar_qw4_build_block_gemv_params(&bv, &gp) != 0) return -1;
    if (gp.scar_rank > 64u) return -1;
    const uint32_t nt = scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width);
    const uint32_t pc = gp.blocks_per_row << 6;
    if (nt == 0u) return -1;
    if (max_scratch_stride > 0u && pc > max_scratch_stride) return -1;
    if (max_tile_stride > 0u && nt > max_tile_stride) return -1;
    if (scar_qw4_validate_routed_expert_proj_dims(proj_kind, bv.rows, bv.cols, d_model, io_moe_inter) != 0) return -1;

    memset(out_slot, 0, sizeof(*out_slot));
    out_slot->blob_rel_offset = blob_rel_offset;
    out_slot->expert_id       = expert_id;
    out_slot->proj_kind       = proj_kind;
    out_slot->pool_idx        = pool_idx;
    out_slot->gemv            = gp;
    return 0;
}

/* Wave 2K-1 DRY: Single-source order-independent shared-expert projection shape validator (proj_kind 2=gate, 3=up, 4=down)
 * shared across scar-qw4-convert (--model-dir & --from-qw4) and scar_qw4_validate_shared_expert_blob (C99/Metal/CUDA). */
static inline int scar_qw4_validate_shared_expert_proj_dims(
    uint32_t proj_kind,
    uint32_t rows,
    uint32_t cols,
    uint32_t d_model,
    uint32_t* io_sh_inter
) {
    if (io_sh_inter == NULL || d_model == 0u) return -1;
    uint32_t inter_cand = 0u;
    if (proj_kind == 2u || proj_kind == 3u) {
        if (cols != d_model || rows == 0u) return -1;
        inter_cand = rows;
    } else if (proj_kind == 4u) {
        if (rows != d_model || cols == 0u) return -1;
        inter_cand = cols;
    } else {
        return -1;
    }
    if (*io_sh_inter == 0u) *io_sh_inter = inter_cand;
    else if (*io_sh_inter != inter_cand) return -1;
    return 0;
}

/* Wave 2K-1 / 2C DRY: Single-source order-independent shared-expert SC2D blob validator (proj_kind 2=gate, 3=up, 4=down)
 * across C99, Apple Metal, NVIDIA CUDA, and scar-qw4-convert --from-qw4 (allow_legacy_v1_src=1 for offline v1->v2/v3 source decode). */
static inline int scar_qw4_validate_shared_expert_blob_ex(
    const uint8_t* blob_ptr,
    size_t byte_len,
    uint32_t proj_kind,
    uint32_t d_model,
    int verify_crc,
    int allow_legacy_v1_src,
    uint32_t* io_sh_inter,
    ScarBlockViewV6* out_bv_opt,
    ScarGpuBlockGemvParams* out_gp_opt
) {
    if (blob_ptr == NULL || byte_len == 0u || io_sh_inter == NULL || d_model == 0u) return -1;
    if (proj_kind < 2u || proj_kind > 4u) return -1;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(blob_ptr, byte_len, verify_crc, &bv) != 0) return -1;
    ScarGpuBlockGemvParams gp;
    if (allow_legacy_v1_src != 0) {
        if (scar_sci2d_build_block_gemv_params(&bv, &gp) != 0) return -1;
    } else {
        if (scar_qw4_build_block_gemv_params(&bv, &gp) != 0) return -1;
    }
    if (gp.scar_rank > 64u) return -1;
    if (scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width) == 0u) return -1;
    if (scar_qw4_validate_shared_expert_proj_dims(proj_kind, bv.rows, bv.cols, d_model, io_sh_inter) != 0) return -1;

    if (out_bv_opt != NULL) *out_bv_opt = bv;
    if (out_gp_opt != NULL) *out_gp_opt = gp;
    return 0;
}

static inline int scar_qw4_validate_shared_expert_blob(
    const uint8_t* blob_ptr,
    size_t byte_len,
    uint32_t proj_kind,
    uint32_t d_model,
    int verify_crc,
    uint32_t* io_sh_inter,
    ScarBlockViewV6* out_bv_opt,
    ScarGpuBlockGemvParams* out_gp_opt
) {
    return scar_qw4_validate_shared_expert_blob_ex(
        blob_ptr, byte_len, proj_kind, d_model, verify_crc, 0, io_sh_inter, out_bv_opt, out_gp_opt);
}

/* Wave 2K-1 DRY: Single-source fail-closed PLE layer geometry & optional SCARENG1 compatibility validator
 * shared across C99, Apple Metal, and NVIDIA CUDA (unconditionally validates PLE tensor dimensions even when
 * has_engram == 0, and enables has_ple + conv ring geometry strictly when has_engram != 0). */
static inline int scar_qw4_validate_ple_layer_geom(
    uint32_t d_model,
    uint32_t hc_count,
    int has_key_proj,   uint32_t key_rows,   uint32_t key_cols,
    int has_val_proj,   uint32_t val_rows,   uint32_t val_cols,
    int has_conv1d,     uint32_t conv_rows,  uint32_t conv_cols,
    int has_norm_key,   uint32_t nkey_rows,
    int has_norm_query, uint32_t nqry_rows,
    int has_norm_conv,  uint32_t ncnv_rows,
    int has_engram,
    const ScarEngramHeaderV1* eng_hdr_opt,
    int* out_has_ple,
    uint32_t* out_p_rows,
    uint32_t* out_conv_k,
    uint32_t* out_conv_dil,
    uint32_t* out_conv_ring_len
) {
    if (out_has_ple != NULL)       *out_has_ple = 0;
    if (out_p_rows != NULL)        *out_p_rows = 0u;
    if (out_conv_k != NULL)        *out_conv_k = 0u;
    if (out_conv_dil != NULL)      *out_conv_dil = 0u;
    if (out_conv_ring_len != NULL) *out_conv_ring_len = 0u;
    if (out_has_ple == NULL || d_model == 0u || hc_count == 0u) return -1;

    const int any_ple_sub = (has_key_proj || has_val_proj || has_conv1d ||
                             has_norm_key || has_norm_query || has_norm_conv) ? 1 : 0;
    if (!any_ple_sub) return 0;

    if (!has_key_proj || !has_val_proj) return -1;
    uint64_t hc_d64 = (uint64_t)hc_count * (uint64_t)d_model;
    if ((uint64_t)key_rows != (uint64_t)d_model && (uint64_t)key_rows != hc_d64) return -1;
    if (val_rows != d_model || key_cols == 0u || key_cols != val_cols) return -1;
    if (has_conv1d && (conv_rows != key_rows || conv_cols == 0u || conv_cols > 16u)) return -1;
    if (has_norm_key   && nkey_rows != key_rows) return -1;
    if (has_norm_query && nqry_rows != key_rows) return -1;
    if (has_norm_conv  && ncnv_rows != key_rows) return -1;

    if (out_p_rows != NULL) *out_p_rows = key_rows;
    if (!has_engram) return 0;

    if (eng_hdr_opt == NULL) return -1;
    uint64_t e_dim = (uint64_t)eng_hdr_opt->num_heads * (uint64_t)eng_hdr_opt->row_dim;
    if (e_dim != (uint64_t)key_cols || e_dim != (uint64_t)val_cols) return -1;
    if (has_conv1d) {
        uint32_t dil = (eng_hdr_opt->ngram_size > 0u) ? eng_hdr_opt->ngram_size : 1u;
        if (dil > 4u) return -1;
        uint32_t rlen = scar_qw4_ple_conv_ring_len(conv_cols, dil);
        if (rlen == 0u) return -1;
        if (out_conv_k != NULL)        *out_conv_k = conv_cols;
        if (out_conv_dil != NULL)      *out_conv_dil = dil;
        if (out_conv_ring_len != NULL) *out_conv_ring_len = rlen;
    }
    *out_has_ple = 1;
    return 0;
}

/* Wave 2M-3 DRY: Single-source fail-closed Hyper-Connections (HC4) 8-tensor & uniform hc_count validator
 * shared across C99, Apple Metal, and NVIDIA CUDA. */
static inline int scar_qw4_validate_hc_layer_geom(
    uint32_t d_model,
    uint32_t layer_idx,
    int has_anorm, uint32_t anorm_r,
    int has_adown, uint32_t adown_r, uint32_t adown_c,
    int has_aup,   uint32_t aup_r,   uint32_t aup_c,
    int has_ainj,  uint32_t ainj_r,  uint32_t ainj_c,
    int has_mnorm, uint32_t mnorm_r,
    int has_mdown, uint32_t mdown_r, uint32_t mdown_c,
    int has_mup,   uint32_t mup_r,   uint32_t mup_c,
    int has_minj,  uint32_t minj_r,  uint32_t minj_c,
    uint32_t* io_hc_count,
    int* out_has_hc,
    uint32_t* out_r_hc
) {
    if (out_has_hc != NULL) *out_has_hc = 0;
    if (out_r_hc != NULL)   *out_r_hc   = 0u;
    if (d_model == 0u || io_hc_count == NULL || out_has_hc == NULL) return -1;
    const int any_hc = (has_anorm || has_adown || has_aup || has_ainj ||
                        has_mnorm || has_mdown || has_mup || has_minj) ? 1 : 0;
    int has_hc_loc = 0;
    uint32_t r_hc_loc = 0u;
    if (any_hc) {
        if (!has_anorm || !has_adown || !has_aup || !has_ainj ||
            !has_mnorm || !has_mdown || !has_mup || !has_minj) {
            return -1;
        }
        if (d_model > UINT32_MAX / 4u) return -1;
        const uint32_t H4   = 4u * d_model;
        const uint32_t r_hc = adown_r;
        if (r_hc == 0u ||
            anorm_r != H4 || mnorm_r != H4 ||
            adown_c != H4 || aup_r != H4 || aup_c != r_hc ||
            ainj_r  != 4u || ainj_c != H4 ||
            mdown_r != r_hc || mdown_c != H4 ||
            mup_r   != H4 || mup_c != r_hc ||
            minj_r  != 4u || minj_c != H4) {
            return -1;
        }
        has_hc_loc = 1;
        r_hc_loc   = r_hc;
    }
    const uint32_t exp_hc = has_hc_loc ? 4u : 1u;
    if (layer_idx == 0u) {
        *io_hc_count = exp_hc;
    } else if (*io_hc_count != exp_hc) {
        return -1;
    }
    *out_has_hc = has_hc_loc;
    if (out_r_hc != NULL) *out_r_hc = r_hc_loc;
    return 0;
}

/* Wave 2M-3 DRY: Single-source fail-closed DeltaNet 9-tensor presence, QSA mutual-exclusion & geometry validator
 * shared across C99, Apple Metal, and NVIDIA CUDA. */
static inline int scar_qw4_validate_dn_layer_geom(
    int any_qsa,
    int has_qkv,    uint32_t qkv_r,
    int has_z,      uint32_t z_r,
    int has_a,      uint32_t a_r,
    int has_b,      uint32_t b_r,
    int has_out,    uint32_t out_c,
    int has_conv1d, uint32_t conv_r, uint32_t conv_c,
    int has_alog,   uint32_t alog_r,
    int has_dt,     uint32_t dt_r,
    int has_norm,   uint32_t norm_r,
    int* out_has_dn,
    uint32_t* out_nk,
    uint32_t* out_kd,
    uint32_t* out_vd
) {
    if (out_has_dn != NULL) *out_has_dn = 0;
    if (out_nk != NULL)     *out_nk     = 0u;
    if (out_kd != NULL)     *out_kd     = 0u;
    if (out_vd != NULL)     *out_vd     = 0u;
    if (out_has_dn == NULL) return -1;

    const int any_dn = (has_qkv || has_z || has_a || has_b || has_out ||
                        has_conv1d || has_alog || has_dt || has_norm) ? 1 : 0;
    if (any_dn && any_qsa) return -1;
    if (!any_dn) return 0;

    if (!has_qkv || !has_out || !has_alog || !has_a || !has_b || !has_conv1d || !has_dt) return -1;
    uint32_t nk = 0u, kd = 0u, vd = 0u;
    if (scar_qw4_validate_deltanet_geom(alog_r, out_c, qkv_r, &nk, &kd, &vd) != 0) return -1;
    if (dt_r != alog_r || a_r != alog_r || b_r != alog_r) return -1;
    if (conv_r != qkv_r || conv_c == 0u || conv_c > 16u) return -1;
    if (has_z && z_r != out_c) return -1;
    if (has_norm && norm_r != vd) return -1;

    *out_has_dn = 1;
    if (out_nk != NULL) *out_nk = nk;
    if (out_kd != NULL) *out_kd = kd;
    if (out_vd != NULL) *out_vd = vd;
    return 0;
}

/* Wave 2M-3 DRY: Single-source fail-closed MoE layer gate/slab/shared cross-consistency validator
 * shared across C99, Apple Metal, and NVIDIA CUDA. */
static inline int scar_qw4_validate_moe_layer_geom(
    int has_gate, uint32_t gate_rows,
    int has_slab, uint32_t num_experts, uint32_t top_k,
    int has_shared_gate, int slab_has_shared, int sh_mats_ready,
    int* out_has_moe
) {
    if (out_has_moe == NULL) return -1;
    *out_has_moe = 0;
    if (!has_gate && !has_slab && !has_shared_gate && !slab_has_shared && !sh_mats_ready) return 0;
    if (!has_gate || !has_slab || gate_rows != num_experts ||
        top_k == 0u || top_k > num_experts || top_k > SCAR_MOE_MAX_TOPK) {
        return -1;
    }
    if (has_shared_gate && !slab_has_shared) return -1;
    if ((slab_has_shared != 0) != (sh_mats_ready != 0)) return -1;
    *out_has_moe = 1;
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

/* Wave 2M-1 DRY: Single-source ScarGpuQw4ScacheParams initializer shared by Metal (chunked & single-step) and CUDA.
 * Enforces nb >= 2u for has_tag and masks write_tag by SUPERSEDE policy with bounds check (hier_block_sz == 0u). */
static inline void scar_qw4_init_gpu_scache_params(
    ScarGpuQw4ScacheParams* sp,
    uint32_t d_model,
    uint32_t h_kv_sub,
    uint32_t q_in_dim,
    uint32_t kv_in_dim,
    uint32_t sub_d,
    uint32_t head_dim,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t q_norm_dim,
    uint32_t k_norm_dim,
    uint32_t has_uscar_bits,
    const ScarQw4EngineConfig* cfg,
    uint64_t step_idx,
    uint32_t wb_in,
    const uint32_t* bank_write_tags,
    uint32_t extra_ctrl
) {
    if (sp == NULL) return;
    memset(sp, 0, sizeof(*sp));
    if (cfg == NULL) return;
    const uint32_t nb = (cfg->num_ring_banks == 0u) ? 1u :
                        ((cfg->num_ring_banks > SCAR_QW4_MAX_RING_BANKS) ? (uint32_t)SCAR_QW4_MAX_RING_BANKS : cfg->num_ring_banks);
    const uint32_t kb = (cfg->biorth_buckets > 0u) ? cfg->biorth_buckets : 1u;
    const uint32_t wb = (nb >= 2u && wb_in < nb) ? wb_in : 0u;
    const int has_tag = scar_qw4_banks_have_supersede(cfg->ring_banks, nb);
    sp->d_model         = d_model;
    sp->h_kv_sub        = h_kv_sub;
    sp->q_in_dim        = q_in_dim;
    sp->kv_in_dim       = kv_in_dim;
    sp->ring_len        = cfg->ring_len;
    sp->biorth_slots    = cfg->biorth_slots;
    sp->sub_d           = sub_d;
    sp->q_norm_dim      = q_norm_dim;
    sp->k_norm_dim      = k_norm_dim;
    sp->has_uscar       = has_uscar_bits;
    sp->head_dim        = head_dim;
    sp->n_q_heads       = n_q_heads;
    sp->step_idx        = (uint32_t)step_idx;
    sp->n_kv_heads      = n_kv_heads;
    sp->sal_decay       = cfg->sal_decay;
    sp->surp_thresh     = cfg->surp_thresh;
    sp->so2_phase_dim   = cfg->so2_phase_dim;
    sp->so2_base_freq   = cfg->so2_base_freq;
    sp->ring_beta       = cfg->scache_ring_beta;
    sp->sink_len        = cfg->sink_len;
    sp->bank_cfg        = scar_core_qw4_pack_bank_cfg(nb, wb, 0xFFu, kb);
    sp->bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(cfg->ring_fp16, has_tag, cfg->ring_elastic, 0u) |
                          (cfg->biorth_fp16 ? (uint32_t)SCAR_QW4_SC_CTRL_BIORTH_FP16 : 0u) |
                          extra_ctrl;
    sp->write_tag       = (has_tag && bank_write_tags != NULL &&
                           (cfg->ring_banks[wb].policy_flags & SCAR_QW4_BANK_SUPERSEDE) != 0u)
        ? bank_write_tags[wb] : 0u;
    sp->hier_block_sz   = 0u;
}

/* Wave 2E-2 DRY: Single-source overflow-safe anchor Biorth -> .uscar v2 drain ring sizing
 * (shared across C99 CPU open/clear, Apple Metal open, NVIDIA CUDA open, and scar_qw4_drain_biorth_ring_to_uscar). */
static inline int scar_qw4_calc_drain_ring_sizes(
    uint32_t n_kv,
    uint32_t hd,
    size_t max_single_buf,
    size_t* out_buf_bytes,
    size_t* out_meta_bytes
) {
    if (out_buf_bytes != NULL)  *out_buf_bytes  = 0u;
    if (out_meta_bytes != NULL) *out_meta_bytes = 0u;
    if (n_kv == 0u || hd == 0u || hd > SCAR_QW4_MAX_HEAD_DIM ||
        out_buf_bytes == NULL || out_meta_bytes == NULL) {
        return -1;
    }
    const size_t rec_floats = (size_t)scar_core_qw4_rrr_drain_rec_floats(hd);
    size_t dr_slots = 0u, buf_sz = 0u, meta_sz = 0u;
    if (scar_checked_mul_sz((size_t)n_kv, (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP, &dr_slots) != 0 ||
        scar_checked_mul3_sz(dr_slots, rec_floats, sizeof(float), &buf_sz) != 0 ||
        scar_checked_mul_sz((size_t)n_kv, sizeof(uint32_t), &meta_sz) != 0) {
        return -1;
    }
    if (max_single_buf > 0u && (buf_sz > max_single_buf || meta_sz > max_single_buf)) {
        return -1;
    }
    *out_buf_bytes  = buf_sz;
    *out_meta_bytes = meta_sz;
    return 0;
}

/* Wave 2E-2/2H-2/L1/1A-2 DRY: Single-source GPU d_work_sc layout sizing shared by Apple Metal & NVIDIA CUDA (zero d_L_h!).
 * Layout: [qu_D(D) | k_phase0(kv_out) | k_old_rot(kv_out) | v_old_stash(kv_out) | s_attn_stash(n_kv) | surp_stash(n_kv) |
 *          (optional chunk_stash: SCAR_QW4_SC_PRE_BLK * (2*kv_out + 3*n_kv + 1) | pad4 |
 *           wfast_ku(PRE_BLK * kv_stride) | wfast_pred(PRE_BLK * kv_stride) | wfast_flags(PRE_BLK))]. */
static inline int scar_qw4_calc_work_sc_bytes(
    uint32_t d_model,
    uint32_t max_sc_kv_out,
    uint32_t max_sc_n_kv,
    int include_chunk_stash,
    size_t* out_bytes
) {
    if (out_bytes != NULL) *out_bytes = 0u;
    if (d_model == 0u || out_bytes == NULL) return -1;
    size_t sc_kv3 = 0u, sc_nkv2 = 0u, sc_chk_elems = 0u, elems = (size_t)d_model, bytes = 0u;
    if (scar_checked_mul_sz(3u, (size_t)max_sc_kv_out, &sc_kv3) != 0 ||
        scar_checked_mul_sz(2u, (size_t)max_sc_n_kv, &sc_nkv2) != 0) {
        return -1;
    }
    if (include_chunk_stash != 0) {
        size_t kv2 = 0u, nkv3 = 0u, rec = 0u;
        if (scar_checked_mul_sz(2u, (size_t)max_sc_kv_out, &kv2) != 0 ||
            scar_checked_mul_sz(3u, (size_t)max_sc_n_kv, &nkv3) != 0 ||
            scar_checked_add_sz(kv2, nkv3, &rec) != 0 ||
            scar_checked_add_sz(rec, 1u, &rec) != 0 ||
            scar_checked_mul_sz((size_t)SCAR_QW4_SC_PRE_BLK, rec, &sc_chk_elems) != 0) {
            return -1;
        }
    }
    if (scar_checked_add_sz(elems, sc_kv3, &elems) != 0 ||
        scar_checked_add_sz(elems, sc_nkv2, &elems) != 0 ||
        scar_checked_add_sz(elems, sc_chk_elems, &elems) != 0) {
        return -1;
    }
    if (include_chunk_stash != 0 && max_sc_kv_out > 0u) {
        const uint32_t kvs = scar_core_qw4_wfast_kv_stride(max_sc_kv_out);
        size_t pad4 = (4u - (elems & 3u)) & 3u;
        size_t wf2 = 0u, wf_tot = 0u;
        if (kvs == 0u ||
            scar_checked_mul_sz((size_t)(2u * SCAR_QW4_SC_PRE_BLK), (size_t)kvs, &wf2) != 0 ||
            scar_checked_add_sz(wf2, (size_t)SCAR_QW4_SC_PRE_BLK, &wf_tot) != 0 ||
            scar_checked_add_sz(elems, pad4, &elems) != 0 ||
            scar_checked_add_sz(elems, wf_tot, &elems) != 0) {
            return -1;
        }
    }
    if (scar_checked_mul_sz(elems, sizeof(float), &bytes) != 0) {
        return -1;
    }
    *out_bytes = bytes;
    return 0;
}

/* Wave S1 (B1) / Wave L2 (L-A) DRY: Overflow-safe (32/64-bit) .uscar v2 scratch buffer sizing shared by C99, Metal & CUDA.
 * When has_uscar != 0, reserves (max_sc_n_q + 1u) * d_model + max_sc_n_q floats (trailing max_sc_n_q floats hold per-head
 * unconditioned dispersion gate g_u(hq), 0 extra GPU bindings in SCACHE_FINISH); when has_uscar == 0, returns sizeof(float). */
static inline int scar_qw4_calc_uscar_scratch_bytes(
    uint32_t d_model,
    uint32_t max_sc_n_q,
    int has_uscar,
    size_t* out_bytes
) {
    if (out_bytes == NULL || d_model == 0u) return -1;
    if (has_uscar == 0) {
        *out_bytes = sizeof(float);
        return 0;
    }
    size_t rows = 2u;
    if (max_sc_n_q > 0u && scar_checked_add_sz((size_t)max_sc_n_q, 1u, &rows) != 0) return -1;
    size_t base_floats = 0u, tot_floats = 0u, bytes = 0u;
    size_t disp_floats = (max_sc_n_q > 0u) ? (size_t)max_sc_n_q : 1u;
    if (scar_checked_mul_sz(rows, (size_t)d_model, &base_floats) != 0 ||
        scar_checked_add_sz(base_floats, disp_floats, &tot_floats) != 0 ||
        scar_checked_mul_sz(tot_floats, sizeof(float), &bytes) != 0) {
        return -1;
    }
    *out_bytes = bytes;
    return 0;
}

/* Wave S1 (B1) DRY: Single-source ScarGpuQw4ElemParams builder for SCAR_QW4_ELEM_MODE_SCACHE_FINISH (Metal, CUDA & tests). */
static inline void scar_qw4_init_scache_finish_params(
    uint32_t o_in,
    uint32_t d_model,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t has_q_gate,
    int want_uscar_query,
    ScarGpuQw4ElemParams* out_ep
) {
    if (out_ep == NULL) return;
    memset(out_ep, 0, sizeof(*out_ep));
    const uint32_t aux0 = scar_core_qw4_uscar_finish_aux0(want_uscar_query, n_kv, hd, d_model);
    const uint32_t gqa_rep = (n_kv > 0u && n_q >= n_kv) ? (n_q / n_kv) : 1u;
    out_ep->dim        = o_in;
    out_ep->num_groups = (aux0 >= (uint32_t)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV)
        ? scar_core_qw4_uscar_pack_geom_u32(gqa_rep, hd) : 0u;
    out_ep->group_dim  = d_model;
    out_ep->mode       = SCAR_QW4_ELEM_MODE_SCACHE_FINISH;
    out_ep->aux0       = aux0;
    out_ep->aux1       = has_q_gate;
}

/* Wave S1 (R3) DRY: Single-source ScarGpuQw4ElemParams builder for SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS (Metal, CUDA & tests). */
static inline void scar_qw4_init_uscar_cap_obs_params(
    uint32_t d_model,
    uint32_t o_in,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t obs_idx,
    ScarGpuQw4ElemParams* out_ep
) {
    if (out_ep == NULL) return;
    memset(out_ep, 0, sizeof(*out_ep));
    out_ep->dim        = d_model;
    out_ep->num_groups = scar_core_qw4_uscar_pack_geom_u32(n_kv, hd);
    out_ep->group_dim  = o_in;
    out_ep->mode       = SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS;
    out_ep->aux0       = scar_core_qw4_uscar_q_fold(o_in, d_model);
    out_ep->aux1       = obs_idx;
}

/* Wave 2E-2 DRY: Single-source ScarQw4StepMetrics population from GPU telemetry buffers (shared by Apple Metal & NVIDIA CUDA). */
static inline void scar_qw4_populate_gpu_step_metrics(
    int skip_readout,
    const uint32_t* sample_meta_opt,
    const uint32_t* hit_buf,
    double innov_sum,
    uint32_t innov_cnt,
    uint64_t state_bytes,
    uint64_t init_state_bytes,
    uint64_t reported_step_idx,
    ScarQw4StepMetrics* out_metrics
) {
    if (out_metrics == NULL) return;
    if (skip_readout != 0 || sample_meta_opt == NULL) {
        out_metrics->chosen_token  = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        out_metrics->is_vacuum     = 0u;
        out_metrics->support_size  = 0u;
        out_metrics->max_prob      = 0.0f;
        out_metrics->cap_margin_m8 = 0.0f;
    } else {
        out_metrics->chosen_token  = sample_meta_opt[0];
        out_metrics->is_vacuum     = sample_meta_opt[1];
        out_metrics->support_size  = sample_meta_opt[2];
        out_metrics->max_prob      = scar_bits_to_f32(sample_meta_opt[3]);
        out_metrics->cap_margin_m8 = scar_bits_to_f32(sample_meta_opt[4]);
    }
    uint32_t h_cur  = (hit_buf != NULL) ? hit_buf[SCAR_QW4_HIT_BUF_USCAR_OFF] : 0u;
    uint32_t h_acc  = (hit_buf != NULL) ? hit_buf[SCAR_QW4_HIT_BUF_STRIDE + SCAR_QW4_HIT_BUF_USCAR_OFF] : 0u;
    out_metrics->uscar_hits         = h_cur;
    out_metrics->scache_innovation  = (innov_cnt > 0u) ? (float)(innov_sum / (double)innov_cnt) : 0.0f;
    out_metrics->state_bytes        = state_bytes;
    out_metrics->delta_bytes        = (int64_t)state_bytes - (int64_t)init_state_bytes;
    out_metrics->step_idx           = reported_step_idx;
    out_metrics->batch_uscar_hits   = (uint64_t)h_cur + (uint64_t)h_acc;
    out_metrics->hier_pruned_blocks = 0u;
    out_metrics->spec_batched       = 0u;
}

/* Stage B-2 DRY (H4b): Single-source CRC32-verified UScarHeaderV2 refresh from MAP_SHARED mmap (Metal + CUDA). */
static inline void scar_qw4_uscar_refresh_hdr(const ScarMmapView* rw_mm, UScarHeaderV2* io_hdr) {
    if (rw_mm == NULL || io_hdr == NULL || rw_mm->base_ptr == NULL ||
        rw_mm->byte_len < sizeof(UScarHeaderV2)) {
        return;
    }
    UScarHeaderV2 cand;
    memcpy(&cand, rw_mm->base_ptr, sizeof(cand));
    uint32_t crc = scar_crc32_compute(&cand, offsetof(UScarHeaderV2, hdr_crc32), 0u);
    if (crc == cand.hdr_crc32) {
        *io_hdr = cand;
    }
}

/* Stage B-2 DRY (H4c): Single-source Online RRR capture plan (r_use, max_obs, stride) shared across C99/Metal/CUDA. */
static inline void scar_qw4_uscar_plan_capture(
    uint32_t count,
    uint16_t r_eff,
    uint16_t* out_r_use,
    uint32_t* out_max_obs,
    uint32_t* out_stride
) {
    if (out_r_use != NULL)   *out_r_use   = (r_eff == 0u) ? (uint16_t)SCAR_QW4_USCAR_DEFAULT_RANK : r_eff;
    if (out_max_obs != NULL) *out_max_obs = (count < SCAR_QW4_USCAR_MAX_OBS) ? count : SCAR_QW4_USCAR_MAX_OBS;
    if (out_stride != NULL) {
        *out_stride = (count == 0u)
            ? 1u
            : (uint32_t)(((uint64_t)count + (uint64_t)SCAR_QW4_USCAR_MAX_OBS - 1ULL) /
                         (uint64_t)SCAR_QW4_USCAR_MAX_OBS);
    }
}

/* Wave 2H-1 DRY: Exact 2^E unit-row normalization returning packed uint32_t knorm (zero FLT_MAX clamp, zero FTZ). */
static inline uint32_t scar_qw4_unit_row_2e_knorm_f32(const float* src, float* dst_unit, uint32_t n) {
    uint32_t amax_u = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t u = scar_f32_to_bits(scar_sanitize_f32(src[i])) & 0x7FFFFFFFu;
        if (u > amax_u) amax_u = u;
    }
    if (amax_u == 0u) {
        for (uint32_t i = 0u; i < n; ++i) dst_unit[i] = 0.0f;
        return 0u;
    }
    int e_max = 0;
    (void)scar_core_frexp_ieee_bits(amax_u, &e_max);
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        float xs = scar_core_ldexp_bits_f32(scar_sanitize_f32(src[i]), -e_max);
        dst_unit[i] = xs;
        sum_sq += (double)xs * (double)xs;
    }
    if (!(sum_sq > 0.0) || !isfinite(sum_sq)) {
        for (uint32_t i = 0u; i < n; ++i) dst_unit[i] = 0.0f;
        return 0u;
    }
    double nrm_d = sqrt(sum_sq);
    double inv_d = 1.0 / nrm_d;
    for (uint32_t i = 0u; i < n; ++i) {
        dst_unit[i] = scar_sanitize_f32((float)((double)dst_unit[i] * inv_d));
    }
    return scar_core_knorm_pack_u32((float)nrm_d, e_max);
}

/* Stage B-2 / Wave 2M-3 DRY (H4c): Callback-free single-source de-interleave + causal fact target build +
 * uscar_v2_mint_rrr_cartridge + optional CRC32 hdr refresh + anti-DSE scar_secure_zero_mem (shared by C99, Metal & CUDA).
 * io_hdr_opt may be NULL on backends that do not cache a UScarHeaderV2 (e.g., C99 CPU).
 * Sets *out_host_mutated_opt = 1 if MAP_SHARED fingerprint (or payload_crc32 when io_hdr_opt != NULL) changed even on error. */
int scar_qw4_uscar_mint_from_cap_rows(
    ScarMmapView* rw_mm,
    UScarHeaderV2* io_hdr_opt,
    const float* cap_rows,
    uint32_t n_obs,
    uint32_t d_model,
    uint64_t cartridge_hash,
    uint16_t r_use,
    float ridge_lambda,
    float horizon_kappa,
    int* out_host_mutated_opt
);

/* Wave 2J-4 DRY (Estado 2 -> Estado 1): Alignment-safe little-endian RAW_FP16 matrix-vector multiply
 * shared by C99 CPU engine (scar_qw4_engine_cpu.c) and analytical router probes (scar_qw4_convert.c). */
static inline void scar_qw4_raw_f16_matvec(
    const uint8_t* raw_f16_le,
    uint32_t rows,
    uint32_t cols,
    const float* x,
    float* out_y
) {
    if (raw_f16_le == NULL || x == NULL || out_y == NULL) return;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* rp = raw_f16_le + (size_t)r * (size_t)cols * 2u;
        double acc = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            float w = scar_core_f16_bits_to_f32_finite((uint32_t)scar_ld_le16(rp + (size_t)c * 2u));
            acc += (double)w * (double)scar_core_sanitize_f32(x[c]);
        }
        out_y[r] = scar_clamp_f64_to_f32(acc);
    }
}

/* Wave 2J-4 DRY: Deterministic Top-K + Tsallis-1.5 K-simplex MoE router shared by C99 CPU engine & converter probes.
 * Tie-breaks strictly by lower expert ID and returns K_eff = min(top_k, min(num_experts, SCAR_MOE_MAX_TOPK)). */
static inline uint32_t scar_qw4_moe_route_topk_tsallis15_f32(
    const float* router_logits,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_ids[SCAR_MOE_MAX_TOPK],
    float out_w[SCAR_MOE_MAX_TOPK]
) {
    for (uint32_t k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
        out_ids[k] = 0xFFFFFFFFu;
        out_w[k]   = 0.0f;
    }
    if (router_logits == NULL || num_experts == 0u || top_k == 0u) return 0u;
    uint32_t K = top_k;
    if (K > num_experts) K = num_experts;
    if (K > (uint32_t)SCAR_MOE_MAX_TOPK) K = (uint32_t)SCAR_MOE_MAX_TOPK;
    float top_val[SCAR_MOE_MAX_TOPK];
    for (uint32_t k = 0u; k < K; ++k) top_val[k] = -FLT_MAX;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        float v = scar_core_sanitize_f32(router_logits[e]);
        for (uint32_t k = 0u; k < K; ++k) {
            if (out_ids[k] == 0xFFFFFFFFu || v > top_val[k]) {
                for (uint32_t m = K - 1u; m > k; --m) {
                    top_val[m] = top_val[m - 1u];
                    out_ids[m] = out_ids[m - 1u];
                }
                top_val[k] = v;
                out_ids[k] = e;
                break;
            }
        }
    }
    if (K == 1u) {
        out_w[0] = 1.0f;
    } else {
        float inv_t_moe = scar_core_tsallis15_simplex_inv_temp_f32(K);
        for (uint32_t k = 0u; k < K; ++k) {
            top_val[k] = scar_core_sanitize_f32(scar_core_sanitize_f32(top_val[k]) * inv_t_moe);
        }
        float moe_lam = 0.0f;
        (void)scar_tsallis15_probs_f32(top_val, out_w, &moe_lam, (int)K);
    }
    return K;
}

/* Single-source ScarQw4ModelInfo base initializer shared across scar_qw4_{cpu,metal,cuda}_open. */
static inline void scar_qw4_init_model_info_base(
    ScarQw4ModelInfo* out_info,
    const ScarQw4HeaderV1* h,
    const ScarQw4EngineConfig* cfg
) {
    if (out_info == NULL || h == NULL || cfg == NULL) return;
    out_info->num_layers     = h->num_layers;
    out_info->d_model        = h->d_model;
    out_info->vocab_size     = h->vocab_size;
    out_info->num_experts    = h->num_experts;
    out_info->moe_top_k      = h->moe_top_k;
    out_info->hc_count       = 1u;
    out_info->num_ring_banks = cfg->num_ring_banks;
    memcpy(out_info->ring_banks, cfg->ring_banks, sizeof(out_info->ring_banks));
    out_info->ring_fp16      = cfg->ring_fp16 ? 1u : 0u;
    out_info->biorth_fp16    = cfg->biorth_fp16 ? 1u : 0u;
    out_info->biorth_buckets = (cfg->biorth_buckets > 0u) ? cfg->biorth_buckets : 1u;
    out_info->ring_elastic   = cfg->ring_elastic ? 1u : 0u;
    out_info->hier_prune     = 0u;
    out_info->moe_lru_active = 0u;
    out_info->expects_engram = ((h->flags & SCAR_QW4_FLAG_HAS_ENGRAM_EXT) != 0u) ? 1u : 0u;
}

/* Wave 2J-4 DRY: Single-source fail-closed validator (bounds + overflow + aliasing) for collect_calib_stats across C99, Metal & CUDA. */
static inline int scar_qw4_validate_collect_calib_args(
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t vocab_size,
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    const float* out_gu_col_rms,
    const float* out_exp_mass
) {
    if (token_ids == NULL || out_gu_col_rms == NULL || vocab_size == 0u ||
        !scar_qw4_calib_geom_valid(num_layers, d_model, num_experts, count)) {
        return -1;
    }
    if (num_experts > 0u && out_exp_mass == NULL) return -1;
    size_t tok_b = 0u, gu_b = 0u, exp_b = 0u;
    if (scar_checked_mul_sz((size_t)count, sizeof(uint32_t), &tok_b) != 0 ||
        scar_checked_mul3_sz((size_t)num_layers, (size_t)d_model, sizeof(float), &gu_b) != 0 ||
        scar_checked_mul3_sz((size_t)num_layers, (size_t)num_experts, sizeof(float), &exp_b) != 0) {
        return -1;
    }
    if (scar_byte_ranges_overlap(token_ids, tok_b, out_gu_col_rms, gu_b)) return -1;
    if (exp_b > 0u && out_exp_mass != NULL) {
        if (scar_byte_ranges_overlap(token_ids, tok_b, out_exp_mass, exp_b) ||
            scar_byte_ranges_overlap(out_gu_col_rms, gu_b, out_exp_mass, exp_b)) {
            return -1;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (token_ids[i] >= vocab_size) return -1;
    }
    return 0;
}

static inline float scar_qw4_calib_sq_to_rms_f32(double sq_sum, double inv_n) {
    double sq = sq_sum * inv_n;
    float  rv = (sq > 0.0 && scar_isfinite_f64(sq)) ? scar_clamp_f64_to_f32(sqrt(sq)) : 0.0f;
    return (rv > 0.0f && scar_isfinite_f32(rv)) ? rv : 0.0f;
}

static inline float scar_qw4_calib_mass_to_f32(double mass_d) {
    float fv = (mass_d > 0.0 && scar_isfinite_f64(mass_d)) ? scar_clamp_f64_to_f32(mass_d) : 0.0f;
    return (fv > 0.0f && scar_isfinite_f32(fv)) ? fv : 0.0f;
}

/* Single-source alignment-safe 2^E (float m, int32_t e) GPU calibration buffer finalizer (shared by Metal & CUDA). */
static inline void scar_qw4_finalize_calib_2e_host(
    const uint8_t* gu_me_bytes,
    const uint8_t* exp_me_bytes,
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
) {
    const double inv_n = 1.0 / (double)count;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const uint8_t* gm_p = gu_me_bytes + (size_t)l * 2u * (size_t)d_model * sizeof(float);
        const uint8_t* ge_p = gm_p + (size_t)d_model * sizeof(float);
        float* dst_g = out_gu_col_rms + (size_t)l * (size_t)d_model;
        for (uint32_t c = 0u; c < d_model; ++c) {
            float   gm = scar_ld_f32(gm_p + (size_t)c * 4u);
            int32_t ge = (int32_t)scar_ld_u32(ge_p + (size_t)c * 4u);
            double  sq = (gm > 0.0f && scar_isfinite_f32(gm)) ? ldexp((double)gm, (int)ge) : 0.0;
            dst_g[c]   = scar_qw4_calib_sq_to_rms_f32(sq, inv_n);
        }
        if (num_experts > 0u && out_exp_mass != NULL && exp_me_bytes != NULL) {
            const uint8_t* em_p = exp_me_bytes + (size_t)l * 2u * (size_t)num_experts * sizeof(float);
            const uint8_t* ee_p = em_p + (size_t)num_experts * sizeof(float);
            float* dst_e = out_exp_mass + (size_t)l * (size_t)num_experts;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                float   em = scar_ld_f32(em_p + (size_t)e * 4u);
                int32_t ee = (int32_t)scar_ld_u32(ee_p + (size_t)e * 4u);
                double  mv = (em > 0.0f && scar_isfinite_f32(em)) ? ldexp((double)em, (int)ee) : 0.0;
                dst_e[e]   = scar_qw4_calib_mass_to_f32(mv);
            }
        }
    }
}

/* Wave U2A.1 DRY: Single-source 87.5% RWSS Full Zero-Copy working-set cap shared by Metal open() & auto-budgeting. */
static inline uint64_t scar_qw4_calc_full_zc_rwss_thresh_bytes(uint64_t rwss_bytes) {
    return (rwss_bytes / 8ULL) * 7ULL;
}

/* Single-source conservative OS/scratch headroom reserve: min(512 MiB, rwss_bytes / 16). */
static inline uint64_t scar_qw4_calc_os_headroom_bytes(uint64_t rwss_bytes) {
    const uint64_t cap_512m  = 512ULL * 1024ULL * 1024ULL;
    const uint64_t sixteenth = rwss_bytes >> 4;
    return (sixteenth < cap_512m) ? sixteenth : cap_512m;
}

/* Wave 2L-1 DRY: Single-source auto GPU working-set headroom calculator shared by Metal MoE-LRU & unit tests.
 *   - Budgeted MoE LRU + F_NOCACHE direct I/O: 70% RWSS - fixed - os_headroom (zero UBC bloat from routed preads!)
 *   - Budgeted MoE LRU without direct I/O    : 55% RWSS - fixed - os_headroom (preserves macOS UBC headroom)
 *   - Full Zero-Copy                         : 87.5% RWSS - fixed */
static inline uint64_t scar_qw4_calc_moe_lru_auto_cap_bytes(
    uint64_t rwss_bytes,
    int moe_lru_enabled,
    int moe_direct_io_active,
    uint64_t wired_bytes,
    uint64_t state_bytes,
    uint64_t scratch_bytes
) {
    const uint64_t auto_working_cap = moe_lru_enabled
        ? (moe_direct_io_active ? ((rwss_bytes / 10ULL) * 7ULL) : ((rwss_bytes / 20ULL) * 11ULL))
        : scar_qw4_calc_full_zc_rwss_thresh_bytes(rwss_bytes);
    uint64_t fixed_gpu_bytes = wired_bytes;
    if (scar_checked_add_u64(&fixed_gpu_bytes, state_bytes) != 0 ||
        scar_checked_add_u64(&fixed_gpu_bytes, scratch_bytes) != 0) {
        return 0ULL;
    }
    const uint64_t os_headroom = moe_lru_enabled ? scar_qw4_calc_os_headroom_bytes(rwss_bytes) : 0ULL;
    if (auto_working_cap > fixed_gpu_bytes && (auto_working_cap - fixed_gpu_bytes) > os_headroom) {
        return auto_working_cap - fixed_gpu_bytes - os_headroom;
    }
    return 0ULL;
}

/* Wave 2L-1 DRY: Single-source S3-FIFO-MoE queue sizing (10% S for tiny pools < 256 preserving Gate 27n-3;
 * 20% S for pools >= 256 preventing single-token 40x8=320 thrash; 2x Ghost ring clamped < UINT32_MAX). */
static inline void scar_qw4_calc_s3fifo_caps(
    uint32_t pool_slots,
    uint64_t moe_keys_sz,
    uint32_t* out_s_cap,
    uint32_t* out_m_cap,
    uint32_t* out_g_cap
) {
    uint32_t s_cap = 0u;
    if (pool_slots >= 256u) {
        s_cap = pool_slots / 5u;
    } else if (pool_slots >= 4u) {
        s_cap = pool_slots / 10u;
        if (s_cap == 0u) s_cap = 1u;
    }
    const uint32_t m_cap = pool_slots - s_cap;
    uint32_t g_cap = 0u;
    if (s_cap > 0u) {
        uint64_t g64 = (uint64_t)pool_slots * 2ULL;
        if (moe_keys_sz < g64) g64 = moe_keys_sz;
        if (g64 >= (uint64_t)UINT32_MAX) g64 = (uint64_t)UINT32_MAX - 1ULL;
        g_cap = (uint32_t)g64;
    }
    if (out_s_cap != NULL) *out_s_cap = s_cap;
    if (out_m_cap != NULL) *out_m_cap = m_cap;
    if (out_g_cap != NULL) *out_g_cap = g_cap;
}

/* Wave 2L-1 DRY: Overflow-safe 4 KiB-aligned Direct-I/O slot stride padding (+4 KiB head slack & 4 KiB round-up
 * strictly when F_NOCACHE direct I/O is active and raw_pair_sz >= 64 KiB, preserving tiny unit-test pool caps). */
static inline int scar_qw4_align_4k_dma_slot_stride(
    uint64_t raw_pair_sz,
    int direct_io_active,
    uint64_t* out_stride
) {
    if (out_stride == NULL || raw_pair_sz == 0ULL) return -1;
    if (!direct_io_active || raw_pair_sz < 65536ULL) {
        *out_stride = raw_pair_sz;
        return 0;
    }
    uint64_t with_slack = raw_pair_sz;
    if (scar_checked_add_u64(&with_slack, 4096ULL) != 0) return -1;
    return scar_checked_align_pow2_u64(with_slack, 4096ULL, out_stride);
}

/* Wave 2M-1 DRY: Pure-C deterministic planner for time-multiplexing the 2 ping-pong prefill
 * LayerMoESlab staging windows onto disjoint contiguous tail slices of existing S3-FIFO pool buffers.
 * Never straddles across two MTLBuffers, skips partial tail pools smaller than 1 slab, enforces
 * 64B Law-8 alignment & overflow-safe bounds, and guarantees >= min_keep_slots remain unaliased. */
typedef struct {
    uint32_t pool_idx[2];
    uint32_t slot_start[2];
    uint64_t byte_off[2];
    uint32_t slab_slots;
    int      valid;
} ScarQw4SlabAliasPlan;

static inline int scar_qw4_plan_slab_alias(
    uint32_t pool_slots,
    uint32_t slots_per_pool,
    uint32_t num_pools,
    uint64_t slot_stride,
    uint64_t max_slab_bytes,
    uint32_t min_keep_slots,
    ScarQw4SlabAliasPlan* out_plan
) {
    if (out_plan == NULL) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    if (pool_slots == 0u || slots_per_pool == 0u || num_pools == 0u ||
        slot_stride == 0ULL || max_slab_bytes == 0ULL || (slot_stride & 63ULL) != 0ULL) {
        return -1;
    }
    const uint64_t prev_pools_slots = (uint64_t)(num_pools - 1u) * (uint64_t)slots_per_pool;
    if (prev_pools_slots >= (uint64_t)pool_slots) return -1;
    const uint64_t last_pool_slots = (uint64_t)pool_slots - prev_pools_slots;
    if (last_pool_slots > (uint64_t)slots_per_pool) return -1;

    const uint64_t k_slab64 = 1ULL + (max_slab_bytes - 1ULL) / slot_stride;
    if (k_slab64 > (uint64_t)slots_per_pool) return -1;
    if (k_slab64 > ((uint64_t)pool_slots >> 1)) return -1;
    const uint32_t k_slab = (uint32_t)k_slab64;
    const uint32_t total_res = 2u * k_slab;
    if (pool_slots <= total_res || (pool_slots - total_res) < min_keep_slots) return -1;

    ScarQw4SlabAliasPlan tmp;
    memset(&tmp, 0, sizeof(tmp));
    uint32_t placed = 0u;
    for (uint32_t pool_rem = num_pools; pool_rem > 0u && placed < 2u; --pool_rem) {
        const uint32_t p = pool_rem - 1u;
        uint32_t rem = (p + 1u < num_pools) ? slots_per_pool : (uint32_t)last_pool_slots;
        uint64_t p_bytes = 0ULL;
        if (scar_checked_mul_u64((uint64_t)rem, slot_stride, &p_bytes) != 0) return -1;
        while (rem >= k_slab && placed < 2u) {
            const uint32_t local_start = rem - k_slab;
            uint64_t boff = 0ULL;
            uint64_t bend = 0ULL;
            if (scar_checked_mul_u64((uint64_t)local_start, slot_stride, &boff) != 0) return -1;
            bend = boff;
            if (scar_checked_add_u64(&bend, max_slab_bytes) != 0 || bend > p_bytes) return -1;
            tmp.pool_idx[placed]   = p;
            tmp.slot_start[placed] = p * slots_per_pool + local_start;
            tmp.byte_off[placed]   = boff;
            rem -= k_slab;
            placed++;
        }
    }
    if (placed != 2u) return -1;
    tmp.slab_slots = k_slab;
    tmp.valid      = 1;
    *out_plan = tmp;
    return 0;
}

/* Wave 2C DRY: Single-source table of Metal LRU/prefill env overrides isolated by CLI --self-test & Metal test suites. */
#define SCAR_QW4_METAL_OVERRIDE_ENV_COUNT 6

static inline const char* scar_qw4_metal_override_env_name(int idx) {
    static const char* const k_vars[SCAR_QW4_METAL_OVERRIDE_ENV_COUNT] = {
        "SCAR_METAL_MOE_LRU_BUDGET_MB",
        "SCAR_METAL_MOE_LRU_MAX_SLOTS",
        "SCAR_METAL_MOE_POOL_CAP_BYTES",
        "SCAR_METAL_MOE_SLAB_STREAM",
        "SCAR_METAL_MOE_DIRECT_IO",
        "SCAR_METAL_PREFILL_SUPER_BATCH"
    };
    return (idx >= 0 && idx < SCAR_QW4_METAL_OVERRIDE_ENV_COUNT) ? k_vars[idx] : NULL;
}

/* Wave D2 DRY: Single-source metadata-only SCARQW41 descriptor & topology parser shared across
 * C99 CPU, Apple Metal, and NVIDIA CUDA open() (0 payload page faults; preserves embed_host_pread & V1=1 LRU). */
#define SCAR_QW4_DESC_NONE UINT32_MAX

enum ScarQw4RootSlot {
    SCAR_QW4_RSLOT_EMBED_TOKENS = 0,
    SCAR_QW4_RSLOT_FINAL_NORM,
    SCAR_QW4_RSLOT_FINAL_HC_NORM,
    SCAR_QW4_RSLOT_FINAL_HC_DOWN,
    SCAR_QW4_RSLOT_FINAL_HC_UP,
    SCAR_QW4_RSLOT_LM_HEAD,
    SCAR_QW4_RSLOT_COUNT
};

enum ScarQw4LayerSlot {
    /* Raw slots (0..17) */
    SCAR_QW4_LSLOT_INPUT_NORM = 0,
    SCAR_QW4_LSLOT_POST_ATTN_NORM,
    SCAR_QW4_LSLOT_HC_ATTN_NORM,
    SCAR_QW4_LSLOT_HC_ATTN_INJECT,
    SCAR_QW4_LSLOT_HC_MLP_NORM,
    SCAR_QW4_LSLOT_HC_MLP_INJECT,
    SCAR_QW4_LSLOT_DN_CONV1D,
    SCAR_QW4_LSLOT_DN_A_LOG,
    SCAR_QW4_LSLOT_DN_DT_BIAS,
    SCAR_QW4_LSLOT_DN_NORM,
    SCAR_QW4_LSLOT_QSA_Q_NORM,
    SCAR_QW4_LSLOT_QSA_K_NORM,
    SCAR_QW4_LSLOT_MOE_GATE,
    SCAR_QW4_LSLOT_MOE_SHARED_GATE,
    SCAR_QW4_LSLOT_PLE_CONV1D,
    SCAR_QW4_LSLOT_PLE_NORM_KEY,
    SCAR_QW4_LSLOT_PLE_NORM_QUERY,
    SCAR_QW4_LSLOT_PLE_NORM_CONV,
    /* Matrix slots (18..32) */
    SCAR_QW4_LSLOT_HC_ATTN_DOWN,
    SCAR_QW4_LSLOT_HC_ATTN_UP,
    SCAR_QW4_LSLOT_HC_MLP_DOWN,
    SCAR_QW4_LSLOT_HC_MLP_UP,
    SCAR_QW4_LSLOT_DN_IN_QKV,
    SCAR_QW4_LSLOT_DN_IN_Z,
    SCAR_QW4_LSLOT_DN_IN_A,
    SCAR_QW4_LSLOT_DN_IN_B,
    SCAR_QW4_LSLOT_DN_OUT_PROJ,
    SCAR_QW4_LSLOT_QSA_Q_PROJ,
    SCAR_QW4_LSLOT_QSA_K_PROJ,
    SCAR_QW4_LSLOT_QSA_V_PROJ,
    SCAR_QW4_LSLOT_QSA_O_PROJ,
    SCAR_QW4_LSLOT_PLE_KEY_PROJ,
    SCAR_QW4_LSLOT_PLE_VALUE_PROJ,
    /* Contiguous LayerMoESlab (33) */
    SCAR_QW4_LSLOT_MOE_SLAB,
    SCAR_QW4_LSLOT_COUNT
};

typedef struct {
    uint32_t desc_idx[SCAR_QW4_LSLOT_COUNT]; /* SCAR_QW4_DESC_NONE if absent */
    int      has_hc;
    uint32_t hc_lowrank;
    int      has_deltanet;
    uint32_t dn_num_k_heads;
    uint32_t dn_num_v_heads;
    uint32_t dn_k_dim;
    uint32_t dn_v_dim;
    uint32_t dn_conv_k;
    uint32_t dn_qkv_total;
    int      has_scache;
    uint32_t qsa_o_in;
    uint32_t qsa_kv_out;
    uint32_t qsa_has_gate;
    uint32_t qsa_hd;
    uint32_t qsa_n_q;
    uint32_t qsa_n_kv;
    uint32_t qsa_sub_d;
    uint32_t qsa_h_kv_sub;
    int      has_moe;
    int      has_ple;       /* 1 iff PLE present AND eng_hdr_opt != NULL */
    uint32_t ple_p_rows;    /* > 0 whenever PLE descriptors exist */
    uint32_t ple_conv_k;
    uint32_t ple_conv_dil;
    uint32_t ple_conv_ring_len;
} ScarQw4LayerTopology;

typedef struct {
    uint32_t              num_layers;
    uint32_t              root_idx[SCAR_QW4_RSLOT_COUNT]; /* SCAR_QW4_DESC_NONE if absent */
    int                   has_separate_lm_head; /* 1 iff explicit LM_HEAD descriptor present (never tied) */
    int                   embed_is_raw_f16;
    int                   has_final_hc;
    uint32_t              final_hc_lowrank;
    ScarQw4LayerTopology* layers;               /* [num_layers], owned by scar_qw4_parsed_topology_free */
    uint32_t              hc_count;
    uint32_t              deltanet_layers;
    uint32_t              scache_layers;
    uint32_t              moe_layers;
    uint32_t              expects_engram;
    uint32_t              uscar_anchor_layer;   /* UINT32_MAX when scache_layers == 0 */
    uint32_t              last_ple_layer;       /* UINT32_MAX when any_ple == 0 */
    int                   any_ple;
    uint32_t              base_max_work_dim;    /* >= 4*D (non-MoE/non-vocab matrices, HC, DN, QSA, PLE) */
    uint32_t              max_dn_nv2;           /* max(2*nv) across DeltaNet layers (CPU work_c) */
    uint32_t              max_dn_kd;
    uint32_t              max_sc_kv_out;
    uint32_t              max_sc_hd;
    uint32_t              max_sc_n_q;
    uint32_t              max_sc_n_kv;
    uint32_t              max_e_dim;            /* >= 64u, covers eng_hdr_opt & ple_key_proj.cols */
} ScarQw4ParsedTopology;

int  scar_qw4_parse_topology(
    const ScarQw4View* view,
    const ScarEngramHeaderV1* eng_hdr_opt,
    ScarQw4ModelInfo* io_info_opt,
    ScarQw4ParsedTopology* out_topo
);
void scar_qw4_parsed_topology_free(ScarQw4ParsedTopology* topo);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_INTERNAL_H */

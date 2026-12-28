/*
 * native/src/c99/scar_scientific_2d.c
 *
 * Sovereign C11/SIMD Implementation of:
 *   1. D4 VQ4 100%-symmetric 249-shell lattice + optional adaptive weighted K-Means LUT (SoA-packed)
 *   2. SC2DSCAR v2 2D Biorthogonal Scar Field Codec (MIG-01, NAT-01, NAT-02, Quebra 1, Quebra 5)
 *   3. ScarBlockViewV6 O(1) Zero-Copy mmap Random Block Reader & Gather (MIG-02, Quebra 6)
 *   (ScarScratchArena & scar_parallel_chunks_run live canonically in scar_operator_core.c)
 *
 * Hardened against Stage 1 Pair + Adversarial Challenger audit (C1..C9, H1..H3, H8, H10, M1..M4).
 * Zero Python, Zero Autograd, Zero Gaussians.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Alignment-safe load/store/arena/alloc64 helpers reused 100% DRY from scar_codec_internal.h */

static inline ScarSci2DSpikeEntry scar_ld_spike(const void* base_sp, uint32_t idx) {
    ScarSci2DSpikeEntry e;
    memcpy(&e, (const uint8_t*)base_sp + (size_t)idx * sizeof(e), sizeof(e));
    return e;
}

static inline void scar_st_spike(void* base_sp, uint32_t idx, ScarSci2DSpikeEntry e) {
    memcpy((uint8_t*)base_sp + (size_t)idx * sizeof(e), &e, sizeof(e));
}

/* Bilateral Ruiz 2^E + FP16 unscaling uses canonical scar_unscale_bilateral_2e_f64() from scar_math_2e.h */

/* Multi-core dispatcher scar_parallel_chunks_run & ScarScratchArena live canonically in scar_operator_core.c */

/* ============================================================================
 * 2. Canonical Deterministic 100%-Symmetric D4 LUT256 & Signs64
 * ============================================================================ */

static int          g_sci_luts_state = 0;
static float        g_sci_d4_lut[256][4];
SCAR_ALIGN32 static ScarD4LutSoA g_sci_d4_soa;
static float        g_sci_signs64[64];

void scar_sci_build_default_signs64(float out_signs64[64]) {
    if (out_signs64 == NULL) return;
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t h = (i * 2654435761u) ^ (i >> 3);
        out_signs64[i] = ((h & 1u) != 0u) ? -1.0f : 1.0f;
    }
}

void scar_sci_build_default_d4_lut(float out_d4[256][4]) {
    memset(out_d4, 0, 256u * 4u * sizeof(float));
    int cnt = 1; /* code 0 = exact vacuum (0,0,0,0) */
    const float inv_sqrt2 = SCAR_D4_CANON_INV_SQRT2_F32;
    /* 1. Fine inner axis shell: 8 vectors (+-0.5, 0, 0, 0) */
    for (int ax = 0; ax < 4; ++ax) {
        for (int sg = -1; sg <= 1; sg += 2) {
            out_d4[cnt][ax] = 0.5f * (float)sg;
            ++cnt;
        }
    }
    /* 2. Fine inner half-integer diagonal shell: 16 vectors (+-0.5, +-0.5, +-0.5, +-0.5) / sqrt(2) */
    for (int m = 0; m < 16; ++m) {
        for (int j = 0; j < 4; ++j) {
            out_d4[cnt][j] = (((m >> j) & 1) ? 0.5f : -0.5f) * inv_sqrt2;
        }
        ++cnt;
    }
    /* 3. Complete symmetric D4 shells n^2 in {2, 4, 6, 8} (24+24+96+24 = 168) */
    for (int target_n2 = 2; target_n2 <= 8; target_n2 += 2) {
        for (int a = -2; a <= 2; ++a) {
            for (int b = -2; b <= 2; ++b) {
                for (int c = -2; c <= 2; ++c) {
                    for (int d = -2; d <= 2; ++d) {
                        if (((a + b + c + d) & 1) != 0) continue;
                        if (a * a + b * b + c * c + d * d != target_n2) continue;
                        out_d4[cnt][0] = (float)a * inv_sqrt2;
                        out_d4[cnt][1] = (float)b * inv_sqrt2;
                        out_d4[cnt][2] = (float)c * inv_sqrt2;
                        out_d4[cnt][3] = (float)d * inv_sqrt2;
                        ++cnt;
                    }
                }
            }
        }
    }
    /* 4. Complete symmetric outer D4 sub-shell (+-3, +-1, 0, 0) / sqrt(2) (48 vectors) */
    for (int a = -3; a <= 3; ++a) {
        for (int b = -3; b <= 3; ++b) {
            for (int c = -3; c <= 3; ++c) {
                for (int d = -3; d <= 3; ++d) {
                    int aa = abs(a), ab = abs(b), ac = abs(c), ad = abs(d);
                    int n2 = aa * aa + ab * ab + ac * ac + ad * ad;
                    int mx = aa;
                    if (ab > mx) mx = ab;
                    if (ac > mx) mx = ac;
                    if (ad > mx) mx = ad;
                    if (n2 == 10 && mx == 3) {
                        out_d4[cnt][0] = (float)a * inv_sqrt2;
                        out_d4[cnt][1] = (float)b * inv_sqrt2;
                        out_d4[cnt][2] = (float)c * inv_sqrt2;
                        out_d4[cnt][3] = (float)d * inv_sqrt2;
                        ++cnt;
                    }
                }
            }
        }
    }
    /* 5. Outer axis peak shell (+-2.5, 0, 0, 0) (8 vectors -> 249 symmetric vectors total) */
    for (int ax = 0; ax < 4; ++ax) {
        for (int sg = -1; sg <= 1; sg += 2) {
            out_d4[cnt][ax] = 2.5f * (float)sg;
            ++cnt;
        }
    }
}

static void scar_sci_ensure_luts(void) {
    if (__atomic_load_n(&g_sci_luts_state, __ATOMIC_ACQUIRE) == 2) {
        return;
    }
    scar_ensure_global_luts();
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_sci_luts_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        scar_sci_build_default_signs64(g_sci_signs64);
        scar_sci_build_default_d4_lut(g_sci_d4_lut);
        scar_pack_d4_lut_soa((const float (*)[4])g_sci_d4_lut, NULL, &g_sci_d4_soa);
        __atomic_store_n(&g_sci_luts_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_sci_luts_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}

const float (*scar_sci_get_default_d4_lut(void))[4] {
    scar_sci_ensure_luts();
    return g_sci_d4_lut;
}

const ScarD4LutSoA* scar_sci_get_default_d4_soa(void) {
    scar_sci_ensure_luts();
    return &g_sci_d4_soa;
}

const float* scar_sci_get_default_signs64(void) {
    scar_sci_ensure_luts();
    return g_sci_signs64;
}

/* POPCNT sparse bitmask helpers live canonically in scar_codec_internal.h (Estado 1 DRY) */

/* ============================================================================
 * 3. Safe Double Median & MAD Computation (uses canonical scar_cmp_f64_asc)
 * ============================================================================ */

static double scar_median_sorted_f64(const double* sorted, size_t n) {
    if (n == 0u) return 0.0;
    if ((n & 1u) != 0u) return sorted[n >> 1];
    double lo = sorted[(n >> 1) - 1u];
    double hi = sorted[n >> 1];
    return lo + 0.5 * (hi - lo);
}

static float scar_estimate_mad_f32(const float* x_eq, size_t numel) {
    double samples[4096];
    size_t count = 0u;
    size_t stride = (numel > 4096u) ? (numel / 4096u) : 1u;
    for (size_t i = 0u; i < numel && count < 4096u; i += stride) {
        float v = x_eq[i];
        if (scar_isfinite_f32(v) && v != 0.0f) samples[count++] = (double)v;
    }
    if (count < 8u) return 0.0f;
    qsort(samples, count, sizeof(double), scar_cmp_f64_asc);
    double med = scar_median_sorted_f64(samples, count);
    for (size_t i = 0u; i < count; ++i) samples[i] = fabs(samples[i] - med);
    qsort(samples, count, sizeof(double), scar_cmp_f64_asc);
    return (float)(1.4826 * scar_median_sorted_f64(samples, count));
}

/* ============================================================================
 * 4. Per-Rank Ternary Scar Slice Evaluator
 *    (Reuses canonical scar_eval_2d_ternary_scar_slice_ranks_f32 in scar_operator_core.c)
 * ============================================================================ */

/* ============================================================================
 * 5. Block Quantizer (CHG-02 / DRY-01: Delegates to scar_quantize_block64_custom_soa_f32)
 * ============================================================================ */

static void scar_quantize_one_block64(
    const float* resid_blk64,
    uint32_t codec_mode,
    int biorthogonal,
    const ScarD4LutSoA* d4_soa,
    uint8_t* out_codes,
    float* out_scale,
    float* out_reconstructed_opt
) {
    float rec_tmp[64];
    int use_e8 = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
    scar_quantize_block64_custom_soa_f32(
        resid_blk64,
        use_e8,
        1, /* init_by_rms */
        biorthogonal,
        1, /* post_scale_rec: post-butterfly scaling parity with SC2DSCAR v2 decoders (R1-1 / CH-4) */
        use_e8 ? NULL : ((d4_soa != NULL) ? d4_soa : &g_sci_d4_soa),
        g_sci_signs64,
        out_codes,
        out_scale,
        (out_reconstructed_opt != NULL) ? out_reconstructed_opt : rec_tmp
    );
}

/* ============================================================================
 * 6. SC2DSCAR v2 Configuration, Sizing & Encode
 * ============================================================================ */

void scar_sci2d_default_config(ScarSci2DConfig* cfg, uint32_t codec_mode) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->codec_mode = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8)
                          ? SCAR_SCI2D_CODEC_GOSSET_E8
                          : SCAR_SCI2D_CODEC_D4_VQ4;
    cfg->max_scar_rank = 16u;
    cfg->max_point_spikes = 256u;
    cfg->biorthogonal = 1;
    cfg->preserve_exact_zeros = -1;
    cfg->use_adaptive_d4_lut = 0;
    cfg->mad_shock_sigma = 6.0f;
    cfg->max_rel_err = 0.0f;
    cfg->abs_tolerance = 0.0;
    cfg->exact_lossless = 0;
}

typedef struct {
    float    abs_err;
    uint32_t row_idx;
    uint32_t col_idx;
    uint32_t exact_bits;
} ScarSpikeCandidate;

size_t scar_sci2d_max_encoded_bytes(uint32_t rows, uint32_t cols, const ScarSci2DConfig* cfg) {
    if (rows == 0u || cols == 0u || cols > UINT32_MAX - 63u) return 0u;
    if (cfg != NULL) {
        if (cfg->codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && cfg->codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
            return 0u;
        }
        if (scar_sci2d_config_validate_tolerances(cfg->max_rel_err, cfg->abs_tolerance) != 0) {
            return 0u;
        }
    }
    uint64_t numel = (uint64_t)rows * (uint64_t)cols;
    if (numel > 0x7FFFFFFFULL || numel > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float)) return 0u;
    uint64_t padded_cols = SCAR_ALIGN64_U64(cols);
    uint64_t num_blocks = (uint64_t)rows * (padded_cols >> 6);
    if (num_blocks > (uint64_t)UINT32_MAX) return 0u;
    uint32_t max_rank = (cfg != NULL) ? cfg->max_scar_rank : 16u;
    if (max_rank > 64u) max_rank = 64u;
    uint32_t mode = (cfg != NULL) ? cfg->codec_mode : SCAR_SCI2D_CODEC_D4_VQ4;

    uint64_t b = 128ULL;
    b += SCAR_ALIGN64_U64(((uint64_t)rows + (uint64_t)cols) * 4ULL);
    b += SCAR_ALIGN64_U64((uint64_t)max_rank * 4ULL);
    b += SCAR_ALIGN64_U64(scar_op_ta_bytes(max_rank, cols));
    b += SCAR_ALIGN64_U64(scar_op_tb_bytes(rows, max_rank));
    uint32_t cs_est = scar_core_sci2d_code_stride(mode);
    if (cs_est == 0u) return 0u;
    b += SCAR_ALIGN64_U64(num_blocks * (uint64_t)cs_est);
    b += SCAR_ALIGN64_U64(num_blocks * 6ULL + 256ULL * 16ULL);
    uint64_t dir_words = (num_blocks + 63ULL) >> 6;
    uint64_t pop_sec = scar_popcnt_section_bytes_u64((uint32_t)dir_words, (uint32_t)num_blocks);
    if (pop_sec == 0ULL) return 0u;
    b += 3ULL * SCAR_ALIGN64_U64(pop_sec + 64ULL);
    b += SCAR_ALIGN64_U64(((uint64_t)rows + 1ULL) * 4ULL);
    uint64_t max_spikes = (cfg != NULL && cfg->exact_lossless == 0 && cfg->abs_tolerance <= 0.0 && cfg->max_rel_err <= 0.0f)
                              ? (uint64_t)cfg->max_point_spikes
                              : numel;
    if (max_spikes > numel) max_spikes = numel;
    b += SCAR_ALIGN64_U64(max_spikes * (uint64_t)sizeof(ScarSci2DSpikeEntry));
    uint64_t raw_cap = 128ULL + SCAR_ALIGN64_U64(numel * 4ULL) + 64ULL;
    if (b < raw_cap) b = raw_cap;
#if SIZE_MAX < UINT64_MAX
    if (b > (uint64_t)SIZE_MAX) return 0u;
#endif
    return (size_t)b;
}

/* Exact scratch sizing covering ScarSpikeCandidate (16B), 45B/blk, Ruiz FP64 & ALS/ICM temps (C8/BUG-03/R1/DRY-01) */
size_t scar_sci2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u) return 4096u;
    if (cols > UINT32_MAX - 63u) return 0u;
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    uint64_t padded_cols = SCAR_ALIGN64_U64(cols);
    uint64_t num_blocks = (uint64_t)rows * (padded_cols >> 6);
    if (numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float) ||
        num_blocks > (uint64_t)UINT32_MAX) return 0u;
    if (max_scar_rank > 64u) max_scar_rank = 64u;
    uint64_t need = 0ULL;
    need += SCAR_ALIGN64_U64(numel64 * sizeof(float)) * 4ULL; /* x_work, x_eq, x_fit, x_rec_res */
    need += SCAR_ALIGN64_U64((uint64_t)rows * sizeof(uint16_t)) * 2ULL
            + SCAR_ALIGN64_U64((uint64_t)rows * sizeof(float))
            + SCAR_ALIGN64_U64((uint64_t)rows * sizeof(double));
    need += SCAR_ALIGN64_U64((uint64_t)cols * sizeof(uint16_t)) * 2ULL
            + SCAR_ALIGN64_U64((uint64_t)cols * sizeof(float))
            + SCAR_ALIGN64_U64((uint64_t)cols * sizeof(double));
    need += SCAR_ALIGN64_U64(num_blocks)
            + SCAR_ALIGN64_U64(num_blocks * 8ULL) * 3ULL
            + SCAR_ALIGN64_U64(num_blocks * 16ULL)
            + SCAR_ALIGN64_U64(num_blocks * 4ULL)
            + SCAR_ALIGN64_U64(num_blocks * 2ULL);
    uint32_t r_use = (max_scar_rank > 0u) ? max_scar_rank : 1u;
    need += SCAR_ALIGN64_U64(scar_op_ta_bytes(r_use, cols));
    need += SCAR_ALIGN64_U64(scar_op_tb_bytes(rows, r_use));
    uint64_t fit_need = (uint64_t)scar_fit_2d_bilateral_scratch_bytes(rows, cols, max_scar_rank);
    if (max_scar_rank > 0u && fit_need == 0u) return 0u;
    uint64_t sp_need  = SCAR_ALIGN64_U64(numel64 * (uint64_t)sizeof(ScarSpikeCandidate))
                      + SCAR_ALIGN64_U64(((uint64_t)rows + 1ULL) * (uint64_t)sizeof(uint32_t));
    need += (fit_need > sp_need) ? fit_need : sp_need;
    need += 65536ULL;
#if SIZE_MAX < UINT64_MAX
    if (need > (uint64_t)SIZE_MAX) return 0u;
#endif
    return (size_t)need;
}

static int scar_cmp_spike_row_col(const void* a, const void* b) {
    const ScarSpikeCandidate* sa = (const ScarSpikeCandidate*)a;
    const ScarSpikeCandidate* sb = (const ScarSpikeCandidate*)b;
    if (sa->row_idx != sb->row_idx) return (sa->row_idx < sb->row_idx) ? -1 : 1;
    if (sa->col_idx != sb->col_idx) return (sa->col_idx < sb->col_idx) ? -1 : 1;
    return 0;
}

static void scar_minheap_sift_down(ScarSpikeCandidate* h, uint32_t n, uint32_t i) {
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        uint32_t r = l + 1u;
        uint32_t sm = i;
        if (l < n && h[l].abs_err < h[sm].abs_err) sm = l;
        if (r < n && h[r].abs_err < h[sm].abs_err) sm = r;
        if (sm == i) break;
        ScarSpikeCandidate tmp = h[i];
        h[i] = h[sm];
        h[sm] = tmp;
        i = sm;
    }
}

typedef struct {
    const float*        x_res_eq;
    uint32_t            cols;
    uint32_t            blocks_per_row;
    uint32_t            codec_mode;
    int                 biorthogonal;
    int                 use_block_mean;
    const ScarD4LutSoA* d4_soa;
    const uint8_t*      block_is_g0;
    const uint64_t*     block_zmask;
    const uint64_t*     block_nan;
    uint8_t*            codes_out;
    float*              scales_out;
    uint16_t*           block_means_out;
    float*              rec_res_eq_out;
} ScarQuantRowCtx;

static void scar_quantize_row_worker(size_t r_sz, size_t total_rows, void* user_ctx) {
    (void)total_rows;
    ScarQuantRowCtx* ctx = (ScarQuantRowCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t bpr = ctx->blocks_per_row;
    uint32_t code_stride = scar_core_sci2d_code_stride(ctx->codec_mode);
    const float* row_in = ctx->x_res_eq + (size_t)r * (size_t)ctx->cols;
    float* row_rec = ctx->rec_res_eq_out + (size_t)r * (size_t)ctx->cols;

    for (uint32_t cb = 0u; cb < bpr; ++cb) {
        uint32_t blk = r * bpr + cb;
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= ctx->cols) ? 64u : (ctx->cols - c0);
        uint8_t* dst_c = ctx->codes_out + (size_t)blk * (size_t)code_stride;
        if (ctx->block_is_g0[blk]) {
            /* C4/BUG-01 fix: Exclusive negative sentinel (-1.0f) marks pure Gate G0 blocks! */
            ctx->scales_out[blk] = SCAR_SCI2D_G0_SCALE_SENTINEL;
            if (ctx->block_means_out != NULL) ctx->block_means_out[blk] = 0u;
            memset(dst_c, 0, code_stride);
            memset(row_rec + c0, 0, (size_t)valid * sizeof(float));
            continue;
        }
        float blk_in[64];
        float blk_out[64];
        uint64_t skip = ((ctx->block_zmask != NULL) ? ctx->block_zmask[blk] : 0ULL) |
                        ((ctx->block_nan != NULL) ? ctx->block_nan[blk] : 0ULL);
        (void)scar_sci2d_prep_block64_f32(
            row_in + c0, valid, skip, ctx->use_block_mean,
            (ctx->block_means_out != NULL) ? &ctx->block_means_out[blk] : NULL,
            NULL, blk_in
        );
        scar_quantize_one_block64(blk_in, ctx->codec_mode, ctx->biorthogonal,
                                  ctx->d4_soa,
                                  dst_c, &ctx->scales_out[blk], blk_out);
        memcpy(row_rec + c0, blk_out, (size_t)valid * sizeof(float));
    }
}

typedef struct {
    const float*   x_work;
    float*         x_eq;
    const double*  row_amax_raw;
    const double*  col_amax_raw;
    const float*   row_m_q;
    const int16_t* row_exp2;
    const float*   col_m_q;
    const int16_t* col_exp2;
    uint32_t       cols;
} ScarSci2DEqRowCtx;

static void scar_sci2d_eq_row_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DEqRowCtx* ctx = (ScarSci2DEqRowCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t cols = ctx->cols;
    const float* wrow = ctx->x_work + (size_t)r * (size_t)cols;
    float* erow = ctx->x_eq + (size_t)r * (size_t)cols;
    if (!(ctx->row_amax_raw[r] > 0.0)) {
        memset(erow, 0, (size_t)cols * sizeof(float));
        return;
    }
    int re = (int)ctx->row_exp2[r];
    double rmq_d = (double)ctx->row_m_q[r];
    for (uint32_t c = 0u; c < cols; ++c) {
        if (!(ctx->col_amax_raw[c] > 0.0)) {
            erow[c] = 0.0f;
        } else {
            int tot_e = re + (int)ctx->col_exp2[c];
            double eq_d = scar_scale_pow2_f64((double)wrow[c], -tot_e) / (rmq_d * (double)ctx->col_m_q[c]);
            erow[c] = scar_clamp_f64_to_f32(eq_d);
        }
    }
}

typedef struct {
    const float*   x_eq;
    float*         x_fit;
    const uint8_t* ta_buf;
    const uint8_t* tb_buf;
    const float*   gamma_ranks;
    uint32_t       rows;
    uint32_t       cols;
    uint32_t       eff_rank;
    int            use_i4_scar;
} ScarSci2DPass2ResCtx;

static void scar_eval_2d_int4_scar_slice_f32(
    const uint8_t* ta_slab,
    const uint8_t* tb_slab,
    const uint8_t* gamma_ranks,
    uint32_t row_idx,
    uint32_t c0,
    uint32_t valid,
    uint32_t rows,
    uint32_t cols,
    uint32_t scar_rank,
    float* out_slice
);

static void scar_sci2d_pass2_res_row_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DPass2ResCtx* ctx = (ScarSci2DPass2ResCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t cols = ctx->cols;
    const float* erow = ctx->x_eq + (size_t)r * (size_t)cols;
    float* rrow = ctx->x_fit + (size_t)r * (size_t)cols;
    if (!ctx->use_i4_scar) {
        scar_eval_2d_ternary_scar_slice_ranks_f32(
            ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks, r, 0u, cols, cols, ctx->eff_rank, rrow
        );
    } else {
        for (uint32_t c0 = 0u; c0 < cols; c0 += 64u) {
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            scar_eval_2d_int4_scar_slice_f32(
                ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks,
                r, c0, valid, ctx->rows, cols, ctx->eff_rank, rrow + c0
            );
        }
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        rrow[c] = scar_clamp_f64_to_f32((double)erow[c] - (double)rrow[c]);
    }
}

typedef struct {
    const float*    x_rec_res;
    const uint8_t*  ta_buf;
    const uint8_t*  tb_buf;
    const float*    gamma_ranks;
    const float*    row_m_q;
    const int16_t*  row_exp2;
    const float*    col_m_q;
    const int16_t*  col_exp2;
    const uint8_t*  block_is_g0;
    const uint64_t* block_zmask_tmp;
    const uint64_t* block_nzero_tmp;
    const uint64_t* block_nan_tmp;
    const uint16_t* block_means_f16; /* Non-NULL when use_block_mean != 0 (0-ULP FP64 parity with decoders) */
    uint8_t*        rec_bits_out_bytes; /* Reuses dead x_work slab (alignment-safe 4B stores) */
    uint32_t        cols;
    uint32_t        bpr;
    uint32_t        eff_rank;
} ScarSci2DRecBitsRowCtx;

static void scar_sci2d_rec_bits_row_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DRecBitsRowCtx* ctx = (ScarSci2DRecBitsRowCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t cols = ctx->cols;
    uint32_t bpr = ctx->bpr;
    const float* lrow = ctx->x_rec_res + (size_t)r * (size_t)cols;
    uint8_t* out_row_b = ctx->rec_bits_out_bytes + (size_t)r * (size_t)cols * sizeof(uint32_t);
    float rmq = ctx->row_m_q[r];
    int16_t re = ctx->row_exp2[r];
    float scar_blk[64];
    for (uint32_t cb = 0u; cb < bpr; ++cb) {
        uint32_t blk = r * bpr + cb;
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
        uint64_t zm  = ctx->block_zmask_tmp[blk];
        uint64_t nzm = ctx->block_nzero_tmp[blk];
        uint64_t nm  = ctx->block_nan_tmp[blk];
        double mu_d  = (ctx->block_means_f16 != NULL && !ctx->block_is_g0[blk])
                           ? (double)scar_f16_bits_to_f32(ctx->block_means_f16[blk])
                           : 0.0;
        if (ctx->eff_rank > 0u && !ctx->block_is_g0[blk]) {
            scar_eval_2d_ternary_scar_slice_ranks_f32(
                ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks,
                r, c0, valid, cols, ctx->eff_rank, scar_blk
            );
        } else {
            memset(scar_blk, 0, (size_t)valid * sizeof(float));
        }
        for (uint32_t j = 0u; j < valid; ++j) {
            uint32_t c = c0 + j;
            uint32_t rec_bits = 0u;
            if (((nm >> j) & 1ULL) != 0ULL) {
                rec_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (ctx->block_is_g0[blk] || (((zm >> j) & 1ULL) != 0ULL)) {
                rec_bits = (((nzm >> j) & 1ULL) != 0ULL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
            } else {
                float rec_v = scar_unscale_bilateral_2e_f64(
                    ((double)scar_blk[j] + mu_d) + (double)lrow[c], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                );
                rec_bits = scar_f32_to_bits(rec_v);
            }
            scar_st_u32(out_row_b + (size_t)c * sizeof(uint32_t), rec_bits);
        }
    }
}

typedef struct {
    const float*              src;
    const float*              x_eq;
    const float*              x_fit;
    const float*              x_rec_res;
    const uint8_t*            ta_buf;
    uint8_t*                  tb_buf;
    const float*              gamma_ranks;
    const float*              row_m_q;
    const int16_t*            row_exp2;
    const float*              col_m_q;
    const int16_t*            col_exp2;
    const uint8_t*            block_is_g0;
    const uint64_t*           block_zmask_tmp;
    const uint64_t*           block_nan_tmp;
    const ScarSpikeCandidate* cands_sorted;
    const uint32_t*           row_sp_offs;
    uint8_t*                  codes_out;
    float*                    scales_out;
    uint16_t*                 block_means_out;
    const ScarD4LutSoA*       d4_soa;
    uint32_t                  cols;
    uint32_t                  bpr;
    uint32_t                  eff_rank;
    uint32_t                  eff_tb_row_bytes;
    uint32_t                  codec_mode;
    int                       biorthogonal;
    int                       use_block_mean;
} ScarSci2DPostSpikeRefineCtx;

static inline uint64_t scar_sci2d_next_blk_sp_mask(
    const ScarSpikeCandidate* cands_sorted,
    uint32_t* sp_cur_io,
    uint32_t sp_end,
    uint32_t cb
) {
    uint32_t sp_cur = *sp_cur_io;
    uint32_t c0 = cb << 6;
    uint64_t sp_mask = 0ULL;
    while (sp_cur < sp_end && (cands_sorted[sp_cur].col_idx >> 6) == cb) {
        sp_mask |= (1ULL << (cands_sorted[sp_cur].col_idx - c0));
        ++sp_cur;
    }
    *sp_cur_io = sp_cur;
    return sp_mask;
}

static inline uint32_t scar_sci2d_prep_masked_blk64(
    const float* srow,
    const float* val_row,
    uint32_t c0,
    uint32_t valid,
    uint64_t skip_mask,
    int use_block_mean,
    uint16_t* out_mean_f16_opt,
    float* out_mu_q_opt,
    float blk_in[64]
) {
    /* Also exclude non-finite original lanes from block mean estimation (Law-7 sNaN-safe) */
    uint64_t eff_skip = skip_mask;
    for (uint32_t j = 0u; j < valid; ++j) {
        if (((eff_skip >> j) & 1ULL) == 0ULL &&
            (scar_ld_u32(&srow[c0 + j]) & 0x7F800000u) == 0x7F800000u) {
            eff_skip |= (1ULL << j);
        }
    }
    return scar_sci2d_prep_block64_f32(
        val_row + c0, valid, eff_skip, use_block_mean, out_mean_f16_opt, out_mu_q_opt, blk_in
    );
}

/* Unified post-spike lossy Top-K refinement worker (1T == MT bit-exact, zero ABI/format change):
 * 1) Per-row monotonic zero-scar guard evaluated strictly on NON-SPIKED pixels.
 * 2) Per-block spike-masked 1x64 re-quantization masking spiked lanes (overwritten at decode time)
 *    to the non-spiked block mean (updating block_means_f16 when active). Both enforce L2 + L_inf monotonicity. */
static void scar_sci2d_post_spike_refine_row_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DPostSpikeRefineCtx* ctx = (ScarSci2DPostSpikeRefineCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t cols = ctx->cols;
    uint32_t bpr  = ctx->bpr;
    size_t code_stride = (size_t)scar_core_sci2d_code_stride(ctx->codec_mode);
    const float* srow   = ctx->src + (size_t)r * (size_t)cols;
    const float* eq_row = ctx->x_eq + (size_t)r * (size_t)cols;
    const float* frow   = ctx->x_fit + (size_t)r * (size_t)cols;
    const float* rr_row = ctx->x_rec_res + (size_t)r * (size_t)cols;
    float rmq = ctx->row_m_q[r];
    int16_t re = ctx->row_exp2[r];
    uint32_t sp_beg = ctx->row_sp_offs[r];
    uint32_t sp_end = ctx->row_sp_offs[r + 1u];

    float scar_blk[64], blk_in[64], blk_out[64];
    uint8_t blk_c[16];

    /* Phase 1: Per-row zero-scar guard on non-spiked finite pixels (only if tb[r] is active) */
    int zeroed_row_scar = 0;
    if (ctx->eff_rank > 0u) {
        uint8_t* tb_row = ctx->tb_buf + (size_t)r * (size_t)ctx->eff_tb_row_bytes;
        int tb_has_nz = 0;
        for (uint32_t b = 0u; b < ctx->eff_tb_row_bytes; ++b) {
            if (tb_row[b] != 0u) { tb_has_nz = 1; break; }
        }
        if (tb_has_nz) {
            double se_orig = 0.0, se_after_s = 0.0, se_with_scar = 0.0, max_with_scar = 0.0;
            size_t valid_cnt = 0u;
            int finite_ok = 1;
            uint32_t sp_cur = sp_beg;
            for (uint32_t cb = 0u; cb < bpr && finite_ok; ++cb) {
                uint32_t blk = r * bpr + cb;
                uint32_t c0 = cb << 6;
                uint64_t sp_mask = scar_sci2d_next_blk_sp_mask(ctx->cands_sorted, &sp_cur, sp_end, cb);
                if (ctx->block_is_g0[blk]) continue;
                uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                uint64_t skip = sp_mask | ctx->block_zmask_tmp[blk] | ctx->block_nan_tmp[blk];
                double old_mu_d = (ctx->use_block_mean && ctx->block_means_out != NULL)
                                      ? (double)scar_f16_bits_to_f32(ctx->block_means_out[blk])
                                      : 0.0;
                scar_eval_2d_ternary_scar_slice_ranks_f32(
                    ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks,
                    r, c0, valid, cols, ctx->eff_rank, scar_blk
                );
                for (uint32_t j = 0u; j < valid; ++j) {
                    if (((skip >> j) & 1ULL) != 0ULL) continue;
                    uint32_t c = c0 + j;
                    uint32_t ob = scar_ld_u32(&srow[c]);
                    if ((ob & 0x7F800000u) == 0x7F800000u) continue;
                    double orig_v = (double)scar_bits_to_f32(ob);
                    float s_phys = scar_unscale_bilateral_2e_f64(
                        (double)scar_blk[j], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                    );
                    float rec_v = scar_unscale_bilateral_2e_f64(
                        ((double)scar_blk[j] + old_mu_d) + (double)rr_row[c], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                    );
                    if (!scar_isfinite_f32(s_phys) || !scar_isfinite_f32(rec_v)) { finite_ok = 0; break; }
                    double ds = orig_v - (double)s_phys;
                    double dr = fabs(orig_v - (double)rec_v);
                    se_orig      += orig_v * orig_v;
                    se_after_s   += ds * ds;
                    se_with_scar += dr * dr;
                    if (dr > max_with_scar) max_with_scar = dr;
                    ++valid_cnt;
                }
            }
            if (finite_ok && valid_cnt > 0u && se_with_scar > 0.0 && (ctx->use_block_mean || se_after_s > 0.80 * se_orig)) {
                double se_no_scar = 0.0, max_no_scar = 0.0;
                int ns_ok = 1;
                sp_cur = sp_beg;
                for (uint32_t cb = 0u; cb < bpr && ns_ok; ++cb) {
                    uint32_t blk = r * bpr + cb;
                    uint32_t c0 = cb << 6;
                    uint64_t sp_mask = scar_sci2d_next_blk_sp_mask(ctx->cands_sorted, &sp_cur, sp_end, cb);
                    if (ctx->block_is_g0[blk]) continue;
                    uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                    uint64_t skip = sp_mask | ctx->block_zmask_tmp[blk] | ctx->block_nan_tmp[blk];
                    float new_mu_q = 0.0f;
                    (void)scar_sci2d_prep_masked_blk64(
                        srow, eq_row, c0, valid, skip, ctx->use_block_mean, NULL, &new_mu_q, blk_in
                    );
                    float sc_v = 0.0f;
                    scar_quantize_one_block64(blk_in, ctx->codec_mode, ctx->biorthogonal, ctx->d4_soa, blk_c, &sc_v, blk_out);
                    if (!scar_isfinite_f32(sc_v) || sc_v < 0.0f) { ns_ok = 0; break; }
                    for (uint32_t j = 0u; j < valid; ++j) {
                        if (((skip >> j) & 1ULL) != 0ULL) continue;
                        uint32_t c = c0 + j;
                        uint32_t ob = scar_ld_u32(&srow[c]);
                        if ((ob & 0x7F800000u) == 0x7F800000u) continue;
                        double orig_v = (double)scar_bits_to_f32(ob);
                        float rec_v = scar_unscale_bilateral_2e_f64(
                            (double)new_mu_q + (double)blk_out[j], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                        );
                        if (!scar_isfinite_f32(rec_v)) { ns_ok = 0; break; }
                        double dr = fabs(orig_v - (double)rec_v);
                        se_no_scar += dr * dr;
                        if (dr > max_no_scar) max_no_scar = dr;
                    }
                }
                if (ns_ok && se_no_scar < se_with_scar && max_no_scar <= max_with_scar * 1.02) {
                    memset(tb_row, 0, (size_t)ctx->eff_tb_row_bytes);
                    sp_cur = sp_beg;
                    for (uint32_t cb = 0u; cb < bpr; ++cb) {
                        uint32_t blk = r * bpr + cb;
                        uint32_t c0 = cb << 6;
                        uint64_t sp_mask = scar_sci2d_next_blk_sp_mask(ctx->cands_sorted, &sp_cur, sp_end, cb);
                        if (ctx->block_is_g0[blk]) continue;
                        uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                        uint64_t skip = sp_mask | ctx->block_zmask_tmp[blk] | ctx->block_nan_tmp[blk];
                        uint16_t new_mu_h = 0u;
                        (void)scar_sci2d_prep_masked_blk64(
                            srow, eq_row, c0, valid, skip, ctx->use_block_mean, &new_mu_h, NULL, blk_in
                        );
                        if (ctx->use_block_mean && ctx->block_means_out != NULL) {
                            ctx->block_means_out[blk] = new_mu_h;
                        }
                        scar_quantize_one_block64(
                            blk_in, ctx->codec_mode, ctx->biorthogonal, ctx->d4_soa,
                            ctx->codes_out + (size_t)blk * code_stride,
                            &ctx->scales_out[blk],
                            blk_out
                        );
                    }
                    zeroed_row_scar = 1;
                }
            }
        }
    }

    /* Phase 2: Per-block spike-masked re-quantization on rows that retained their scar (or eff_rank == 0) */
    if (!zeroed_row_scar && sp_beg < sp_end) {
        uint32_t i = sp_beg;
        while (i < sp_end) {
            uint32_t cb = ctx->cands_sorted[i].col_idx >> 6;
            uint32_t c0 = cb << 6;
            uint64_t sp_mask = scar_sci2d_next_blk_sp_mask(ctx->cands_sorted, &i, sp_end, cb);

            uint32_t blk = r * bpr + cb;
            if (ctx->block_is_g0[blk]) continue;
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            uint64_t skip_all = sp_mask | ctx->block_zmask_tmp[blk] | ctx->block_nan_tmp[blk];

            uint16_t new_mu_h = 0u;
            float new_mu_q = 0.0f;
            if (scar_sci2d_prep_masked_blk64(
                    srow, frow, c0, valid, skip_all, ctx->use_block_mean, &new_mu_h, &new_mu_q, blk_in) == 0u) {
                continue;
            }

            float new_sc = 0.0f;
            scar_quantize_one_block64(blk_in, ctx->codec_mode, ctx->biorthogonal, ctx->d4_soa, blk_c, &new_sc, blk_out);
            if (!scar_isfinite_f32(new_sc) || new_sc < 0.0f) continue;

            if (ctx->eff_rank > 0u) {
                scar_eval_2d_ternary_scar_slice_ranks_f32(
                    ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks,
                    r, c0, valid, cols, ctx->eff_rank, scar_blk
                );
            } else {
                memset(scar_blk, 0, (size_t)valid * sizeof(float));
            }
            double old_mu_d = (ctx->use_block_mean && ctx->block_means_out != NULL)
                                  ? (double)scar_f16_bits_to_f32(ctx->block_means_out[blk])
                                  : 0.0;

            double old_se = 0.0, new_se = 0.0, old_max = 0.0, new_max = 0.0;
            int ok = 1;
            for (uint32_t lane = 0u; lane < valid; ++lane) {
                if (((skip_all >> lane) & 1ULL) != 0ULL) continue;
                uint32_t c = c0 + lane;
                uint32_t ob = scar_ld_u32(&srow[c]);
                if ((ob & 0x7F800000u) == 0x7F800000u) continue;
                double orig_v = (double)scar_bits_to_f32(ob);
                float old_rec = scar_unscale_bilateral_2e_f64(
                    ((double)scar_blk[lane] + old_mu_d) + (double)rr_row[c], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                );
                float new_rec = scar_unscale_bilateral_2e_f64(
                    ((double)scar_blk[lane] + (double)new_mu_q) + (double)blk_out[lane], rmq, re, ctx->col_m_q[c], ctx->col_exp2[c]
                );
                if (!scar_isfinite_f32(old_rec) || !scar_isfinite_f32(new_rec)) { ok = 0; break; }
                double d_old = fabs(orig_v - (double)old_rec);
                double d_new = fabs(orig_v - (double)new_rec);
                old_se += d_old * d_old;
                new_se += d_new * d_new;
                if (d_old > old_max) old_max = d_old;
                if (d_new > new_max) new_max = d_new;
            }
            if (ok && new_se < old_se && new_max <= old_max * 1.02) {
                memcpy(ctx->codes_out + (size_t)blk * code_stride, blk_c, code_stride);
                ctx->scales_out[blk] = new_sc;
                if (ctx->use_block_mean && ctx->block_means_out != NULL) {
                    ctx->block_means_out[blk] = new_mu_h;
                }
            }
        }
    }
}

static size_t scar_write_raw_bypass_v6_2d(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    uint8_t* dst,
    size_t dst_cap
) {
    if (rows == 0u || cols == 0u || cols > UINT32_MAX - 63u) return 0u;
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    uint64_t padded64 = SCAR_ALIGN64_U64(cols);
    uint64_t nblk64 = (uint64_t)rows * (padded64 >> 6);
    if (numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float) ||
        nblk64 > (uint64_t)UINT32_MAX) return 0u;
    uint64_t raw_bytes64 = numel64 * (uint64_t)sizeof(float);
    uint64_t total64 = 128ULL + SCAR_ALIGN64_U64(raw_bytes64);
    if (total64 > (uint64_t)UINT32_MAX) return 0u;
    size_t raw_bytes = (size_t)raw_bytes64;
    size_t total = (size_t)total64;
    if (dst == NULL || dst_cap < total) return 0u;

    memset(dst, 0, total);
    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version = 6u;
    hdr.codec_mode = codec_mode;
    hdr.num_blocks = (uint32_t)nblk64;
    hdr.orig_numel = (uint32_t)numel64;
    hdr.flags = SCAR_V6_FLAG_2D_SCAR | SCAR_V6_FLAG_HAS_EXP2E;
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset = 128u;

    ScarV6Scar2DHeader h2;
    memset(&h2, 0, sizeof(h2));
    memcpy(h2.magic2d, "SC2DSCAR", 8u);
    h2.version2d = 2u;
    h2.rows = rows;
    h2.cols = cols;
    h2.reserved[0] = SCAR_SCI2D_SUBFLAG_RAW_BYPASS;
    h2.reserved[1] = (uint32_t)padded64;

    memcpy(dst + 64u, &h2, sizeof(h2));
    memcpy(dst + 128u, src, raw_bytes);
    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return total;
}

/* Local FP64 bilateral Ruiz axis loop delegating to canonical scar_sci2d_ruiz_equilibrate_elem_f64 */
static void scar_sci2d_ruiz_equilibrate_axis_f64(
    const double* amax_raw,
    uint32_t n,
    int use_deadband,
    uint16_t* out_m_f16,
    int16_t* out_exp2,
    float* out_m_q
) {
    if (amax_raw == NULL || out_m_f16 == NULL || out_exp2 == NULL || out_m_q == NULL) return;
    for (uint32_t i = 0u; i < n; ++i) {
        scar_sci2d_ruiz_equilibrate_elem_f64(
            amax_raw[i], use_deadband, &out_m_f16[i], &out_exp2[i], &out_m_q[i]
        );
    }
}

static int scar_sci2d_run_quantize_pass(
    const ScarSci2DEncBackendOps* gpu_ops_opt,
    const ScarQuantRowCtx* qctx,
    uint32_t rows,
    const float (*adapt_d4_opt)[4]
) {
    if (gpu_ops_opt != NULL && gpu_ops_opt->quantize_padded_2d != NULL) {
        return gpu_ops_opt->quantize_padded_2d(
            gpu_ops_opt->user_ctx, qctx->x_res_eq, rows, qctx->cols, qctx->blocks_per_row,
            qctx->codec_mode, qctx->biorthogonal, adapt_d4_opt,
            qctx->block_is_g0, qctx->block_zmask, qctx->block_nan, qctx->use_block_mean,
            qctx->codes_out, qctx->scales_out, qctx->block_means_out, qctx->rec_res_eq_out
        );
    }
    scar_parallel_chunks_run(rows, 16u, scar_quantize_row_worker, (void*)qctx);
    return 0;
}

typedef struct {
    const float*    x_eq;
    const float*    x_rec_res;
    const uint16_t* block_means_f16;
    const uint8_t*  block_is_g0;
    float*          s_cur;
    const uint8_t*  ta_buf;
    const uint8_t*  tb_buf;
    const float*    gamma_ranks;
    double*         row_num;
    uint32_t        cols;
    uint32_t        bpr;
    uint32_t        ta_row_bytes;
    uint32_t        eff_tb_row_bytes;
    uint32_t        eff_rank;
    uint32_t        cur_k;
    double          delta_g;
} ScarSci2DGammaRefitCtx;

static void scar_sci2d_eval_scar_mat_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DGammaRefitCtx* ctx = (ScarSci2DGammaRefitCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    scar_eval_2d_ternary_scar_slice_ranks_f32(
        ctx->ta_buf, ctx->tb_buf, (const uint8_t*)ctx->gamma_ranks,
        r, 0u, ctx->cols, ctx->cols, ctx->eff_rank,
        ctx->s_cur + (size_t)r * (size_t)ctx->cols
    );
}

static void scar_sci2d_gamma_refit_row_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DGammaRefitCtx* ctx = (ScarSci2DGammaRefitCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    const uint8_t* tb_row = ctx->tb_buf + (size_t)r * (size_t)ctx->eff_tb_row_bytes;
    float bsign = scar_unpack_ternary_elem(tb_row, (size_t)ctx->cur_k);
    if (bsign == 0.0f) {
        ctx->row_num[r] = 0.0;
        return;
    }
    const uint8_t* ta_row = ctx->ta_buf + (size_t)ctx->cur_k * (size_t)ctx->ta_row_bytes;
    const float* erow = ctx->x_eq + (size_t)r * (size_t)ctx->cols;
    const float* lrow = ctx->x_rec_res + (size_t)r * (size_t)ctx->cols;
    const float* srow = ctx->s_cur + (size_t)r * (size_t)ctx->cols;
    double gk = (double)ctx->gamma_ranks[ctx->cur_k];
    double acc = 0.0;
    for (uint32_t c = 0u; c < ctx->cols; ++c) {
        float asign = scar_unpack_ternary_elem(ta_row, (size_t)c);
        if (asign == 0.0f) continue;
        uint32_t blk = r * ctx->bpr + (c >> 6);
        double mu_d = (ctx->block_means_f16 != NULL && !ctx->block_is_g0[blk])
                          ? (double)scar_f16_bits_to_f32(ctx->block_means_f16[blk])
                          : 0.0;
        double prod_sign = (double)bsign * (double)asign;
        double cur_k = gk * prod_sign;
        double target_k = ((double)erow[c] - (mu_d + (double)lrow[c])) - ((double)srow[c] - cur_k);
        acc += prod_sign * target_k;
    }
    ctx->row_num[r] = acc;
}

static void scar_sci2d_gamma_update_scur_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSci2DGammaRefitCtx* ctx = (ScarSci2DGammaRefitCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    const uint8_t* tb_row = ctx->tb_buf + (size_t)r * (size_t)ctx->eff_tb_row_bytes;
    float bsign = scar_unpack_ternary_elem(tb_row, (size_t)ctx->cur_k);
    if (bsign == 0.0f) return;
    const uint8_t* ta_row = ctx->ta_buf + (size_t)ctx->cur_k * (size_t)ctx->ta_row_bytes;
    float* srow = ctx->s_cur + (size_t)r * (size_t)ctx->cols;
    double step_b = ctx->delta_g * (double)bsign;
    for (uint32_t c = 0u; c < ctx->cols; ++c) {
        float asign = scar_unpack_ternary_elem(ta_row, (size_t)c);
        if (asign != 0.0f) {
            srow[c] = scar_clamp_f64_to_f32((double)srow[c] + step_b * (double)asign);
        }
    }
}

size_t scar_sci2d_encode_with_backend(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const void* cfg_in_sci2d,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap,
    const ScarSci2DEncBackendOps* gpu_ops_opt
) {
    const ScarSci2DConfig* cfg_in = (const ScarSci2DConfig*)cfg_in_sci2d;
    ScarSci2DConfig cfg;
    uint32_t padded_cols = 0u, bpr = 0u, num_blocks = 0u;
    if (dst == NULL ||
        scar_sci2d_validate_encode_args(
            src, rows, cols, cfg_in, dst, dst_cap, &cfg, &padded_cols, &bpr, &num_blocks) != 0) {
        return 0u;
    }
    scar_sci_ensure_luts();
    size_t numel = (size_t)rows * (size_t)cols;

    if (numel <= 32u) {
        return scar_write_raw_bypass_v6_2d(src, rows, cols, cfg.codec_mode, dst, dst_cap);
    }

    ScarScratchArena local_arena;
    ScarScratchArena* arena = arena_opt;
    size_t saved_mark = 0u;
    int owns_local = 0;
    size_t need_scratch = scar_sci2d_scratch_bytes(rows, cols, cfg.max_scar_rank);
    if (need_scratch == 0u) return 0u;
    if (!scar_arena_has_room(arena, need_scratch)) {
        if (scar_arena_init_heap(&local_arena, need_scratch) != 0) return 0u;
        arena = &local_arena;
        owns_local = 1;
    } else {
        saved_mark = scar_arena_mark(arena);
    }

    size_t encoded_len = 0u;
    float* x_work     = (float*)scar_arena_alloc64(arena, numel * sizeof(float));
    float* x_eq       = (float*)scar_arena_alloc64(arena, numel * sizeof(float));
    float* x_fit      = (float*)scar_arena_alloc64(arena, numel * sizeof(float));
    float* x_rec_res  = (float*)scar_arena_alloc64(arena, numel * sizeof(float));
    uint16_t* row_m_f16    = (uint16_t*)scar_arena_alloc64(arena, (size_t)rows * sizeof(uint16_t));
    int16_t*  row_exp2     = (int16_t*)scar_arena_alloc64(arena, (size_t)rows * sizeof(int16_t));
    float*    row_m_q      = (float*)scar_arena_alloc64(arena, (size_t)rows * sizeof(float));
    double*   row_amax_raw = (double*)scar_arena_alloc64(arena, (size_t)rows * sizeof(double));
    uint16_t* col_m_f16    = (uint16_t*)scar_arena_alloc64(arena, (size_t)cols * sizeof(uint16_t));
    int16_t*  col_exp2     = (int16_t*)scar_arena_alloc64(arena, (size_t)cols * sizeof(int16_t));
    float*    col_m_q      = (float*)scar_arena_alloc64(arena, (size_t)cols * sizeof(float));
    double*   col_amax_raw = (double*)scar_arena_alloc64(arena, (size_t)cols * sizeof(double));
    uint8_t*  block_is_g0 = (uint8_t*)scar_arena_alloc64(arena, (size_t)num_blocks);
    uint64_t* block_zmask_tmp = (uint64_t*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(uint64_t));
    uint64_t* block_nzero_tmp = (uint64_t*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(uint64_t));
    uint64_t* block_nan_tmp   = (uint64_t*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(uint64_t));
    uint32_t  code_stride = scar_core_sci2d_code_stride(cfg.codec_mode);
    uint8_t*  codes_buf   = (uint8_t*)scar_arena_alloc64(arena, (size_t)num_blocks * (size_t)code_stride);
    float*    scales_buf  = (float*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(float));
    uint16_t* block_means_buf = (uint16_t*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(uint16_t));

    uint32_t ta_row_bytes = scar_ternary_row_bytes(cols);
    uint32_t r_alloc = (cfg.max_scar_rank > 0u) ? cfg.max_scar_rank : 1u;
    uint32_t max_tb_row_bytes = scar_ternary_row_bytes(r_alloc);
    uint8_t* ta_buf = (uint8_t*)scar_arena_alloc64(arena, (size_t)r_alloc * (size_t)ta_row_bytes);
    uint8_t* tb_buf = (uint8_t*)scar_arena_alloc64(arena, (size_t)rows * (size_t)max_tb_row_bytes);
    float gamma_ranks[64];
    memset(gamma_ranks, 0, sizeof(gamma_ranks));

    if (!x_work || !x_eq || !x_fit || !x_rec_res || !row_m_f16 || !row_exp2 || !row_m_q || !row_amax_raw ||
        !col_m_f16 || !col_exp2 || !col_m_q || !col_amax_raw || !block_is_g0 || !block_zmask_tmp ||
        !block_nzero_tmp || !block_nan_tmp || !codes_buf || !scales_buf || !block_means_buf || !ta_buf || !tb_buf) {
        goto cleanup;
    }
    memset(block_means_buf, 0, (size_t)num_blocks * sizeof(uint16_t));

    uint32_t partial_z_blocks = 0u;
    uint32_t neg_zero_blocks = 0u;
    uint32_t nan_blocks = 0u;
    uint32_t eff_rank = 0u;
    float adapt_d4_lut[256][4];
    int has_adaptive_d4 = 0;
    int use_block_mean  = 0;

    int use_exact   = (cfg.exact_lossless != 0);
    int use_abs_tol = (!use_exact && cfg.abs_tolerance > 0.0);
    int use_rel_tol = (!use_exact && !use_abs_tol && cfg.max_rel_err > 0.0f);
    uint32_t spike_cap = (use_exact || use_abs_tol || use_rel_tol)
                             ? (uint32_t)numel
                             : (cfg.max_point_spikes < (uint32_t)numel ? cfg.max_point_spikes : (uint32_t)numel);
    uint8_t* rec_bits_bytes = (uint8_t*)(void*)x_work;
    int gpu_r0_done = 0;
    ScarD4LutSoA adapt_d4_soa;
    const ScarD4LutSoA* use_d4_soa = &g_sci_d4_soa;

    if (gpu_ops_opt != NULL && gpu_ops_opt->encode_r0_fast != NULL &&
        cfg.max_scar_rank == 0u && !cfg.use_adaptive_d4_lut) {
        if (gpu_ops_opt->encode_r0_fast(
                gpu_ops_opt->user_ctx, src, rows, cols, bpr,
                cfg.codec_mode, cfg.biorthogonal, cfg.preserve_exact_zeros,
                (spike_cap > 0u) ? 1 : 0,
                use_exact ? 0 : 1,
                block_is_g0, block_zmask_tmp, block_nzero_tmp, block_nan_tmp,
                row_m_f16, row_exp2, row_m_q, row_amax_raw,
                col_m_f16, col_exp2, col_m_q, col_amax_raw,
                codes_buf, scales_buf, block_means_buf,
                (spike_cap > 0u) ? rec_bits_bytes : NULL,
                &partial_z_blocks, &neg_zero_blocks, &nan_blocks, &use_block_mean) != 0) {
            goto cleanup;
        }
        gpu_r0_done = 1;
    }

    if (!gpu_r0_done) {
    /* Step 1: Classify Gate G0, Partial-Zero (Quebra 1), -0.0f (Quebra 5) & IEEE-754 NaN Bitplane */
    double global_nz_sum = 0.0;
    size_t global_nz_cnt = 0u;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = src + (size_t)r * (size_t)cols;
        float* wrow = x_work + (size_t)r * (size_t)cols;
        for (uint32_t cb = 0u; cb < bpr; ++cb) {
            uint32_t blk = r * bpr + cb;
            uint32_t c0 = cb << 6;
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            uint64_t zm = 0ULL;
            uint64_t nzm = 0ULL;
            uint64_t nm = 0ULL;
            uint32_t nz_cnt = 0u;
            for (uint32_t j = 0u; j < valid; ++j) {
                /* Read raw 32-bit pattern via memcpy to avoid FPU sNaN quieting (Law 7) */
                uint32_t bits = scar_ld_u32(&srow[c0 + j]);
                uint32_t abs_bits = bits & 0x7FFFFFFFu;
                if (bits == 0x00000000u) {
                    zm |= (1ULL << j);
                    wrow[c0 + j] = 0.0f;
                } else if (bits == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                    zm |= (1ULL << j);
                    nzm |= (1ULL << j);
                    wrow[c0 + j] = 0.0f;
                } else if (abs_bits > 0x7F800000u) {
                    /* IEEE-754 NaN (qNaN/sNaN, any sign/payload; excludes +/-Inf) */
                    nm |= (1ULL << j);
                    wrow[c0 + j] = 0.0f;
                } else if (abs_bits == 0x7F800000u) {
                    /* +/-Inf: excluded from nan_mask, preserved via exact CSR spike */
                    wrow[c0 + j] = 0.0f;
                } else {
                    float v = scar_bits_to_f32(bits);
                    wrow[c0 + j] = v;
                    ++nz_cnt;
                    global_nz_sum += (double)v;
                    ++global_nz_cnt;
                }
            }
            block_nan_tmp[blk] = nm;
            if (nm != 0ULL) ++nan_blocks;
            if (nz_cnt == 0u) {
                block_is_g0[blk] = 1u;
                block_zmask_tmp[blk] = 0ULL;
                block_nzero_tmp[blk] = nzm;
                if (nzm != 0ULL) ++neg_zero_blocks;
            } else {
                block_is_g0[blk] = 0u;
                if (zm != 0ULL && cfg.preserve_exact_zeros != 0) {
                    block_zmask_tmp[blk] = zm;
                    ++partial_z_blocks;
                    block_nzero_tmp[blk] = nzm;
                    if (nzm != 0ULL) ++neg_zero_blocks;
                } else {
                    block_zmask_tmp[blk] = 0ULL;
                    block_nzero_tmp[blk] = 0ULL; /* BUG-01 fix: only record nzero when zmask/G0 active */
                }
            }
        }
    }

    /* Coastal Option B + NaN-border FP64 local median infill on non-G0 masked blocks */
    if (partial_z_blocks > 0u || nan_blocks > 0u) {
        double global_fill = (global_nz_cnt > 0u) ? (global_nz_sum / (double)global_nz_cnt) : 0.0;
        if (!scar_isfinite_f64(global_fill)) global_fill = 0.0;
        double local_vals[64];
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)cols;
            float* wrow = x_work + (size_t)r * (size_t)cols;
            for (uint32_t cb = 0u; cb < bpr; ++cb) {
                uint32_t blk = r * bpr + cb;
                if (block_is_g0[blk]) continue;
                uint64_t mask = block_zmask_tmp[blk] | block_nan_tmp[blk];
                if (mask == 0ULL) continue;
                uint32_t c0 = cb << 6;
                uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                size_t lcnt = 0u;
                for (uint32_t j = 0u; j < valid; ++j) {
                    if (((mask >> j) & 1ULL) == 0ULL &&
                        (scar_ld_u32(&srow[c0 + j]) & 0x7FFFFFFFu) < 0x7F800000u) {
                        local_vals[lcnt++] = (double)wrow[c0 + j];
                    }
                }
                double fill_val = global_fill;
                if (lcnt > 0u) {
                    qsort(local_vals, lcnt, sizeof(double), scar_cmp_f64_asc);
                    fill_val = scar_median_sorted_f64(local_vals, lcnt);
                }
                float fill_f = scar_clamp_f64_to_f32(fill_val);
                for (uint32_t j = 0u; j < valid; ++j) {
                    if (((mask >> j) & 1ULL) != 0ULL) wrow[c0 + j] = fill_f;
                }
            }
        }
    }

    /* Step 2: FP64 Adaptive-Axis Bilateral Ruiz 2^E + FP16 Equilibration (NAT-02 / CHG-01) */
    memset(row_amax_raw, 0, (size_t)rows * sizeof(double));
    memset(col_amax_raw, 0, (size_t)cols * sizeof(double));
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* wrow = x_work + (size_t)r * (size_t)cols;
        double ra = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            double a = (double)fabsf(wrow[c]);
            if (a > ra) ra = a;
            if (a > col_amax_raw[c]) col_amax_raw[c] = a;
        }
        row_amax_raw[r] = ra;
    }
    double row_max_a = 0.0, row_min_nz = DBL_MAX;
    for (uint32_t r = 0u; r < rows; ++r) {
        double a = row_amax_raw[r];
        if (a > row_max_a) row_max_a = a;
        if (a > 0.0 && a < row_min_nz) row_min_nz = a;
    }
    double col_max_a = 0.0, col_min_nz = DBL_MAX;
    for (uint32_t c = 0u; c < cols; ++c) {
        double a = col_amax_raw[c];
        if (a > col_max_a) col_max_a = a;
        if (a > 0.0 && a < col_min_nz) col_min_nz = a;
    }
    /* Row-strip SC2DSCAR v2 blocks stay Row-first FP64 for all normal/astrophysical fields;
     * extreme >35-decade column-dominated fields switch column-first; both passes use FP64
     * bilateral 2^E + FP16 (exp2 in [-300, +130]) with zero float32 2^-149 bottleneck (ADV-02). */
    if (scar_sci2d_ruiz_choose_col_first_f64(row_max_a, row_min_nz, col_max_a, col_min_nz)) {
        /* Pass 1 on columns, Pass 2 on rows in FP64 with exact [0.25, 4.0] identity deadband */
        scar_sci2d_ruiz_equilibrate_axis_f64(col_amax_raw, cols, 0, col_m_f16, col_exp2, col_m_q);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* wrow = x_work + (size_t)r * (size_t)cols;
            double ramax_eq = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (!(col_amax_raw[c] > 0.0)) continue;
                double a_eq = scar_scale_pow2_f64((double)fabsf(wrow[c]), -(int)col_exp2[c]) / (double)col_m_q[c];
                if (a_eq > ramax_eq) ramax_eq = a_eq;
            }
            scar_sci2d_ruiz_equilibrate_axis_f64(&ramax_eq, 1u, 1, &row_m_f16[r], &row_exp2[r], &row_m_q[r]);
        }
    } else {
        /* Pass 1 on rows, Pass 2 on columns in FP64 (zero intermediate float32 underflow!) */
        scar_sci2d_ruiz_equilibrate_axis_f64(row_amax_raw, rows, 0, row_m_f16, row_exp2, row_m_q);
        for (uint32_t c = 0u; c < cols; ++c) {
            double camax_eq = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (!(row_amax_raw[r] > 0.0)) continue;
                double a_eq = scar_scale_pow2_f64((double)fabsf(x_work[(size_t)r * (size_t)cols + c]), -(int)row_exp2[r]) / (double)row_m_q[r];
                if (a_eq > camax_eq) camax_eq = a_eq;
            }
            scar_sci2d_ruiz_equilibrate_axis_f64(&camax_eq, 1u, 0, &col_m_f16[c], &col_exp2[c], &col_m_q[c]);
        }
    }

    ScarSci2DEqRowCtx eq_ctx;
    eq_ctx.x_work       = x_work;
    eq_ctx.x_eq         = x_eq;
    eq_ctx.row_amax_raw = row_amax_raw;
    eq_ctx.col_amax_raw = col_amax_raw;
    eq_ctx.row_m_q      = row_m_q;
    eq_ctx.row_exp2     = row_exp2;
    eq_ctx.col_m_q      = col_m_q;
    eq_ctx.col_exp2     = col_exp2;
    eq_ctx.cols         = cols;
    scar_parallel_chunks_run((size_t)rows, (numel >= 16384u && rows >= 32u) ? 32u : SIZE_MAX,
                             scar_sci2d_eq_row_worker, &eq_ctx);

    /* Step 3: MAD Shock Pre-Masking + Shared 2-Sweep ALS/ICM Per-Rank Ternary Scar Fit (NAT-01 / DRY-01) */
    memcpy(x_fit, x_eq, numel * sizeof(float));
    if (cfg.mad_shock_sigma > 0.0f && cfg.max_scar_rank > 0u) {
        float mad = scar_estimate_mad_f32(x_eq, numel);
        float clip_thr = cfg.mad_shock_sigma * mad;
        if (clip_thr > 1e-4f) {
            for (size_t i = 0u; i < numel; ++i) {
                float v = x_fit[i];
                if (v > clip_thr) x_fit[i] = clip_thr;
                else if (v < -clip_thr) x_fit[i] = -clip_thr;
            }
        }
    }

    if (cfg.max_scar_rank > 0u) {
        if (scar_extract_2d_deflated_ternary_ranks_f32(
                x_fit, x_eq, NULL, rows, cols, cfg.max_scar_rank,
                ta_buf, tb_buf, gamma_ranks, &eff_rank, x_rec_res, arena) != 0) {
            goto cleanup;
        }
        memcpy(x_fit, x_rec_res, numel * sizeof(float));
    } else {
        memcpy(x_fit, x_eq, numel * sizeof(float));
    }

    /* Step 3b: Scale-invariant Q8 auto-gate for per-block FP16 DC mean (eliminates FWHT-64 DC banding) */
    if (!use_exact) {
        uint64_t dc_q8_sum = 0ULL;
        uint64_t act_blks  = 0ULL;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* frow = x_fit + (size_t)r * (size_t)cols;
            for (uint32_t cb = 0u; cb < bpr; ++cb) {
                uint32_t blk = r * bpr + cb;
                if (block_is_g0[blk]) continue;
                uint32_t c0 = cb << 6;
                uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                uint64_t skip = block_zmask_tmp[blk] | block_nan_tmp[blk];
                double sum = 0.0, tot_e = 0.0;
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < valid; ++j) {
                    if (((skip >> j) & 1ULL) != 0ULL) continue;
                    double v = (double)frow[c0 + j];
                    if (scar_isfinite_f64(v)) {
                        sum += v;
                        tot_e += v * v;
                        ++cnt;
                    }
                }
                if (cnt == 0u) continue;
                ++act_blks;
                uint16_t mu_h = scar_sci2d_quant_mean_f16(sum / (double)cnt, NULL);
                uint32_t q8 = 0u;
                (void)scar_sci2d_blkmean_eval_dc_f64(sum, tot_e, cnt, mu_h, &q8);
                dc_q8_sum += (uint64_t)q8;
            }
        }
        if (scar_core_sci2d_blkmean_q8_gate_passes_u64(dc_q8_sum, act_blks)) {
            use_block_mean = 1;
        }
    }

    /* Step 4: Row-Aligned Block-64 Lattice Quantization + Pass-2 Biorthogonal */
    if (cfg.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4 && cfg.use_adaptive_d4_lut) {
        memcpy(adapt_d4_lut, g_sci_d4_lut, sizeof(adapt_d4_lut));
        float sum_c[256][4];
        float w_c[256];
        uint64_t blk_step = (num_blocks > 512u) ? ((uint64_t)num_blocks / 512ULL) : 1ULL;
        for (int it = 0; it < 2; ++it) {
            scar_pack_d4_lut_soa((const float (*)[4])adapt_d4_lut, NULL, &adapt_d4_soa);
            memset(sum_c, 0, sizeof(sum_c));
            memset(w_c, 0, sizeof(w_c));
            for (uint64_t blk64 = 0ULL; blk64 < (uint64_t)num_blocks; blk64 += blk_step) {
                uint32_t blk = (uint32_t)blk64;
                if (block_is_g0[blk]) continue;
                uint32_t r = blk / bpr;
                uint32_t cb = blk % bpr;
                uint32_t c0 = cb << 6;
                uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                float z[64];
                uint64_t skip = block_zmask_tmp[blk] | block_nan_tmp[blk];
                (void)scar_sci2d_prep_block64_f32(
                    x_fit + (size_t)r * (size_t)cols + c0, valid, skip, use_block_mean, NULL, NULL, z
                );
                scar_simd_fwht64_batch_f32(z, 1u, g_sci_signs64);
                double zn2 = 0.0;
                for (int i = 0; i < 64; ++i) zn2 += (double)z[i] * (double)z[i];
                float sc = (float)(sqrt(zn2 * (1.0 / 64.0)) * (double)SCAR_QUANT_D4_RMS_GAIN_F32);
                if (!(sc > SCAR_UNIT_NORM_EPS_F32) || !scar_isfinite_f32(sc)) continue;
                float inv_sc = 1.0f / sc;
                for (int t = 0; t < 16; ++t) {
                    float v4[4] = {z[t*4]*inv_sc, z[t*4+1]*inv_sc, z[t*4+2]*inv_sc, z[t*4+3]*inv_sc};
                    uint8_t idx = scar_encode_d4_vec4_soa(v4, &adapt_d4_soa);
                    if (idx > 0u) {
                        for (int j = 0; j < 4; ++j) sum_c[idx][j] += v4[j];
                        w_c[idx] += 1.0f;
                    }
                }
            }
            for (int i = 1; i < 256; ++i) {
                if (w_c[i] >= 2.0f) {
                    float inv_w = 1.0f / w_c[i];
                    for (int j = 0; j < 4; ++j) {
                        float nv = sum_c[i][j] * inv_w;
                        adapt_d4_lut[i][j] = scar_isfinite_f32(nv) ? nv : g_sci_d4_lut[i][j];
                    }
                }
            }
        }
        scar_pack_d4_lut_soa((const float (*)[4])adapt_d4_lut, NULL, &adapt_d4_soa);
        use_d4_soa = &adapt_d4_soa;
        has_adaptive_d4 = 1;
    }

    ScarQuantRowCtx qctx;
    qctx.x_res_eq = x_fit;
    qctx.cols = cols;
    qctx.blocks_per_row = bpr;
    qctx.codec_mode = cfg.codec_mode;
    qctx.biorthogonal = cfg.biorthogonal;
    qctx.use_block_mean = use_block_mean;
    qctx.d4_soa = use_d4_soa;
    qctx.block_is_g0 = block_is_g0;
    qctx.block_zmask = block_zmask_tmp;
    qctx.block_nan = block_nan_tmp;
    qctx.codes_out = codes_buf;
    qctx.scales_out = scales_buf;
    qctx.block_means_out = use_block_mean ? block_means_buf : NULL;
    qctx.rec_res_eq_out = x_rec_res;
    const float (*adapt_d4_opt)[4] = has_adaptive_d4 ? (const float (*)[4])adapt_d4_lut : NULL;
    if (scar_sci2d_run_quantize_pass(gpu_ops_opt, &qctx, rows, adapt_d4_opt) != 0) goto cleanup;

    if (cfg.biorthogonal && eff_rank > 0u) {
        uint32_t eff_tb_row_bytes = scar_ternary_row_bytes(eff_rank);
        size_t refit_mark = scar_arena_mark(arena);
        double* row_num_tmp = (double*)scar_arena_alloc64(arena, (size_t)rows * sizeof(double));
        if (row_num_tmp == NULL) goto cleanup;
        ScarSci2DGammaRefitCtx gr_ctx;
        gr_ctx.x_eq             = x_eq;
        gr_ctx.x_rec_res        = x_rec_res;
        gr_ctx.block_means_f16  = use_block_mean ? block_means_buf : NULL;
        gr_ctx.block_is_g0      = block_is_g0;
        gr_ctx.s_cur            = x_fit; /* Dead between Pass 1 quantize and Pass 2 residual */
        gr_ctx.ta_buf           = ta_buf;
        gr_ctx.tb_buf           = tb_buf;
        gr_ctx.gamma_ranks      = gamma_ranks;
        gr_ctx.row_num          = row_num_tmp;
        gr_ctx.cols             = cols;
        gr_ctx.bpr              = bpr;
        gr_ctx.ta_row_bytes     = ta_row_bytes;
        gr_ctx.eff_tb_row_bytes = eff_tb_row_bytes;
        gr_ctx.eff_rank         = eff_rank;
        gr_ctx.cur_k            = 0u;
        gr_ctx.delta_g          = 0.0;
        const size_t refit_chunk = (numel >= 16384u && rows >= 32u) ? 32u : SIZE_MAX;
        scar_parallel_chunks_run((size_t)rows, refit_chunk, scar_sci2d_eval_scar_mat_worker, &gr_ctx);
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            const uint8_t* ta_row = ta_buf + (size_t)k * (size_t)ta_row_bytes;
            double den_a = 0.0, den_b = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (scar_unpack_ternary_elem(ta_row, (size_t)c) != 0.0f) den_a += 1.0;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint8_t* tb_row = tb_buf + (size_t)r * (size_t)eff_tb_row_bytes;
                if (scar_unpack_ternary_elem(tb_row, (size_t)k) != 0.0f) den_b += 1.0;
            }
            double den = den_a * den_b;
            if (den > 0.0) {
                gr_ctx.cur_k = k;
                scar_parallel_chunks_run((size_t)rows, refit_chunk, scar_sci2d_gamma_refit_row_worker, &gr_ctx);
                double num = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) num += row_num_tmp[r];
                double ng_d = num / den;
                if (ng_d > 0.0 && scar_isfinite_f64(ng_d) && ng_d <= (double)FLT_MAX) {
                    float old_g = gamma_ranks[k];
                    float new_g = (float)ng_d;
                    gamma_ranks[k] = new_g;
                    if (new_g != old_g && k + 1u < eff_rank) {
                        gr_ctx.delta_g = (double)new_g - (double)old_g;
                        scar_parallel_chunks_run((size_t)rows, refit_chunk, scar_sci2d_gamma_update_scur_worker, &gr_ctx);
                    }
                }
            }
        }
        scar_arena_reset(arena, refit_mark);

        ScarSci2DPass2ResCtx p2_ctx;
        p2_ctx.x_eq        = x_eq;
        p2_ctx.x_fit       = x_fit;
        p2_ctx.ta_buf      = ta_buf;
        p2_ctx.tb_buf      = tb_buf;
        p2_ctx.gamma_ranks = gamma_ranks;
        p2_ctx.rows        = rows;
        p2_ctx.cols        = cols;
        p2_ctx.eff_rank    = eff_rank;
        p2_ctx.use_i4_scar = 0;
        scar_parallel_chunks_run((size_t)rows, refit_chunk, scar_sci2d_pass2_res_row_worker, &p2_ctx);
        if (scar_sci2d_run_quantize_pass(gpu_ops_opt, &qctx, rows, adapt_d4_opt) != 0) goto cleanup;
    }

    if (spike_cap > 0u) {
        ScarSci2DRecBitsRowCtx rec_ctx;
        rec_ctx.x_rec_res          = x_rec_res;
        rec_ctx.ta_buf             = ta_buf;
        rec_ctx.tb_buf             = tb_buf;
        rec_ctx.gamma_ranks        = gamma_ranks;
        rec_ctx.row_m_q            = row_m_q;
        rec_ctx.row_exp2           = row_exp2;
        rec_ctx.col_m_q            = col_m_q;
        rec_ctx.col_exp2           = col_exp2;
        rec_ctx.block_is_g0        = block_is_g0;
        rec_ctx.block_zmask_tmp    = block_zmask_tmp;
        rec_ctx.block_nzero_tmp    = block_nzero_tmp;
        rec_ctx.block_nan_tmp      = block_nan_tmp;
        rec_ctx.block_means_f16    = use_block_mean ? block_means_buf : NULL;
        rec_ctx.rec_bits_out_bytes = rec_bits_bytes;
        rec_ctx.cols               = cols;
        rec_ctx.bpr                = bpr;
        rec_ctx.eff_rank           = eff_rank;
        scar_parallel_chunks_run((size_t)rows, (numel >= 16384u && rows >= 32u) ? 32u : SIZE_MAX,
                                 scar_sci2d_rec_bits_row_worker, &rec_ctx);
    }
    } /* end !gpu_r0_done */

    /* Step 5: CSR Spike Selection (skipped cleanly when spike_cap == 0u!) */
    ScarSpikeCandidate* cands = NULL;
    uint32_t num_spikes = 0u;
    if (spike_cap > 0u) {
        cands = (ScarSpikeCandidate*)scar_arena_alloc64(arena, (size_t)spike_cap * sizeof(ScarSpikeCandidate));
        if (cands == NULL) goto cleanup;

    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = src + (size_t)r * (size_t)cols;
        const uint8_t* rb_row = rec_bits_bytes + (size_t)r * (size_t)cols * sizeof(uint32_t);
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t orig_bits = scar_ld_u32(&srow[c]);
            int orig_is_finite = ((orig_bits & 0x7F800000u) != 0x7F800000u);
            float orig_v = orig_is_finite ? scar_bits_to_f32(orig_bits) : 0.0f;
            uint32_t rec_bits = scar_ld_u32(rb_row + (size_t)c * sizeof(uint32_t));
            float rec_v = ((rec_bits & 0x7F800000u) != 0x7F800000u) ? scar_bits_to_f32(rec_bits) : 0.0f;
            int need_spike = 0;
            float err = 0.0f;
            if (use_exact) {
                if (orig_bits != rec_bits) {
                    need_spike = 1;
                    err = orig_is_finite ? (float)fabs((double)orig_v - (double)rec_v) : (float)INFINITY;
                }
            } else if (!orig_is_finite) {
                /* Canonical +qNaN (SCAR_IEEE_F32_QNAN_BITS) already matches rec_bits via POPCNT_NANMASK (0 spikes!);
                 * non-canonical NaN payloads (-qNaN/sNaN/custom) and +/-Inf emit exact CSR spikes. */
                if (orig_bits != rec_bits) {
                    need_spike = (use_abs_tol || use_rel_tol) ? 1 : ((spike_cap > 0u) ? 2 : 0);
                    err = (float)INFINITY;
                }
            } else {
                double d_err = fabs((double)orig_v - (double)rec_v);
                /* Clamp finite error to FLT_MAX so +INFINITY stays strictly exclusive to !orig_is_finite */
                err = scar_clamp_f64_to_f32(d_err);
                if (use_abs_tol) {
                    if ((orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS) ||
                        d_err > cfg.abs_tolerance) {
                        need_spike = 1;
                    }
                } else if (use_rel_tol) {
                    if (orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS) {
                        need_spike = 1;
                    } else {
                        double local_ref = scar_scale_pow2_f64((double)row_m_q[r] * (double)col_m_q[c], (int)row_exp2[r] + (int)col_exp2[c]);
                        double abs_orig = fabs((double)orig_v);
                        double axis_cap = (row_amax_raw[r] > 0.0 && col_amax_raw[c] > 0.0)
                            ? fmin(row_amax_raw[r], col_amax_raw[c])
                            : fmax(row_amax_raw[r], col_amax_raw[c]);
                        double elem_ref = scar_bilateral_rel_elem_ref_f64(
                            abs_orig, local_ref, axis_cap, (double)cfg.max_rel_err
                        );
                        if (d_err > (double)cfg.max_rel_err * elem_ref) need_spike = 1;
                    }
                } else if (spike_cap > 0u &&
                           (d_err > 0.0 || (orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS))) {
                    if (err == 0.0f) {
                        err = (float)SCAR_FLT_TRUE_MIN_F64; /* FLT_TRUE_MIN: lowest positive Top-K heap priority */
                    }
                    need_spike = 2;
                }
            }
            if (need_spike == 1) {
                if (num_spikes < spike_cap) {
                    cands[num_spikes].abs_err = err;
                    cands[num_spikes].row_idx = r;
                    cands[num_spikes].col_idx = c;
                    cands[num_spikes].exact_bits = orig_bits;
                    ++num_spikes;
                }
            } else if (need_spike == 2) {
                if (num_spikes < spike_cap) {
                    cands[num_spikes].abs_err = err;
                    cands[num_spikes].row_idx = r;
                    cands[num_spikes].col_idx = c;
                    cands[num_spikes].exact_bits = orig_bits;
                    ++num_spikes;
                    if (num_spikes == spike_cap) {
                        for (int hi = (int)(spike_cap >> 1) - 1; hi >= 0; --hi) {
                            scar_minheap_sift_down(cands, spike_cap, (uint32_t)hi);
                        }
                    }
                } else if (err > cands[0].abs_err) {
                    cands[0].abs_err = err;
                    cands[0].row_idx = r;
                    cands[0].col_idx = c;
                    cands[0].exact_bits = orig_bits;
                    scar_minheap_sift_down(cands, spike_cap, 0u);
                }
            }
        }
    }

    if (num_spikes > 1u) {
        qsort(cands, num_spikes, sizeof(ScarSpikeCandidate), scar_cmp_spike_row_col);
    }
    } /* end if (spike_cap > 0u) */

    if (!gpu_r0_done && !use_exact && !use_abs_tol && !use_rel_tol && (eff_rank > 0u || num_spikes > 0u)) {
        size_t ref_mark = scar_arena_mark(arena);
        uint32_t* row_sp_offs = (uint32_t*)scar_arena_alloc64(arena, ((size_t)rows + 1u) * sizeof(uint32_t));
        if (row_sp_offs != NULL) {
            uint32_t sp_i = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                row_sp_offs[r] = sp_i;
                while (sp_i < num_spikes && cands[sp_i].row_idx == r) ++sp_i;
            }
            row_sp_offs[rows] = sp_i;
            ScarSci2DPostSpikeRefineCtx ps_ctx;
            ps_ctx.src              = src;
            ps_ctx.x_eq             = x_eq;
            ps_ctx.x_fit            = x_fit;
            ps_ctx.x_rec_res        = x_rec_res;
            ps_ctx.ta_buf           = ta_buf;
            ps_ctx.tb_buf           = tb_buf;
            ps_ctx.gamma_ranks      = gamma_ranks;
            ps_ctx.row_m_q          = row_m_q;
            ps_ctx.row_exp2         = row_exp2;
            ps_ctx.col_m_q          = col_m_q;
            ps_ctx.col_exp2         = col_exp2;
            ps_ctx.block_is_g0      = block_is_g0;
            ps_ctx.block_zmask_tmp  = block_zmask_tmp;
            ps_ctx.block_nan_tmp    = block_nan_tmp;
            ps_ctx.cands_sorted     = cands;
            ps_ctx.row_sp_offs      = row_sp_offs;
            ps_ctx.codes_out        = codes_buf;
            ps_ctx.scales_out       = scales_buf;
            ps_ctx.block_means_out  = use_block_mean ? block_means_buf : NULL;
            ps_ctx.d4_soa           = use_d4_soa;
            ps_ctx.cols             = cols;
            ps_ctx.bpr              = bpr;
            ps_ctx.eff_rank         = eff_rank;
            ps_ctx.eff_tb_row_bytes = (eff_rank > 0u) ? scar_ternary_row_bytes(eff_rank) : 0u;
            ps_ctx.codec_mode       = cfg.codec_mode;
            ps_ctx.biorthogonal     = cfg.biorthogonal;
            ps_ctx.use_block_mean   = use_block_mean;
            scar_parallel_chunks_run((size_t)rows, (numel >= 16384u && rows >= 32u) ? 32u : SIZE_MAX,
                                     scar_sci2d_post_spike_refine_row_worker, &ps_ctx);
        }
        scar_arena_reset(arena, ref_mark);
    }

    /* Final anti-bloat check: omit BLOCK_MEAN_F16 table if every stored mean quantized/refined to 0 */
    if (use_block_mean) {
        int any_nz_bm = 0;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            if (block_is_g0[b]) {
                block_means_buf[b] = 0u;
            } else if (scar_core_f16_is_finite_nonzero((uint32_t)block_means_buf[b])) {
                any_nz_bm = 1;
            } else {
                block_means_buf[b] = 0u;
            }
        }
        if (!any_nz_bm) use_block_mean = 0;
    }

    /* Step 6: Layout 64B-Aligned Sections + Anti-Bloat + Alignment-Safe Writes + Dual CRC32 */
    uint32_t dir_words = (uint32_t)(((uint64_t)num_blocks + 63ULL) >> 6);
    uint32_t subflags = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ;
    if (eff_rank > 0u) subflags |= SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA;
    if (partial_z_blocks > 0u) subflags |= SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK;
    if (neg_zero_blocks > 0u) subflags |= SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK;
    if (nan_blocks > 0u) subflags |= SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK;
    if (num_spikes > 0u) subflags |= SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR;
    if (has_adaptive_d4) subflags |= SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4;
    if (cfg.biorthogonal) subflags |= SCAR_SCI2D_SUBFLAG_BIORTH_DUAL;
    if (use_block_mean) subflags |= SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16;

    size_t off = 128u;
    size_t deq_off = off;
    size_t deq_bytes = ((size_t)rows + (size_t)cols) * 4u;
    off += SCAR_ALIGN64(deq_bytes);

    size_t gamma_off = 0u, ta_off = 0u, tb_off = 0u;
    uint32_t eff_tb_row_bytes = (eff_rank > 0u) ? scar_ternary_row_bytes(eff_rank) : 0u;
    if (eff_rank > 0u) {
        gamma_off = off; off += SCAR_ALIGN64((size_t)eff_rank * sizeof(float));
        ta_off = off;    off += SCAR_ALIGN64((size_t)eff_rank * (size_t)ta_row_bytes);
        tb_off = off;    off += SCAR_ALIGN64((size_t)rows * (size_t)eff_tb_row_bytes);
    }

    size_t codes_off = off;
    size_t codes_bytes = (size_t)num_blocks * (size_t)code_stride;
    off += SCAR_ALIGN64(codes_bytes);

    size_t scales_off = off;
    size_t scales_bytes = (size_t)num_blocks * sizeof(float)
                        + (has_adaptive_d4 ? (256u * 16u) : 0u)
                        + (use_block_mean ? ((size_t)num_blocks * sizeof(uint16_t)) : 0u);
    off += SCAR_ALIGN64(scales_bytes);

    size_t zmask_off   = scar_popcnt_reserve_section(&off, dir_words, partial_z_blocks);
    size_t nzero_off   = scar_popcnt_reserve_section(&off, dir_words, neg_zero_blocks);
    size_t nanmask_off = scar_popcnt_reserve_section(&off, dir_words, nan_blocks);

    size_t spikes_off = 0u;
    if (num_spikes > 0u) {
        spikes_off = off;
        size_t sp_entries_off = SCAR_ALIGN64(((size_t)rows + 1u) * sizeof(uint32_t));
        off += sp_entries_off + SCAR_ALIGN64((size_t)num_spikes * sizeof(ScarSci2DSpikeEntry));
    }

    size_t raw_bypass_len = 128u + SCAR_ALIGN64(numel * sizeof(float));
    if (off >= raw_bypass_len && raw_bypass_len <= dst_cap) {
        encoded_len = scar_write_raw_bypass_v6_2d(src, rows, cols, cfg.codec_mode, dst, dst_cap);
        goto cleanup;
    }
    if (off > dst_cap || off > (size_t)UINT32_MAX) {
        encoded_len = 0u;
        goto cleanup;
    }

    memset(dst, 0, off);

    uint8_t* p_deq = dst + deq_off;
    memcpy(p_deq, row_m_f16, (size_t)rows * 2u);
    memcpy(p_deq + (size_t)rows * 2u, row_exp2, (size_t)rows * 2u);
    memcpy(p_deq + (size_t)rows * 4u, col_m_f16, (size_t)cols * 2u);
    memcpy(p_deq + (size_t)rows * 4u + (size_t)cols * 2u, col_exp2, (size_t)cols * 2u);

    if (eff_rank > 0u) {
        memcpy(dst + gamma_off, gamma_ranks, (size_t)eff_rank * sizeof(float));
        memcpy(dst + ta_off, ta_buf, (size_t)eff_rank * (size_t)ta_row_bytes);
        memcpy(dst + tb_off, tb_buf, (size_t)rows * (size_t)eff_tb_row_bytes);
    }
    memcpy(dst + codes_off, codes_buf, codes_bytes);
    memcpy(dst + scales_off, scales_buf, (size_t)num_blocks * sizeof(float));
    if (has_adaptive_d4) {
        memcpy(dst + scales_off + (size_t)num_blocks * sizeof(float), adapt_d4_lut, 256u * 16u);
    }
    if (use_block_mean) {
        size_t bm_rel = (size_t)num_blocks * sizeof(float) + (has_adaptive_d4 ? (256u * 16u) : 0u);
        memcpy(dst + scales_off + bm_rel, block_means_buf, (size_t)num_blocks * sizeof(uint16_t));
    }

    /* Alignment-safe DRY POPCNT section writer (H1/BUG-10) */
    if (partial_z_blocks > 0u) {
        scar_popcnt_write_section(dst + zmask_off, block_zmask_tmp, num_blocks, dir_words, partial_z_blocks);
    }

    if (neg_zero_blocks > 0u) {
        scar_popcnt_write_section(dst + nzero_off, block_nzero_tmp, num_blocks, dir_words, neg_zero_blocks);
    }

    if (nan_blocks > 0u) {
        scar_popcnt_write_section(dst + nanmask_off, block_nan_tmp, num_blocks, dir_words, nan_blocks);
    }

    if (num_spikes > 0u) {
        uint8_t* p_offs = dst + spikes_off;
        size_t sp_entries_off = SCAR_ALIGN64(((size_t)rows + 1u) * sizeof(uint32_t));
        uint8_t* p_ent = dst + spikes_off + sp_entries_off;
        uint32_t cursor = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            scar_st_u32(p_offs + (size_t)r * 4u, cursor);
            while (cursor < num_spikes && cands[cursor].row_idx == r) {
                ScarSci2DSpikeEntry e;
                e.row_col_idx = cands[cursor].col_idx;
                memcpy(&e.exact_val, &cands[cursor].exact_bits, sizeof(uint32_t));
                scar_st_spike(p_ent, cursor, e);
                ++cursor;
            }
        }
        scar_st_u32(p_offs + (size_t)rows * 4u, cursor);
    }

    ScarV6Scar2DHeader h2;
    memset(&h2, 0, sizeof(h2));
    memcpy(h2.magic2d, "SC2DSCAR", 8u);
    h2.version2d = 2u;
    h2.rows = rows;
    h2.cols = cols;
    h2.scar_rank = eff_rank;
    h2.gamma_scar = (eff_rank > 0u && scar_isfinite_f32(gamma_ranks[0]) && gamma_ranks[0] >= 0.0f) ? gamma_ranks[0] : 0.0f;
    h2.deq_offset = (uint32_t)deq_off;
    h2.ta_offset = (uint32_t)ta_off;
    h2.tb_offset = (uint32_t)tb_off;
    h2.reserved[0] = subflags;
    h2.reserved[1] = padded_cols;
    h2.reserved[2] = (uint32_t)gamma_off;
    h2.reserved[3] = (uint32_t)zmask_off;
    h2.reserved[4] = (uint32_t)nzero_off;
    h2.reserved[5] = (uint32_t)spikes_off;
    memcpy(dst + 64u, &h2, sizeof(h2));

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version = 6u;
    hdr.codec_mode = cfg.codec_mode;
    hdr.num_blocks = num_blocks;
    hdr.orig_numel = (uint32_t)numel;
    hdr.num_spikes = num_spikes;
    hdr.flags = SCAR_V6_FLAG_2D_SCAR | SCAR_V6_FLAG_HAS_EXP2E
                | ((partial_z_blocks > 0u) ? SCAR_V6_FLAG_ZERO_MASK : 0u)
                | ((nan_blocks > 0u) ? SCAR_V6_FLAG_NAN_MASK : 0u)
                | ((num_spikes > 0u) ? SCAR_V6_FLAG_F32_SPIKE : 0u);
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset = (uint32_t)codes_off;
    hdr.max_rel_err = (scar_isfinite_f32(cfg.max_rel_err) && cfg.max_rel_err > 0.0f) ? cfg.max_rel_err : 0.0f;
    hdr.scales_offset = (uint32_t)scales_off;
    hdr.masks_offset = (nan_blocks > 0u) ? (uint32_t)nanmask_off : (uint32_t)zmask_off;
    hdr.spikes_offset = (uint32_t)spikes_off;
    scar_seal_header64_crc32(dst, off, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    encoded_len = off;

cleanup:
    if (owns_local) scar_arena_destroy(&local_arena);
    else if (arena != NULL) scar_arena_reset(arena, saved_mark);
    return encoded_len;
}

size_t scar_sci2d_encode_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg_in,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_sci2d_encode_with_backend(src, rows, cols, cfg_in, arena_opt, dst, dst_cap, NULL);
}

/* ============================================================================
 * 6b. Wide FWHT-512/1024, INT4-B64 Scar Helpers & Precomputed SC2DSCAR v2 Pack
 * ============================================================================ */

int scar_fwht_wide_inplace_f32(float* x, uint32_t width) {
    if (x == NULL || (width != 512u && width != 1024u)) return -1;
    /* Exact 2^E prescaling prevents overflow/underflow on +-FLT_MAX / subnormals (Law 7) */
    float amax = 0.0f;
    for (uint32_t i = 0u; i < width; ++i) {
        float v = scar_core_sanitize_f32(x[i]);
        x[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    if (!(amax > 0.0f)) return 0;
    int e_sc = 0;
    float pre = 1.0f, post = 1.0f;
    if (amax > 1.0e18f || amax < 1.0e-18f) {
        (void)frexpf(amax, &e_sc);
        int e_clamp = (e_sc > 100) ? 100 : ((e_sc < -100) ? -100 : e_sc);
        pre  = ldexpf(1.0f, -e_clamp);
        post = ldexpf(1.0f,  e_clamp);
        for (uint32_t i = 0u; i < width; ++i) x[i] *= pre;
    }
    for (uint32_t len = 1u; len < width; len <<= 1) {
        uint32_t step = len << 1;
        for (uint32_t i = 0u; i < width; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                double a = (double)x[i + j];
                double b = (double)x[i + j + len];
                x[i + j]       = (float)(a + b);
                x[i + j + len] = (float)(a - b);
            }
        }
    }
    /* Normalized orthogonal factor: 1/sqrt(width) = 1/32 for 1024, 1/(16*sqrt(2)) for 512 */
    const double inv_sqrt_w = (width == 1024u) ? (1.0 / 32.0) : (1.0 / sqrt(512.0));
    const double scale_tot  = inv_sqrt_w * (double)post;
    for (uint32_t i = 0u; i < width; ++i) {
        x[i] = scar_clamp_f64_to_f32((double)x[i] * scale_tot);
    }
    return 0;
}

static int scar_validate_int4_blk64_slab(const uint8_t* slab, uint32_t rows, uint32_t dim) {
    if (slab == NULL || rows == 0u || dim == 0u || dim > UINT32_MAX - 63u) return -1;
    uint64_t bpr = ((uint64_t)dim + 63ULL) >> 6;
    uint64_t total_blks = (uint64_t)rows * bpr;
    uint64_t codes_bytes = total_blks * 32ULL;
    uint64_t scales_off  = scar_core_int4_blk64_scales_off(rows, dim);
    for (uint64_t i = 0ULL; i < codes_bytes; ++i) {
        if (!scar_core_int4_byte_sym_valid(slab[i])) return -1;
    }
    for (uint64_t b = 0ULL; b < total_blks; ++b) {
        uint16_t sh = scar_ld_u16(slab + (size_t)(scales_off + b * 2ULL));
        if ((sh & 0x7C00u) == 0x7C00u || (sh & 0x8000u) != 0u) return -1; /* Reject NaN/Inf/neg */
    }
    return 0;
}

static void scar_eval_2d_int4_scar_slice_f32(
    const uint8_t* ta_slab,
    const uint8_t* tb_slab,
    const uint8_t* gamma_ranks,
    uint32_t row_idx,
    uint32_t c0,
    uint32_t valid,
    uint32_t rows,
    uint32_t cols,
    uint32_t scar_rank,
    float* out_slice
) {
    memset(out_slice, 0, (size_t)valid * sizeof(float));
    if (ta_slab == NULL || tb_slab == NULL || gamma_ranks == NULL || scar_rank == 0u || valid == 0u || valid > 64u) return;
    double acc[64];
    memset(acc, 0, (size_t)valid * sizeof(double));
    uint64_t ta_bpr = ((uint64_t)cols + 63ULL) >> 6;
    uint64_t tb_bpr = ((uint64_t)rows + 63ULL) >> 6;
    uint64_t ta_scales_off = scar_core_int4_blk64_scales_off(scar_rank, cols);
    uint64_t tb_scales_off = scar_core_int4_blk64_scales_off(scar_rank, rows);
    uint32_t cb = c0 >> 6;
    uint32_t rb = row_idx >> 6;
    uint32_t r_in_blk = row_idx & 63u;
    for (uint32_t k = 0u; k < scar_rank; ++k) {
        float gk = scar_ld_f32(gamma_ranks + (size_t)k * 4u);
        if (gk == 0.0f) continue;
        /* Transposed TB [scar_rank, rows]: read entry (k, row_idx) */
        uint64_t tb_blk = (uint64_t)k * tb_bpr + (uint64_t)rb;
        uint8_t tb_byte = tb_slab[(size_t)(tb_blk * 32ULL + (uint64_t)(r_in_blk >> 1))];
        int32_t tb_q = scar_core_int4_unpack_nibble_i32((r_in_blk & 1u) ? ((uint32_t)tb_byte >> 4u) : (uint32_t)tb_byte);
        if (tb_q == 0) continue;
        float tb_sc = scar_core_f16_bits_to_f32((uint32_t)scar_ld_u16(tb_slab + (size_t)(tb_scales_off + tb_blk * 2ULL)));
        /* TA [scar_rank, cols]: read block (k, cb) */
        uint64_t ta_blk = (uint64_t)k * ta_bpr + (uint64_t)cb;
        float ta_sc = scar_core_f16_bits_to_f32((uint32_t)scar_ld_u16(ta_slab + (size_t)(ta_scales_off + ta_blk * 2ULL)));
        double coeff = (double)gk * (double)tb_q * (double)tb_sc * (double)ta_sc;
        if (coeff == 0.0) continue;
        const uint8_t* ta_p = ta_slab + (size_t)(ta_blk * 32ULL);
        for (uint32_t j = 0u; j < valid; ++j) {
            uint8_t b = ta_p[j >> 1];
            int32_t aq = scar_core_int4_unpack_nibble_i32((j & 1u) ? ((uint32_t)b >> 4u) : (uint32_t)b);
            if (aq != 0) {
                acc[j] += coeff * (double)aq;
            }
        }
    }
    for (uint32_t j = 0u; j < valid; ++j) {
        out_slice[j] = scar_clamp_f64_to_f32(acc[j]);
    }
}

size_t scar_sci2d_pack_precomputed_to_buf(
    const ScarSci2DPrecomputedSpec* spec,
    uint8_t* dst,
    size_t dst_cap
) {
    if (spec == NULL || spec->rows == 0u || spec->cols == 0u || spec->cols > UINT32_MAX - 63u) return 0u;
    if (spec->scar_rank > 64u) return 0u;
    uint32_t code_stride = scar_core_sci2d_code_stride(spec->codec_mode);
    if (code_stride == 0u) return 0u;

    uint32_t subflags = spec->subflags2d;
    if ((subflags & ~SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK) != 0u) return 0u;
    if ((subflags & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0u) return 0u;

    int has_f16_sc   = ((subflags & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 1 : 0;
    int has_e8_ms    = ((subflags & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    int has_aux_u16  = scar_core_sci2d_has_aux_u16(spec->codec_mode, subflags);
    int has_i4_scar  = ((subflags & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    int has_fwht_w   = ((subflags & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;
    int has_col_sp   = ((subflags & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) != 0u) ? 1 : 0;
    int has_tile512  = ((subflags & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0u) ? 1 : 0;

    if (((subflags & SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA) != 0u) != (spec->scar_rank > 0u)) return 0u;
    if (has_i4_scar && spec->scar_rank == 0u) return 0u;
    if (has_e8_ms && spec->codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) return 0u;
    if (scar_core_sci2d_is_e8h10(spec->codec_mode) != 0 && !has_fwht_w) return 0u;
    if (has_fwht_w && scar_core_sci2d_fwht_wide_width(spec->cols) == 0u) return 0u;
    if (has_tile512 && (!has_f16_sc || scar_core_sci2d_fwht_wide_width(spec->cols) == 0u)) return 0u;
    if (has_col_sp && (spec->num_col_spikes == 0u || spec->num_col_spikes > spec->cols)) return 0u;
    if (!has_col_sp && spec->num_col_spikes != 0u) return 0u;

    uint64_t numel64 = (uint64_t)spec->rows * (uint64_t)spec->cols;
    uint64_t padded64 = SCAR_ALIGN64_U64(spec->cols);
    uint64_t num_blocks64 = (uint64_t)spec->rows * (padded64 >> 6);
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || padded64 > (uint64_t)UINT32_MAX ||
        num_blocks64 == 0ULL || num_blocks64 > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    uint32_t padded_cols = (uint32_t)padded64;
    uint32_t num_blocks  = (uint32_t)num_blocks64;

    if (spec->row_m_f16 == NULL || spec->row_exp2 == NULL ||
        spec->col_m_f16 == NULL || spec->col_exp2 == NULL ||
        spec->codes_u8 == NULL || spec->block_scales == NULL) {
        return 0u;
    }
    if (has_aux_u16 && spec->e8_shells_u16 == NULL) return 0u;
    if (spec->scar_rank > 0u && (spec->gamma_ranks == NULL || spec->ta_slab == NULL || spec->tb_slab == NULL)) return 0u;
    if (has_col_sp && (spec->col_spike_ids == NULL || spec->col_spike_vals_f16 == NULL)) return 0u;

    uint64_t off64 = 128ULL;
    uint64_t deq_off64 = off64;
    uint64_t deq_bytes64 = ((uint64_t)spec->rows + (uint64_t)spec->cols) * 4ULL;
    off64 += SCAR_ALIGN64_U64(deq_bytes64);

    uint64_t gamma_off64 = 0ULL, ta_off64 = 0ULL, tb_off64 = 0ULL;
    uint64_t ta_bytes64 = 0ULL, tb_bytes64 = 0ULL;
    if (spec->scar_rank > 0u) {
        gamma_off64 = off64;
        off64 += SCAR_ALIGN64_U64((uint64_t)spec->scar_rank * 4ULL);
        ta_off64 = off64;
        ta_bytes64 = has_i4_scar
            ? scar_core_int4_blk64_slab_bytes(spec->scar_rank, spec->cols)
            : scar_op_ta_bytes(spec->scar_rank, spec->cols);
        off64 += SCAR_ALIGN64_U64(ta_bytes64);
        tb_off64 = off64;
        tb_bytes64 = has_i4_scar
            ? scar_core_int4_blk64_slab_bytes(spec->scar_rank, spec->rows)
            : scar_op_tb_bytes(spec->rows, spec->scar_rank);
        off64 += SCAR_ALIGN64_U64(tb_bytes64);
    }

    uint64_t codes_off64 = off64;
    uint64_t raw_codes64 = num_blocks64 * (uint64_t)code_stride;
    uint64_t shells_rel64 = SCAR_ALIGN64_U64(raw_codes64);
    uint64_t codes_sec64 = has_aux_u16 ? (shells_rel64 + num_blocks64 * 2ULL) : raw_codes64;
    off64 += SCAR_ALIGN64_U64(codes_sec64);

    uint64_t scales_off64 = off64;
    uint64_t num_scales64 = scar_core_sci2d_num_scales_u64(num_blocks64, subflags);
    uint64_t scales_bytes64 = num_scales64 * (has_f16_sc ? 2ULL : 4ULL);
    off64 += SCAR_ALIGN64_U64(scales_bytes64);

    uint64_t spikes_off64 = 0ULL;
    uint64_t col_ids_aligned64 = 0ULL;
    uint64_t col_vals_bytes64 = 0ULL;
    if (has_col_sp) {
        spikes_off64 = off64;
        col_ids_aligned64 = scar_core_col_spike_vals_rel_off(spec->num_col_spikes);
        col_vals_bytes64 = (uint64_t)spec->num_col_spikes * (uint64_t)spec->rows * 2ULL;
        off64 += SCAR_ALIGN64_U64(col_ids_aligned64 + col_vals_bytes64);
    }

    if (off64 > (uint64_t)UINT32_MAX) return 0u;
#if SIZE_MAX < UINT64_MAX
    if (off64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    size_t total_len = (size_t)off64;
    if (dst == NULL) return total_len;
    if (dst_cap < total_len) return 0u;

    memset(dst, 0, total_len);
    /* Copy bilateral deq */
    uint8_t* p_deq = dst + (size_t)deq_off64;
    memcpy(p_deq,                                                    spec->row_m_f16, (size_t)spec->rows * 2u);
    memcpy(p_deq + (size_t)spec->rows * 2u,                          spec->row_exp2,  (size_t)spec->rows * 2u);
    memcpy(p_deq + (size_t)spec->rows * 4u,                          spec->col_m_f16, (size_t)spec->cols * 2u);
    memcpy(p_deq + (size_t)spec->rows * 4u + (size_t)spec->cols * 2u, spec->col_exp2, (size_t)spec->cols * 2u);

    if (spec->scar_rank > 0u) {
        memcpy(dst + (size_t)gamma_off64, spec->gamma_ranks, (size_t)spec->scar_rank * 4u);
        memcpy(dst + (size_t)ta_off64,    spec->ta_slab,     (size_t)ta_bytes64);
        memcpy(dst + (size_t)tb_off64,    spec->tb_slab,     (size_t)tb_bytes64);
    }

    memcpy(dst + (size_t)codes_off64, spec->codes_u8, (size_t)raw_codes64);
    if (has_aux_u16) {
        memcpy(dst + (size_t)(codes_off64 + shells_rel64), spec->e8_shells_u16, (size_t)num_blocks * 2u);
    }
    memcpy(dst + (size_t)scales_off64, spec->block_scales, (size_t)scales_bytes64);

    if (has_col_sp) {
        memcpy(dst + (size_t)spikes_off64, spec->col_spike_ids, (size_t)spec->num_col_spikes * 4u);
        memcpy(dst + (size_t)(spikes_off64 + col_ids_aligned64), spec->col_spike_vals_f16, (size_t)col_vals_bytes64);
    }

    ScarV6Scar2DHeader h2;
    memset(&h2, 0, sizeof(h2));
    memcpy(h2.magic2d, "SC2DSCAR", 8u);
    h2.version2d   = 2u;
    h2.rows        = spec->rows;
    h2.cols        = spec->cols;
    h2.scar_rank   = spec->scar_rank;
    h2.gamma_scar  = (spec->scar_rank > 0u && scar_isfinite_f32(spec->gamma_ranks[0]) && spec->gamma_ranks[0] >= 0.0f)
                         ? spec->gamma_ranks[0] : 0.0f;
    h2.deq_offset  = (uint32_t)deq_off64;
    h2.ta_offset   = (uint32_t)ta_off64;
    h2.tb_offset   = (uint32_t)tb_off64;
    h2.reserved[0] = subflags;
    h2.reserved[1] = padded_cols;
    h2.reserved[2] = (uint32_t)gamma_off64;
    h2.reserved[5] = (uint32_t)spikes_off64;
    memcpy(dst + 64u, &h2, sizeof(h2));

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version         = 6u;
    hdr.codec_mode      = spec->codec_mode;
    hdr.num_blocks      = num_blocks;
    hdr.orig_numel      = (uint32_t)numel64;
    hdr.num_spikes      = spec->num_col_spikes;
    hdr.flags           = SCAR_V6_FLAG_2D_SCAR | SCAR_V6_FLAG_HAS_EXP2E;
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset    = (uint32_t)codes_off64;
    hdr.max_rel_err     = 0.0f;
    hdr.scales_offset   = (uint32_t)scales_off64;
    hdr.masks_offset    = 0u;
    hdr.spikes_offset   = (uint32_t)spikes_off64;
    scar_seal_header64_crc32(dst, total_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    /* Fail-closed self-validation via canonical Law-1 binder (guarantees 0 invalid blobs emitted!) */
    ScarBlockViewV6 chk;
    if (scar_block_view_v6_bind(dst, total_len, 1, &chk) != 0) {
        return 0u;
    }
    return total_len;
}

/* ============================================================================
 * 6c. Extended SC2DSCAR v2 Encoder (E8-MS / INT4-B64 / FWHT-Wide / INT4_SCAR / COL_SPIKE)
 * ============================================================================ */

void scar_sci2d_default_ext_config(ScarSci2DExtConfig* cfg, uint32_t codec_mode) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->codec_mode        = codec_mode;
    cfg->use_fp16_scales   = 1u;
    cfg->use_e8_multishell = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1u : 0u;
    cfg->use_fwht_wide     = (scar_core_sci2d_is_e8h10(codec_mode) != 0) ? 1u : 0u;
    cfg->scar_rank         = 0u;
    cfg->use_int4_scar     = 0u;
    cfg->num_col_spikes    = 0u;
}

static inline uint16_t scar_ext_scale_to_f16(float sc, float* out_sc_q) {
    uint16_t sc_h = (uint16_t)scar_core_f32_to_f16_pos_scale_bits(sc);
    if (out_sc_q != NULL) *out_sc_q = (sc_h != 0u) ? scar_f16_bits_to_f32(sc_h) : 0.0f;
    return sc_h;
}

/* Exact odd-symmetric INT4 rounding in [-7, +7] (preserves quant(-x) == -quant(x) for INT4_SCAR sign-folding). */
static inline int scar_ext_round_int4_sym(double v) {
    if (!scar_isfinite_f64(v)) return 0;
    if (v >  7.0) return  7;
    if (v < -7.0) return -7;
    return (int)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
}

/* Scale-invariant 5-point MSE-optimal symmetric INT4 Block-64 quantizer (zero format change, guaranteed MSE <= absmax). */
static inline void scar_ext_quant_int4_blk64(
    const float blk[64],
    uint32_t valid,
    int use_fp16_sc,
    uint8_t out_codes32[32],
    float* out_sc_f32,
    uint16_t* out_sc_f16,
    float* out_rec_opt
) {
    if (valid > 64u) valid = 64u;
    double b_clean[64];
    double amax = 0.0;
    for (uint32_t i = 0u; i < valid; ++i) {
        double v = (double)scar_core_sanitize_f32(blk[i]);
        b_clean[i] = v;
        double av = fabs(v);
        if (av > amax) amax = av;
    }
    if (!(amax > 0.0) || !scar_isfinite_f64(amax)) {
        memset(out_codes32, 0, 32u);
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    /* Normalize lanes by inv_amax so |u_norm[i]| <= 1.0 (100% immune to FP64 MSE overflow/underflow across 1e-42..FLT_MAX). */
    const double inv_amax = 1.0 / amax;
    double u_norm[64];
    for (uint32_t i = 0u; i < valid; ++i) {
        u_norm[i] = b_clean[i] * inv_amax;
    }

    static const double k_clip_ratios[5] = { 1.00, 0.96, 0.92, 0.88, 0.84 };
    int      found       = 0;
    double   best_mse    = 0.0;
    float    best_sc_eff = 0.0f;
    uint16_t best_sc_h   = 0u;
    float    prev_sc_eff = -1.0f;
    int8_t   best_q[64];
    memset(best_q, 0, sizeof(best_q));

    for (int ci = 0; ci < 5; ++ci) {
        double sc_d = (amax * k_clip_ratios[ci]) / 7.0;
        float sc_eff = scar_clamp_f64_to_f32(sc_d);
        uint16_t sc_h = 0u;
        if (use_fp16_sc) {
            sc_h = scar_ext_scale_to_f16(sc_eff, &sc_eff);
        }
        if (!(sc_eff > 0.0f) || !scar_isfinite_f32(sc_eff)) continue;
        if (found && sc_eff == prev_sc_eff) continue;
        prev_sc_eff = sc_eff;

        const double inv_sc = 1.0 / (double)sc_eff;
        const double s_u    = (double)sc_eff * inv_amax;
        int8_t cand_q[64];
        double mse = 0.0;
        for (uint32_t i = 0u; i < valid; ++i) {
            int qi = scar_ext_round_int4_sym(b_clean[i] * inv_sc);
            cand_q[i] = (int8_t)qi;
            double diff = u_norm[i] - (double)qi * s_u;
            mse += diff * diff;
        }
        if (scar_isfinite_f64(mse) && (!found || mse < best_mse)) {
            found       = 1;
            best_mse    = mse;
            best_sc_eff = sc_eff;
            best_sc_h   = sc_h;
            memcpy(best_q, cand_q, (size_t)valid);
        }
    }

    if (!found) {
        memset(out_codes32, 0, 32u);
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    if (out_sc_f32) *out_sc_f32 = best_sc_eff;
    if (out_sc_f16) *out_sc_f16 = use_fp16_sc ? best_sc_h : 0u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        uint32_t i0 = j * 2u;
        uint32_t i1 = i0 + 1u;
        int q0 = (i0 < valid) ? (int)best_q[i0] : 0;
        int q1 = (i1 < valid) ? (int)best_q[i1] : 0;
        out_codes32[j] = scar_core_int4_pack_pair_u8(q0, q1);
        if (out_rec_opt != NULL) {
            out_rec_opt[i0] = (i0 < valid) ? scar_clamp_f64_to_f32((double)q0 * (double)best_sc_eff) : 0.0f;
            out_rec_opt[i1] = (i1 < valid) ? scar_clamp_f64_to_f32((double)q1 * (double)best_sc_eff) : 0.0f;
        }
    }
}

/* Exact O(8) Conway-Sloane best root in {0, 1..240} for target y[8] at scalar scale s > 0 (Law-7 finite). */
static inline uint8_t scar_ext_twisted_best240_or_vac(const double y[8], double s, double* out_dot_opt) {
    if (out_dot_opt) *out_dot_opt = 0.0;
    if (!(s > 0.0) || !scar_isfinite_f64(s)) return 0u;
    double ax[8];
    double sum_abs = 0.0;
    for (int i = 0; i < 8; ++i) {
        ax[i] = fabs(y[i]);
        sum_abs += ax[i];
    }
    if (!(sum_abs > 0.0)) return 0u;
    double best_dot = 0.0;
    uint8_t code = scar_core_conway_sloane_best240_vec8(y, ax, sum_abs, &best_dot);
    /* ||y - s*u||^2 < ||y||^2  <=>  2*s*dot > 8*s^2  <=>  dot > 4*s */
    if (best_dot > 4.0 * s) {
        if (out_dot_opt) *out_dot_opt = best_dot;
        return code;
    }
    return 0u;
}

/* Fast O(8) Beam-16 candidate generator over {0, 1..240}: 1 vacuum + 8 distinct D8 roots + 7 distinct even-parity spinors (16 exact). */
static inline void scar_ext_twisted_beam16_cands(const double x[8], uint8_t out_cands[16]) {
    uint32_t cnt = 0u;
    out_cands[cnt++] = 0u;

    int ord[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    double ax[8];
    for (int i = 0; i < 8; ++i) ax[i] = fabs(x[i]);
    for (int i = 1; i < 8; ++i) {
        int key = ord[i];
        double ak = ax[key];
        int j = i - 1;
        while (j >= 0 && ax[ord[j]] < ak) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = key;
    }

    /* 8 distinct D8 roots from top magnitudes (all pairwise distinct in 1..112, strictly positive dot products) */
    static const int k_pairs[8][2] = { {0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}, {0,4}, {0,5} };
    for (int pi = 0; pi < 8; ++pi) {
        int i1 = ord[k_pairs[pi][0]];
        int i2 = ord[k_pairs[pi][1]];
        int ia = (i1 < i2) ? i1 : i2;
        int ib = (i1 < i2) ? i2 : i1;
        int pair_idx = (ia * (15 - ia)) / 2 + (ib - ia - 1);
        int s_bits = ((x[ia] < 0.0) ? 2 : 0) | ((x[ib] < 0.0) ? 1 : 0);
        out_cands[cnt++] = (uint8_t)(1 + 4 * pair_idx + s_bits);
    }

    /* 7 pairwise-distinct even-parity spinors in 113..240 (even-parity 8-bit masks biject with mask >> 1) */
    int mask = 0, pop = 0;
    for (int b = 0; b < 8; ++b) {
        if (x[b] < 0.0) { mask |= (1 << b); pop ^= 1; }
    }
    int min_b = ord[7];
    int base_even = pop ? (mask ^ (1 << min_b)) : mask;
    out_cands[cnt++] = (uint8_t)(113 + (base_even >> 1));
    for (int s = 6; s >= 1; --s) {
        int alt = pop ? (mask ^ (1 << ord[s])) : (base_even ^ (1 << min_b) ^ (1 << ord[s]));
        out_cands[cnt++] = (uint8_t)(113 + (alt >> 1));
    }
}

/* Single file-local Twisted-E8 octad reconstructor shared by encoder LS polish & raw lattice decode. */
static inline void scar_ext_twisted_decode_octad_f32(
    const float (*e8_lut)[8],
    uint32_t codec_mode,
    uint8_t c1,
    uint8_t c2,
    uint8_t c3,
    uint32_t m2,
    float out8[8]
) {
    if (c1 != 0u) {
        memcpy(out8, e8_lut[c1], 8u * sizeof(float));
        if (codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8 && m2 > 0u) {
            scar_core_twisted_e8_butterfly_inplace_f32(m2 - 1u, 0, out8);
        }
    } else {
        memset(out8, 0, 8u * sizeof(float));
    }
    if (c2 != 0u) {
        float u2[8];
        memcpy(u2, e8_lut[c2], sizeof(u2));
        scar_core_twisted_e8_add_plane_f32(m2, SCAR_TWISTED_E8_RHO1_F32, u2, out8);
    }
    if (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 && c3 != 0u) {
        float u3[8];
        memcpy(u3, e8_lut[c3], sizeof(u3));
        scar_core_twisted_e8_add_plane_f32(1u, SCAR_TWISTED_E8_RHO2_F32, u3, out8);
    }
}

/* Shared overflow-immune Block-64 normalizer & 1-step closed-form LS scale polisher for Twisted-E8 & E8H quantizers. */
static inline int scar_ext_blk64_normalize_f64(
    const float blk[64],
    double out_u_norm[64],
    double* out_amax,
    double* out_inv_amax,
    double* out_rms_u
) {
    double amax = 0.0, blk_e = 0.0;
    for (uint32_t i = 0u; i < 64u; ++i) {
        double v = (double)scar_core_sanitize_f32(blk[i]);
        out_u_norm[i] = v;
        double av = fabs(v);
        if (av > amax) amax = av;
    }
    if (!(amax > 0.0) || !scar_isfinite_f64(amax)) return 0;
    double inv_amax = 1.0 / amax;
    for (uint32_t i = 0u; i < 64u; ++i) {
        out_u_norm[i] *= inv_amax;
        blk_e += out_u_norm[i] * out_u_norm[i];
    }
    *out_amax     = amax;
    *out_inv_amax = inv_amax;
    *out_rms_u    = sqrt(blk_e / 64.0);
    return 1;
}

static inline void scar_ext_blk64_ls_polish_and_rec(
    const double u_norm[64],
    const double best_q[64],
    double amax,
    double inv_amax,
    double best_mse,
    int use_fp16_sc,
    float* io_sc_eff,
    uint16_t* io_sc_h,
    float* out_rec_opt
) {
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0u; i < 64u; ++i) {
        num += u_norm[i] * best_q[i];
        den += best_q[i] * best_q[i];
    }
    if (den > 1e-18 && num > 0.0 && scar_isfinite_f64(num) && scar_isfinite_f64(den)) {
        float ls_sc = scar_clamp_f64_to_f32((num / den) * amax);
        uint16_t ls_h = 0u;
        if (use_fp16_sc) ls_h = scar_ext_scale_to_f16(ls_sc, &ls_sc);
        if (ls_sc > 0.0f && scar_isfinite_f32(ls_sc)) {
            double ls_su = (double)ls_sc * inv_amax;
            double ls_mse = 0.0;
            for (uint32_t i = 0u; i < 64u; ++i) {
                double d = u_norm[i] - ls_su * best_q[i];
                ls_mse += d * d;
            }
            if (scar_isfinite_f64(ls_mse) && ls_mse < best_mse) {
                *io_sc_eff = ls_sc;
                *io_sc_h   = ls_h;
            }
        }
    }
    if (out_rec_opt != NULL) {
        const double sc_d = (double)(*io_sc_eff);
        for (uint32_t i = 0u; i < 64u; ++i) {
            out_rec_opt[i] = scar_clamp_f64_to_f32(best_q[i] * sc_d);
        }
    }
}

/* Overflow-immune Beam-16 Twisted-E8 Block-64 quantizer (Dual / Race-4xRot / Triple / Joint-Race4) with LS FP16 polish.
 * Strictly enforces codes <= 240 (Z2-antipodal E8 roots + 0x00 vacuum) and canonical vacuum rot_sel==0 (Law-1). */
static void scar_ext_quant_twisted_e8_blk64(
    const float blk[64],
    uint32_t codec_mode,
    int use_fp16_sc,
    uint8_t* out_codes,
    uint16_t* out_rot_u16_opt,
    float* out_sc_f32,
    uint16_t* out_sc_f16,
    float* out_rec_opt
) {
    const uint32_t c_stride = scar_core_sci2d_code_stride(codec_mode);
    double u_norm[64];
    double amax = 0.0, inv_amax = 0.0, rms_u = 0.0;
    if (c_stride == 0u || !scar_ext_blk64_normalize_f64(blk, u_norm, &amax, &inv_amax, &rms_u)) {
        if (c_stride > 0u) memset(out_codes, 0, c_stride);
        if (out_rot_u16_opt) *out_rot_u16_opt = 0u;
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
    const int is_race4  = (codec_mode == SCAR_SCI2D_CODEC_RACE4_TWISTED_E8) ? 1 : 0;
    const int is_joint  = (codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? 1 : 0;
    const int has_rot   = scar_core_sci2d_has_rot_sel_u16(codec_mode);
    const int is_triple = (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
    const double rho1   = (double)SCAR_TWISTED_E8_RHO1_F32;
    const double rho2   = (double)SCAR_TWISTED_E8_RHO2_F32;

    /* Scale-invariant Beam-16 candidates computed once per (octad, outer-plane) (5x hoisted out of scale search!).
     * JOINT_RACE4_E8 uses co-rotated pairs P_m in {I, Q0, Q1, Q2}, S_m in {Q0, Q1, Q2, Q3}. */
    uint8_t beams[8][SCAR_TWISTED_E8_NUM_ORIENTS][16];
    const uint32_t n_outer = is_joint ? SCAR_TWISTED_E8_NUM_ORIENTS : 1u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const double* xg = u_norm + (size_t)g * 8u;
        scar_ext_twisted_beam16_cands(xg, beams[g][0]);
        for (uint32_t m = 1u; m < n_outer; ++m) {
            float xr[8];
            for (int j = 0; j < 8; ++j) xr[j] = (float)xg[j];
            scar_core_twisted_e8_butterfly_inplace_f32(m - 1u, 1, xr);
            double xrd[8];
            for (int j = 0; j < 8; ++j) xrd[j] = (double)xr[j];
            scar_ext_twisted_beam16_cands(xrd, beams[g][m]);
        }
    }

    const double target_rms = sqrt(1.0 + rho1 * rho1 + (is_triple ? (rho2 * rho2) : 0.0));
    const double base_sc = (amax * rms_u) / target_rms;
    static const double k_sc_mults[5] = { 0.78, 0.92, 1.06, 1.22, 1.40 };
    int      found       = 0;
    double   best_mse    = 0.0;
    float    best_sc_eff = 0.0f;
    uint16_t best_sc_h   = 0u;
    float    prev_sc_eff = -1.0f;
    uint8_t  best_c1[8]  = {0}, best_c2[8] = {0}, best_c3[8] = {0};
    uint16_t best_rot16  = 0u;

    for (int si = 0; si < 5; ++si) {
        double sc_d = base_sc * k_sc_mults[si];
        float sc_eff = scar_clamp_f64_to_f32(sc_d);
        uint16_t sc_h = 0u;
        if (use_fp16_sc) {
            sc_h = scar_ext_scale_to_f16(sc_eff, &sc_eff);
        }
        if (!(sc_eff > 0.0f) || !scar_isfinite_f32(sc_eff)) continue;
        if (found && sc_eff == prev_sc_eff) continue;
        prev_sc_eff = sc_eff;

        const double s_u = (double)sc_eff * inv_amax;
        if (!(s_u > 0.0) || !scar_isfinite_f64(s_u)) continue;
        const double s2 = s_u * rho1;
        const double s3 = s_u * rho2;

        uint8_t  cand_c1[8] = {0}, cand_c2[8] = {0}, cand_c3[8] = {0};
        uint16_t cand_rot16 = 0u;
        double   mse = 0.0;

        for (uint32_t g = 0u; g < 8u; ++g) {
            const double* x = u_norm + (size_t)g * 8u;
            double   best_oe = DBL_MAX;
            uint8_t  bc1 = 0u, bc2 = 0u, bc3 = 0u;
            uint32_t bm  = 0u;

            if (is_joint) {
                for (uint32_t m = 0u; m < SCAR_TWISTED_E8_NUM_ORIENTS; ++m) {
                    for (uint32_t bi = 0u; bi < 16u; ++bi) {
                        uint8_t c1 = beams[g][m][bi];
                        float u1_f[8];
                        if (c1 != 0u) {
                            memcpy(u1_f, e8_lut[c1], sizeof(u1_f));
                            if (m > 0u) scar_core_twisted_e8_butterfly_inplace_f32(m - 1u, 0, u1_f);
                        } else {
                            memset(u1_f, 0, sizeof(u1_f));
                        }
                        float r1_f[8];
                        double r1_sq = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            double rv = x[j] - s_u * (double)u1_f[j];
                            r1_sq += rv * rv;
                            r1_f[j] = (float)rv;
                        }
                        scar_core_twisted_e8_butterfly_inplace_f32(m, 1, r1_f);
                        double qt_d[8];
                        for (int j = 0; j < 8; ++j) qt_d[j] = (double)r1_f[j];
                        double dot2 = 0.0;
                        uint8_t c2 = scar_ext_twisted_best240_or_vac(qt_d, s2, &dot2);
                        double oe = r1_sq + ((c2 != 0u) ? (8.0 * s2 * s2 - 2.0 * s2 * dot2) : 0.0);
                        if (oe < 0.0) oe = 0.0;
                        if (oe < best_oe) {
                            best_oe = oe;
                            bc1 = c1; bc2 = c2; bc3 = 0u;
                            bm = scar_core_sci2d_twisted_rot_active(codec_mode, (uint32_t)c1, (uint32_t)c2) ? m : 0u;
                        }
                    }
                }
            } else {
                for (uint32_t bi = 0u; bi < 16u; ++bi) {
                    uint8_t c1 = beams[g][0][bi];
                    const float* u1 = e8_lut[c1];
                    float r1_f[8];
                    double r1_sq = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        double rv = x[j] - s_u * (double)u1[j];
                        r1_sq += rv * rv;
                        r1_f[j] = (float)rv;
                    }

                    uint32_t n_orient = is_race4 ? SCAR_TWISTED_E8_NUM_ORIENTS : 1u;
                    for (uint32_t m = 0u; m < n_orient; ++m) {
                        float qt_f[8];
                        memcpy(qt_f, r1_f, sizeof(qt_f));
                        scar_core_twisted_e8_butterfly_inplace_f32(m, 1, qt_f);
                        double qt_d[8];
                        for (int j = 0; j < 8; ++j) qt_d[j] = (double)qt_f[j];
                        double dot2 = 0.0;
                        uint8_t c2 = scar_ext_twisted_best240_or_vac(qt_d, s2, &dot2);
                        uint8_t c3 = 0u;
                        double oe = 0.0;

                        if (!is_triple) {
                            /* Exact orthogonal norm identity: ||r1 - s2 Q_m u2||^2 = ||r1||^2 + 8*s2^2 - 2*s2*<Q_m^T r1, u2>. */
                            oe = r1_sq + ((c2 != 0u) ? (8.0 * s2 * s2 - 2.0 * s2 * dot2) : 0.0);
                        } else {
                            float r2_f[8];
                            double r2_sq = r1_sq;
                            if (c2 != 0u) {
                                float qu2[8];
                                memcpy(qu2, e8_lut[c2], sizeof(qu2));
                                scar_core_twisted_e8_butterfly_inplace_f32(0u, 0, qu2);
                                r2_sq = r1_sq + (8.0 * s2 * s2 - 2.0 * s2 * dot2);
                                if (r2_sq < 0.0) r2_sq = 0.0;
                                for (int j = 0; j < 8; ++j) r2_f[j] = (float)((double)r1_f[j] - s2 * (double)qu2[j]);
                            } else {
                                memcpy(r2_f, r1_f, sizeof(r2_f));
                            }
                            scar_core_twisted_e8_butterfly_inplace_f32(1u, 1, r2_f);
                            double q1t_d[8];
                            for (int j = 0; j < 8; ++j) q1t_d[j] = (double)r2_f[j];
                            double dot3 = 0.0;
                            c3 = scar_ext_twisted_best240_or_vac(q1t_d, s3, &dot3);
                            oe = r2_sq + ((c3 != 0u) ? (8.0 * s3 * s3 - 2.0 * s3 * dot3) : 0.0);
                        }
                        if (oe < 0.0) oe = 0.0;
                        if (oe < best_oe) {
                            best_oe = oe;
                            bc1 = c1; bc2 = c2; bc3 = c3;
                            bm = scar_core_sci2d_twisted_rot_active(codec_mode, (uint32_t)c1, (uint32_t)c2) ? m : 0u;
                        }
                    }
                }
            }

            cand_c1[g] = bc1;
            cand_c2[g] = bc2;
            cand_c3[g] = bc3;
            if (has_rot) cand_rot16 |= (uint16_t)((bm & 3u) << (2u * g));
            mse += best_oe;
        }

        if (scar_isfinite_f64(mse) && (!found || mse < best_mse)) {
            found       = 1;
            best_mse    = mse;
            best_sc_eff = sc_eff;
            best_sc_h   = sc_h;
            best_rot16  = cand_rot16;
            memcpy(best_c1, cand_c1, 8u);
            memcpy(best_c2, cand_c2, 8u);
            memcpy(best_c3, cand_c3, 8u);
        }
    }

    if (!found) {
        memset(out_codes, 0, c_stride);
        if (out_rot_u16_opt) *out_rot_u16_opt = 0u;
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    /* Reconstruct winning best_q[64] ONCE (8 octads total instead of up to 2,560 inside the search loop!) */
    double best_q[64];
    double best_mse_exact = 0.0;
    const double best_su = (double)best_sc_eff * inv_amax;
    for (uint32_t g = 0u; g < 8u; ++g) {
        float w8[8];
        uint32_t m2 = scar_core_e8_ms_unpack_octad((uint32_t)best_rot16, g);
        scar_ext_twisted_decode_octad_f32(e8_lut, codec_mode, best_c1[g], best_c2[g], best_c3[g], m2, w8);
        for (int j = 0; j < 8; ++j) {
            double qv = (double)w8[j];
            best_q[(size_t)g * 8u + (size_t)j] = qv;
            double d = u_norm[(size_t)g * 8u + (size_t)j] - best_su * qv;
            best_mse_exact += d * d;
        }
    }
    best_mse = best_mse_exact;
    scar_ext_blk64_ls_polish_and_rec(
        u_norm, best_q, amax, inv_amax, best_mse, use_fp16_sc, &best_sc_eff, &best_sc_h, out_rec_opt);

    memcpy(out_codes,      best_c1, 8u);
    memcpy(out_codes + 8u, best_c2, 8u);
    if (is_triple) memcpy(out_codes + 16u, best_c3, 8u);
    if (out_rot_u16_opt) *out_rot_u16_opt = has_rot ? best_rot16 : 0u;
    if (out_sc_f32) *out_sc_f32 = best_sc_eff;
    if (out_sc_f16) *out_sc_f16 = use_fp16_sc ? best_sc_h : 0u;
}

/* Exact scale-invariant shell-hoisted Construction-A E8H Block-64 quantizer (unified E8H_12B, HOLO4_E8H_14B & E8H_14B_PURE).
 * Uses compile-time shell ranges, bit-exact 8-point FWHT for RM(1,3) antipodal search (24 vs 64 flops/orbit),
 * LS FP16 polish, and Law-1 canonical vacuum enforcement. */
static void scar_ext_quant_e8h_blk64(
    const float blk[64],
    uint32_t codec_mode,
    int use_fp16_sc,
    uint8_t* out_codes,
    uint16_t* out_aux_u16_opt,
    float* out_sc_f32,
    uint16_t* out_sc_f16,
    float* out_rec_opt
) {
    double u_norm[64];
    double amax = 0.0, inv_amax = 0.0, rms_u = 0.0;
    if (!scar_ext_blk64_normalize_f64(blk, u_norm, &amax, &inv_amax, &rms_u)) {
        memset(out_codes, 0, 12u);
        if (out_aux_u16_opt) *out_aux_u16_opt = 0u;
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    const int is_10b   = scar_core_sci2d_is_e8h10(codec_mode);
    const int is_holo4 = (codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
    const uint32_t n_orient   = is_holo4 ? SCAR_TWISTED_E8_NUM_ORIENTS : 1u;
    const uint32_t n_shells   = is_10b ? 8u : 6u;
    const uint32_t max_oi_end = is_10b ? (SCAR_E8H10_MAX_ORBIT + 1u) : 256u;
    const uint16_t* e8h_orbs  = is_10b
        ? scar_get_canonical_e8h10_orbits_u16()
        : scar_get_canonical_e8h_orbits_u16();

    double   sh_dot[8][8];
    uint16_t sh_oi[8][8];
    uint8_t  sh_h4[8][8];
    uint8_t  sh_m[8][8];
    double   oct_sq[8];

    for (uint32_t g = 0u; g < 8u; ++g) {
        const double* xg = u_norm + (size_t)g * 8u;
        double osq = 0.0;
        for (int k = 0; k < 8; ++k) osq += xg[k] * xg[k];
        oct_sq[g] = osq;
        for (uint32_t sh = 0u; sh < n_shells; ++sh) {
            sh_dot[g][sh] = -1.0;
            sh_oi[g][sh]  = 0u;
            sh_h4[g][sh]  = 0u;
            sh_m[g][sh]   = 0u;
        }
        for (uint32_t m = 0u; m < n_orient; ++m) {
            double ymd[8];
            if (m == 0u) {
                for (int k = 0; k < 8; ++k) ymd[k] = xg[k];
            } else {
                float ym[8];
                for (int k = 0; k < 8; ++k) ym[k] = (float)xg[k];
                scar_core_twisted_e8_butterfly_inplace_f32(m - 1u, 1, ym);
                for (int k = 0; k < 8; ++k) ymd[k] = (double)ym[k];
            }
            for (uint32_t sh = 0u; sh < n_shells; ++sh) {
                uint32_t oi_lo = scar_core_e8h_shell_edge_u32(sh);
                uint32_t oi_hi = scar_core_e8h_shell_edge_u32(sh + 1u);
                if (oi_hi > max_oi_end) oi_hi = max_oi_end;
                double   best_d2 = sh_dot[g][sh]; /* unscaled (2 * dot) until end of orient loop */
                uint16_t best_oi_sh = 0u;
                uint8_t  best_h_sh  = 0u;
                int      improved_sh = 0;
                for (uint32_t oi = oi_lo; oi < oi_hi; ++oi) {
                    uint32_t pk = (uint32_t)e8h_orbs[oi];
                    double z[8];
                    for (int k = 0; k < 8; ++k) {
                        int s = scar_core_e8h10_digit_to_signed_i32((pk >> (uint32_t)(k * 2)) & 3u);
                        z[k] = (double)s * ymd[k];
                    }
                    double t[8];
                    scar_e8h_rm13_fwht8_f64(z, t);
                    for (uint32_t h = 0u; h < 8u; ++h) {
                        double d = t[h];
                        double ad = fabs(d);
                        if (ad > best_d2) {
                            best_d2     = ad;
                            best_oi_sh  = (uint16_t)oi;
                            best_h_sh   = (d >= 0.0) ? (uint8_t)h : (uint8_t)(h ^ 15u);
                            improved_sh = 1;
                        }
                    }
                }
                if (improved_sh) {
                    sh_dot[g][sh] = best_d2;
                    sh_oi[g][sh]  = best_oi_sh;
                    sh_h4[g][sh]  = best_h_sh;
                    sh_m[g][sh]   = (uint8_t)m;
                }
            }
        }
        for (uint32_t sh = 0u; sh < n_shells; ++sh) {
            if (sh_oi[g][sh] != 0u) sh_dot[g][sh] *= 0.5;
        }
    }

    const double base_sc = (amax * rms_u) / (is_10b ? 1.08 : 0.85);
    static const double k_sc_mults[5] = { 0.65, 0.80, 0.95, 1.12, 1.32 };
    int      found       = 0;
    double   best_mse    = 0.0;
    float    best_sc_eff = 0.0f;
    uint16_t best_sc_h   = 0u;
    float    prev_sc_eff = -1.0f;
    uint16_t best_oi[8]  = {0};
    uint8_t  best_h4[8]  = {0};
    uint16_t best_aux16  = 0u;

    for (int si = 0; si < 5; ++si) {
        double sc_d = base_sc * k_sc_mults[si];
        float sc_eff = scar_clamp_f64_to_f32(sc_d);
        uint16_t sc_h = 0u;
        if (use_fp16_sc) {
            sc_h = scar_ext_scale_to_f16(sc_eff, &sc_eff);
        }
        if (!(sc_eff > 0.0f) || !scar_isfinite_f32(sc_eff)) continue;
        if (found && sc_eff == prev_sc_eff) continue;
        prev_sc_eff = sc_eff;

        const double s_u = (double)sc_eff * inv_amax;
        if (!(s_u > 0.0) || !scar_isfinite_f64(s_u)) continue;
        const double s2 = s_u * s_u;

        uint16_t cand_oi[8] = {0};
        uint8_t  cand_h4[8] = {0};
        uint16_t cand_aux16 = 0u;
        double   mse = 0.0;

        for (uint32_t g = 0u; g < 8u; ++g) {
            double   best_oe = oct_sq[g]; /* exact vacuum oi=0, h4=0, aux=0 */
            uint16_t boi = 0u;
            uint8_t  bh4 = 0u;
            uint32_t bm  = 0u;
            for (uint32_t sh = 0u; sh < n_shells; ++sh) {
                if (sh_oi[g][sh] == 0u || !(sh_dot[g][sh] > 0.0)) continue;
                double oe = oct_sq[g] + s2 * (2.0 * (double)(sh + 1u)) - 2.0 * s_u * sh_dot[g][sh];
                if (oe < 0.0) oe = 0.0;
                if (oe < best_oe) {
                    best_oe = oe;
                    boi = sh_oi[g][sh];
                    bh4 = sh_h4[g][sh];
                    bm  = (uint32_t)sh_m[g][sh];
                }
            }
            cand_oi[g] = boi;
            cand_h4[g] = (boi != 0u) ? bh4 : 0u;
            if (is_holo4 && boi != 0u) {
                cand_aux16 |= (uint16_t)((bm & 3u) << (2u * g));
            } else if (is_10b && boi != 0u) {
                cand_aux16 |= (uint16_t)(((boi >> 8u) & 3u) << (2u * g));
            }
            mse += best_oe;
        }

        if (scar_isfinite_f64(mse) && (!found || mse < best_mse)) {
            found       = 1;
            best_mse    = mse;
            best_sc_eff = sc_eff;
            best_sc_h   = sc_h;
            best_aux16  = cand_aux16;
            memcpy(best_oi, cand_oi, sizeof(best_oi));
            memcpy(best_h4, cand_h4, sizeof(best_h4));
        }
    }

    if (!found) {
        memset(out_codes, 0, 12u);
        if (out_aux_u16_opt) *out_aux_u16_opt = 0u;
        if (out_sc_f32) *out_sc_f32 = 0.0f;
        if (out_sc_f16) *out_sc_f16 = 0u;
        if (out_rec_opt) memset(out_rec_opt, 0, 64u * sizeof(float));
        return;
    }

    double best_q[64];
    double best_mse_exact = 0.0;
    const double best_su = (double)best_sc_eff * inv_amax;
    for (uint32_t g = 0u; g < 8u; ++g) {
        float w8[8];
        uint32_t pk = (uint32_t)e8h_orbs[best_oi[g]];
        scar_core_e8h10_decode_pack_octad_f32(pk, (uint32_t)best_h4[g], w8);
        if (is_holo4 && best_oi[g] != 0u) {
            uint32_t rm = scar_core_e8_ms_unpack_octad((uint32_t)best_aux16, g);
            if (rm != 0u) scar_core_twisted_e8_butterfly_inplace_f32(rm - 1u, 0, w8);
        }
        for (int j = 0; j < 8; ++j) {
            double qv = (double)w8[j];
            best_q[(size_t)g * 8u + (size_t)j] = qv;
            double d = u_norm[(size_t)g * 8u + (size_t)j] - best_su * qv;
            best_mse_exact += d * d;
        }
    }
    best_mse = best_mse_exact;
    scar_ext_blk64_ls_polish_and_rec(
        u_norm, best_q, amax, inv_amax, best_mse, use_fp16_sc, &best_sc_eff, &best_sc_h, out_rec_opt);

    for (uint32_t g = 0u; g < 8u; ++g) {
        out_codes[g] = (uint8_t)(best_oi[g] & 0xFFu);
    }
    for (uint32_t k = 0u; k < 4u; ++k) {
        out_codes[8u + k] = (uint8_t)((best_h4[k * 2u] & 0x0Fu) | ((best_h4[k * 2u + 1u] & 0x0Fu) << 4u));
    }
    if (out_aux_u16_opt) *out_aux_u16_opt = (is_holo4 || is_10b) ? best_aux16 : 0u;
    if (out_sc_f32) *out_sc_f32 = best_sc_eff;
    if (out_sc_f16) *out_sc_f16 = use_fp16_sc ? best_sc_h : 0u;
}

typedef struct {
    uint32_t col;
    double   score;
} ScarExtColScore;

static int scar_ext_cmp_col_score_desc(const void* a, const void* b) {
    const ScarExtColScore* ca = (const ScarExtColScore*)a;
    const ScarExtColScore* cb = (const ScarExtColScore*)b;
    if (ca->score > cb->score) return -1;
    if (ca->score < cb->score) return 1;
    return (ca->col < cb->col) ? -1 : ((ca->col > cb->col) ? 1 : 0);
}

static int scar_ext_cmp_u32_asc(const void* a, const void* b) {
    uint32_t va = *(const uint32_t*)a;
    uint32_t vb = *(const uint32_t*)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static void scar_ext_pack_int4_slab_row(
    const float* row_vals,
    uint32_t dim,
    uint32_t row_idx,
    uint32_t total_rows,
    uint8_t* slab_out,
    float* out_rec_row
) {
    uint32_t bpr = (dim + 63u) >> 6;
    uint64_t scales_off = scar_core_int4_blk64_scales_off(total_rows, dim);
    for (uint32_t cb = 0u; cb < bpr; ++cb) {
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= dim) ? 64u : (dim - c0);
        float blk[64];
        memset(blk, 0, sizeof(blk));
        for (uint32_t i = 0u; i < valid; ++i) blk[i] = row_vals[c0 + i];
        uint64_t blk_id = (uint64_t)row_idx * (uint64_t)bpr + (uint64_t)cb;
        uint16_t sc_h = 0u;
        float rec_blk[64];
        scar_ext_quant_int4_blk64(blk, valid, 1,
                                  slab_out + (size_t)(blk_id * 32ULL),
                                  NULL, &sc_h, out_rec_row ? rec_blk : NULL);
        scar_st_u16(slab_out + (size_t)(scales_off + blk_id * 2ULL), sc_h);
        if (out_rec_row != NULL) {
            memcpy(out_rec_row + c0, rec_blk, (size_t)valid * sizeof(float));
        }
    }
}

static inline float scar_ext_ruiz_apply_f32(
    float v,
    float row_m_q,
    int16_t row_exp2,
    float col_m_q,
    int16_t col_exp2
) {
    float s = scar_core_sanitize_f32(v);
    if (s == 0.0f) return 0.0f;
    double eq_d = scar_scale_pow2_f64((double)s, -(int)row_exp2 - (int)col_exp2) /
                  ((double)row_m_q * (double)col_m_q);
    return scar_clamp_f64_to_f32(eq_d);
}

/* Overflow-immune 2^(-e_ref)-normalized physical activation-weighted Frobenius squared error ||(W - W_hat) diag(s)||_F^2
 * from equilibrated residual res_eq = x_eq - rec_eq - scar_eq (re_r + ce_c - e_ref <= 0 => zero FP64 overflow on +-FLT_MAX). */
static double scar_ext_eval_phys_err_f64(
    const float* res_eq,
    uint32_t rows,
    uint32_t cols,
    const float* row_m_q,
    const int16_t* row_exp2,
    const float* col_m_q,
    const int16_t* col_exp2,
    const double* col_imp_norm_opt
) {
    int r_emax = -32768;
    int c_emax = -32768;
    for (uint32_t r = 0u; r < rows; ++r) {
        if ((int)row_exp2[r] > r_emax) r_emax = (int)row_exp2[r];
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        if ((int)col_exp2[c] > c_emax) c_emax = (int)col_exp2[c];
    }
    const int e_ref = r_emax + c_emax;
    double acc = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* rrow = res_eq + (size_t)r * (size_t)cols;
        const double rm = (double)row_m_q[r];
        const int re = (int)row_exp2[r] - e_ref;
        for (uint32_t c = 0u; c < cols; ++c) {
            const double imp = (col_imp_norm_opt != NULL) ? col_imp_norm_opt[c] : 1.0;
            const double w_m = rm * (double)col_m_q[c] * imp;
            const double term = scar_scale_pow2_f64(w_m * (double)rrow[c], re + (int)col_exp2[c]);
            acc += term * term;
        }
    }
    return acc;
}

typedef struct {
    const float*    src_or_xeq;
    int             src_is_raw;
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        bpr;
    uint32_t        codec_mode;
    uint32_t        code_stride;
    int             use_f16_sc;
    int             use_e8_ms;
    int             use_fwht_wide;
    uint32_t        fwht_width;
    const float*    row_m_q;
    const int16_t*  row_exp2;
    const float*    col_m_q;
    const int16_t*  col_exp2;
    uint8_t*        out_codes;
    uint16_t*       out_shells_opt;
    float*          out_scales_f32_opt;
    uint16_t*       out_scales_f16_opt;
    float*          out_rec_eq_opt;
} ScarExtRowQuantCtx;

static inline void scar_ext_quant_twisted_e8_store_blk64(
    const ScarExtRowQuantCtx* ctx,
    uint32_t blk,
    const float* in64,
    uint8_t* c_dst,
    float* r_dst
) {
    float sc_f = 0.0f;
    uint16_t sc_h = 0u, aux16 = 0u;
    const int has_aux = scar_core_sci2d_has_aux_u16(ctx->codec_mode, 0u);
    if (scar_core_sci2d_is_e8h(ctx->codec_mode) != 0 ||
        scar_core_sci2d_is_e8h10(ctx->codec_mode) != 0) {
        scar_ext_quant_e8h_blk64(
            in64, ctx->codec_mode, ctx->use_f16_sc,
            c_dst, has_aux ? &aux16 : NULL, &sc_f, &sc_h, r_dst);
    } else {
        scar_ext_quant_twisted_e8_blk64(
            in64, ctx->codec_mode, ctx->use_f16_sc,
            c_dst, has_aux ? &aux16 : NULL, &sc_f, &sc_h, r_dst);
    }
    if (ctx->use_f16_sc) ctx->out_scales_f16_opt[blk] = sc_h;
    else                 ctx->out_scales_f32_opt[blk] = sc_f;
    if (has_aux && ctx->out_shells_opt != NULL) {
        ctx->out_shells_opt[blk] = aux16;
    }
}

static void scar_ext_quant_row_worker(size_t chunk_idx, size_t total_chunks, void* user_ctx) {
    (void)total_chunks;
    ScarExtRowQuantCtx* ctx = (ScarExtRowQuantCtx*)user_ctx;
    uint32_t r = (uint32_t)chunk_idx;
    const uint32_t C = ctx->cols;
    const uint32_t bpr = ctx->bpr;
    const float* in_row = ctx->src_or_xeq + (size_t)r * (size_t)C;
    float* rec_row = (ctx->out_rec_eq_opt != NULL) ? (ctx->out_rec_eq_opt + (size_t)r * (size_t)C) : NULL;

    const ScarD4LutSoA* d4_soa = (ctx->codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) ? scar_sci_get_default_d4_soa() : NULL;
    const float* sci_signs = scar_sci_get_default_signs64();

    if (ctx->use_fwht_wide) {
        const uint32_t fw = ctx->fwht_width;
        const uint32_t blks_per_tile = fw >> 6;
        const uint32_t n_tiles = bpr / blks_per_tile;
        float tile[1024];
        float rec_tile[1024];
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            uint32_t c_tile = t * fw;
            for (uint32_t i = 0u; i < fw; ++i) {
                uint32_t c = c_tile + i;
                float v = ctx->src_is_raw
                    ? scar_ext_ruiz_apply_f32(in_row[c],
                                              ctx->row_m_q[r], ctx->row_exp2[r],
                                              ctx->col_m_q[c], ctx->col_exp2[c])
                    : in_row[c];
                tile[i] = v * scar_core_rademacher0_sign(i);
            }
            (void)scar_fwht_wide_inplace_f32(tile, fw);

            for (uint32_t tb = 0u; tb < blks_per_tile; ++tb) {
                uint32_t blk = r * bpr + t * blks_per_tile + tb;
                uint8_t* c_dst = ctx->out_codes + (size_t)blk * (size_t)ctx->code_stride;
                float* r_dst = rec_row ? (rec_tile + tb * 64u) : NULL;
                if (ctx->codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                    float sc_f = 0.0f;
                    uint16_t sc_h = 0u;
                    scar_ext_quant_int4_blk64(tile + tb * 64u, 64u, ctx->use_f16_sc,
                                              c_dst, &sc_f, &sc_h, r_dst);
                    if (ctx->use_f16_sc) ctx->out_scales_f16_opt[blk] = sc_h;
                    else                 ctx->out_scales_f32_opt[blk] = sc_f;
                } else if (scar_core_sci2d_is_twisted_e8(ctx->codec_mode) != 0 ||
                           scar_core_sci2d_is_e8h(ctx->codec_mode) != 0 ||
                           scar_core_sci2d_is_e8h10(ctx->codec_mode) != 0) {
                    scar_ext_quant_twisted_e8_store_blk64(ctx, blk, tile + tb * 64u, c_dst, r_dst);
                } else {
                    int use_e8 = (ctx->codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
                    uint16_t sh16 = 0u;
                    float sc = 0.0f;
                    scar_quantize_block64_direct_f32(tile + tb * 64u, use_e8, ctx->use_e8_ms, 1, d4_soa,
                                                     c_dst, ctx->use_e8_ms ? &sh16 : NULL, &sc, r_dst);
                    float sc_eff = sc;
                    if (ctx->use_f16_sc) {
                        uint16_t sc_h = scar_ext_scale_to_f16(sc, &sc_eff);
                        ctx->out_scales_f16_opt[blk] = sc_h;
                        if (sc_h == 0u) {
                            memset(c_dst, 0, ctx->code_stride);
                            sh16 = 0u;
                            if (r_dst) memset(r_dst, 0, 64u * sizeof(float));
                        } else if (r_dst != NULL && sc > 0.0f) {
                            float ratio = sc_eff / sc;
                            for (uint32_t i = 0u; i < 64u; ++i) r_dst[i] *= ratio;
                        }
                    } else {
                        ctx->out_scales_f32_opt[blk] = (scar_isfinite_f32(sc) && sc > 0.0f) ? sc : 0.0f;
                    }
                    if (ctx->use_e8_ms) {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            if (c_dst[g] == 0u) sh16 &= (uint16_t)~(3u << (2u * g));
                        }
                        ctx->out_shells_opt[blk] = sh16;
                    }
                }
            }
            if (rec_row != NULL) {
                (void)scar_fwht_wide_inplace_f32(rec_tile, fw);
                for (uint32_t i = 0u; i < fw; ++i) {
                    rec_row[c_tile + i] = rec_tile[i] * scar_core_rademacher0_sign(i);
                }
            }
        }
        return;
    }

    for (uint32_t cb = 0u; cb < bpr; ++cb) {
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= C) ? 64u : (C - c0);
        uint32_t blk = r * bpr + cb;
        float blk_in[64];
        memset(blk_in, 0, sizeof(blk_in));
        for (uint32_t i = 0u; i < valid; ++i) {
            uint32_t c = c0 + i;
            blk_in[i] = ctx->src_is_raw
                ? scar_ext_ruiz_apply_f32(in_row[c],
                                          ctx->row_m_q[r], ctx->row_exp2[r],
                                          ctx->col_m_q[c], ctx->col_exp2[c])
                : in_row[c];
        }
        uint8_t* c_dst = ctx->out_codes + (size_t)blk * (size_t)ctx->code_stride;
        float rec_blk[64];
        float* r_dst = rec_row ? rec_blk : NULL;
        if (ctx->codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
            float sc_f = 0.0f;
            uint16_t sc_h = 0u;
            scar_ext_quant_int4_blk64(blk_in, valid, ctx->use_f16_sc, c_dst, &sc_f, &sc_h, r_dst);
            if (ctx->use_f16_sc) ctx->out_scales_f16_opt[blk] = sc_h;
            else                 ctx->out_scales_f32_opt[blk] = sc_f;
        } else if (scar_core_sci2d_is_twisted_e8(ctx->codec_mode) != 0 ||
                   scar_core_sci2d_is_e8h(ctx->codec_mode) != 0) {
            /* Non-FWHT_WIDE Twisted-E8/E8H matches scar_v6_read_2d_block_o1: D_sci64 -> FWHT-64 -> Lattice */
            scar_simd_fwht64_batch_f32(blk_in, 1u, sci_signs);
            scar_ext_quant_twisted_e8_store_blk64(ctx, blk, blk_in, c_dst, r_dst);
            if (r_dst != NULL) {
                scar_simd_fwht64_batch_f32(r_dst, 1u, NULL);
                for (uint32_t i = 0u; i < 64u; ++i) r_dst[i] *= sci_signs[i];
            }
        } else {
            int use_e8 = (ctx->codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
            uint16_t sh16 = 0u;
            float sc = 0.0f;
            if (ctx->use_e8_ms) {
                scar_quantize_block64_e8_ms_f32(blk_in, 1, 1, sci_signs, c_dst, &sh16, &sc, r_dst);
            } else {
                scar_quantize_block64_custom_soa_f32(blk_in, use_e8, 1, 1, 1, d4_soa, sci_signs, c_dst, &sc, r_dst);
            }
            float sc_eff = sc;
            if (ctx->use_f16_sc) {
                uint16_t sc_h = scar_ext_scale_to_f16(sc, &sc_eff);
                ctx->out_scales_f16_opt[blk] = sc_h;
                if (sc_h == 0u) {
                    memset(c_dst, 0, ctx->code_stride);
                    sh16 = 0u;
                    if (r_dst) memset(r_dst, 0, 64u * sizeof(float));
                } else if (r_dst != NULL && sc > 0.0f) {
                    float ratio = sc_eff / sc;
                    for (uint32_t i = 0u; i < 64u; ++i) r_dst[i] *= ratio;
                }
            } else {
                ctx->out_scales_f32_opt[blk] = (scar_isfinite_f32(sc) && sc > 0.0f) ? sc : 0.0f;
            }
            if (ctx->use_e8_ms) {
                for (uint32_t g = 0u; g < 8u; ++g) {
                    if (c_dst[g] == 0u) sh16 &= (uint16_t)~(3u << (2u * g));
                }
                ctx->out_shells_opt[blk] = sh16;
            }
        }
        if (rec_row != NULL) {
            memcpy(rec_row + c0, rec_blk, (size_t)valid * sizeof(float));
        }
    }
}

/* Law-7 safe row dot product: uses fast SIMD FP32 when caller verifies inputs are in normal range
 * [1e-10, 1e10] and n <= 65536, with exact FP64 fallback on extremes or non-finite intermediate. */
static inline double scar_ext_safe_row_dot_f64(const float* a, const float* b, uint32_t n, int fast_ok) {
    if (fast_ok) {
        float d = scar_simd_dot_f32(a, b, (int)n);
        if (scar_isfinite_f32(d)) return (double)d;
    }
    double acc = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

/* Deflated rank-by-rank INT4 Block-64 scar extractor operating in-place on res_mat (keeps x_eq immutable).
 * Compacts TA/TB slabs to eff_rank before returning so scar_eval_2d_int4_scar_slice_f32 matches scales_off. */
static void scar_ext_compact_int4_slab(uint8_t* slab, uint32_t max_rank, uint32_t eff_rank, uint32_t dim) {
    const uint64_t bpr    = ((uint64_t)dim + 63ULL) >> 6;
    const uint64_t data_b = (uint64_t)eff_rank * bpr * 32ULL;
    const uint64_t old_sc = scar_core_int4_blk64_scales_off(max_rank, dim);
    const uint64_t new_sc = scar_core_int4_blk64_scales_off(eff_rank, dim);
    const uint64_t nb     = (uint64_t)eff_rank * bpr;
    if (new_sc > data_b) {
        memset(slab + (size_t)data_b, 0, (size_t)(new_sc - data_b));
    }
    memmove(slab + (size_t)new_sc, slab + (size_t)old_sc, (size_t)(nb * 2ULL));
}

static int scar_ext_extract_int4_scar_f32(
    float* res_mat,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_rank,
    uint8_t* ta_slab,
    uint8_t* tb_slab,
    float* gammas,
    uint32_t* out_eff_rank
) {
    if (out_eff_rank == NULL) return -1;
    *out_eff_rank = 0u;
    if (res_mat == NULL || rows == 0u || cols == 0u || max_rank == 0u ||
        ta_slab == NULL || tb_slab == NULL || gammas == NULL) {
        return -1;
    }

    float* u_vec = (float*)malloc((size_t)rows * sizeof(float));
    float* v_vec = (float*)malloc((size_t)cols * sizeof(float));
    float* u_q   = (float*)malloc((size_t)rows * sizeof(float));
    float* v_q   = (float*)malloc((size_t)cols * sizeof(float));
    if (!u_vec || !v_vec || !u_q || !v_q) {
        free(u_vec); free(v_vec); free(u_q); free(v_q);
        return -1;
    }

    /* Single upfront Pass 0: find global amax (sanitizing only non-finite elements); updated incrementally on deflation! */
    double res_amax = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        float* rr = res_mat + (size_t)r * (size_t)cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            float raw_v = rr[c];
            float sv = raw_v;
            if (!scar_isfinite_f32(raw_v)) {
                sv = scar_core_sanitize_f32(raw_v);
                rr[c] = sv;
            }
            double a = fabs((double)sv);
            if (a > res_amax) res_amax = a;
        }
    }

    uint32_t eff_rank = 0u;
    for (uint32_t k = 0u; k < max_rank; ++k) {
        if (!(res_amax > 0.0) || !scar_isfinite_f64(res_amax)) break;
        const double inv_amax = 1.0 / res_amax;
        const int fast_ok = (res_amax >= 1e-10 && res_amax <= 1e10 && cols <= 65536u) ? 1 : 0;

        /* Deterministic max-L2-norm residual row init (never orthogonal to antisymmetric rank-1!) */
        uint32_t best_r = 0u;
        double best_e = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* rr = res_mat + (size_t)r * (size_t)cols;
            double e = 0.0;
            if (fast_ok) {
                e = scar_ext_safe_row_dot_f64(rr, rr, cols, fast_ok);
            } else {
                for (uint32_t c = 0u; c < cols; ++c) {
                    double s = (double)rr[c] * inv_amax;
                    e += s * s;
                }
            }
            if (e > best_e) { best_e = e; best_r = r; }
        }
        if (!(best_e > 1e-24) || !scar_isfinite_f64(best_e)) break;
        const float* seed_r = res_mat + (size_t)best_r * (size_t)cols;
        double inv_n = (fast_ok ? 1.0 : inv_amax) / sqrt(best_e);
        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = scar_clamp_f64_to_f32((double)seed_r[c] * inv_n);

        for (int it = 0; it < 4; ++it) {
            double un2 = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* rr = res_mat + (size_t)r * (size_t)cols;
                double acc = scar_ext_safe_row_dot_f64(rr, v_vec, cols, fast_ok);
                double u_scaled = fast_ok ? acc : (acc * inv_amax);
                u_vec[r] = scar_clamp_f64_to_f32(u_scaled);
                un2 += u_scaled * u_scaled;
            }
            if (!(un2 > 1e-24) || !scar_isfinite_f64(un2)) break;
            double inv_u = 1.0 / sqrt(un2);
            for (uint32_t r = 0u; r < rows; ++r) u_vec[r] = scar_clamp_f64_to_f32((double)u_vec[r] * inv_u);

            double vn2 = 0.0;
            memset(v_vec, 0, (size_t)cols * sizeof(float));
            if (fast_ok) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const float* rr = res_mat + (size_t)r * (size_t)cols;
                    const float ur = u_vec[r];
                    for (uint32_t c = 0u; c < cols; ++c) v_vec[c] += ur * rr[c];
                }
            } else {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const float* rr = res_mat + (size_t)r * (size_t)cols;
                    double ur = (double)u_vec[r] * inv_amax;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        v_vec[c] = scar_clamp_f64_to_f32((double)v_vec[c] + ur * (double)rr[c]);
                    }
                }
            }
            for (uint32_t c = 0u; c < cols; ++c) {
                double vc = (double)scar_core_sanitize_f32(v_vec[c]);
                vn2 += vc * vc;
            }
            if (!(vn2 > 1e-24) || !scar_isfinite_f64(vn2)) break;
            double inv_v = 1.0 / sqrt(vn2);
            for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = scar_clamp_f64_to_f32((double)v_vec[c] * inv_v);
        }

        /* L_inf normalization prevents FP16 scale underflow on large rows (248320) */
        double u_max = 0.0, v_max = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) { double a = fabs((double)u_vec[r]); if (a > u_max) u_max = a; }
        for (uint32_t c = 0u; c < cols; ++c) { double a = fabs((double)v_vec[c]); if (a > v_max) v_max = a; }
        if (!(u_max > 0.0) || !(v_max > 0.0)) break;
        for (uint32_t r = 0u; r < rows; ++r) u_vec[r] = (float)((double)u_vec[r] / u_max);
        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = (float)((double)v_vec[c] / v_max);

        /* Quantize TA[k, cols] & transposed TB[k, rows], then compute exact FP64 LS gamma_k */
        scar_ext_pack_int4_slab_row(v_vec, cols, eff_rank, max_rank, ta_slab, v_q);
        scar_ext_pack_int4_slab_row(u_vec, rows, eff_rank, max_rank, tb_slab, u_q);
        double num = 0.0, uq2 = 0.0, vq2 = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) uq2 += (double)u_q[r] * (double)u_q[r];
        for (uint32_t c = 0u; c < cols; ++c) vq2 += (double)v_q[c] * (double)v_q[c];
        double den = uq2 * vq2;
        if (!(den > 1e-24) || !scar_isfinite_f64(den)) break;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* rr = res_mat + (size_t)r * (size_t)cols;
            double dot_c = scar_ext_safe_row_dot_f64(rr, v_q, cols, fast_ok);
            num += (double)u_q[r] * dot_c;
        }
        double gk = num / den;
        if (!scar_isfinite_f64(gk) || fabs(gk) < 1e-12) break;
        if (gk < 0.0) {
            /* Fold negative sign into u_vec & re-pack TB[eff_rank] so gamma_k >= 0.0f */
            for (uint32_t r = 0u; r < rows; ++r) u_vec[r] = -u_vec[r];
            scar_ext_pack_int4_slab_row(u_vec, rows, eff_rank, max_rank, tb_slab, u_q);
            gk = -gk;
        }
        float gk_f = scar_clamp_f64_to_f32(gk);
        if (!(gk_f > 0.0f) || !scar_isfinite_f32(gk_f)) break;
        gammas[eff_rank] = gk_f;
        double next_amax = 0.0;
        if (fast_ok && gk_f <= 1e6f) {
            float next_amax_f = 0.0f;
            for (uint32_t r = 0u; r < rows; ++r) {
                float* rr = res_mat + (size_t)r * (size_t)cols;
                const float ur = gk_f * u_q[r];
                for (uint32_t c = 0u; c < cols; ++c) {
                    float nv = rr[c] - ur * v_q[c];
                    rr[c] = nv;
                    float a = fabsf(nv);
                    if (a > next_amax_f) next_amax_f = a;
                }
            }
            next_amax = (double)next_amax_f;
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                float* rr = res_mat + (size_t)r * (size_t)cols;
                double ur = (double)gk_f * (double)u_q[r];
                for (uint32_t c = 0u; c < cols; ++c) {
                    float nv = scar_clamp_f64_to_f32((double)rr[c] - ur * (double)v_q[c]);
                    rr[c] = nv;
                    double a = fabs((double)nv);
                    if (a > next_amax) next_amax = a;
                }
            }
        }
        res_amax = next_amax;
        ++eff_rank;
    }

    /* Re-compact INT4 slabs if eff_rank < max_rank because scales_off depends on scar_rank! */
    if (eff_rank > 0u && eff_rank < max_rank) {
        scar_ext_compact_int4_slab(ta_slab, max_rank, eff_rank, cols);
        scar_ext_compact_int4_slab(tb_slab, max_rank, eff_rank, rows);
    }

    free(u_vec); free(v_vec); free(u_q); free(v_q);
    *out_eff_rank = eff_rank;
    return 0;
}

size_t scar_sci2d_encode_extended_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DExtConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
) {
    if (cfg == NULL || rows == 0u || cols == 0u || cols > UINT32_MAX - 63u) return 0u;
    if (cfg->scar_rank > 64u || cfg->coupled_scar_passes > 2u) return 0u;
    if (!scar_isfinite_f32(cfg->col_imp_alpha) ||
        cfg->col_imp_alpha < 0.0f ||
        cfg->col_imp_alpha > SCAR_SCI2D_IMP_ALPHA_MAX_F32) {
        return 0u;
    }
    uint32_t code_stride = scar_core_sci2d_code_stride(cfg->codec_mode);
    if (code_stride == 0u) return 0u;

    int use_f16_sc  = (cfg->use_fp16_scales != 0u) ? 1 : 0;
    int use_e8_ms   = (cfg->use_e8_multishell != 0u) ? 1 : 0;
    int use_i4_scar = (cfg->use_int4_scar != 0u && cfg->scar_rank > 0u) ? 1 : 0;
    uint32_t fwht_w = (cfg->use_fwht_wide != 0u) ? scar_core_sci2d_fwht_wide_width(cols) : 0u;
    int use_fwht_w  = (fwht_w != 0u) ? 1 : 0;
    if (cfg->use_fwht_wide != 0u && !use_fwht_w) return 0u;
    if (scar_core_sci2d_is_e8h10(cfg->codec_mode) != 0 && !use_fwht_w) return 0u;
    if (use_e8_ms && cfg->codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) return 0u;
    if (cfg->num_col_spikes > cols) return 0u;

    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    uint64_t padded64 = SCAR_ALIGN64_U64(cols);
    uint64_t bpr64 = padded64 >> 6;
    uint64_t num_blocks64 = (uint64_t)rows * bpr64;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || num_blocks64 == 0ULL || num_blocks64 > (uint64_t)UINT32_MAX) {
        return 0u;
    }

    uint32_t subflags_max = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ
        | (use_f16_sc ? SCAR_SCI2D_SUBFLAG_FP16_SCALES : 0u)
        | (use_e8_ms ? SCAR_SCI2D_SUBFLAG_E8_MULTISHELL : 0u)
        | (use_fwht_w ? SCAR_SCI2D_SUBFLAG_FWHT_WIDE : 0u)
        | ((cfg->scar_rank > 0u) ? SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA : 0u)
        | (use_i4_scar ? SCAR_SCI2D_SUBFLAG_INT4_SCAR : 0u)
        | ((cfg->num_col_spikes > 0u) ? SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16 : 0u);
    const int has_aux_u16 = scar_core_sci2d_has_aux_u16(cfg->codec_mode, subflags_max);

    /* Fast size-query mode when dst == NULL (zero large allocations!) */
    if (dst == NULL) {
        uint64_t dummy = 0ULL;
        ScarSci2DPrecomputedSpec qspec;
        memset(&qspec, 0, sizeof(qspec));
        qspec.rows = rows;
        qspec.cols = cols;
        qspec.codec_mode = cfg->codec_mode;
        qspec.subflags2d = subflags_max;
        qspec.scar_rank  = cfg->scar_rank;
        qspec.row_m_f16  = (const uint16_t*)(const void*)&dummy;
        qspec.row_exp2   = (const int16_t*)(const void*)&dummy;
        qspec.col_m_f16  = (const uint16_t*)(const void*)&dummy;
        qspec.col_exp2   = (const int16_t*)(const void*)&dummy;
        qspec.codes_u8   = (const uint8_t*)(const void*)&dummy;
        qspec.e8_shells_u16 = has_aux_u16 ? (const uint16_t*)(const void*)&dummy : NULL;
        qspec.block_scales  = (const void*)&dummy;
        qspec.gamma_ranks   = (cfg->scar_rank > 0u) ? (const float*)(const void*)&dummy : NULL;
        qspec.ta_slab       = (cfg->scar_rank > 0u) ? (const uint8_t*)(const void*)&dummy : NULL;
        qspec.tb_slab       = (cfg->scar_rank > 0u) ? (const uint8_t*)(const void*)&dummy : NULL;
        qspec.num_col_spikes     = cfg->num_col_spikes;
        qspec.col_spike_ids      = (cfg->num_col_spikes > 0u) ? (const uint32_t*)(const void*)&dummy : NULL;
        qspec.col_spike_vals_f16 = (cfg->num_col_spikes > 0u) ? (const uint16_t*)(const void*)&dummy : NULL;
        return scar_sci2d_pack_precomputed_to_buf(&qspec, NULL, 0u);
    }

    if (src == NULL) return 0u;
    size_t src_bytes = 0u;
    if (scar_checked_mul_sz((size_t)numel64, sizeof(float), &src_bytes) != 0) return 0u;
    if (scar_byte_ranges_overlap(src, src_bytes, dst, dst_cap)) return 0u;
    if (cfg->col_importance_opt != NULL) {
        size_t imp_bytes = 0u;
        if (scar_checked_mul_sz((size_t)cols, sizeof(float), &imp_bytes) != 0) return 0u;
        if (scar_byte_ranges_overlap(cfg->col_importance_opt, imp_bytes, dst, dst_cap)) return 0u;
    }

    scar_sci_ensure_luts();
    uint32_t bpr = (uint32_t)bpr64;
    uint32_t num_blocks = (uint32_t)num_blocks64;
    const int use_col_imp = (cfg->col_importance_opt != NULL && cfg->col_imp_alpha > 0.0f) ? 1 : 0;
    const int do_coupled2 = (cfg->scar_rank > 0u && cfg->coupled_scar_passes == 2u) ? 1 : 0;

    /* 1. Bilateral Ruiz 2^E + FP16 Equilibration (reuses canonical scar_equilibrate_amax_2e_f64_f16) */
    uint16_t* row_m_f16    = (uint16_t*)calloc(rows, sizeof(uint16_t));
    int16_t*  row_exp2     = (int16_t*)calloc(rows, sizeof(int16_t));
    float*    row_m_q      = (float*)calloc(rows, sizeof(float));
    double*   row_amax     = (double*)calloc(rows, sizeof(double));
    uint16_t* col_m_f16    = (uint16_t*)calloc(cols, sizeof(uint16_t));
    int16_t*  col_exp2     = (int16_t*)calloc(cols, sizeof(int16_t));
    float*    col_m_q      = (float*)calloc(cols, sizeof(float));
    double*   col_amax     = (double*)calloc(cols, sizeof(double));
    double*   col_imp_norm = (use_col_imp && do_coupled2) ? (double*)calloc(cols, sizeof(double)) : NULL;

    uint8_t*  codes      = (uint8_t*)calloc((size_t)num_blocks, (size_t)code_stride);
    uint16_t* shells_u16 = has_aux_u16 ? (uint16_t*)calloc(num_blocks, sizeof(uint16_t)) : NULL;
    float*    scales_f32 = (!use_f16_sc) ? (float*)calloc(num_blocks, sizeof(float)) : NULL;
    uint16_t* scales_f16 = use_f16_sc ? (uint16_t*)calloc(num_blocks, sizeof(uint16_t)) : NULL;

    float*    x_eq       = NULL;
    float*    rec_eq     = NULL;
    uint32_t* col_sp_ids = NULL;
    uint16_t* col_sp_val = NULL;
    float*    gammas     = NULL;
    uint8_t*  ta_slab    = NULL;
    uint8_t*  tb_slab    = NULL;

    size_t out_len = 0u;
    if (!row_m_f16 || !row_exp2 || !row_m_q || !row_amax ||
        !col_m_f16 || !col_exp2 || !col_m_q || !col_amax ||
        (use_col_imp && do_coupled2 && !col_imp_norm) ||
        !codes || (has_aux_u16 && !shells_u16) ||
        (!use_f16_sc && !scales_f32) || (use_f16_sc && !scales_f16)) {
        goto cleanup;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = src + (size_t)r * (size_t)cols;
        double rm = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            double av = fabs((double)scar_core_sanitize_f32(srow[c]));
            if (av > rm) rm = av;
            if (av > col_amax[c]) col_amax[c] = av;
        }
        row_amax[r] = rm;
    }
    double row_max_a = 0.0, row_min_nz = DBL_MAX;
    for (uint32_t r = 0u; r < rows; ++r) {
        double a = row_amax[r];
        if (a > row_max_a) row_max_a = a;
        if (a > 0.0 && a < row_min_nz) row_min_nz = a;
    }
    double col_max_a = 0.0, col_min_nz = DBL_MAX;
    for (uint32_t c = 0u; c < cols; ++c) {
        double a = col_amax[c];
        if (a > col_max_a) col_max_a = a;
        if (a > 0.0 && a < col_min_nz) col_min_nz = a;
    }
    int weighted_ruiz_active = 0;
    if (use_col_imp) {
        /* Single sNaN-safe bit-scan caching sanitized sf into col_m_q[0..cols-1] before Ruiz overwrites col_m_q:
         *   cached_sf >  1e-12f : active positive channel (contributes to geometric mean)
         *   cached_sf == 0.0f   : finite non-negative cold/dead channel in [+0.0f, 1e-12f] (clamped smoothly to cold floor)
         *   cached_sf <  0.0f   : corrupted/invalid IEEE-754 entry (NaN/sNaN/+-Inf/-0.0f/<0 -> neutral 1.0 fallback). */
        double log_sum = 0.0;
        uint32_t valid_imp_cnt = 0u;
        for (uint32_t c = 0u; c < cols; ++c) {
            if (col_imp_norm != NULL) col_imp_norm[c] = 1.0;
            float cached_sf = -1.0f;
            uint32_t su = scar_ld_u32(&cfg->col_importance_opt[c]);
            if (su == 0u) {
                cached_sf = 0.0f;
            } else if (scar_core_f32_bits_is_pos_finite(su)) {
                float sf = scar_bits_to_f32(su);
                if (sf > SCAR_SCI2D_IMP_MIN_POS_F32) {
                    cached_sf = sf;
                    log_sum += log(fmin((double)sf, SCAR_SCI2D_IMP_MAX_POS_F64));
                    ++valid_imp_cnt;
                } else {
                    cached_sf = 0.0f;
                }
            }
            col_m_q[c] = cached_sf;
        }
        if (valid_imp_cnt > 0u) {
            double gmean = exp(log_sum / (double)valid_imp_cnt);
            if (scar_isfinite_f64(gmean) && gmean > 0.0) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    float sf = col_m_q[c];
                    col_m_q[c] = 0.0f;
                    if (sf > SCAR_SCI2D_IMP_MIN_POS_F32) {
                        double ratio = fmin((double)sf, SCAR_SCI2D_IMP_MAX_POS_F64) / gmean;
                        if (col_imp_norm != NULL) {
                            double sn = ratio;
                            if (sn < SCAR_SCI2D_IMP_NORM_MIN_F64) sn = SCAR_SCI2D_IMP_NORM_MIN_F64;
                            else if (sn > SCAR_SCI2D_IMP_NORM_MAX_F64) sn = SCAR_SCI2D_IMP_NORM_MAX_F64;
                            col_imp_norm[c] = sn;
                        }
                        double dc = pow(ratio, -(double)cfg->col_imp_alpha);
                        if (!scar_isfinite_f64(dc)) dc = 1.0;
                        else if (dc < SCAR_SCI2D_IMP_DAMP_MIN_F64) dc = SCAR_SCI2D_IMP_DAMP_MIN_F64;
                        else if (dc > SCAR_SCI2D_IMP_DAMP_MAX_F64) dc = SCAR_SCI2D_IMP_DAMP_MAX_F64;
                        if (col_amax[c] > 0.0) col_amax[c] *= dc;
                    } else if (sf == 0.0f) {
                        if (col_imp_norm != NULL) col_imp_norm[c] = SCAR_SCI2D_IMP_NORM_MIN_F64;
                        if (col_amax[c] > 0.0) col_amax[c] *= SCAR_SCI2D_IMP_DAMP_MAX_F64;
                    }
                }
                weighted_ruiz_active = 1;
            } else {
                memset(col_m_q, 0, (size_t)cols * sizeof(float));
            }
        } else {
            memset(col_m_q, 0, (size_t)cols * sizeof(float));
        }
    }
    int col_first = weighted_ruiz_active
        ? 1
        : scar_sci2d_ruiz_choose_col_first_f64(row_max_a, row_min_nz, col_max_a, col_min_nz);
    if (col_first) {
        scar_sci2d_ruiz_equilibrate_axis_f64(col_amax, cols, 0, col_m_f16, col_exp2, col_m_q);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)cols;
            double rm = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (!(col_amax[c] > 0.0)) continue;
                double av = scar_scale_pow2_f64(fabs((double)scar_core_sanitize_f32(srow[c])), -(int)col_exp2[c]) /
                            (double)col_m_q[c];
                if (av > rm) rm = av;
            }
            scar_sci2d_ruiz_equilibrate_axis_f64(&rm, 1u, 1, &row_m_f16[r], &row_exp2[r], &row_m_q[r]);
        }
    } else {
        scar_sci2d_ruiz_equilibrate_axis_f64(row_amax, rows, 0, row_m_f16, row_exp2, row_m_q);
        double* col_amax2 = (double*)calloc(cols, sizeof(double));
        if (!col_amax2) goto cleanup;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (!(row_amax[r] > 0.0)) continue;
            const float* srow = src + (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                double av = scar_scale_pow2_f64(fabs((double)scar_core_sanitize_f32(srow[c])), -(int)row_exp2[r]) /
                            (double)row_m_q[r];
                if (av > col_amax2[c]) col_amax2[c] = av;
            }
        }
        scar_sci2d_ruiz_equilibrate_axis_f64(col_amax2, cols, 0, col_m_f16, col_exp2, col_m_q);
        free(col_amax2);
    }

    int need_mat_buf = (cfg->scar_rank > 0u || cfg->num_col_spikes > 0u) ? 1 : 0;
    uint32_t eff_col_spikes = 0u;
    uint32_t eff_rank = 0u;

    if (need_mat_buf) {
        x_eq = (float*)malloc((size_t)numel64 * sizeof(float));
        if (!x_eq) goto cleanup;
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)cols;
            float* drow = x_eq + (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                drow[c] = scar_ext_ruiz_apply_f32(srow[c], row_m_q[r], row_exp2[r], col_m_q[c], col_exp2[c]);
            }
        }

        /* 2. Optional additive COL_SPIKE_FP16 pre-extraction in Ruiz-equilibrated space */
        if (cfg->num_col_spikes > 0u) {
            ScarExtColScore* csc = (ScarExtColScore*)calloc(cols, sizeof(ScarExtColScore));
            if (!csc) goto cleanup;
            for (uint32_t c = 0u; c < cols; ++c) csc[c].col = c;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* erow = x_eq + (size_t)r * (size_t)cols;
                for (uint32_t c = 0u; c < cols; ++c) {
                    double v = (double)erow[c];
                    csc[c].score += v * v;
                }
            }
            qsort(csc, cols, sizeof(ScarExtColScore), scar_ext_cmp_col_score_desc);
            uint32_t k_sel = 0u;
            while (k_sel < cfg->num_col_spikes && k_sel < cols && csc[k_sel].score > 0.0) {
                ++k_sel;
            }
            if (k_sel > 0u) {
                col_sp_ids = (uint32_t*)malloc((size_t)k_sel * sizeof(uint32_t));
                col_sp_val = (uint16_t*)calloc((size_t)k_sel * (size_t)rows, sizeof(uint16_t));
                if (!col_sp_ids || !col_sp_val) { free(csc); goto cleanup; }
                for (uint32_t k = 0u; k < k_sel; ++k) col_sp_ids[k] = csc[k].col;
                qsort(col_sp_ids, k_sel, sizeof(uint32_t), scar_ext_cmp_u32_asc);
                for (uint32_t k = 0u; k < k_sel; ++k) {
                    uint32_t cid = col_sp_ids[k];
                    for (uint32_t r = 0u; r < rows; ++r) {
                        uint16_t vh = (uint16_t)scar_core_f32_to_f16_finite_bits(
                            x_eq[(size_t)r * (size_t)cols + (size_t)cid]);
                        col_sp_val[(size_t)k * (size_t)rows + (size_t)r] = vh;
                        x_eq[(size_t)r * (size_t)cols + (size_t)cid] =
                            scar_clamp_f64_to_f32((double)x_eq[(size_t)r * (size_t)cols + (size_t)cid] -
                                                  (double)scar_f16_bits_to_f32(vh));
                    }
                }
                eff_col_spikes = k_sel;
            }
            free(csc);
        }

        if (cfg->scar_rank > 0u) {
            rec_eq = (float*)calloc((size_t)numel64, sizeof(float));
            if (!rec_eq) goto cleanup;
        }
    }

    /* 3. Parallel Substrate Quantization (streaming low-RAM when !need_mat_buf) */
    ScarExtRowQuantCtx qctx;
    memset(&qctx, 0, sizeof(qctx));
    qctx.src_or_xeq        = need_mat_buf ? x_eq : src;
    qctx.src_is_raw        = need_mat_buf ? 0 : 1;
    qctx.rows              = rows;
    qctx.cols              = cols;
    qctx.bpr               = bpr;
    qctx.codec_mode        = cfg->codec_mode;
    qctx.code_stride       = code_stride;
    qctx.use_f16_sc        = use_f16_sc;
    qctx.use_e8_ms         = use_e8_ms;
    qctx.use_fwht_wide     = use_fwht_w;
    qctx.fwht_width        = fwht_w;
    qctx.row_m_q           = row_m_q;
    qctx.row_exp2          = row_exp2;
    qctx.col_m_q           = col_m_q;
    qctx.col_exp2          = col_exp2;
    qctx.out_codes         = codes;
    qctx.out_shells_opt    = shells_u16;
    qctx.out_scales_f32_opt = scales_f32;
    qctx.out_scales_f16_opt = scales_f16;
    qctx.out_rec_eq_opt    = rec_eq;
    scar_parallel_chunks_run((size_t)rows, 32u, scar_ext_quant_row_worker, &qctx);

    /* 4. Optional Residual Low-Rank Scar (unified 2-bit ternary OR INT4-B64 + optional 2-pass monotonic coupled refinement) */
    if (cfg->scar_rank > 0u) {
        gammas = (float*)calloc(cfg->scar_rank, sizeof(float));
        if (!gammas) goto cleanup;

        uint64_t ta_b64 = use_i4_scar
            ? scar_core_int4_blk64_slab_bytes(cfg->scar_rank, cols)
            : scar_op_ta_bytes(cfg->scar_rank, cols);
        uint64_t tb_b64 = use_i4_scar
            ? scar_core_int4_blk64_slab_bytes(cfg->scar_rank, rows)
            : scar_op_tb_bytes(rows, cfg->scar_rank);
        if (!scar_u64_fits_size_t(ta_b64) || !scar_u64_fits_size_t(tb_b64)) goto cleanup;
        size_t ta_b = (size_t)ta_b64;
        size_t tb_b = (size_t)tb_b64;
        ta_slab = (uint8_t*)calloc(1u, ta_b);
        tb_slab = (uint8_t*)calloc(1u, tb_b);
        if (!ta_slab || !tb_slab) goto cleanup;

        /* Keep x_eq immutable; reuse rec_eq in-place for Pass-1 lattice residual & post-scar residual (0 extra [rows*cols] allocs!) */
        for (size_t i = 0u; i < (size_t)numel64; ++i) {
            rec_eq[i] = scar_clamp_f64_to_f32((double)x_eq[i] - (double)rec_eq[i]);
        }
        int tr_rc = use_i4_scar
            ? scar_ext_extract_int4_scar_f32(rec_eq, rows, cols, cfg->scar_rank, ta_slab, tb_slab, gammas, &eff_rank)
            : scar_extract_2d_deflated_ternary_ranks_f32(
                rec_eq, NULL, NULL, rows, cols, cfg->scar_rank,
                ta_slab, tb_slab, gammas, &eff_rank, do_coupled2 ? rec_eq : NULL, NULL);
        if (tr_rc != 0) eff_rank = 0u;
        /* Note: both extractors compact ta_slab/tb_slab to eff_rank before returning! */

        if (do_coupled2 && eff_rank > 0u) {
            const double err1 = scar_ext_eval_phys_err_f64(
                rec_eq, rows, cols, row_m_q, row_exp2, col_m_q, col_exp2,
                weighted_ruiz_active ? col_imp_norm : NULL);
            uint8_t*  codes2      = (uint8_t*)calloc((size_t)num_blocks, (size_t)code_stride);
            uint16_t* shells2     = has_aux_u16 ? (uint16_t*)calloc(num_blocks, sizeof(uint16_t)) : NULL;
            float*    scales2_f32 = (!use_f16_sc) ? (float*)calloc(num_blocks, sizeof(float)) : NULL;
            uint16_t* scales2_f16 = use_f16_sc ? (uint16_t*)calloc(num_blocks, sizeof(uint16_t)) : NULL;
            uint8_t*  ta2         = (uint8_t*)calloc(1u, ta_b);
            uint8_t*  tb2         = (uint8_t*)calloc(1u, tb_b);
            float*    gammas2     = (float*)calloc(cfg->scar_rank, sizeof(float));
            if (!codes2 || (has_aux_u16 && !shells2) ||
                (!use_f16_sc && !scales2_f32) || (use_f16_sc && !scales2_f16) ||
                !ta2 || !tb2 || !gammas2) {
                free(gammas2); free(tb2); free(ta2);
                free(scales2_f16); free(scales2_f32); free(shells2); free(codes2);
                goto cleanup;
            }
            ScarSci2DPass2ResCtx p2_ctx;
            p2_ctx.x_eq        = x_eq;
            p2_ctx.x_fit       = rec_eq;
            p2_ctx.ta_buf      = ta_slab;
            p2_ctx.tb_buf      = tb_slab;
            p2_ctx.gamma_ranks = gammas;
            p2_ctx.rows        = rows;
            p2_ctx.cols        = cols;
            p2_ctx.eff_rank    = eff_rank;
            p2_ctx.use_i4_scar = use_i4_scar;
            scar_parallel_chunks_run((size_t)rows, 32u, scar_sci2d_pass2_res_row_worker, &p2_ctx);

            qctx.src_or_xeq          = rec_eq;
            qctx.src_is_raw          = 0;
            qctx.out_codes           = codes2;
            qctx.out_shells_opt      = shells2;
            qctx.out_scales_f32_opt  = scales2_f32;
            qctx.out_scales_f16_opt  = scales2_f16;
            qctx.out_rec_eq_opt      = rec_eq;
            scar_parallel_chunks_run((size_t)rows, 32u, scar_ext_quant_row_worker, &qctx);

            for (size_t i = 0u; i < (size_t)numel64; ++i) {
                rec_eq[i] = scar_clamp_f64_to_f32((double)x_eq[i] - (double)rec_eq[i]);
            }
            uint32_t eff_rank2 = 0u;
            int tr2_rc = use_i4_scar
                ? scar_ext_extract_int4_scar_f32(rec_eq, rows, cols, cfg->scar_rank, ta2, tb2, gammas2, &eff_rank2)
                : scar_extract_2d_deflated_ternary_ranks_f32(
                    rec_eq, NULL, NULL, rows, cols, cfg->scar_rank,
                    ta2, tb2, gammas2, &eff_rank2, rec_eq, NULL);
            if (tr2_rc == 0) {
                const double err2 = scar_ext_eval_phys_err_f64(
                    rec_eq, rows, cols, row_m_q, row_exp2, col_m_q, col_exp2,
                    weighted_ruiz_active ? col_imp_norm : NULL);
                if (scar_isfinite_f64(err1) && scar_isfinite_f64(err2) && err2 < err1) {
                    uint8_t*  tmp_c = codes;      codes      = codes2;      codes2      = tmp_c;
                    uint16_t* tmp_s = shells_u16; shells_u16 = shells2;     shells2     = tmp_s;
                    float*    tmp_f = scales_f32; scales_f32 = scales2_f32; scales2_f32 = tmp_f;
                    uint16_t* tmp_h = scales_f16; scales_f16 = scales2_f16; scales2_f16 = tmp_h;
                    uint8_t*  tmp_a = ta_slab;    ta_slab    = ta2;         ta2         = tmp_a;
                    uint8_t*  tmp_b = tb_slab;    tb_slab    = tb2;         tb2         = tmp_b;
                    float*    tmp_g = gammas;     gammas     = gammas2;     gammas2     = tmp_g;
                    eff_rank = eff_rank2;
                }
            }
            free(gammas2); free(tb2); free(ta2);
            free(scales2_f16); free(scales2_f32); free(shells2); free(codes2);
        }
    }

    /* 5. Seal & Self-Validate via scar_sci2d_pack_precomputed_to_buf (Law-1 + Dual CRC32) */
    uint32_t final_subflags = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ
        | (use_f16_sc ? SCAR_SCI2D_SUBFLAG_FP16_SCALES : 0u)
        | (use_e8_ms ? SCAR_SCI2D_SUBFLAG_E8_MULTISHELL : 0u)
        | (use_fwht_w ? SCAR_SCI2D_SUBFLAG_FWHT_WIDE : 0u)
        | ((eff_rank > 0u) ? SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA : 0u)
        | ((eff_rank > 0u && use_i4_scar) ? SCAR_SCI2D_SUBFLAG_INT4_SCAR : 0u)
        | ((eff_col_spikes > 0u) ? SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16 : 0u);

    ScarSci2DPrecomputedSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.rows               = rows;
    spec.cols               = cols;
    spec.codec_mode         = cfg->codec_mode;
    spec.subflags2d         = final_subflags;
    spec.scar_rank          = eff_rank;
    spec.row_m_f16          = row_m_f16;
    spec.row_exp2           = row_exp2;
    spec.col_m_f16          = col_m_f16;
    spec.col_exp2           = col_exp2;
    spec.codes_u8           = codes;
    spec.e8_shells_u16      = shells_u16;
    spec.block_scales       = use_f16_sc ? (const void*)scales_f16 : (const void*)scales_f32;
    spec.gamma_ranks        = (eff_rank > 0u) ? gammas : NULL;
    spec.ta_slab            = (eff_rank > 0u) ? ta_slab : NULL;
    spec.tb_slab            = (eff_rank > 0u) ? tb_slab : NULL;
    spec.num_col_spikes     = eff_col_spikes;
    spec.col_spike_ids      = col_sp_ids;
    spec.col_spike_vals_f16 = col_sp_val;

    out_len = scar_sci2d_pack_precomputed_to_buf(&spec, dst, dst_cap);

cleanup:
    free(tb_slab); free(ta_slab); free(gammas);
    free(col_sp_val); free(col_sp_ids);
    free(rec_eq); free(x_eq);
    free(scales_f16); free(scales_f32); free(shells_u16); free(codes);
    free(col_imp_norm);
    free(col_amax); free(col_m_q); free(col_exp2); free(col_m_f16);
    free(row_amax); free(row_m_q); free(row_exp2); free(row_m_f16);
    return out_len;
}

/* ============================================================================
 * 7. ScarBlockViewV6 Zero-Copy Bind (Law 1 Order + Full Fail-Closed Validation)
 * ============================================================================ */

int scar_block_view_v6_bind(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarBlockViewV6* out_view
) {
    if (base == NULL || out_view == NULL || byte_len < 128u) return -1;
#if SIZE_MAX > UINT32_MAX
    if (byte_len > (size_t)UINT32_MAX) return -1;
#endif
    scar_sci_ensure_luts();
    memset(out_view, 0, sizeof(*out_view));

    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARv6\0\0", 8u) != 0 || hdr.version != 6u) return -1;
    uint32_t code_stride_u32 = scar_core_sci2d_code_stride(hdr.codec_mode);
    if (code_stride_u32 == 0u) return -1;
    if (scar_crc32_compute(base, 60u, 0u) != hdr.hdr_crc32) return -1;
    if (verify_crc && scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != hdr.payload_crc32) return -1;
    if ((hdr.flags & SCAR_V6_FLAG_2D_SCAR) == 0u ||
        (hdr.flags & SCAR_V6_FLAG_HAS_EXP2E) == 0u ||
        (hdr.flags & ~0x001Fu) != 0u ||
        hdr.global_scale_2e != 1.0f ||
        !scar_isfinite_f32(hdr.max_rel_err) || hdr.max_rel_err < 0.0f) return -1;

    ScarV6Scar2DHeader h2;
    memcpy(&h2, base + 64u, sizeof(h2));
    if (memcmp(h2.magic2d, "SC2DSCAR", 8u) != 0 || h2.version2d != 2u) return -1;
    if (h2.rows == 0u || h2.cols == 0u || h2.cols > UINT32_MAX - 63u || h2.scar_rank > 64u) return -1;
    if (!scar_isfinite_f32(h2.gamma_scar) || h2.gamma_scar < 0.0f) return -1;

    uint64_t numel64 = (uint64_t)h2.rows * (uint64_t)h2.cols;
    if (numel64 != (uint64_t)hdr.orig_numel ||
        numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float)) return -1;
    uint32_t subflags = h2.reserved[0];
    if ((subflags & ~SCAR_SCI2D_SUBFLAG_KNOWN_MASK) != 0u) return -1;

    uint64_t expect_padded64 = SCAR_ALIGN64_U64(h2.cols);
    if (expect_padded64 > (uint64_t)UINT32_MAX || (uint64_t)h2.reserved[1] != expect_padded64) return -1;
    uint32_t padded_cols = (uint32_t)expect_padded64;
    uint32_t bpr = padded_cols >> 6;
    if ((uint64_t)h2.rows * (uint64_t)bpr != (uint64_t)hdr.num_blocks) return -1;

    out_view->base_ptr = base;
    out_view->byte_len = byte_len;
    out_view->hdr = hdr;
    out_view->hdr2d = h2;
    out_view->is_2d = 1;
    out_view->rows = h2.rows;
    out_view->cols = h2.cols;
    out_view->padded_cols = padded_cols;
    out_view->blocks_per_row = bpr;
    out_view->subflags2d = subflags;
    out_view->fwht_width = 64u;

    /* Strict subflag consistency (M1 / BUG-11 / CH-6c / Route 1 / Twisted-E8) */
    if ((subflags & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        if ((hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8 && hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4) ||
            subflags != SCAR_SCI2D_SUBFLAG_RAW_BYPASS || h2.scar_rank != 0u || hdr.num_spikes != 0u ||
            (hdr.flags & (SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_NAN_MASK |
                          SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_NEG_ZERO_MASK)) != 0u ||
            h2.gamma_scar != 0.0f ||
            hdr.scales_offset != 0u || hdr.masks_offset != 0u || hdr.spikes_offset != 0u ||
            h2.deq_offset != 0u || h2.ta_offset != 0u || h2.tb_offset != 0u ||
            h2.reserved[2] != 0u || h2.reserved[3] != 0u || h2.reserved[4] != 0u || h2.reserved[5] != 0u) {
            return -1;
        }
        uint64_t raw_bytes = numel64 * 4ULL;
        if (hdr.codes_offset != 128u || SCAR_ALIGN64_U64(raw_bytes) != (uint64_t)(byte_len - 128u)) return -1;
        out_view->raw_bypass_f32 = base + hdr.codes_offset;
        return 0;
    }

    int has_row_spike = ((subflags & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u) ? 1 : 0;
    int has_col_spike = ((subflags & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) != 0u) ? 1 : 0;
    int has_f16_sc    = ((subflags & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 1 : 0;
    int has_e8_ms     = ((subflags & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    int is_twisted    = scar_core_sci2d_is_twisted_e8(hdr.codec_mode);
    int is_e8h        = scar_core_sci2d_is_e8h(hdr.codec_mode);
    int is_e8h10      = scar_core_sci2d_is_e8h10(hdr.codec_mode);
    int has_aux_u16   = scar_core_sci2d_has_aux_u16(hdr.codec_mode, subflags);
    int has_i4_scar   = ((subflags & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    int has_fwht_wide = ((subflags & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;
    int has_adapt_d4  = ((subflags & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u) ? 1 : 0;
    int has_blk_mean  = ((subflags & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u) ? 1 : 0;
    int has_tile512   = ((subflags & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0u) ? 1 : 0;

    if ((subflags & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0u) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA) != 0u) != (h2.scar_rank > 0u)) return -1;
    if (has_row_spike && has_col_spike) return -1;
    if ((has_row_spike || has_col_spike) != (hdr.num_spikes > 0u)) return -1;
    if (has_row_spike != (((hdr.flags & SCAR_V6_FLAG_F32_SPIKE) != 0u) ? 1 : 0)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u) != ((hdr.flags & SCAR_V6_FLAG_ZERO_MASK) != 0u)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) != ((hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u)) return -1;
    if (has_adapt_d4 && hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4) return -1;
    if (has_f16_sc && (has_adapt_d4 || has_blk_mean)) return -1;
    if (has_e8_ms && (hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8 || has_adapt_d4)) return -1;
    if ((is_twisted || is_e8h || is_e8h10) && (subflags & ~SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK) != 0u) {
        return -1;
    }
    if (is_e8h10 && !has_fwht_wide) {
        return -1;
    }
    if (has_tile512) {
        if (!has_f16_sc || (subflags & ~SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK) != 0u ||
            scar_core_sci2d_fwht_wide_width(h2.cols) == 0u) {
            return -1;
        }
    }
    if (has_i4_scar && h2.scar_rank == 0u) return -1;
    if (has_fwht_wide) {
        if ((subflags & (SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR | SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK |
                         SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK | SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK |
                         SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16)) != 0u) {
            return -1;
        }
        uint32_t fw = scar_core_sci2d_fwht_wide_width(h2.cols);
        if (fw == 0u) return -1;
        out_view->fwht_width = fw;
    }
    if (has_col_spike && hdr.num_spikes > h2.cols) return -1;

    /* Law 1 Phase A: Collect ALL spans & verify bounds + disjointness BEFORE reading payload contents! */
    ScarSpan64 spans[16];
    size_t n_spans = 0u;
    spans[n_spans++] = (ScarSpan64){0ULL, 128ULL};

    uint64_t deq_bytes = ((uint64_t)h2.rows + (uint64_t)h2.cols) * 4ULL;
    if ((h2.deq_offset & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)h2.deq_offset, deq_bytes, (uint64_t)byte_len)) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)h2.deq_offset, (uint64_t)h2.deq_offset + deq_bytes};

    uint32_t gamma_off = h2.reserved[2];
    if (h2.scar_rank > 0u) {
        uint64_t gamma_bytes = (uint64_t)h2.scar_rank * 4ULL;
        uint64_t ta_bytes = has_i4_scar
            ? scar_core_int4_blk64_slab_bytes(h2.scar_rank, h2.cols)
            : scar_op_ta_bytes(h2.scar_rank, h2.cols);
        uint64_t tb_bytes = has_i4_scar
            ? scar_core_int4_blk64_slab_bytes(h2.scar_rank, h2.rows)
            : scar_op_tb_bytes(h2.rows, h2.scar_rank);
        if ((gamma_off & 63u) != 0u || (h2.ta_offset & 63u) != 0u || (h2.tb_offset & 63u) != 0u) return -1;
        if (!scar_range_in_bounds_u64((uint64_t)gamma_off, gamma_bytes, (uint64_t)byte_len)) return -1;
        if (!scar_range_in_bounds_u64((uint64_t)h2.ta_offset, ta_bytes, (uint64_t)byte_len)) return -1;
        if (!scar_range_in_bounds_u64((uint64_t)h2.tb_offset, tb_bytes, (uint64_t)byte_len)) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)gamma_off, (uint64_t)gamma_off + gamma_bytes};
        spans[n_spans++] = (ScarSpan64){(uint64_t)h2.ta_offset, (uint64_t)h2.ta_offset + ta_bytes};
        spans[n_spans++] = (ScarSpan64){(uint64_t)h2.tb_offset, (uint64_t)h2.tb_offset + tb_bytes};
    } else if (gamma_off != 0u || h2.ta_offset != 0u || h2.tb_offset != 0u || h2.gamma_scar != 0.0f) {
        return -1;
    }

    uint64_t raw_codes_bytes = (uint64_t)hdr.num_blocks * (uint64_t)code_stride_u32;
    uint64_t shells_rel_off  = SCAR_ALIGN64_U64(raw_codes_bytes);
    uint64_t codes_bytes     = has_aux_u16 ? (shells_rel_off + (uint64_t)hdr.num_blocks * 2ULL) : raw_codes_bytes;
    uint64_t scale_elem_sz   = has_f16_sc ? 2ULL : 4ULL;
    uint64_t num_scales64    = scar_core_sci2d_num_scales_u64((uint64_t)hdr.num_blocks, subflags);
    uint64_t bm_rel_off = num_scales64 * scale_elem_sz + (has_adapt_d4 ? (256ULL * 16ULL) : 0ULL);
    uint64_t scales_bytes = bm_rel_off + (has_blk_mean ? ((uint64_t)hdr.num_blocks * 2ULL) : 0ULL);
    if ((hdr.codes_offset & 63u) != 0u || (hdr.scales_offset & 63u) != 0u) return -1;
    if (has_aux_u16 && ((uint64_t)hdr.codes_offset + shells_rel_off > (uint64_t)UINT32_MAX)) return -1;
    if (has_blk_mean && ((uint64_t)hdr.scales_offset + bm_rel_off > (uint64_t)UINT32_MAX)) return -1;
    if (!scar_range_in_bounds_u64((uint64_t)hdr.codes_offset, codes_bytes, (uint64_t)byte_len)) return -1;
    if (!scar_range_in_bounds_u64((uint64_t)hdr.scales_offset, scales_bytes, (uint64_t)byte_len)) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.codes_offset, (uint64_t)hdr.codes_offset + codes_bytes};
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.scales_offset, (uint64_t)hdr.scales_offset + scales_bytes};

    uint32_t dir_words = (uint32_t)(((uint64_t)hdr.num_blocks + 63ULL) >> 6);
    uint32_t zm_active = 0u, nz_active = 0u, nan_active = 0u;
    uint32_t zoff = h2.reserved[3], noff = h2.reserved[4], soff = h2.reserved[5];
    uint32_t nan_off = ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) ? hdr.masks_offset : 0u;

    if ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u) {
        if (scar_popcnt_validate_section(base, byte_len, zoff, dir_words, hdr.num_blocks, &zm_active, spans, &n_spans) != 0) return -1;
    } else if (zoff != 0u) {
        return -1;
    }

    if ((subflags & SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK) != 0u) {
        if (scar_popcnt_validate_section(base, byte_len, noff, dir_words, hdr.num_blocks, &nz_active, spans, &n_spans) != 0) return -1;
    } else if (noff != 0u) {
        return -1;
    }

    if ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) {
        if (scar_popcnt_validate_section(base, byte_len, nan_off, dir_words, hdr.num_blocks, &nan_active, spans, &n_spans) != 0) return -1;
    } else if (hdr.masks_offset != zoff) {
        return -1;
    }

    uint64_t offs_aligned = 0ULL;
    if (has_row_spike) {
        if (hdr.spikes_offset != soff) return -1;
        offs_aligned = SCAR_ALIGN64_U64(((uint64_t)h2.rows + 1ULL) * 4ULL);
        uint64_t sp_bytes = offs_aligned + (uint64_t)hdr.num_spikes * sizeof(ScarSci2DSpikeEntry);
        if ((soff & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)soff, sp_bytes, (uint64_t)byte_len)) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)soff, (uint64_t)soff + sp_bytes};
    } else if (has_col_spike) {
        if (hdr.spikes_offset != soff) return -1;
        offs_aligned = scar_core_col_spike_vals_rel_off(hdr.num_spikes);
        uint64_t vals_bytes = (uint64_t)hdr.num_spikes * (uint64_t)h2.rows * 2ULL;
        uint64_t sp_bytes = offs_aligned + vals_bytes;
        if ((soff & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)soff, sp_bytes, (uint64_t)byte_len)) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)soff, (uint64_t)soff + sp_bytes};
    } else if (soff != 0u || hdr.spikes_offset != 0u) {
        return -1;
    }

    if (n_spans > 16u || !scar_spans64_verify_disjoint(spans, n_spans)) return -1;

    /* Law 1 Phase B: Deep Payload Integrity Verification (Alignment-Safe const uint8_t* / CHG-03) */
    const uint8_t* p_deq = base + h2.deq_offset;
    out_view->row_m_f16 = p_deq;
    out_view->row_exp2  = p_deq + (size_t)h2.rows * 2u;
    out_view->col_m_f16 = p_deq + (size_t)h2.rows * 4u;
    out_view->col_exp2  = p_deq + (size_t)h2.rows * 4u + (size_t)h2.cols * 2u;

    for (uint32_t r = 0u; r < h2.rows; ++r) {
        if (scar_decode_bilateral_equilibration_2e_f16(
                scar_ld_u16(p_deq + (size_t)r * 2u),
                scar_ld_i16(p_deq + (size_t)h2.rows * 2u + (size_t)r * 2u),
                NULL) != 0) return -1;
    }
    for (uint32_t c = 0u; c < h2.cols; ++c) {
        if (scar_decode_bilateral_equilibration_2e_f16(
                scar_ld_u16(p_deq + (size_t)h2.rows * 4u + (size_t)c * 2u),
                scar_ld_i16(p_deq + (size_t)h2.rows * 4u + (size_t)h2.cols * 2u + (size_t)c * 2u),
                NULL) != 0) return -1;
    }

    if (h2.scar_rank > 0u) {
        out_view->gamma_ranks = base + gamma_off;
        out_view->ta_2bit = base + h2.ta_offset;
        out_view->tb_2bit = base + h2.tb_offset;
        for (uint32_t k = 0u; k < h2.scar_rank; ++k) {
            float gk = scar_ld_f32(base + gamma_off + (size_t)k * 4u);
            if (!scar_isfinite_f32(gk) || gk < 0.0f) return -1;
        }
        if (has_i4_scar) {
            if (scar_validate_int4_blk64_slab(out_view->ta_2bit, h2.scar_rank, h2.cols) != 0 ||
                scar_validate_int4_blk64_slab(out_view->tb_2bit, h2.scar_rank, h2.rows) != 0) {
                return -1;
            }
        } else {
            if (scar_ternary_matrix_validate_2bit(out_view->ta_2bit, h2.scar_rank, h2.cols) != 0 ||
                scar_ternary_matrix_validate_2bit(out_view->tb_2bit, h2.rows, h2.scar_rank) != 0) {
                return -1;
            }
        }
    }

    out_view->codes_u8 = base + hdr.codes_offset;
    if (has_aux_u16) {
        out_view->e8_shells_u16 = base + hdr.codes_offset + (size_t)shells_rel_off;
    }
    if (has_e8_ms || is_twisted) {
        if (scar_e8_ms_validate_codes_le240(out_view->codes_u8, (size_t)raw_codes_bytes) != 0) return -1;
    }
    if (hdr.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        for (uint64_t i = 0ULL; i < raw_codes_bytes; ++i) {
            if (!scar_core_int4_byte_sym_valid(out_view->codes_u8[i])) return -1;
        }
    }

    out_view->block_scales = base + hdr.scales_offset;
    if (has_blk_mean) {
        out_view->block_means_f16 = base + hdr.scales_offset + (size_t)bm_rel_off;
    }
    for (uint32_t b = 0u; b < hdr.num_blocks; ++b) {
        int is_g0 = 0;
        if (!has_tile512 || (b & 7u) == 0u) {
            const uint32_t sidx = scar_core_sci2d_scale_idx(b, subflags);
            if (has_f16_sc) {
                uint16_t sh = scar_ld_u16(base + hdr.scales_offset + (size_t)sidx * 2u);
                if ((sh & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK) return -1; /* Reject NaN / +-Inf */
                if ((sh & SCAR_FP16_SIGN_MASK) != 0u) {
                    if (sh != SCAR_SCI2D_G0_SCALE_F16_SENTINEL) return -1;
                    is_g0 = 1;
                }
            } else {
                float s = scar_ld_f32(base + hdr.scales_offset + (size_t)sidx * 4u);
                if (!scar_isfinite_f32(s) || (s < 0.0f && s != SCAR_SCI2D_G0_SCALE_SENTINEL)) return -1;
                if (s < 0.0f) is_g0 = 1;
            }
            if (is_g0 && (has_fwht_wide || has_tile512)) return -1; /* Coupled-block modes forbid G0 short-circuit */
        }
        if (has_e8_ms) {
            uint16_t sh16 = scar_ld_u16(out_view->e8_shells_u16 + (size_t)b * 2u);
            const uint8_t* c8 = out_view->codes_u8 + (size_t)b * 8u;
            if (is_g0) {
                if (sh16 != 0u) return -1;
                for (uint32_t o = 0u; o < 8u; ++o) {
                    if (c8[o] != 0u) return -1;
                }
            } else {
                for (uint32_t o = 0u; o < 8u; ++o) {
                    if (c8[o] == 0u && scar_core_e8_ms_unpack_octad((uint32_t)sh16, o) != 0u) return -1;
                }
            }
        } else if (is_twisted) {
            const uint8_t* cb_p = out_view->codes_u8 + (size_t)b * (size_t)code_stride_u32;
            const int has_rot = scar_core_sci2d_has_rot_sel_u16(hdr.codec_mode);
            uint16_t rot16 = has_rot
                ? scar_ld_u16(out_view->e8_shells_u16 + (size_t)b * 2u) : 0u;
            if (is_g0) {
                if (rot16 != 0u) return -1;
                for (uint32_t k = 0u; k < code_stride_u32; ++k) {
                    if (cb_p[k] != 0u) return -1;
                }
            } else if (has_rot) {
                for (uint32_t o = 0u; o < 8u; ++o) {
                    if (!scar_core_sci2d_twisted_rot_active(hdr.codec_mode, (uint32_t)cb_p[o], (uint32_t)cb_p[8u + o]) &&
                        scar_core_e8_ms_unpack_octad((uint32_t)rot16, o) != 0u) {
                        return -1;
                    }
                }
            }
        } else if (is_e8h) {
            const uint8_t* cb_p = out_view->codes_u8 + (size_t)b * 12u;
            const int is_holo4  = (hdr.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
            uint16_t rot16 = is_holo4
                ? scar_ld_u16(out_view->e8_shells_u16 + (size_t)b * 2u) : 0u;
            if (is_g0) {
                if (rot16 != 0u) return -1;
                for (uint32_t k = 0u; k < 12u; ++k) {
                    if (cb_p[k] != 0u) return -1;
                }
            } else {
                for (uint32_t o = 0u; o < 8u; ++o) {
                    if (cb_p[o] == 0u) {
                        uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)cb_p[8u + (o >> 1)], o);
                        if (h4 != 0u) return -1;
                        if (is_holo4 && scar_core_e8_ms_unpack_octad((uint32_t)rot16, o) != 0u) return -1;
                    }
                }
            }
        } else if (is_e8h10) {
            if (is_g0) return -1;
            const uint8_t* cb_p = out_view->codes_u8 + (size_t)b * 12u;
            uint16_t hi16 = scar_ld_u16(out_view->e8_shells_u16 + (size_t)b * 2u);
            for (uint32_t o = 0u; o < 8u; ++o) {
                uint32_t oi = scar_core_e8h10_unpack_oi((uint32_t)cb_p[o], (uint32_t)hi16, o);
                if (oi > SCAR_E8H10_MAX_ORBIT) return -1;
                if (oi == 0u) {
                    uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)cb_p[8u + (o >> 1)], o);
                    if (h4 != 0u) return -1;
                }
            }
        }
        if (has_blk_mean) {
            uint16_t mh = scar_ld_u16(out_view->block_means_f16 + (size_t)b * 2u);
            if ((mh & 0x7C00u) == 0x7C00u) return -1; /* Reject NaN / +-Inf fp16 mean */
            if (is_g0 && (mh & 0x7FFFu) != 0u) return -1; /* Gate G0 block must have zero mean */
        }
    }
    if (has_adapt_d4) {
        const uint8_t* lut_p = base + hdr.scales_offset + (size_t)hdr.num_blocks * 4u;
        out_view->d4_lut256 = lut_p;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (scar_ld_f32(lut_p + (size_t)i * 4u) != 0.0f) return -1; /* Vacuum slot must be 0 */
        }
        for (uint32_t i = 0u; i < 256u * 4u; ++i) {
            if (!scar_isfinite_f32(scar_ld_f32(lut_p + (size_t)i * 4u))) return -1;
        }
    }

    if (zm_active > 0u) {
        if (scar_popcnt_validate_dir_strict(base + zoff, dir_words, zm_active, hdr.num_blocks) != 0) return -1;
        out_view->zmask_active_cnt = zm_active;
        out_view->zmask_dir_u64 = base + zoff + 8u;
        out_view->zmask_words_u64 = base + zoff + 8u + (size_t)dir_words * 8u;
        out_view->zmask_prefix_u32 = base + zoff + 8u + (size_t)dir_words * 8u + (size_t)zm_active * 8u;
    }

    if (nz_active > 0u) {
        if (scar_popcnt_validate_dir_strict(base + noff, dir_words, nz_active, hdr.num_blocks) != 0) return -1;
        out_view->nzero_active_cnt = nz_active;
        out_view->nzero_dir_u64 = base + noff + 8u;
        out_view->nzero_words_u64 = base + noff + 8u + (size_t)dir_words * 8u;
        out_view->nzero_prefix_u32 = base + noff + 8u + (size_t)dir_words * 8u + (size_t)nz_active * 8u;
    }

    if (nan_active > 0u) {
        if (scar_popcnt_validate_dir_strict(base + nan_off, dir_words, nan_active, hdr.num_blocks) != 0) return -1;
        out_view->nan_active_cnt = nan_active;
        out_view->nan_dir_u64 = base + nan_off + 8u;
        out_view->nan_words_u64 = base + nan_off + 8u + (size_t)dir_words * 8u;
        out_view->nan_prefix_u32 = base + nan_off + 8u + (size_t)dir_words * 8u + (size_t)nan_active * 8u;
        /* Law-1 per-block bitmask validation: non-zero word, zero trailing padding lanes, disjoint from zmask/nzero */
        uint32_t nan_slot = 0u;
        for (uint32_t nw = 0u; nw < dir_words; ++nw) {
            uint64_t ndw = scar_ld_u64(out_view->nan_dir_u64 + (size_t)nw * 8u);
            while (ndw != 0ULL) {
                uint32_t nb = (uint32_t)__builtin_ctzll(ndw);
                ndw &= (ndw - 1ULL);
                uint32_t nblk = (nw << 6) + nb;
                if (nblk >= hdr.num_blocks || nan_slot >= nan_active) return -1;
                uint64_t nm_w = scar_ld_u64(out_view->nan_words_u64 + (size_t)nan_slot * 8u);
                ++nan_slot;
                if (nm_w == 0ULL) return -1;
                uint32_t ncb = nblk % bpr;
                uint32_t nc0 = ncb << 6;
                uint32_t nvalid = (nc0 + 64u <= h2.cols) ? 64u : (h2.cols - nc0);
                if (nvalid < 64u && (nm_w & ~((1ULL << nvalid) - 1ULL)) != 0ULL) return -1;
                uint64_t zm_w = scar_popcnt_prefix_lookup(out_view->zmask_dir_u64, out_view->zmask_prefix_u32,
                                                          out_view->zmask_words_u64, dir_words,
                                                          out_view->zmask_active_cnt, nblk);
                uint64_t nzm_w = scar_popcnt_prefix_lookup(out_view->nzero_dir_u64, out_view->nzero_prefix_u32,
                                                           out_view->nzero_words_u64, dir_words,
                                                           out_view->nzero_active_cnt, nblk);
                if ((nm_w & (zm_w | nzm_w)) != 0ULL) return -1;
            }
        }
        if (nan_slot != nan_active) return -1;
    }

    if (has_row_spike) {
        const uint8_t* p_offs = base + soff;
        const uint8_t* p_ent = base + soff + (size_t)offs_aligned;
        out_view->row_spike_offsets = p_offs;
        out_view->row_spikes = p_ent;
        if (scar_ld_u32(p_offs) != 0u || scar_ld_u32(p_offs + (size_t)h2.rows * 4u) != hdr.num_spikes) return -1;
        /* C1 fix: Validate monotonic row offsets AND strictly increasing row_col_idx < cols per row! */
        for (uint32_t r = 0u; r < h2.rows; ++r) {
            uint32_t lo = scar_ld_u32(p_offs + (size_t)r * 4u);
            uint32_t hi = scar_ld_u32(p_offs + (size_t)(r + 1u) * 4u);
            if (lo > hi || hi > hdr.num_spikes) return -1;
            uint32_t prev_col = 0u;
            for (uint32_t i = lo; i < hi; ++i) {
                ScarSci2DSpikeEntry e = scar_ld_spike(p_ent, i);
                if (e.row_col_idx >= h2.cols) return -1;
                if (i > lo && e.row_col_idx <= prev_col) return -1;
                prev_col = e.row_col_idx;
            }
        }
    } else if (has_col_spike) {
        const uint8_t* p_ids  = base + soff;
        const uint8_t* p_vals = base + soff + (size_t)offs_aligned;
        out_view->col_spike_ids      = p_ids;
        out_view->col_spike_vals_f16 = p_vals;
        uint32_t prev_cid = 0u;
        for (uint32_t k = 0u; k < hdr.num_spikes; ++k) {
            uint32_t cid = scar_ld_u32(p_ids + (size_t)k * 4u);
            if (cid >= h2.cols) return -1;
            if (k > 0u && cid <= prev_cid) return -1;
            prev_cid = cid;
        }
        uint64_t n_vals = (uint64_t)hdr.num_spikes * (uint64_t)h2.rows;
        for (uint64_t vi = 0ULL; vi < n_vals; ++vi) {
            uint16_t vh = scar_ld_u16(p_vals + (size_t)(vi * 2ULL));
            if ((vh & 0x7C00u) == 0x7C00u) return -1; /* Reject NaN / +-Inf */
        }
    }

    return 0;
}

int scar_block_view_v6_bind_mmap(
    const ScarMmapView* mmap_view,
    int verify_crc,
    ScarBlockViewV6* out_view
) {
    if (mmap_view == NULL || mmap_view->base_ptr == NULL) return -1;
    int rc = scar_block_view_v6_bind((const uint8_t*)mmap_view->base_ptr, mmap_view->byte_len, verify_crc, out_view);
    if (rc == 0) {
        out_view->is_mmap_page_backed = 1;
    }
    return rc;
}

static void scar_sci2d_decode_raw_lattice64(
    const ScarBlockViewV6* view,
    uint32_t blk,
    float lat[64]
) {
    if (view->hdr.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
        const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
        const uint8_t* c8 = view->codes_u8 + (size_t)blk * 8u;
        uint16_t sh16 = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u && view->e8_shells_u16 != NULL)
                            ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
        int is_ms = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
        for (uint32_t o = 0u; o < 8u; ++o) {
            const float* cw = e8_lut[c8[o]];
            float smul = (is_ms && c8[o] != 0u)
                ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, o))
                : 1.0f;
            for (uint32_t j = 0u; j < 8u; ++j) lat[o * 8u + j] = cw[j] * smul;
        }
    } else if (view->hdr.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        const uint8_t* c32 = view->codes_u8 + (size_t)blk * 32u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            uint8_t b = c32[j >> 1];
            int32_t q = scar_core_int4_unpack_nibble_i32((j & 1u) ? ((uint32_t)b >> 4u) : (uint32_t)b);
            lat[j] = (float)q;
        }
    } else if (scar_core_sci2d_is_twisted_e8(view->hdr.codec_mode) != 0) {
        const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
        const uint32_t c_stride  = scar_core_sci2d_code_stride(view->hdr.codec_mode);
        const uint8_t* cb        = view->codes_u8 + (size_t)blk * (size_t)c_stride;
        const int has_rot        = scar_core_sci2d_has_rot_sel_u16(view->hdr.codec_mode);
        const int is_triple      = (view->hdr.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
        const uint16_t rot16     = (has_rot && view->e8_shells_u16 != NULL)
            ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
        for (uint32_t o = 0u; o < 8u; ++o) {
            uint8_t c1 = cb[o];
            uint8_t c2 = cb[8u + o];
            uint8_t c3 = is_triple ? cb[16u + o] : 0u;
            uint32_t m2 = scar_core_e8_ms_unpack_octad((uint32_t)rot16, o);
            scar_ext_twisted_decode_octad_f32(e8_lut, view->hdr.codec_mode, c1, c2, c3, m2, lat + (size_t)o * 8u);
        }
    } else if (scar_core_sci2d_is_e8h(view->hdr.codec_mode) != 0) {
        const uint8_t* cb    = view->codes_u8 + (size_t)blk * 12u;
        const int is_holo4   = (view->hdr.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
        const uint16_t rot16 = (is_holo4 && view->e8_shells_u16 != NULL)
            ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
        for (uint32_t o = 0u; o < 8u; ++o) {
            uint8_t oi  = cb[o];
            uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)cb[8u + (o >> 1)], o);
            uint32_t rm = scar_core_e8_ms_unpack_octad((uint32_t)rot16, o);
            scar_core_e8h_decode_octad_f32((uint32_t)oi, h4, rm, lat + (size_t)o * 8u);
        }
    } else if (scar_core_sci2d_is_e8h10(view->hdr.codec_mode) != 0) {
        const uint16_t* e8h10_orbs = scar_get_canonical_e8h10_orbits_u16();
        const uint8_t* cb   = view->codes_u8 + (size_t)blk * 12u;
        const uint16_t hi16 = (view->e8_shells_u16 != NULL)
            ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
        for (uint32_t o = 0u; o < 8u; ++o) {
            uint32_t oi = scar_core_e8h10_unpack_oi((uint32_t)cb[o], (uint32_t)hi16, o);
            uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)cb[8u + (o >> 1)], o);
            uint32_t pk = (oi <= SCAR_E8H10_MAX_ORBIT) ? (uint32_t)e8h10_orbs[oi] : 0xFFFFu;
            scar_core_e8h10_decode_pack_octad_f32(pk, h4, lat + (size_t)o * 8u);
        }
    } else if (view->hdr.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
        const uint8_t* d4_base = view->d4_lut256;
        const uint8_t* c16 = view->codes_u8 + (size_t)blk * 16u;
        for (int t = 0; t < 16; ++t) {
            if (d4_base != NULL) {
                const uint8_t* cp = d4_base + (size_t)c16[t] * 16u;
                lat[t * 4 + 0] = scar_ld_f32(cp + 0u);
                lat[t * 4 + 1] = scar_ld_f32(cp + 4u);
                lat[t * 4 + 2] = scar_ld_f32(cp + 8u);
                lat[t * 4 + 3] = scar_ld_f32(cp + 12u);
            } else {
                const float* cw = g_sci_d4_lut[c16[t]];
                lat[t * 4 + 0] = cw[0];
                lat[t * 4 + 1] = cw[1];
                lat[t * 4 + 2] = cw[2];
                lat[t * 4 + 3] = cw[3];
            }
        }
    } else {
        memset(lat, 0, 64u * sizeof(float));
    }
}

static void scar_sci2d_apply_col_spikes_slice(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t c0,
    uint32_t valid,
    float* out_slice
) {
    if (view->col_spike_ids == NULL || view->col_spike_vals_f16 == NULL || view->hdr.num_spikes == 0u) return;
    uint32_t c_end = c0 + valid;
    uint32_t l = 0u, r = view->hdr.num_spikes;
    while (l < r) {
        uint32_t mid = l + ((r - l) >> 1);
        uint32_t cid = scar_ld_u32(view->col_spike_ids + (size_t)mid * 4u);
        if (cid < c0) l = mid + 1u;
        else r = mid;
    }
    while (l < view->hdr.num_spikes) {
        uint32_t cid = scar_ld_u32(view->col_spike_ids + (size_t)l * 4u);
        if (cid < c0 || cid >= c_end) break;
        uint16_t vh = scar_ld_u16(view->col_spike_vals_f16 + ((size_t)l * (size_t)view->rows + (size_t)row_idx) * 2u);
        out_slice[cid - c0] = scar_clamp_f64_to_f32((double)out_slice[cid - c0] +
                                                    (double)scar_core_f16_bits_to_f32((uint32_t)vh));
        ++l;
    }
}

static inline uint32_t scar_sci2d_fwht_wide_width_for_view(const ScarBlockViewV6* view) {
    uint32_t fw = scar_core_sci2d_fwht_wide_width(view->cols);
    if (fw == 0u || (view->fwht_width != 0u && view->fwht_width != fw) || (view->cols % fw) != 0u) {
        return 0u;
    }
    return fw;
}

static int scar_sci2d_decode_fwht_wide_tile_f32(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t tile_cb0,
    uint32_t fw,
    float out_tile[1024]
) {
    const uint32_t blks_per_tile = fw >> 6;
    for (uint32_t tb = 0u; tb < blks_per_tile; ++tb) {
        uint32_t cur_blk = row_idx * view->blocks_per_row + tile_cb0 + tb;
        float cur_sc = scar_bv6_block_scale(view, cur_blk);
        if (cur_sc <= 0.0f) {
            memset(out_tile + tb * 64u, 0, 64u * sizeof(float));
        } else {
            float lat[64];
            scar_sci2d_decode_raw_lattice64(view, cur_blk, lat);
            for (uint32_t i = 0u; i < 64u; ++i) {
                out_tile[tb * 64u + i] = scar_clamp_f64_to_f32(scar_apply_bscale_f64(lat[i], cur_sc));
            }
        }
    }
    return scar_fwht_wide_inplace_f32(out_tile, fw);
}

static int scar_v6_read_2d_block_with_tile_o1(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t col_block_idx,
    const float* pre_fwht_tile_opt,
    float out_block64[64]
) {
    if (view == NULL || out_block64 == NULL || !view->is_2d) return -1;
    if (scar_sci2d_validate_block_means_view(view) != 0) return -1;
    if (row_idx >= view->rows || col_block_idx >= view->blocks_per_row) return -1;

    uint32_t c0 = col_block_idx << 6;
    uint32_t valid = (c0 + 64u <= view->cols) ? 64u : (view->cols - c0);

    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        memcpy(out_block64,
               view->base_ptr + view->hdr.codes_offset + ((size_t)row_idx * (size_t)view->cols + c0) * sizeof(float),
               (size_t)valid * sizeof(float));
        if (valid < 64u) memset(out_block64 + valid, 0, (size_t)(64u - valid) * sizeof(float));
        return 0;
    }

    uint32_t blk = row_idx * view->blocks_per_row + col_block_idx;
    uint32_t dir_words = (uint32_t)(((uint64_t)view->hdr.num_blocks + 63ULL) >> 6);
    float bscale = scar_bv6_block_scale(view, blk);
    uint16_t mu_h = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u && view->block_means_f16 != NULL)
                        ? scar_ld_u16(view->block_means_f16 + (size_t)blk * 2u)
                        : 0u;
    int mu_nz = scar_core_f16_is_finite_nonzero((uint32_t)mu_h);
    double mu_d = mu_nz ? (double)scar_f16_bits_to_f32(mu_h) : 0.0;
    uint64_t zm = scar_popcnt_prefix_lookup(view->zmask_dir_u64, view->zmask_prefix_u32,
                                            view->zmask_words_u64, dir_words, view->zmask_active_cnt, blk);
    uint64_t nzm = scar_popcnt_prefix_lookup(view->nzero_dir_u64, view->nzero_prefix_u32,
                                             view->nzero_words_u64, dir_words, view->nzero_active_cnt, blk);
    uint64_t nm = scar_popcnt_prefix_lookup(view->nan_dir_u64, view->nan_prefix_u32,
                                            view->nan_words_u64, dir_words, view->nan_active_cnt, blk);
    const uint32_t kCanonQNaN = SCAR_IEEE_F32_QNAN_BITS;
    int has_fwht_wide = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;

    /* C4/BUG-01 fix: Gate G0 fast path ONLY when (!has_fwht_wide && bscale < 0.0f) or
     * (!has_fwht_wide && bscale == 0 && scar_rank == 0 && !mu_nz && !col_spike) */
    int has_col_sp = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) != 0u) ? 1 : 0;
    if (!has_fwht_wide &&
        (bscale < 0.0f || (bscale == 0.0f && view->hdr2d.scar_rank == 0u && !mu_nz && !has_col_sp))) {
        for (uint32_t j = 0u; j < valid; ++j) {
            if (((nm >> j) & 1ULL) != 0ULL) {
                memcpy(&out_block64[j], &kCanonQNaN, sizeof(uint32_t));
            } else {
                out_block64[j] = (((nzm >> j) & 1ULL) != 0ULL) ? -0.0f : 0.0f;
            }
        }
        if (valid < 64u) memset(out_block64 + valid, 0, (size_t)(64u - valid) * sizeof(float));
    } else {
        double lat_d[64];
        if (has_fwht_wide) {
            /* Wide FWHT-512/1024 couples (fwht_width/64) consecutive Block-64 blocks, then flows
             * into the single unified scar + COL_SPIKE_FP16 + mask + bilateral unscale epilogue! */
            uint32_t fw = (pre_fwht_tile_opt != NULL && view->fwht_width != 0u)
                ? view->fwht_width
                : scar_sci2d_fwht_wide_width_for_view(view);
            if (fw == 0u) return -1;
            uint32_t blks_per_tile = fw >> 6;
            uint32_t tile_cb0 = (col_block_idx / blks_per_tile) * blks_per_tile;
            uint32_t local_cb = col_block_idx - tile_cb0;
            if (pre_fwht_tile_opt != NULL) {
                for (uint32_t i = 0u; i < 64u; ++i) {
                    uint32_t idx = local_cb * 64u + i;
                    lat_d[i] = (double)pre_fwht_tile_opt[idx] * (double)scar_core_rademacher0_sign(idx);
                }
            } else {
                float tile_buf[1024];
                if (scar_sci2d_decode_fwht_wide_tile_f32(view, row_idx, tile_cb0, fw, tile_buf) != 0) return -1;
                for (uint32_t i = 0u; i < 64u; ++i) {
                    uint32_t idx = local_cb * 64u + i;
                    lat_d[i] = (double)tile_buf[idx] * (double)scar_core_rademacher0_sign(idx);
                }
            }
        } else if (bscale == 0.0f) {
            memset(lat_d, 0, sizeof(lat_d));
        } else {
            float lat[64];
            /* CHG-05 / P0-12: Load UNIT lattice codeword FIRST, run FWHT-64 & signs64 (unless INT4_BLK64), THEN multiply bscale in FP64 */
            scar_sci2d_decode_raw_lattice64(view, blk, lat);
            if (view->hdr.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                for (int i = 0; i < 64; ++i) {
                    lat_d[i] = scar_apply_bscale_f64(lat[i], bscale);
                }
            } else {
                scar_simd_fwht64_batch_f32(lat, 1u, NULL);
                for (int i = 0; i < 64; ++i) {
                    lat_d[i] = scar_apply_bscale_f64(lat[i] * g_sci_signs64[i], bscale);
                }
            }
        }

        float sc_slice[64];
        if (view->hdr2d.scar_rank > 0u) {
            if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) {
                scar_eval_2d_int4_scar_slice_f32(view->ta_2bit, view->tb_2bit, view->gamma_ranks,
                                                 row_idx, c0, valid, view->rows, view->cols, view->hdr2d.scar_rank, sc_slice);
            } else {
                scar_eval_2d_ternary_scar_slice_ranks_f32(view->ta_2bit, view->tb_2bit, view->gamma_ranks,
                                                     row_idx, c0, valid, view->cols, view->hdr2d.scar_rank, sc_slice);
            }
        } else {
            memset(sc_slice, 0, (size_t)valid * sizeof(float));
        }
        if (has_col_sp) {
            scar_sci2d_apply_col_spikes_slice(view, row_idx, c0, valid, sc_slice);
        }

        float rmq = scar_f16_bits_to_f32(scar_ld_u16(view->row_m_f16 + (size_t)row_idx * 2u));
        int16_t re = scar_ld_i16(view->row_exp2 + (size_t)row_idx * 2u);
        for (uint32_t j = 0u; j < valid; ++j) {
            if (((nm >> j) & 1ULL) != 0ULL) {
                memcpy(&out_block64[j], &kCanonQNaN, sizeof(uint32_t));
            } else if (((zm >> j) & 1ULL) != 0ULL) {
                out_block64[j] = (((nzm >> j) & 1ULL) != 0ULL) ? -0.0f : 0.0f;
            } else {
                uint32_t c = c0 + j;
                float cmq = scar_f16_bits_to_f32(scar_ld_u16(view->col_m_f16 + (size_t)c * 2u));
                int16_t ce = scar_ld_i16(view->col_exp2 + (size_t)c * 2u);
                out_block64[j] = scar_unscale_bilateral_2e_f64(((double)sc_slice[j] + mu_d) + lat_d[j], rmq, re, cmq, ce);
            }
        }
        if (valid < 64u) memset(out_block64 + valid, 0, (size_t)(64u - valid) * sizeof(float));
    }

    /* C1 fix: Defensive range guard on CSR binary search + bit-exact uint32 copy (sNaN-safe!) */
    if (view->row_spike_offsets != NULL && view->row_spikes != NULL) {
        uint32_t lo = scar_ld_u32(view->row_spike_offsets + (size_t)row_idx * 4u);
        uint32_t hi = scar_ld_u32(view->row_spike_offsets + (size_t)(row_idx + 1u) * 4u);
        uint32_t c_end = c0 + valid;
        uint32_t l = lo, r = hi;
        while (l < r) {
            uint32_t mid = l + ((r - l) >> 1);
            uint32_t col_mid = scar_ld_u32(view->row_spikes + (size_t)mid * sizeof(ScarSci2DSpikeEntry));
            if (col_mid < c0) l = mid + 1u;
            else r = mid;
        }
        while (l < hi) {
            uint32_t col_l = scar_ld_u32(view->row_spikes + (size_t)l * sizeof(ScarSci2DSpikeEntry));
            if (col_l < c0 || col_l >= c_end) break;
            memcpy(&out_block64[col_l - c0],
                   view->row_spikes + (size_t)l * sizeof(ScarSci2DSpikeEntry) + offsetof(ScarSci2DSpikeEntry, exact_val),
                   sizeof(uint32_t));
            ++l;
        }
    }
    return 0;
}

int scar_v6_read_2d_block_o1(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t col_block_idx,
    float out_block64[64]
) {
    return scar_v6_read_2d_block_with_tile_o1(view, row_idx, col_block_idx, NULL, out_block64);
}

int scar_v6_gather_2d_blocks_o1(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    float* out_blocks64
) {
    if (scar_sci2d_validate_block_means_view(view) != 0 ||
        row_indices == NULL || col_block_indices == NULL || out_blocks64 == NULL) {
        return -1;
    }
    for (size_t q = 0u; q < num_queries; ++q) {
        if (scar_v6_read_2d_block_o1(view, row_indices[q], col_block_indices[q], out_blocks64 + q * 64u) != 0) {
            return -1;
        }
    }
    return 0;
}

typedef struct {
    const ScarBlockViewV6* view;
    float* dst;
} ScarDecodeRowCtx;

static void scar_decode_row_worker(size_t r_sz, size_t total_rows, void* user_ctx) {
    (void)total_rows;
    ScarDecodeRowCtx* ctx = (ScarDecodeRowCtx*)user_ctx;
    const ScarBlockViewV6* view = ctx->view;
    uint32_t r = (uint32_t)r_sz;
    float blk64[64];
    float* drow = ctx->dst + (size_t)r * (size_t)view->cols;
    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) {
        uint32_t fw = scar_sci2d_fwht_wide_width_for_view(view);
        if (fw != 0u) {
            uint32_t bpt = fw >> 6;
            float tile_buf[1024];
            for (uint32_t tile_cb0 = 0u; tile_cb0 < view->blocks_per_row; tile_cb0 += bpt) {
                int tile_ok = (scar_sci2d_decode_fwht_wide_tile_f32(view, r, tile_cb0, fw, tile_buf) == 0) ? 1 : 0;
                for (uint32_t tb = 0u; tb < bpt; ++tb) {
                    uint32_t cb = tile_cb0 + tb;
                    uint32_t c0 = cb << 6;
                    uint32_t valid = (c0 + 64u <= view->cols) ? 64u : (view->cols - c0);
                    if (tile_ok && scar_v6_read_2d_block_with_tile_o1(view, r, cb, tile_buf, blk64) == 0) {
                        memcpy(drow + c0, blk64, (size_t)valid * sizeof(float));
                    } else {
                        memset(drow + c0, 0, (size_t)valid * sizeof(float));
                    }
                }
            }
            return;
        }
    }
    for (uint32_t cb = 0u; cb < view->blocks_per_row; ++cb) {
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= view->cols) ? 64u : (view->cols - c0);
        if (scar_v6_read_2d_block_with_tile_o1(view, r, cb, NULL, blk64) == 0) {
            memcpy(drow + c0, blk64, (size_t)valid * sizeof(float));
        } else {
            memset(drow + c0, 0, (size_t)valid * sizeof(float));
        }
    }
}

size_t scar_sci2d_decode_from_buf(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap,
    uint32_t* out_rows_opt,
    uint32_t* out_cols_opt
) {
    (void)arena_opt;
    ScarBlockViewV6 view;
    if (scar_block_view_v6_bind(src, src_len, 1, &view) != 0) return 0u;
    size_t numel = (size_t)view.rows * (size_t)view.cols;
    if (out_rows_opt) *out_rows_opt = view.rows;
    if (out_cols_opt) *out_cols_opt = view.cols;
    if (dst == NULL) return numel;
    if (dst_numel_cap < numel) return 0u;
    if ((view.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        memcpy(dst, view.base_ptr + view.hdr.codes_offset, numel * sizeof(float));
        return numel;
    }
    ScarDecodeRowCtx dctx = {&view, dst};
    scar_parallel_chunks_run(view.rows, 16u, scar_decode_row_worker, &dctx);
    return numel;
}

int scar_sci2d_write_file(const char* path, const float* src, uint32_t rows, uint32_t cols, const ScarSci2DConfig* cfg) {
    if (path == NULL || src == NULL || rows == 0u || cols == 0u) return -1;
    size_t cap = scar_sci2d_max_encoded_bytes(rows, cols, cfg);
    if (cap == 0u) return -1;
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(cap);
    if (buf == NULL) return -1;
    size_t len = scar_sci2d_encode_to_buf(src, rows, cols, cfg, NULL, buf, cap);
    if (len == 0u) { free(buf); return -1; }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

int scar_sci2d_read_file_alloc(const char* path, float** out_data, uint32_t* out_rows, uint32_t* out_cols) {
    if (path == NULL || out_data == NULL || out_rows == NULL || out_cols == NULL) return -1;
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    uint32_t r = 0u, c = 0u;
    size_t n = scar_sci2d_decode_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, NULL, 0u, &r, &c);
    if (n == 0u || n > SIZE_MAX / sizeof(float)) { scar_mmap_close(&mv); return -2; }
    float* arr = (float*)scar_aligned_alloc64(n * sizeof(float));
    if (arr == NULL) { scar_mmap_close(&mv); return -1; }
    size_t dec = scar_sci2d_decode_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, arr, n, &r, &c);
    scar_mmap_close(&mv);
    if (dec != n) { free(arr); return -1; }
    *out_data = arr;
    *out_rows = r;
    *out_cols = c;
    return 0;
}

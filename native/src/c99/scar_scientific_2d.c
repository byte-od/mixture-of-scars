/*
 * native/src/c99/scar_scientific_2d.c
 *
 * Sovereign C11/SIMD Implementation of:
 *   1. ScarScratchArena (64B-aligned bump allocator, 0 malloc steady-state)
 *   2. scar_parallel_chunks_run (Apple GCD dispatch_apply / POSIX pthreads)
 *   3. D4 VQ4 100%-symmetric 249-shell lattice + optional adaptive weighted K-Means LUT
 *   4. SC2DSCAR v2 2D Biorthogonal Scar Field Codec (MIG-01, NAT-01, NAT-02, Quebra 1, Quebra 5)
 *   5. ScarBlockViewV6 O(1) Zero-Copy mmap Random Block Reader & Gather (MIG-02, Quebra 6)
 *
 * Hardened against Stage 1 Pair + Adversarial Challenger audit (C1..C9, H1..H3, H8, H10, M1..M4).
 * Zero Python, Zero Autograd, Zero Gaussians.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#elif defined(__unix__) || defined(__linux__)
#include <pthread.h>
#endif

/* ============================================================================
 * 0. Alignment-Safe Unaligned Load/Store Helpers (Law 8 / -fsanitize=alignment)
 * ============================================================================ */

static inline uint16_t scar_ld_u16(const void* p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int16_t scar_ld_i16(const void* p) {
    int16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t scar_ld_u32(const void* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t scar_ld_u64(const void* p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float scar_ld_f32(const void* p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void scar_st_u32(void* p, uint32_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void scar_st_u64(void* p, uint64_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline ScarSci2DSpikeEntry scar_ld_spike(const void* base_sp, uint32_t idx) {
    ScarSci2DSpikeEntry e;
    memcpy(&e, (const uint8_t*)base_sp + (size_t)idx * sizeof(e), sizeof(e));
    return e;
}

static inline void scar_st_spike(void* base_sp, uint32_t idx, ScarSci2DSpikeEntry e) {
    memcpy((uint8_t*)base_sp + (size_t)idx * sizeof(e), &e, sizeof(e));
}

static inline int scar_arena_has_room(const ScarScratchArena* arena, size_t need) {
    if (arena == NULL || arena->base == NULL) return 0;
    if (arena->used > SIZE_MAX - 63u) return 0;
    size_t aoff = SCAR_ALIGN64(arena->used);
    return (aoff <= arena->cap && (arena->cap - aoff) >= need) ? 1 : 0;
}

/* Overflow-safe combined-exponent bilateral Ruiz 2^E + FP16 unscaling (BUG-02 / CHG-01) */
static inline float scar_unscale_bilateral_2e_f64(
    double eq_v,
    float rmq,
    int16_t row_e,
    float cmq,
    int16_t col_e
) {
    int tot_e = (int)row_e + (int)col_e;
    double v = ldexp(eq_v * (double)rmq * (double)cmq, tot_e);
    return scar_clamp_f64_to_f32(v);
}

/* ============================================================================
 * 1. Aligned Allocation Helper & Multi-Core Dispatcher
 *    (ScarScratchArena reused 100% DRY from canonical scar_operator_core.c)
 * ============================================================================ */

static void* scar_aligned_alloc64_raw(size_t byte_len) {
    if (byte_len > SIZE_MAX - 63u) return NULL;
    size_t sz = SCAR_ALIGN64(byte_len == 0u ? 64u : byte_len);
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

#if !defined(__APPLE__) && (defined(__unix__) || defined(__linux__))
typedef struct {
    ScarParallelChunkFn fn;
    void*               user_ctx;
    size_t              start_idx;
    size_t              end_idx;
    size_t              total_chunks;
} ScarPthreadRange;

static void* scar_pthread_worker(void* arg) {
    ScarPthreadRange* r = (ScarPthreadRange*)arg;
    for (size_t i = r->start_idx; i < r->end_idx; ++i) {
        r->fn(i, r->total_chunks, r->user_ctx);
    }
    return NULL;
}
#endif

void scar_parallel_chunks_run(size_t total_chunks, size_t min_chunks_for_mt, ScarParallelChunkFn fn, void* user_ctx) {
    if (fn == NULL || total_chunks == 0u) return;
    if (min_chunks_for_mt < 2u) min_chunks_for_mt = 2u;
    if (total_chunks < min_chunks_for_mt) {
        for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
        return;
    }
#if defined(__APPLE__)
    dispatch_apply(total_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        fn(idx, total_chunks, user_ctx);
    });
#elif defined(__unix__) || defined(__linux__)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    size_t n_threads = (ncpu > 1) ? (size_t)ncpu : 1u;
    if (n_threads > 8u) n_threads = 8u;
    if (n_threads > total_chunks) n_threads = total_chunks;
    if (n_threads <= 1u) {
        for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
        return;
    }
    pthread_t tids[8];
    uint8_t started[8];
    memset(started, 0, sizeof(started));
    ScarPthreadRange ranges[8];
    size_t base_step = total_chunks / n_threads;
    size_t rem = total_chunks % n_threads;
    size_t cur = 0u;
    for (size_t t = 0u; t < n_threads; ++t) {
        size_t len = base_step + (t < rem ? 1u : 0u);
        ranges[t].fn = fn;
        ranges[t].user_ctx = user_ctx;
        ranges[t].start_idx = cur;
        ranges[t].end_idx = cur + len;
        ranges[t].total_chunks = total_chunks;
        cur += len;
        if (t + 1u < n_threads) {
            if (pthread_create(&tids[t], NULL, scar_pthread_worker, &ranges[t]) == 0) {
                started[t] = 1u;
            } else {
                scar_pthread_worker(&ranges[t]);
            }
        }
    }
    scar_pthread_worker(&ranges[n_threads - 1u]);
    for (size_t t = 0u; t + 1u < n_threads; ++t) {
        if (started[t]) pthread_join(tids[t], NULL);
    }
#else
    for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
#endif
}

/* ============================================================================
 * 2. Canonical Deterministic 100%-Symmetric D4 LUT256 & Signs64
 * ============================================================================ */

static int   g_sci_luts_state = 0;
static float g_sci_d4_lut[256][4];
static float g_sci_d4_half_n2[256];
static float g_sci_signs64[64];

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
    const float inv_sqrt2 = 0.7071067811865475f;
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
        for (int i = 0; i < 256; ++i) {
            float f0 = g_sci_d4_lut[i][0], f1 = g_sci_d4_lut[i][1];
            float f2 = g_sci_d4_lut[i][2], f3 = g_sci_d4_lut[i][3];
            g_sci_d4_half_n2[i] = 0.5f * (f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
        }
        __atomic_store_n(&g_sci_luts_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_sci_luts_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}

static inline uint64_t scar_popcnt_u64(uint64_t x) {
    return (uint64_t)__builtin_popcountll(x);
}

/* Alignment-safe, 64-bit overflow-proof POPCNT prefix lookup (H1 + H2 + CHG-03) */
static inline uint64_t scar_popcnt_prefix_lookup(
    const uint8_t* dir_u64,
    const uint8_t* prefix_u32,
    const uint8_t* words_u64,
    uint32_t dir_words,
    uint32_t active_cnt,
    uint32_t blk_idx
) {
    if (dir_u64 == NULL || prefix_u32 == NULL || words_u64 == NULL || active_cnt == 0u) {
        return 0ULL;
    }
    uint32_t w = blk_idx >> 6;
    if (w >= dir_words) return 0ULL;
    uint32_t bit = blk_idx & 63u;
    uint64_t dw = scar_ld_u64(dir_u64 + (size_t)w * 8u);
    if (((dw >> bit) & 1ULL) == 0ULL) return 0ULL;
    uint64_t below_mask = (bit == 0u) ? 0ULL : ((1ULL << bit) - 1ULL);
    uint64_t slot = (uint64_t)scar_ld_u32(prefix_u32 + (size_t)w * 4u)
                    + scar_popcnt_u64(dw & below_mask);
    if (slot >= (uint64_t)active_cnt) return 0ULL;
    return scar_ld_u64(words_u64 + (size_t)slot * 8u);
}

/* ============================================================================
 * 3. Safe Double Median & MAD Computation
 * ============================================================================ */

static int scar_cmp_f64_asc(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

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
        if (isfinite(v) && v != 0.0f) samples[count++] = (double)v;
    }
    if (count < 8u) return 0.0f;
    qsort(samples, count, sizeof(double), scar_cmp_f64_asc);
    double med = scar_median_sorted_f64(samples, count);
    for (size_t i = 0u; i < count; ++i) samples[i] = fabs(samples[i] - med);
    qsort(samples, count, sizeof(double), scar_cmp_f64_asc);
    return (float)(1.4826 * scar_median_sorted_f64(samples, count));
}

/* ============================================================================
 * 4. Per-Rank Ternary Scar Slice Evaluator (DRY-01 / CHG-03: Canonical SIMD)
 * ============================================================================ */

static void scar_eval_2d_per_rank_scar_slice_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    const uint8_t* gamma_ranks,
    uint32_t row_idx,
    uint32_t col_start,
    uint32_t slice_len,
    uint32_t cols,
    uint32_t eff_rank,
    float* out_slice
) {
    if (out_slice == NULL || slice_len == 0u) {
        return;
    }
    memset(out_slice, 0, (size_t)slice_len * sizeof(float));
    if (eff_rank == 0u || ta_2bit == NULL || tb_2bit == NULL || gamma_ranks == NULL || col_start >= cols) {
        return;
    }
    uint32_t valid = (slice_len <= cols - col_start) ? slice_len : (cols - col_start);
    if (valid == 0u) {
        return;
    }

    int any_hi = 0;
    double sum_abs_g = 0.0;
    for (uint32_t k = 0u; k < eff_rank; ++k) {
        float gk = scar_ld_f32(gamma_ranks + (size_t)k * sizeof(float));
        if (!scar_isfinite_f32(gk)) {
            any_hi = 1;
            break;
        }
        sum_abs_g += fabs((double)gk);
        if (sum_abs_g > 1.0e37) {
            any_hi = 1;
            break;
        }
    }

    uint32_t ta_row_bytes = scar_ternary_row_bytes(cols);
    uint32_t tb_row_bytes = scar_ternary_row_bytes(eff_rank);
    const uint8_t* tb_row = tb_2bit + (size_t)row_idx * (size_t)tb_row_bytes;

    if (!any_hi) {
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            float gk = scar_ld_f32(gamma_ranks + (size_t)k * sizeof(float));
            float w = bv * gk;
            if (w == 0.0f) continue;
            const uint8_t* ta_row = ta_2bit + (size_t)k * (size_t)ta_row_bytes;
            if ((col_start & 3u) == 0u) {
                scar_simd_add_scaled_ternary_row_f32(w, ta_row + (col_start >> 2), valid, out_slice);
            } else {
                for (uint32_t j = 0u; j < valid; ++j) {
                    float av = scar_unpack_ternary_elem(ta_row, (size_t)(col_start + j));
                    if (av != 0.0f) out_slice[j] += w * av;
                }
            }
        }
        return;
    }

    for (uint32_t j = 0u; j < valid; ++j) {
        double acc = 0.0;
        uint32_t c = col_start + j;
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            float gk = scar_sanitize_f32(scar_ld_f32(gamma_ranks + (size_t)k * sizeof(float)));
            if (gk == 0.0f) continue;
            float av = scar_unpack_ternary_elem(ta_2bit + (size_t)k * (size_t)ta_row_bytes, (size_t)c);
            if (av != 0.0f) acc += (double)(bv * av) * (double)gk;
        }
        out_slice[j] = (acc == 0.0) ? 0.0f : scar_clamp_f64_to_f32(acc);
    }
}

/* ============================================================================
 * 5. Block Quantizer (CHG-02 / DRY-01: Delegates to scar_quantize_block64_custom_f32)
 * ============================================================================ */

static void scar_quantize_one_block64(
    const float* resid_blk64,
    uint32_t codec_mode,
    int biorthogonal,
    const float (*d4_lut)[4],
    const float d4_half_n2[256],
    uint8_t* out_codes,
    float* out_scale,
    float* out_reconstructed_opt
) {
    float rec_tmp[64];
    int use_e8 = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
    scar_quantize_block64_custom_f32(
        resid_blk64,
        use_e8,
        1, /* init_by_rms */
        biorthogonal,
        1, /* post_scale_rec: post-butterfly scaling parity with SC2DSCAR v2 decoders (R1-1 / CH-4) */
        use_e8 ? NULL : ((d4_lut != NULL) ? d4_lut : (const float (*)[4])g_sci_d4_lut),
        use_e8 ? NULL : ((d4_half_n2 != NULL) ? d4_half_n2 : g_sci_d4_half_n2),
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
    uint64_t padded_cols = ((uint64_t)cols + 63ULL) & ~63ULL;
    uint64_t num_blocks = (uint64_t)rows * (padded_cols >> 6);
    if (num_blocks > (uint64_t)UINT32_MAX) return 0u;
    uint32_t max_rank = (cfg != NULL) ? cfg->max_scar_rank : 16u;
    if (max_rank > 64u) max_rank = 64u;
    uint32_t mode = (cfg != NULL) ? cfg->codec_mode : SCAR_SCI2D_CODEC_D4_VQ4;

    uint64_t b = 128ULL;
    b += SCAR_ALIGN64_U64(((uint64_t)rows + (uint64_t)cols) * 4ULL);
    b += SCAR_ALIGN64_U64((uint64_t)max_rank * 4ULL);
    b += SCAR_ALIGN64_U64((uint64_t)max_rank * (uint64_t)scar_ternary_row_bytes(cols));
    b += SCAR_ALIGN64_U64((uint64_t)rows * (uint64_t)scar_ternary_row_bytes(max_rank));
    b += SCAR_ALIGN64_U64(num_blocks * ((mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8ULL : 16ULL));
    b += SCAR_ALIGN64_U64(num_blocks * 4ULL + 256ULL * 16ULL);
    uint64_t dir_words = (num_blocks + 63ULL) >> 6;
    b += 3ULL * SCAR_ALIGN64_U64(8ULL + dir_words * 12ULL + num_blocks * 8ULL + 64ULL);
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
    uint64_t padded_cols = ((uint64_t)cols + 63ULL) & ~63ULL;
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
            + SCAR_ALIGN64_U64(num_blocks * 4ULL);
    uint64_t r_use = (max_scar_rank > 0u) ? (uint64_t)max_scar_rank : 1ULL;
    need += SCAR_ALIGN64_U64(r_use * (uint64_t)scar_ternary_row_bytes(cols));
    need += SCAR_ALIGN64_U64((uint64_t)rows * (uint64_t)scar_ternary_row_bytes((uint32_t)r_use));
    uint64_t fit_need = (uint64_t)scar_fit_2d_bilateral_scratch_bytes(rows, cols, max_scar_rank);
    if (max_scar_rank > 0u && fit_need == 0u) return 0u;
    uint64_t sp_need  = SCAR_ALIGN64_U64(numel64 * (uint64_t)sizeof(ScarSpikeCandidate));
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
    const float*   x_res_eq;
    uint32_t       rows;
    uint32_t       cols;
    uint32_t       blocks_per_row;
    uint32_t       codec_mode;
    int            biorthogonal;
    const float  (*d4_lut)[4];
    const float*   d4_half_n2;
    const uint8_t* block_is_g0;
    uint8_t*       codes_out;
    float*         scales_out;
    float*         rec_res_eq_out;
} ScarQuantRowCtx;

static void scar_quantize_row_worker(size_t r_sz, size_t total_rows, void* user_ctx) {
    (void)total_rows;
    ScarQuantRowCtx* ctx = (ScarQuantRowCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t bpr = ctx->blocks_per_row;
    uint32_t code_stride = (ctx->codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8u : 16u;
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
            memset(dst_c, 0, code_stride);
            memset(row_rec + c0, 0, (size_t)valid * sizeof(float));
            continue;
        }
        float blk_in[64];
        float blk_out[64];
        memcpy(blk_in, row_in + c0, (size_t)valid * sizeof(float));
        if (valid < 64u) memset(blk_in + valid, 0, (size_t)(64u - valid) * sizeof(float));
        scar_quantize_one_block64(blk_in, ctx->codec_mode, ctx->biorthogonal,
                                  ctx->d4_lut, ctx->d4_half_n2,
                                  dst_c, &ctx->scales_out[blk], blk_out);
        memcpy(row_rec + c0, blk_out, (size_t)valid * sizeof(float));
    }
}

/* Alignment-safe DRY POPCNT sparse bitmask section writer (zmask / nzero / nanmask) */
static void scar_write_popcnt_section(
    uint8_t* sec_dst,
    const uint64_t* block_words,
    uint32_t num_blocks,
    uint32_t dir_words,
    uint32_t active_cnt
) {
    scar_st_u32(sec_dst + 0u, active_cnt);
    scar_st_u32(sec_dst + 4u, dir_words);
    uint8_t* p_dir = sec_dst + 8u;
    uint8_t* p_wds = p_dir + (size_t)dir_words * 8u;
    uint8_t* p_prf = p_wds + (size_t)active_cnt * 8u;
    uint32_t running = 0u;
    for (uint32_t w = 0u; w < dir_words; ++w) {
        scar_st_u32(p_prf + (size_t)w * 4u, running);
        uint64_t dw = 0ULL;
        for (uint32_t b = 0u; b < 64u; ++b) {
            uint64_t blk64 = ((uint64_t)w << 6) + (uint64_t)b;
            if (blk64 >= (uint64_t)num_blocks) break;
            if (block_words[blk64] != 0ULL) {
                dw |= (1ULL << b);
                scar_st_u64(p_wds + (size_t)running * 8u, block_words[blk64]);
                ++running;
            }
        }
        scar_st_u64(p_dir + (size_t)w * 8u, dw);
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
    uint64_t padded64 = ((uint64_t)cols + 63ULL) & ~63ULL;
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
    hdr.payload_crc32 = scar_crc32_compute(dst + 64u, total - 64u, 0u);
    memcpy(dst, &hdr, 60u);
    hdr.hdr_crc32 = scar_crc32_compute(dst, 60u, 0u);
    memcpy(dst, &hdr, 64u);
    return total;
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
    if (src == NULL || dst == NULL || rows == 0u || cols == 0u || cols > UINT32_MAX - 63u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    uint64_t padded64 = ((uint64_t)cols + 63ULL) & ~63ULL;
    uint64_t num_blocks64 = (uint64_t)rows * (padded64 >> 6);
    if (numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float) ||
        num_blocks64 > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    scar_sci_ensure_luts();

    ScarSci2DConfig cfg;
    if (cfg_in != NULL) cfg = *cfg_in;
    else scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);

    /* Validate codec_mode & tolerances fail-closed BEFORE numel <= 32 RAW_BYPASS (BUG-07 / R2-ADV-02) */
    if (cfg.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && cfg.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return 0u;
    }
    if (scar_sci2d_config_validate_tolerances(cfg.max_rel_err, cfg.abs_tolerance) != 0) {
        return 0u;
    }
    if (cfg.max_scar_rank > 64u) cfg.max_scar_rank = 64u;
    uint32_t padded_cols = (uint32_t)padded64;
    uint32_t bpr = padded_cols >> 6;
    uint32_t num_blocks = (uint32_t)num_blocks64;
    size_t numel = (size_t)numel64;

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
    uint32_t  code_stride = (cfg.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8u : 16u;
    uint8_t*  codes_buf   = (uint8_t*)scar_arena_alloc64(arena, (size_t)num_blocks * (size_t)code_stride);
    float*    scales_buf  = (float*)scar_arena_alloc64(arena, (size_t)num_blocks * sizeof(float));

    uint32_t ta_row_bytes = scar_ternary_row_bytes(cols);
    uint32_t r_alloc = (cfg.max_scar_rank > 0u) ? cfg.max_scar_rank : 1u;
    uint32_t max_tb_row_bytes = scar_ternary_row_bytes(r_alloc);
    uint8_t* ta_buf = (uint8_t*)scar_arena_alloc64(arena, (size_t)r_alloc * (size_t)ta_row_bytes);
    uint8_t* tb_buf = (uint8_t*)scar_arena_alloc64(arena, (size_t)rows * (size_t)max_tb_row_bytes);
    float gamma_ranks[64];
    memset(gamma_ranks, 0, sizeof(gamma_ranks));

    if (!x_work || !x_eq || !x_fit || !x_rec_res || !row_m_f16 || !row_exp2 || !row_m_q || !row_amax_raw ||
        !col_m_f16 || !col_exp2 || !col_m_q || !col_amax_raw || !block_is_g0 || !block_zmask_tmp ||
        !block_nzero_tmp || !block_nan_tmp || !codes_buf || !scales_buf || !ta_buf || !tb_buf) {
        goto cleanup;
    }

    /* Step 1: Classify Gate G0, Partial-Zero (Quebra 1), -0.0f (Quebra 5) & IEEE-754 NaN Bitplane */
    uint32_t partial_z_blocks = 0u;
    uint32_t neg_zero_blocks = 0u;
    uint32_t nan_blocks = 0u;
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
                } else if (bits == 0x80000000u) {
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
        if (!isfinite(global_fill)) global_fill = 0.0;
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
    double row_spread = (row_max_a > 0.0 && row_min_nz < DBL_MAX) ? (row_max_a / row_min_nz) : 1.0;
    double col_spread = (col_max_a > 0.0 && col_min_nz < DBL_MAX) ? (col_max_a / col_min_nz) : 1.0;

    /* Row-strip SC2DSCAR v2 blocks stay Row-first FP64 for all normal/astrophysical fields;
     * extreme >35-decade column-dominated fields switch column-first; both passes use FP64
     * bilateral 2^E + FP16 (exp2 in [-300, +130]) with zero float32 2^-149 bottleneck (ADV-02). */
    if (col_spread > 1.0e35 && col_spread > row_spread) {
        /* Pass 1 on columns, Pass 2 on rows in FP64 with exact [0.25, 4.0] identity deadband */
        for (uint32_t c = 0u; c < cols; ++c) {
            float mq = 1.0f;
            scar_equilibrate_amax_2e_f64_f16(col_amax_raw[c], &col_m_f16[c], &col_exp2[c], &mq);
            col_m_q[c] = mq;
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* wrow = x_work + (size_t)r * (size_t)cols;
            double ramax_eq = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (!(col_amax_raw[c] > 0.0)) continue;
                double a_eq = ldexp((double)fabsf(wrow[c]), -(int)col_exp2[c]) / (double)col_m_q[c];
                if (a_eq > ramax_eq) ramax_eq = a_eq;
            }
            if (ramax_eq <= 0.0 || (ramax_eq >= 0.25 && ramax_eq <= 4.0)) {
                row_m_f16[r] = 0x3C00u;
                row_exp2[r]  = 0;
                row_m_q[r]   = 1.0f;
            } else {
                float mq = 1.0f;
                scar_equilibrate_amax_2e_f64_f16(ramax_eq, &row_m_f16[r], &row_exp2[r], &mq);
                row_m_q[r] = mq;
            }
        }
    } else {
        /* Pass 1 on rows, Pass 2 on columns in FP64 (zero intermediate float32 underflow!) */
        for (uint32_t r = 0u; r < rows; ++r) {
            float mq = 1.0f;
            scar_equilibrate_amax_2e_f64_f16(row_amax_raw[r], &row_m_f16[r], &row_exp2[r], &mq);
            row_m_q[r] = mq;
        }
        for (uint32_t c = 0u; c < cols; ++c) {
            double camax_eq = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (!(row_amax_raw[r] > 0.0)) continue;
                double a_eq = ldexp((double)fabsf(x_work[(size_t)r * (size_t)cols + c]), -(int)row_exp2[r]) / (double)row_m_q[r];
                if (a_eq > camax_eq) camax_eq = a_eq;
            }
            if (camax_eq <= 0.0) {
                col_m_f16[c] = 0x3C00u;
                col_exp2[c]  = 0;
                col_m_q[c]   = 1.0f;
            } else {
                float mq = 1.0f;
                scar_equilibrate_amax_2e_f64_f16(camax_eq, &col_m_f16[c], &col_exp2[c], &mq);
                col_m_q[c] = mq;
            }
        }
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float* wrow = x_work + (size_t)r * (size_t)cols;
        float* erow = x_eq + (size_t)r * (size_t)cols;
        if (!(row_amax_raw[r] > 0.0)) {
            memset(erow, 0, (size_t)cols * sizeof(float));
            continue;
        }
        int re = (int)row_exp2[r];
        double rmq_d = (double)row_m_q[r];
        for (uint32_t c = 0u; c < cols; ++c) {
            if (!(col_amax_raw[c] > 0.0)) {
                erow[c] = 0.0f;
            } else {
                int tot_e = re + (int)col_exp2[c];
                double eq_d = ldexp((double)wrow[c], -tot_e) / (rmq_d * (double)col_m_q[c]);
                erow[c] = scar_clamp_f64_to_f32(eq_d);
            }
        }
    }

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

    uint32_t eff_rank = 0u;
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

    /* Step 4: Row-Aligned Block-64 Lattice Quantization + Pass-2 Biorthogonal */
    float adapt_d4_lut[256][4];
    float adapt_d4_half_n2[256];
    const float (*use_d4_lut)[4] = (const float (*)[4])g_sci_d4_lut;
    const float* use_d4_half_n2 = g_sci_d4_half_n2;
    int has_adaptive_d4 = 0;

    if (cfg.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4 && cfg.use_adaptive_d4_lut) {
        memcpy(adapt_d4_lut, g_sci_d4_lut, sizeof(adapt_d4_lut));
        memcpy(adapt_d4_half_n2, g_sci_d4_half_n2, sizeof(adapt_d4_half_n2));
        float sum_c[256][4];
        float w_c[256];
        uint64_t blk_step = (num_blocks > 512u) ? ((uint64_t)num_blocks / 512ULL) : 1ULL;
        for (int it = 0; it < 2; ++it) {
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
                memcpy(z, x_fit + (size_t)r * (size_t)cols + c0, (size_t)valid * sizeof(float));
                if (valid < 64u) memset(z + valid, 0, (size_t)(64u - valid) * sizeof(float));
                scar_simd_fwht64_batch_f32(z, 1u, g_sci_signs64);
                double zn2 = 0.0;
                for (int i = 0; i < 64; ++i) zn2 += (double)z[i] * (double)z[i];
                float sc = (float)(sqrt(zn2 * (1.0 / 64.0)) * 1.10);
                if (!(sc > 1e-12f) || !isfinite(sc)) continue;
                float inv_sc = 1.0f / sc;
                for (int t = 0; t < 16; ++t) {
                    float v4[4] = {z[t*4]*inv_sc, z[t*4+1]*inv_sc, z[t*4+2]*inv_sc, z[t*4+3]*inv_sc};
                    uint8_t idx = scar_encode_d4_vec4_with_lut(v4, (const float (*)[4])adapt_d4_lut, adapt_d4_half_n2);
                    if (idx > 0u) {
                        for (int j = 0; j < 4; ++j) sum_c[idx][j] += v4[j];
                        w_c[idx] += 1.0f;
                    }
                }
            }
            for (int i = 1; i < 256; ++i) {
                if (w_c[i] >= 2.0f) {
                    float inv_w = 1.0f / w_c[i];
                    float n2 = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        float nv = sum_c[i][j] * inv_w;
                        adapt_d4_lut[i][j] = isfinite(nv) ? nv : g_sci_d4_lut[i][j];
                        n2 += adapt_d4_lut[i][j] * adapt_d4_lut[i][j];
                    }
                    adapt_d4_half_n2[i] = 0.5f * n2;
                }
            }
        }
        use_d4_lut = (const float (*)[4])adapt_d4_lut;
        use_d4_half_n2 = adapt_d4_half_n2;
        has_adaptive_d4 = 1;
    }

    ScarQuantRowCtx qctx;
    qctx.x_res_eq = x_fit;
    qctx.rows = rows;
    qctx.cols = cols;
    qctx.blocks_per_row = bpr;
    qctx.codec_mode = cfg.codec_mode;
    qctx.biorthogonal = cfg.biorthogonal;
    qctx.d4_lut = use_d4_lut;
    qctx.d4_half_n2 = use_d4_half_n2;
    qctx.block_is_g0 = block_is_g0;
    qctx.codes_out = codes_buf;
    qctx.scales_out = scales_buf;
    qctx.rec_res_eq_out = x_rec_res;
    scar_parallel_chunks_run(rows, 16u, scar_quantize_row_worker, &qctx);

    if (cfg.biorthogonal && eff_rank > 0u) {
        uint32_t eff_tb_row_bytes = scar_ternary_row_bytes(eff_rank);
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            const uint8_t* ta_row = ta_buf + (size_t)k * (size_t)ta_row_bytes;
            double num = 0.0, den_a = 0.0, den_b = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                uint8_t tc = (uint8_t)((ta_row[c >> 2] >> ((c & 3u) * 2u)) & 3u);
                if (tc == 1u || tc == 2u) den_a += 1.0;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint8_t* tb_row = tb_buf + (size_t)r * (size_t)eff_tb_row_bytes;
                uint8_t bc = (uint8_t)((tb_row[k >> 2] >> ((k & 3u) * 2u)) & 3u);
                if (bc == 0u || bc == 3u) continue;
                float bsign = (bc == 1u) ? 1.0f : -1.0f;
                den_b += 1.0;
                const float* erow = x_eq + (size_t)r * (size_t)cols;
                const float* lrow = x_rec_res + (size_t)r * (size_t)cols;
                float srow_k[64];
                for (uint32_t c0 = 0u; c0 < cols; c0 += 64u) {
                    uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                    scar_eval_2d_per_rank_scar_slice_f32(ta_buf, tb_buf, (const uint8_t*)gamma_ranks, r, c0, valid, cols, eff_rank, srow_k);
                    for (uint32_t j = 0u; j < valid; ++j) {
                        uint32_t c = c0 + j;
                        uint8_t ac = (uint8_t)((ta_row[c >> 2] >> ((c & 3u) * 2u)) & 3u);
                        if (ac == 0u || ac == 3u) continue;
                        float asign = (ac == 1u) ? 1.0f : -1.0f;
                        double prod_sign = (double)bsign * (double)asign;
                        double cur_k = (double)gamma_ranks[k] * prod_sign;
                        double target_k = ((double)erow[c] - (double)lrow[c]) - ((double)srow_k[j] - cur_k);
                        num += prod_sign * target_k;
                    }
                }
            }
            double den = den_a * den_b;
            if (den > 0.0) {
                double ng_d = num / den;
                if (ng_d > 0.0 && isfinite(ng_d) && ng_d <= (double)FLT_MAX) gamma_ranks[k] = (float)ng_d;
            }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* erow = x_eq + (size_t)r * (size_t)cols;
            float* rrow = x_fit + (size_t)r * (size_t)cols;
            scar_eval_2d_per_rank_scar_slice_f32(ta_buf, tb_buf, (const uint8_t*)gamma_ranks, r, 0u, cols, cols, eff_rank, rrow);
            for (uint32_t c = 0u; c < cols; ++c) rrow[c] = scar_clamp_f64_to_f32((double)erow[c] - (double)rrow[c]);
        }
        scar_parallel_chunks_run(rows, 16u, scar_quantize_row_worker, &qctx);
    }

    /* Step 5: Exact Reconstruction & CSR Spike Selection */
    int use_exact   = (cfg.exact_lossless != 0);
    int use_abs_tol = (!use_exact && cfg.abs_tolerance > 0.0);
    int use_rel_tol = (!use_exact && !use_abs_tol && cfg.max_rel_err > 0.0f);
    uint32_t spike_cap = (use_exact || use_abs_tol || use_rel_tol)
                             ? (uint32_t)numel
                             : (cfg.max_point_spikes < (uint32_t)numel ? cfg.max_point_spikes : (uint32_t)numel);
    ScarSpikeCandidate* cands = NULL;
    uint32_t num_spikes = 0u;
    if (spike_cap > 0u) {
        cands = (ScarSpikeCandidate*)scar_arena_alloc64(arena, (size_t)spike_cap * sizeof(ScarSpikeCandidate));
        if (cands == NULL) goto cleanup;
    }

    float scar_blk[64];
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = src + (size_t)r * (size_t)cols;
        const float* lrow = x_rec_res + (size_t)r * (size_t)cols;
        float rmq = row_m_q[r];
        int16_t re = row_exp2[r];
        for (uint32_t cb = 0u; cb < bpr; ++cb) {
            uint32_t blk = r * bpr + cb;
            uint32_t c0 = cb << 6;
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            uint64_t zm = block_zmask_tmp[blk];
            uint64_t nzm = block_nzero_tmp[blk];
            uint64_t nm = block_nan_tmp[blk];
            if (eff_rank > 0u && !block_is_g0[blk]) {
                scar_eval_2d_per_rank_scar_slice_f32(ta_buf, tb_buf, (const uint8_t*)gamma_ranks, r, c0, valid, cols, eff_rank, scar_blk);
            } else {
                memset(scar_blk, 0, (size_t)valid * sizeof(float));
            }
            for (uint32_t j = 0u; j < valid; ++j) {
                uint32_t c = c0 + j;
                uint32_t orig_bits = scar_ld_u32(&srow[c]);
                int orig_is_finite = ((orig_bits & 0x7F800000u) != 0x7F800000u);
                float orig_v = orig_is_finite ? scar_bits_to_f32(orig_bits) : 0.0f;
                float rec_v = 0.0f;
                uint32_t rec_bits = 0u;
                if (((nm >> j) & 1ULL) != 0ULL) {
                    rec_bits = 0x7FC00000u; /* Canonical IEEE-754 +qNaN restored by POPCNT_NANMASK */
                } else if (block_is_g0[blk] || (((zm >> j) & 1ULL) != 0ULL)) {
                    if (((nzm >> j) & 1ULL) != 0ULL) {
                        rec_v = -0.0f;
                        rec_bits = 0x80000000u;
                    } else {
                        rec_v = 0.0f;
                        rec_bits = 0x00000000u;
                    }
                } else {
                    rec_v = scar_unscale_bilateral_2e_f64((double)scar_blk[j] + (double)lrow[c], rmq, re, col_m_q[c], col_exp2[c]);
                    rec_bits = scar_f32_to_bits(rec_v);
                }
                int need_spike = 0;
                float err = 0.0f;
                if (use_exact) {
                    if (orig_bits != rec_bits) {
                        need_spike = 1;
                        err = orig_is_finite ? (float)fabs((double)orig_v - (double)rec_v) : (float)INFINITY;
                    }
                } else if (!orig_is_finite) {
                    /* Canonical +qNaN (0x7FC00000u) already matches rec_bits via POPCNT_NANMASK (0 spikes!);
                     * non-canonical NaN payloads (-qNaN/sNaN/custom) and +/-Inf emit exact CSR spikes. */
                    if (orig_bits != rec_bits) {
                        need_spike = (use_abs_tol || use_rel_tol) ? 1 : ((spike_cap > 0u) ? 2 : 0);
                        err = (float)INFINITY;
                    }
                } else {
                    double d_err = fabs((double)orig_v - (double)rec_v);
                    /* Clamp finite error to FLT_MAX so +INFINITY stays strictly exclusive to !orig_is_finite */
                    err = (d_err > (double)FLT_MAX) ? FLT_MAX : (float)d_err;
                    if (use_abs_tol) {
                        if ((orig_bits == 0x80000000u && rec_bits != 0x80000000u) ||
                            d_err > cfg.abs_tolerance) {
                            need_spike = 1;
                        }
                    } else if (use_rel_tol) {
                        if (orig_bits == 0x80000000u && rec_bits != 0x80000000u) {
                            need_spike = 1;
                        } else {
                            double local_ref = ldexp((double)row_m_q[r] * (double)col_m_q[c], (int)row_exp2[r] + (int)col_exp2[c]);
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
                               (d_err > 0.0 || (orig_bits == 0x80000000u && rec_bits != 0x80000000u))) {
                        if (err == 0.0f) {
                            err = 1.40129846432481707e-45f; /* FLT_TRUE_MIN: lowest positive Top-K heap priority */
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
    }

    if (num_spikes > 1u) {
        qsort(cands, num_spikes, sizeof(ScarSpikeCandidate), scar_cmp_spike_row_col);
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
    size_t scales_bytes = (size_t)num_blocks * sizeof(float) + (has_adaptive_d4 ? (256u * 16u) : 0u);
    off += SCAR_ALIGN64(scales_bytes);

    size_t zmask_off = 0u;
    if (partial_z_blocks > 0u) {
        zmask_off = off;
        size_t zm_bytes = 8u + (size_t)dir_words * 8u + (size_t)partial_z_blocks * 8u + (size_t)dir_words * 4u;
        off += SCAR_ALIGN64(zm_bytes);
    }

    size_t nzero_off = 0u;
    if (neg_zero_blocks > 0u) {
        nzero_off = off;
        size_t nz_bytes = 8u + (size_t)dir_words * 8u + (size_t)neg_zero_blocks * 8u + (size_t)dir_words * 4u;
        off += SCAR_ALIGN64(nz_bytes);
    }

    size_t nanmask_off = 0u;
    if (nan_blocks > 0u) {
        nanmask_off = off;
        size_t nm_bytes = 8u + (size_t)dir_words * 8u + (size_t)nan_blocks * 8u + (size_t)dir_words * 4u;
        off += SCAR_ALIGN64(nm_bytes);
    }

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

    /* Alignment-safe DRY POPCNT section writer (H1/BUG-10) */
    if (partial_z_blocks > 0u) {
        scar_write_popcnt_section(dst + zmask_off, block_zmask_tmp, num_blocks, dir_words, partial_z_blocks);
    }

    if (neg_zero_blocks > 0u) {
        scar_write_popcnt_section(dst + nzero_off, block_nzero_tmp, num_blocks, dir_words, neg_zero_blocks);
    }

    if (nan_blocks > 0u) {
        scar_write_popcnt_section(dst + nanmask_off, block_nan_tmp, num_blocks, dir_words, nan_blocks);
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
    hdr.payload_crc32 = scar_crc32_compute(dst + 64u, off - 64u, 0u);
    memcpy(dst, &hdr, 60u);
    hdr.hdr_crc32 = scar_crc32_compute(dst, 60u, 0u);
    memcpy(dst, &hdr, 64u);
    encoded_len = off;

cleanup:
    if (owns_local) scar_arena_destroy(&local_arena);
    else if (arena != NULL) scar_arena_reset(arena, saved_mark);
    return encoded_len;
}

/* ============================================================================
 * 7. ScarBlockViewV6 Zero-Copy Bind (Law 1 Order + Full Fail-Closed Validation)
 * ============================================================================ */

static int scar_validate_popcnt_dir_strict(
    const uint8_t* sec_ptr,
    uint32_t dir_words,
    uint32_t active_cnt,
    uint32_t num_blocks
) {
    const uint8_t* p_dir = sec_ptr + 8u;
    const uint8_t* p_prf = p_dir + (size_t)dir_words * 8u + (size_t)active_cnt * 8u;
    uint64_t running = 0ULL;
    for (uint32_t w = 0u; w < dir_words; ++w) {
        uint32_t stored_pref = scar_ld_u32(p_prf + (size_t)w * 4u);
        if ((uint64_t)stored_pref != running) return -1;
        uint64_t dw = scar_ld_u64(p_dir + (size_t)w * 8u);
        /* Verify trailing bits >= num_blocks in last directory word are strictly zero */
        if (w + 1u == dir_words) {
            uint32_t rem = num_blocks & 63u;
            if (rem != 0u) {
                uint64_t valid_mask = (1ULL << rem) - 1ULL;
                if ((dw & ~valid_mask) != 0ULL) return -1;
            }
        }
        running += scar_popcnt_u64(dw);
    }
    return (running == (uint64_t)active_cnt) ? 0 : -1;
}

int scar_block_view_v6_bind(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarBlockViewV6* out_view
) {
    if (base == NULL || out_view == NULL || byte_len < 128u) return -1;
    scar_sci_ensure_luts();
    memset(out_view, 0, sizeof(*out_view));

    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARv6\0\0", 8u) != 0 || hdr.version != 6u) return -1;
    if (hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) return -1;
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

    uint64_t expect_padded64 = ((uint64_t)h2.cols + 63ULL) & ~63ULL;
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

    /* Strict subflag consistency (M1 / BUG-11 / CH-6c) */
    if ((subflags & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        if (subflags != SCAR_SCI2D_SUBFLAG_RAW_BYPASS || h2.scar_rank != 0u || hdr.num_spikes != 0u ||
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

    if ((subflags & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0u) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA) != 0u) != (h2.scar_rank > 0u)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u) != (hdr.num_spikes > 0u)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u) != ((hdr.flags & SCAR_V6_FLAG_ZERO_MASK) != 0u)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) != ((hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u)) return -1;
    if (((subflags & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u) != ((hdr.flags & SCAR_V6_FLAG_F32_SPIKE) != 0u)) return -1;
    if ((subflags & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u && hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4) return -1;

    /* Law 1 Phase A: Collect ALL spans & verify bounds + disjointness BEFORE reading payload contents! */
    ScarSpan64 spans[13];
    size_t n_spans = 0u;
    spans[n_spans++] = (ScarSpan64){0ULL, 128ULL};

    uint64_t deq_bytes = ((uint64_t)h2.rows + (uint64_t)h2.cols) * 4ULL;
    if ((h2.deq_offset & 63u) != 0u || (uint64_t)h2.deq_offset > byte_len || deq_bytes > byte_len - h2.deq_offset) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)h2.deq_offset, (uint64_t)h2.deq_offset + deq_bytes};

    uint32_t gamma_off = h2.reserved[2];
    if (h2.scar_rank > 0u) {
        uint64_t gamma_bytes = (uint64_t)h2.scar_rank * 4ULL;
        uint64_t ta_bytes = (uint64_t)h2.scar_rank * (uint64_t)scar_ternary_row_bytes(h2.cols);
        uint64_t tb_bytes = (uint64_t)h2.rows * (uint64_t)scar_ternary_row_bytes(h2.scar_rank);
        if ((gamma_off & 63u) != 0u || (h2.ta_offset & 63u) != 0u || (h2.tb_offset & 63u) != 0u) return -1;
        if (gamma_off > byte_len || gamma_bytes > byte_len - gamma_off) return -1;
        if (h2.ta_offset > byte_len || ta_bytes > byte_len - h2.ta_offset) return -1;
        if (h2.tb_offset > byte_len || tb_bytes > byte_len - h2.tb_offset) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)gamma_off, (uint64_t)gamma_off + gamma_bytes};
        spans[n_spans++] = (ScarSpan64){(uint64_t)h2.ta_offset, (uint64_t)h2.ta_offset + ta_bytes};
        spans[n_spans++] = (ScarSpan64){(uint64_t)h2.tb_offset, (uint64_t)h2.tb_offset + tb_bytes};
    } else if (gamma_off != 0u || h2.ta_offset != 0u || h2.tb_offset != 0u || h2.gamma_scar != 0.0f) {
        return -1;
    }

    uint64_t code_stride = (hdr.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8ULL : 16ULL;
    uint64_t codes_bytes = (uint64_t)hdr.num_blocks * code_stride;
    int has_adapt_d4 = ((subflags & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u) ? 1 : 0;
    uint64_t scales_bytes = (uint64_t)hdr.num_blocks * 4ULL + (has_adapt_d4 ? (256ULL * 16ULL) : 0ULL);
    if ((hdr.codes_offset & 63u) != 0u || (hdr.scales_offset & 63u) != 0u) return -1;
    if (hdr.codes_offset > byte_len || codes_bytes > byte_len - hdr.codes_offset) return -1;
    if (hdr.scales_offset > byte_len || scales_bytes > byte_len - hdr.scales_offset) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.codes_offset, (uint64_t)hdr.codes_offset + codes_bytes};
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.scales_offset, (uint64_t)hdr.scales_offset + scales_bytes};

    uint32_t dir_words = (uint32_t)(((uint64_t)hdr.num_blocks + 63ULL) >> 6);
    uint32_t zm_active = 0u, nz_active = 0u, nan_active = 0u;
    uint32_t zoff = h2.reserved[3], noff = h2.reserved[4], soff = h2.reserved[5];
    uint32_t nan_off = ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) ? hdr.masks_offset : 0u;

    if ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u) {
        if ((zoff & 63u) != 0u || zoff > byte_len || 8u > byte_len - zoff) return -1;
        zm_active = scar_ld_u32(base + zoff);
        uint32_t zm_dw = scar_ld_u32(base + zoff + 4u);
        if (zm_dw != dir_words || zm_active == 0u || zm_active > hdr.num_blocks) return -1;
        uint64_t zm_bytes = 8ULL + (uint64_t)dir_words * 12ULL + (uint64_t)zm_active * 8ULL;
        if (zm_bytes > byte_len - zoff) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)zoff, (uint64_t)zoff + zm_bytes};
    } else if (zoff != 0u) {
        return -1;
    }

    if ((subflags & SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK) != 0u) {
        if ((noff & 63u) != 0u || noff > byte_len || 8u > byte_len - noff) return -1;
        nz_active = scar_ld_u32(base + noff);
        uint32_t nz_dw = scar_ld_u32(base + noff + 4u);
        if (nz_dw != dir_words || nz_active == 0u || nz_active > hdr.num_blocks) return -1;
        uint64_t nz_bytes = 8ULL + (uint64_t)dir_words * 12ULL + (uint64_t)nz_active * 8ULL;
        if (nz_bytes > byte_len - noff) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)noff, (uint64_t)noff + nz_bytes};
    } else if (noff != 0u) {
        return -1;
    }

    if ((subflags & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u) {
        if ((nan_off & 63u) != 0u || nan_off > byte_len || 8u > byte_len - nan_off) return -1;
        nan_active = scar_ld_u32(base + nan_off);
        uint32_t nan_dw = scar_ld_u32(base + nan_off + 4u);
        if (nan_dw != dir_words || nan_active == 0u || nan_active > hdr.num_blocks) return -1;
        uint64_t nan_bytes = 8ULL + (uint64_t)dir_words * 12ULL + (uint64_t)nan_active * 8ULL;
        if (nan_bytes > byte_len - nan_off) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)nan_off, (uint64_t)nan_off + nan_bytes};
    } else if (hdr.masks_offset != zoff) {
        return -1;
    }

    uint64_t offs_aligned = 0ULL;
    if ((subflags & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u) {
        if (hdr.spikes_offset != soff) return -1;
        offs_aligned = SCAR_ALIGN64_U64(((uint64_t)h2.rows + 1ULL) * 4ULL);
        uint64_t sp_bytes = offs_aligned + (uint64_t)hdr.num_spikes * sizeof(ScarSci2DSpikeEntry);
        if ((soff & 63u) != 0u || soff > byte_len || sp_bytes > byte_len - soff) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)soff, (uint64_t)soff + sp_bytes};
    } else if (soff != 0u || hdr.spikes_offset != 0u) {
        return -1;
    }

    if (!scar_spans64_verify_disjoint(spans, n_spans)) return -1;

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
            if (!isfinite(gk) || gk < 0.0f) return -1;
        }
        if (scar_ternary_matrix_validate_2bit(out_view->ta_2bit, h2.scar_rank, h2.cols) != 0 ||
            scar_ternary_matrix_validate_2bit(out_view->tb_2bit, h2.rows, h2.scar_rank) != 0) {
            return -1;
        }
    }

    out_view->codes_u8 = base + hdr.codes_offset;
    out_view->block_scales = base + hdr.scales_offset;
    for (uint32_t b = 0u; b < hdr.num_blocks; ++b) {
        float s = scar_ld_f32(base + hdr.scales_offset + (size_t)b * 4u);
        if (!isfinite(s) || (s < 0.0f && s != SCAR_SCI2D_G0_SCALE_SENTINEL)) return -1;
    }
    if (has_adapt_d4) {
        const uint8_t* lut_p = base + hdr.scales_offset + (size_t)hdr.num_blocks * 4u;
        out_view->d4_lut256 = lut_p;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (scar_ld_f32(lut_p + (size_t)i * 4u) != 0.0f) return -1; /* Vacuum slot must be 0 */
        }
        for (uint32_t i = 0u; i < 256u * 4u; ++i) {
            if (!isfinite(scar_ld_f32(lut_p + (size_t)i * 4u))) return -1;
        }
    }

    if (zm_active > 0u) {
        if (scar_validate_popcnt_dir_strict(base + zoff, dir_words, zm_active, hdr.num_blocks) != 0) return -1;
        out_view->zmask_active_cnt = zm_active;
        out_view->zmask_dir_u64 = base + zoff + 8u;
        out_view->zmask_words_u64 = base + zoff + 8u + (size_t)dir_words * 8u;
        out_view->zmask_prefix_u32 = base + zoff + 8u + (size_t)dir_words * 8u + (size_t)zm_active * 8u;
    }

    if (nz_active > 0u) {
        if (scar_validate_popcnt_dir_strict(base + noff, dir_words, nz_active, hdr.num_blocks) != 0) return -1;
        out_view->nzero_active_cnt = nz_active;
        out_view->nzero_dir_u64 = base + noff + 8u;
        out_view->nzero_words_u64 = base + noff + 8u + (size_t)dir_words * 8u;
        out_view->nzero_prefix_u32 = base + noff + 8u + (size_t)dir_words * 8u + (size_t)nz_active * 8u;
    }

    if (nan_active > 0u) {
        if (scar_validate_popcnt_dir_strict(base + nan_off, dir_words, nan_active, hdr.num_blocks) != 0) return -1;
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

    if ((subflags & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u) {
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

int scar_v6_read_2d_block_o1(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t col_block_idx,
    float out_block64[64]
) {
    if (view == NULL || out_block64 == NULL || !view->is_2d) return -1;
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
    float bscale = scar_ld_f32(view->block_scales + (size_t)blk * 4u);
    uint64_t zm = scar_popcnt_prefix_lookup(view->zmask_dir_u64, view->zmask_prefix_u32,
                                            view->zmask_words_u64, dir_words, view->zmask_active_cnt, blk);
    uint64_t nzm = scar_popcnt_prefix_lookup(view->nzero_dir_u64, view->nzero_prefix_u32,
                                             view->nzero_words_u64, dir_words, view->nzero_active_cnt, blk);
    uint64_t nm = scar_popcnt_prefix_lookup(view->nan_dir_u64, view->nan_prefix_u32,
                                            view->nan_words_u64, dir_words, view->nan_active_cnt, blk);
    const uint32_t kCanonQNaN = 0x7FC00000u;

    /* C4/BUG-01 fix: Gate G0 fast path ONLY when bscale == -1.0f sentinel or (bscale == 0 && scar_rank == 0) */
    if (bscale < 0.0f || (bscale == 0.0f && view->hdr2d.scar_rank == 0u)) {
        for (uint32_t j = 0u; j < valid; ++j) {
            if (((nm >> j) & 1ULL) != 0ULL) {
                memcpy(&out_block64[j], &kCanonQNaN, sizeof(uint32_t));
            } else {
                out_block64[j] = (((nzm >> j) & 1ULL) != 0ULL) ? -0.0f : 0.0f;
            }
        }
        if (valid < 64u) memset(out_block64 + valid, 0, (size_t)(64u - valid) * sizeof(float));
    } else {
        float lat[64];
        if (bscale == 0.0f) {
            memset(lat, 0, sizeof(lat));
        } else {
            /* CHG-05: Load UNIT lattice codeword FIRST, run FWHT-64 & signs64, THEN scale by bscale */
            if (view->hdr.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
                const uint8_t* c8 = view->codes_u8 + (size_t)blk * 8u;
                for (int o = 0; o < 8; ++o) {
                    const float* cw = e8_lut[c8[o]];
                    for (int j = 0; j < 8; ++j) lat[o * 8 + j] = cw[j];
                }
            } else {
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
            }
            scar_simd_fwht64_batch_f32(lat, 1u, NULL);
            if (bscale > 1e35f) {
                const float bs1 = bscale * (1.0f / 1024.0f);
                for (int i = 0; i < 64; ++i) {
                    float s_lat = lat[i] * g_sci_signs64[i];
                    lat[i] = scar_sanitize_f32((s_lat * bs1) * 1024.0f);
                }
            } else {
                for (int i = 0; i < 64; ++i) {
                    lat[i] = scar_sanitize_f32((lat[i] * g_sci_signs64[i]) * bscale);
                }
            }
        }

        float sc_slice[64];
        if (view->hdr2d.scar_rank > 0u) {
            scar_eval_2d_per_rank_scar_slice_f32(view->ta_2bit, view->tb_2bit, view->gamma_ranks,
                                                 row_idx, c0, valid, view->cols, view->hdr2d.scar_rank, sc_slice);
        } else {
            memset(sc_slice, 0, (size_t)valid * sizeof(float));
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
                out_block64[j] = scar_unscale_bilateral_2e_f64((double)sc_slice[j] + (double)lat[j], rmq, re, cmq, ce);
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

int scar_v6_gather_2d_blocks_o1(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    float* out_blocks64
) {
    if (view == NULL || row_indices == NULL || col_block_indices == NULL || out_blocks64 == NULL) return -1;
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
    uint32_t r = (uint32_t)r_sz;
    float blk64[64];
    float* drow = ctx->dst + (size_t)r * (size_t)ctx->view->cols;
    for (uint32_t cb = 0u; cb < ctx->view->blocks_per_row; ++cb) {
        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= ctx->view->cols) ? 64u : (ctx->view->cols - c0);
        scar_v6_read_2d_block_o1(ctx->view, r, cb, blk64);
        memcpy(drow + c0, blk64, (size_t)valid * sizeof(float));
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
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64_raw(cap);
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
    float* arr = (float*)scar_aligned_alloc64_raw(n * sizeof(float));
    if (arr == NULL) { scar_mmap_close(&mv); return -1; }
    size_t dec = scar_sci2d_decode_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, arr, n, &r, &c);
    scar_mmap_close(&mv);
    if (dec != n) { free(arr); return -1; }
    *out_data = arr;
    *out_rows = r;
    *out_cols = c;
    return 0;
}

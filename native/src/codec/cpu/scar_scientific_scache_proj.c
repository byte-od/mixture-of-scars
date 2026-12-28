/*
 * native/src/c99/scar_scientific_scache_proj.c
 *
 * Sovereign C11 Implementation of:
 *   1. ScarPhysicalSCacheO1 (MIG-05, Quebra 4):
 *      - Single pre-allocated O(1) arena with overflow-checked sizing (delta_bytes == 0 across all T -> inf)
 *      - Per-channel 2^E-equivariant FP64 Welford/EWMA sensor calibration (ZERO 1e-6 floor, immune to
 *        all-zero 0/0 NaN, 1e-300 underflow, FLT_MAX/1e200 poisoning, and heterogeneous channel blinding)
 *      - Bidirectional post-burst variance relaxation (captures 18-sigma faults after bursts)
 *      - Nominal calm anchor anti-DC-inversion (0 false alarms when stuck DC plateau returns to nominal)
 *      - Per-slot 2^E-equilibrated Dual Biorthogonal Cholesky partial-cue recall (0 malloc, exact on LIGO 1e-19
 *        and mixed 1e+20/1e-20 slots, observed_mask_u8, unbiased masked W_fast residual)
 *      - Sign-aligned Grassmannian anti-lockout slot merging + hardened .uscar v2 online RRR overflow drain
 *   2. ScarObliqueProjector (MIG-06, Quebra 2):
 *      - Branch A: GoldenSlice orthogonal projector P_perp = I - U U^T
 *      - Branch B: Behrens-Scharf oblique projector with TRUE multi-rank subspace principal-angle SVD
 *                  (guarantees thermal noise gain <= 1/sin^2(theta_min) for all ranks >= 1)
 *      - Branch C: Blind coexistence fail-safe (FORBIDS C_cal @ V_perp; rank-aware MP spectral gate +
 *                  pure OSP in U_S^perp; SCAR_PROJ_MODE_AUTO defaults fail-closed to Branch C when U_S given)
 *      - Zero-malloc hot-path apply (stack coefficients up to rank 256, memmove, NaN/FLT_MAX safe)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"
#include "scar_operator_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 0. Checked Arithmetic, IEEE-754 Sanitization & Symmetric Jacobi Eigensolver
 *    (scar_checked_{add,mul}_sz & scar_ld_f32 reused 100% DRY from scar_codec_internal.h)
 * ============================================================================ */

typedef struct {
    const double* mat;
    double*       gram_out;
    uint32_t      dim;
    uint32_t      num_frames;
} ScarSc2GramCtx;

static void scar_sc2_gram_upper_row_worker(size_t i_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarSc2GramCtx* ctx = (ScarSc2GramCtx*)user_ctx;
    uint32_t i = (uint32_t)i_sz;
    uint32_t dim = ctx->dim;
    uint32_t nf = ctx->num_frames;
    const double* ri = ctx->mat + (size_t)i * (size_t)nf;
    double* gi = ctx->gram_out + (size_t)i * (size_t)dim;
    for (uint32_t j = i; j < dim; ++j) {
        const double* rj = ctx->mat + (size_t)j * (size_t)nf;
        double acc = 0.0;
        for (uint32_t t = 0u; t < nf; ++t) acc += ri[t] * rj[t];
        gi[j] = acc;
    }
}

static void scar_sc2_gram_sym_f64(
    const double* mat,
    uint32_t dim,
    uint32_t num_frames,
    double* gram_out
) {
    ScarSc2GramCtx ctx;
    ctx.mat        = mat;
    ctx.gram_out   = gram_out;
    ctx.dim        = dim;
    ctx.num_frames = num_frames;
    scar_parallel_chunks_run((size_t)dim, (dim >= 16u && num_frames >= 64u) ? 16u : SIZE_MAX, scar_sc2_gram_upper_row_worker, &ctx);
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t j = i + 1u; j < dim; ++j) {
            gram_out[(size_t)j * (size_t)dim + i] = gram_out[(size_t)i * (size_t)dim + j];
        }
    }
}

static inline double scar_sc2_sanitize_f64(double x) {
    if (scar_isnan_f64(x)) return 0.0;
    if (!scar_isfinite_f64(x)) return (x > 0.0) ? (double)FLT_MAX : -(double)FLT_MAX;
    return x;
}

static inline double scar_clamp_f64_1e150(double v) {
    if (scar_isnan_f64(v)) return 0.0;
    if (v > 1e150) return 1e150;
    if (v < -1e150) return -1e150;
    return v;
}

/* ============================================================================
 * 1. Canonical Symmetric PSD Eigensolver Wrapper (DRY-01 -> scar_sym_jacobi_eig_f64)
 * ============================================================================ */

/* Fail-closed PSD wrapper around canonical scar_sym_jacobi_eig_f64 (scar_codec_internal.h):
 * rejects non-finite entries and clamps tiny negative numerical noise eigenvalues to 0.0. */
static int scar_sc2_psd_eig_f64(uint32_t n, double* a_sym, double* v_out, double* evals_out) {
    if (n == 0u || a_sym == NULL || v_out == NULL || evals_out == NULL) return -1;
    const size_t nn = (size_t)n;
    if (nn > SIZE_MAX / nn) return -1;
    for (size_t idx = 0u; idx < nn * nn; ++idx) {
        if (!scar_isfinite_f64(a_sym[idx])) return -1;
    }
    scar_sym_jacobi_eig_f64(n, a_sym, evals_out, v_out);
    for (size_t i = 0u; i < nn; ++i) {
        if (!scar_isfinite_f64(evals_out[i])) return -1;
        if (!(evals_out[i] > 0.0)) evals_out[i] = 0.0;
    }
    return 0;
}

/* ============================================================================
 * 2. ScarPhysicalSCacheO1 (MIG-05 — Solves Quebra 4 Completely)
 * ============================================================================ */

void scar_phys_scache_default_config(ScarPhysicalSCacheConfig* cfg, uint32_t channels, uint32_t num_slots) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->channels = (channels > 0u) ? channels : 64u;
    cfg->num_slots = (num_slots > 0u) ? num_slots : 48u;
    cfg->surprise_threshold = 3.5f;
    cfg->ema_decay = 0.99f;
    cfg->fast_relax_decay = 0.80f;
    cfg->biorth_lambda = 1e-2f;
    cfg->grassmann_merge_cos = 0.94f;
    cfg->w_fast_lr = 0.05f;
    cfg->w_fast_blend = 0.08f;
    cfg->warmup_steps = 24u;
}

int scar_phys_scache_init(ScarPhysicalSCacheO1* sc, const ScarPhysicalSCacheConfig* cfg) {
    if (sc == NULL || cfg == NULL || cfg->channels == 0u || cfg->num_slots == 0u) {
        return -1;
    }
    /* Guard signed (int) Cholesky & practical O(C^2 + M^2) arena bounds */
    if (cfg->channels > 65536u || cfg->num_slots > 65536u) {
        return -1;
    }
    memset(sc, 0, sizeof(*sc));
    sc->cfg = *cfg;

    /* Sanitize EVERY float config field against NaN, +-Inf, and unstable ranges (H3/S2-BUG-10) */
    if (!scar_isfinite_f32(sc->cfg.ema_decay) || sc->cfg.ema_decay <= 0.0f || sc->cfg.ema_decay >= 1.0f) {
        sc->cfg.ema_decay = 0.99f;
    }
    if (!scar_isfinite_f32(sc->cfg.fast_relax_decay) || sc->cfg.fast_relax_decay <= 0.0f || sc->cfg.fast_relax_decay >= 1.0f) {
        sc->cfg.fast_relax_decay = 0.80f;
    }
    if (!scar_isfinite_f32(sc->cfg.biorth_lambda) || sc->cfg.biorth_lambda <= 0.0f) {
        sc->cfg.biorth_lambda = 1e-2f;
    }
    if (!scar_isfinite_f32(sc->cfg.surprise_threshold) || sc->cfg.surprise_threshold <= 0.0f) {
        sc->cfg.surprise_threshold = 3.5f;
    }
    if (!scar_isfinite_f32(sc->cfg.grassmann_merge_cos) || sc->cfg.grassmann_merge_cos <= 0.0f || sc->cfg.grassmann_merge_cos > 1.0f) {
        sc->cfg.grassmann_merge_cos = 0.94f;
    }
    if (!scar_isfinite_f32(sc->cfg.w_fast_lr) || sc->cfg.w_fast_lr < 0.0f || sc->cfg.w_fast_lr > 1.0f) {
        sc->cfg.w_fast_lr = 0.05f;
    }
    if (!scar_isfinite_f32(sc->cfg.w_fast_blend) || sc->cfg.w_fast_blend < 0.0f || sc->cfg.w_fast_blend > 1.0f) {
        sc->cfg.w_fast_blend = 0.08f;
    }
    if (sc->cfg.warmup_steps < 2u) {
        sc->cfg.warmup_steps = 2u;
    }

    size_t C = (size_t)sc->cfg.channels;
    size_t M = (size_t)sc->cfg.num_slots;
    size_t mc = 0u, cc = 0u, mm = 0u;
    size_t b_c_f64 = 0u, b_mc_u16 = 0u, b_m_i16 = 0u, b_m_i64 = 0u, b_m_f32 = 0u, b_m_u32 = 0u, b_cc_f32 = 0u;
    if (scar_checked_mul_sz(M, C, &mc) != 0 ||
        scar_checked_mul_sz(C, C, &cc) != 0 ||
        scar_checked_mul_sz(M, M, &mm) != 0 ||
        scar_checked_mul_sz(C, sizeof(double), &b_c_f64) != 0 ||
        scar_checked_mul_sz(mc, sizeof(uint16_t), &b_mc_u16) != 0 ||
        scar_checked_mul_sz(M, sizeof(int16_t), &b_m_i16) != 0 ||
        scar_checked_mul_sz(M, sizeof(int64_t), &b_m_i64) != 0 ||
        scar_checked_mul_sz(M, sizeof(float), &b_m_f32) != 0 ||
        scar_checked_mul_sz(M, sizeof(uint32_t), &b_m_u32) != 0 ||
        scar_checked_mul_sz(cc, sizeof(float), &b_cc_f32) != 0) {
        return -1;
    }

    /* Pre-allocated scratch layout (0 malloc in ingest / recall / .uscar v2 drain & recall):
     *   [0 .. M*M-1]                  : gram (or ingest_f32 f64 staging in [0 .. C-1])
     *   [M*M .. M*M + M - 1]          : rhs
     *   [M*M + M .. + M*C - 1]        : unpacked/equilibrated slots [M, C]
     *   [M*M + M + M*C .. + C - 1]    : cue_d / unitized u / tmp_slot (disjoint from [0..C)!)
     *   [+ C .. + 2*C - 1]            : drain float buffers q_f[C] + y_f[C] / recall wf_vec[C] floats
     *   [+ 2*C .. + 4*C - 1]          : .uscar v2 recall accumulation uscar_rec[C] + uscar_tmp[C]
     *   [+ 4*C .. + 4*C + 3*M - 1]    : per-slot active idx, obs_exp2, obs_norm (3*M doubles)
     *   [+ 4*C + 3*M .. + 4*M - 1]    : Tsallis-1.5 float buffers scores[M] + probs[M] (2*M floats == M doubles)
     *   [+ 4*C + 4*M .. + 7*M - 1]    : cone_idx[M], cone_sgn[M], cone_cap[M] (3*M doubles)
     */
    size_t scr_d = 0u, b_scr = 0u;
    if (scar_checked_add_sz(mm, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, mc, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, C, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, C, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, C, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, C, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, M, &scr_d) != 0 ||
        scar_checked_add_sz(scr_d, 32u, &scr_d) != 0 ||
        scar_checked_mul_sz(scr_d, sizeof(double), &b_scr) != 0) {
        return -1;
    }

    /* Single fixed O(1) arena allocation (delta_bytes == 0 across all T -> inf!) */
    size_t off = 0u;
    size_t off_ema_m = 0u, off_ema_v = 0u, off_nom_m = 0u, off_nom_v = 0u;
    size_t off_sval = 0u, off_sexp = 0u, off_sts = 0u, off_ssur = 0u, off_shit = 0u;
    size_t off_wfast = 0u, off_scr = 0u;
    if (scar_checked_add_align64(&off, b_c_f64,  &off_ema_m) != 0 ||
        scar_checked_add_align64(&off, b_c_f64,  &off_ema_v) != 0 ||
        scar_checked_add_align64(&off, b_c_f64,  &off_nom_m) != 0 ||
        scar_checked_add_align64(&off, b_c_f64,  &off_nom_v) != 0 ||
        scar_checked_add_align64(&off, b_mc_u16, &off_sval)  != 0 ||
        scar_checked_add_align64(&off, b_m_i16,  &off_sexp)  != 0 ||
        scar_checked_add_align64(&off, b_m_i64,  &off_sts)   != 0 ||
        scar_checked_add_align64(&off, b_m_f32,  &off_ssur)  != 0 ||
        scar_checked_add_align64(&off, b_m_u32,  &off_shit)  != 0 ||
        scar_checked_add_align64(&off, b_cc_f32, &off_wfast) != 0 ||
        scar_checked_add_align64(&off, b_scr,    &off_scr)   != 0) {
        return -1;
    }

    void* mem = scar_aligned_alloc64(off);
    if (mem == NULL) {
        return -1;
    }
    memset(mem, 0, off);
    uint8_t* base = (uint8_t*)mem;
    sc->arena_ptr = mem;
    sc->total_allocated_bytes = off;
    sc->ema_mean      = (double*)(base + off_ema_m);
    sc->ema_std       = (double*)(base + off_ema_v);
    sc->nominal_mean  = (double*)(base + off_nom_m);
    sc->nominal_std   = (double*)(base + off_nom_v);
    sc->slot_vals_f16 = (uint16_t*)(base + off_sval);
    sc->slot_exp2     = (int16_t*)(base + off_sexp);
    sc->slot_ts       = (int64_t*)(base + off_sts);
    sc->slot_surprise = (float*)(base + off_ssur);
    sc->slot_hits     = (uint32_t*)(base + off_shit); /* 0u == empty slot (supports ANY signed slot_ts!) */
    sc->w_fast        = (float*)(base + off_wfast);
    sc->recall_scratch = (double*)(base + off_scr);

    for (size_t m = 0u; m < M; ++m) {
        sc->slot_ts[m] = -1;
        sc->slot_hits[m] = 0u;
    }
    return 0;
}

void scar_phys_scache_free(ScarPhysicalSCacheO1* sc) {
    if (sc == NULL) return;
    if (sc->arena_ptr != NULL) {
        free(sc->arena_ptr);
    }
    memset(sc, 0, sizeof(*sc));
}

size_t scar_phys_scache_physical_bytes(const ScarPhysicalSCacheO1* sc) {
    if (sc == NULL || sc->arena_ptr == NULL) return 0u;
    size_t C = (size_t)sc->cfg.channels;
    size_t M = (size_t)sc->cfg.num_slots;
    size_t mc = 0u, cc = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, tot = 0u;
    if (scar_checked_mul_sz(M, C, &mc) != 0 ||
        scar_checked_mul_sz(C, C, &cc) != 0 ||
        scar_checked_mul_sz(mc, sizeof(uint16_t), &b1) != 0 ||
        scar_checked_mul_sz(M, sizeof(int16_t) + sizeof(int64_t) + sizeof(float) + sizeof(uint32_t), &b2) != 0 ||
        scar_checked_mul_sz(cc, sizeof(float), &b3) != 0 ||
        scar_checked_mul_sz(C, 4u * sizeof(double), &b4) != 0 ||
        scar_checked_add_sz(b1, b2, &tot) != 0 ||
        scar_checked_add_sz(tot, b3, &tot) != 0 ||
        scar_checked_add_sz(tot, b4, &tot) != 0) {
        return 0u;
    }
    return tot;
}

static void scar_phys_store_slot_2e(
    ScarPhysicalSCacheO1* sc,
    uint32_t slot_idx,
    const double* frame_c,
    int64_t timestamp_idx,
    float surprise
) {
    uint32_t C = sc->cfg.channels;
    double amax = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        double v = scar_sc2_sanitize_f64(frame_c[c]);
        double a = fabs(v);
        if (a > amax) amax = a;
    }
    int exp_i = 0;
    if (amax > 0.0) {
        (void)frexp(amax, &exp_i);
        if (exp_i < -1074) exp_i = -1074;
        if (exp_i > 1024) exp_i = 1024;
    }
    sc->slot_exp2[slot_idx] = (int16_t)exp_i;
    uint16_t* dst_f16 = sc->slot_vals_f16 + (size_t)slot_idx * (size_t)C;
    for (uint32_t c = 0u; c < C; ++c) {
        double v = ldexp(scar_sc2_sanitize_f64(frame_c[c]), -exp_i);
        uint16_t h = scar_f32_to_f16_bits(scar_clamp_f64_to_f32(v));
        /* D4 fix: at exp_i == 1024 (DBL_MAX), RNE rounding 0.99999 -> 1.0f would make ldexp(1.0, 1024) == +Inf! */
        if (exp_i == 1024 && (h & 0x7FFFu) >= SCAR_FP16_ONE_BITS) {
            h = (uint16_t)((h & 0x8000u) | 0x3BFFu);
        }
        dst_f16[c] = h;
    }
    sc->slot_ts[slot_idx] = timestamp_idx;
    sc->slot_surprise[slot_idx] = scar_isfinite_f32(surprise) ? surprise : 0.0f;
    sc->slot_hits[slot_idx] = 1u;
}

static void scar_phys_unpack_slot_f64(const ScarPhysicalSCacheO1* sc, uint32_t slot_idx, double* out_c) {
    uint32_t C = sc->cfg.channels;
    int exp_i = (int)sc->slot_exp2[slot_idx];
    const uint16_t* src_f16 = sc->slot_vals_f16 + (size_t)slot_idx * (size_t)C;
    for (uint32_t c = 0u; c < C; ++c) {
        out_c[c] = ldexp((double)scar_f16_bits_to_f32(src_f16[c]), exp_i);
    }
}

/* Unit-normalize a FP64 vector in 2^E scale (immune to 1e-300 underflow & 1e+300 overflow!) */
static int scar_phys_unitize_2e_f64(const double* src, uint32_t n, double* out_unit) {
    double amax = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double a = fabs(scar_sc2_sanitize_f64(src[i]));
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0)) {
        memset(out_unit, 0, (size_t)n * sizeof(double));
        return 0;
    }
    int e_m = 0;
    (void)frexp(amax, &e_m);
    double n2 = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double v = ldexp(scar_sc2_sanitize_f64(src[i]), -e_m);
        out_unit[i] = v;
        n2 += v * v;
    }
    if (!(n2 > 0.0) || !scar_isfinite_f64(n2)) {
        memset(out_unit, 0, (size_t)n * sizeof(double));
        return 0;
    }
    double inv_n = 1.0 / sqrt(n2);
    for (uint32_t i = 0u; i < n; ++i) out_unit[i] *= inv_n;
    return 1;
}

float scar_phys_scache_ingest_f64(
    ScarPhysicalSCacheO1* sc,
    const double* frame_c,
    int64_t timestamp_idx,
    ScarMmapView* optional_uscar_store
) {
    if (sc == NULL || frame_c == NULL || sc->arena_ptr == NULL) return 0.0f;
    if (optional_uscar_store != NULL) {
        sc->bound_uscar_store = optional_uscar_store;
    }
    uint32_t C = sc->cfg.channels;
    uint32_t M = sc->cfg.num_slots;
    uint64_t t_step = sc->frames_ingested;
    sc->frames_ingested = t_step + 1ULL;

    /* 1. Warmup phase: exact hypot-Welford RMS/std in FP64 (D1 fix: ZERO squaring underflow/overflow across 1e-308..1e+308!)
     *    Exact algebraic identity: sqrt(M2_k) = hypot(sqrt(M2_{k-1}), sqrt((k-1)/k) * |v - mean_{k-1}|). */
    if (t_step == 0ULL) {
        for (uint32_t c = 0u; c < C; ++c) {
            double v = scar_sc2_sanitize_f64(frame_c[c]);
            sc->ema_mean[c] = v;
            sc->ema_std[c] = 0.0;
            sc->nominal_mean[c] = v;
            sc->nominal_std[c] = 0.0;
        }
        sc->nominal_count = 1ULL;
        return 0.0f;
    }

    if (t_step < (uint64_t)sc->cfg.warmup_steps) {
        double k_d = (double)(t_step + 1ULL);
        double inv_n = 1.0 / k_d;
        double w_k = sqrt((double)t_step / k_d);
        double inv_sqrt_n = 1.0 / sqrt(k_d);
        for (uint32_t c = 0u; c < C; ++c) {
            double v = scar_sc2_sanitize_f64(frame_c[c]);
            double delta = v - sc->nominal_mean[c];
            if (!scar_isfinite_f64(delta)) {
                /* Safe 2^-1 scaled mean/delta when v and mean sit at opposite +-DBL_MAX extremes */
                double half_d = ldexp(v, -1) - ldexp(sc->nominal_mean[c], -1);
                sc->nominal_mean[c] += ldexp(half_d * inv_n, 1);
                double next_r = hypot(ldexp(sc->nominal_std[c], -1), w_k * fabs(half_d));
                double scaled_r = ldexp(next_r, 1);
                sc->nominal_std[c] = scar_isfinite_f64(scaled_r) ? scaled_r : (DBL_MAX * 0.5);
            } else {
                sc->nominal_mean[c] += delta * inv_n;
                double next_r = hypot(sc->nominal_std[c], w_k * fabs(delta));
                sc->nominal_std[c] = scar_isfinite_f64(next_r) ? next_r : (DBL_MAX * 0.5);
            }
            sc->ema_mean[c] = sc->nominal_mean[c];
            sc->ema_std[c] = sc->nominal_std[c] * inv_sqrt_n;
        }
        sc->nominal_count = t_step + 1ULL;
        if (t_step + 1ULL == (uint64_t)sc->cfg.warmup_steps) {
            for (uint32_t c = 0u; c < C; ++c) {
                sc->nominal_std[c] *= inv_sqrt_n;
                sc->ema_std[c] = sc->nominal_std[c];
            }
        }
        return 0.0f;
    }

    /* 2. Per-channel 2^E-equivariant RMS surprise (C2/C3/D1/S2-BUG-01 fix!):
     *    - Tracks std directly via hypot (NEVER squares 1e-300 -> 0 or 1e200 -> +Inf!)
     *    - eps_c depends STRICTLY on per-channel nominal state (NEVER on incoming adversarial spike or other channels!) */
    double thr = (double)sc->cfg.surprise_threshold;
    double z_cap = fmax(1e6, 2.0 * thr);
    if (z_cap > 1e150) z_cap = 1e150;

    double sum_z2_ema = 0.0;
    double sum_z2_nom = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        double v = scar_sc2_sanitize_f64(frame_c[c]);
        double nom_std = fmax(sc->nominal_std[c], 0.0);
        double nom_ref = fmax(nom_std, fabs(sc->nominal_mean[c]));
        double eps_c = fmax(nom_ref * 1e-12, DBL_MIN);

        double d_ema = fabs(v - sc->ema_mean[c]);
        double std_ema = fmax(fmax(sc->ema_std[c], 0.0), eps_c);
        double z_ema = (d_ema == 0.0) ? 0.0 : (d_ema / std_ema);
        if (!scar_isfinite_f64(z_ema) || z_ema > z_cap) z_ema = z_cap;
        sum_z2_ema += z_ema * z_ema;

        double d_nom = fabs(v - sc->nominal_mean[c]);
        double std_nom = fmax(nom_std, eps_c);
        double z_nom = (d_nom == 0.0) ? 0.0 : (d_nom / std_nom);
        if (!scar_isfinite_f64(z_nom) || z_nom > z_cap) z_nom = z_cap;
        sum_z2_nom += z_nom * z_nom;
    }
    double surp_ema = sqrt(sum_z2_ema / (double)C);
    double surp_nom = sqrt(sum_z2_nom / (double)C);
    if (!scar_isfinite_f64(surp_ema)) surp_ema = z_cap;
    if (!scar_isfinite_f64(surp_nom)) surp_nom = z_cap;

    /* Anti-DC-Inversion Rule (Quebra 4.3):
     * If frame has returned to the nominal calm distribution (surp_nom <= thr),
     * NEVER flag return-to-normal as an anomaly; immediately re-sync ema to nominal! */
    if (surp_nom <= thr) {
        sc->consec_anomaly_cnt = 0u;
        double d_calm = (double)sc->cfg.ema_decay;
        double d_fast = (double)sc->cfg.fast_relax_decay;
        const double s_keep_nom = sqrt(0.998);
        const double s_add_nom  = sqrt(0.002);
        for (uint32_t c = 0u; c < C; ++c) {
            double v = scar_sc2_sanitize_f64(frame_c[c]);
            double next_em = d_fast * sc->ema_mean[c] + (1.0 - d_fast) * v;
            if (scar_isfinite_f64(next_em)) sc->ema_mean[c] = next_em;
            double diff = fabs(v - sc->ema_mean[c]);
            double alpha_v = (diff < sc->ema_std[c]) ? (1.0 - d_fast) : (1.0 - d_calm);
            double next_es = hypot(sqrt(1.0 - alpha_v) * sc->ema_std[c], sqrt(alpha_v) * diff);
            sc->ema_std[c] = scar_isfinite_f64(next_es) ? next_es : sc->nominal_std[c];

            double next_nm = 0.998 * sc->nominal_mean[c] + 0.002 * v;
            if (scar_isfinite_f64(next_nm)) sc->nominal_mean[c] = next_nm;
            double nd = fabs(v - sc->nominal_mean[c]);
            double next_ns = hypot(s_keep_nom * sc->nominal_std[c], s_add_nom * nd);
            if (scar_isfinite_f64(next_ns)) sc->nominal_std[c] = next_ns;
        }
        return scar_clamp_f64_to_f32(surp_nom);
    }

    /* Effective surprise: max(surp_ema, surp_nom) — check threshold BEFORE any return clamping (L1/S2-BUG-10) */
    double surprise_raw = (surp_nom > surp_ema) ? surp_nom : surp_ema;
    double surprise = (surprise_raw > z_cap) ? z_cap : surprise_raw;

    /* Mild bounded update to running mean/std during anomaly (strictly capped by nominal state -> immune to FLT_MAX/1e200!) */
    sc->consec_anomaly_cnt++;
    const double s_keep_anom = sqrt(0.98);
    const double s_add_anom  = sqrt(0.02);
    for (uint32_t c = 0u; c < C; ++c) {
        double v = scar_sc2_sanitize_f64(frame_c[c]);
        double d = v - sc->ema_mean[c];
        double nom_std = fmax(sc->nominal_std[c], 0.0);
        double nom_ref = fmax(nom_std, fabs(sc->nominal_mean[c]));
        double eps_c = fmax(nom_ref * 1e-12, DBL_MIN);
        double s_cap = 3.0 * fmax(nom_std, eps_c);
        if (s_cap > 1e140) s_cap = 1e140;
        if (!scar_isfinite_f64(d)) d = (v >= sc->ema_mean[c]) ? s_cap : -s_cap;
        else if (d > s_cap) d = s_cap;
        else if (d < -s_cap) d = -s_cap;
        double next_m = sc->ema_mean[c] + 0.02 * d;
        if (scar_isfinite_f64(next_m)) sc->ema_mean[c] = next_m;
        double next_s = hypot(s_keep_anom * sc->ema_std[c], s_add_anom * fabs(d));
        if (scar_isfinite_f64(next_s)) sc->ema_std[c] = next_s;
    }

    if (surprise_raw <= thr) {
        return scar_clamp_f64_to_f32(surprise);
    }

    sc->anomalies_captured++;
    float surprise_f = scar_clamp_f64_to_f32(surprise);

    /* 3. Update O(1) fast associative matrix W_fast on 2^E-unitized anomaly (immune to 1e-300/1e+300!) */
    size_t tail_off = (size_t)M * (size_t)M + (size_t)M + (size_t)M * (size_t)C;
    double* u_vec = sc->recall_scratch + tail_off; /* [C] strictly disjoint from ingest_f32 [0..C) */
    int has_unit = scar_phys_unitize_2e_f64(frame_c, C, u_vec);
    if (has_unit && sc->cfg.w_fast_lr > 0.0f) {
        double lr = (double)sc->cfg.w_fast_lr;
        for (uint32_t r = 0u; r < C; ++r) {
            float* wrow = sc->w_fast + (size_t)r * (size_t)C;
            double pred = 0.0;
            for (uint32_t c = 0u; c < C; ++c) pred += (double)wrow[c] * u_vec[c];
            double err = u_vec[r] - pred;
            double scale_e = lr * err;
            for (uint32_t c = 0u; c < C; ++c) {
                double nw = (double)wrow[c] + scale_e * u_vec[c];
                wrow[c] = scar_clamp_f64_to_f32(nw);
            }
        }
    }

    /* 4. Sign-Aligned Grassmannian Anti-Lockout Slot Storage (H1/S2-BUG-05 + H2/S2-BUG-06)
     *    Occupancy tracked via slot_hits[m] > 0u so ANY signed int64_t timestamp_idx works! */
    int empty_slot = -1;
    int merge_slot = -1;
    double best_cos = (double)sc->cfg.grassmann_merge_cos;
    double best_dot = 1.0;
    uint32_t evict_slot = 0u;
    float min_surp = FLT_MAX;

    for (uint32_t m = 0u; m < M; ++m) {
        if (sc->slot_hits[m] == 0u) {
            if (empty_slot < 0) empty_slot = (int)m;
            continue;
        }
        if (sc->slot_surprise[m] < min_surp) {
            min_surp = sc->slot_surprise[m];
            evict_slot = m;
        }
        if (has_unit) {
            /* Compute cosine directly in normalized FP16 mantissa space (2^E-invariant!) */
            const uint16_t* s_f16 = sc->slot_vals_f16 + (size_t)m * (size_t)C;
            double dot = 0.0, n_s = 0.0;
            for (uint32_t c = 0u; c < C; ++c) {
                double sv = (double)scar_f16_bits_to_f32(s_f16[c]);
                dot += sv * u_vec[c];
                n_s += sv * sv;
            }
            if (n_s > 0.0) {
                double cos_v = fabs(dot) / sqrt(n_s);
                if (cos_v > best_cos) {
                    best_cos = cos_v;
                    best_dot = dot;
                    merge_slot = (int)m;
                }
            }
        }
    }

    /* Scratch for slot unpack/merge (safe to reuse u_vec now after cosine loop!) */
    double* tmp_slot = u_vec;
    if (merge_slot >= 0) {
        uint32_t ms = (uint32_t)merge_slot;
        scar_phys_unpack_slot_f64(sc, ms, tmp_slot);
        double w_old = (double)sc->slot_hits[ms];
        double alpha_m = 1.0 / (w_old + 1.0);
        double keep_m = 1.0 - alpha_m;
        /* H1/D4 fix: sign-aligned convex blend (zero cancellation on -v, zero overflow near DBL_MAX!) */
        double sgn = (best_dot < 0.0) ? -1.0 : 1.0;
        for (uint32_t c = 0u; c < C; ++c) {
            double v = scar_sc2_sanitize_f64(frame_c[c]);
            tmp_slot[c] = keep_m * tmp_slot[c] + alpha_m * (sgn * v);
        }
        uint32_t prev_hits = sc->slot_hits[ms];
        scar_phys_store_slot_2e(sc, ms, tmp_slot, timestamp_idx,
                                fmaxf(sc->slot_surprise[ms], surprise_f));
        sc->slot_hits[ms] = (prev_hits < UINT32_MAX) ? (prev_hits + 1u) : UINT32_MAX;
    } else if (empty_slot >= 0) {
        scar_phys_store_slot_2e(sc, (uint32_t)empty_slot, frame_c, timestamp_idx, surprise_f);
    } else if (surprise_f >= min_surp) {
        /* H2/S2-BUG-06 fix: Drain evicted slot to .uscar v2 ONLY when actual eviction occurs! */
        if (optional_uscar_store != NULL &&
            optional_uscar_store->base_ptr != NULL &&
            optional_uscar_store->writable != 0 &&
            optional_uscar_store->byte_len >= sizeof(UScarHeaderV2)) {
            UScarHeaderV2 uh;
            memcpy(&uh, optional_uscar_store->base_ptr, sizeof(uh));
            if (memcmp(uh.magic, "USCARv2\0", 8u) == 0 && uh.d_world == C && uh.d_bus == C) {
                /* Pre-allocated drain scratch [tail_off + C .. tail_off + 2*C) holds 2*C floats (0 malloc, no C<=1024 cap!) */
                float* q_f = (float*)(sc->recall_scratch + tail_off + (size_t)C);
                float* y_f = q_f + (size_t)C;
                const uint16_t* s_f16 = sc->slot_vals_f16 + (size_t)evict_slot * (size_t)C;
                for (uint32_t c = 0u; c < C; ++c) {
                    q_f[c] = scar_f16_bits_to_f32(s_f16[c]);
                }
                if (scar_unit_row_2e_f32(q_f, q_f, (int)C, SCAR_UNIT_NORM_EPS_F32) > 0.0f) {
                    scar_phys_unpack_slot_f64(sc, evict_slot, tmp_slot);
                    double yn2 = 0.0;
                    int y_overflow = 0;
                    for (uint32_t c = 0u; c < C; ++c) {
                        if (!scar_isfinite_f64(tmp_slot[c]) || fabs(tmp_slot[c]) > (double)FLT_MAX) {
                            y_overflow = 1;
                        }
                        y_f[c] = scar_clamp_f64_to_f32(tmp_slot[c]);
                        yn2 += (double)y_f[c] * (double)y_f[c];
                    }
                    const float* y_arg = (!y_overflow && yn2 > 0.0 && scar_isfinite_f64(yn2)) ? y_f : q_f;
                    uint64_t chash = scar_splitmix64((uint64_t)sc->slot_ts[evict_slot] ^
                                                     ((uint64_t)evict_slot << 32) ^
                                                     0x9E3779B97F4A7C15ULL);
                    if (chash == 0ULL) chash = 1ULL;
                    if (uscar_v2_mint_rrr_cartridge(optional_uscar_store, chash, q_f, y_arg, 1, 1u, 1e-2f, 0.2f) == 0) {
                        sc->rrr_drains++;
                    }
                }
            }
        }
        scar_phys_store_slot_2e(sc, evict_slot, frame_c, timestamp_idx, surprise_f);
    }

    return surprise_f;
}

float scar_phys_scache_ingest_f32(
    ScarPhysicalSCacheO1* sc,
    const float* frame_c,
    int64_t timestamp_idx,
    ScarMmapView* optional_uscar_store
) {
    if (sc == NULL || frame_c == NULL || sc->arena_ptr == NULL) return 0.0f;
    if (optional_uscar_store != NULL) {
        sc->bound_uscar_store = optional_uscar_store;
    }
    uint32_t C = sc->cfg.channels;
    /* Safe: recall_scratch[0 .. C-1] is strictly disjoint from recall_scratch[M*M+M+M*C ..] */
    double* f64 = sc->recall_scratch;
    for (uint32_t c = 0u; c < C; ++c) {
        f64[c] = (double)scar_sanitize_f32(frame_c[c]);
    }
    return scar_phys_scache_ingest_f64(sc, f64, timestamp_idx, optional_uscar_store);
}

/* 0-malloc, alignment-safe Law-1 .uscar v2 cartridge slot validator delegating
 * geometry + chained slot_crc32 to canonical uscar_v2_validate_cartridge_slot() */
static int scar_sc2_validate_uscar_slot(
    const uint8_t* ubase,
    size_t ulen,
    const UScarHeaderV2* uh,
    const UScarCartridgeMeta* mc
) {
    if (ubase == NULL || uh == NULL || mc == NULL) return -1;
    const uint32_t C = (uint32_t)uh->d_world;
    if (C == 0u || uh->max_rank == 0u || uh->num_cartridges == 0u || uh->num_buckets == 0u) return -1;
    if ((mc->flags & USCAR_FLAG_WIPED_0X00) != 0u) return -1;
    if (!scar_isfinite_f32(mc->horizon_kappa)) return -1;

    size_t slot_off = 0u, slot_len = 0u;
    if (uscar_v2_validate_cartridge_slot(ubase, ulen, uh, mc, 1, &slot_off, &slot_len) != 0) {
        return -1;
    }

    const uint64_t ulen64 = (uint64_t)ulen;
    const uint64_t hdr_sz = (uint64_t)sizeof(UScarHeaderV2);
    const uint64_t dir_bytes  = (uint64_t)uh->num_buckets * (uint64_t)sizeof(UScarBucketDirEntry);
    const uint64_t meta_bytes = (uint64_t)uh->num_cartridges * (uint64_t)sizeof(UScarCartridgeMeta);
    if (uh->dir_offset < hdr_sz || !scar_range_in_bounds_u64(uh->dir_offset, dir_bytes, ulen64) ||
        uh->meta_offset < hdr_sz || !scar_range_in_bounds_u64(uh->meta_offset, meta_bytes, ulen64)) {
        return -1;
    }
    ScarSpan64 spans[4];
    spans[0].lo = 0ULL;            spans[0].hi = hdr_sz;
    spans[1].lo = uh->dir_offset;  spans[1].hi = uh->dir_offset + dir_bytes;
    spans[2].lo = uh->meta_offset; spans[2].hi = uh->meta_offset + meta_bytes;
    spans[3].lo = (uint64_t)slot_off; spans[3].hi = (uint64_t)slot_off + (uint64_t)slot_len;
    if (!scar_spans64_verify_disjoint(spans, 4u)) {
        return -1;
    }

    /* Fail-closed IEEE-754 finiteness check across ALL pole[0..C-1], A[0..r_eff*C-1], B[0..C*r_eff-1]
     * BEFORE Pass 1 (eliminates Pass-1/Pass-2 asymmetry and hidden-pole NaN/+-Inf decoy corruption). */
    for (uint32_t c = 0u; c < C; ++c) {
        if (!scar_isfinite_f32(scar_ld_f32(ubase + (size_t)(mc->pole_off + (uint64_t)c * 4ULL)))) {
            return -1;
        }
    }
    const uint64_t ab_elems = (uint64_t)mc->r_eff * (uint64_t)C;
    for (uint64_t k = 0ULL; k < ab_elems; ++k) {
        const uint64_t off_k = k * 4ULL;
        if (!scar_isfinite_f32(scar_ld_f32(ubase + (size_t)(mc->a_off + off_k))) ||
            !scar_isfinite_f32(scar_ld_f32(ubase + (size_t)(mc->b_off + off_k)))) {
            return -1;
        }
    }
    return 0;
}

/* Single-source 2^E-scaled partial-mask cosine between a validated .uscar v2 cartridge pole and cue_unit */
static int scar_sc2_uscar_slot_obs_cos(
    const uint8_t* ubase,
    uint64_t pole_off,
    const uint8_t* observed_mask_u8,
    const double* cue_unit,
    uint32_t C,
    double* out_cos_obs,
    double* out_p_norm_opt,
    int* out_e_p_opt
) {
    double p_amax = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        if (observed_mask_u8[c]) {
            float rf = scar_ld_f32(ubase + (size_t)(pole_off + (uint64_t)c * 4ULL));
            if (!scar_isfinite_f32(rf)) return -1;
            double a = fabs((double)rf);
            if (a > p_amax) p_amax = a;
        }
    }
    if (!(p_amax > 0.0)) return -1;
    int e_p = 0;
    (void)frexp(p_amax, &e_p);
    double p_n2 = 0.0, p_dot = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        if (observed_mask_u8[c]) {
            double pv = ldexp((double)scar_ld_f32(ubase + (size_t)(pole_off + (uint64_t)c * 4ULL)), -e_p);
            p_n2  += pv * pv;
            p_dot += pv * cue_unit[c];
        }
    }
    if (!(p_n2 > 0.0)) return -1;
    double p_norm = sqrt(p_n2);
    double cos_obs = p_dot / p_norm;
    if (!scar_isfinite_f64(cos_obs)) return -1;
    *out_cos_obs = cos_obs;
    if (out_p_norm_opt != NULL) *out_p_norm_opt = p_norm;
    if (out_e_p_opt != NULL)    *out_e_p_opt    = e_p;
    return 0;
}

int scar_phys_scache_recall_partial_uscar_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    const uint8_t* observed_mask_u8,
    int biorthogonal,
    const ScarMmapView* optional_uscar_store,
    float* out_reconstructed_c
) {
    if (sc == NULL || cue_c == NULL || observed_mask_u8 == NULL || out_reconstructed_c == NULL || sc->arena_ptr == NULL) {
        return -1;
    }
    uint32_t C = sc->cfg.channels;
    uint32_t M = sc->cfg.num_slots;

    /* Copy observed channels directly; zero hidden channels initially (0x00 vacuum abstention default!) */
    uint32_t n_obs = 0u;
    double cue_amax = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        if (observed_mask_u8[c]) {
            float v = scar_sanitize_f32(cue_c[c]);
            out_reconstructed_c[c] = v;
            double a = fabs((double)v);
            if (a > cue_amax) cue_amax = a;
            ++n_obs;
        } else {
            out_reconstructed_c[c] = 0.0f;
        }
    }
    if (n_obs == 0u || n_obs == C || !(cue_amax > 0.0)) return 0;

    /* Partition pre-allocated recall_scratch (STRICTLY 0 MALLOC, delta_bytes == 0!) */
    double* gram      = sc->recall_scratch;
    double* rhs       = gram + (size_t)M * (size_t)M;
    double* s_unit    = rhs + (size_t)M;                     /* [M_act, C] unit-normalized on observed slice */
    double* cue_unit  = s_unit + (size_t)M * (size_t)C;      /* [C] unit-normalized cue on observed slice */
    float*  wf_vec    = (float*)(cue_unit + (size_t)C);      /* [C] floats (fits in C doubles) */
    double* uscar_rec = cue_unit + 2u * (size_t)C;           /* [C] accumulated .uscar v2 hidden reconstruction */
    double* uscar_tmp = cue_unit + 3u * (size_t)C;           /* [C] per-cartridge RRR B*(A^T*cue_obs) work buffer */
    double* meta_base = cue_unit + 4u * (size_t)C;           /* [3 * M]: slot_idx, obs_exp_tot, obs_norm */
    double* act_idx_d = meta_base;
    double* obs_exp_d = meta_base + (size_t)M;
    double* obs_nrm_d = meta_base + 2u * (size_t)M;
    float*  ts_scores = (float*)(meta_base + 3u * (size_t)M); /* [M] floats */
    float*  ts_probs  = ts_scores + (size_t)M;                /* [M] floats (total 2*M floats == M doubles) */
    double* cone_idx  = meta_base + 4u * (size_t)M;           /* [M] active in-cone indices */
    double* cone_sgn  = meta_base + 5u * (size_t)M;           /* [M] active in-cone signs */
    double* cone_cap  = meta_base + 6u * (size_t)M;           /* [M] active in-cone cap resonance */

    /* 2^E-equilibrate observed cue -> unit vector cue_unit (exact for 1e-42 .. FLT_MAX!) */
    int e_q = 0;
    (void)frexp(cue_amax, &e_q);
    double q_n2 = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        if (observed_mask_u8[c]) {
            double v = ldexp((double)out_reconstructed_c[c], -e_q);
            cue_unit[c] = v;
            q_n2 += v * v;
        } else {
            cue_unit[c] = 0.0;
        }
    }
    if (!(q_n2 > 0.0)) return 0;
    double q_norm = sqrt(q_n2);
    double inv_qn = 1.0 / q_norm;
    for (uint32_t c = 0u; c < C; ++c) cue_unit[c] *= inv_qn;

    /* Per-slot 2^E equilibration on observed channels + max_abs_sim (C4/S2-BUG-02: LIGO 1e-19 & mixed 1e+20/1e-20!) */
    uint32_t n_act = 0u;
    double max_abs_sim = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
        if (sc->slot_hits[m] == 0u) continue;
        const uint16_t* s_f16 = sc->slot_vals_f16 + (size_t)m * (size_t)C;
        double s_amax = 0.0;
        for (uint32_t c = 0u; c < C; ++c) {
            if (observed_mask_u8[c]) {
                double a = fabs((double)scar_f16_bits_to_f32(s_f16[c]));
                if (a > s_amax) s_amax = a;
            }
        }
        if (!(s_amax > 0.0)) continue;
        int e_loc = 0;
        (void)frexp(s_amax, &e_loc);
        double* su = s_unit + (size_t)n_act * (size_t)C;
        double sn2 = 0.0;
        for (uint32_t c = 0u; c < C; ++c) {
            if (observed_mask_u8[c]) {
                double v = ldexp((double)scar_f16_bits_to_f32(s_f16[c]), -e_loc);
                su[c] = v;
                sn2 += v * v;
            } else {
                su[c] = 0.0;
            }
        }
        if (!(sn2 > 0.0)) continue;
        double sn = sqrt(sn2);
        double inv_sn = 1.0 / sn;
        double d_cue = 0.0;
        for (uint32_t c = 0u; c < C; ++c) {
            su[c] *= inv_sn;
            if (observed_mask_u8[c]) d_cue += su[c] * cue_unit[c];
        }
        double ad = fabs(d_cue);
        if (scar_isfinite_f64(ad) && ad > max_abs_sim) max_abs_sim = ad;
        rhs[n_act]       = scar_isfinite_f64(d_cue) ? d_cue : 0.0;
        act_idx_d[n_act] = (double)m;
        obs_exp_d[n_act] = (double)((int)sc->slot_exp2[m] + e_loc);
        obs_nrm_d[n_act] = sn;
        ++n_act;
    }

    /* 0-Malloc Alignment-Safe .uscar v2 Partial-Cue Recall (Evicted Long-Term Cartridge Store!) */
    double best_uscar_sim = 0.0;
    double uscar_weight_sum = 0.0;
    memset(uscar_rec, 0, (size_t)C * sizeof(double));
    if (optional_uscar_store != NULL &&
        optional_uscar_store->base_ptr != NULL &&
        optional_uscar_store->byte_len >= sizeof(UScarHeaderV2)) {
        const uint8_t* ubase = (const uint8_t*)optional_uscar_store->base_ptr;
        uint64_t ulen = (uint64_t)optional_uscar_store->byte_len;
        UScarHeaderV2 uh;
        memcpy(&uh, ubase, sizeof(uh));
        if (memcmp(uh.magic, "USCARv2\0", 8u) == 0 &&
            uh.version == 2u &&
            scar_crc32_compute(ubase, 60u, 0u) == uh.hdr_crc32 &&
            (uint32_t)uh.d_world == C &&
            (uint32_t)uh.d_bus == C &&
            uh.num_cartridges > 0u &&
            uh.num_buckets > 0u &&
            uh.max_leaf_cap > 0u &&
            uh.max_rank > 0u &&
            uh.dir_offset >= sizeof(UScarHeaderV2) &&
            uh.dir_offset <= ulen &&
            (uint64_t)uh.num_buckets <= (ulen - uh.dir_offset) / sizeof(UScarBucketDirEntry) &&
            uh.meta_offset >= sizeof(UScarHeaderV2) &&
            uh.meta_offset <= ulen &&
            (uint64_t)uh.num_cartridges <= (ulen - uh.meta_offset) / sizeof(UScarCartridgeMeta)) {

            /* Pass 1: find best_uscar_sim across active validated cartridges (O(1) memory) */
            for (uint32_t i = 0u; i < uh.num_cartridges; ++i) {
                UScarCartridgeMeta mc;
                memcpy(&mc, ubase + (size_t)(uh.meta_offset + (uint64_t)i * sizeof(UScarCartridgeMeta)), sizeof(mc));
                if (scar_sc2_validate_uscar_slot(ubase, optional_uscar_store->byte_len, &uh, &mc) != 0) {
                    continue;
                }
                double cos_obs = 0.0;
                if (scar_sc2_uscar_slot_obs_cos(ubase, mc.pole_off, observed_mask_u8, cue_unit, C, &cos_obs, NULL, NULL) != 0) {
                    continue;
                }
                double abs_cos = fabs(cos_obs);
                if (abs_cos > best_uscar_sim) {
                    best_uscar_sim = abs_cos;
                }
            }

            /* Pass 2: sharp C^1 spherical cap accumulation over resonating validated cartridges (> SCAR_USCAR_DEFAULT_KAPPA_F32) */
            if (best_uscar_sim > (double)SCAR_USCAR_DEFAULT_KAPPA_F32) {
                float uscar_kappa = fmaxf(SCAR_USCAR_DEFAULT_KAPPA_F32, fminf(0.999f, (float)(best_uscar_sim * 0.85)));
                for (uint32_t i = 0u; i < uh.num_cartridges; ++i) {
                    UScarCartridgeMeta mc;
                    memcpy(&mc, ubase + (size_t)(uh.meta_offset + (uint64_t)i * sizeof(UScarCartridgeMeta)), sizeof(mc));
                    if (scar_sc2_validate_uscar_slot(ubase, optional_uscar_store->byte_len, &uh, &mc) != 0) {
                        continue;
                    }
                    double cos_obs = 0.0, p_norm = 1.0;
                    int e_p = 0;
                    if (scar_sc2_uscar_slot_obs_cos(ubase, mc.pole_off, observed_mask_u8, cue_unit, C, &cos_obs, &p_norm, &e_p) != 0) {
                        continue;
                    }
                    double abs_cos = fabs(cos_obs);
                    if (abs_cos <= (double)uscar_kappa) continue;

                    double w_cart = (double)scar_c1_cap_resonance((float)abs_cos, uscar_kappa);
                    if (!(w_cart > 0.0)) continue;
                    double sgn = (cos_obs < 0.0) ? -1.0 : 1.0;

                    int used_ab = 0;
                    int ab_nonfinite = 0;
                    uint64_t r_eff = (uint64_t)mc.r_eff;
                    {
                        memset(uscar_tmp, 0, (size_t)C * sizeof(double));
                        int ab_ok = 1;
                        for (uint64_t r = 0ULL; r < r_eff; ++r) {
                            double z_r = 0.0;
                            uint64_t a_row_off = mc.a_off + r * (uint64_t)C * 4ULL;
                            for (uint32_t c = 0u; c < C; ++c) {
                                if (observed_mask_u8[c]) {
                                    float af = scar_ld_f32(ubase + (size_t)(a_row_off + (uint64_t)c * 4ULL));
                                    if (!scar_isfinite_f32(af)) { ab_ok = 0; ab_nonfinite = 1; break; }
                                    z_r += (double)af * cue_unit[c];
                                }
                            }
                            if (!ab_ok || !scar_isfinite_f64(z_r)) { ab_ok = 0; break; }
                            for (uint32_t c = 0u; c < C; ++c) {
                                float bf = scar_ld_f32(ubase + (size_t)(mc.b_off + ((uint64_t)c * r_eff + r) * 4ULL));
                                if (!scar_isfinite_f32(bf)) { ab_ok = 0; ab_nonfinite = 1; break; }
                                uscar_tmp[c] += (double)bf * z_r;
                            }
                            if (!ab_ok) break;
                        }
                        if (ab_nonfinite) continue;
                        if (ab_ok) {
                            double ab_obs_amax = 0.0, ab_hid_amax = 0.0;
                            for (uint32_t c = 0u; c < C; ++c) {
                                double v = uscar_tmp[c];
                                if (!scar_isfinite_f64(v)) { ab_ok = 0; break; }
                                double a = fabs(v);
                                if (observed_mask_u8[c]) { if (a > ab_obs_amax) ab_obs_amax = a; }
                                else                     { if (a > ab_hid_amax) ab_hid_amax = a; }
                            }
                            if (ab_ok && ab_obs_amax > 0.0 && ab_hid_amax > 0.0) {
                                int e_ab = 0;
                                (void)frexp(ab_obs_amax, &e_ab);
                                double ab_n2 = 0.0, ab_dot = 0.0;
                                for (uint32_t c = 0u; c < C; ++c) {
                                    if (observed_mask_u8[c]) {
                                        double v = ldexp(uscar_tmp[c], -e_ab);
                                        ab_n2  += v * v;
                                        ab_dot += v * cue_unit[c];
                                    }
                                }
                                if (ab_n2 > 0.0 && scar_isfinite_f64(ab_n2)) {
                                    double ab_norm = sqrt(ab_n2);
                                    if (fabs(ab_dot) > 0.15 * ab_norm) {
                                        double ab_sgn = (ab_dot < 0.0) ? -1.0 : 1.0;
                                        double gain_ab = ab_sgn * (q_norm / ab_norm);
                                        int e_tot_ab = e_q - e_ab;
                                        for (uint32_t c = 0u; c < C; ++c) {
                                            if (!observed_mask_u8[c]) {
                                                double scaled_ab = scar_clamp_f64_1e150(ldexp(uscar_tmp[c], e_tot_ab));
                                                double contrib = scar_clamp_f64_1e150(w_cart * gain_ab * scaled_ab);
                                                uscar_rec[c] = scar_clamp_f64_1e150(uscar_rec[c] + contrib);
                                            }
                                        }
                                        used_ab = 1;
                                    }
                                }
                            }
                        }
                    }

                    if (!used_ab) {
                        double gain_p = sgn * (q_norm / p_norm);
                        int e_tot_p = e_q - e_p;
                        for (uint32_t c = 0u; c < C; ++c) {
                            if (!observed_mask_u8[c]) {
                                double pv = (double)scar_ld_f32(ubase + (size_t)(mc.pole_off + (uint64_t)c * 4ULL));
                                if (!scar_isfinite_f64(pv)) continue;
                                double scaled_p = scar_clamp_f64_1e150(ldexp(pv, e_tot_p));
                                double contrib = scar_clamp_f64_1e150(w_cart * gain_p * scaled_p);
                                uscar_rec[c] = scar_clamp_f64_1e150(uscar_rec[c] + contrib);
                            }
                        }
                    }
                    uscar_weight_sum += w_cart;
                }
                if (uscar_weight_sum > 0.0) {
                    double inv_uw = 1.0 / uscar_weight_sum;
                    for (uint32_t c = 0u; c < C; ++c) {
                        if (!observed_mask_u8[c]) uscar_rec[c] = scar_clamp_f64_1e150(uscar_rec[c] * inv_uw);
                    }
                }
            }
        }
    }

    /* Out-of-cone epistemic 0x00 vacuum abstention */
    const int ram_resonates   = (n_act > 0u && max_abs_sim > 0.05) ? 1 : 0;
    const int uscar_resonates = (best_uscar_sim > (double)SCAR_USCAR_DEFAULT_KAPPA_F32 && uscar_weight_sum > 0.0) ? 1 : 0;
    if (!ram_resonates && !uscar_resonates) {
        return 0; /* Hidden channels remain exact 0.0f */
    }

    /* Select .uscar v2 directly when evicted cartridge beats every in-RAM slot clearly */
    if (uscar_resonates && (!ram_resonates || best_uscar_sim >= max_abs_sim + 0.05)) {
        for (uint32_t c = 0u; c < C; ++c) {
            if (!observed_mask_u8[c]) {
                out_reconstructed_c[c] = scar_clamp_f64_to_f32(uscar_rec[c]);
            }
        }
        return 0;
    }

    /* Compute in-RAM reconstruction into uscar_tmp[c] (disjoint from uscar_rec[c]) */
    memset(uscar_tmp, 0, (size_t)C * sizeof(double));
    if (!biorthogonal) {
        /* Canonical C^1 spherical cap resonance + Tsallis-1.5 sparse probability weighting (0 malloc!) */
        uint32_t n_cone = 0u;
        for (uint32_t a = 0u; a < n_act; ++a) {
            double sim = rhs[a];
            double sgn = (sim < 0.0) ? -1.0 : 1.0;
            float cap_r = scar_c1_cap_resonance((float)fabs(sim), 0.05f);
            if (cap_r > 0.0f) {
                cone_idx[n_cone]  = (double)a;
                cone_sgn[n_cone]  = sgn;
                cone_cap[n_cone]  = (double)cap_r;
                ts_scores[n_cone] = 4.0f * cap_r;
                ++n_cone;
            }
        }
        if (n_cone > 0u) {
            scar_tsallis15_probs_f32(ts_scores, ts_probs, NULL, (int)n_cone);
            double sum_w = 0.0;
            for (uint32_t k = 0u; k < n_cone; ++k) {
                double wk = (double)scar_sanitize_f32(ts_probs[k]) * cone_cap[k];
                cone_cap[k] = wk;
                sum_w += wk;
            }
            if (sum_w > 1e-18) {
                double inv_sw = 1.0 / sum_w;
                for (uint32_t c = 0u; c < C; ++c) {
                    if (observed_mask_u8[c]) continue;
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < n_cone; ++k) {
                        if (!(cone_cap[k] > 0.0)) continue;
                        uint32_t a = (uint32_t)cone_idx[k];
                        uint32_t m = (uint32_t)act_idx_d[a];
                        int e_tot = e_q - (int)obs_exp_d[a] + (int)sc->slot_exp2[m];
                        double mant = (double)scar_f16_bits_to_f32(sc->slot_vals_f16[(size_t)m * (size_t)C + c]);
                        double gain = (cone_sgn[k] * cone_cap[k] * inv_sw) * (q_norm / obs_nrm_d[a]);
                        double scaled_m = scar_clamp_f64_1e150(ldexp(mant, e_tot));
                        acc = scar_clamp_f64_1e150(acc + scar_clamp_f64_1e150(gain * scaled_m));
                    }
                    uscar_tmp[c] = acc;
                }
            }
        }
    } else {
        /* Dimensionless Unit-Diagonal 2^E-Equilibrated Biorthogonal Dual Gram:
         *   G_hat[i, j] = <S_hat_{i,obs}, S_hat_{j,obs}>  (G_hat[i,i] == 1.0 for ALL scales!)
         *   Solve (G_hat + biorth_lambda * I) hat_alpha = S_hat_obs * q_hat_obs */
        for (uint32_t i = 0u; i < n_act; ++i) {
            const double* si = s_unit + (size_t)i * (size_t)C;
            for (uint32_t j = 0u; j <= i; ++j) {
                const double* sj = s_unit + (size_t)j * (size_t)C;
                double gij = 0.0;
                for (uint32_t c = 0u; c < C; ++c) {
                    if (observed_mask_u8[c]) gij += si[c] * sj[c];
                }
                gram[(size_t)i * (size_t)n_act + j] = gij;
                gram[(size_t)j * (size_t)n_act + i] = gij;
            }
            gram[(size_t)i * (size_t)n_act + i] += fmax((double)sc->cfg.biorth_lambda, 1e-10);
        }

        double* sol_alpha = cone_idx; /* [M] doubles unused in biorthogonal branch (0 malloc, zero aliasing) */
        if (scar_spd_cholesky_solve_f64(gram, rhs, sol_alpha, n_act) != 0) {
            return -1;
        }

        /* Smooth C^1 cap gate + zero-preserving saturated W_fast residual blend in 2^E scale */
        double h_gate = fmin(1.0, (double)scar_c1_cap_resonance((float)max_abs_sim, 0.05f) / 0.15);
        double wf_blend = (double)sc->cfg.w_fast_blend;
        double mask_comp = fmin((double)C / (double)n_obs, 4.0);
        if (wf_blend > 0.0) {
            for (uint32_t c = 0u; c < C; ++c) {
                if (observed_mask_u8[c]) {
                    wf_vec[c] = 0.0f;
                } else {
                    const float* wrow = sc->w_fast + (size_t)c * (size_t)C;
                    double wf_u = 0.0;
                    for (uint32_t k = 0u; k < C; ++k) {
                        if (observed_mask_u8[k]) wf_u += (double)wrow[k] * cue_unit[k];
                    }
                    wf_vec[c] = scar_clamp_f64_to_f32(wf_u * mask_comp);
                }
            }
            (void)scar_zero_preserving_sat_vec_f32(wf_vec, wf_vec, C);
        }

        for (uint32_t c = 0u; c < C; ++c) {
            if (observed_mask_u8[c]) continue;
            double acc = 0.0;
            for (uint32_t i = 0u; i < n_act; ++i) {
                uint32_t m = (uint32_t)act_idx_d[i];
                int e_tot = e_q - (int)obs_exp_d[i] + (int)sc->slot_exp2[m];
                double mant = (double)scar_f16_bits_to_f32(sc->slot_vals_f16[(size_t)m * (size_t)C + c]);
                double gain = sol_alpha[i] * (q_norm / obs_nrm_d[i]);
                double scaled_m = scar_clamp_f64_1e150(ldexp(mant, e_tot));
                acc = scar_clamp_f64_1e150(acc + scar_clamp_f64_1e150(gain * scaled_m));
            }
            if (wf_blend > 0.0) {
                double wf_pred = scar_clamp_f64_1e150(ldexp((double)wf_vec[c] * q_norm, e_q));
                acc = scar_clamp_f64_1e150((1.0 - wf_blend) * acc + wf_blend * wf_pred);
            }
            uscar_tmp[c] = scar_clamp_f64_1e150(h_gate * acc);
        }
    }

    /* Blend .uscar v2 smoothly when it edges out RAM within the tie band; otherwise commit RAM result */
    if (uscar_resonates && best_uscar_sim > max_abs_sim) {
        double c_u = (double)scar_c1_cap_resonance((float)best_uscar_sim, 0.05f);
        double c_r = (double)scar_c1_cap_resonance((float)max_abs_sim, 0.05f);
        double w_u = (c_u + c_r > 0.0) ? (c_u / (c_u + c_r)) : 0.5;
        double w_r = 1.0 - w_u;
        for (uint32_t c = 0u; c < C; ++c) {
            if (!observed_mask_u8[c]) {
                double u_clamped = scar_clamp_f64_1e150(uscar_rec[c]);
                double r_clamped = scar_clamp_f64_1e150(uscar_tmp[c]);
                out_reconstructed_c[c] = scar_clamp_f64_to_f32(w_u * u_clamped + w_r * r_clamped);
            }
        }
    } else {
        for (uint32_t c = 0u; c < C; ++c) {
            if (!observed_mask_u8[c]) {
                out_reconstructed_c[c] = scar_clamp_f64_to_f32(uscar_tmp[c]);
            }
        }
    }
    return 0;
}

int scar_phys_scache_recall_partial_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    const uint8_t* observed_mask_u8,
    int biorthogonal,
    float* out_reconstructed_c
) {
    if (sc == NULL) return -1;
    return scar_phys_scache_recall_partial_uscar_f32(
        sc, cue_c, observed_mask_u8, biorthogonal, sc->bound_uscar_store, out_reconstructed_c
    );
}

/* Wave 2D-4 DRY Synergy: Exact 2^E-unitized FP16 slot mantissa helper (scale-invariant across 1e-300..1e+300). */
static int scar_phys_slot_unit_f32(const ScarPhysicalSCacheO1* sc, uint32_t m, float* out_u) {
    const uint32_t C = sc->cfg.channels;
    const uint16_t* s_f16 = sc->slot_vals_f16 + (size_t)m * (size_t)C;
    double n2 = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        double v = (double)scar_f16_bits_to_f32(s_f16[c]);
        n2 += v * v;
    }
    if (!(n2 > 0.0) || !scar_isfinite_f64(n2)) {
        memset(out_u, 0, (size_t)C * sizeof(float));
        return 0;
    }
    double inv_n = 1.0 / sqrt(n2);
    for (uint32_t c = 0u; c < C; ++c) {
        out_u[c] = (float)((double)scar_f16_bits_to_f32(s_f16[c]) * inv_n);
    }
    return 1;
}

int scar_phys_scache_build_cs_balls(
    const ScarPhysicalSCacheO1* sc,
    uint32_t block_size,
    ScarPhysCsBall* out_balls,
    float* out_centroids,
    uint32_t max_blocks,
    uint32_t* out_num_blocks
) {
    if (out_num_blocks != NULL) *out_num_blocks = 0u;
    if (sc == NULL || sc->arena_ptr == NULL || block_size == 0u ||
        out_balls == NULL || out_centroids == NULL || out_num_blocks == NULL) {
        return -1;
    }
    const uint32_t C = sc->cfg.channels;
    const uint32_t M = sc->cfg.num_slots;
    if (C == 0u || M == 0u) return -1;
    const uint32_t n_blk = 1u + (M - 1u) / block_size;
    if (n_blk == 0u || n_blk > max_blocks) return -1;
    size_t cent_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)n_blk, (size_t)C, sizeof(float), &cent_bytes) != 0) return -1;

    memset(out_balls, 0, (size_t)n_blk * sizeof(ScarPhysCsBall));
    memset(out_centroids, 0, cent_bytes);

    float  u_stack[256];
    double c_stack[256];
    float*  u_buf = (C <= 256u) ? u_stack : (float*)malloc((size_t)C * sizeof(float));
    double* c_acc = (C <= 256u) ? c_stack : (double*)malloc((size_t)C * sizeof(double));
    if (u_buf == NULL || c_acc == NULL) {
        if (C > 256u) { free(u_buf); free(c_acc); }
        return -1;
    }

    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t lo = b * block_size;
        const uint32_t hi = (block_size <= M - lo) ? (lo + block_size) : M;
        ScarPhysCsBall* ball = &out_balls[b];
        float* c_dst = out_centroids + (size_t)b * (size_t)C;
        ball->slot_lo        = lo;
        ball->slot_hi        = hi;
        ball->snap_channels  = C;
        ball->snap_slots     = M;
        ball->snap_anomalies = sc->anomalies_captured;
        ball->valid          = 0u;

        memset(c_acc, 0, (size_t)C * sizeof(double));
        uint32_t cnt = 0u;
        for (uint32_t m = lo; m < hi; ++m) {
            if (sc->slot_hits[m] == 0u) continue;
            if (!scar_phys_slot_unit_f32(sc, m, u_buf)) continue;
            for (uint32_t c = 0u; c < C; ++c) c_acc[c] += (double)u_buf[c];
            cnt++;
        }
        if (cnt == 0u) continue;

        const double inv_cnt = 1.0 / (double)cnt;
        double c_n2 = 0.0;
        int ok = 1;
        for (uint32_t c = 0u; c < C; ++c) {
            float cf = (float)(c_acc[c] * inv_cnt);
            if (!scar_isfinite_f32(cf)) { ok = 0; break; }
            c_dst[c] = cf;
            c_n2 += (double)cf * (double)cf;
        }
        if (!ok) continue;
        float c_norm = (float)sqrt(c_n2);
        if (!scar_isfinite_f32(c_norm)) continue;

        double max_r2 = 0.0;
        for (uint32_t m = lo; m < hi; ++m) {
            if (sc->slot_hits[m] == 0u) continue;
            if (!scar_phys_slot_unit_f32(sc, m, u_buf)) continue;
            double d2 = 0.0;
            for (uint32_t c = 0u; c < C; ++c) {
                double diff = (double)u_buf[c] - (double)c_dst[c];
                d2 += diff * diff;
            }
            if (d2 > max_r2) max_r2 = d2;
        }
        float r_ball = (float)sqrt(max_r2);
        if (!scar_isfinite_f32(r_ball)) continue;

        ball->r_ball = r_ball;
        ball->c_norm = c_norm;
        ball->valid  = 1u;
    }

    if (C > 256u) { free(u_buf); free(c_acc); }
    *out_num_blocks = n_blk;
    return 0;
}

int scar_phys_scache_recall_full_tsallis15_pruned_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    float beta,
    const ScarPhysCsBall* balls_opt,
    const float* centroids_opt,
    uint32_t num_blocks,
    float* out_reconstructed_c,
    uint32_t* out_pruned_blocks_opt
) {
    if (out_pruned_blocks_opt != NULL) *out_pruned_blocks_opt = 0u;
    if (sc == NULL || sc->arena_ptr == NULL || cue_c == NULL || out_reconstructed_c == NULL) return -1;
    if (!scar_isfinite_f32(beta) || !(beta > 0.0f)) return -1;
    const uint32_t C = sc->cfg.channels;
    const uint32_t M = sc->cfg.num_slots;
    if (C == 0u || M == 0u) return -1;
    memset(out_reconstructed_c, 0, (size_t)C * sizeof(float));

    /* Strictly 0-malloc partition inside pre-allocated sc->recall_scratch (delta_bytes == 0!) */
    const size_t tail_off = (size_t)M * (size_t)M + (size_t)M + (size_t)M * (size_t)C;
    double* cue_d    = sc->recall_scratch + tail_off;                          /* [C] */
    float*  q_unit   = (float*)(sc->recall_scratch + tail_off + (size_t)C);    /* [C] (2*C floats available!) */
    float*  u_slot   = q_unit + (size_t)C;                                     /* [C] */
    double* rec_acc  = sc->recall_scratch + tail_off + 2u * (size_t)C;         /* [C] */
    int32_t* slot_bk = (int32_t*)(sc->recall_scratch + tail_off + 4u * (size_t)C);               /* [M] */
    uint8_t* bk_elig = (uint8_t*)(sc->recall_scratch + tail_off + 4u * (size_t)C + (size_t)M);   /* [M] */
    uint8_t* bk_prun = (uint8_t*)(sc->recall_scratch + tail_off + 4u * (size_t)C + 2u * (size_t)M); /* [M] */
    float* ts_scores = (float*)(sc->recall_scratch + tail_off + 4u * (size_t)C + 3u * (size_t)M);/* [M] */
    float* ts_probs  = ts_scores + (size_t)M;                                  /* [M] */
    double* bk_dc    = sc->recall_scratch + tail_off + 4u * (size_t)C + 4u * (size_t)M; /* [M] cached q . c_b */

    for (uint32_t c = 0u; c < C; ++c) cue_d[c] = (double)scar_sanitize_f32(cue_c[c]);
    if (!scar_phys_unitize_2e_f64(cue_d, C, cue_d)) {
        return 0; /* All-zero / NaN cue -> epistemic 0x00 vacuum abstention */
    }
    double q_n2 = 0.0;
    for (uint32_t c = 0u; c < C; ++c) {
        q_unit[c] = (float)cue_d[c];
        q_n2 += (double)q_unit[c] * (double)q_unit[c];
    }
    float q_norm = (float)sqrt(q_n2);
    if (!scar_isfinite_f32(q_norm) || !(q_norm > 0.0f)) return 0;

    uint32_t n_act = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        slot_bk[m] = -1;
        if (sc->slot_hits[m] > 0u) n_act++;
    }
    if (n_act == 0u) return 0;

    /* Fail-closed staleness & disjointness validation on optional Cauchy-Schwarz balls */
    uint32_t n_elig = 0u;
    uint32_t last_elig = 0u;
    if (balls_opt != NULL && centroids_opt != NULL && num_blocks > 0u && num_blocks <= M) {
        memset(bk_elig, 0, num_blocks);
        memset(bk_prun, 0, num_blocks);
        int overlap = 0;
        uint32_t covered_act = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const ScarPhysCsBall* bl = &balls_opt[b];
            if (bl->valid != 1u ||
                bl->snap_anomalies != sc->anomalies_captured ||
                bl->snap_channels != C ||
                bl->snap_slots != M ||
                bl->slot_lo >= bl->slot_hi || bl->slot_hi > M) {
                continue;
            }
            uint32_t blk_act = 0u;
            for (uint32_t m = bl->slot_lo; m < bl->slot_hi; ++m) {
                if (slot_bk[m] != -1) { overlap = 1; break; }
                slot_bk[m] = (int32_t)b;
                if (sc->slot_hits[m] > 0u) {
                    blk_act++;
                    covered_act++;
                }
            }
            if (overlap) break;
            if (blk_act == 0u) continue;
            bk_elig[b] = 1u;
            last_elig  = b;
            n_elig++;
        }
        if (overlap) {
            n_elig = 0u;
        } else if (n_elig > 0u) {
            /* Compute q_unit . c_b once for all eligible blocks; when all active slots are covered,
             * seed S_eval with the strongest finite centroid match (tightest tau_sub, 0.0-ULP exact). */
            uint32_t seed_blk = last_elig;
            double best_dc = -1.0e300;
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                if (!bk_elig[b]) continue;
                const float* cb = centroids_opt + (size_t)b * (size_t)C;
                double dc = 0.0;
                for (uint32_t c = 0u; c < C; ++c) dc += (double)q_unit[c] * (double)cb[c];
                bk_dc[b] = dc;
                if (covered_act == n_act && scar_isfinite_f64(dc) && dc > best_dc) {
                    best_dc  = dc;
                    seed_blk = b;
                }
            }
            if (covered_act == n_act) {
                bk_elig[seed_blk] = 0u;
                n_elig--;
            }
        }
    }

    /* Stage 1: Exact scores on S_eval (slots outside eligible balls) */
    float zmax_eval = -SCAR_FLT_MAX_F32;
    for (uint32_t m = 0u; m < M; ++m) {
        ts_scores[m] = -SCAR_FLT_MAX_F32;
        if (sc->slot_hits[m] == 0u) continue;
        int32_t sb = slot_bk[m];
        if (n_elig > 0u && sb >= 0 && bk_elig[sb]) continue;
        if (!scar_phys_slot_unit_f32(sc, m, u_slot)) continue;
        double dot = 0.0;
        for (uint32_t c = 0u; c < C; ++c) dot += (double)q_unit[c] * (double)u_slot[c];
        float sc_v = scar_clamp_f64_to_f32((double)beta * dot);
        ts_scores[m] = sc_v;
        if (sc_v > zmax_eval) zmax_eval = sc_v;
    }

    uint32_t pruned_cnt = 0u;
    int need_stage2_bisect = 1;
    if (n_elig > 0u) {
        if (scar_isfinite_f32(zmax_eval) && zmax_eval > -SCAR_CS_SAT_CEIL_F32) {
            float tau_sub = 0.0f;
            scar_tsallis15_probs_f32(ts_scores, ts_probs, &tau_sub, (int)M);
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                if (!bk_elig[b]) continue;
                double dc = bk_dc[b];
                if (!scar_isfinite_f64(dc)) continue;
                float ub = scar_core_cs_ball_upper_bound_f32(
                    scar_clamp_f64_to_f32(dc), q_norm, balls_opt[b].r_ball,
                    0.0f, 0.0f, balls_opt[b].c_norm, beta);
                if (scar_core_tsallis15_can_prune_f32(ub, tau_sub)) {
                    bk_prun[b] = 1u;
                    pruned_cnt++;
                }
            }
            if (pruned_cnt == n_elig) {
                need_stage2_bisect = 0; /* All eligible balls pruned -> Stage-1 ts_probs is 0.0-ULP exact! */
            }
        }
        if (pruned_cnt < n_elig) {
            for (uint32_t m = 0u; m < M; ++m) {
                if (sc->slot_hits[m] == 0u) continue;
                int32_t sb = slot_bk[m];
                if (sb < 0 || !bk_elig[sb] || bk_prun[sb]) continue;
                if (!scar_phys_slot_unit_f32(sc, m, u_slot)) continue;
                double dot = 0.0;
                for (uint32_t c = 0u; c < C; ++c) dot += (double)q_unit[c] * (double)u_slot[c];
                ts_scores[m] = scar_clamp_f64_to_f32((double)beta * dot);
            }
        }
    }
    if (need_stage2_bisect) {
        scar_tsallis15_probs_f32(ts_scores, ts_probs, NULL, (int)M);
    }

    memset(rec_acc, 0, (size_t)C * sizeof(double));
    for (uint32_t m = 0u; m < M; ++m) {
        if (sc->slot_hits[m] == 0u) continue;
        float pr = ts_probs[m];
        if (!(pr > 0.0f)) continue;
        int exp_i = (int)sc->slot_exp2[m];
        const uint16_t* s_f16 = sc->slot_vals_f16 + (size_t)m * (size_t)C;
        for (uint32_t c = 0u; c < C; ++c) {
            double v = ldexp((double)scar_f16_bits_to_f32(s_f16[c]), exp_i);
            rec_acc[c] = scar_clamp_f64_1e150(rec_acc[c] + (double)pr * v);
        }
    }
    for (uint32_t c = 0u; c < C; ++c) {
        out_reconstructed_c[c] = scar_clamp_f64_to_f32(rec_acc[c]);
    }
    if (out_pruned_blocks_opt != NULL) *out_pruned_blocks_opt = pruned_cnt;
    return 0;
}

/* ============================================================================
 * 3. Bifurcated Fail-Safe Behrens-Scharf & GoldenSlice Projector (MIG-06, Quebra 2)
 * ============================================================================ */

/* 2^E-equilibrated 2-pass MGS orthonormalizer (H4/S2-BUG-09 fix: works from 1e-300 to 1e+300!) */
static int scar_mgs2_orthonormalize_cols_f64(double* mat, uint32_t rows, uint32_t cols, uint32_t* out_rank) {
    uint32_t kept = 0u;
    for (uint32_t c = 0u; c < cols; ++c) {
        double amax = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            double a = fabs(mat[(size_t)r * (size_t)cols + c]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0)) continue;
        int e_col = 0;
        (void)frexp(amax, &e_col);
        double n0 = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            double v = ldexp(mat[(size_t)r * (size_t)cols + c], -e_col);
            mat[(size_t)r * (size_t)cols + c] = v;
            n0 += v * v;
        }
        if (!(n0 > 0.0)) continue;
        double inv0 = 1.0 / sqrt(n0);
        for (uint32_t r = 0u; r < rows; ++r) {
            mat[(size_t)r * (size_t)cols + c] *= inv0;
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t k = 0u; k < kept; ++k) {
                double dot = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    dot += mat[(size_t)r * (size_t)cols + k] * mat[(size_t)r * (size_t)cols + c];
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    mat[(size_t)r * (size_t)cols + c] -= dot * mat[(size_t)r * (size_t)cols + k];
                }
            }
        }
        double n2 = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            double v = mat[(size_t)r * (size_t)cols + c];
            n2 += v * v;
        }
        if (n2 > 1e-18) { /* Strictly relative to unit initial norm! */
            double inv = 1.0 / sqrt(n2);
            for (uint32_t r = 0u; r < rows; ++r) {
                mat[(size_t)r * (size_t)cols + kept] = mat[(size_t)r * (size_t)cols + c] * inv;
            }
            ++kept;
        }
    }
    *out_rank = kept;
    return 0;
}

int scar_oblique_projector_fit_2e_f32(
    const float* calib_col_major_d_by_t,
    uint32_t dim,
    uint32_t num_frames,
    const float* u_signal_opt,
    uint32_t signal_rank,
    uint32_t max_jammer_rank,
    ScarProjCalibMode mode,
    float ridge_lambda,
    float min_sin_theta,
    ScarObliqueProjector* out_proj
) {
    if (calib_col_major_d_by_t == NULL || out_proj == NULL || dim == 0u || num_frames == 0u || dim > 65536u) {
        return -1;
    }
    size_t cal_numel = 0u, dim2 = 0u, us_numel = 0u;
    if (scar_checked_mul_sz((size_t)dim, (size_t)num_frames, &cal_numel) != 0 ||
        scar_checked_mul_sz((size_t)dim, (size_t)dim, &dim2) != 0) {
        return -1;
    }
    if (u_signal_opt != NULL && signal_rank > 0u) {
        if (scar_checked_mul_sz((size_t)dim, (size_t)signal_rank, &us_numel) != 0) return -1;
    }

    memset(out_proj, 0, sizeof(*out_proj));
    out_proj->dim = dim;
    out_proj->max_thermal_gain = 1.0f;
    out_proj->min_sin_theta_kept = 1.0f;

    if (max_jammer_rank == 0u) return 0;
    if (max_jammer_rank > dim) max_jammer_rank = dim;
    if (max_jammer_rank > SCAR_OBLIQUE_PROJ_MAX_RANK) max_jammer_rank = SCAR_OBLIQUE_PROJ_MAX_RANK;
    /* D3 fix: enforce min_sin_theta >= 1e-3f (matching 1/sin^2 <= 1e6x gain bound) */
    if (!scar_isfinite_f32(min_sin_theta) || min_sin_theta < 1e-3f || min_sin_theta > 0.99f) {
        min_sin_theta = 0.25f;
    }
    if (!scar_isfinite_f32(ridge_lambda) || ridge_lambda < 0.0f) {
        ridge_lambda = 1e-6f;
    }

    /* 2^E scale equilibration on calibration matrix (FP64 widening before scale prevents subnormal flush: M3!) */
    float amax = 0.0f;
    for (size_t i = 0u; i < cal_numel; ++i) {
        float a = fabsf(scar_sanitize_f32(calib_col_major_d_by_t[i]));
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        out_proj->selected_branch = 0;
        return 0;
    }
    float s1 = 1.0f, s2 = 1.0f, is1 = 1.0f, is2 = 1.0f;
    int e_cal = 0, is_z = 1;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &is1, &is2, &e_cal, &is_z);
    (void)is1; (void)is2; (void)e_cal;
    if (is_z) return 0;

    /* Allocate FP64 work buffers */
    double* c_eq   = (double*)calloc(cal_numel, sizeof(double));
    double* c_perp = (double*)calloc(cal_numel, sizeof(double));
    double* gram   = (double*)calloc(dim2, sizeof(double));
    double* u_eig  = (double*)calloc(dim2, sizeof(double));
    double* evals  = (double*)calloc((size_t)dim, sizeof(double));
    double* us_buf = (us_numel > 0u) ? (double*)calloc(us_numel, sizeof(double)) : NULL;
    if (!c_eq || !c_perp || !gram || !u_eig || !evals || (us_numel > 0u && !us_buf)) {
        free(c_eq); free(c_perp); free(gram); free(u_eig); free(evals); free(us_buf);
        return -1;
    }

    for (size_t i = 0u; i < cal_numel; ++i) {
        double v = (double)scar_sanitize_f32(calib_col_major_d_by_t[i]);
        c_eq[i] = (v * (double)s1) * (double)s2;
    }

    uint32_t r_sig = 0u;
    if (us_buf != NULL) {
        for (size_t i = 0u; i < us_numel; ++i) {
            us_buf[i] = (double)scar_sanitize_f32(u_signal_opt[i]);
        }
        scar_mgs2_orthonormalize_cols_f64(us_buf, dim, signal_rank, &r_sig);
    }

    /* Project C_eq into U_S^perp with 2-pass MGS for >100 dB numerical orthogonality (S2-BUG-09) */
    memcpy(c_perp, c_eq, cal_numel * sizeof(double));
    if (r_sig > 0u) {
        for (uint32_t t = 0u; t < num_frames; ++t) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t k = 0u; k < r_sig; ++k) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < dim; ++d) {
                        dot += us_buf[(size_t)d * (size_t)signal_rank + k] *
                               c_perp[(size_t)d * (size_t)num_frames + t];
                    }
                    for (uint32_t d = 0u; d < dim; ++d) {
                        c_perp[(size_t)d * (size_t)num_frames + t] -=
                            dot * us_buf[(size_t)d * (size_t)signal_rank + k];
                    }
                }
            }
        }
    }

    /* Branch Selection (C5/S2-BUG-11 fix):
     *   - No U_S or EXPLICIT Golden -> Branch A (GoldenSlice P_perp = I - U U^T)
     *   - EXPLICIT SIGNAL_FREE -> Branch B (Behrens-Scharf with true multi-rank principal-angle SVD)
     *   - BLIND or AUTO (when U_S is given!) -> Fail-closed Branch C (OSP strictly in U_S^perp):
     *     guarantees 0.0% jammer amplification into U_S for ALL finite-sample correlations rho in [0, 1]
     *     and ALL S/J ratios, and 1.00x thermal noise when jammer is absent! */
    int branch = 1;
    if (r_sig == 0u || mode == SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN) {
        branch = 1;
    } else if (mode == SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE) {
        branch = 2;
    } else {
        branch = 3;
    }

    int rc = 0;
    if (branch == 1) {
        /* Branch A: GoldenSlice orthogonal projector P_perp = I - U U^T on C_eq */
        scar_sc2_gram_sym_f64(c_eq, dim, num_frames, gram);
        if (scar_sc2_psd_eig_f64(dim, gram, u_eig, evals) != 0) { rc = -1; goto done; }
        uint32_t r_eff = 0u;
        double s0 = evals[0];
        if (s0 > 0.0) {
            for (uint32_t k = 0u; k < max_jammer_rank; ++k) {
                if (evals[k] > 1e-12 * s0) ++r_eff;
            }
        }
        out_proj->selected_branch = (r_eff > 0u) ? 1 : 0;
        out_proj->eff_rank = r_eff;
        if (r_eff > 0u) {
            out_proj->u_j = (float*)calloc((size_t)dim * (size_t)r_eff, sizeof(float));
            out_proj->u_tilde_j = (float*)calloc((size_t)dim * (size_t)r_eff, sizeof(float));
            if (!out_proj->u_j || !out_proj->u_tilde_j) { rc = -1; goto done; }
            for (uint32_t d = 0u; d < dim; ++d) {
                for (uint32_t k = 0u; k < r_eff; ++k) {
                    float v = scar_clamp_f64_to_f32(u_eig[(size_t)d * (size_t)dim + k]);
                    out_proj->u_j[(size_t)d * (size_t)r_eff + k] = v;
                    out_proj->u_tilde_j[(size_t)d * (size_t)r_eff + k] = v;
                }
            }
        }
    } else if (branch == 2) {
        /* Branch B: Behrens-Scharf Oblique Projector with TRUE Subspace Principal-Angle SVD (C6/S2-BUG-04 fix!):
         *   1. Eigendecompose G = C_eq C_eq^T via symmetric Jacobi (kappa^2).
         *   2. Collect up to max_jammer_rank candidate jammer vectors U_cand (scanning k < dim so collinear
         *      modes never starve later valid jammers: M2!) and their 2-pass projections P_cand = P_{perp S} U_cand.
         *   3. Eigendecompose M_0 = P_cand^T P_cand = V diag(lambda_m) V^T -> exact principal sines sin_m = sqrt(lambda_m).
         *   4. Keep ONLY modes with sin_m >= min_sin_theta, rotate U_J[:, j] = U_cand V[:, m],
         *      U_tilde_J[:, j] = (P_cand V[:, m]) / (lambda_m + ridge_lambda).
         *      Provably guarantees actual thermal noise gain <= 1 / sin^2(theta_min) for ALL ranks >= 1! */
        scar_sc2_gram_sym_f64(c_eq, dim, num_frames, gram);
        if (scar_sc2_psd_eig_f64(dim, gram, u_eig, evals) != 0) { rc = -1; goto done; }

        double* tmp_p   = (double*)calloc((size_t)dim, sizeof(double));
        double* u_cand  = (double*)calloc((size_t)dim * (size_t)max_jammer_rank, sizeof(double));
        double* p_cand  = (double*)calloc((size_t)dim * (size_t)max_jammer_rank, sizeof(double));
        if (!tmp_p || !u_cand || !p_cand) {
            free(tmp_p); free(u_cand); free(p_cand);
            rc = -1; goto done;
        }

        uint32_t r_cand = 0u;
        double s0 = evals[0];
        if (s0 > 0.0) {
            for (uint32_t k = 0u; k < dim && r_cand < max_jammer_rank; ++k) {
                if (!(evals[k] > 1e-12 * s0)) break;
                for (uint32_t d = 0u; d < dim; ++d) tmp_p[d] = u_eig[(size_t)d * (size_t)dim + k];
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint32_t s = 0u; s < r_sig; ++s) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < dim; ++d) dot += us_buf[(size_t)d * (size_t)signal_rank + s] * tmp_p[d];
                        for (uint32_t d = 0u; d < dim; ++d) tmp_p[d] -= dot * us_buf[(size_t)d * (size_t)signal_rank + s];
                    }
                }
                double pn2 = 0.0;
                for (uint32_t d = 0u; d < dim; ++d) pn2 += tmp_p[d] * tmp_p[d];
                if (sqrt(fmax(pn2, 0.0)) >= (double)min_sin_theta) {
                    for (uint32_t d = 0u; d < dim; ++d) {
                        u_cand[(size_t)d * (size_t)max_jammer_rank + r_cand] = u_eig[(size_t)d * (size_t)dim + k];
                        p_cand[(size_t)d * (size_t)max_jammer_rank + r_cand] = tmp_p[d];
                    }
                    ++r_cand;
                }
            }
        }
        free(tmp_p);

        if (r_cand > 0u) {
            double* m0   = (double*)calloc((size_t)r_cand * (size_t)r_cand, sizeof(double));
            double* m_v  = (double*)calloc((size_t)r_cand * (size_t)r_cand, sizeof(double));
            double* m_ev = (double*)calloc((size_t)r_cand, sizeof(double));
            if (!m0 || !m_v || !m_ev) {
                free(m0); free(m_v); free(m_ev); free(u_cand); free(p_cand);
                rc = -1; goto done;
            }
            for (uint32_t a = 0u; a < r_cand; ++a) {
                for (uint32_t b = 0u; b <= a; ++b) {
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < dim; ++d) {
                        acc += p_cand[(size_t)d * (size_t)max_jammer_rank + a] *
                               p_cand[(size_t)d * (size_t)max_jammer_rank + b];
                    }
                    m0[(size_t)a * (size_t)r_cand + b] = acc;
                    m0[(size_t)b * (size_t)r_cand + a] = acc;
                }
            }
            if (scar_sc2_psd_eig_f64(r_cand, m0, m_v, m_ev) != 0) {
                free(m0); free(m_v); free(m_ev); free(u_cand); free(p_cand);
                rc = -1; goto done;
            }
            double sin_min_sq = (double)min_sin_theta * (double)min_sin_theta;
            uint32_t r_eff = 0u;
            double min_sin_obs = 1.0;
            for (uint32_t m = 0u; m < r_cand; ++m) {
                if (m_ev[m] >= sin_min_sq) {
                    double sm = sqrt(m_ev[m]);
                    if (sm < min_sin_obs) min_sin_obs = sm;
                    ++r_eff;
                }
            }

            out_proj->selected_branch = (r_eff > 0u) ? 2 : 0;
            out_proj->eff_rank = r_eff;
            out_proj->min_sin_theta_kept = (float)min_sin_obs;
            out_proj->max_thermal_gain = (r_eff > 0u) ? (float)(1.0 / fmax(min_sin_obs * min_sin_obs, 1e-6)) : 1.0f;

            if (r_eff > 0u) {
                out_proj->u_j = (float*)calloc((size_t)dim * (size_t)r_eff, sizeof(float));
                out_proj->u_tilde_j = (float*)calloc((size_t)dim * (size_t)r_eff, sizeof(float));
                if (!out_proj->u_j || !out_proj->u_tilde_j) {
                    free(m0); free(m_v); free(m_ev); free(u_cand); free(p_cand);
                    rc = -1; goto done;
                }
                uint32_t j_out = 0u;
                for (uint32_t m = 0u; m < r_cand && j_out < r_eff; ++m) {
                    if (m_ev[m] < sin_min_sq) continue;
                    double inv_denom = 1.0 / (m_ev[m] + (double)ridge_lambda);
                    for (uint32_t d = 0u; d < dim; ++d) {
                        double u_rot = 0.0, p_rot = 0.0;
                        for (uint32_t a = 0u; a < r_cand; ++a) {
                            double v_am = m_v[(size_t)a * (size_t)r_cand + m];
                            u_rot += u_cand[(size_t)d * (size_t)max_jammer_rank + a] * v_am;
                            p_rot += p_cand[(size_t)d * (size_t)max_jammer_rank + a] * v_am;
                        }
                        out_proj->u_j[(size_t)d * (size_t)r_eff + j_out] = scar_clamp_f64_to_f32(u_rot);
                        out_proj->u_tilde_j[(size_t)d * (size_t)r_eff + j_out] = scar_clamp_f64_to_f32(p_rot * inv_denom);
                    }
                    ++j_out;
                }
            }
            free(m0); free(m_v); free(m_ev);
        }
        free(u_cand);
        free(p_cand);
    } else {
        /* Branch C: Blind Coexistence Fail-Safe (Quebra 2 Guarantee + H5/H7/S2-BUG-08 fix!):
         *   NEVER executes C_cal @ V_perp!
         *   1. Re-equilibrate c_perp independently via 2^E (protects weak orthogonal jammers under 1e+6 signals).
         *   2. Compute symmetric Gram of c_perp -> descending eigenvalues via two-sided Jacobi.
         *   3. Rank-aware MP Spectral Ratio Gate over eff_bulk = min(free_dims, num_frames) (ZERO 4096 stack cap!):
         *      rejects isotropic noise EVEN when num_frames < free_dims or free_dims == 2!
         *   4. Restrict U_J = U_tilde_J strictly inside U_S^perp -> GUARANTEES 0.0% jammer injection into U_S! */
        uint32_t free_dims = (dim > r_sig) ? (dim - r_sig) : 0u;
        uint32_t eff_bulk = (free_dims < num_frames) ? free_dims : num_frames;
        /* D2 fix: require eff_bulk >= 2 to estimate isotropic noise bulk; also suppress per-row FP32 cancellation dust! */
        if (eff_bulk < 2u) {
            out_proj->selected_branch = 0;
            goto done;
        }
        const double dust_ratio_sq = (16.0 * (double)FLT_EPSILON) * (16.0 * (double)FLT_EPSILON);
        double amax_perp = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const double* req = c_eq + (size_t)d * (size_t)num_frames;
            double* rperp = c_perp + (size_t)d * (size_t)num_frames;
            double eq_n2 = 0.0, perp_n2 = 0.0, row_max = 0.0;
            for (uint32_t t = 0u; t < num_frames; ++t) {
                eq_n2 += req[t] * req[t];
                perp_n2 += rperp[t] * rperp[t];
                double a = fabs(rperp[t]);
                if (a > row_max) row_max = a;
            }
            if (perp_n2 <= dust_ratio_sq * eq_n2) {
                memset(rperp, 0, (size_t)num_frames * sizeof(double));
            } else if (row_max > amax_perp) {
                amax_perp = row_max;
            }
        }
        if (!(amax_perp > 0.0)) {
            out_proj->selected_branch = 0;
            goto done;
        }
        int e_p = 0;
        (void)frexp(amax_perp, &e_p);
        for (size_t i = 0u; i < cal_numel; ++i) c_perp[i] = ldexp(c_perp[i], -e_p);

        scar_sc2_gram_sym_f64(c_perp, dim, num_frames, gram);
        if (scar_sc2_psd_eig_f64(dim, gram, u_eig, evals) != 0) { rc = -1; goto done; }

        /* evals is sorted descending; structural rank is <= eff_bulk = min(free_dims, num_frames) >= 2 */
        double noise_floor = (eff_bulk > 2u) ? evals[eff_bulk >> 1] : evals[1];
        double q_mp = (free_dims <= num_frames)
                          ? ((double)free_dims / (double)num_frames)
                          : ((double)num_frames / (double)free_dims);
        double mp_ratio = 1.0 + sqrt(q_mp);
        double spec_thr = fmax(4.0 * mp_ratio * mp_ratio * noise_floor, 1e-12 * evals[0]);

        uint32_t r_eff = 0u;
        if (evals[0] > 0.0) {
            for (uint32_t k = 0u; k < max_jammer_rank && k < eff_bulk; ++k) {
                if (evals[k] > spec_thr) ++r_eff;
            }
        }

        if (r_eff == 0u) {
            out_proj->selected_branch = 0; /* Identity: 1.00x thermal noise when jammer absent! */
            out_proj->eff_rank = 0u;
            out_proj->max_thermal_gain = 1.0f;
            goto done;
        }

        /* Re-orthogonalize kept basis explicitly against U_S (2-pass MGS) -> 0.0-ULP U_S^T U_J == 0 */
        double* uj_orth = (double*)calloc((size_t)dim * (size_t)r_eff, sizeof(double));
        if (!uj_orth) { rc = -1; goto done; }
        for (uint32_t k = 0u; k < r_eff; ++k) {
            for (uint32_t d = 0u; d < dim; ++d) uj_orth[(size_t)d * (size_t)r_eff + k] = u_eig[(size_t)d * (size_t)dim + k];
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t s = 0u; s < r_sig; ++s) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < dim; ++d) dot += us_buf[(size_t)d * (size_t)signal_rank + s] * uj_orth[(size_t)d * (size_t)r_eff + k];
                    for (uint32_t d = 0u; d < dim; ++d) uj_orth[(size_t)d * (size_t)r_eff + k] -= dot * us_buf[(size_t)d * (size_t)signal_rank + s];
                }
            }
        }
        uint32_t final_r = 0u;
        scar_mgs2_orthonormalize_cols_f64(uj_orth, dim, r_eff, &final_r);
        if (final_r == 0u) {
            free(uj_orth);
            out_proj->selected_branch = 0;
            out_proj->eff_rank = 0u;
            out_proj->max_thermal_gain = 1.0f;
            goto done;
        }
        out_proj->selected_branch = 3;
        out_proj->eff_rank = final_r;
        out_proj->min_sin_theta_kept = 1.0f;
        out_proj->max_thermal_gain = 1.0f;
        out_proj->u_j = (float*)calloc((size_t)dim * (size_t)final_r, sizeof(float));
        out_proj->u_tilde_j = (float*)calloc((size_t)dim * (size_t)final_r, sizeof(float));
        if (!out_proj->u_j || !out_proj->u_tilde_j) { free(uj_orth); rc = -1; goto done; }
        for (uint32_t d = 0u; d < dim; ++d) {
            for (uint32_t k = 0u; k < final_r; ++k) {
                float v = scar_clamp_f64_to_f32(uj_orth[(size_t)d * (size_t)r_eff + k]);
                out_proj->u_j[(size_t)d * (size_t)final_r + k] = v;
                out_proj->u_tilde_j[(size_t)d * (size_t)final_r + k] = v;
            }
        }
        free(uj_orth);
    }

done:
    free(c_eq);
    free(c_perp);
    free(gram);
    free(u_eig);
    free(evals);
    free(us_buf);
    if (rc != 0) {
        scar_oblique_projector_free(out_proj);
    }
    return rc;
}

typedef struct {
    const float* u_j;
    const float* u_tilde_j;
    float*       out_d_by_t;
    uint32_t     dim;
    uint32_t     num_frames;
    uint32_t     eff_rank;
} ScarObliqueApplyTileCtx;

/* 16-frame cache-line tiled worker: exact ascending d & k FP64 summation (0-ULP bit-exact 1T == MT),
 * 100% in-place safe (Pass 1 finishes all D rows before Pass 2 writes any element in tile [t0, t0+L)). */
static void scar_oblique_apply_tile16_worker(size_t tile_idx, size_t total, void* user_ctx) {
    (void)total;
    ScarObliqueApplyTileCtx* ctx = (ScarObliqueApplyTileCtx*)user_ctx;
    uint32_t t0 = (uint32_t)(tile_idx << 4);
    if (t0 >= ctx->num_frames) return;
    uint32_t rem = ctx->num_frames - t0;
    uint32_t L = (rem >= 16u) ? 16u : rem;
    uint32_t D = ctx->dim;
    uint32_t R = ctx->eff_rank;
    size_t nf = (size_t)ctx->num_frames;

    double coeffs[SCAR_OBLIQUE_PROJ_MAX_RANK][16];
    for (uint32_t k = 0u; k < R; ++k) {
        for (uint32_t j = 0u; j < L; ++j) coeffs[k][j] = 0.0;
    }

    for (uint32_t d = 0u; d < D; ++d) {
        const float* xrow = ctx->out_d_by_t + (size_t)d * nf + t0;
        const float* ut_row = ctx->u_tilde_j + (size_t)d * (size_t)R;
        double xv[16];
        for (uint32_t j = 0u; j < L; ++j) {
            xv[j] = (double)scar_sanitize_f32(xrow[j]);
        }
        for (uint32_t k = 0u; k < R; ++k) {
            double utk = (double)scar_sanitize_f32(ut_row[k]);
            double* ck = coeffs[k];
            for (uint32_t j = 0u; j < L; ++j) {
                ck[j] += utk * xv[j];
            }
        }
    }

    for (uint32_t d = 0u; d < D; ++d) {
        float* xrow = ctx->out_d_by_t + (size_t)d * nf + t0;
        const float* uj_row = ctx->u_j + (size_t)d * (size_t)R;
        double sub[16];
        for (uint32_t j = 0u; j < L; ++j) sub[j] = 0.0;
        for (uint32_t k = 0u; k < R; ++k) {
            double ujk = (double)scar_sanitize_f32(uj_row[k]);
            const double* ck = coeffs[k];
            for (uint32_t j = 0u; j < L; ++j) {
                sub[j] += ujk * ck[j];
            }
        }
        for (uint32_t j = 0u; j < L; ++j) {
            double xv = (double)scar_sanitize_f32(xrow[j]);
            xrow[j] = scar_clamp_f64_to_f32(xv - sub[j]);
        }
    }
}

int scar_oblique_projector_apply_2e_f32(
    const ScarObliqueProjector* proj,
    const float* in_d_by_t,
    uint32_t num_frames,
    float* out_d_by_t
) {
    if (proj == NULL) {
        return -1;
    }
    uint32_t D = proj->dim;
    uint32_t R = proj->eff_rank;
    if (scar_oblique_proj_validate_apply_args(
            proj->u_j, proj->u_tilde_j, in_d_by_t, out_d_by_t, D, num_frames, R) != 0) {
        return -1;
    }
    size_t numel = 0u, total_bytes = 0u;
    if (scar_checked_mul_sz((size_t)D, (size_t)num_frames, &numel) != 0 ||
        scar_checked_mul_sz(numel, sizeof(float), &total_bytes) != 0) {
        return -1;
    }
    if (out_d_by_t != in_d_by_t) {
        memmove(out_d_by_t, in_d_by_t, total_bytes);
    }
    if (R == 0u) {
        for (size_t i = 0u; i < numel; ++i) {
            out_d_by_t[i] = scar_sanitize_f32(out_d_by_t[i]);
        }
        return 0; /* Sanitized identity branch matching Metal & CUDA */
    }

    /* P * X = X - U_J * (U_tilde_J^T * X) in FP64 with NaN/Inf sanitization on inputs AND bases */
    size_t n_tiles = ((size_t)num_frames + 15u) >> 4;
    ScarObliqueApplyTileCtx tctx;
    tctx.u_j        = proj->u_j;
    tctx.u_tilde_j  = proj->u_tilde_j;
    tctx.out_d_by_t = out_d_by_t;
    tctx.dim        = D;
    tctx.num_frames = num_frames;
    tctx.eff_rank   = R;
    scar_parallel_chunks_run(n_tiles, (numel >= 4096u && n_tiles >= 4u) ? 4u : SIZE_MAX, scar_oblique_apply_tile16_worker, &tctx);
    return 0;
}

void scar_oblique_projector_free(ScarObliqueProjector* proj) {
    if (proj == NULL) return;
    free(proj->u_j);
    free(proj->u_tilde_j);
    memset(proj, 0, sizeof(*proj));
}

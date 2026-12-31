/*
 * native/include/scar_math_2e.h
 *
 * Zero-Dependency IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Arithmetic,
 * FTZ-Immune Normalization, Deterministic SplitMix64/Noble-8 QMC,
 * Canonical Gosset E8 (1.000 bpw + 0x00 Vacuum + H_8 Outer Shell),
 * Rational C^1 Ternary Pullback (Zero-STE), and Tsallis-1.5 Primitives.
 *
 * Compatible with C99, C++20, Apple Objective-C++, and NVIDIA CUDA (__host__ __device__).
 */

#ifndef SCAR_MATH_2E_H
#define SCAR_MATH_2E_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define SCAR_HD __host__ __device__ __forceinline__
#define SCAR_DEV __device__ __forceinline__
#else
#define SCAR_HD static inline
#define SCAR_DEV static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Bit-Exact IEEE-754 Inspection & Two-Step Sterbenz-Dekker 2^E Scaling
 *    Immune to subnormals (1e-42), +-FLT_MAX (3.4e38), +-1e20, +-0.0, NaN/Inf.
 * ============================================================================ */

SCAR_HD uint32_t scar_f32_to_bits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    uint32_t u;
    memcpy(&u, &x, sizeof(uint32_t));
    return u;
#endif
}

SCAR_HD float scar_bits_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x;
    memcpy(&x, &u, sizeof(float));
    return x;
#endif
}

/* Convert unsigned FP32 magnitude bits (< 0x7F800000) to finite non-negative FP64 (shared by Metal & CUDA Ruiz) */
SCAR_HD double scar_f32_abs_bits_to_f64(uint32_t abs_u) {
    if (abs_u == 0u || abs_u >= 0x7F800000u) return 0.0;
    return (double)scar_bits_to_f32(abs_u);
}

#define SCAR_M2E_FN          SCAR_HD
#define SCAR_M2E_U32         uint32_t
#define SCAR_M2E_U64         uint64_t
#define SCAR_M2E_I64         int64_t
#define SCAR_M2E_U8          uint8_t
#define SCAR_M2E_THR_PTR(T)  T*
#define SCAR_M2E_F32_BITS    scar_f32_to_bits
#define SCAR_M2E_BITS_F32    scar_bits_to_f32
#define SCAR_M2E_FLT_MAX     FLT_MAX
#define SCAR_M2E_SQRTF(x)    sqrtf(x)
#define SCAR_M2E_COSF(x)     cosf(x)
#define SCAR_M2E_SINF(x)     sinf(x)
#define SCAR_M2E_POWF(a, b)  powf((a), (b))
#define SCAR_M2E_FLOORF(x)   floorf(x)
#define SCAR_M2E_CS_REAL     double
#define SCAR_M2E_CS_ABS(x)   fabs(x)
SCAR_HD uint64_t scar_popcnt_u64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return (uint64_t)__popcll((unsigned long long)x);
#else
    return (uint64_t)__builtin_popcountll((unsigned long long)x);
#endif
}
#define SCAR_M2E_POPCNT64(x) scar_popcnt_u64((uint64_t)(x))
#include "scar_math_2e_core.inc"
#undef SCAR_M2E_POPCNT64
#undef SCAR_M2E_CS_ABS
#undef SCAR_M2E_CS_REAL
#undef SCAR_M2E_FLOORF
#undef SCAR_M2E_POWF
#undef SCAR_M2E_SINF
#undef SCAR_M2E_COSF
#undef SCAR_M2E_SQRTF
#undef SCAR_M2E_FLT_MAX
#undef SCAR_M2E_BITS_F32
#undef SCAR_M2E_F32_BITS
#undef SCAR_M2E_THR_PTR
#undef SCAR_M2E_U8
#undef SCAR_M2E_I64
#undef SCAR_M2E_U64
#undef SCAR_M2E_U32
#undef SCAR_M2E_FN

/* Canonical single-source FP64 constants (C99/C++20/CUDA — zero mutable VRAM globals) */
#define SCAR_FLT_TRUE_MIN_F64                 1.40129846432481707e-45
#define SCAR_UNIT_NORM_SQ_EPS_F64             1e-300
#define SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64  1e-8
#define SCAR_MGS2_ORTHO_FLOOR_SQ_F64          1e-12
#define SCAR_BEHRENS_UTILDE_NORM_MAX_F64      0.45
#define SCAR_BEHRENS_CALIB_PIVOT_MIN_F64      1e-4
#define SCAR_BEHRENS_CALIB_INV_MAX_F64        100.0
#define SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64   16.0
#define SCAR_BEHRENS_CALIB_BIORTH_TOL_F64     1e-2
#define SCAR_BEHRENS_CALIB_GRAM_RIDGE_F64     1e-6
#define SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64     0.25
#define SCAR_GOLDEN_STIEFEL_LR_SCALE_F64      0.25
#define SCAR_GOLDEN_CALIB_PHASE_F32           0.19634954f
#define SCAR_PROJ_CALIB_BETA_SCALE_F32        0.15f
#define SCAR_V1_NULLSPACE_TRACE_EPS_F64       1e-300
#define SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64     1.0e-2
#define SCAR_TSALLIS15_LO_F64                 (-2.0)
#define SCAR_TSALLIS15_PSUM_EPS_F64           1e-24
#define SCAR_TSALLIS15_TIE_TOL_F64            1e-7
#define SCAR_TSALLIS15_LOSS_CAP_F64           1.0e34
#define SCAR_BIORTH_LAMBDA_DEFAULT_F64        1e-3
#define SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64      1e-12
#define SCAR_BIORTH_CHOL_DIAG_MIN_F64         1e-6
#define SCAR_CAYLEY_SCHUR_PIV_A_F64           1e-8
#define SCAR_CAYLEY_SCHUR_PIV_S_F64           1e-12
#define SCAR_CAYLEY_SCHUR_MAX_SCALE_F64       1.0e4
#define SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64 1.0e35
#define SCAR_SCI2D_RUIZ_ID_LO_F64             0.25
#define SCAR_SCI2D_RUIZ_ID_HI_F64             4.0
#define SCAR_SCI2D_IMP_DAMP_MIN_F64           0.125
#define SCAR_SCI2D_IMP_DAMP_MAX_F64           8.0
#define SCAR_SCI2D_IMP_NORM_MIN_F64           1.0e-6
#define SCAR_SCI2D_IMP_NORM_MAX_F64           1.0e6
#define SCAR_SCI2D_IMP_MAX_POS_F64            1.0e12
#define SCAR_CAYLEY_GJ_PIV_F64                1e-15
#define SCAR_BLOCK_CAYLEY_DET_EPS_F64         1e-15
#define SCAR_TERNARY_THRESH_RMS_COEFF         0.68f
#define SCAR_TERNARY_GAP_MIN_RMS_COEFF        0.15f
#define SCAR_C1_PSI_PRIME_FLOOR               0.05f
#define SCAR_C1_PSI_HARD_LAMBDA_F64           0.05
#define SCAR_C1_PSI_HARD_TAU1_F64             0.70
#define SCAR_C1_TAU_E8_SCAR                   0.50f
#define SCAR_C1_TAU_MOS_SCAR                  0.35f
#define SCAR_QMC_DITHER_LO                    1e-4f
#define SCAR_QMC_DITHER_HI                    0.9999f
#define SCAR_PI_F64                           3.14159265358979323846
#define SCAR_GOLDEN_PHI_F64                   1.6180339887498949
#define SCAR_GOLDEN_PHI_INV_F64               0.6180339887498949

SCAR_HD int scar_isfinite_f32(float x) {
    return scar_core_isfinite_f32(x);
}

SCAR_HD int scar_isnan_f32(float x) {
    return scar_core_isnan_f32(x);
}

SCAR_HD float scar_sanitize_f32(float x) {
    return scar_core_sanitize_f32(x);
}

/* Exact 2^e float construction for e in [-126, +127] */
SCAR_HD float scar_pow2_exact_f32(int e) {
    return scar_core_pow2_exact_f32(e);
}

SCAR_HD double scar_bits_to_f64(uint64_t bits) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)bits);
#else
    double d;
    memcpy(&d, &bits, sizeof(double));
    return d;
#endif
}

/* Exact 2^e IEEE-754 binary64 construction for e in [-1022, +1023] (0-ULP, zero libm) */
SCAR_HD double scar_pow2_exact_f64(int e) {
    if (e < -1022) e = -1022;
    if (e > 1023)  e = 1023;
    uint64_t bits = ((uint64_t)(e + 1023)) << 52;
    return scar_bits_to_f64(bits);
}

SCAR_HD uint64_t scar_f64_to_bits(double x) {
#ifdef __CUDA_ARCH__
    return (uint64_t)__double_as_longlong(x);
#else
    uint64_t u;
    memcpy(&u, &x, sizeof(uint64_t));
    return u;
#endif
}

SCAR_HD int scar_isfinite_f64(double x) {
    return (scar_f64_to_bits(x) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

SCAR_HD int scar_isnan_f64(double x) {
    return (scar_f64_to_bits(x) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

SCAR_HD int scar_f64_exponent(double x) {
    uint64_t bits = scar_f64_to_bits(x) & 0x7FFFFFFFFFFFFFFFULL;
    if (bits == 0ULL || bits >= 0x7FF0000000000000ULL) return 0;
    int exp_field = (int)((bits >> 52) & 0x7FFULL);
    if (exp_field == 0) {
        double ax = scar_bits_to_f64(bits);
        double xn = ax * scar_pow2_exact_f64(64);
        uint64_t nb = scar_f64_to_bits(xn) & 0x7FFFFFFFFFFFFFFFULL;
        int ne = (int)((nb >> 52) & 0x7FFULL);
        return (ne > 0) ? (ne - 1023 - 64) : -1075;
    }
    return exp_field - 1023;
}

/* Safe FP64 inverse square root guarded against NaN, +Inf, -0.0, and singular cancellation */
SCAR_HD double scar_safe_inv_sqrt_f64(double norm_sq, double min_sq_threshold, int strict_gt) {
    if (!scar_isfinite_f64(norm_sq)) return 0.0;
    if (strict_gt ? !(norm_sq > min_sq_threshold) : !(norm_sq >= min_sq_threshold)) return 0.0;
    double inv = 1.0 / sqrt(norm_sq);
    return scar_isfinite_f64(inv) ? inv : 0.0;
}

SCAR_HD double scar_unit_inv_norm_f64(double norm_sq) {
    return scar_safe_inv_sqrt_f64(norm_sq, SCAR_UNIT_NORM_SQ_EPS_F64, 1);
}

/* Tri-Compass singular cancellation inverse norm: 1/sqrt(norm_sq) iff norm_sq >= 1e-8 (||v|| >= 1e-4), else 0.0 */
SCAR_HD double scar_tricompass_inv_norm_f64(double norm_sq) {
    return scar_safe_inv_sqrt_f64(norm_sq, SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F64, 0);
}

/* Cap-only inverse norm: returns 1/sqrt(norm_sq) iff norm_sq > cap_sq, else 1.0 (leaves sub-cap vectors unscaled) */
SCAR_HD double scar_cap_inv_norm_f64(double norm_sq, double cap_sq) {
    if (!scar_isfinite_f64(norm_sq) || !(norm_sq > cap_sq)) return 1.0;
    double inv = 1.0 / sqrt(norm_sq);
    return scar_isfinite_f64(inv) ? inv : 1.0;
}

#ifndef SCAR_EXP2_SAFE_CLAMP
#define SCAR_EXP2_SAFE_CLAMP 300
#endif

/* Canonical Block-64 dimension ceiling, multi-bucket ceiling & UVV integer bounds (pure core algebra) */
#ifndef SCAR_MAX_DIM_ALIGN64
#define SCAR_MAX_DIM_ALIGN64        65472u
#endif
#ifndef SCAR_BIORTH_MAX_BUCKETS
#define SCAR_BIORTH_MAX_BUCKETS     64u
#endif
#ifndef SCAR_UVV_Q4_LO
#define SCAR_UVV_Q4_LO              (-8)
#define SCAR_UVV_Q4_HI              7
#define SCAR_UVV_Q8_LO              (-128)
#define SCAR_UVV_Q8_HI_HOMOTHETIC   112 /* 16 * SCAR_UVV_Q4_HI (0-ULP homothetic nested crystal) */
#define SCAR_UVV_Q8_HI_FULL         127 /* Full int8_t upper bound for crystal-reassigned fold/gear & momentum */
#endif

/* Exact 2-Bit Ternary Packing (4 weights per uint8_t: 00=0, 01=+1, 10=-1) */
SCAR_HD uint8_t scar_pack_ternary4(int8_t t0, int8_t t1, int8_t t2, int8_t t3) {
    uint8_t c0 = (t0 > 0) ? 1u : ((t0 < 0) ? 2u : 0u);
    uint8_t c1 = (t1 > 0) ? 1u : ((t1 < 0) ? 2u : 0u);
    uint8_t c2 = (t2 > 0) ? 1u : ((t2 < 0) ? 2u : 0u);
    uint8_t c3 = (t3 > 0) ? 1u : ((t3 < 0) ? 2u : 0u);
    return (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
}

SCAR_HD float scar_unpack_ternary_elem(const uint8_t* packed, size_t elem_idx) {
    return scar_core_unpack_ternary_elem(packed[elem_idx >> 2], (uint32_t)(elem_idx & 3u));
}

/* Canonical harmonic inverse frequency for planar SO(2) phase rotation */
SCAR_HD float scar_proper_time_inv_freq(uint32_t k, uint32_t d_form) {
    return scar_core_proper_time_inv_freq_f32(k, d_form);
}

SCAR_HD double scar_pow2_clamped_f64(int e) {
    int ec = (e > SCAR_EXP2_SAFE_CLAMP) ? SCAR_EXP2_SAFE_CLAMP
           : ((e < -SCAR_EXP2_SAFE_CLAMP) ? -SCAR_EXP2_SAFE_CLAMP : e);
    return scar_pow2_exact_f64(ec);
}

/* Exact multi-step FP64 power-of-two scaling v * 2^e across full IEEE-754 range (zero libm, CPU+CUDA) */
SCAR_HD double scar_scale_pow2_f64(double v, int e) {
    if (e == 0 || v == 0.0 || !scar_isfinite_f64(v)) return v;
    if (e > 2100) e = 2100;
    if (e < -2100) e = -2100;
    while (e > 1022) {
        v *= scar_pow2_exact_f64(1022);
        e -= 1022;
    }
    while (e < -1022) {
        v *= scar_pow2_exact_f64(-1022);
        e += 1022;
    }
    return v * scar_pow2_exact_f64(e);
}

SCAR_HD double scar_sat_scale_from_n2_f64(double n2) {
    if (!scar_isfinite_f64(n2) || !(n2 > 0.0)) return 1.0;
    double s = 1.0 / sqrt(1.0 + n2);
    return scar_isfinite_f64(s) ? s : 0.0;
}

/* Exact Fenchel-Young Tsallis-1.5 loss from bisection tau_star & unnormalized u2/u3 sums
 * (normalizes sum_p15 = sum_u3 / (sum_u2 * sqrt(sum_u2)) so finite bisection never drifts!). */
SCAR_HD double scar_tsallis15_fy_from_tau_f64(
    double tau_star,
    double sum_u2,
    double sum_u3,
    double z_tgt_shifted
) {
    double sum_p15 = 0.0;
    if (scar_isfinite_f64(sum_u2) && sum_u2 > SCAR_TSALLIS15_PSUM_EPS_F64 && scar_isfinite_f64(sum_u3)) {
        double denom = sum_u2 * sqrt(sum_u2);
        if (scar_isfinite_f64(denom) && denom > 0.0) {
            sum_p15 = sum_u3 / denom;
        }
    }
    double loss = tau_star + (2.0 / 3.0) * sum_p15 - z_tgt_shifted + (4.0 / 3.0);
    if (!scar_isfinite_f64(loss) || loss < 0.0) return 0.0;
    return (loss > SCAR_TSALLIS15_LOSS_CAP_F64) ? SCAR_TSALLIS15_LOSS_CAP_F64 : loss;
}

/* Single-source FP64 partial-pivoting Gauss-Jordan solver (C99 & CUDA __device__):
 * fail-closed on invalid dims, non-finite mat/rhs inputs, < SCAR_CAYLEY_GJ_PIV_F64 pivots,
 * or non-finite elimination outputs; returns min_piv (> 0.0 on success, 0.0 on failure). */
SCAR_HD double scar_gauss_jordan_f64_inline(int n, int nrhs, double* mat, double* rhs) {
    if (n <= 0 || nrhs < 0 || n > 46340 || (nrhs > 0 && nrhs > INT32_MAX / n) ||
        mat == NULL || (nrhs > 0 && rhs == NULL)) return 0.0;
    for (int i = 0; i < n * n; ++i) {
        if (!scar_isfinite_f64(mat[i])) return 0.0;
    }
    for (int i = 0; i < n * nrhs; ++i) {
        if (!scar_isfinite_f64(rhs[i])) return 0.0;
    }
    double min_piv = DBL_MAX;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = fabs(mat[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double av = fabs(mat[r * n + col]);
            if (av > best) {
                best = av;
                piv = r;
            }
        }
        if (!scar_isfinite_f64(best) || best < SCAR_CAYLEY_GJ_PIV_F64) return 0.0;
        if (best < min_piv) min_piv = best;

        if (piv != col) {
            for (int c = col; c < n; ++c) {
                double t = mat[col * n + c];
                mat[col * n + c] = mat[piv * n + c];
                mat[piv * n + c] = t;
            }
            for (int c = 0; c < nrhs; ++c) {
                double t = rhs[col * nrhs + c];
                rhs[col * nrhs + c] = rhs[piv * nrhs + c];
                rhs[piv * nrhs + c] = t;
            }
        }

        double inv_d = 1.0 / mat[col * n + col];
        if (!scar_isfinite_f64(inv_d)) return 0.0;
        mat[col * n + col] = 1.0;
        for (int c = col + 1; c < n; ++c) {
            double v = mat[col * n + c] * inv_d;
            if (!scar_isfinite_f64(v)) return 0.0;
            mat[col * n + c] = v;
        }
        for (int c = 0; c < nrhs; ++c) {
            double v = rhs[col * nrhs + c] * inv_d;
            if (!scar_isfinite_f64(v)) return 0.0;
            rhs[col * nrhs + c] = v;
        }

        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = mat[r * n + col];
            if (f == 0.0) continue;
            mat[r * n + col] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                double v = mat[r * n + c] - f * mat[col * n + c];
                if (!scar_isfinite_f64(v)) return 0.0;
                mat[r * n + c] = v;
            }
            for (int c = 0; c < nrhs; ++c) {
                double v = rhs[r * nrhs + c] - f * rhs[col * nrhs + c];
                if (!scar_isfinite_f64(v)) return 0.0;
                rhs[r * nrhs + c] = v;
            }
        }
    }
    return min_piv;
}

/* Single-source post-butterfly bscale multiply in FP64 (avoids premature FP32 clamp before bilateral 2^E unscale!) */
SCAR_HD double scar_apply_bscale_f64(float x_unscaled, float bscale) {
    double xs = (double)scar_sanitize_f32(x_unscaled);
    double bs = (double)scar_sanitize_f32(bscale);
    return xs * bs;
}

SCAR_HD float scar_clamp_f64_to_f32(double v) {
    if (!(v == v)) return 0.0f;
    if (v >= (double)FLT_MAX)  return FLT_MAX;
    if (v <= -(double)FLT_MAX) return -FLT_MAX;
    return (float)v;
}

/* Single-source bilateral 2^E + FP16 unscale (C99 & CUDA __device__):
 * preserves -0.0f sign bit and handles full tot_e in [-1074, +1023] via 2-step exact 2^E powers. */
SCAR_HD float scar_unscale_bilateral_2e_f64(double eq_v, float rmq, int16_t re, float cmq, int16_t ce) {
    double m_prod = eq_v * (double)rmq * (double)cmq;
    if (!scar_isfinite_f64(m_prod)) return scar_clamp_f64_to_f32(m_prod);
    if (m_prod == 0.0) {
        return ((scar_f64_to_bits(m_prod) & 0x8000000000000000ULL) != 0ULL)
            ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS)
            : 0.0f;
    }
    int tot_e = (int)re + (int)ce;
    if (tot_e > 1023) {
        return (m_prod < 0.0) ? -FLT_MAX : FLT_MAX;
    }
    if (tot_e < -1074) {
        return (m_prod < 0.0) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
    }
    int e1 = tot_e / 2;
    int e2 = tot_e - e1;
    double val = (m_prod * scar_pow2_exact_f64(e1)) * scar_pow2_exact_f64(e2);
    return scar_clamp_f64_to_f32(val);
}

/*
 * Computes two-step Sterbenz-Dekker power-of-two scaling factors (s1, s2)
 * such that (x * s1) * s2 brings amax into [0.5, 2.0) with 0-ULP mantissa loss,
 * even when amax is subnormal (< 1.175e-38, where 2^{+149} exceeds 2^{127}
 * in a single float, hence split into s1 * s2) or near FLT_MAX (3.4e38).
 */
SCAR_HD void scar_pow2_scales_from_amax_2e(
    float amax,
    float* out_s1,
    float* out_s2,
    float* out_inv_s1,
    float* out_inv_s2,
    int* out_exp,
    int* out_is_zero
) {
    scar_core_pow2_scales_from_amax_2e(amax, out_s1, out_s2, out_inv_s1, out_inv_s2, out_exp, out_is_zero);
}

/* Unit-sphere projection of a D-dimensional row with 2^E dynamic range invariance */
SCAR_HD float scar_unit_row_2e_f32(const float* x, float* out_u, int d, float eps) {
    float amax = 0.0f;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int i = 0; i < d; ++i) {
        float v = scar_sanitize_f32(x[i]);
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_z);
    if (is_z) {
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int i = 0; i < d; ++i) out_u[i] = 0.0f;
        return 0.0f;
    }
    double sum_sq = 0.0;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int i = 0; i < d; ++i) {
        float xs = (scar_sanitize_f32(x[i]) * s1) * s2;
        sum_sq += (double)xs * (double)xs;
    }
    float nrm_s = (float)sqrt(sum_sq);
    if (nrm_s < eps) nrm_s = eps;
    float inv_nrm = 1.0f / nrm_s;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int i = 0; i < d; ++i) {
        float xs = (scar_sanitize_f32(x[i]) * s1) * s2;
        out_u[i] = xs * inv_nrm;
    }
    return scar_clamp_f64_to_f32((double)nrm_s * scar_pow2_clamped_f64(e_exp));
}

/* Exact pullback of unit_row_2e: du_dx = ((dy - <dy, u> u) / nrm_s) * 2^{e_g - e_x} */
SCAR_HD void scar_unit_row_bwd_2e_f32(
    const float* x_orig,
    const float* u_out,
    const float* dy,
    float* dx_out,
    int d,
    float eps
) {
    float amax = 0.0f;
    float gmax = 0.0f;
    for (int i = 0; i < d; ++i) {
        float av = fabsf(scar_sanitize_f32(x_orig[i]));
        float gv = fabsf(scar_sanitize_f32(dy[i]));
        if (av > amax) amax = av;
        if (gv > gmax) gmax = gv;
    }
    float s1, s2, inv_s1, inv_s2;
    int e_x, iz_x;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_x, &iz_x);
    if (iz_x || gmax == 0.0f) {
        for (int i = 0; i < d; ++i) dx_out[i] = 0.0f;
        return;
    }
    float gs1, gs2, ginv1, ginv2;
    int e_g, iz_g;
    scar_pow2_scales_from_amax_2e(gmax, &gs1, &gs2, &ginv1, &ginv2, &e_g, &iz_g);
    double sum_sq = 0.0;
    double dot_gu = 0.0;
    for (int i = 0; i < d; ++i) {
        float xs = (scar_sanitize_f32(x_orig[i]) * s1) * s2;
        float gs = (scar_sanitize_f32(dy[i]) * gs1) * gs2;
        float ui = scar_sanitize_f32(u_out[i]);
        sum_sq += (double)xs * (double)xs;
        dot_gu += (double)gs * (double)ui;
    }
    float nrm_s = (float)sqrt(sum_sq);
    if (nrm_s < eps) nrm_s = eps;
    double inv_nrm = 1.0 / (double)nrm_s;
    double scale_tot = scar_pow2_clamped_f64(e_g - e_x);
    for (int i = 0; i < d; ++i) {
        float gs = (scar_sanitize_f32(dy[i]) * gs1) * gs2;
        float ui = scar_sanitize_f32(u_out[i]);
        double g_tan_s = ((double)gs - dot_gu * (double)ui) * inv_nrm;
        dx_out[i] = scar_clamp_f64_to_f32(g_tan_s * scale_tot);
    }
}

/* ============================================================================
 * 2. Zero-Gaussian Deterministic Hashing, Rademacher Signs & Noble-8 QMC Dither
 * ============================================================================ */

SCAR_HD uint64_t scar_splitmix64(uint64_t x) {
    return scar_core_splitmix64(x);
}

SCAR_HD float scar_rademacher_sign(uint64_t seed, int idx) {
    return scar_core_rademacher_sign(seed, (uint32_t)idx);
}

/* Deterministic 8D Kronecker Quasi-Monte-Carlo irrational dither in (-0.5, +0.5) (53-bit FP64 precision). */
SCAR_HD float scar_noble8_kronecker_dither(uint64_t step, int row, int col) {
    uint64_t frac64 = scar_core_noble8_kronecker_frac64(step, row, col);
    double frac = ((double)(frac64 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    float d = (float)(frac - 0.5);
    return fminf(fmaxf(d, -0.49999994f), 0.49999994f);
}

/* Post-Transformer deterministic Noble-8 QMC 128-bit CDF inverse selection over sparse Tsallis-1.5 support.
 * Zero greedy argmax, zero PRNG, zero Gaussian; returns v in [v_lo, V) (or 0u when support is empty). */
SCAR_HD uint32_t scar_tsallis15_select_qmc_u32(
    const float* probs,
    uint32_t v_lo,
    uint32_t V,
    float u_qmc
) {
    if (probs == NULL || V <= v_lo) return 0u;
    float u = scar_core_clamp_qmc_u01_f32(u_qmc);
    double cdf = 0.0;
    uint32_t last_nz = v_lo;
    int have_nz = 0;
    for (uint32_t v = v_lo; v < V; ++v) {
        float raw_pv = probs[v];
        float pv = (scar_isfinite_f32(raw_pv) && raw_pv > 0.0f) ? raw_pv : 0.0f;
        if (pv > 0.0f) {
            cdf += (double)pv;
            last_nz = v;
            have_nz = 1;
            if (cdf >= (double)u) {
                return v;
            }
        }
    }
    return have_nz ? last_nz : v_lo;
}

/* ============================================================================
 * 3. C^1 Spherical Cap Resonance, Rational C^1 Ternary (Zero-STE), Zero-Preserving Sat
 * ============================================================================ */

/* Smooth C^1 spherical horizon cap: 0.0 exact for cos_sim <= kappa or NaN/Inf inputs */
SCAR_HD float scar_c1_cap_resonance(float cos_sim, float kappa) {
    return scar_core_c1_cap_resonance(cos_sim, kappa);
}

SCAR_HD float scar_c1_cap_resonance_deriv(float cos_sim, float kappa) {
    return scar_core_c1_cap_resonance_deriv(cos_sim, kappa);
}

/* Non-colliding vocab token -> uint8 action mapping: reserves 0x00 strictly for v == 0 / vacuum abstention */
SCAR_HD uint8_t scar_vocab_token_to_nonvac_byte(uint32_t v) {
    return scar_core_vocab_token_to_nonvac_byte(v);
}

/* Canonical single-source unified E8 + 2-bit ternary scar activation and packing helpers */
SCAR_HD int scar_op_is_active(float tau_base, uint32_t rank_scar, float gamma_scar) {
    return scar_core_op_is_active(tau_base, rank_scar, gamma_scar);
}

SCAR_HD uint32_t scar_ternary_row_bytes(uint32_t logical_cols) {
    return scar_core_ternary_row_bytes(logical_cols);
}

SCAR_HD uint8_t scar_ternary_tail_mask(uint32_t logical_cols) {
    return scar_core_ternary_tail_mask(logical_cols);
}

SCAR_HD int scar_ternary_byte_has_invalid_11(uint8_t b) {
    return scar_core_ternary_byte_has_invalid_11(b);
}

SCAR_HD int scar_is_delimiter_byte(uint8_t b) {
    return scar_core_is_delimiter_byte(b);
}

/* Epistemic top-8 spherical-cap margin m_8 = max(0, c_(1) - mean_{j=1..min(8,V)} c_(j))
 * over raw pre-penalty, unscaled scores comb_scores[0..V-1] (optionally returning descending top8[0..k_cap-1]). */
SCAR_HD float scar_top8_cap_margin_ex_f32(
    const float* comb_scores, uint32_t V, float out_top8_opt[SCAR_CAP_MARGIN_TOP_K]
) {
    if (comb_scores == NULL || V <= 1u) {
        if (out_top8_opt != NULL) {
            out_top8_opt[0] = (comb_scores != NULL && V == 1u) ? scar_sanitize_f32(comb_scores[0]) : -FLT_MAX;
            for (uint32_t j = 1u; j < SCAR_CAP_MARGIN_TOP_K; ++j) out_top8_opt[j] = -FLT_MAX;
        }
        return 0.0f;
    }
    uint32_t k_cap = (V < SCAR_CAP_MARGIN_TOP_K) ? V : SCAR_CAP_MARGIN_TOP_K;
    float top8[SCAR_CAP_MARGIN_TOP_K];
    for (uint32_t j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) {
        top8[j] = -FLT_MAX;
    }
    for (uint32_t v = 0u; v < V; ++v) {
        float cv = scar_sanitize_f32(comb_scores[v]);
        if (cv > top8[k_cap - 1u]) {
            uint32_t pos = k_cap - 1u;
            while (pos > 0u && cv > top8[pos - 1u]) {
                top8[pos] = top8[pos - 1u];
                --pos;
            }
            top8[pos] = cv;
        }
    }
    if (out_top8_opt != NULL) {
        for (uint32_t j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) out_top8_opt[j] = top8[j];
    }
    double sum_k = 0.0;
    for (uint32_t j = 0u; j < k_cap; ++j) {
        sum_k += (double)top8[j];
    }
    double m8 = (double)top8[0] - (sum_k / (double)k_cap);
    return (m8 > 0.0) ? scar_clamp_f64_to_f32(m8) : 0.0f;
}

SCAR_HD float scar_top8_cap_margin_f32(const float* comb_scores, uint32_t V) {
    return scar_top8_cap_margin_ex_f32(comb_scores, V, NULL);
}

/* Epistemic spherical-cap adaptive readout temperature:
 *   adapt = clamp(cap_gain, 0, 4) / (1 + 6 * margin_8)
 *   T_eff = h_temp / (1 + adapt)
 * Also outputs inv_1pa = 1/(1 + adapt) and exact analytical d(T_eff)/d(cap_gain). */
SCAR_HD double scar_adaptive_cap_temp_f64(
    float h_temp,
    float cap_gain_raw,
    float margin_8,
    double* out_inv_1pa,
    double* out_dteff_dcg
) {
    float ht = scar_sanitize_f32(h_temp);
    float raw_cg = scar_sanitize_f32(cap_gain_raw);
    float cg = fminf(fmaxf(raw_cg, 0.0f), SCAR_CAP_GAIN_MAX_F32);
    float m8 = fmaxf(scar_sanitize_f32(margin_8), 0.0f);
    double denom_m = 1.0 + (double)SCAR_CAP_MARGIN_SLOPE_F32 * (double)m8;
    double adapt = (double)cg / denom_m;
    double inv_1pa = 1.0 / (1.0 + adapt);
    double t_eff = (double)ht * inv_1pa;
    if (out_inv_1pa != NULL) {
        *out_inv_1pa = inv_1pa;
    }
    if (out_dteff_dcg != NULL) {
        *out_dteff_dcg = (raw_cg >= 0.0f && raw_cg <= SCAR_CAP_GAIN_MAX_F32)
            ? (-(double)ht * inv_1pa * inv_1pa / denom_m)
            : 0.0;
    }
    return t_eff;
}

/* Exact analytical d(T_eff)/d(m_8) = (6 * h_temp * adapt * inv_1pa^2) / (1 + 6 * m_8)
 * (independent of d(T_eff)/d(cap_gain), so it remains exact even when raw_cg > 4.0f). */
SCAR_HD double scar_adaptive_cap_temp_dteff_dm8_f64(
    float h_temp,
    float cap_gain_raw,
    float margin_8
) {
    float ht = scar_sanitize_f32(h_temp);
    float raw_cg = scar_sanitize_f32(cap_gain_raw);
    float cg = fminf(fmaxf(raw_cg, 0.0f), SCAR_CAP_GAIN_MAX_F32);
    float m8 = scar_sanitize_f32(margin_8);
    if (!(cg > 0.0f) || !(m8 > 0.0f)) return 0.0;
    double denom_m = 1.0 + (double)SCAR_CAP_MARGIN_SLOPE_F32 * (double)m8;
    double adapt = (double)cg / denom_m;
    double inv_1pa = 1.0 / (1.0 + adapt);
    return ((double)SCAR_CAP_MARGIN_SLOPE_F32 * (double)ht * adapt * inv_1pa * inv_1pa) / denom_m;
}

/* Symmetric Clarke subgradient element d(m_8)/d(c_v) guaranteeing sum_v d(m_8)/d(c_v) == 0.0
 * even under arbitrary top-1 or k-th boundary ties. */
SCAR_HD double scar_top8_clarke_m8_elem_f64(
    double cv,
    double c1,
    double ck,
    uint32_t k_cap,
    uint32_t n1,
    uint32_t n_gt,
    uint32_t n_eq
) {
    if (k_cap <= 1u || !(c1 > ck) || n1 == 0u || n_eq == 0u || n_gt >= k_cap) return 0.0;
    double dm = 0.0;
    if (cv == c1) {
        dm += 1.0 / (double)n1;
    }
    if (cv > ck) {
        dm -= 1.0 / (double)k_cap;
    } else if (cv == ck) {
        dm -= (double)(k_cap - n_gt) / ((double)k_cap * (double)n_eq);
    }
    return dm;
}

typedef struct ScarSpan64 {
    uint64_t lo;
    uint64_t hi;
} ScarSpan64;

/* Worst-case O(N log N) in-place heapsort + pairwise disjointness verifier for container byte ranges.
 * Returns 1 if all non-empty [lo, hi) intervals satisfy lo <= hi and are pairwise disjoint, 0 otherwise. */
static inline int scar_spans64_verify_disjoint(ScarSpan64* spans, size_t count) {
    if (count == 0u) return 1;
    if (spans == NULL) return 0;
    size_t n = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (spans[i].hi < spans[i].lo) return 0;
        if (spans[i].hi > spans[i].lo) {
            spans[n++] = spans[i];
        }
    }
    if (n <= 1u) return 1;
    for (size_t start = n / 2u; start > 0u; --start) {
        size_t root = start - 1u;
        for (;;) {
            size_t child = 2u * root + 1u;
            if (child >= n) break;
            if (child + 1u < n &&
                (spans[child].lo < spans[child + 1u].lo ||
                 (spans[child].lo == spans[child + 1u].lo && spans[child].hi < spans[child + 1u].hi))) {
                ++child;
            }
            if (spans[root].lo < spans[child].lo ||
                (spans[root].lo == spans[child].lo && spans[root].hi < spans[child].hi)) {
                ScarSpan64 tmp = spans[root];
                spans[root] = spans[child];
                spans[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        ScarSpan64 tmp = spans[0];
        spans[0] = spans[end];
        spans[end] = tmp;
        size_t root = 0u;
        for (;;) {
            size_t child = 2u * root + 1u;
            if (child >= end) break;
            if (child + 1u < end &&
                (spans[child].lo < spans[child + 1u].lo ||
                 (spans[child].lo == spans[child + 1u].lo && spans[child].hi < spans[child + 1u].hi))) {
                ++child;
            }
            if (spans[root].lo < spans[child].lo ||
                (spans[root].lo == spans[child].lo && spans[root].hi < spans[child].hi)) {
                ScarSpan64 sw = spans[root];
                spans[root] = spans[child];
                spans[child] = sw;
                root = child;
            } else {
                break;
            }
        }
    }
    for (size_t i = 0u; i + 1u < n; ++i) {
        if (spans[i].hi > spans[i + 1u].lo) return 0;
    }
    return 1;
}

/* FP64-accumulated zero-preserving saturation v / sqrt(1 + ||v||^2) immune to >1e19f float overflow */
SCAR_HD float scar_zero_preserving_sat_vec_f32(const float* v_raw, float* v_out, uint32_t dim) {
    double vn2 = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) {
        float vr = scar_sanitize_f32(v_raw[d]);
        if (v_out != NULL) v_out[d] = vr;
        vn2 += (double)vr * (double)vr;
    }
    double inv_sat = scar_sat_scale_from_n2_f64(vn2);
    if (v_out != NULL) {
        for (uint32_t d = 0u; d < dim; ++d) {
            v_out[d] = (float)((double)v_out[d] * inv_sat);
        }
    }
    return (float)inv_sat;
}

/* FP64-accumulated zero-preserving saturation pullback: dx = inv_sat * (dv - <dv, v_sat> * v_sat)
 * Immune to >1e19f v_raw AND +-FLT_MAX dv (eliminates +Inf * 0.0f = NaN on zero coordinates!). */
SCAR_HD void scar_zero_preserving_sat_bwd_f32(
    const float* v_raw_or_null,
    double inv_sat_in,
    const float* v_sat_vec,
    const float* dv,
    float* dx,
    uint32_t dim
) {
    double inv_sat = inv_sat_in;
    if (v_raw_or_null != NULL) {
        double vn2 = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            float vr = scar_sanitize_f32(v_raw_or_null[d]);
            vn2 += (double)vr * (double)vr;
        }
        inv_sat = scar_sat_scale_from_n2_f64(vn2);
    }
    double dot_gv = 0.0;
    for (uint32_t d = 0u; d < dim; ++d) {
        dot_gv += (double)scar_sanitize_f32(dv[d]) * (double)scar_sanitize_f32(v_sat_vec[d]);
    }
    for (uint32_t d = 0u; d < dim; ++d) {
        double g_d = inv_sat * ((double)scar_sanitize_f32(dv[d]) - dot_gv * (double)scar_sanitize_f32(v_sat_vec[d]));
        dx[d] = scar_clamp_f64_to_f32(g_d);
    }
}

/* Pure ternary quantization {-1, 0, +1} at threshold 0.68 * rms */
SCAR_HD int8_t scar_quantize_ternary_elem(float w, float thresh) {
    if (w > thresh) return 1;
    if (w < -thresh) return -1;
    return 0;
}

/* Overflow-free algebraic sigmoid 0.5 * (1 + x / sqrt(1 + x^2)) in [0, 1] across +-FLT_MAX */
SCAR_HD float scar_algebraic_sigmoid_f32(float x) {
    return scar_core_algebraic_sigmoid_f32(x);
}

/* Exact Rational C^1 Ternary antiderivative psi(z) = z * |z|^2 / (tau^2 + |z|^3) in (-1, +1),
 * evaluated in IEEE-754 double so finite float32 inputs up to +-FLT_MAX and down to subnormals
 * never overflow or underflow (2^{-447} >> DBL_MIN, 2^{384} << DBL_MAX). */
SCAR_HD float scar_rational_c1_ternary_psi(float z, float tau) {
    if (!scar_isfinite_f32(z) || !scar_isfinite_f32(tau)) return 0.0f;
    double zd = (double)z;
    double az = fabs(zd);
    double at = fabs((double)tau);
    double z3 = az * az * az;
    double denom = at * at + z3;
    if (denom <= 0.0) return 0.0f;
    return (float)((zd * az * az) / denom);
}

/* Exact Rational C^1 Ternary derivative psi'(z) = 3 * tau^2 * z^2 / (tau^2 + |z|^3)^2 (Zero-STE!),
 * evaluated in IEEE-754 double so all finite float32 inputs down to subnormals (2^-149) and up to
 * +-FLT_MAX avoid underflow/overflow cliffs (psi'(tau, tau) -> 3.0 as tau -> 0+). */
SCAR_HD float scar_rational_c1_ternary_psi_prime(float z, float tau) {
    if (!scar_isfinite_f32(z) || !scar_isfinite_f32(tau)) return 0.0f;
    double az = fabs((double)z);
    double at = fabs((double)tau);
    if (!(az > 0.0) || !(at > 0.0)) return 0.0f;
    double tau2  = at * at;
    double z2    = az * az;
    double z3    = z2 * az;
    double denom = tau2 + z3;
    double val   = (3.0 * tau2 * z2) / (denom * denom);
    return scar_clamp_f64_to_f32(val);
}

/* Hardened strictly-positive C^5 ternary derivative for discrete 2-bit update paths (d_latent_row == NULL):
 *   psi'_hard(z) = lambda * tau1^2 / (tau1^2 + z^2)^(3/2) + (1 - lambda) * psi'_tau(z)
 * Eliminates the z = 0 zero-gradient trap (+0.0714 > 0) and sparse tail collapse with zero sign inversions,
 * while leaving exact scar_rational_c1_ternary_psi / _prime untouched for continuous latent FD paths. */
SCAR_HD float scar_rational_c1_ternary_psi_prime_hardened(float z, float tau, float floor_val) {
    float fl = (scar_isfinite_f32(floor_val) && floor_val > 0.0f) ? floor_val : 0.0f;
    if (!scar_isfinite_f32(z) || !scar_isfinite_f32(tau)) return fl;
    double az = fabs((double)z);
    double tau1_2 = SCAR_C1_PSI_HARD_TAU1_F64 * SCAR_C1_PSI_HARD_TAU1_F64;
    double s_rad = tau1_2 + az * az;
    double d_alg = (s_rad > 0.0) ? (tau1_2 / (s_rad * sqrt(s_rad))) : 0.0;
    double d_c5  = (double)scar_rational_c1_ternary_psi_prime(z, tau);
    double val   = SCAR_C1_PSI_HARD_LAMBDA_F64 * d_alg + (1.0 - SCAR_C1_PSI_HARD_LAMBDA_F64) * d_c5;
    float out    = scar_clamp_f64_to_f32(val);
    return (out < fl) ? fl : out;
}

/* ============================================================================
 * 4. Canonical Gosset E_8 LUT [256][8] Builder & O(8) Conway-Sloane Encoder
 *    Index 0: Vacuum (0,0,0,0,0,0,0,0)
 *    Indices 1..112: D_8 roots (two +-2, six 0; ||u||^2 = 8)
 *    Indices 113..240: D_8 + 1/2 even-minus spinors ((+-1)^8; ||u||^2 = 8)
 *    Indices 241..255: H_8 outer shell (h8[0] + 7 antipodal pairs +-h8[1..7], ||u||^2 = 18)
 * ============================================================================ */

SCAR_HD void scar_build_canonical_e8_lut256(float lut[256][8]) {
    memset(lut, 0, sizeof(float) * 256 * 8);
    int idx = 1;
    /* 1..112: D_8 roots (C(8,2)*4 = 28*4 = 112) */
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            const float signs[4][2] = {{2.0f, 2.0f}, {2.0f, -2.0f}, {-2.0f, 2.0f}, {-2.0f, -2.0f}};
            for (int s = 0; s < 4; ++s) {
                lut[idx][i] = signs[s][0];
                lut[idx][j] = signs[s][1];
                ++idx;
            }
        }
    }
    /* 113..240: Even-parity spinors (+-1)^8 */
    for (int mask = 0; mask < 256; ++mask) {
        int pop = 0;
        for (int b = 0; b < 8; ++b) pop += (mask >> b) & 1;
        if ((pop & 1) == 0) {
            for (int b = 0; b < 8; ++b) {
                lut[idx][b] = ((mask >> b) & 1) ? -1.0f : 1.0f;
            }
            ++idx;
        }
    }
    /* 241..255: Sylvester Hadamard H_8 outer shell scaled to ||u||^2 = 18 (elem +-1.5f) */
    float h8[8][8];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            int and_rc = r & c;
            int pop = ((and_rc & 1) + ((and_rc >> 1) & 1) + ((and_rc >> 2) & 1)) & 1;
            h8[r][c] = pop ? -1.5f : 1.5f;
        }
    }
    for (int c = 0; c < 8; ++c) lut[idx][c] = h8[0][c];
    ++idx;
    for (int r = 1; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) lut[idx][c] = h8[r][c];
        ++idx;
        for (int c = 0; c < 8; ++c) lut[idx][c] = -h8[r][c];
        ++idx;
    }
}

SCAR_HD uint8_t scar_encode_e8_vec8(const float x[8], const float lut[256][8]) {
    double xs[8];
    for (int k = 0; k < 8; ++k) {
        xs[k] = (double)scar_sanitize_f32(x[k]);
    }
    /* Minimize ||x - u_c||_2^2 = ||x||_2^2 - 2*(<x, u_c> - 0.5*||u_c||_2^2) without ||x||_2^2 overflow/absorption */
    double best_score   = 0.0; /* c = 0 (Vacuum 0x00): dot = 0, half_n2 = 0 */
    double best_half_n2 = 0.0;
    uint8_t best_code   = 0u;
    for (int c = 1; c < 256; ++c) {
        double dot = 0.0;
        double n2  = 0.0;
        for (int k = 0; k < 8; ++k) {
            double u = (double)lut[c][k];
            dot += xs[k] * u;
            n2  += u * u;
        }
        double half_n2 = 0.5 * n2;
        double score   = dot - half_n2;
        if (score > best_score || (score == best_score && half_n2 < best_half_n2)) {
            best_score   = score;
            best_half_n2 = half_n2;
            best_code    = (uint8_t)c;
        }
    }
    return best_code;
}

/* In-place 64-element Sylvester-Walsh-Hadamard transform (unnormalized: H_64 * x, H_64^2 = 64 I) */
SCAR_HD void scar_fwht64_inplace(float v[64]) {
    for (int len = 1; len < 64; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

/* Single-source Safeguarded Quadratic Active-Set FP64 solver for max-shifted Tsallis-1.5 tau = (lambda* - zmax).
 * Uses Welford centered variance strictly over active elements (zi > tau) with exact -2.0 cutoff,
 * analytic KKT optimality certificate (max_inact <= tau_q <= min_act), and anti-stall bracket bisection fallback. */
SCAR_HD double scar_tsallis15_solve_tau_shift_f64(const float* scores, uint32_t V, double zmax) {
    if (scores == NULL || V <= 1u) {
        return SCAR_TSALLIS15_LO_F64;
    }
    double lo = SCAR_TSALLIS15_LO_F64;
    double hi = -2.0 / sqrt((double)V);
    double tau = 0.5 * (lo + hi);
    int non_halving = 0;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_EVAL; ++it) {
        uint32_t k = 0u;
        double mu = 0.0;
        double m2 = 0.0;
        double s2 = 0.0;
        double min_act = 1.0;
        double max_inact = SCAR_TSALLIS15_LO_F64;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (uint32_t i = 0u; i < V; ++i) {
            double zi = (double)scar_sanitize_f32(scores[i]) - zmax;
            if (zi > SCAR_TSALLIS15_LO_F64) {
                if (zi > tau) {
                    ++k;
                    double delta = zi - mu;
                    mu += delta / (double)k;
                    m2 += delta * (zi - mu);
                    double diff = zi - tau;
                    s2 += diff * diff;
                    if (zi < min_act) min_act = zi;
                } else if (zi > max_inact) {
                    max_inact = zi;
                }
            }
        }
        double old_w = hi - lo;
        if (s2 > 4.0) lo = tau;
        else          hi = tau;
        double new_w = hi - lo;

        double tau_q = 0.0;
        if (k > 0u && m2 < 4.0) {
            tau_q = mu - sqrt((4.0 - m2) / (double)k);
            /* Exact KKT active-set certificate: S(tau_q) == S(tau) => analytic 0-1 ULP root! */
            if (scar_isfinite_f64(tau_q) && tau_q < 0.0 && max_inact <= tau_q && tau_q <= min_act) {
                return tau_q;
            }
        }
        double mid = 0.5 * (lo + hi);
        if (new_w <= 1.0e-15 || mid <= lo || mid >= hi) {
            return mid;
        }
        if (new_w > 0.5 * old_w) ++non_halving;
        else                     non_halving = 0;
        double pad = 0.05 * new_w;
        if (non_halving < 2 && tau_q >= lo + pad && tau_q <= hi - pad) {
            tau = tau_q;
        } else {
            tau = mid;
            non_halving = 0;
        }
    }
    return 0.5 * (lo + hi);
}

/* Exact Tsallis-1.5 (Entmax-1.5) spherical cap projection for arbitrary V (Zero-Softmax!)
 * Uses max-shifted tau = (lambda* - zmax) in [-2.0, -2.0/sqrt(V)] so even tied +-FLT_MAX / 1e20f
 * inputs never suffer IEEE-754 float/double absorption and always satisfy sum(probs) == 1.0f! */
SCAR_HD int scar_tsallis15_probs_f32(const float* scores, float* probs, float* out_lambda, int V) {
    if (scores == NULL || probs == NULL || V <= 0) {
        if (out_lambda) *out_lambda = 0.0f;
        return 0;
    }
    if (V == 1) {
        double z0 = (double)scar_sanitize_f32(scores[0]);
        probs[0] = 1.0f;
        if (out_lambda) *out_lambda = scar_clamp_f64_to_f32(z0 + SCAR_TSALLIS15_LO_F64);
        return 1;
    }
    double zmax = -1e300;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int i = 0; i < V; ++i) {
        double z = (double)scar_sanitize_f32(scores[i]);
        if (z > zmax) zmax = z;
    }
    /* Shift z_i' = z_i - zmax <= 0. Solve sum_i [0.5 * (z_i' - tau)]_+^2 = 1 for tau in [-2.0, -2.0/sqrt(V)] */
    double tau = scar_tsallis15_solve_tau_shift_f64(scores, (uint32_t)V, zmax);
    if (out_lambda) {
        double lam_d = zmax + tau;
        *out_lambda = scar_clamp_f64_to_f32(lam_d);
    }
    int active_cnt = 0;
    double p_sum = 0.0;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int i = 0; i < V; ++i) {
        double zi = (double)scar_sanitize_f32(scores[i]) - zmax;
        double d = 0.5 * (zi - tau);
        if (d > 0.0) {
            double p = d * d;
            probs[i] = (float)p;
            p_sum += p;
            ++active_cnt;
        } else {
            probs[i] = 0.0f;
        }
    }
    if (p_sum > SCAR_TSALLIS15_PSUM_EPS_F64) {
        double inv_s = 1.0 / p_sum;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int i = 0; i < V; ++i) {
            probs[i] = (float)((double)probs[i] * inv_s);
        }
    } else {
        /* Guaranteed fallback if all scores were identical extreme ties at boundary */
        int n_tie = 0;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int i = 0; i < V; ++i) {
            if ((double)scar_sanitize_f32(scores[i]) == zmax) ++n_tie;
        }
        float u = 1.0f / (float)((n_tie > 0) ? n_tie : V);
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int i = 0; i < V; ++i) {
            probs[i] = ((n_tie == 0) || ((double)scar_sanitize_f32(scores[i]) == zmax)) ? u : 0.0f;
        }
        active_cnt = (n_tie > 0) ? n_tie : V;
    }
    return active_cnt;
}

/* Exact Canonical Tsallis-1.5 Fenchel-Young Loss (AGENTS.md §4.3, Zero-Softmax!):
 *   L_FY(z, y) = lambda* + (2/3) * sum_i p_i^{3/2} - z_y + 4/3
 *              = (lambda* - zmax) + (2/3) * sum_i p_i^{3/2} - (z_y - zmax) + 4/3 >= 0.
 * Shift-invariant & IEEE-754 extreme safe (delegates to scar_tsallis15_solve_tau_shift_f64).
 * Exact identities: one-hot p = e_y => 0.0; uniform V = 256 => 1.2500. */
SCAR_HD double scar_tsallis15_fenchel_young_loss_f64(
    const float* scores,
    uint32_t V,
    uint32_t target_y,
    float* out_probs_opt,
    uint32_t* out_support_cnt_opt
) {
    if (scores == NULL || V == 0u || target_y >= V) {
        if (out_probs_opt != NULL && V > 0u && V <= 65535u) {
            for (uint32_t i = 0u; i < V; ++i) out_probs_opt[i] = 0.0f;
        }
        if (out_support_cnt_opt != NULL) *out_support_cnt_opt = 0u;
        return 0.0;
    }
    if (V == 1u) {
        if (out_probs_opt != NULL) out_probs_opt[0] = 1.0f;
        if (out_support_cnt_opt != NULL) *out_support_cnt_opt = 1u;
        return 0.0;
    }
    double zmax = -1e300;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (uint32_t i = 0u; i < V; ++i) {
        double z = (double)scar_sanitize_f32(scores[i]);
        if (z > zmax) zmax = z;
    }
    double tau = scar_tsallis15_solve_tau_shift_f64(scores, V, zmax);
    double sum_u2 = 0.0;
    double sum_u3 = 0.0;
    uint32_t sup_cnt = 0u;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (uint32_t i = 0u; i < V; ++i) {
        double zi = (double)scar_sanitize_f32(scores[i]) - zmax;
        double u = 0.5 * (zi - tau);
        if (u > 0.0) {
            double u2 = u * u;
            sum_u2 += u2;
            sum_u3 += u2 * u;
            ++sup_cnt;
            if (out_probs_opt != NULL) out_probs_opt[i] = (float)u2;
        } else if (out_probs_opt != NULL) {
            out_probs_opt[i] = 0.0f;
        }
    }
    double sum_p15 = 0.0;
    if (sum_u2 > SCAR_TSALLIS15_PSUM_EPS_F64) {
        double inv_s2 = 1.0 / sum_u2;
        sum_p15 = sum_u3 / (sum_u2 * sqrt(sum_u2));
        if (out_probs_opt != NULL) {
#ifdef __CUDA_ARCH__
            #pragma unroll 1
#endif
            for (uint32_t i = 0u; i < V; ++i) {
                out_probs_opt[i] = (float)((double)out_probs_opt[i] * inv_s2);
            }
        }
    } else {
        uint32_t raw_tie = 0u;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (uint32_t i = 0u; i < V; ++i) {
            if ((double)scar_sanitize_f32(scores[i]) == zmax) ++raw_tie;
        }
        uint32_t eff_tie = (raw_tie > 0u) ? raw_tie : V;
        float u_tie = (float)(1.0 / (double)eff_tie);
        if (out_probs_opt != NULL) {
#ifdef __CUDA_ARCH__
            #pragma unroll 1
#endif
            for (uint32_t i = 0u; i < V; ++i) {
                out_probs_opt[i] = ((raw_tie == 0u) || ((double)scar_sanitize_f32(scores[i]) == zmax)) ? u_tie : 0.0f;
            }
        }
        double inv_sq = 1.0 / sqrt((double)eff_tie);
        tau = -2.0 * inv_sq;
        sum_p15 = inv_sq;
        sup_cnt = eff_tie;
    }
    if (out_support_cnt_opt != NULL) *out_support_cnt_opt = sup_cnt;
    double z_y_shift = (double)scar_sanitize_f32(scores[target_y]) - zmax;
    double loss_fy = tau + (2.0 / 3.0) * sum_p15 - z_y_shift + (4.0 / 3.0);
    return (loss_fy > 0.0) ? loss_fy : 0.0;
}

/* ============================================================================
 * 5. Shared GoldenSlice Execution Caps & O(log N) GF(2) CRC32 Shift Helpers
 * ============================================================================ */

uint32_t scar_crc32_compute(const void* data, size_t len, uint32_t seed);

/* Single-source canonical execution-threshold bounds shared across SCARFDv9, CUDA engine & CLIs */
#define SCAR_EXEC_F2_THETA_MAX_F32      1.0f
#define SCAR_EXEC_F2_PATCH_BYTES_MIN    1u
#define SCAR_EXEC_F2_PATCH_BYTES_MAX    64u
#define SCAR_EXEC_GATE_THETA_MAX_F32    2.0f
#define SCAR_EXEC_VACUUM_KAPPA_ABS_F32  2.0f

SCAR_HD uint32_t scar_pack_golden_exec_caps(uint32_t f2_max_patch_bytes, uint32_t wy_chunk_size) {
    uint32_t f2p = (f2_max_patch_bytes > 0xFFFFu) ? 0xFFFFu : f2_max_patch_bytes;
    uint32_t wyc = (wy_chunk_size > 0xFFFFu) ? 0xFFFFu : wy_chunk_size;
    return (f2p << 16) | wyc;
}

SCAR_HD void scar_unpack_golden_exec_caps(
    uint32_t desc_rank,
    float tau_base,
    float gamma_scar,
    uint32_t* io_f2_max_patch_bytes,
    uint32_t* io_wy_chunk_size,
    float* io_s1_g0_theta,
    float* io_s2_surprise_theta
) {
    if (desc_rank != 0u) {
        uint32_t f2p = (desc_rank >> 16) & 0xFFFFu;
        uint32_t wyc = desc_rank & 0xFFFFu;
        if (f2p > 0u && io_f2_max_patch_bytes) *io_f2_max_patch_bytes = f2p;
        if (wyc > 0u && io_wy_chunk_size)      *io_wy_chunk_size      = wyc;
        if (scar_isfinite_f32(tau_base) && tau_base >= 0.0f && tau_base <= SCAR_EXEC_GATE_THETA_MAX_F32 && io_s1_g0_theta) {
            *io_s1_g0_theta = tau_base;
        }
        if (scar_isfinite_f32(gamma_scar) && gamma_scar >= 0.0f && gamma_scar <= SCAR_EXEC_GATE_THETA_MAX_F32 && io_s2_surprise_theta) {
            *io_s2_surprise_theta = gamma_scar;
        }
    } else if (scar_isfinite_f32(gamma_scar) && gamma_scar > 0.0f && gamma_scar <= SCAR_EXEC_GATE_THETA_MAX_F32 &&
               scar_isfinite_f32(tau_base) && tau_base >= 0.0f && tau_base <= SCAR_EXEC_GATE_THETA_MAX_F32) {
        if (io_s1_g0_theta)       *io_s1_g0_theta       = tau_base;
        if (io_s2_surprise_theta) *io_s2_surprise_theta = gamma_scar;
    }
}

SCAR_HD uint32_t scar_gf2_mat_times(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0u;
    int idx = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[idx];
        vec >>= 1;
        ++idx;
    }
    return sum;
}

SCAR_HD uint32_t scar_crc32_shift_zeros(uint32_t c_homog, size_t n_zero_bytes) {
    if (c_homog == 0u || n_zero_bytes == 0u) return c_homog;
    uint32_t even[32], odd[32];
    /* 1-bit zero step operator for IEEE 802.3 reflected poly 0xEDB88320 */
    odd[0] = 0xEDB88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    /* Square 3 times: 1 bit -> 2 -> 4 -> 8 bits (1 zero byte) */
    for (int n = 0; n < 32; ++n) even[n] = scar_gf2_mat_times(odd, odd[n]);
    for (int n = 0; n < 32; ++n) odd[n]  = scar_gf2_mat_times(even, even[n]);
    for (int n = 0; n < 32; ++n) even[n] = scar_gf2_mat_times(odd, odd[n]);
    for (int n = 0; n < 32; ++n) odd[n]  = even[n];
    while (n_zero_bytes != 0u) {
        if (n_zero_bytes & 1u) {
            c_homog = scar_gf2_mat_times(odd, c_homog);
        }
        n_zero_bytes >>= 1;
        if (n_zero_bytes == 0u) break;
        for (int n = 0; n < 32; ++n) even[n] = scar_gf2_mat_times(odd, odd[n]);
        for (int n = 0; n < 32; ++n) odd[n]  = even[n];
    }
    return c_homog;
}

/* Host-side homogeneous CRC32 of (old_p ^ new_p) shifted through trailing_zeros bytes */
static inline uint32_t scar_crc32_delta_region(
    const uint8_t* old_p,
    const uint8_t* new_p,
    size_t len,
    size_t trailing_zeros
) {
    if (len == 0u) return 0u;
    uint32_t h_old = (old_p != NULL) ? (~scar_crc32_compute(old_p, len, 0xFFFFFFFFu)) : 0u;
    uint32_t h_new = (new_p != NULL) ? (~scar_crc32_compute(new_p, len, 0xFFFFFFFFu)) : 0u;
    return scar_crc32_shift_zeros(h_old ^ h_new, trailing_zeros);
}

/* ============================================================================
 * 10. Wave 6A (V2.3): Exact Single-Source PointScarFlow 3D Polar Step & Harmonic
 *     Embed64 Analytical Pullbacks (SCAR_HD: shared identically by C99 & CUDA!)
 * ============================================================================ */

SCAR_HD void scar_p3d_polar_ot_e8_step_bwd_f32(
    const float pt_in[3],
    const float vf64[64],
    const float p_dirs3[48],
    const float w_cap[16],
    const float target_centroid[3],
    float dt,
    const float g_pt_out[3],
    float g_pt_in_out[3],
    float g_vf64_out[64],
    float g_wcap_accum[16],
    float g_cen3_accum[3]
) {
    double ptx = (double)scar_sanitize_f32(pt_in[0]);
    double pty = (double)scar_sanitize_f32(pt_in[1]);
    double ptz = (double)scar_sanitize_f32(pt_in[2]);
    double dt_d = (double)scar_sanitize_f32(dt);

    /* 1. Forward polar decomposition */
    double r_in = sqrt(ptx * ptx + pty * pty + ptz * ptz);
    double ux = 0.0, uy = 1.0, uz = 0.0;
    int has_r_in = (r_in > 1e-12 && scar_isfinite_f64(r_in)) ? 1 : 0;
    if (has_r_in) {
        double inv_r = 1.0 / r_in;
        ux = ptx * inv_r;
        uy = pty * inv_r;
        uz = ptz * inv_r;
    }

    /* 2. Forward smooth Tsallis-1.5 OT anchor blend */
    float scores[16];
    float p_ot[16];
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double d0 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
        double d1 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
        double d2 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
        double dot_pd = ptx * d0 + pty * d1 + ptz * d2;
        scores[m] = scar_clamp_f64_to_f32((double)SCAR_P3D_OT_TEMP_F32 * (dot_pd + (double)SCAR_P3D_ANCHOR_CAP_W * (double)scar_sanitize_f32(w_cap[m])));
    }
    scar_core_tsallis15_probs_small_f32(scores, p_ot, (int)SCAR_P3D_NUM_ANCHORS);

    double ax = 0.0, ay = 0.0, az = 0.0;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double pm = (double)p_ot[m];
        if (pm > 0.0) {
            ax += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
            ay += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
            az += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
        }
    }
    double tx = (double)SCAR_P3D_OT_ANCHOR_W * ax + (double)SCAR_P3D_OT_CENTROID_W * (double)scar_sanitize_f32(target_centroid[0]);
    double ty = (double)SCAR_P3D_OT_ANCHOR_W * ay + (double)SCAR_P3D_OT_CENTROID_W * (double)scar_sanitize_f32(target_centroid[1]);
    double tz = (double)SCAR_P3D_OT_ANCHOR_W * az + (double)SCAR_P3D_OT_CENTROID_W * (double)scar_sanitize_f32(target_centroid[2]);

    const double inv_chunks = 1.0 / (double)SCAR_P3D_E8_OUT_CHUNKS;
    double vx_e8 = 0.0, vy_e8 = 0.0, vz_e8 = 0.0;
    for (int j = 0; j < (int)SCAR_P3D_E8_OUT_CHUNKS; ++j) {
        vx_e8 += inv_chunks * (double)scar_sanitize_f32(vf64[j * 3 + 0]);
        vy_e8 += inv_chunks * (double)scar_sanitize_f32(vf64[j * 3 + 1]);
        vz_e8 += inv_chunks * (double)scar_sanitize_f32(vf64[j * 3 + 2]);
    }
    double vx = (double)SCAR_P3D_VEL_OT_W * (tx - ptx) + (double)SCAR_P3D_VEL_E8_W * vx_e8;
    double vy = (double)SCAR_P3D_VEL_OT_W * (ty - pty) + (double)SCAR_P3D_VEL_E8_W * vy_e8;
    double vz = (double)SCAR_P3D_VEL_OT_W * (tz - ptz) + (double)SCAR_P3D_VEL_E8_W * vz_e8;

    /* 3. Forward polar split & C^1 antipodal escape */
    double v_rad = vx * ux + vy * uy + vz * uz;
    double vtx   = vx - v_rad * ux;
    double vty   = vy - v_rad * uy;
    double vtz   = vz - v_rad * uz;

    double t_nrm = sqrt(tx * tx + ty * ty + tz * tz);
    int has_anti = 0;
    double thx = 0.0, thy = 0.0, thz = 0.0;
    double u_anti = 0.0, s_anti = 0.0;
    double ref_x = 0.0, ref_y = 0.0, ref_z = 0.0, ru = 0.0;
    double epx = 0.0, epy = 0.0, epz = 0.0, en = 0.0;
    if (t_nrm > 1e-6 && scar_isfinite_f64(t_nrm)) {
        double inv_tn = 1.0 / t_nrm;
        thx = tx * inv_tn; thy = ty * inv_tn; thz = tz * inv_tn;
        double cos_ut = ux * thx + uy * thy + uz * thz;
        double u_a = ((double)SCAR_P3D_ANTIPODAL_COS_HI_F32 - cos_ut) / (double)SCAR_P3D_ANTIPODAL_WIDTH_F32;
        if (u_a > 0.0) {
            u_anti = (u_a >= 1.0) ? 1.0 : u_a;
            s_anti = u_anti * u_anti;
            ref_x = (fabs(thx) < 0.9) ? 1.0 : 0.0;
            ref_y = (fabs(thx) < 0.9) ? 0.0 : 1.0;
            ref_z = 0.0;
            ru = ref_x * ux + ref_y * uy + ref_z * uz;
            double ex = ref_x - ru * ux;
            double ey = ref_y - ru * uy;
            double ez = ref_z - ru * uz;
            en = sqrt(ex * ex + ey * ey + ez * ez);
            if (en > 1e-6) {
                has_anti = 1;
                double inv_en = 1.0 / en;
                epx = ex * inv_en; epy = ey * inv_en; epz = ez * inv_en;
                double tw = (double)SCAR_P3D_ANTIPODAL_TWIST_F32 * s_anti;
                vtx += tw * epx;
                vty += tw * epy;
                vtz += tw * epz;
            }
        }
    }

    /* 4. Forward polar retraction */
    double nux = ux + dt_d * vtx;
    double nuy = uy + dt_d * vty;
    double nuz = uz + dt_d * vtz;
    double un = sqrt(nux * nux + nuy * nuy + nuz * nuz);
    double u_new_x = ux, u_new_y = uy, u_new_z = uz;
    int has_un = (un > 1e-12 && scar_isfinite_f64(un)) ? 1 : 0;
    if (has_un) {
        double inv_un = 1.0 / un;
        u_new_x = nux * inv_un;
        u_new_y = nuy * inv_un;
        u_new_z = nuz * inv_un;
    }
    double r_raw = r_in + dt_d * v_rad;
    double r_new = r_raw;
    if (r_new < (double)SCAR_P3D_POLAR_R_MIN_F32) r_new = (double)SCAR_P3D_POLAR_R_MIN_F32;
    if (r_new > (double)SCAR_P3D_POLAR_R_MAX_F32) r_new = (double)SCAR_P3D_POLAR_R_MAX_F32;

    /* === Reverse Analytical Chain Rule === */
    double gox = (double)scar_sanitize_f32(g_pt_out[0]);
    double goy = (double)scar_sanitize_f32(g_pt_out[1]);
    double goz = (double)scar_sanitize_f32(g_pt_out[2]);

    /* 4b. pt_new = r_new * u_new */
    double g_r_new = gox * u_new_x + goy * u_new_y + goz * u_new_z;
    double g_unx = r_new * gox;
    double g_uny = r_new * goy;
    double g_unz = r_new * goz;

    double g_r_raw = (r_raw > (double)SCAR_P3D_POLAR_R_MIN_F32 && r_raw < (double)SCAR_P3D_POLAR_R_MAX_F32) ? g_r_new : 0.0;
    double g_r_in  = g_r_raw;
    double g_v_rad = dt_d * g_r_raw;

    double g_ux = 0.0, g_uy = 0.0, g_uz = 0.0;
    double g_vtx = 0.0, g_vty = 0.0, g_vtz = 0.0;
    if (has_un) {
        double dot_gu = g_unx * u_new_x + g_uny * u_new_y + g_unz * u_new_z;
        double inv_un = 1.0 / un;
        double g_nux = (g_unx - dot_gu * u_new_x) * inv_un;
        double g_nuy = (g_uny - dot_gu * u_new_y) * inv_un;
        double g_nuz = (g_unz - dot_gu * u_new_z) * inv_un;
        g_ux  += g_nux;        g_uy  += g_nuy;        g_uz  += g_nuz;
        g_vtx += dt_d * g_nux; g_vty += dt_d * g_nuy; g_vtz += dt_d * g_nuz;
    } else {
        g_ux += g_unx; g_uy += g_uny; g_uz += g_unz;
    }

    /* 3b. Antipodal C^1 twist backward */
    double g_tx = 0.0, g_ty = 0.0, g_tz = 0.0;
    if (has_anti) {
        double tw = (double)SCAR_P3D_ANTIPODAL_TWIST_F32 * s_anti;
        double g_s_anti = (double)SCAR_P3D_ANTIPODAL_TWIST_F32 * (g_vtx * epx + g_vty * epy + g_vtz * epz);
        double g_epx = tw * g_vtx, g_epy = tw * g_vty, g_epz = tw * g_vtz;
        double dot_gep = g_epx * epx + g_epy * epy + g_epz * epz;
        double inv_en = 1.0 / en;
        double g_ex = (g_epx - dot_gep * epx) * inv_en;
        double g_ey = (g_epy - dot_gep * epy) * inv_en;
        double g_ez = (g_epz - dot_gep * epz) * inv_en;
        double dot_geu = g_ex * ux + g_ey * uy + g_ez * uz;
        g_ux += -ru * g_ex - dot_geu * ref_x;
        g_uy += -ru * g_ey - dot_geu * ref_y;
        g_uz += -ru * g_ez - dot_geu * ref_z;
        if (u_anti < 1.0) {
            double g_cos = g_s_anti * (-2.0 * u_anti / (double)SCAR_P3D_ANTIPODAL_WIDTH_F32);
            g_ux += g_cos * thx; g_uy += g_cos * thy; g_uz += g_cos * thz;
            double g_thx = g_cos * ux, g_thy = g_cos * uy, g_thz = g_cos * uz;
            double dot_gth = g_thx * thx + g_thy * thy + g_thz * thz;
            double inv_tn = 1.0 / t_nrm;
            g_tx += (g_thx - dot_gth * thx) * inv_tn;
            g_ty += (g_thy - dot_gth * thy) * inv_tn;
            g_tz += (g_thz - dot_gth * thz) * inv_tn;
        }
    }

    /* 3c. Polar velocity split backward */
    double g_vrad_eff = g_v_rad - (g_vtx * ux + g_vty * uy + g_vtz * uz);
    double g_vx = g_vtx + g_vrad_eff * ux;
    double g_vy = g_vty + g_vrad_eff * uy;
    double g_vz = g_vtz + g_vrad_eff * uz;
    g_ux += g_vrad_eff * vx - v_rad * g_vtx;
    g_uy += g_vrad_eff * vy - v_rad * g_vty;
    g_uz += g_vrad_eff * vz - v_rad * g_vtz;

    /* 2b. v_tot = VEL_OT_W * (target3 - pt_in) + VEL_E8_W * mean_21(vf64) */
    g_tx += (double)SCAR_P3D_VEL_OT_W * g_vx;
    g_ty += (double)SCAR_P3D_VEL_OT_W * g_vy;
    g_tz += (double)SCAR_P3D_VEL_OT_W * g_vz;
    double g_ptx = -(double)SCAR_P3D_VEL_OT_W * g_vx;
    double g_pty = -(double)SCAR_P3D_VEL_OT_W * g_vy;
    double g_ptz = -(double)SCAR_P3D_VEL_OT_W * g_vz;

    double sc_vf = (double)SCAR_P3D_VEL_E8_W * inv_chunks;
    float gvf0 = scar_clamp_f64_to_f32(sc_vf * g_vx);
    float gvf1 = scar_clamp_f64_to_f32(sc_vf * g_vy);
    float gvf2 = scar_clamp_f64_to_f32(sc_vf * g_vz);
    for (int j = 0; j < (int)SCAR_P3D_E8_OUT_CHUNKS; ++j) {
        g_vf64_out[j * 3 + 0] = gvf0;
        g_vf64_out[j * 3 + 1] = gvf1;
        g_vf64_out[j * 3 + 2] = gvf2;
    }
    g_vf64_out[63] = 0.0f;

    /* 2c. target3 = OT_ANCHOR_W * anchor3 + OT_CENTROID_W * cen3 */
    if (g_cen3_accum != NULL) {
        g_cen3_accum[0] = scar_clamp_f64_to_f32((double)g_cen3_accum[0] + (double)SCAR_P3D_OT_CENTROID_W * g_tx);
        g_cen3_accum[1] = scar_clamp_f64_to_f32((double)g_cen3_accum[1] + (double)SCAR_P3D_OT_CENTROID_W * g_ty);
        g_cen3_accum[2] = scar_clamp_f64_to_f32((double)g_cen3_accum[2] + (double)SCAR_P3D_OT_CENTROID_W * g_tz);
    }
    double g_ax = (double)SCAR_P3D_OT_ANCHOR_W * g_tx;
    double g_ay = (double)SCAR_P3D_OT_ANCHOR_W * g_ty;
    double g_az = (double)SCAR_P3D_OT_ANCHOR_W * g_tz;

    /* 2d. Exact Tsallis-1.5 Jacobian pullback for p_ot -> scores -> (pt_in, w_cap) */
    double u_m[16];
    double sq_m[16];
    double sum_sq = 0.0, sum_squ = 0.0;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        if (p_ot[m] > 0.0f) {
            u_m[m] = g_ax * (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]) +
                     g_ay * (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]) +
                     g_az * (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
            sq_m[m] = sqrt((double)p_ot[m]);
            sum_sq  += sq_m[m];
            sum_squ += sq_m[m] * u_m[m];
        } else {
            u_m[m]  = 0.0;
            sq_m[m] = 0.0;
        }
    }
    if (sum_sq > 1e-12) {
        double u_bar = sum_squ / sum_sq;
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            if (sq_m[m] > 0.0) {
                double g_sc = (double)SCAR_P3D_OT_TEMP_F32 * sq_m[m] * (u_m[m] - u_bar);
                g_ptx += g_sc * (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
                g_pty += g_sc * (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
                g_ptz += g_sc * (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
                if (g_wcap_accum != NULL) {
                    g_wcap_accum[m] = scar_clamp_f64_to_f32(
                        (double)g_wcap_accum[m] + (double)SCAR_P3D_ANCHOR_CAP_W * g_sc
                    );
                }
            }
        }
    }

    /* 1b. Polar decomposition pt_in -> (r_in, u_hat) backward */
    if (has_r_in) {
        double dot_gu = g_ux * ux + g_uy * uy + g_uz * uz;
        double inv_r  = 1.0 / r_in;
        g_ptx += g_r_in * ux + (g_ux - dot_gu * ux) * inv_r;
        g_pty += g_r_in * uy + (g_uy - dot_gu * uy) * inv_r;
        g_ptz += g_r_in * uz + (g_uz - dot_gu * uz) * inv_r;
    }

    g_pt_in_out[0] = scar_clamp_f64_to_f32(g_ptx);
    g_pt_in_out[1] = scar_clamp_f64_to_f32(g_pty);
    g_pt_in_out[2] = scar_clamp_f64_to_f32(g_ptz);
}

/* Single-source analytical pullback through unit_row_2e(scar_core_p3d_harmonic_embed64(pt, tau)) -> g_pt[3]! */
SCAR_HD void scar_p3d_harmonic_embed64_bwd_f32(
    const float pt_in[3],
    float tau_val,
    const float g_emb_unit[64],
    float g_pt_accum[3]
) {
    float emb_raw[64];
    scar_core_p3d_harmonic_embed64(pt_in[0], pt_in[1], pt_in[2], tau_val, emb_raw);

    /* Pull back through 2^E unit normalization on emb_raw[64] */
    double n2 = 0.0;
    for (int i = 0; i < 64; ++i) {
        double v = (double)scar_sanitize_f32(emb_raw[i]);
        n2 += v * v;
    }
    if (!(n2 > 1e-24) || !scar_isfinite_f64(n2)) return;
    double nrm = sqrt(n2);
    double inv_n = 1.0 / nrm;
    double dot_gu = 0.0;
    for (int i = 0; i < 64; ++i) {
        dot_gu += (double)scar_sanitize_f32(g_emb_unit[i]) * ((double)scar_sanitize_f32(emb_raw[i]) * inv_n);
    }
    double g_raw[64];
    for (int i = 0; i < 64; ++i) {
        double ui = (double)scar_sanitize_f32(emb_raw[i]) * inv_n;
        g_raw[i] = ((double)scar_sanitize_f32(g_emb_unit[i]) - dot_gu * ui) * inv_n;
    }

    /* Pull back through scar_core_p3d_harmonic_band4 for f = 0..14 (respecting PT_TRIG_CLAMP) */
    double px_raw = (double)scar_sanitize_f32(pt_in[0]);
    double py_raw = (double)scar_sanitize_f32(pt_in[1]);
    double pz_raw = (double)scar_sanitize_f32(pt_in[2]);
    double clamp_v = (double)SCAR_P3D_PT_TRIG_CLAMP;
    int px_in = (px_raw > -clamp_v && px_raw < clamp_v) ? 1 : 0;
    int py_in = (py_raw > -clamp_v && py_raw < clamp_v) ? 1 : 0;
    int pz_in = (pz_raw > -clamp_v && pz_raw < clamp_v) ? 1 : 0;
    double px = (px_raw < -clamp_v) ? -clamp_v : ((px_raw > clamp_v) ? clamp_v : px_raw);
    double py = (py_raw < -clamp_v) ? -clamp_v : ((py_raw > clamp_v) ? clamp_v : py_raw);
    double pz = (pz_raw < -clamp_v) ? -clamp_v : ((pz_raw > clamp_v) ? clamp_v : pz_raw);
    double t  = (double)scar_sanitize_f32(tau_val);
    if (t < -clamp_v) t = -clamp_v;
    else if (t > clamp_v) t = clamp_v;

    double gpx = 0.0, gpy = 0.0, gpz = 0.0;
    for (uint32_t f = 0u; f < SCAR_P3D_HARMONIC_BANDS; ++f) {
        double freq = (double)SCAR_P3D_HALF_PI_F32 * (double)(f + 1u);
        double phase = px * freq + py * (freq * (double)SCAR_P3D_FREQ_PHI) +
                       pz * (freq * (double)SCAR_P3D_FREQ_SILVER) + t * (double)SCAR_P3D_FREQ_PI;
        double g0 = g_raw[f * 4u + 0u];
        double g1 = g_raw[f * 4u + 1u];
        double g2 = g_raw[f * 4u + 2u];
        double g3 = g_raw[f * 4u + 3u];
        double g_ph = -g0 * sin(phase) + g1 * cos(phase);
        gpx += g_ph * freq;
        gpy += g_ph * (freq * (double)SCAR_P3D_FREQ_PHI);
        gpz += g_ph * (freq * (double)SCAR_P3D_FREQ_SILVER);

        uint32_t m0 = f % 3u;
        uint32_t m1 = (f + 1u) % 3u;
        double pf0 = (m0 == 0u) ? px : ((m0 == 1u) ? py : pz);
        double pf1 = (m1 == 0u) ? px : ((m1 == 1u) ? py : pz);
        double d_pf0 = -g2 * freq * sin(freq * pf0);
        double d_pf1 =  g3 * freq * cos(freq * pf1);
        if (m0 == 0u) gpx += d_pf0; else if (m0 == 1u) gpy += d_pf0; else gpz += d_pf0;
        if (m1 == 0u) gpx += d_pf1; else if (m1 == 1u) gpy += d_pf1; else gpz += d_pf1;
    }
    if (px_in) g_pt_accum[0] = scar_clamp_f64_to_f32((double)g_pt_accum[0] + gpx);
    if (py_in) g_pt_accum[1] = scar_clamp_f64_to_f32((double)g_pt_accum[1] + gpy);
    if (pz_in) g_pt_accum[2] = scar_clamp_f64_to_f32((double)g_pt_accum[2] + gpz);
}

/* Wave 6A (V2.3): Single-source smooth Tsallis-1.5 OT terminal loss & exact analytical gradient
 * (Zero hard argmax! Includes exact Tsallis-1.5 Jacobian wrt pt and w_cap16; shared by Lean CPU & CUDA).
 *   sc[m] = 4.0 * (-0.5 * ||pt - d_m||^2 + 0.50 * w_cap[m]), p16 = Tsallis1.5(sc)
 *   target = 0.65 * sum_m p16[m] * d_m + 0.35 * centroid
 *   l_k = 0.5 * ||pt - target||^2  (scaled by inv_npts into gradients!) */
SCAR_HD float scar_p3d_terminal_ot_loss_and_grad_f32(
    const float pt[3],
    const float p_dirs3[SCAR_P3D_NUM_ANCHORS * 3],
    const float w_cap[SCAR_P3D_NUM_ANCHORS],
    const float cen3[3],
    float inv_npts,
    float g_pt_out[3],
    float g_wcap_out[SCAR_P3D_NUM_ANCHORS],
    float g_cen3_out[3]
) {
    double px = (double)scar_sanitize_f32(pt[0]);
    double py = (double)scar_sanitize_f32(pt[1]);
    double pz = (double)scar_sanitize_f32(pt[2]);
    double c0 = (double)scar_sanitize_f32(cen3[0]);
    double c1 = (double)scar_sanitize_f32(cen3[1]);
    double c2 = (double)scar_sanitize_f32(cen3[2]);
    double inv_n = (double)scar_sanitize_f32(inv_npts);

    float sc16[SCAR_P3D_NUM_ANCHORS];
    float p16[SCAR_P3D_NUM_ANCHORS];
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double dxm = px - (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
        double dym = py - (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
        double dzm = pz - (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
        double d2  = dxm * dxm + dym * dym + dzm * dzm;
        double wc  = (double)scar_sanitize_f32(w_cap[m]);
        sc16[m] = scar_clamp_f64_to_f32((double)SCAR_P3D_OT_TEMP_F32 * (-0.5 * d2 + (double)SCAR_P3D_ANCHOR_CAP_W * wc));
    }
    scar_core_tsallis15_probs_small_f32(sc16, p16, (int)SCAR_P3D_NUM_ANCHORS);

    double ax = 0.0, ay = 0.0, az = 0.0;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double pm = (double)scar_sanitize_f32(p16[m]);
        if (pm > 0.0) {
            ax += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
            ay += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
            az += pm * (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
        }
    }
    double tx = (double)SCAR_P3D_OT_ANCHOR_W * ax + (double)SCAR_P3D_OT_CENTROID_W * c0;
    double ty = (double)SCAR_P3D_OT_ANCHOR_W * ay + (double)SCAR_P3D_OT_CENTROID_W * c1;
    double tz = (double)SCAR_P3D_OT_ANCHOR_W * az + (double)SCAR_P3D_OT_CENTROID_W * c2;

    double ex = px - tx;
    double ey = py - ty;
    double ez = pz - tz;
    double loss_k = 0.5 * (ex * ex + ey * ey + ez * ez);
    if (!scar_isfinite_f64(loss_k)) loss_k = SCAR_TSALLIS15_LOSS_CAP_F64;

    double gpx = ex * inv_n;
    double gpy = ey * inv_n;
    double gpz = ez * inv_n;

    if (g_cen3_out != NULL) {
        g_cen3_out[0] = scar_clamp_f64_to_f32(-(double)SCAR_P3D_OT_CENTROID_W * ex * inv_n);
        g_cen3_out[1] = scar_clamp_f64_to_f32(-(double)SCAR_P3D_OT_CENTROID_W * ey * inv_n);
        g_cen3_out[2] = scar_clamp_f64_to_f32(-(double)SCAR_P3D_OT_CENTROID_W * ez * inv_n);
    }

    /* Exact Tsallis-1.5 Jacobian pullback for p16(pt, w_cap): dp_m/ds_j = sqrt(p_m)*(delta_mj - sqrt(p_j)/sum(sqrt)) */
    double gp[SCAR_P3D_NUM_ANCHORS];
    double sq[SCAR_P3D_NUM_ANCHORS];
    double sum_sq = 0.0, sum_sq_gp = 0.0;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double pm = (double)scar_sanitize_f32(p16[m]);
        if (pm > 1e-18) {
            double d0 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]);
            double d1 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]);
            double d2 = (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]);
            gp[m] = -(double)SCAR_P3D_OT_ANCHOR_W * inv_n * (ex * d0 + ey * d1 + ez * d2);
            sq[m] = sqrt(pm);
            sum_sq += sq[m];
            sum_sq_gp += sq[m] * gp[m];
        } else {
            gp[m] = 0.0;
            sq[m] = 0.0;
        }
    }
    double mean_gp = (sum_sq > 1e-18) ? (sum_sq_gp / sum_sq) : 0.0;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double ds_m = (sq[m] > 0.0) ? (sq[m] * (gp[m] - mean_gp)) : 0.0;
        if (ds_m != 0.0) {
            double sc_pt = -(double)SCAR_P3D_OT_TEMP_F32 * ds_m;
            gpx += sc_pt * (px - (double)scar_sanitize_f32(p_dirs3[m * 3 + 0]));
            gpy += sc_pt * (py - (double)scar_sanitize_f32(p_dirs3[m * 3 + 1]));
            gpz += sc_pt * (pz - (double)scar_sanitize_f32(p_dirs3[m * 3 + 2]));
        }
        if (g_wcap_out != NULL) {
            g_wcap_out[m] = scar_clamp_f64_to_f32(ds_m * (double)SCAR_P3D_OT_TEMP_F32 * (double)SCAR_P3D_ANCHOR_CAP_W);
        }
    }
    if (g_pt_out != NULL) {
        g_pt_out[0] = scar_clamp_f64_to_f32(gpx);
        g_pt_out[1] = scar_clamp_f64_to_f32(gpy);
        g_pt_out[2] = scar_clamp_f64_to_f32(gpz);
    }
    return scar_clamp_f64_to_f32(fmin(loss_k, SCAR_TSALLIS15_LOSS_CAP_F64) * inv_n);
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_MATH_2E_H */

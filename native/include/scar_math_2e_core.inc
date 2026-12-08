/*
 * native/include/scar_math_2e_core.inc
 *
 * Canonical Single-Source IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Core,
 * C^1 Spherical Cap Resonance, and Non-Vacuum Token-to-Byte Mapping
 * shared identically across C99/C11, C++20, NVIDIA CUDA (scar_math_2e.h),
 * and Apple Metal Shading Language (src/metal/scar_infer_shaders.metal).
 *
 * Required caller macros before #include "scar_math_2e_core.inc":
 *   SCAR_M2E_FN          : function qualifier (SCAR_HD or inline)
 *   SCAR_M2E_U32         : 32-bit unsigned integer type (uint32_t or uint)
 *   SCAR_M2E_U8          : 8-bit unsigned integer type (uint8_t or uchar)
 *   SCAR_M2E_THR_PTR(T)  : pointer to thread-local scalar (T* or thread T*)
 *   SCAR_M2E_F32_BITS(x) : bit-exact float -> u32 reinterpretation
 *   SCAR_M2E_BITS_F32(u) : bit-exact u32 -> float reinterpretation
 *   SCAR_M2E_FLT_MAX     : maximum finite IEEE-754 binary32 (3.402823466e+38f)
 *   SCAR_M2E_SQRTF(x)    : single-precision square root (sqrtf in C/CUDA, sqrt in MSL)
 */

SCAR_M2E_FN int scar_core_isfinite_f32(float x) {
    return (SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7F800000u) != (SCAR_M2E_U32)0x7F800000u;
}

SCAR_M2E_FN int scar_core_isnan_f32(float x) {
    SCAR_M2E_U32 b = SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7FFFFFFFu;
    return b > (SCAR_M2E_U32)0x7F800000u;
}

SCAR_M2E_FN float scar_core_abs_f32(float x) {
    return SCAR_M2E_BITS_F32(SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7FFFFFFFu);
}

SCAR_M2E_FN float scar_core_sanitize_f32(float x) {
    SCAR_M2E_U32 b = SCAR_M2E_F32_BITS(x);
    SCAR_M2E_U32 mag = b & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag > (SCAR_M2E_U32)0x7F800000u) return 0.0f; /* NaN -> +0.0f */
    if (mag == (SCAR_M2E_U32)0x7F800000u) {
        return (b & (SCAR_M2E_U32)0x80000000u) ? -SCAR_M2E_FLT_MAX : SCAR_M2E_FLT_MAX;
    }
    return x;
}

SCAR_M2E_FN float scar_core_pow2_exact_f32(int e) {
    if (e < -126) e = -126;
    if (e > 127)  e = 127;
    SCAR_M2E_U32 bits = ((SCAR_M2E_U32)(e + 127)) << 23;
    return SCAR_M2E_BITS_F32(bits);
}

SCAR_M2E_FN void scar_core_pow2_scales_from_amax_2e(
    float amax,
    SCAR_M2E_THR_PTR(float) out_s1,
    SCAR_M2E_THR_PTR(float) out_s2,
    SCAR_M2E_THR_PTR(float) out_inv_s1,
    SCAR_M2E_THR_PTR(float) out_inv_s2,
    SCAR_M2E_THR_PTR(int) out_exp,
    SCAR_M2E_THR_PTR(int) out_is_zero
) {
    SCAR_M2E_U32 bits = SCAR_M2E_F32_BITS(amax) & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (bits == (SCAR_M2E_U32)0u || bits > (SCAR_M2E_U32)0x7F800000u) {
        *out_s1 = 1.0f;
        *out_s2 = 1.0f;
        *out_inv_s1 = 1.0f;
        *out_inv_s2 = 1.0f;
        *out_exp = 0;
        *out_is_zero = 1;
        return;
    }
    if (bits == (SCAR_M2E_U32)0x7F800000u) {
        bits = (SCAR_M2E_U32)0x7F7FFFFFu; /* Clamp +Inf to FLT_MAX */
    }
    int raw_exp = (int)((bits >> 23) & (SCAR_M2E_U32)0xFFu);
    int e_unbiased;
    if (raw_exp == 0) {
        /* Subnormal: normalize via exact * 2^24 (0x4B800000) */
        float norm_sub = SCAR_M2E_BITS_F32(bits) * SCAR_M2E_BITS_F32((SCAR_M2E_U32)0x4B800000u);
        SCAR_M2E_U32 nb = SCAR_M2E_F32_BITS(norm_sub) & (SCAR_M2E_U32)0x7FFFFFFFu;
        int n_exp = (int)((nb >> 23) & (SCAR_M2E_U32)0xFFu);
        e_unbiased = (n_exp == 0) ? -149 : (n_exp - 127 - 24);
    } else {
        e_unbiased = raw_exp - 127;
    }
    int neg_e = -e_unbiased;
    int e1 = neg_e / 2;
    int e2 = neg_e - e1;
    *out_s1 = scar_core_pow2_exact_f32(e1);
    *out_s2 = scar_core_pow2_exact_f32(e2);
    *out_inv_s1 = scar_core_pow2_exact_f32(-e1);
    *out_inv_s2 = scar_core_pow2_exact_f32(-e2);
    *out_exp = e_unbiased;
    *out_is_zero = 0;
}

SCAR_M2E_FN float scar_core_c1_cap_resonance(float cos_sim, float kappa) {
    if (!scar_core_isfinite_f32(cos_sim) || !scar_core_isfinite_f32(kappa) || kappa >= 1.0f) return 0.0f;
    if (kappa < -2.0f) kappa = -2.0f;
    if (cos_sim <= kappa) return 0.0f;
    if (cos_sim >= 1.0f) return 1.0f;
    float denom = 1.0f - kappa;
    if (denom < 1e-6f) denom = 1e-6f;
    float u = (cos_sim - kappa) / denom;
    if (!(u > 0.0f)) return 0.0f;
    if (u >= 1.0f) return 1.0f;
    return u * u * (3.0f - 2.0f * u);
}

SCAR_M2E_FN float scar_core_c1_cap_resonance_deriv(float cos_sim, float kappa) {
    if (!scar_core_isfinite_f32(cos_sim) || !scar_core_isfinite_f32(kappa) || kappa >= 1.0f) return 0.0f;
    if (kappa < -2.0f) kappa = -2.0f;
    if (cos_sim <= kappa || cos_sim >= 1.0f) return 0.0f;
    float denom = 1.0f - kappa;
    if (denom < 1e-6f) denom = 1e-6f;
    float u = (cos_sim - kappa) / denom;
    if (!(u > 0.0f) || u >= 1.0f) return 0.0f;
    return (6.0f * u * (1.0f - u)) / denom;
}

SCAR_M2E_FN SCAR_M2E_U8 scar_core_vocab_token_to_nonvac_byte(SCAR_M2E_U32 v) {
    if (v == (SCAR_M2E_U32)0u) return (SCAR_M2E_U8)0u;
    return (v <= (SCAR_M2E_U32)255u)
        ? (SCAR_M2E_U8)v
        : (SCAR_M2E_U8)((SCAR_M2E_U32)1u + ((v - (SCAR_M2E_U32)1u) % (SCAR_M2E_U32)255u));
}

/* Single-source active-gate for unified E8 + 2-bit ternary scar operators */
SCAR_M2E_FN int scar_core_op_is_active(float tau_base, SCAR_M2E_U32 rank_scar, float gamma_scar) {
    float t = scar_core_sanitize_f32(tau_base);
    float g = scar_core_sanitize_f32(gamma_scar);
    return (t != 0.0f) || (rank_scar > (SCAR_M2E_U32)0u && g != 0.0f);
}

/* Overflow-safe packed 2-bit ternary row byte width: ceil(logical_cols / 4) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_ternary_row_bytes(SCAR_M2E_U32 logical_cols) {
    return (logical_cols >> (SCAR_M2E_U32)2u) + (((logical_cols & (SCAR_M2E_U32)3u) != (SCAR_M2E_U32)0u) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u);
}

/* Exact mask of active low 2-bit slots in the final packed byte of a ternary row */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_ternary_tail_mask(SCAR_M2E_U32 logical_cols) {
    SCAR_M2E_U32 rem = logical_cols & (SCAR_M2E_U32)3u;
    return (rem == (SCAR_M2E_U32)0u)
        ? (SCAR_M2E_U8)0xFFu
        : (SCAR_M2E_U8)(((SCAR_M2E_U32)1u << ((SCAR_M2E_U32)2u * rem)) - (SCAR_M2E_U32)1u);
}

/* Branchless SWAR detector: returns 1 iff any of the 4 2-bit slots in byte b equals invalid 0b11 */
SCAR_M2E_FN int scar_core_ternary_byte_has_invalid_11(SCAR_M2E_U8 b) {
    SCAR_M2E_U32 u = (SCAR_M2E_U32)b;
    return (((u & (SCAR_M2E_U32)0x55u) & ((u >> (SCAR_M2E_U32)1u) & (SCAR_M2E_U32)0x55u)) != (SCAR_M2E_U32)0u) ? 1 : 0;
}

/* Single-source ASCII/control delimiter byte classifier for ByteShockFrontEnd */
SCAR_M2E_FN int scar_core_is_delimiter_byte(SCAR_M2E_U8 b) {
    SCAR_M2E_U32 u = (SCAR_M2E_U32)b;
    if (u <= (SCAR_M2E_U32)0x2Fu) return 1;
    if ((u >= (SCAR_M2E_U32)0x3Au && u <= (SCAR_M2E_U32)0x40u) ||
        (u >= (SCAR_M2E_U32)0x5Bu && u <= (SCAR_M2E_U32)0x60u) ||
        (u >= (SCAR_M2E_U32)0x7Bu && u <= (SCAR_M2E_U32)0x7Eu)) {
        return 1;
    }
    return 0;
}

/* Overflow-free algebraic sigmoid 0.5 * (1 + x / sqrt(1 + x^2)) in [0, 1] across +-FLT_MAX */
SCAR_M2E_FN float scar_core_algebraic_sigmoid_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    if (scar_core_abs_f32(sx) > 1.0e6f) {
        return (sx >= 0.0f) ? 1.0f : 0.0f;
    }
    return 0.5f * (1.0f + sx / SCAR_M2E_SQRTF(1.0f + sx * sx));
}

/* Single-source 2-bit packed ternary element decoder: 0b01 -> +1.0f, 0b10 -> -1.0f, else 0.0f */
SCAR_M2E_FN float scar_core_unpack_ternary_elem(SCAR_M2E_U8 byte_val, SCAR_M2E_U32 sub_idx) {
    SCAR_M2E_U32 code = ((SCAR_M2E_U32)byte_val >> ((sub_idx & (SCAR_M2E_U32)3u) << (SCAR_M2E_U32)1u)) & (SCAR_M2E_U32)3u;
    if (code == (SCAR_M2E_U32)1u) return 1.0f;
    if (code == (SCAR_M2E_U32)2u) return -1.0f;
    return 0.0f;
}

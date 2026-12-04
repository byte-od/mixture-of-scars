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

/*
 * native/src/metal/scar_metal_common.metal.inc
 *
 * Single-Source Shared Apple Metal Shading Language (MSL) Foundation shared
 * across scar_codec_shaders.metal, scar_titan_shaders.metal, and
 * scar_qw4_shaders.metal (Phase 1 — 3 independent domain metallibs, zero duplication).
 *
 * Compiled strictly with -fno-fast-math (AOT) / MTLMathModeSafe (JIT).
 * Zero PyTorch, Zero MPSGraph, Zero BNNS, Zero Autograd, Zero Gaussian.
 */

#ifndef SCAR_METAL_COMMON_METAL_INC
#define SCAR_METAL_COMMON_METAL_INC

#include <metal_stdlib>
using namespace metal;

#include "scar_gpu_abi_structs.inc"

inline uint msl_f32_to_bits(float x) { return as_type<uint>(x); }
inline float msl_bits_to_f32(uint u) { return as_type<float>(u); }

#define SCAR_M2E_FN          inline
#define SCAR_M2E_U32         uint
#define SCAR_M2E_U64         ulong
#define SCAR_M2E_U8          uchar
#define SCAR_M2E_THR_PTR(T)  thread T*
#define SCAR_M2E_F32_BITS    msl_f32_to_bits
#define SCAR_M2E_BITS_F32    msl_bits_to_f32
#define SCAR_M2E_SQRTF(x)    sqrt(x)
#define SCAR_M2E_COSF(x)     cos(x)
#define SCAR_M2E_SINF(x)     sin(x)
#define SCAR_M2E_POWF(a, b)  pow((a), (b))
#define SCAR_M2E_FLOORF(x)   floor(x)
#define SCAR_M2E_FLT_MAX     FLT_MAX
#define SCAR_M2E_CS_REAL     float
#define SCAR_M2E_CS_ABS(x)   scar_core_abs_f32(x)
#define SCAR_M2E_POPCNT64(x) ulong(popcount(x))
#include "scar_math_2e_core.inc"
#undef SCAR_M2E_POPCNT64
#undef SCAR_M2E_CS_ABS
#undef SCAR_M2E_CS_REAL
#undef SCAR_M2E_FLT_MAX
#undef SCAR_M2E_FLOORF
#undef SCAR_M2E_POWF
#undef SCAR_M2E_SINF
#undef SCAR_M2E_COSF
#undef SCAR_M2E_SQRTF
#undef SCAR_M2E_BITS_F32
#undef SCAR_M2E_F32_BITS
#undef SCAR_M2E_THR_PTR
#undef SCAR_M2E_U8
#undef SCAR_M2E_U64
#undef SCAR_M2E_U32
#undef SCAR_M2E_FN

/* ============================================================================
 * Shared FTZ-Immune 2^E, Threadgroup Reductions, Double-Float & Tsallis-1.5 Helpers
 * ============================================================================ */

inline float msl_sanitize_f32(float x) { return scar_core_sanitize_f32(x); }
inline float msl_abs_f32(float x) { return scar_core_abs_f32(x); }
inline float msl_pow2_exact_f32(int e) { return scar_core_pow2_exact_f32(e); }
inline float msl_f16_to_f32(ushort h) { return float(as_type<half>(h)); }
/* Single-source 0.0-ULP scalar IEEE FP16 -> finite FP32 across all 65,536 ushort values
 * (0.0f for +/-0, Inf & NaN; 1-cycle hardware fcvt normal + exact 2^-24 dyadic subnormal scale). */
inline float msl_f16_to_f32_finite(ushort sh) {
    ushort m = sh & ushort(SCAR_FP16_ABS_MASK);
    if (m == ushort(0u) || m >= ushort(SCAR_FP16_EXP_MASK)) return 0.0f;
    float v = (m >= ushort(SCAR_FP16_NORM_MIN_BITS)) ? float(as_type<half>(m)) : (float(m) * 5.9604644775390625e-8f);
    return ((sh & ushort(SCAR_FP16_SIGN_MASK)) != ushort(0u)) ? -v : v;
}
/* Single-source explicit-FMA 4-lane FP32 dot product (4 ffma vs 8 fmul+fadd under -fno-fast-math / MTLMathModeSafe). */
inline float msl_fma_dot4(float4 a, float4 b, float acc) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}
/* Bit-exact IEEE-754 frexp immune to Apple Silicon GPU hardware FTZ on subnormals (delegates to scar_math_2e_core.inc) */
inline float msl_frexp_ieee_bits(uint bits, thread int& out_e) {
    return scar_core_frexp_ieee_bits(bits, &out_e);
}
/* Normalized (mantissa in ±[0.5, 1.0), base-2 exponent) adder immune to FTZ & overflow (delegates to scar_math_2e_core.inc) */
inline void msl_add_scaled_2e_f32(
    float a_m, int a_e,
    float b_m, int b_e,
    thread float& out_m, thread int& out_e
) {
    scar_core_add_scaled_2e_f32(a_m, a_e, b_m, b_e, &out_m, &out_e);
}
/* Single-source IEEE-754 RNE rounder from normalized 64-bit mantissa (bit 63 = 1) + binary exponent E */
inline float msl_round_u64_norm_to_f32(uint sign, ulong prod_norm, int E) {
    if (E >= -125) {
        ulong q = scar_core_shr_rne_u64(prod_norm, 40u);
        if (q >= 0x01000000UL) {
            q >>= 1u;
            ++E;
        }
        if (E > 128) return as_type<float>(sign | 0x7F7FFFFFu);
        uint exp_u = uint(E + 126);
        return as_type<float>(sign | (exp_u << 23) | (uint(q) & 0x007FFFFFu));
    }
    if (E >= -148) {
        uint shift = 40u + uint(-125 - E); /* strictly in [41, 63] */
        uint q = uint(scar_core_shr_rne_u64(prod_norm, shift));
        return as_type<float>(sign | q);
    }
    if (E == -149) {
        uint q = (prod_norm > (1UL << 63)) ? 1u : 0u;
        return as_type<float>(sign | q);
    }
    return as_type<float>(sign);
}
/* Exact 46-bit integer-product single-rounding (0-ULP vs FP64) & FTZ-immune bilateral Ruiz 2^E + FP16 unscaling */
inline float msl_unscale_bilateral_2e_f32(
    float eq_v,
    ushort rm_f16,
    int re,
    ushort cm_f16,
    int ce
) {
    int e_eq = 0, e_rm = 0, e_cm = 0;
    float m_eq = msl_frexp_ieee_bits(as_type<uint>(eq_v), e_eq);
    if (m_eq == 0.0f) return 0.0f;
    float rmq = msl_sanitize_f32(msl_f16_to_f32(rm_f16));
    float cmq = msl_sanitize_f32(msl_f16_to_f32(cm_f16));
    float m_rm = msl_frexp_ieee_bits(as_type<uint>(rmq), e_rm);
    float m_cm = msl_frexp_ieee_bits(as_type<uint>(cmq), e_cm);
    if (m_rm == 0.0f || m_cm == 0.0f) return 0.0f;
    uint beq = as_type<uint>(m_eq);
    uint brm = as_type<uint>(m_rm);
    uint bcm = as_type<uint>(m_cm);
    uint sign = (beq ^ brm ^ bcm) & 0x80000000u;
    /* Exact 24b * 11b * 11b = 46b product in uint64 (zero intermediate rounding, 0-ULP == FP64!) */
    ulong u_eq = ulong(0x00800000u | (beq & 0x007FFFFFu));
    ulong u_rm = ulong(0x00800000u | (brm & 0x007FFFFFu)) >> 13u;
    ulong u_cm = ulong(0x00800000u | (bcm & 0x007FFFFFu)) >> 13u;
    ulong prod = u_eq * u_rm * u_cm;
    uint lz = uint(clz(prod));
    ulong prod_norm = prod << lz; /* leading 1 at bit 63 */
    long E64 = long(e_eq) + long(e_rm) + long(e_cm) + long(re) + long(ce) + long(18 - int(lz));
    int  E   = int(clamp(E64, -512L, 512L));
    return msl_round_u64_norm_to_f32(sign, prod_norm, E);
}
/* Exact FTZ-immune 2^E scale extractor from non-negative IEEE-754 bit-max (immune down to 2^-149) */
inline void msl_pow2_scales_from_amax_bits_2e(
    uint amax_u32,
    thread float& s1, thread float& s2,
    thread float& inv_s1, thread float& inv_s2,
    thread int& out_e, thread int& out_is_zero
) {
    uint ab = amax_u32 & 0x7FFFFFFFu;
    if (ab == 0u || ab >= 0x7F800000u) {
        s1 = 1.0f; s2 = 1.0f; inv_s1 = 1.0f; inv_s2 = 1.0f;
        out_e = 0; out_is_zero = 1;
        return;
    }
    int fe = 0;
    (void)msl_frexp_ieee_bits(ab, fe);
    int e = fe - 1;
    int e1 = e / 2;
    int e2 = e - e1;
    s1 = msl_pow2_exact_f32(-e1);
    s2 = msl_pow2_exact_f32(-e2);
    inv_s1 = msl_pow2_exact_f32(e1);
    inv_s2 = msl_pow2_exact_f32(e2);
    out_e = e;
    out_is_zero = 0;
}
#define SCAR_MSL_FTZ_SAFE_EXP_MAX 118
/* Pure power-of-two FTZ-immune scaling: val * 2^shift_e (0.0-ULP pure-integer fast path for strictly normal
 * inputs/outputs across shift_e in [-254, +254], exact IEEE-754 frexp/RNE fallback down to 2^-149 & saturation). */
inline float msl_ldexp_2e_ftz_safe(float v, int shift_e) {
    uint bits = as_type<uint>(v);
    uint ax   = bits & 0x7FFFFFFFu;
    if (ax == 0u) return 0.0f; /* +0.0f bit-exact to msl_unscale_bilateral_2e_f32(-0.0f) */
    uint be = ax >> 23u;
    if (be >= 1u && be <= 254u && shift_e >= -254 && shift_e <= 254) {
        int nbe = int(be) + shift_e;
        if (nbe >= 1 && nbe <= 254) {
            return as_type<float>((bits & 0x807FFFFFu) | (uint(nbe) << 23u));
        }
    }
    return msl_unscale_bilateral_2e_f32(v, SCAR_FP16_ONE_BITS, shift_e, SCAR_FP16_ONE_BITS, 0);
}
/* Exact FTZ-immune 2^E scaling helper for Metal MSL: fast 2-step FP32 multiply ONLY when BOTH input
 * and output stay strictly normal IEEE-754 floats; routes subnormal inputs AND subnormal/overflow
 * outputs through bit-exact IEEE-754 frexp/RNE msl_ldexp_2e_ftz_safe! */
inline float msl_scale_2e_ftz_safe(float v, float s1, float s2, int shift_e) {
    float sv = msl_sanitize_f32(v);
    uint vb = as_type<uint>(sv) & 0x7FFFFFFFu;
    if (vb == 0u) return sv;
    int ve = int(vb >> 23) - 127;
    if (vb < 0x00800000u ||
        shift_e < -SCAR_MSL_FTZ_SAFE_EXP_MAX || shift_e > SCAR_MSL_FTZ_SAFE_EXP_MAX ||
        (ve + shift_e) < -125 || (ve + shift_e) > 126) {
        return msl_ldexp_2e_ftz_safe(sv, shift_e);
    }
    return msl_sanitize_f32((sv * s1) * s2);
}
inline float msl_unpack_ternary_elem(device const uchar* packed, ulong elem_idx) {
    return scar_core_unpack_ternary_elem(packed[elem_idx >> 2], uint(elem_idx & 3ul));
}
inline float msl_tg_reduce_max(
    float val,
    threadgroup float* s_red,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    float sg     = simd_max(val);
    if (lane == 0u) s_red[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_simds = (tg_size + 31u) >> 5u;
    if (tid == 0u) {
        float mx = -SCAR_FLT_MAX_F32;
        for (uint s = 0u; s < n_simds; ++s) {
            if (s_red[s] > mx) mx = s_red[s];
        }
        s_red[0] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
inline uint msl_tg_reduce_max_uint(
    uint val,
    threadgroup uint* s_idx,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg  = (tg_size + 31u) >> 5u;
    uint sg_max  = simd_max(val);
    if (lane == 0u) s_idx[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint vi = (lane < num_sg) ? s_idx[lane] : 0u;
        uint tot_max = simd_max(vi);
        if (lane == 0u) s_idx[0] = tot_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = s_idx[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
inline uint msl_tg_reduce_min_uint(
    uint val,
    threadgroup uint* s_idx,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg  = (tg_size + 31u) >> 5u;
    uint sg_min  = simd_min(val);
    if (lane == 0u) s_idx[simd_id] = sg_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint vi = (lane < num_sg) ? s_idx[lane] : 0xFFFFFFFFu;
        uint tot_min = simd_min(vi);
        if (lane == 0u) s_idx[0] = tot_min;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = s_idx[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
inline float2 msl_two_sum(float a, float b) {
    float s = a + b;
    if (!scar_core_isfinite_f32(s)) {
        return float2(msl_sanitize_f32(s), 0.0f);
    }
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, scar_core_isfinite_f32(e) ? e : 0.0f);
}
inline float2 msl_two_prod(float a, float b) {
    float p = msl_sanitize_f32(a * b);
    float e = (msl_abs_f32(p) < 1.0e37f) ? msl_sanitize_f32(fma(a, b, -p)) : 0.0f;
    return float2(p, e);
}
inline float2 msl_dd_add(float2 a, float2 b) {
    float2 se = msl_two_sum(a.x, b.x);
    float lo  = se.y + (a.y + b.y);
    return msl_two_sum(se.x, scar_core_isfinite_f32(lo) ? lo : 0.0f);
}
inline float2 msl_tg_reduce_sum_dd(
    float2 val,
    threadgroup float* s_red,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    float2 sg = val;
    for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
        float o_hi = simd_shuffle_xor(sg.x, ushort(mask));
        float o_lo = simd_shuffle_xor(sg.y, ushort(mask));
        if ((tid ^ mask) < tg_size) {
            sg = msl_dd_add(sg, float2(o_hi, o_lo));
        }
    }
    uint n_simds = (tg_size + 31u) >> 5u;
    if (lane == 0u) s_red[simd_id] = sg.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 tot = float2(0.0f, 0.0f);
    if (tid == 0u) {
        for (uint s = 0u; s < n_simds; ++s) {
            tot = msl_dd_add(tot, float2(s_red[s], 0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) s_red[simd_id] = sg.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint s = 0u; s < n_simds; ++s) {
            tot = msl_dd_add(tot, float2(s_red[s], 0.0f));
        }
        s_red[0] = tot.x;
        s_red[1] = tot.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 out = float2(s_red[0], s_red[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
#ifdef SCAR_MSL_NEED_INFER_COMMON
/* ============================================================================
 * Shared Inference Helpers & .uscar v2 O(1) Query Kernel (Titan + Qw4; omitted by Codec)
 * ============================================================================ */

inline uint msl_num_simdgroups(uint tg_size) {
    return (tg_size > 0u) ? ((tg_size + 31u) >> 5u) : 1u;
}
inline float msl_tg_reduce_sum(
    float val,
    threadgroup float* s_red,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    float sg     = simd_sum(val);
    if (lane == 0u) s_red[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_simds = (tg_size + 31u) >> 5u;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < n_simds; ++s) tot += s_red[s];
        s_red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}
/* Single-source templated Tsallis-1.5 bisection (shared by msl_tsallis15_tg, msl_tsallis15_dev, & k_frontend_reflex_surprise) */
template <typename ScoresPtr>
inline float msl_tsallis15_bisect_tau_generic(
    ScoresPtr scores,
    threadgroup float* s_red,
    float zmax,
    uint V,
    uint tid,
    uint tg_size
) {
    /* Shift zi = scores[i] - zmax <= 0 and bisect tau in [-2.0, -2.0/sqrt(V)] (immune to 1e20 / FLT_MAX!) */
    float lo = SCAR_TSALLIS15_LO_F32;
    float hi = scar_core_tsallis15_hi_f32(V);
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F32; ++it) {
        float mid = 0.5f * (lo + hi);
        float psum = 0.0f;
        for (ulong i = ulong(tid); i < ulong(V); i += ulong(tg_size)) {
            float zi = max(msl_sanitize_f32(scores[uint(i)]) - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
            float d = 0.5f * (zi - mid);
            if (d > 0.0f) psum += d * d;
        }
        float tot_psum = msl_tg_reduce_sum(psum, s_red, tid, tg_size);
        if (tot_psum > 1.0f) lo = mid;
        else hi = mid;
    }
    return 0.5f * (lo + hi);
}
template <typename ScoresPtr, typename ProbsPtr>
inline float msl_tsallis15_probs_generic(
    ScoresPtr scores,
    ProbsPtr probs,
    threadgroup float* s_red,
    float zmax,
    uint V,
    uint tid,
    uint tg_size
) {
    float tau = msl_tsallis15_bisect_tau_generic(scores, s_red, zmax, V, tid, tg_size);
    /* Pass 1 is strictly read-only on scores[] so scores == probs (in-place!) is 0.0-ULP safe with 0 extra barriers! */
    float lsum = 0.0f;
    for (uint i = tid; i < V; i += tg_size) {
        float zi = max(msl_sanitize_f32(scores[i]) - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
        float d = 0.5f * (zi - tau);
        if (d > 0.0f) lsum += d * d;
    }
    float p_tot = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    if (p_tot > SCAR_TSALLIS15_PSUM_EPS_F32) {
        float inv_p = 1.0f / p_tot;
        for (uint i = tid; i < V; i += tg_size) {
            float zi = max(msl_sanitize_f32(scores[i]) - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
            float d = 0.5f * (zi - tau);
            float p = (d > 0.0f) ? (d * d) : 0.0f;
            probs[i] = p * inv_p;
        }
    } else {
        float ltie = 0.0f;
        for (uint i = tid; i < V; i += tg_size) {
            if (msl_sanitize_f32(scores[i]) == zmax) ltie += 1.0f;
        }
        float n_tie = msl_tg_reduce_sum(ltie, s_red, tid, tg_size);
        float u = 1.0f / ((n_tie > 0.0f) ? n_tie : float(max(V, 1u)));
        for (uint i = tid; i < V; i += tg_size) {
            probs[i] = ((n_tie <= 0.0f) || (msl_sanitize_f32(scores[i]) == zmax)) ? u : 0.0f;
        }
    }
    return tau;
}
inline float msl_tsallis15_tg(
    threadgroup const float* s_scores,
    threadgroup float* s_probs,
    threadgroup float* s_red,
    uint V,
    uint tid,
    uint tg_size
) {
    float lmax = -SCAR_FLT_MAX_F32;
    for (uint i = tid; i < V; i += tg_size) {
        float z = msl_sanitize_f32(s_scores[i]);
        if (z > lmax) lmax = z;
    }
    float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
    float tau = msl_tsallis15_probs_generic(s_scores, s_probs, s_red, zmax, V, tid, tg_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return clamp(zmax + tau, -SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32);
}
inline void msl_tsallis15_dev(
    device const float* d_scores,
    device float*       d_probs,
    threadgroup float*  s_red,
    float zmax,
    uint V,
    uint tid,
    uint tg_size
) {
    (void)msl_tsallis15_probs_generic(d_scores, d_probs, s_red, zmax, V, tid, tg_size);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}
/* Single-source parallel tile-CDF step for Tsallis-1.5 + Noble-8 QMC selection (safe for all tg_size <= 1024). */
inline void msl_tg_cdf_tile_step(
    float pv_in,
    uint v,
    uint V,
    float u,
    thread float& run_cdf,
    thread uint&  chosen_v,
    thread uint&  last_nz,
    thread uint&  have_nz,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    uint tid,
    uint tg_size
) {
    uint n_sg   = (tg_size + 31u) >> 5u;
    uint lane   = tid & 31u;
    uint sg_id  = tid >> 5u;
    uint sg_end = min(31u, tg_size - 1u - (sg_id << 5u));
    float pv    = (v < V && scar_core_isfinite_f32(pv_in) && pv_in > 0.0f) ? pv_in : 0.0f;

    float w_inc = simd_prefix_inclusive_sum(pv);
    if (lane == sg_end) s_red[sg_id] = w_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    if (tid == 0u) {
        for (uint s = 0u; s < n_sg; ++s) {
            float cur = s_red[s];
            s_red[s] = acc;
            acc += cur;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_off = s_red[sg_id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) s_red[0] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tile_tot = s_red[0];

    float my_cdf = run_cdf + sg_off + w_inc;
    uint cand = (chosen_v == 0xFFFFFFFFu && v < V && pv > 0.0f && my_cdf >= u) ? v : 0xFFFFFFFFu;
    uint first_hit = msl_tg_reduce_min_uint(cand, s_idx, tid, tg_size);
    if (chosen_v == 0xFFFFFFFFu && first_hit != 0xFFFFFFFFu) {
        chosen_v = first_hit;
    }
    uint nz_cand = (v < V && pv > 0.0f) ? (v + 1u) : 0u;
    uint nz_max  = msl_tg_reduce_max_uint(nz_cand, s_idx, tid, tg_size);
    if (nz_max > 0u) {
        last_nz = nz_max - 1u;
        have_nz = 1u;
    }
    run_cdf += tile_tot;
}
/* Post-Transformer parallel Tsallis-1.5 + Noble-8 QMC 128-bit sparse-cap CDF selector (zero greedy argmax).
 * Templated over ProbsPtr so both device-memory full-vocab and threadgroup-SRAM candidate paths share 1 source. */
template<typename ProbsPtr>
inline uint msl_tg_tsallis15_select_qmc_generic(
    ProbsPtr probs,
    uint v_lo,
    uint V,
    float u_qmc,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    uint tid,
    uint tg_size
) {
    if (V <= v_lo) return 0u;
    float u = scar_core_clamp_qmc_u01_f32(u_qmc);

    float run_cdf = 0.0f;
    uint chosen_v = 0xFFFFFFFFu;
    uint last_nz  = v_lo;
    uint have_nz  = 0u;
    uint span     = V - v_lo;
    uint n_tiles  = ((span - 1u) / tg_size) + 1u;

    for (uint t = 0u; t < n_tiles; ++t) {
        ulong off64 = ulong(t) * ulong(tg_size) + ulong(tid);
        bool in_rng = (off64 < ulong(span));
        uint v   = in_rng ? (v_lo + uint(off64)) : V;
        float pv = in_rng ? probs[v] : 0.0f;
        msl_tg_cdf_tile_step(pv, v, V, u, run_cdf, chosen_v, last_nz, have_nz, s_red, s_idx, tid, tg_size);
    }
    if (chosen_v != 0xFFFFFFFFu) return chosen_v;
    return (have_nz != 0u) ? last_nz : v_lo;
}
inline uint msl_tg_tsallis15_select_qmc_u32(
    device const float* probs,
    uint v_lo,
    uint V,
    float u_qmc,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    uint tid,
    uint tg_size
) {
    return msl_tg_tsallis15_select_qmc_generic(probs, v_lo, V, u_qmc, s_red, s_idx, tid, tg_size);
}
/* Single-source zero-SRAM Top-8 insertion & cooperative margin helpers
 * (shared by msl_apply_cap_gain_and_zmax_dev, k_qw4_tsallis15_stage1, and msl_top8_margin_tg_top8). */
inline void msl_top8_insert_f32(
    thread float loc_val[SCAR_CAP_MARGIN_TOP_K],
    thread uint& loc_cnt,
    float        cv
) {
    if (cv > loc_val[SCAR_CAP_MARGIN_TOP_K - 1u]) {
        uint pos = SCAR_CAP_MARGIN_TOP_K - 1u;
        while (pos > 0u && cv > loc_val[pos - 1u]) {
            loc_val[pos] = loc_val[pos - 1u];
            --pos;
        }
        loc_val[pos] = cv;
    }
    if (loc_cnt < SCAR_CAP_MARGIN_TOP_K) ++loc_cnt;
}
inline float msl_top8_extract_margin_f32(
    thread const float loc_val[SCAR_CAP_MARGIN_TOP_K],
    uint               loc_cnt,
    uint               k_cap,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    uint               tid,
    uint               tg_size
) {
    k_cap   = min(k_cap, SCAR_CAP_MARGIN_TOP_K);
    loc_cnt = min(loc_cnt, SCAR_CAP_MARGIN_TOP_K);
    if (k_cap <= 1u) return 0.0f;
    uint cur = 0u;
    float top0 = 0.0f;
    float half_acc = 0.0f;
    for (uint j = 0u; j < k_cap; ++j) {
        float cand_v = (cur < loc_cnt) ? loc_val[cur] : -SCAR_FLT_MAX_F32;
        float best_v = msl_tg_reduce_max(cand_v, s_red, tid, tg_size);
        uint  cand_t = (cur < loc_cnt && cand_v == best_v) ? tid : 0xFFFFFFFFu;
        uint  win_t  = msl_tg_reduce_min_uint(cand_t, s_idx, tid, tg_size);
        if (win_t == 0xFFFFFFFFu) return 0.0f;
        if (tid == win_t) ++cur;
        if (j == 0u) top0 = best_v;
        else half_acc += scar_core_top8_margin_term_f32(top0, best_v, k_cap);
    }
    return scar_core_top8_margin_finish_f32(half_acc);
}

/* Shared .uscar v2 O(1) E8 Query Helpers & Kernel (Titan + Qw4) */

using ScarMslUscarQueryParams  = ScarGpuUscarQueryParams;
using ScarMslUScarBucketDir    = ScarGpuUScarBucketDir;
using ScarMslUScarMeta         = ScarGpuUScarMeta;
inline void msl_pow2_scales_from_amax_2e(
    float amax,
    thread float& out_s1,
    thread float& out_s2,
    thread float& out_inv_s1,
    thread float& out_inv_s2,
    thread int& out_exp,
    thread int& out_is_zero
) {
    scar_core_pow2_scales_from_amax_2e(amax, &out_s1, &out_s2, &out_inv_s1, &out_inv_s2, &out_exp, &out_is_zero);
}
inline float msl_c1_cap_resonance(float cos_sim, float kappa) {
    return scar_core_c1_cap_resonance(cos_sim, kappa);
}
inline float msl_rademacher0(uint idx) {
    return scar_core_rademacher0_sign(idx);
}
/* Hardware 32-lane SIMD-group normalized FWHT-64 ((1/8) * H_64 * x, prescale-safe at +-FLT_MAX) */
inline void msl_fwht64_simd32_norm(thread float& v0, thread float& v1, uint lane) {
    v0 = msl_sanitize_f32(v0);
    v1 = msl_sanitize_f32(v1);
    float smax = simd_max(max(msl_abs_f32(v0), msl_abs_f32(v1)));
    bool prescale = (smax > SCAR_FWHT64_PRESCALE_THRESH_F32);
    if (prescale) {
        v0 *= SCAR_FWHT64_PRESCALE_DOWN;
        v1 *= SCAR_FWHT64_PRESCALE_DOWN;
    }
    {
        float a = v0 + v1;
        float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(mask));
        float p1 = simd_shuffle_xor(v1, ushort(mask));
        if ((lane & mask) == 0u) {
            v0 = v0 + p0;
            v1 = v1 + p1;
        } else {
            v0 = p0 - v0;
            v1 = p1 - v1;
        }
    }
    if (prescale) {
        v0 = msl_sanitize_f32(clamp(v0, -SCAR_FWHT64_CLAMP_PRE8_F32, SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP);
        v1 = msl_sanitize_f32(clamp(v1, -SCAR_FWHT64_CLAMP_PRE8_F32, SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP);
    } else {
        v0 *= SCAR_FWHT64_NORM_SCALE;
        v1 *= SCAR_FWHT64_NORM_SCALE;
    }
}
/* Single-source 1-pass 2^E safe state cosine (device memory, falls back to 2^E scale only on extremes;
 * optional u_s1/u_s2/u_shift_e/u_inv normalize non-unit u_unit in-flight FTZ-safely for Law-7 scale invariance). */
inline float msl_safe_state_cos_dev(
    device const float* u_unit,
    device const float* k_vec,
    threadgroup float*  s_red,
    uint D,
    uint tid,
    uint tg_size,
    float u_s1 = 1.0f,
    float u_s2 = 1.0f,
    float u_inv = 1.0f,
    int   u_shift_e = 0
) {
    float loc_max = 0.0f;
    float loc_dp  = 0.0f;
    float loc_n2  = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float uv = msl_scale_2e_ftz_safe(u_unit[c], u_s1, u_s2, u_shift_e) * u_inv;
        float kv = msl_sanitize_f32(k_vec[c]);
        float av = msl_abs_f32(kv);
        if (av > loc_max) loc_max = av;
        loc_dp += uv * kv;
        loc_n2 += kv * kv;
    }
    float amax = msl_tg_reduce_max(loc_max, s_red, tid, tg_size);
    if (amax <= 0.0f) return 0.0f;
    if (amax >= SCAR_STATE_UNIT_AMAX_LO_F32 && amax <= SCAR_STATE_UNIT_AMAX_HI_F32) {
        float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
        float n2 = msl_tg_reduce_sum(loc_n2, s_red, tid, tg_size);
        if (scar_core_isfinite_f32(dp) && scar_core_isfinite_f32(n2) && n2 >= SCAR_STATE_UNIT_N2_MIN_F32) {
            return msl_sanitize_f32(dp * rsqrt(n2));
        }
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float sc_dp = 0.0f, sc_n2 = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float kv = (msl_sanitize_f32(k_vec[c]) * s1) * s2;
        float uv = msl_scale_2e_ftz_safe(u_unit[c], u_s1, u_s2, u_shift_e) * u_inv;
        sc_dp += uv * kv;
        sc_n2 += kv * kv;
    }
    float dp = msl_tg_reduce_sum(sc_dp, s_red, tid, tg_size);
    float n2 = msl_tg_reduce_sum(sc_n2, s_red, tid, tg_size);
    return (n2 > SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
}
/* Single-source 1-pass 2^E safe state dot product (device memory, falls back to 2^E scale only on extremes;
 * optional u_s1/u_s2/u_shift_e/u_inv normalize non-unit u_unit in-flight FTZ-safely for Law-7 scale invariance). */
inline float msl_safe_state_dot_dev(
    device const float* u_unit,
    device const float* v_vec,
    threadgroup float*  s_red,
    uint D,
    uint tid,
    uint tg_size,
    float u_s1 = 1.0f,
    float u_s2 = 1.0f,
    float u_inv = 1.0f,
    int   u_shift_e = 0
) {
    float loc_max = 0.0f;
    float loc_dp  = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float uv = msl_scale_2e_ftz_safe(u_unit[c], u_s1, u_s2, u_shift_e) * u_inv;
        float vv = msl_sanitize_f32(v_vec[c]);
        float av = msl_abs_f32(vv);
        if (av > loc_max) loc_max = av;
        loc_dp += uv * vv;
    }
    float amax = msl_tg_reduce_max(loc_max, s_red, tid, tg_size);
    if (amax <= 0.0f) return 0.0f;
    if (amax <= SCAR_SAT_FP32_AMAX_FALLBACK_F32) {
        float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
        if (scar_core_isfinite_f32(dp)) {
            return msl_sanitize_f32(dp);
        }
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float sc_dp = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float vv = (msl_sanitize_f32(v_vec[c]) * s1) * s2;
        float uv = msl_scale_2e_ftz_safe(u_unit[c], u_s1, u_s2, u_shift_e) * u_inv;
        sc_dp += uv * vv;
    }
    float dp = msl_tg_reduce_sum(sc_dp, s_red, tid, tg_size);
    return msl_sanitize_f32((msl_sanitize_f32(dp * inv_s1)) * inv_s2);
}

/* Single-source 64-float Rademacher + normalized FWHT-64 SIMD32 load/store tile helper (optional FTZ-safe 2^E prescale). */
inline void msl_fwht64_load_norm_simd32(
    device const float* src,
    uint src_base,
    threadgroup float* dst,
    uint dst_base,
    uint simd_lane,
    float s1 = 1.0f,
    float s2 = 1.0f,
    int   shift_e = 0
) {
    uint c0 = src_base + 2u * simd_lane;
    uint c1 = c0 + 1u;
    float rv0 = msl_scale_2e_ftz_safe(src[c0], s1, s2, shift_e) * msl_rademacher0(c0 & 63u);
    float rv1 = msl_scale_2e_ftz_safe(src[c1], s1, s2, shift_e) * msl_rademacher0(c1 & 63u);
    msl_fwht64_simd32_norm(rv0, rv1, simd_lane);
    dst[dst_base + 2u * simd_lane]      = rv0;
    dst[dst_base + 2u * simd_lane + 1u] = rv1;
}
/* Single-source 8-wide E8 octad dot-product helper over threadgroup or FTZ-safe 2^E-scaled device source. */
template <bool SanitizeSrc, typename SrcPtr>
inline float msl_e8_octad_dot8_generic(
    SrcPtr src,
    uint base_r,
    device const float* cell,
    float s1 = 1.0f,
    float s2 = 1.0f,
    int   shift_e = 0
) {
    float acc = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        float sv = SanitizeSrc ? msl_scale_2e_ftz_safe(src[base_r + k], s1, s2, shift_e) : src[base_r + k];
        acc += sv * cell[k];
    }
    return acc;
}
#define SCAR_MSL_USCAR_MAX_SG    16u
#define SCAR_MSL_USCAR_BKT_WORDS (SCAR_MSL_USCAR_MAX_SG * SCAR_USCAR_TOP_M_MAX)

/* Single-source O(1) .uscar v2 cartridge query helper shared by k_scache_bus_o1_scan & k_uscar_v2_query_o1.
 * Wave L2 (L-A/R2): GPU uscar_byte_len bounds guard, Law-1/Law-3 dim+SIMD32 entry guard, AGX FTZ-immune 2^E
 * scale-invariant unit cosine routing (down to 2^-149), empty-bucket skip, exact n2_int E8 cosine, and
 * Tsallis-1.5 multi-probe up to SCAR_USCAR_TOP_M_MAX (6).
 * Accumulates cartridge recall into out_bus[0..Db-1] (+=) and returns 1u iff any matched cartridge yielded non-zero recall. */
template <typename OutBusPtr>
inline uint msl_uscar_v2_query_row_o1(
    device const float* hwp,
    device const uchar* uscar_mmap_base,
    device const float* lut_e8_global,
    uint Dw,
    uint Db,
    uint uscar_num_buckets,
    uint uscar_max_leaf_cap,
    uint uscar_num_cartridges,
    uint uscar_top_m,
    ulong uscar_byte_len,
    OutBusPtr           out_bus,
    threadgroup float*  s_rot,    /* [>= min(Dw, 4096)] (64*active_simd_groups <= 1024 when Dw > 4096) */
    threadgroup float*  s_alpha,  /* [256] (>= SCAR_MSL_USCAR_BKT_WORDS = 96) */
    threadgroup uint*   s_ctrl_u, /* [SCAR_USCAR_CTRL_WORDS] */
    threadgroup uint*   s_bkt_u,  /* [SCAR_MSL_USCAR_BKT_WORDS = 96] pure uint (zero FP32 subnormal FTZ!) */
    threadgroup float*  s_red,    /* [32] */
    uint tid,
    uint tg_size
) {
    if (uscar_num_cartridges == 0u || uscar_num_buckets == 0u || Dw == 0u || (Dw & 7u) != 0u ||
        Dw > 65535u || Db == 0u || Db > 65535u || uscar_max_leaf_cap == 0u || uscar_max_leaf_cap > 64u ||
        uscar_byte_len < 64UL || tg_size < 32u || (tg_size & 31u) != 0u) {
        return 0u;
    }
    /* Integer IEEE-754 bit-max + bit-level 2^E scale extractor: 100% Apple Silicon AGX DAZ/FTZ-immune (down to 2^-149). */
    uint loc_amax_u = 0u;
    for (uint c = tid; c < Dw; c += tg_size) {
        uint ab = as_type<uint>(msl_sanitize_f32(hwp[c])) & 0x7FFFFFFFu;
        if (ab > loc_amax_u) loc_amax_u = ab;
    }
    uint hw_amax_u = msl_tg_reduce_max_uint(loc_amax_u, s_bkt_u, tid, tg_size);
    if (hw_amax_u == 0u) {
        return 0u;
    }
    float hw_s1 = 1.0f, hw_s2 = 1.0f, hw_inv1 = 1.0f, hw_inv2 = 1.0f;
    int   hw_exp = 0, hw_isz = 0;
    msl_pow2_scales_from_amax_bits_2e(hw_amax_u, hw_s1, hw_s2, hw_inv1, hw_inv2, hw_exp, hw_isz);
    if (hw_isz != 0) {
        return 0u;
    }
    int hw_shift_e = -hw_exp;
    float loc_sq = 0.0f;
    for (uint c = tid; c < Dw; c += tg_size) {
        float vs = msl_scale_2e_ftz_safe(hwp[c], hw_s1, hw_s2, hw_shift_e);
        loc_sq += vs * vs;
    }
    float hw_sq = msl_tg_reduce_sum(loc_sq, s_red, tid, tg_size);
    if (!(hw_sq > 0.0f)) {
        return 0u;
    }
    float inv_hw_scaled = rsqrt(hw_sq);

    ulong dir_off  = *(device const ulong*)(uscar_mmap_base + ulong(SCAR_USCAR_HDR_DIR_OFFSET_BYTE));
    ulong meta_off = *(device const ulong*)(uscar_mmap_base + ulong(SCAR_USCAR_HDR_META_OFFSET_BYTE));
    ulong dir_bytes  = ulong(uscar_num_buckets) * ulong(sizeof(ScarMslUScarBucketDir));
    ulong meta_bytes = ulong(uscar_num_cartridges) * ulong(sizeof(ScarMslUScarMeta));
    if (scar_core_uscar_range_ok_u64(dir_off, dir_bytes, uscar_byte_len, 7UL) == 0 ||
        scar_core_uscar_range_ok_u64(meta_off, meta_bytes, uscar_byte_len, 7UL) == 0) {
        return 0u;
    }
    device const ScarMslUScarBucketDir* bdirs = (device const ScarMslUScarBucketDir*)(uscar_mmap_base + dir_off);
    device const ScarMslUScarMeta* metas      = (device const ScarMslUScarMeta*)(uscar_mmap_base + meta_off);

    uint num_simd_groups = msl_num_simdgroups(tg_size);
    uint active_simd_groups = (num_simd_groups < SCAR_MSL_USCAR_MAX_SG) ? num_simd_groups : SCAR_MSL_USCAR_MAX_SG;
    uint simd_lane = tid & 31u;
    uint simd_id   = tid >> 5u;
    if (Dw <= SCAR_USCAR_SROT_CAP) {
        if ((Dw & 63u) == 0u) {
            for (uint blk = simd_id; blk < (Dw / 64u); blk += num_simd_groups) {
                uint base_c = blk * 64u;
                msl_fwht64_load_norm_simd32(hwp, base_c, s_rot, base_c, simd_lane, hw_s1, hw_s2, hw_shift_e);
            }
        } else {
            for (uint c = tid; c < Dw; c += tg_size) {
                s_rot[c] = msl_scale_2e_ftz_safe(hwp[c], hw_s1, hw_s2, hw_shift_e);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint top_m = clamp(uscar_top_m == 0u ? 1u : uscar_top_m, 1u, min(SCAR_USCAR_TOP_M_MAX, uscar_num_buckets));
    uint e8_grps = Dw / 8u;
    {
        /* Wave L2 (L-A): Cooperative SIMD-group Level-1 E8 exact-cosine routing over active buckets only + Tsallis-1.5 multi-probe */
        uint  my_tb[SCAR_USCAR_TOP_M_MAX];
        float my_ts[SCAR_USCAR_TOP_M_MAX];
        uint  my_k = 0u;
        for (uint m = 0u; m < SCAR_USCAR_TOP_M_MAX; ++m) {
            my_tb[m] = 0xFFFFFFFFu;
            my_ts[m] = -SCAR_FLT_MAX_F32;
        }
        if (simd_id < active_simd_groups) {
            for (uint ub = simd_id; ub < uscar_num_buckets; ub += active_simd_groups) {
                ScarMslUScarBucketDir bd_l1 = bdirs[ub];
                if (bd_l1.active_count == 0u || bd_l1.leaf_count == 0u) continue;
                if (scar_core_uscar_range_ok_u64(bd_l1.centroid_e8_off, ulong(e8_grps), uscar_byte_len, 0UL) == 0) continue;
                device const uchar* cent_e8 = uscar_mmap_base + bd_l1.centroid_e8_off;
                float lane_dot = 0.0f;
                uint  lane_n2  = 0u;
                if (Dw <= SCAR_USCAR_SROT_CAP) {
                    for (uint g = simd_lane; g < e8_grps; g += 32u) {
                        uchar cd = cent_e8[g];
                        if (cd == 0u) continue;
                        device const float* cell = lut_e8_global + uint(cd) * 8u;
                        lane_dot += msl_e8_octad_dot8_generic<false>(s_rot, g * 8u, cell);
                        lane_n2  += scar_core_uscar_e8_code_n2_u32(uint(cd));
                    }
                } else if ((Dw & 63u) == 0u) {
                    threadgroup float* my_tile = s_rot + simd_id * 64u;
                    uint n_blk64 = Dw / 64u;
                    for (uint blk = 0u; blk < n_blk64; ++blk) {
                        msl_fwht64_load_norm_simd32(hwp, blk * 64u, my_tile, 0u, simd_lane, hw_s1, hw_s2, hw_shift_e);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (simd_lane < 8u) {
                            uint g = blk * 8u + simd_lane;
                            uchar cd = cent_e8[g];
                            if (cd != 0u) {
                                device const float* cell = lut_e8_global + uint(cd) * 8u;
                                lane_dot += msl_e8_octad_dot8_generic<false>(my_tile, simd_lane * 8u, cell);
                                lane_n2  += scar_core_uscar_e8_code_n2_u32(uint(cd));
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    for (uint g = simd_lane; g < e8_grps; g += 32u) {
                        uchar cd = cent_e8[g];
                        if (cd == 0u) continue;
                        device const float* cell = lut_e8_global + uint(cd) * 8u;
                        lane_dot += msl_e8_octad_dot8_generic<true>(hwp, g * 8u, cell, hw_s1, hw_s2, hw_shift_e);
                        lane_n2  += scar_core_uscar_e8_code_n2_u32(uint(cd));
                    }
                }
                float dot_c  = simd_sum(lane_dot) * inv_hw_scaled;
                uint  n2_int = simd_sum(lane_n2);
                if (simd_lane == 0u) {
                    float cos_c = scar_core_uscar_e8_cos_from_dot_f32(dot_c, n2_int);
                    scar_core_uscar_bkt_topk_insert(my_tb, my_ts, &my_k, top_m, ub, cos_c);
                }
            }
        }
        if (simd_lane == 0u && simd_id < SCAR_MSL_USCAR_MAX_SG) {
            uint base_off = simd_id * SCAR_USCAR_TOP_M_MAX;
            for (uint m = 0u; m < SCAR_USCAR_TOP_M_MAX; ++m) {
                s_alpha[base_off + m] = my_ts[m];
                s_bkt_u[base_off + m] = my_tb[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint  tb[SCAR_USCAR_TOP_M_MAX];
            float ts[SCAR_USCAR_TOP_M_MAX];
            uint  tk = 0u;
            for (uint m = 0u; m < SCAR_USCAR_TOP_M_MAX; ++m) {
                tb[m] = 0xFFFFFFFFu;
                ts[m] = -SCAR_FLT_MAX_F32;
            }
            uint n_cands = active_simd_groups * SCAR_USCAR_TOP_M_MAX;
            for (uint ci = 0u; ci < n_cands; ++ci) {
                uint cb = s_bkt_u[ci];
                if (cb == 0xFFFFFFFFu) continue;
                scar_core_uscar_bkt_topk_insert(tb, ts, &tk, top_m, cb, s_alpha[ci]);
            }
            uint pmask = scar_core_uscar_bkt_tsallis_mask_u32(ts, tk);
            for (uint m = 0u; m < SCAR_USCAR_TOP_M_MAX; ++m) {
                s_ctrl_u[m] = (m < tk && (pmask & (1u << m)) != 0u) ? tb[m] : 0xFFFFFFFFu;
            }
            s_ctrl_u[SCAR_USCAR_CTRL_HIT_IDX] = 0u; /* row_hit accumulator */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong poles_bytes = ulong(uscar_max_leaf_cap) * ulong(Dw) * 4UL;
    ulong gains_bytes = ulong(uscar_max_leaf_cap) * 8UL;
    for (uint mi = 0u; mi < top_m; ++mi) {
        uint ub = s_ctrl_u[mi];
        if (ub == 0xFFFFFFFFu || ub >= uscar_num_buckets) continue;
        ScarMslUScarBucketDir bd = bdirs[ub];
        if (bd.active_count == 0u || bd.leaf_count == 0u) continue;
        if (scar_core_uscar_range_ok_u64(bd.poles_block_off, poles_bytes, uscar_byte_len, 3UL) == 0 ||
            scar_core_uscar_range_ok_u64(bd.dual_poles_off,  poles_bytes, uscar_byte_len, 3UL) == 0 ||
            scar_core_uscar_range_ok_u64(bd.self_gain_off,   gains_bytes, uscar_byte_len, 3UL) == 0) {
            continue;
        }
        device const float* poles_blk = (device const float*)(uscar_mmap_base + bd.poles_block_off);
        device const float* dual_blk  = (device const float*)(uscar_mmap_base + bd.dual_poles_off);
        device const float* sgain_blk = (device const float*)(uscar_mmap_base + bd.self_gain_off);
        device const uint*  slot_ids  = (device const uint*)(sgain_blk + uscar_max_leaf_cap);

        uint l_cnt = min(bd.leaf_count, uscar_max_leaf_cap);
        for (uint lf = 0u; lf < l_cnt; ++lf) {
            float sg = msl_sanitize_f32(sgain_blk[lf]);
            if (sg <= 0.0f) continue;
            uint cid = slot_ids[lf];
            if (cid >= uscar_num_cartridges) continue;
            ScarMslUScarMeta cm = metas[cid];
            if ((cm.flags & SCAR_USCAR_FLAG_WIPED_0X00) != 0u || cm.r_eff == 0u) continue;
            ulong a_bytes = ulong(cm.r_eff) * ulong(Dw) * 4UL;
            ulong b_bytes = ulong(Db) * ulong(cm.r_eff) * 4UL;
            if (scar_core_uscar_range_ok_u64(cm.a_off, a_bytes, uscar_byte_len, 3UL) == 0 ||
                scar_core_uscar_range_ok_u64(cm.b_off, b_bytes, uscar_byte_len, 3UL) == 0) {
                continue;
            }

            /* Wave 4 + Wave L2: Cooperative 1-pass coalesced FTZ-safe unit-norm leaf cosine + early-exit before dual_blk! */
            float raw_cos = msl_safe_state_cos_dev(hwp, poles_blk + ulong(lf) * ulong(Dw), s_red, Dw, tid, tg_size, hw_s1, hw_s2, inv_hw_scaled, hw_shift_e);
            float cap_g   = msl_c1_cap_resonance(raw_cos, cm.horizon_kappa);
            float gate_u  = 0.0f;
            if (cap_g > 0.0f) {
                float dual_coord   = msl_safe_state_dot_dev(hwp, dual_blk + ulong(lf) * ulong(Dw), s_red, Dw, tid, tg_size, hw_s1, hw_s2, inv_hw_scaled, hw_shift_e);
                float clamped_dual = scar_core_biorth_clamp_dual_f32(dual_coord / sg);
                gate_u = cap_g * clamped_dual;
            }
            if (gate_u > 0.0f) {
                uint r_eff = uint(cm.r_eff);
                device const float* a_mat = (device const float*)(uscar_mmap_base + cm.a_off);
                device const float* b_mat = (device const float*)(uscar_mmap_base + cm.b_off);
                for (uint r_base = 0u; r_base < r_eff; r_base += 256u) {
                    uint r_cnt = min(256u, r_eff - r_base);
                    /* Wave 4 + Wave L2: Cooperative SIMD-group coalesced FTZ-safe unit-norm A projection */
                    for (uint rl_idx = simd_id; rl_idx < r_cnt; rl_idx += num_simd_groups) {
                        uint r = r_base + rl_idx;
                        device const float* a_row = a_mat + ulong(r) * ulong(Dw);
                        float l_max = 0.0f;
                        float l_dp  = 0.0f;
                        for (uint c = simd_lane; c < Dw; c += 32u) {
                            float hv = msl_scale_2e_ftz_safe(hwp[c], hw_s1, hw_s2, hw_shift_e) * inv_hw_scaled;
                            float av = msl_sanitize_f32(a_row[c]);
                            float aa = msl_abs_f32(av);
                            if (aa > l_max) l_max = aa;
                            l_dp += hv * av;
                        }
                        float r_amax = simd_max(l_max);
                        float pr = 0.0f;
                        if (r_amax > 0.0f) {
                            if (r_amax <= SCAR_SAT_FP32_AMAX_FALLBACK_F32) {
                                float dp = simd_sum(l_dp);
                                if (scar_core_isfinite_f32(dp)) {
                                    pr = msl_sanitize_f32(dp);
                                } else {
                                    r_amax = SCAR_SAT_FP32_AMAX_FALLBACK_F32 * 2.0f;
                                }
                            }
                            if (r_amax > SCAR_SAT_FP32_AMAX_FALLBACK_F32) {
                                float s1, s2, inv_s1, inv_s2;
                                int e_exp, is_z;
                                msl_pow2_scales_from_amax_2e(r_amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
                                if (is_z == 0) {
                                    float sc_dp = 0.0f;
                                    for (uint c = simd_lane; c < Dw; c += 32u) {
                                        float hv = msl_scale_2e_ftz_safe(hwp[c], hw_s1, hw_s2, hw_shift_e) * inv_hw_scaled;
                                        float av = (msl_sanitize_f32(a_row[c]) * s1) * s2;
                                        sc_dp += hv * av;
                                    }
                                    float dp = simd_sum(sc_dp);
                                    pr = msl_sanitize_f32((msl_sanitize_f32(dp * inv_s1)) * inv_s2);
                                }
                            }
                        }
                        if (simd_lane == 0u) {
                            s_alpha[rl_idx] = msl_sanitize_f32(gate_u * pr);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float local_nz = 0.0f;
                    for (uint d = tid; d < Db; d += tg_size) {
                        float inj = 0.0f;
                        for (uint rl_idx = 0u; rl_idx < r_cnt; ++rl_idx) {
                            float sa = s_alpha[rl_idx];
                            if (sa != 0.0f) {
                                inj = msl_sanitize_f32(inj + msl_sanitize_f32(msl_sanitize_f32(b_mat[ulong(d) * ulong(r_eff) + ulong(r_base + rl_idx)]) * sa));
                            }
                        }
                        if (inj != 0.0f) {
                            local_nz = 1.0f;
                            out_bus[d] = msl_sanitize_f32(out_bus[d] + inj);
                        }
                    }
                    float any_nz = msl_tg_reduce_max(local_nz, s_red, tid, tg_size);
                    if (tid == 0u && any_nz > 0.0f) {
                        s_ctrl_u[SCAR_USCAR_CTRL_HIT_IDX] = 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }
        }
    }
    return s_ctrl_u[SCAR_USCAR_CTRL_HIT_IDX];
}
/* Kernel 4d: Standalone Batched Zero-Copy .uscar v2 O(1) Query Kernel (arbitrary Dw, optional hit counter) */
kernel void k_uscar_v2_query_o1(
    constant ScarMslUscarQueryParams& up       [[buffer(0)]],
    device const float* h_world                [[buffer(1)]], /* [n_rows, d_world] */
    device const float* lut_e8_global          [[buffer(2)]], /* [256 * 8] */
    device const uchar* uscar_mmap_base        [[buffer(3)]],
    device float*       out_bus_delta          [[buffer(4)]], /* [n_rows, d_bus] */
    device atomic_uint* d_uscar_hits           [[buffer(5)]], /* incremented iff up.count_hits != 0 */
    uint row                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (row >= up.n_rows) return;
    uint Dw = up.d_world;
    uint Db = up.d_bus;

    /* ~17.55 KiB SRAM total (supports d_world <= 4096 well under 32 KiB limit) */
    threadgroup float s_rot[SCAR_USCAR_SROT_CAP];
    threadgroup float s_alpha[256];
    threadgroup uint  s_ctrl_u[SCAR_USCAR_CTRL_WORDS];
    threadgroup uint  s_bkt_u[SCAR_MSL_USCAR_BKT_WORDS];
    threadgroup float s_red[32];

    device const float* hwp = h_world       + ulong(row) * ulong(Dw);
    device float*       out = out_bus_delta + ulong(row) * ulong(Db);
    for (uint d = tid; d < Db; d += tg_size) out[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint hit = msl_uscar_v2_query_row_o1(
        hwp, uscar_mmap_base, lut_e8_global, Dw, Db,
        up.uscar_num_buckets, up.uscar_max_leaf_cap, up.uscar_num_cartridges, up.uscar_top_m,
        up.uscar_byte_len,
        out, s_rot, s_alpha, s_ctrl_u, s_bkt_u, s_red, tid, tg_size
    );
    if (tid == 0u && up.count_hits != 0u && hit != 0u) {
        atomic_fetch_add_explicit(d_uscar_hits, 1u, memory_order_relaxed);
    }
}
#undef SCAR_MSL_NEED_INFER_COMMON
#endif /* SCAR_MSL_NEED_INFER_COMMON */

#endif /* SCAR_METAL_COMMON_METAL_INC */

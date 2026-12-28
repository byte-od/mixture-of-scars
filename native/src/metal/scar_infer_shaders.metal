/*
 * native/src/metal/scar_infer_shaders.metal
 *
 * Sovereign Apple Metal Shading Language (MSL) Crystal-Only Inference Kernels
 * 100% Mathematically Aligned with C99 Reference (scar_engine_cpu.c) & CUDA Titan:
 *   1. FTZ-Immune IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Scaling & Unit Sphere Projection
 *   2. Canonical Gosset E8 [256][8] (1.000 bpw + 0x00 Vacuum + H_8 Shell) + 2-bit Ternary Scars
 *   3. Hardware simd_shuffle_xor FWHT-64 & Reversible Rank-1 Block-64 Cayley Harmonic Mixer
 *   4. Single-Pass Causal ByteShockFrontEnd + Physical F2 CSR Prefix-Scan (T -> T_pulsos)
 *   5. Epistemic S1 / S2 / Gate G0 Partition writing Hardware MTLDispatchThreadgroupsIndirectArguments
 *   6. Strictly O(1) SCache (Chunkwise WY chunk=64 with gamma_i = 1 - 0.02*beta, Behrens-Scharf,
 *      1-Hop Causal Key Binding, SlidingRing, Cached BiorthogonalDualWheel, USCARv2 O(1) E8 Lookup,
 *      Tri-Compass + GoldenSlice, and Zero-Preserving rsqrt(1 + ||x||^2) Saturation)
 *   7. 2x2 Schur Complement + Strang (r_tile=24) Symplectic Cayley-Woodbury + In-Generator top_k 2-bit MoS
 *   8. Tsallis-1.5 (Entmax-1.5 Zero-Softmax) SphericalCapSimplexHead + 0x00 Vacuum Abstention
 *
 * All kernels strictly obey Apple Silicon's <= 32 KiB (32768 B) threadgroup SRAM ceiling.
 * Zero PyTorch, Zero MPSGraph, Zero BNNS, Zero Autograd, Zero Gaussian, Zero Host Sync.
 */

#include <metal_stdlib>
using namespace metal;

/* ============================================================================
 * 0. Shared Dispatch Parameter Structs (Single-Source from scar_gpu_abi_structs.inc)
 * ============================================================================ */

#include "scar_gpu_abi_structs.inc"

using ScarMslIndirectArgs      = ScarGpuIndirectArgs;
using ScarMslFrontendParams    = ScarGpuFrontendParams;
using ScarMslGemmParams        = ScarGpuGemmParams;
using ScarMslGemmPreMeta       = ScarGpuGemmPreMeta;
using ScarMslBusParams         = ScarGpuBusParams;
using ScarMslFlowPrepParams    = ScarGpuFlowPrepParams;
using ScarMslCayleyMosParams   = ScarGpuCayleyMosParams;
using ScarMslMixerParams       = ScarGpuMixerParams;
using ScarMslHeadParams        = ScarGpuHeadParams;
using ScarMslPoint3DParams     = ScarGpuPoint3DParams;
using ScarMslUscarQueryParams  = ScarGpuUscarQueryParams;
using ScarMslGjCayleyParams    = ScarGpuGjCayleyParams;
using ScarMslGhostJumpParams   = ScarGpuGhostJumpParams;
using ScarMslUScarBucketDir    = ScarGpuUScarBucketDir;
using ScarMslUScarMeta         = ScarGpuUScarMeta;
using ScarMslSci2DGatherParams = ScarGpuSci2DGatherParams;
using ScarMslObliqueProjParams = ScarGpuObliqueProjParams;
using ScarMslSci2DQuantParams  = ScarGpuSci2DQuantParams;
using ScarMslNdSynthParams     = ScarGpuNdSynthParams;
using ScarMslNdProjParams      = ScarGpuNdProjParams;
using ScarMslNd3DSpike         = ScarGpuNd3DSpike;
using ScarMslZarrPatchEntryU64  = ScarGpuZarrPatchEntryU64;
using ScarMslSzr6UnpackParams   = ScarGpuSzr6UnpackParams;
using ScarMslSci2DEncPrepParams = ScarGpuSci2DEncPrepParams;
using ScarMslSci2DEncRecParams  = ScarGpuSci2DEncRecParams;
using ScarMslNdGramParams       = ScarGpuNdGramParams;

/* ============================================================================
 * 1. IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Primitives (FTZ-Immune!)
 * ============================================================================ */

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

inline float msl_sanitize_f32(float x) { return scar_core_sanitize_f32(x); }
inline float msl_abs_f32(float x) { return scar_core_abs_f32(x); }
inline float msl_pow2_exact_f32(int e) { return scar_core_pow2_exact_f32(e); }
inline float msl_f16_to_f32(ushort h) { return float(as_type<half>(h)); }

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
    int E = e_eq + e_rm + e_cm + re + ce + (18 - int(lz));
    return msl_round_u64_norm_to_f32(sign, prod_norm, E);
}

/* Exact 0-ULP FP64-equivalent bilateral unscaling of (double)v * (double)bscale * (double)rmq * (double)cmq * 2^(re+ce):
 * 24b*24b*11b = 59b exact -> 53b RNE -> *11b = 64b exact -> 53b RNE -> FP32 RNE (zero pre-rounding vs CPU/CUDA FP64!) */
inline float msl_unscale_bilateral_prod_2e_f32(
    float v,
    uint bs_raw,
    ushort rm_f16,
    int re,
    ushort cm_f16,
    int ce
) {
    int e_v = 0, e_bs = 0, e_rm = 0, e_cm = 0;
    float m_v  = msl_frexp_ieee_bits(as_type<uint>(v), e_v);
    float m_bs = msl_frexp_ieee_bits(bs_raw, e_bs);
    if (m_v == 0.0f || m_bs == 0.0f) return 0.0f;
    float rmq  = msl_sanitize_f32(msl_f16_to_f32(rm_f16));
    float cmq  = msl_sanitize_f32(msl_f16_to_f32(cm_f16));
    float m_rm = msl_frexp_ieee_bits(as_type<uint>(rmq), e_rm);
    float m_cm = msl_frexp_ieee_bits(as_type<uint>(cmq), e_cm);
    if (m_rm == 0.0f || m_cm == 0.0f) return 0.0f;
    uint bv = as_type<uint>(m_v), bbs = as_type<uint>(m_bs);
    uint brm = as_type<uint>(m_rm), bcm = as_type<uint>(m_cm);
    uint sign = (bv ^ bbs ^ brm ^ bcm) & 0x80000000u;
    ulong u_v  = ulong(0x00800000u | (bv  & 0x007FFFFFu));
    ulong u_bs = ulong(0x00800000u | (bbs & 0x007FFFFFu));
    ulong u_rm = ulong(0x00800000u | (brm & 0x007FFFFFu)) >> 13u;
    ulong u_cm = ulong(0x00800000u | (bcm & 0x007FFFFFu)) >> 13u;
    ulong p1 = u_v * u_bs * u_rm; /* 24b * 24b * 11b <= 59b exact in ulong */
    uint lz1 = uint(clz(p1));
    ulong p1_53 = scar_core_shr_rne_u64(p1 << lz1, 11u);
    int e1 = e_v + e_bs + e_rm + (5 - int(lz1));
    if (p1_53 >= (1UL << 53)) { p1_53 >>= 1u; ++e1; }
    ulong p2 = p1_53 * u_cm;      /* 53b * 11b <= 64b exact in ulong */
    uint lz2 = uint(clz(p2));
    ulong p2_53 = scar_core_shr_rne_u64(p2 << lz2, 11u);
    int E = e1 + e_cm + re + ce - int(lz2);
    if (p2_53 >= (1UL << 53)) { p2_53 >>= 1u; ++E; }
    return msl_round_u64_norm_to_f32(sign, p2_53 << 11u, E);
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

/* Pure power-of-two FTZ-immune scaling: val * 2^shift_e (exact IEEE-754 RNE down to 2^-149). */
inline float msl_ldexp_2e_ftz_safe(float v, int shift_e) {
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

/* 64-lane cooperative threadgroup butterfly FWHT-64 (normalized: (1/8) * H_64 * x, prescale-safe at +-FLT_MAX) */
inline void msl_fwht64_tg(threadgroup float* s_buf, uint tid) {
    float orig = msl_sanitize_f32(s_buf[tid]);
    s_buf[tid] = msl_abs_f32(orig);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float o = s_buf[tid + stride];
            if (o > s_buf[tid]) s_buf[tid] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool prescale = (s_buf[0] > SCAR_FWHT64_PRESCALE_THRESH_F32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = prescale ? (orig * SCAR_FWHT64_PRESCALE_DOWN) : orig;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 64u; stride <<= 1u) {
        uint partner = tid ^ stride;
        float a = s_buf[tid];
        float b = s_buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = ((tid & stride) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (prescale) {
        s_buf[tid] = msl_sanitize_f32(clamp(s_buf[tid], -SCAR_FWHT64_CLAMP_PRE8_F32, SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP);
    } else {
        s_buf[tid] *= SCAR_FWHT64_NORM_SCALE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline ulong msl_popcnt_lookup(
    device const uchar* base,
    uint sec_off,
    uint dir_words,
    uint active_cnt,
    uint blk
) {
    if (sec_off == 0u || active_cnt == 0u) return 0UL;
    device const ulong* dir = (device const ulong*)(base + sec_off + 8u);
    device const ulong* words = dir + dir_words;
    device const uint*  pref = (device const uint*)(words + active_cnt);
    uint w = blk >> 6;
    if (w >= dir_words) return 0UL;
    ulong slot = 0UL;
    if (!scar_core_popcnt_dir_slot_u64(dir[w], pref[w], blk & 63u, active_cnt, &slot)) return 0UL;
    return words[slot];
}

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

inline uchar msl_vocab_token_to_nonvac_byte(uint v) {
    return scar_core_vocab_token_to_nonvac_byte(v);
}

inline int msl_op_is_active(float tau_base, uint rank_scar, float gamma_scar) {
    return scar_core_op_is_active(tau_base, rank_scar, gamma_scar);
}

inline float msl_unpack_ternary_elem(device const uchar* packed, ulong elem_idx) {
    return scar_core_unpack_ternary_elem(packed[elem_idx >> 2], uint(elem_idx & 3ul));
}

inline void msl_encode_tau4(float tau_val, thread float out4[4]) {
    scar_core_encode_tau4(tau_val, out4);
}

/* Single-source delimiter byte predicate from scar_math_2e_core.inc */
inline bool msl_is_delimiter_byte(uchar b) {
    return scar_core_is_delimiter_byte(b) != 0;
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

inline uint msl_num_simdgroups(uint tg_size) {
    return max(tg_size >> 5u, 1u);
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

inline uint msl_tg_reduce_sum_uint(
    uint val,
    threadgroup uint* s_idx,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg  = (tg_size + 31u) >> 5u;
    uint sg_sum  = simd_sum(val);
    if (lane == 0u) s_idx[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint vi = (lane < num_sg) ? s_idx[lane] : 0u;
        uint tot_sum = simd_sum(vi);
        if (lane == 0u) s_idx[0] = tot_sum;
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

/* Single-source double-float fused multiply-add: acc + a * (b_hi + b_lo) */
inline float2 msl_dd_fma_f32(float2 acc, float a, float b_hi, float b_lo) {
    float2 p_hi = msl_two_prod(a, b_hi);
    float  p_lo = msl_sanitize_f32(a * b_lo);
    return msl_dd_add(acc, msl_dd_add(p_hi, float2(p_lo, 0.0f)));
}

/* Strict double-float less-than comparator: a < b */
inline bool msl_dd_lt(float2 a, float2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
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

/* Single-source templated 2^E FTZ-immune unit-row normalizer (threadgroup & device memory) */
template <bool IsDevice, typename VecPtr>
inline float msl_unit_row_2e_generic(
    VecPtr vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(vec[i]);
        vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (uint i = tid; i < D; i += tg_size) vec[i] = 0.0f;
        if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else          threadgroup_barrier(mem_flags::mem_threadgroup);
        return 0.0f;
    }
    float2 local_sq = float2(0.0f, 0.0f);
    for (uint i = tid; i < D; i += tg_size) {
        float xs = (vec[i] * s1) * s2;
        float p  = xs * xs;
        float pe = fma(xs, xs, -p);
        local_sq = msl_dd_add(local_sq, float2(p, pe));
    }
    float2 sum_sq_dd = msl_tg_reduce_sum_dd(local_sq, s_red, tid, tg_size);
    float sum_sq = max(sum_sq_dd.x + sum_sq_dd.y, 0.0f);
    float s0 = sqrt(sum_sq);
    float p_hi = s0 * s0;
    float p_lo = fma(s0, s0, -p_hi);
    float rem = (sum_sq_dd.x - p_hi) + (sum_sq_dd.y - p_lo);
    float nrm_s = max(s0 + ((s0 > 0.0f) ? (rem / (2.0f * s0)) : 0.0f), SCAR_UNIT_NORM_EPS_F32);
    float inv_nrm = 1.0f / nrm_s;
    for (uint i = tid; i < D; i += tg_size) {
        vec[i] = ((vec[i] * s1) * s2) * inv_nrm;
    }
    if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else          threadgroup_barrier(mem_flags::mem_threadgroup);
    return msl_sanitize_f32((nrm_s * inv_s1) * inv_s2);
}

inline float msl_unit_row_2e_tg(
    threadgroup float* s_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    return msl_unit_row_2e_generic<false>(s_vec, s_red, D, tid, tg_size);
}

inline float msl_unit_row_2e_dev(
    device float*      d_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    return msl_unit_row_2e_generic<true>(d_vec, s_red, D, tid, tg_size);
}

inline float msl_safe_state_cos_serial(
    device const float* q_unit,
    device const float* k_vec,
    uint D
) {
    float amax = 0.0f;
    bool all_fin = true;
    for (uint c = 0u; c < D; ++c) {
        if (!scar_core_isfinite_f32(k_vec[c])) all_fin = false;
        float av = msl_abs_f32(msl_sanitize_f32(k_vec[c]));
        if (av > amax) amax = av;
    }
    if (amax <= 0.0f) return 0.0f;
    if (all_fin && amax >= SCAR_STATE_UNIT_AMAX_LO_F32 && amax <= SCAR_STATE_UNIT_AMAX_HI_F32) {
        float dp = 0.0f, n2 = 0.0f;
        for (uint c = 0u; c < D; ++c) {
            float kv = k_vec[c];
            dp += q_unit[c] * kv;
            n2 += kv * kv;
        }
        if (n2 >= SCAR_STATE_UNIT_N2_MIN_F32) {
            return msl_sanitize_f32(dp * rsqrt(n2));
        }
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float dp = 0.0f, n2 = 0.0f;
    for (uint c = 0u; c < D; ++c) {
        float kv = (msl_sanitize_f32(k_vec[c]) * s1) * s2;
        dp += q_unit[c] * kv;
        n2 += kv * kv;
    }
    return (n2 > SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
}

template <typename QPtr>
inline float msl_safe_state_dot_serial(
    QPtr q_unit,
    device const float* v_vec,
    uint D
) {
    float amax = 0.0f;
    bool all_fin = true;
    for (uint c = 0u; c < D; ++c) {
        if (!scar_core_isfinite_f32(v_vec[c])) all_fin = false;
        float av = msl_abs_f32(msl_sanitize_f32(v_vec[c]));
        if (av > amax) amax = av;
    }
    if (amax <= 0.0f) return 0.0f;
    if (all_fin && amax <= SCAR_SAT_FP32_AMAX_FALLBACK_F32) {
        float dp = 0.0f;
        for (uint c = 0u; c < D; ++c) dp += q_unit[c] * v_vec[c];
        return msl_sanitize_f32(dp);
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float dp = 0.0f;
    for (uint c = 0u; c < D; ++c) {
        float vv = (msl_sanitize_f32(v_vec[c]) * s1) * s2;
        dp += q_unit[c] * vv;
    }
    return msl_sanitize_f32((msl_sanitize_f32(dp * inv_s1)) * inv_s2);
}

/* Single-source 1-pass 2^E safe state cosine (device memory, falls back to 2^E scale only on extremes) */
inline float msl_safe_state_cos_dev(
    device const float* u_unit,
    device const float* k_vec,
    threadgroup float*  s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float loc_max = 0.0f;
    float loc_dp  = 0.0f;
    float loc_n2  = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float kv = msl_sanitize_f32(k_vec[c]);
        float av = msl_abs_f32(kv);
        if (av > loc_max) loc_max = av;
        loc_dp += u_unit[c] * kv;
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
        float uv = u_unit[c];
        sc_dp += uv * kv;
        sc_n2 += kv * kv;
    }
    float dp = msl_tg_reduce_sum(sc_dp, s_red, tid, tg_size);
    float n2 = msl_tg_reduce_sum(sc_n2, s_red, tid, tg_size);
    return (n2 > SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
}

/* Single-source 1-pass 2^E safe state dot product (device memory, falls back to 2^E scale only on extremes) */
inline float msl_safe_state_dot_dev(
    device const float* u_unit,
    device const float* v_vec,
    threadgroup float*  s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float loc_max = 0.0f;
    float loc_dp  = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float vv = msl_sanitize_f32(v_vec[c]);
        float av = msl_abs_f32(vv);
        if (av > loc_max) loc_max = av;
        loc_dp += u_unit[c] * vv;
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
        sc_dp += u_unit[c] * vv;
    }
    float dp = msl_tg_reduce_sum(sc_dp, s_red, tid, tg_size);
    return msl_sanitize_f32((msl_sanitize_f32(dp * inv_s1)) * inv_s2);
}

inline void msl_repair_biorth_bucket_keys_tg(
    device float* b_keys,
    device const uchar* b_val,
    uint s_base,
    uint m_tile,
    uint Dk,
    uint tid,
    uint tg_size
) {
    for (uint i = tid; i < m_tile; i += tg_size) {
        uint gi = s_base + i;
        if (b_val[gi] == 0u) continue;
        device float* k_row = b_keys + ulong(gi) * ulong(Dk);
        float amax = 0.0f;
        bool all_fin = true;
        for (uint c = 0u; c < Dk; ++c) {
            if (!scar_core_isfinite_f32(k_row[c])) all_fin = false;
            float av = msl_abs_f32(msl_sanitize_f32(k_row[c]));
            if (av > amax) amax = av;
        }
        if (all_fin && amax <= SCAR_STATE_UNIT_AMAX_HI_F32) {
            float n2 = 0.0f;
            for (uint c = 0u; c < Dk; ++c) n2 += k_row[c] * k_row[c];
            if (n2 >= SCAR_STATE_UNIT_N2_MIN_F32 && n2 <= SCAR_STATE_UNIT_N2_MAX_F32) continue;
        }
        float s1, s2, inv_s1, inv_s2;
        int e_exp, is_z;
        msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
        if (is_z != 0) {
            for (uint c = 0u; c < Dk; ++c) k_row[c] = 0.0f;
            continue;
        }
        float n2 = 0.0f;
        for (uint c = 0u; c < Dk; ++c) {
            float xs = (msl_sanitize_f32(k_row[c]) * s1) * s2;
            n2 += xs * xs;
        }
        float inv_n = (n2 > SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32) ? rsqrt(n2) : 0.0f;
        for (uint c = 0u; c < Dk; ++c) {
            k_row[c] = ((msl_sanitize_f32(k_row[c]) * s1) * s2) * inv_n;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

/* Single-source templated zero-preserving v / sqrt(1 + ||v||^2) saturation (threadgroup & device) */
template <bool IsDevice, typename VecPtr>
inline void msl_zero_preserving_sat_generic(
    VecPtr vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(vec[i]);
        vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    if (amax == 0.0f) {
        for (uint i = tid; i < D; i += tg_size) vec[i] = 0.0f;
        if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else          threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (amax > SCAR_SAT_FP32_AMAX_FALLBACK_F32) {
        msl_unit_row_2e_generic<IsDevice>(vec, s_red, D, tid, tg_size);
        return;
    }
    float local_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = vec[i];
        local_sq += v * v;
    }
    float sum_sq = msl_tg_reduce_sum(local_sq, s_red, tid, tg_size);
    float scale = rsqrt(1.0f + sum_sq);
    for (uint i = tid; i < D; i += tg_size) vec[i] *= scale;
    if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else          threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void msl_zero_preserving_sat_tg(
    threadgroup float* s_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    msl_zero_preserving_sat_generic<false>(s_vec, s_red, D, tid, tg_size);
}

inline void msl_zero_preserving_sat_dev(
    device float*      d_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    msl_zero_preserving_sat_generic<true>(d_vec, s_red, D, tid, tg_size);
}

/* Device-memory match to scar_sanitize_state_unit_vec_f32: leaves finite ||v||^2 <= 4 unchanged, else 2^E unit */
inline float msl_sanitize_state_unit_vec_dev(
    device float*      d_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float loc_bad = 0.0f;
    float loc_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float raw = d_vec[i];
        if (!scar_core_isfinite_f32(raw)) loc_bad = 1.0f;
        float av = msl_abs_f32(msl_sanitize_f32(raw));
        if (av > loc_amax) loc_amax = av;
    }
    float any_bad = msl_tg_reduce_max(loc_bad, s_red, tid, tg_size);
    float amax    = msl_tg_reduce_max(loc_amax, s_red, tid, tg_size);
    if (any_bad == 0.0f && amax <= SCAR_STATE_UNIT_AMAX_HI_F32) {
        if (amax == 0.0f) return 0.0f;
        float loc_sq = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = d_vec[i];
            loc_sq += v * v;
        }
        float n2 = msl_tg_reduce_sum(loc_sq, s_red, tid, tg_size);
        if (n2 <= SCAR_STATE_UNIT_N2_MAX_F32) {
            return n2;
        }
    }
    float nrm = msl_unit_row_2e_dev(d_vec, s_red, D, tid, tg_size);
    return (nrm > 0.0f) ? 1.0f : 0.0f;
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
inline void msl_tsallis15_probs_from_tau_generic(
    ScoresPtr scores,
    ProbsPtr probs,
    threadgroup float* s_red,
    float zmax,
    float tau,
    uint V,
    uint tid,
    uint tg_size
) {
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
    msl_tsallis15_probs_from_tau_generic(scores, probs, s_red, zmax, tau, V, tid, tg_size);
    return tau;
}

template <typename ScoresPtr>
inline float msl_tsallis15_prob_at_generic(
    ScoresPtr scores,
    threadgroup float* s_red,
    float zmax,
    uint V,
    uint tok_t,
    uint tid,
    uint tg_size
) {
    float tau = msl_tsallis15_bisect_tau_generic(scores, s_red, zmax, V, tid, tg_size);
    float lsum = 0.0f;
    for (uint i = tid; i < V; i += tg_size) {
        float zi = max(msl_sanitize_f32(scores[i]) - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
        float d = 0.5f * (zi - tau);
        if (d > 0.0f) lsum += d * d;
    }
    float p_tot = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    if (p_tot > SCAR_TSALLIS15_PSUM_EPS_F32) {
        float zi_tok = max(msl_sanitize_f32(scores[tok_t]) - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
        float d_tok  = 0.5f * (zi_tok - tau);
        float p_raw  = (d_tok > 0.0f) ? (d_tok * d_tok) : 0.0f;
        return p_raw / p_tot;
    }
    float ltie = 0.0f;
    for (uint i = tid; i < V; i += tg_size) {
        if (msl_sanitize_f32(scores[i]) == zmax) ltie += 1.0f;
    }
    float n_tie = msl_tg_reduce_sum(ltie, s_red, tid, tg_size);
    float u = 1.0f / ((n_tie > 0.0f) ? n_tie : float(max(V, 1u)));
    return ((n_tie <= 0.0f) || (msl_sanitize_f32(scores[tok_t]) == zmax)) ? u : 0.0f;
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

/* Wave 2D-0 DRY: Lock-free CAS-saturated atomic Q15 accumulation capped at SCAR_QW4_STATE_MAX_ATTN_Q15 (1u<<30). */
inline void msl_atomic_sat_add_q15_u32(device atomic_uint* addr, uint add) {
    if (add == 0u) return;
    uint cur = atomic_load_explicit(addr, memory_order_relaxed);
    while (cur < SCAR_QW4_STATE_MAX_ATTN_Q15) {
        uint nxt = scar_core_qw4_q15_sat_add_u32(cur, add);
        if (atomic_compare_exchange_weak_explicit(addr, &cur, nxt,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            break;
        }
    }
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

struct MslGhostPenalizedView {
    device const float* l_row;
    device const uchar* ctx_row;
    uint  cl;
    float pen_w;
    float eff_temp_pen;
    uint  v_lo;
    inline float operator[](uint i) const {
        uint v = v_lo + i;
        return scar_core_ghost_penalized_score_f32(l_row[v], ctx_row, cl, pen_w, eff_temp_pen, v);
    }
};

/* Post-Transformer Ghost-Jump penalized Tsallis-1.5 + Noble-8 QMC next-byte selector (zero argmax, zero l_row mutation) */
inline uint msl_tg_ghost_select_qmc_penalized_u32(
    device const float* l_row,
    device const uchar* ctx_row,
    uint cl,
    float pen_w,
    float eff_temp_pen,
    uint v_lo,
    uint V,
    float u_qmc,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    uint tid,
    uint tg_size
) {
    if (V <= v_lo) return 0u;
    uint V_nv = V - v_lo;
    MslGhostPenalizedView view{ l_row, ctx_row, cl, pen_w, eff_temp_pen, v_lo };

    float lmax = -SCAR_FLT_MAX_F32;
    for (ulong i = ulong(tid); i < ulong(V_nv); i += ulong(tg_size)) {
        float sc = view[uint(i)];
        if (sc > lmax) lmax = sc;
    }
    float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
    float tau  = msl_tsallis15_bisect_tau_generic(view, s_red, zmax, V_nv, tid, tg_size);

    float lsum = 0.0f;
    float ltie = 0.0f;
    for (ulong i = ulong(tid); i < ulong(V_nv); i += ulong(tg_size)) {
        float sc = view[uint(i)];
        float zi = max(sc - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
        if (sc == zmax) ltie += 1.0f;
        float d  = 0.5f * (zi - tau);
        if (d > 0.0f) lsum += d * d;
    }
    float p_tot = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    float n_tie = msl_tg_reduce_sum(ltie, s_red, tid, tg_size);
    bool use_tie = !(p_tot > SCAR_TSALLIS15_PSUM_EPS_F32);
    float inv_tie = 1.0f / ((n_tie > 0.0f) ? n_tie : float(max(V_nv, 1u)));

    float u = scar_core_clamp_qmc_u01_f32(u_qmc);
    float run_cdf = 0.0f;
    uint chosen_v = 0xFFFFFFFFu;
    uint last_nz  = v_lo;
    uint have_nz  = 0u;
    uint n_tiles  = ((V_nv - 1u) / tg_size) + 1u;

    for (uint t = 0u; t < n_tiles; ++t) {
        ulong off64 = ulong(t) * ulong(tg_size) + ulong(tid);
        bool in_rng = (off64 < ulong(V_nv));
        uint v   = in_rng ? (v_lo + uint(off64)) : V;
        float pv = 0.0f;
        if (in_rng) {
            float sc = view[uint(off64)];
            if (use_tie) {
                pv = ((n_tie <= 0.0f) || (sc == zmax)) ? inv_tie : 0.0f;
            } else {
                float zi = max(sc - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
                float d  = 0.5f * (zi - tau);
                pv = (d > 0.0f) ? ((d * d) / p_tot) : 0.0f;
            }
        }
        msl_tg_cdf_tile_step(pv, v, V, u, run_cdf, chosen_v, last_nz, have_nz, s_red, s_idx, tid, tg_size);
    }
    if (chosen_v != 0xFFFFFFFFu) return chosen_v;
    return (have_nz != 0u) ? last_nz : v_lo;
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
        else half_acc += scar_core_qw4_top8_margin_term_f32(top0, best_v, k_cap);
    }
    return scar_core_qw4_top8_margin_finish_f32(half_acc);
}

/* Wave 2M-3: Parallel Stage-1 per-TG Top-8 SRAM merge (<= 512 values, 0 DRAM vocab scan, 0.0-ULP parity with C99). */
inline float msl_top8_margin_tg_top8(
    device const float* tg_top8_val,
    device const uint*  tg_top8_cnt,
    uint                vocab_size,
    threadgroup float*  s_red,
    threadgroup uint*   s_idx,
    uint                tid,
    uint                tg_size
) {
    const uint k_cap = min(SCAR_CAP_MARGIN_TOP_K, vocab_size);
    if (k_cap <= 1u) return 0.0f;
    float loc_val[SCAR_CAP_MARGIN_TOP_K];
    for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) loc_val[j] = -SCAR_FLT_MAX_F32;
    uint loc_cnt = 0u;
    const uint total_slots = SCAR_QW4_SAMP_NUM_TGS * SCAR_CAP_MARGIN_TOP_K;
    for (uint flat = tid; flat < total_slots; flat += tg_size) {
        uint g   = flat / SCAR_CAP_MARGIN_TOP_K;
        uint j   = flat % SCAR_CAP_MARGIN_TOP_K;
        uint cnt = min(tg_top8_cnt[g], SCAR_CAP_MARGIN_TOP_K);
        if (j < cnt) {
            msl_top8_insert_f32(loc_val, loc_cnt, msl_sanitize_f32(tg_top8_val[flat]));
        }
    }
    return msl_top8_extract_margin_f32(loc_val, loc_cnt, k_cap, s_red, s_idx, tid, tg_size);
}

/* Epistemic top-min(8,V) spherical-cap adaptive temperature T_eff = head_temp / (1 + clamp(cap_gain,0,4)/(1 + 6*m8))
 * Scales unscaled mix_sum in d_logits_row[0..V-1] in-place and returns zmax = max_v d_logits_row[v]. */
inline float msl_apply_cap_gain_and_zmax_dev(
    device float*      d_logits_row,
    threadgroup float* s_red,
    threadgroup uint*  s_idx,
    float head_temp,
    float cap_gain_raw,
    uint V,
    uint tid,
    uint tg_size
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float m8 = 0.0f;
    uint k_cap = min(SCAR_CAP_MARGIN_TOP_K, V);
    if (k_cap > 1u) {
        float loc_val[SCAR_CAP_MARGIN_TOP_K];
        for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) loc_val[j] = -SCAR_FLT_MAX_F32;
        uint loc_cnt = 0u;
        for (uint i = tid; i < V; i += tg_size) {
            msl_top8_insert_f32(loc_val, loc_cnt, msl_sanitize_f32(d_logits_row[i]));
        }
        m8 = msl_top8_extract_margin_f32(loc_val, loc_cnt, k_cap, s_red, s_idx, tid, tg_size);
    }
    float t_eff = scar_core_adaptive_cap_temp_f32(head_temp, cap_gain_raw, m8);

    float local_zmax = -SCAR_FLT_MAX_F32;
    for (uint v = tid; v < V; v += tg_size) {
        float lv = msl_sanitize_f32(t_eff * msl_sanitize_f32(d_logits_row[v]));
        d_logits_row[v] = lv;
        if (lv > local_zmax) local_zmax = lv;
    }
    float zmax = msl_tg_reduce_max(local_zmax, s_red, tid, tg_size);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return zmax;
}

/* ============================================================================
 * 2. Kernel 1: Single-Pass Causal ByteShockFrontEnd (Exact Match to scar_engine_cpu.c:865-958)
 * ============================================================================ */

inline uchar msl_causal_byte_at(
    device const uchar* recent64,
    uint rlen,
    device const uchar* cur_seq,
    int pos
) {
    if (pos >= 0) return cur_seq[pos];
    return recent64[int(rlen) + pos];
}

inline uint msl_rolled64_src(uint c, uint shift) {
    return scar_core_rolled64_src_col(c, shift);
}

/* Single-source templated GoldenSlice language-nullspace projection (P_perp_lang = I - U_lang^T U_lang) */
template <bool IsDeviceDst, typename SrcPtr, typename DstPtr>
inline void msl_goldenslice_project_generic(
    SrcPtr              src_vec,
    DstPtr              dst_vec,
    device const float* golden_u_lang,
    threadgroup float*  s_proj8,
    threadgroup float*  s_red,
    uint Dw,
    uint tid,
    uint tg_size
) {
    for (uint l = 0u; l < SCAR_GOLDEN_SLICE_ROWS; ++l) {
        device const float* ul = golden_u_lang + ulong(l) * ulong(Dw);
        float loc_dp = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            loc_dp += src_vec[c] * ul[c];
        }
        float pr = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
        if (tid == 0u) s_proj8[l] = pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < Dw; c += tg_size) {
        float lc = 0.0f;
        for (uint l = 0u; l < SCAR_GOLDEN_SLICE_ROWS; ++l) {
            lc += s_proj8[l] * golden_u_lang[ulong(l) * ulong(Dw) + ulong(c)];
        }
        dst_vec[c] = src_vec[c] - lc;
    }
    if (IsDeviceDst) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else             threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_generic<IsDeviceDst>(dst_vec, s_red, Dw, tid, tg_size);
}

/* Single-source templated ByteShockFrontEnd 7-tap Fibonacci wave + rep1..3 + morpheme span
 * Shared by k_frontend_waves (tg, form+world), k_frontend_reflex_surprise (tg, form-only),
 * and k_gj_wave_goldenslice (device, form+world). tail_rev[0] is current byte, tail_rev[k] is lag k. */
template <bool IsDevice, bool DoWorld, typename VecPtr>
inline void msl_frontend_wave_rep_morpheme_generic(
    thread const uchar* tail_rev,
    uint                tail_len,
    device const float* byte_form_poles,
    device const float* byte_world_poles,
    device const float* head_scalars,
    VecPtr              hf_vec,
    VecPtr              hw_vec,
    VecPtr              mspan_vec,
    threadgroup float*  s_red,
    uint                V,
    uint                Df,
    uint                Dw,
    uint                tid,
    uint                tg_size
) {
    const int wave_lags[SCAR_WAVE_NUM_TAPS] = SCAR_WAVE_LAGS_INIT;
    for (uint c = tid; c < Df; c += tg_size) hf_vec[c] = 0.0f;
    if (DoWorld) {
        for (uint c = tid; c < Dw; c += tg_size) {
            hw_vec[c]    = 0.0f;
            mspan_vec[c] = 0.0f;
        }
    }
    if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else          threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < SCAR_WAVE_NUM_TAPS; ++k) {
        uint lag = uint(wave_lags[k]);
        if (lag < tail_len) {
            float nw_k = msl_sanitize_f32(head_scalars[SCAR_HS_NGRAM_BASE + k]);
            uint lk = uint(tail_rev[lag]) % V;
            uint sh = k * SCAR_WAVE_ROLL_STRIDE;
            for (uint c = tid; c < Df; c += tg_size) {
                hf_vec[c] += nw_k * byte_form_poles[ulong(lk) * ulong(Df) + ulong(msl_rolled64_src(c, sh))];
            }
            if (DoWorld) {
                for (uint c = tid; c < Dw; c += tg_size) {
                    hw_vec[c] += nw_k * byte_world_poles[ulong(lk) * ulong(Dw) + ulong(msl_rolled64_src(c, sh))];
                }
            }
        }
    }

    uchar cur_b = tail_rev[0];
    uint tok_t  = uint(cur_b) % V;
    if (tail_len >= 2u && tail_rev[1] == cur_b) {
        for (uint c = tid; c < Df; c += tg_size) hf_vec[c] += SCAR_WAVE_REP1_W_F32 * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP1_SHIFT))];
        if (DoWorld) {
            for (uint c = tid; c < Dw; c += tg_size) hw_vec[c] += SCAR_WAVE_REP1_W_F32 * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP1_SHIFT))];
        }
        if (tail_len >= 3u && tail_rev[2] == cur_b) {
            for (uint c = tid; c < Df; c += tg_size) hf_vec[c] += SCAR_WAVE_REP2_W_F32 * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP2_SHIFT))];
            if (DoWorld) {
                for (uint c = tid; c < Dw; c += tg_size) hw_vec[c] += SCAR_WAVE_REP2_W_F32 * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP2_SHIFT))];
            }
            if (tail_len >= 4u && tail_rev[3] == cur_b) {
                for (uint c = tid; c < Df; c += tg_size) hf_vec[c] += SCAR_WAVE_REP3_W_F32 * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP3_SHIFT))];
                if (DoWorld) {
                    for (uint c = tid; c < Dw; c += tg_size) hw_vec[c] += SCAR_WAVE_REP3_W_F32 * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, SCAR_WAVE_REP3_SHIFT))];
                }
            }
        }
    }

    if (DoWorld) {
        float dec = 1.0f;
        for (uint s = 0u; s < SCAR_MORPHEME_MAX_SPAN && s < tail_len; ++s) {
            uchar sb = tail_rev[s];
            if (s > 0u && msl_is_delimiter_byte(sb)) break;
            uint sk = uint(sb) % V;
            uint sh = s * SCAR_MORPHEME_ROLL_STRIDE;
            for (uint c = tid; c < Dw; c += tg_size) {
                mspan_vec[c] += dec * byte_world_poles[ulong(sk) * ulong(Dw) + ulong(msl_rolled64_src(c, sh))];
            }
            dec *= SCAR_MORPHEME_DECAY_F32;
        }
    }
    if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else          threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_unit_row_2e_generic<IsDevice>(hf_vec, s_red, Df, tid, tg_size);
    if (DoWorld) {
        msl_unit_row_2e_generic<IsDevice>(mspan_vec, s_red, Dw, tid, tg_size);
        msl_unit_row_2e_generic<IsDevice>(hw_vec,    s_red, Dw, tid, tg_size);
        for (uint c = tid; c < Dw; c += tg_size) {
            hw_vec[c] += SCAR_MORPHEME_MIX_W_F32 * mspan_vec[c];
        }
        if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else          threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_unit_row_2e_generic<IsDevice>(hw_vec, s_red, Dw, tid, tg_size);
    }
}

/* Single-source templated Reflex Tsallis-1.5 score + surprise helper (SRAM V<=2048 & device V>2048) */
template <bool IsDevice, typename ScoresPtr>
inline float msl_reflex_score_and_surprise_generic(
    threadgroup const float* s_hf_prev,
    device const float*      reflex_poles,
    ScoresPtr                scores_buf,
    threadgroup float*       s_red,
    float                    r_temp,
    uint                     V,
    uint                     Df,
    uint                     tok_t,
    uint                     tid,
    uint                     tg_size
) {
    float lmax = -SCAR_FLT_MAX_F32;
    for (uint v = tid; v < V; v += tg_size) {
        float dot_v = 0.0f;
        device const float* r_row = reflex_poles + ulong(v) * ulong(Df);
        for (uint c = 0u; c < Df; ++c) {
            dot_v += s_hf_prev[c] * r_row[c];
        }
        float sc = msl_sanitize_f32(r_temp * dot_v);
        scores_buf[v] = sc;
        if (sc > lmax) lmax = sc;
    }
    if (IsDevice) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
    float p_tok = msl_tsallis15_prob_at_generic(scores_buf, s_red, zmax, V, tok_t, tid, tg_size);
    return scar_core_clamp_unit_f32(1.0f - p_tok);
}

/* Single-source templated Behrens-Scharf oblique Q/K cleaning (SRAM & device) */
template <bool IsDevice, typename VecPtr>
inline void msl_behrens_scharf_clean_qk_generic(
    VecPtr              q_vec,
    VecPtr              k_vec,
    device const float* behrens_scharf,
    threadgroup float*  s_proj16,
    threadgroup float*  s_red,
    uint                Dk,
    uint                tid,
    uint                tg_size
) {
    for (uint j = 0u; j < SCAR_BEHRENS_RANK; ++j) {
        device const float* ut = behrens_scharf + ulong(j) * ulong(Dk);
        float lq = 0.0f, lk = 0.0f;
        for (uint c = tid; c < Dk; c += tg_size) {
            lq += ut[c] * q_vec[c];
            lk += ut[c] * k_vec[c];
        }
        float dq = msl_tg_reduce_sum(lq, s_red, tid, tg_size);
        float dk = msl_tg_reduce_sum(lk, s_red, tid, tg_size);
        if (tid == 0u) {
            s_proj16[j]                     = dq;
            s_proj16[SCAR_BEHRENS_RANK + j] = dk;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < Dk; c += tg_size) {
        float jq = 0.0f, jk = 0.0f;
        for (uint j = 0u; j < SCAR_BEHRENS_RANK; ++j) {
            float uj = behrens_scharf[ulong(SCAR_BEHRENS_RANK + j) * ulong(Dk) + ulong(c)];
            jq += s_proj16[j]                     * uj;
            jk += s_proj16[SCAR_BEHRENS_RANK + j] * uj;
        }
        q_vec[c] -= jq;
        k_vec[c] -= jk;
    }
    if (IsDevice) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else          threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_generic<IsDevice>(q_vec, s_red, Dk, tid, tg_size);
    msl_unit_row_2e_generic<IsDevice>(k_vec, s_red, Dk, tid, tg_size);
}

/* Single-source Block-64 planar SO(2) relativistic proper-time rotation in device memory */
inline void msl_proper_time_so2_rotate_block64_dev(
    device float* hfp,
    uint          Df,
    float         prop_t,
    uint          tid,
    uint          tg_size
) {
    if (Df < SCAR_PROPER_TIME_BLOCK_DIM) return;
    float pt        = scar_core_clamp_proper_time_f32(prop_t);
    uint half_pairs = (Df & ~(SCAR_PROPER_TIME_BLOCK_DIM - 1u)) >> 1u;
    uint half_blk   = SCAR_PROPER_TIME_BLOCK_DIM >> 1u;
    for (uint idx = tid; idx < half_pairs; idx += tg_size) {
        uint b64    = (idx >> 5u) << 6u;
        uint k      = idx & 31u;
        float inv_f = scar_core_proper_time_inv_freq_f32(k, SCAR_PROPER_TIME_BLOCK_DIM);
        float ang   = pt * inv_f;
        float y0 = 0.0f, y1 = 0.0f;
        scar_core_so2_rotate_pair_f32(hfp[b64 + k], hfp[b64 + half_blk + k], ang, &y0, &y1);
        hfp[b64 + k]            = y0;
        hfp[b64 + half_blk + k] = y1;
    }
}

/* Single-source Tri-Compass [P_perp_lang(hw), unit(hw-h_orig), unit(hw-h_prev)] builder + h_prev update */
inline void msl_tricompass_build_dev(
    device const float* hw_vec,
    device const float* h_orig,
    device float*       h_prev,
    device const float* golden_u_lang,
    device float*       t_row,
    threadgroup float*  s_proj8,
    threadgroup float*  s_red,
    uint                Dw,
    uint                tid,
    uint                tg_size
) {
    /* Compass 1: GoldenSlice P_perp_lang(hw_vec) */
    msl_goldenslice_project_generic<true>(hw_vec, t_row, golden_u_lang, s_proj8, s_red, Dw, tid, tg_size);

    /* Compass 2: Delta-Origin unit_2e(hw_vec - h_orig) with singular cancellation guard */
    for (uint c = tid; c < Dw; c += tg_size) t_row[Dw + c] = hw_vec[c] - h_orig[c];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float c2_nrm = msl_unit_row_2e_dev(t_row + Dw, s_red, Dw, tid, tg_size);
    if (scar_core_tricompass_is_singular_norm_f32(c2_nrm)) {
        for (uint c = tid; c < Dw; c += tg_size) t_row[Dw + c] = 0.0f;
    }

    /* Compass 3: Causal Velocity unit_2e(hw_vec - h_prev) + update h_prev */
    for (uint c = tid; c < Dw; c += tg_size) {
        t_row[2u * Dw + c] = hw_vec[c] - h_prev[c];
        h_prev[c]          = hw_vec[c];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float c3_nrm = msl_unit_row_2e_dev(t_row + 2u * Dw, s_red, Dw, tid, tg_size);
    if (scar_core_tricompass_is_singular_norm_f32(c3_nrm)) {
        for (uint c = tid; c < Dw; c += tg_size) t_row[2u * Dw + c] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

/* Single-source flow conditioning packer [h_cond | bus_p | tau4(tau_val)? | 0] */
inline void msl_pack_flow_cond_dev(
    device float*       dst,
    device const float* h_cond,
    uint                d_cond,
    device const float* bus_p,
    uint                d_bus,
    uint                has_tau4,
    float               tau_val,
    uint                out_dim_padded,
    uint                tid,
    uint                tg_size
) {
    float tau4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (has_tau4 != 0u) msl_encode_tau4(tau_val, tau4);
    for (uint c = tid; c < out_dim_padded; c += tg_size) {
        if (c < d_cond) dst[c] = h_cond[c];
        else if (c < d_cond + d_bus) dst[c] = bus_p[c - d_cond];
        else if (has_tau4 != 0u && c < d_cond + d_bus + 4u) dst[c] = tau4[c - d_cond - d_bus];
        else dst[c] = 0.0f;
    }
}

kernel void k_frontend_waves(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const uchar* byte_ids               [[buffer(1)]],
    device const uchar* recent_bytes           [[buffer(2)]],
    device const uint*  recent_len             [[buffer(3)]],
    device const float* byte_form_poles        [[buffer(4)]],
    device const float* byte_world_poles       [[buffer(5)]],
    device const float* head_scalars           [[buffer(6)]],
    device float*       hf_raw_out             [[buffer(7)]],
    device float*       hw_raw_out             [[buffer(8)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    uint total_bt = p.B * p.T;
    if (tg_id >= total_bt) return;
    uint b = tg_id / p.T;
    uint t = tg_id % p.T;
    int ti = int(t);
    uint rlen = min(recent_len[b], SCAR_RECENT_BYTES_CAP);
    uint V  = p.vocab_size;
    uint Df = p.d_form;
    uint Dw = p.d_world;

    device const uchar* recent = recent_bytes + b * SCAR_RECENT_BYTES_CAP;
    device const uchar* seq    = byte_ids + b * p.T;

    /* ~24 KiB SRAM total */
    threadgroup float s_hf[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_hw[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_mspan[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_red[32];

    uchar tail_rev[14];
    uint tail_len = min(rlen + t + 1u, 14u);
    for (uint lag = 0u; lag < tail_len; ++lag) {
        tail_rev[lag] = msl_causal_byte_at(recent, rlen, seq, ti - int(lag));
    }
    msl_frontend_wave_rep_morpheme_generic<false, true>(
        tail_rev, tail_len, byte_form_poles, byte_world_poles, head_scalars,
        s_hf, s_hw, s_mspan, s_red, V, Df, Dw, tid, tg_size
    );

    for (uint c = tid; c < Df; c += tg_size) hf_raw_out[tg_id * Df + c] = s_hf[c];
    for (uint c = tid; c < Dw; c += tg_size) hw_raw_out[tg_id * Dw + c] = s_hw[c];
}

/* Kernel 1b: Causal Reflex Tsallis-1.5 Raw Surprise (handles t==0 with rlen > 0 via hf_hist_tail + arbitrary V!) */
kernel void k_frontend_reflex_surprise(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const uchar* byte_ids               [[buffer(1)]],
    device const uchar* recent_bytes           [[buffer(2)]],
    device const uint*  recent_len             [[buffer(3)]],
    device const float* byte_form_poles        [[buffer(4)]],
    device const float* hf_raw                 [[buffer(5)]],
    device const float* reflex_poles           [[buffer(6)]],
    device const float* head_scalars           [[buffer(7)]],
    device float*       s_raw_out              [[buffer(8)]],
    device float*       reflex_scores_ws       [[buffer(9)]], /* [B * T, V] fallback for V > 2048 */
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    uint total_bt = p.B * p.T;
    if (tg_id >= total_bt) return;
    uint b = tg_id / p.T;
    uint t = tg_id % p.T;
    uint rlen = min(recent_len[b], SCAR_RECENT_BYTES_CAP);

    if ((t == 0u && rlen == 0u) || p.vocab_size == 0u) {
        if (tid == 0u) s_raw_out[tg_id] = 1.0f;
        return;
    }

    uint V  = p.vocab_size;
    uint Df = p.d_form;
    float r_temp = msl_sanitize_f32(head_scalars[SCAR_HS_REFLEX_TEMP]);

    /* 16.125 KiB SRAM fast-path for V <= 2048; seamless device workspace fallback for V > 2048 */
    threadgroup float s_hf_prev[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_scores[2048];
    threadgroup float s_red[32];

    if (t > 0u) {
        uint prev_bt = b * p.T + (t - 1u);
        for (uint c = tid; c < Df; c += tg_size) {
            s_hf_prev[c] = hf_raw[prev_bt * Df + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        /* Reconstruct hf_hist_tail at t = -1 from recent_bytes (scar_engine_cpu.c:1080-1100) */
        device const uchar* recent = recent_bytes + b * SCAR_RECENT_BYTES_CAP;
        uchar tail_rev[14];
        uint tail_len = min(rlen, 14u);
        for (uint lag = 0u; lag < tail_len; ++lag) {
            tail_rev[lag] = recent[rlen - 1u - lag];
        }
        msl_frontend_wave_rep_morpheme_generic<false, false>(
            tail_rev, tail_len, byte_form_poles, byte_form_poles, head_scalars,
            s_hf_prev, s_hf_prev, s_hf_prev, s_red, V, Df, 0u, tid, tg_size
        );
    }

    uint tok_t = uint(byte_ids[tg_id]) % V;
    float s_val = (V <= 2048u)
        ? msl_reflex_score_and_surprise_generic<false>(
              s_hf_prev, reflex_poles, s_scores, s_red, r_temp, V, Df, tok_t, tid, tg_size)
        : msl_reflex_score_and_surprise_generic<true>(
              s_hf_prev, reflex_poles, reflex_scores_ws + ulong(tg_id) * ulong(V), s_red, r_temp, V, Df, tok_t, tid, tg_size);
    if (tid == 0u) {
        s_raw_out[tg_id] = s_val;
    }
}

/* ============================================================================
 * 3. Kernel 2: Physical F2 CSR Prefix-Scan Compaction (T -> T_pulsos) +
 *              Hardware GPU Indirect Dispatch Partition (Gate G0 / S1 / S2)
 * ============================================================================ */

kernel void k_f2_scan_boundaries_per_batch(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const uchar* byte_ids               [[buffer(1)]],
    device float*       surprise_inout         [[buffer(2)]], /* in: s_raw, out: s_fin */
    device uchar*       is_break_out           [[buffer(3)]],
    device uint*        batch_pulse_counts     [[buffer(4)]],
    device float*       f2_prev_s_raw          [[buffer(5)]],
    device uint*        f2_patch_len           [[buffer(6)]],
    uint b                                     [[thread_position_in_grid]]
) {
    if (b >= p.B) return;
    uint prev_plen = f2_patch_len[b];
    float prev_s_raw = (prev_plen > 0u) ? scar_core_clamp_unit_f32(f2_prev_s_raw[b]) : 0.0f;
    uint patch_len = prev_plen;
    uint p_cnt = 0u;

    for (uint t = 0u; t < p.T; ++t) {
        uint idx = b * p.T + t;
        float s_fin = 0.0f;
        int brk = scar_core_f2_boundary_step_f32(
            byte_ids[idx], surprise_inout[idx], t, prev_plen,
            p.f2_coalesce_theta, p.f2_max_patch_bytes,
            &prev_s_raw, &patch_len, &s_fin
        );
        surprise_inout[idx] = s_fin;
        is_break_out[idx]   = uchar(brk);
        p_cnt              += uint(brk);
    }
    f2_prev_s_raw[b] = prev_s_raw;
    f2_patch_len[b]  = patch_len;
    batch_pulse_counts[b] = p_cnt;
}

kernel void k_f2_csr_offsets_and_map(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const uchar* byte_ids               [[buffer(1)]],
    device const uchar* is_break               [[buffer(2)]],
    device const float* surprise               [[buffer(3)]],
    device const uint*  batch_pulse_counts     [[buffer(4)]],
    device uint*        pulse_offsets          [[buffer(5)]], /* [B + 1] */
    device uint*        byte_to_pulse          [[buffer(6)]], /* [B * T] */
    device uint*        pulse_start_bt         [[buffer(7)]], /* [B * T] */
    device uint*        pulse_len              [[buffer(8)]], /* [B * T] */
    device float*       pulse_surprise         [[buffer(9)]], /* [B * T] */
    device uchar*       pulse_ctrl             [[buffer(10)]], /* [B * T] */
    device uint*        idx_s12                [[buffer(11)]],
    device uint*        idx_s2                 [[buffer(12)]],
    device uint*        d_tier_counts          [[buffer(13)]], /* [4]: N_all, N_s12, N_s2, N_g0 */
    device ScarMslIndirectArgs* indirect_args  [[buffer(14)]], /* [3]: hardware indirect dispatch grids! */
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint sg_size                               [[threads_per_simdgroup]]
) {
    (void)batch_pulse_counts;
    uint total_bt = p.B * p.T;
    if (total_bt == 0u) {
        if (tid == 0u) {
            for (uint b = 0u; b <= p.B; ++b) pulse_offsets[b] = 0u;
            d_tier_counts[0] = 0u;
            d_tier_counts[1] = 0u;
            d_tier_counts[2] = 0u;
            d_tier_counts[3] = 0u;
            d_tier_counts[4] = 0u;
            for (uint k = 0u; k < 3u; ++k) {
                indirect_args[k].threadgroupsPerGrid[0] = 1u;
                indirect_args[k].threadgroupsPerGrid[1] = 1u;
                indirect_args[k].threadgroupsPerGrid[2] = 1u;
            }
        }
        return;
    }

    threadgroup uint s_sg_totals[32];
    threadgroup uint s_sg_totals2[32];
    threadgroup uint s_chunk_tot1;
    threadgroup uint s_chunk_tot2;
    uint sg_w   = max(sg_size, 1u);
    uint num_sg = (tg_size + sg_w - 1u) / sg_w;

    /* Phase 1: Parallel multi-chunk inclusive prefix sum over is_break[0..B*T-1] */
    uint running_pulses = 0u;
    for (uint base = 0u; base < total_bt; base += tg_size) {
        uint bt   = base + tid;
        bool act  = (bt < total_bt);
        uint brk  = (act && is_break[bt] != 0u) ? 1u : 0u;
        uint sg_excl = simd_prefix_exclusive_sum(brk);
        if (simd_lane == (sg_w - 1u) || tid == (tg_size - 1u)) {
            s_sg_totals[simd_id] = sg_excl + brk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            uint sg_v   = (simd_lane < num_sg) ? s_sg_totals[simd_lane] : 0u;
            uint sg_off = simd_prefix_exclusive_sum(sg_v);
            if (simd_lane < num_sg) s_sg_totals[simd_lane] = sg_off;
            if (simd_lane == (num_sg - 1u)) s_chunk_tot1 = sg_off + sg_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (act) {
            uint incl_p = running_pulses + s_sg_totals[simd_id] + sg_excl + brk;
            uint pid    = (incl_p > 0u) ? (incl_p - 1u) : 0u;
            byte_to_pulse[bt] = pid;
            if (brk != 0u) {
                pulse_start_bt[pid] = bt;
                pulse_ctrl[pid]     = byte_ids[bt];
            }
        }
        running_pulses += s_chunk_tot1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* Phase 1b: CSR batch offsets + parallel pulse_len & max-surprise reduction per pulse */
    for (uint b = tid; b < p.B; b += tg_size) {
        pulse_offsets[b] = byte_to_pulse[b * p.T];
    }
    if (tid == 0u) {
        pulse_offsets[p.B] = running_pulses;
    }
    for (uint pid = tid; pid < running_pulses; pid += tg_size) {
        uint st_bt  = pulse_start_bt[pid];
        uint end_bt = ((pid + 1u) < running_pulses) ? pulse_start_bt[pid + 1u] : total_bt;
        pulse_len[pid] = end_bt - st_bt;
        uint span_len = (end_bt > st_bt) ? (end_bt - st_bt) : 1u;
        float sum_s = 0.0f;
        for (uint j = st_bt; j < end_bt; ++j) {
            sum_s += surprise[j];
        }
        pulse_surprise[pid] = sum_s / float(span_len);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* Phase 2: Parallel deterministic S12 & S2 index compaction + indirect dispatch args */
    uint running_s12 = 0u;
    uint running_s2  = 0u;
    for (uint base = 0u; base < running_pulses; base += tg_size) {
        uint pid   = base + tid;
        bool act   = (pid < running_pulses);
        float ps   = act ? pulse_surprise[pid] : 0.0f;
        uint f_s12 = (act && !(ps < p.s1_g0_theta)) ? 1u : 0u;
        uint f_s2  = (act &&  (ps >= p.s2_surprise_theta)) ? 1u : 0u;

        uint ex1 = simd_prefix_exclusive_sum(f_s12);
        uint ex2 = simd_prefix_exclusive_sum(f_s2);
        if (simd_lane == (sg_w - 1u) || tid == (tg_size - 1u)) {
            s_sg_totals[simd_id]  = ex1 + f_s12;
            s_sg_totals2[simd_id] = ex2 + f_s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            uint v1 = (simd_lane < num_sg) ? s_sg_totals[simd_lane]  : 0u;
            uint v2 = (simd_lane < num_sg) ? s_sg_totals2[simd_lane] : 0u;
            uint o1 = simd_prefix_exclusive_sum(v1);
            uint o2 = simd_prefix_exclusive_sum(v2);
            if (simd_lane < num_sg) {
                s_sg_totals[simd_lane]  = o1;
                s_sg_totals2[simd_lane] = o2;
            }
            if (simd_lane == (num_sg - 1u)) {
                s_chunk_tot1 = o1 + v1;
                s_chunk_tot2 = o2 + v2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (f_s12 != 0u) idx_s12[running_s12 + s_sg_totals[simd_id]  + ex1] = pid;
        if (f_s2  != 0u) idx_s2 [running_s2  + s_sg_totals2[simd_id] + ex2] = pid;
        running_s12 += s_chunk_tot1;
        running_s2  += s_chunk_tot2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint n_g0 = running_pulses - running_s12;
        d_tier_counts[0] = running_pulses;
        d_tier_counts[1] = running_s12;
        d_tier_counts[2] = running_s2;
        d_tier_counts[3] = n_g0;
        d_tier_counts[4] = 0u; /* Reset dynamic .uscar v2 query hit counter for this window */

        indirect_args[0].threadgroupsPerGrid[0] = max(running_pulses, 1u);
        indirect_args[0].threadgroupsPerGrid[1] = 1u;
        indirect_args[0].threadgroupsPerGrid[2] = 1u;

        indirect_args[1].threadgroupsPerGrid[0] = max(running_s12, 1u);
        indirect_args[1].threadgroupsPerGrid[1] = 1u;
        indirect_args[1].threadgroupsPerGrid[2] = 1u;

        indirect_args[2].threadgroupsPerGrid[0] = max(running_s2, 1u);
        indirect_args[2].threadgroupsPerGrid[1] = 1u;
        indirect_args[2].threadgroupsPerGrid[2] = 1u;
    }
}

kernel void k_f2_pool_compacted_pulses(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const float* hf_raw                 [[buffer(1)]],
    device const float* hw_raw                 [[buffer(2)]],
    device const uint*  pulse_start_bt         [[buffer(3)]],
    device const uint*  pulse_len              [[buffer(4)]],
    device const uint*  d_tier_counts          [[buffer(5)]],
    device float*       pulse_hf_out           [[buffer(6)]],
    device float*       pulse_hw_out           [[buffer(7)]],
    device const float* golden_u_lang          [[buffer(8)]], /* [8, d_world] mandatory GoldenSlice! */
    uint pid                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    uint t_pulsos = d_tier_counts[0];
    if (pid >= t_pulsos) return;

    uint st_bt = pulse_start_bt[pid];
    uint plen  = pulse_len[pid];
    uint Df    = p.d_form;
    uint Dw    = p.d_world;

    threadgroup float s_hf[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_hw[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_red[32];
    threadgroup float s_proj8[SCAR_GOLDEN_SLICE_ROWS];

    /* Exact forward causal accumulation matching scar_engine_cpu.c */
    for (uint c = tid; c < Df; c += tg_size) {
        float acc = hf_raw[st_bt * Df + c];
        for (uint k = 1u; k < plen; ++k) {
            acc = SCAR_F2_POOL_DECAY_F32 * acc + hf_raw[(st_bt + k) * Df + c];
        }
        s_hf[c] = acc;
    }
    for (uint c = tid; c < Dw; c += tg_size) {
        float acc = hw_raw[st_bt * Dw + c];
        for (uint k = 1u; k < plen; ++k) {
            acc = SCAR_F2_POOL_DECAY_F32 * acc + hw_raw[(st_bt + k) * Dw + c];
        }
        s_hw[c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_unit_row_2e_tg(s_hf, s_red, Df, tid, tg_size);
    msl_unit_row_2e_tg(s_hw, s_red, Dw, tid, tg_size);

    /* Mandatory GoldenSlice language-nullspace projection (P_perp_lang = I - U_lang^T U_lang) */
    msl_goldenslice_project_generic<false>(s_hw, s_hw, golden_u_lang, s_proj8, s_red, Dw, tid, tg_size);

    for (uint c = tid; c < Df; c += tg_size) pulse_hf_out[pid * Df + c] = s_hf[c];
    for (uint c = tid; c < Dw; c += tg_size) pulse_hw_out[pid * Dw + c] = s_hw[c];
}

/* ============================================================================
 * 4. Kernel 3: Gosset E8 (1.000 bpw) + FWHT-64 + 2-Bit Ternary Scar Linear
 *    Exact match to scar_simd_e8_ternary_gemm_f32 (scar_codec_simd.c:370-571):
 *      signs_in[c] = scar_rademacher_sign(0ULL, c & 63)
 *      x_rot = (1/8.0f) * FWHT64(x * signs_in)
 *      y = (tau_base / sqrt(I)) * (x_rot @ W_e8^T)
 *        + (gamma_scar / sqrt(I * max(1, r_s))) * ((x_rot @ A_tern^T) @ B_tern^T)
 * ============================================================================ */

#define SCAR_MSL_E8_LUT_H4_STRIDE 3u

inline uint msl_e8_gemm_n_active(
    constant ScarMslGemmParams& gp,
    device const uint* d_tier_counts
) {
    if (gp.tier_slot == 0u) return gp.N_max;
    if (gp.tier_slot == 3u) return d_tier_counts[0];
    if (gp.tier_slot <= 2u) return d_tier_counts[gp.tier_slot];
    return 0u;
}

inline void msl_e8_gemm_load_e8_lut_tg(
    device const float4* lut_e8_f4,
    threadgroup half4* s_lut_h4,
    uint tid,
    uint tg_size
) {
    for (uint cw = tid; cw < 256u; cw += tg_size) {
        s_lut_h4[cw * SCAR_MSL_E8_LUT_H4_STRIDE + 0u] = half4(lut_e8_f4[cw * 2u + 0u]);
        s_lut_h4[cw * SCAR_MSL_E8_LUT_H4_STRIDE + 1u] = half4(lut_e8_f4[cw * 2u + 1u]);
    }
}

/* Single-source FTZ-immune 2^E row amax prep: sanitizes NaN/+-Inf BEFORE uint bit-max reduction! */
inline void msl_e8_gemm_row_2e_prep(
    device const float* x_row,
    uint I,
    threadgroup uint* s_red_u,
    uint tid,
    uint tg_size,
    thread float& out_s1,
    thread float& out_s2,
    thread float& out_inv_s1,
    thread float& out_inv_s2,
    thread int&   out_row_e,
    thread bool&  out_need_2e,
    thread bool&  out_is_zero
) {
    uint local_amax_u = 0u;
    for (uint c = tid; c < I; c += tg_size) {
        uint ax_u = as_type<uint>(msl_sanitize_f32(x_row[c])) & 0x7FFFFFFFu;
        if (ax_u > local_amax_u) local_amax_u = ax_u;
    }
    uint row_amax_u = msl_tg_reduce_max_uint(local_amax_u, s_red_u, tid, tg_size);
    if (row_amax_u == 0u) {
        out_s1 = 1.0f; out_s2 = 1.0f; out_inv_s1 = 1.0f; out_inv_s2 = 1.0f;
        out_row_e = 0; out_need_2e = false; out_is_zero = true;
        return;
    }
    out_is_zero = false;
    if (row_amax_u < SCAR_GEMM_2E_DEADBAND_LO_BITS || row_amax_u > SCAR_GEMM_2E_DEADBAND_HI_BITS) {
        int z_dum = 0;
        msl_pow2_scales_from_amax_bits_2e(
            row_amax_u, out_s1, out_s2, out_inv_s1, out_inv_s2, out_row_e, z_dum
        );
        out_need_2e = (z_dum == 0);
    } else {
        out_s1 = 1.0f; out_s2 = 1.0f; out_inv_s1 = 1.0f; out_inv_s2 = 1.0f;
        out_row_e = 0; out_need_2e = false;
    }
}

/* Single-source FWHT-64 tile transform shared by fused GEMM (EmitHalf=false) and 1-TG pre-stage (EmitHalf=true).
 * When EmitHalf=true, emits per-block-64 2^E-normalized half2 x_rot (immune to mixed-scale subnormal FTZ down to 2^-126!). */
template <bool EmitHalf>
inline void msl_e8_gemm_fwht64_tile_tg(
    device const float* x_row,
    device const float* signs_in64,
    uint i_base,
    uint tile_I,
    bool need_row_2e,
    float row_s1,
    float row_s2,
    int row_e,
    uint simd_id,
    uint simd_lane,
    uint num_simd_groups,
    threadgroup float* s_xrot,
    device half* pre_xrot_h_row,
    device float* pre_blk_sc_row
) {
    uint tile_blks64 = tile_I / 64u;
    for (uint blk = simd_id; blk < tile_blks64; blk += num_simd_groups) {
        uint local_off = blk * 64u;
        uint c0 = local_off + 2u * simd_lane;
        uint c1 = c0 + 1u;
        float x0 = msl_sanitize_f32(x_row[i_base + c0]);
        float x1 = msl_sanitize_f32(x_row[i_base + c1]);
        if (need_row_2e) {
            x0 = msl_scale_2e_ftz_safe(x0, row_s1, row_s2, -row_e);
            x1 = msl_scale_2e_ftz_safe(x1, row_s1, row_s2, -row_e);
        }
        float v0 = x0 * signs_in64[2u * simd_lane];
        float v1 = x1 * signs_in64[2u * simd_lane + 1u];
        msl_fwht64_simd32_norm(v0, v1, simd_lane);
        s_xrot[c0] = v0;
        s_xrot[c1] = v1;
        if (EmitHalf) {
            uint bmax_u = simd_max(max(as_type<uint>(v0) & 0x7FFFFFFFu, as_type<uint>(v1) & 0x7FFFFFFFu));
            half vh0 = half(0.0h);
            half vh1 = half(0.0h);
            float blk_sc = 0.0f;
            if (bmax_u != 0u) {
                float bs1 = 1.0f, bs2 = 1.0f, bi1 = 1.0f, bi2 = 1.0f;
                int e_blk = 0, bz = 0;
                msl_pow2_scales_from_amax_bits_2e(bmax_u, bs1, bs2, bi1, bi2, e_blk, bz);
                if (bz == 0 && e_blk >= -149 && e_blk <= 126) {
                    if (e_blk == 0) {
                        vh0 = half(v0);
                        vh1 = half(v1);
                        blk_sc = 1.0f;
                    } else {
                        vh0 = half(msl_scale_2e_ftz_safe(v0, bs1, bs2, -e_blk));
                        vh1 = half(msl_scale_2e_ftz_safe(v1, bs1, bs2, -e_blk));
                        blk_sc = (e_blk >= -126)
                            ? msl_pow2_exact_f32(e_blk)
                            : as_type<float>(1u << uint(e_blk + 149));
                    }
                }
            }
            ((device half2*)(pre_xrot_h_row + i_base + local_off))[simd_lane] = half2(vh0, vh1);
            if (simd_lane == 0u) {
                pre_blk_sc_row[(i_base >> 6u) + blk] = blk_sc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* Single-source 2-bit ternary A_tern @ s_xrot accumulator shared by fused SRAM (s_ztern) and 1-TG pre-stage (pre_ztern). */
template <typename ZPtr>
inline void msl_e8_gemm_a_tern_accum_tg(
    device const uchar* a_tern_2bit,
    threadgroup const float* s_xrot,
    ZPtr z_dst,
    uint r_base,
    uint r_tile,
    uint i_base,
    uint tile_I,
    uint total_a_bytes,
    bool overwrite_init,
    uint simd_id,
    uint simd_lane,
    uint num_simd_groups
) {
    uint a_byte_off   = i_base >> 2u;
    uint tile_a_bytes = scar_core_ternary_row_bytes(tile_I);
    for (uint r_loc = simd_id; r_loc < r_tile; r_loc += num_simd_groups) {
        device const uchar* a_row = a_tern_2bit + ulong(r_base + r_loc) * ulong(total_a_bytes) + ulong(a_byte_off);
        float acc_lane = 0.0f;
        for (uint bi = simd_lane; bi < tile_a_bytes; bi += 32u) {
            uchar pk = a_row[bi];
            if (pk == 0u) continue;
            uint cb = bi * 4u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                uint c_idx = cb + sub;
                if (c_idx >= tile_I) break;
                uchar cd = (pk >> (sub * 2u)) & 3u;
                if (cd == 1u) acc_lane += s_xrot[c_idx];
                else if (cd == 2u) acc_lane -= s_xrot[c_idx];
            }
        }
        float acc_a = simd_sum(msl_sanitize_f32(acc_lane));
        if (simd_lane == 0u) {
            float clean_a = msl_sanitize_f32(acc_a);
            if (overwrite_init) {
                z_dst[r_loc] = clean_a;
            } else {
                z_dst[r_loc] = msl_sanitize_f32(z_dst[r_loc] + clean_a);
            }
        }
    }
}

/* Single-source 2-bit ternary B_tern @ s_ztern epilogue shared by fused GEMM and pre-staged consumer. */
inline void msl_e8_gemm_b_tern_accum_tile(
    device const uchar* b_tern_2bit,
    threadgroup const float* s_ztern,
    threadgroup float* s_yacc,
    device float* y_row,
    bool use_s_yacc,
    uint o_begin,
    uint o_end,
    uint r_base,
    uint r_tile,
    uint b_packed_bytes,
    float scale_scar,
    uint tid,
    uint tg_size
) {
    uint r_bytes_lim = scar_core_ternary_row_bytes(r_tile);
    uint b_byte_off  = r_base >> 2u;
    for (uint o = o_begin + tid; o < o_end; o += tg_size) {
        device const uchar* b_row = b_tern_2bit + ulong(o) * ulong(b_packed_bytes) + ulong(b_byte_off);
        float dot_b = 0.0f;
        for (uint bi = 0u; bi < r_bytes_lim; ++bi) {
            uchar pk = b_row[bi];
            if (pk == 0u) continue;
            uint rb = bi * 4u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                uint r_idx = rb + sub;
                if (r_idx >= r_tile) break;
                uchar cd = (pk >> (sub * 2u)) & 3u;
                if (cd == 1u) dot_b += s_ztern[r_idx];
                else if (cd == 2u) dot_b -= s_ztern[r_idx];
            }
        }
        float add_b = msl_sanitize_f32(scale_scar * msl_sanitize_f32(dot_b));
        if (use_s_yacc) s_yacc[o - o_begin] = msl_sanitize_f32(s_yacc[o - o_begin] + add_b);
        else            y_row[o]            = msl_sanitize_f32(y_row[o] + add_b);
    }
}

/* Wave 6B+6C: Per-octad native FP16 half4 FMA (0-ULP E8 LUT), scaled by exact FP32 E8-MultiShell multiplier on float4 promotion (0 B extra SRAM) */
inline float msl_e8_octad4_dot_h4(
    half4 rx0, half4 rx1, half4 rx2, half4 rx3,
    half4 rx4, half4 rx5, half4 rx6, half4 rx7,
    uchar4 c4,
    uint sh16,
    uint oct0,
    threadgroup const half4* s_lut_h4
) {
    if (as_type<uint>(c4) == 0u) return 0.0f;
    uint l0 = uint(c4.x) * SCAR_MSL_E8_LUT_H4_STRIDE;
    uint l1 = uint(c4.y) * SCAR_MSL_E8_LUT_H4_STRIDE;
    uint l2 = uint(c4.z) * SCAR_MSL_E8_LUT_H4_STRIDE;
    uint l3 = uint(c4.w) * SCAR_MSL_E8_LUT_H4_STRIDE;
    float m0 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 0u));
    float m1 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 1u));
    float m2 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 2u));
    float m3 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 3u));
    float4 acc = m0 * float4(fma(rx0, s_lut_h4[l0 + 0u], rx1 * s_lut_h4[l0 + 1u]))
               + m1 * float4(fma(rx2, s_lut_h4[l1 + 0u], rx3 * s_lut_h4[l1 + 1u]))
               + m2 * float4(fma(rx4, s_lut_h4[l2 + 0u], rx5 * s_lut_h4[l2 + 1u]))
               + m3 * float4(fma(rx6, s_lut_h4[l3 + 0u], rx7 * s_lut_h4[l3 + 1u]));
    return (acc.x + acc.y) + (acc.z + acc.w);
}

/* Wave 6B: 1-TG Pre-Stage Kernel — computes 2^E scaling, FWHT-64 (half2 + per-block-64 2^E scale),
 * and full A_tern @ x_rot ONCE per active token (eliminates 2x..256x redundant reads across o_tiles!) */
kernel void k_e8_fwht64_gemm_prestage(
    constant ScarMslGemmParams& gp             [[buffer(0)]],
    device const float* x_in                   [[buffer(1)]],
    device const uchar* a_tern_2bit            [[buffer(2)]],
    device const float* signs_in64             [[buffer(3)]],
    device const uint*  idx_map                [[buffer(4)]],
    device const uint*  d_tier_counts          [[buffer(5)]],
    device ScarMslGemmPreMeta* pre_meta        [[buffer(6)]],
    device half*        pre_xrot_h             [[buffer(7)]],
    device float*       pre_blk_sc             [[buffer(8)]],
    device float*       pre_ztern              [[buffer(9)]],
    uint  tok_id                               [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  tg_size                              [[threads_per_threadgroup]],
    uint  simd_lane                            [[thread_index_in_simdgroup]],
    uint  simd_id                              [[simdgroup_index_in_threadgroup]]
) {
    uint n_active = msl_e8_gemm_n_active(gp, d_tier_counts);
    if (tok_id >= n_active) return;

    uint I = gp.I;
    float tau_clean = msl_sanitize_f32(gp.tau_base);
    float gam_clean = msl_sanitize_f32(gp.gamma_scar);
    if (I == 0u || (I & 63u) != 0u || !msl_op_is_active(tau_clean, gp.r_s, gam_clean)) {
        if (tid == 0u) {
            ScarMslGemmPreMeta zm = { 1.0f, 1.0f, 0, SCAR_GEMM_PRE_FLAG_ROW_ZERO };
            pre_meta[tok_id] = zm;
        }
        return;
    }

    threadgroup float4 s_xrot4[256]; /* 4 KiB */
    threadgroup float* s_xrot = (threadgroup float*)s_xrot4;
    threadgroup uint   s_red_u[32];  /* 128 B */

    uint row_idx = (gp.use_indirect != 0u) ? idx_map[tok_id] : tok_id;
    device const float* x_row = x_in + ulong(row_idx) * ulong(I);

    float row_s1 = 1.0f, row_s2 = 1.0f, row_inv_s1 = 1.0f, row_inv_s2 = 1.0f;
    int row_e = 0;
    bool need_row_2e = false, row_is_zero = false;
    msl_e8_gemm_row_2e_prep(
        x_row, I, s_red_u, tid, tg_size,
        row_s1, row_s2, row_inv_s1, row_inv_s2, row_e, need_row_2e, row_is_zero
    );

    if (tid == 0u) {
        ScarMslGemmPreMeta m;
        m.inv_s1 = row_inv_s1;
        m.inv_s2 = row_inv_s2;
        m.row_e  = row_e;
        m.flags  = (row_is_zero ? SCAR_GEMM_PRE_FLAG_ROW_ZERO : 0u) |
                   (need_row_2e ? SCAR_GEMM_PRE_FLAG_NEED_2E  : 0u);
        pre_meta[tok_id] = m;
    }
    if (row_is_zero) return;

    bool has_scar        = (gp.r_s > 0u && msl_abs_f32(gam_clean) > 0.0f);
    uint total_a_bytes   = scar_core_ternary_row_bytes(I);
    uint num_blks64      = I >> 6u;
    uint num_simd_groups = msl_num_simdgroups(tg_size);

    device half*  xrot_h_row = pre_xrot_h + ulong(tok_id) * ulong(I);
    device float* blk_sc_row = pre_blk_sc + ulong(tok_id) * ulong(num_blks64);
    device float* ztern_row  = pre_ztern  + ulong(tok_id) * ulong(max(gp.r_s, 1u));

    for (uint i_base = 0u; i_base < I; i_base += 1024u) {
        uint tile_I = min(1024u, I - i_base);
        msl_e8_gemm_fwht64_tile_tg<true>(
            x_row, signs_in64, i_base, tile_I,
            need_row_2e, row_s1, row_s2, row_e,
            simd_id, simd_lane, num_simd_groups,
            s_xrot, xrot_h_row, blk_sc_row
        );
        if (has_scar) {
            msl_e8_gemm_a_tern_accum_tg(
                a_tern_2bit, s_xrot, ztern_row,
                0u, gp.r_s, i_base, tile_I, total_a_bytes,
                (i_base == 0u), simd_id, simd_lane, num_simd_groups
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 6B: Pre-Staged E8 + 2-Bit Ternary Consumer Kernel (unlimited o_tiles <= 65535, 8 KiB SRAM,
 * s_yacc ALWAYS in SRAM, per-octad half4 FMA with per-block-64 2^E scale -> float4 promotion!) */
kernel void k_e8_fwht64_ternary_gemm_pre(
    constant ScarMslGemmParams& gp             [[buffer(0)]],
    device const ScarMslGemmPreMeta* pre_meta  [[buffer(1)]],
    device const half*  pre_xrot_h             [[buffer(2)]],
    device const float* pre_blk_sc             [[buffer(3)]],
    device const float* pre_ztern              [[buffer(4)]],
    device const uchar* codes_u8               [[buffer(5)]],
    device const uchar* b_tern_2bit            [[buffer(6)]],
    device const float4* lut_e8_f4             [[buffer(7)]],
    device const uint*  idx_map                [[buffer(8)]],
    device const uint*  d_tier_counts          [[buffer(9)]],
    device float*       y_out                  [[buffer(10)]],
    device const ushort* shells_u16            [[buffer(11)]],
    uint2 tg_pos                               [[threadgroup_position_in_grid]],
    uint2 num_tgs                              [[threadgroups_per_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint2 tg_dims                              [[threads_per_threadgroup]],
    uint  simd_lane                            [[thread_index_in_simdgroup]],
    uint  simd_id                              [[simdgroup_index_in_threadgroup]]
) {
    uint tg_size  = tg_dims.x;
    uint tok_id   = tg_pos.x;
    uint n_active = msl_e8_gemm_n_active(gp, d_tier_counts);
    if (tok_id >= n_active) return;

    uint O             = gp.O;
    uint n_o_tiles     = max(num_tgs.y, 1u);
    uint rows_per_tile = (O + n_o_tiles - 1u) / n_o_tiles;
    uint o_begin       = tg_pos.y * rows_per_tile;
    uint o_end         = min(O, o_begin + rows_per_tile);
    if (o_begin >= o_end) return;

    uint tile_o = o_end - o_begin;
    if (tile_o > SCAR_METAL_GEMM_O_TILE_ROWS) return;

    uint row_idx    = (gp.use_indirect != 0u) ? idx_map[tok_id] : tok_id;
    uint I          = gp.I;
    float tau_clean = msl_sanitize_f32(gp.tau_base);
    float gam_clean = msl_sanitize_f32(gp.gamma_scar);
    bool has_scar   = (gp.r_s > 0u && msl_abs_f32(gam_clean) > 0.0f);

    device float* y_row = y_out + ulong(row_idx) * ulong(O);
    if (I == 0u || (I & 63u) != 0u || !msl_op_is_active(tau_clean, gp.r_s, gam_clean)) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) y_row[o] = 0.0f;
        return;
    }

    ScarMslGemmPreMeta meta = pre_meta[tok_id];
    if ((meta.flags & SCAR_GEMM_PRE_FLAG_ROW_ZERO) != 0u) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) y_row[o] = 0.0f;
        return;
    }

    /* 8.0 KiB SRAM total (no s_xrot4!): 6 KiB E8 half4 LUT + 1 KiB s_yacc + 1 KiB s_ztern */
    threadgroup half4 s_lut_h4[256u * SCAR_MSL_E8_LUT_H4_STRIDE];
    threadgroup float s_yacc[SCAR_METAL_GEMM_O_TILE_ROWS];
    threadgroup float s_ztern[256];

    if (tau_clean != 0.0f) {
        msl_e8_gemm_load_e8_lut_tg(lut_e8_f4, s_lut_h4, tid, tg_size);
    }
    for (uint oi = tid; oi < tile_o; oi += tg_size) s_yacc[oi] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_base     = tau_clean / sqrt(float(max(I, 1u)));
    float scale_scar     = has_scar ? (gam_clean / sqrt(float(max(I, 1u)) * float(max(gp.r_s, 1u)))) : 0.0f;
    uint total_e8_groups = I / 8u;
    uint num_blks64      = I >> 6u;
    uint b_packed_bytes  = scar_core_ternary_row_bytes(gp.r_s);
    uint num_simd_groups = msl_num_simdgroups(tg_size);

    if (tau_clean != 0.0f) {
        device const half*  xrot_h_row = pre_xrot_h + ulong(tok_id) * ulong(I);
        device const float* blk_sc_row = pre_blk_sc + ulong(tok_id) * ulong(num_blks64);
        for (uint i_base = 0u; i_base < I; i_base += 1024u) {
            uint tile_I       = min(1024u, I - i_base);
            uint g_off        = i_base / 8u;
            uint tile_groups4 = (tile_I / 8u) >> 2u;
            bool lane_active  = (simd_lane < tile_groups4);
            half4 rx0 = half4(0.0h), rx1 = half4(0.0h), rx2 = half4(0.0h), rx3 = half4(0.0h);
            half4 rx4 = half4(0.0h), rx5 = half4(0.0h), rx6 = half4(0.0h), rx7 = half4(0.0h);
            float blk_sc = 0.0f;
            if (lane_active) {
                device const half4* xh4 = (device const half4*)(xrot_h_row + i_base);
                uint xb = simd_lane * 8u;
                rx0 = xh4[xb + 0u]; rx1 = xh4[xb + 1u];
                rx2 = xh4[xb + 2u]; rx3 = xh4[xb + 3u];
                rx4 = xh4[xb + 4u]; rx5 = xh4[xb + 5u];
                rx6 = xh4[xb + 6u]; rx7 = xh4[xb + 7u];
                blk_sc = blk_sc_row[(i_base >> 6u) + (simd_lane >> 1u)];
            }
            for (uint o = o_begin + simd_id; o < o_end; o += num_simd_groups) {
                float dot_lane = 0.0f;
                if (lane_active) {
                    device const uchar4* w_codes4 = (device const uchar4*)(codes_u8 + ulong(o) * ulong(total_e8_groups) + ulong(g_off));
                    uint b64_idx = (i_base >> 6u) + (simd_lane >> 1u);
                    uint sh16 = uint(shells_u16[ulong(o) * ulong(num_blks64) + ulong(b64_idx)]);
                    uint oct0 = (simd_lane & 1u) << 2u;
                    dot_lane = msl_e8_octad4_dot_h4(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, w_codes4[simd_lane], sh16, oct0, s_lut_h4) * blk_sc;
                }
                float dot_e8 = simd_sum(msl_sanitize_f32(dot_lane));
                if (simd_lane == 0u) {
                    float add_e8 = msl_sanitize_f32(scale_base * msl_sanitize_f32(dot_e8));
                    s_yacc[o - o_begin] = msl_sanitize_f32(s_yacc[o - o_begin] + add_e8);
                }
            }
        }
        /* Unconditional cross-SIMD barrier (E8 writes by simd_id, B_tern/epilogue read by tid!) */
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (has_scar) {
        device const float* ztern_row = pre_ztern + ulong(tok_id) * ulong(gp.r_s);
        for (uint r_base = 0u; r_base < gp.r_s; r_base += 256u) {
            uint r_tile = min(256u, gp.r_s - r_base);
            for (uint r = tid; r < r_tile; r += tg_size) s_ztern[r] = ztern_row[r_base + r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_e8_gemm_b_tern_accum_tile(
                b_tern_2bit, s_ztern, s_yacc, y_row, true,
                o_begin, o_end, r_base, r_tile, b_packed_bytes, scale_scar, tid, tg_size
            );
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool need_row_2e = ((meta.flags & SCAR_GEMM_PRE_FLAG_NEED_2E) != 0u);
    for (uint o = o_begin + tid; o < o_end; o += tg_size) {
        float v = msl_sanitize_f32(s_yacc[o - o_begin]);
        if (need_row_2e) v = msl_scale_2e_ftz_safe(v, meta.inv_s1, meta.inv_s2, meta.row_e);
        y_row[o] = v;
    }
}

kernel void k_e8_fwht64_ternary_gemm(
    constant ScarMslGemmParams& gp             [[buffer(0)]],
    device const float* x_in                   [[buffer(1)]],
    device const uchar* codes_u8               [[buffer(2)]],
    device const uchar* a_tern_2bit            [[buffer(3)]],
    device const uchar* b_tern_2bit            [[buffer(4)]],
    device const float* signs_in64             [[buffer(5)]], /* [64] 64-periodic signs */
    device const float4* lut_e8_f4             [[buffer(6)]], /* [256 * 2] float4 staged into 0-ULP half4 SRAM */
    device const uint*  idx_map                [[buffer(7)]],
    device const uint*  d_tier_counts          [[buffer(8)]],
    device float*       y_out                  [[buffer(9)]],
    device const ushort* shells_u16            [[buffer(10)]],
    uint2 tg_pos                               [[threadgroup_position_in_grid]],
    uint2 num_tgs                              [[threadgroups_per_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint2 tg_dims                              [[threads_per_threadgroup]],
    uint  simd_lane                            [[thread_index_in_simdgroup]],
    uint  simd_id                              [[simdgroup_index_in_threadgroup]]
) {
    uint tg_size  = tg_dims.x;
    uint tok_id   = tg_pos.x;
    uint n_active = msl_e8_gemm_n_active(gp, d_tier_counts);
    if (tok_id >= n_active) return;

    uint O = gp.O;
    uint n_o_tiles     = max(num_tgs.y, 1u);
    uint rows_per_tile = (O + n_o_tiles - 1u) / n_o_tiles;
    uint o_begin       = tg_pos.y * rows_per_tile;
    uint o_end         = min(O, o_begin + rows_per_tile);
    if (o_begin >= o_end) return;

    uint tile_o     = o_end - o_begin;
    bool use_s_yacc = (tile_o <= SCAR_METAL_GEMM_O_TILE_ROWS);
    uint row_idx    = (gp.use_indirect != 0u) ? idx_map[tok_id] : tok_id;
    uint I          = gp.I;
    float tau_clean = msl_sanitize_f32(gp.tau_base);
    float gam_clean = msl_sanitize_f32(gp.gamma_scar);
    bool has_scar   = (gp.r_s > 0u && msl_abs_f32(gam_clean) > 0.0f);

    /* ~12.125 KiB SRAM total: all 256 Gosset E8 entries are exact half-integers {-2,-1.5,-1,0,1,1.5,2} (0-ULP in half4!) */
    threadgroup half4  s_lut_h4[256u * SCAR_MSL_E8_LUT_H4_STRIDE]; /* 6 KiB (stride-3 coprime to 8 bank-pairs) */
    threadgroup float4 s_xrot4[256];                               /* 4 KiB (16B-aligned; narrowed to float*) */
    threadgroup float* s_xrot = (threadgroup float*)s_xrot4;
    threadgroup float  s_ztern[256];                               /* 1 KiB */
    threadgroup float  s_yacc[SCAR_METAL_GEMM_O_TILE_ROWS];        /* 1 KiB */
    threadgroup uint   s_red_u[32];                                /* 128 B */

    device float* y_row = y_out + ulong(row_idx) * ulong(O);
    if (I == 0u || (I & 63u) != 0u || !msl_op_is_active(tau_clean, gp.r_s, gam_clean)) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) y_row[o] = 0.0f;
        return;
    }

    device const float* x_row = x_in + ulong(row_idx) * ulong(I);
    float row_s1 = 1.0f, row_s2 = 1.0f, row_inv_s1 = 1.0f, row_inv_s2 = 1.0f;
    int row_e = 0;
    bool need_row_2e = false, row_is_zero = false;
    msl_e8_gemm_row_2e_prep(
        x_row, I, s_red_u, tid, tg_size,
        row_s1, row_s2, row_inv_s1, row_inv_s2, row_e, need_row_2e, row_is_zero
    );
    if (row_is_zero) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) y_row[o] = 0.0f;
        return;
    }

    msl_e8_gemm_load_e8_lut_tg(lut_e8_f4, s_lut_h4, tid, tg_size);
    if (use_s_yacc) {
        for (uint oi = tid; oi < tile_o; oi += tg_size) s_yacc[oi] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) y_row[o] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    float scale_base     = tau_clean / sqrt(float(max(I, 1u)));
    float scale_scar     = has_scar ? (gam_clean / sqrt(float(max(I, 1u)) * float(max(gp.r_s, 1u)))) : 0.0f;
    uint total_e8_groups = I / 8u;
    uint total_a_bytes   = scar_core_ternary_row_bytes(I);
    uint b_packed_bytes  = scar_core_ternary_row_bytes(gp.r_s);
    uint num_simd_groups = msl_num_simdgroups(tg_size);

    uint r_lim_outer = has_scar ? gp.r_s : 1u;
    for (uint r_base = 0u; r_base < r_lim_outer; r_base += 256u) {
        uint r_tile = has_scar ? min(256u, gp.r_s - r_base) : 0u;
        if (r_tile > 0u) {
            for (uint r = tid; r < r_tile; r += tg_size) s_ztern[r] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i_base = 0u; i_base < I; i_base += 1024u) {
            uint tile_I = min(1024u, I - i_base);
            msl_e8_gemm_fwht64_tile_tg<false>(
                x_row, signs_in64, i_base, tile_I,
                need_row_2e, row_s1, row_s2, row_e,
                simd_id, simd_lane, num_simd_groups,
                s_xrot, nullptr, nullptr
            );

            if (r_tile > 0u) {
                msl_e8_gemm_a_tern_accum_tg(
                    a_tern_2bit, s_xrot, s_ztern,
                    r_base, r_tile, i_base, tile_I, total_a_bytes,
                    false, simd_id, simd_lane, num_simd_groups
                );
            }

            if (r_base == 0u && tau_clean != 0.0f) {
                uint g_off        = i_base / 8u;
                uint tile_groups4 = (tile_I / 8u) >> 2u; /* exact: 2..32 since tile_I <= 1024 and tile_I % 64 == 0 */
                bool lane_active  = (simd_lane < tile_groups4);
                /* Hoist this lane's 4 octads (8 float4s) into registers once: 0 s_xrot4 SRAM traffic in o-loop! */
                float4 rx0 = float4(0.0f), rx1 = float4(0.0f), rx2 = float4(0.0f), rx3 = float4(0.0f);
                float4 rx4 = float4(0.0f), rx5 = float4(0.0f), rx6 = float4(0.0f), rx7 = float4(0.0f);
                if (lane_active) {
                    uint xb = simd_lane * 8u;
                    rx0 = s_xrot4[xb + 0u]; rx1 = s_xrot4[xb + 1u];
                    rx2 = s_xrot4[xb + 2u]; rx3 = s_xrot4[xb + 3u];
                    rx4 = s_xrot4[xb + 4u]; rx5 = s_xrot4[xb + 5u];
                    rx6 = s_xrot4[xb + 6u]; rx7 = s_xrot4[xb + 7u];
                }
                /* 100% coalesced 128B uchar4 burst + register rx0..rx7 + exact 0-ULP half4 E8 LUT + MultiShell */
                uint num_blks64 = I >> 6u;
                for (uint o = o_begin + simd_id; o < o_end; o += num_simd_groups) {
                    float dot_lane = 0.0f;
                    if (lane_active) {
                        device const uchar4* w_codes4 = (device const uchar4*)(codes_u8 + ulong(o) * ulong(total_e8_groups) + ulong(g_off));
                        uchar4 c4 = w_codes4[simd_lane];
                        if (as_type<uint>(c4) != 0u) {
                            uint b64_idx = (i_base >> 6u) + (simd_lane >> 1u);
                            uint sh16 = uint(shells_u16[ulong(o) * ulong(num_blks64) + ulong(b64_idx)]);
                            uint oct0 = (simd_lane & 1u) << 2u;
                            float m0 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 0u));
                            float m1 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 1u));
                            float m2 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 2u));
                            float m3 = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, oct0 + 3u));
                            uint l0 = uint(c4.x) * SCAR_MSL_E8_LUT_H4_STRIDE;
                            uint l1 = uint(c4.y) * SCAR_MSL_E8_LUT_H4_STRIDE;
                            uint l2 = uint(c4.z) * SCAR_MSL_E8_LUT_H4_STRIDE;
                            uint l3 = uint(c4.w) * SCAR_MSL_E8_LUT_H4_STRIDE;
                            dot_lane += m0 * (dot(rx0, float4(s_lut_h4[l0 + 0u])) + dot(rx1, float4(s_lut_h4[l0 + 1u])))
                                      + m1 * (dot(rx2, float4(s_lut_h4[l1 + 0u])) + dot(rx3, float4(s_lut_h4[l1 + 1u])))
                                      + m2 * (dot(rx4, float4(s_lut_h4[l2 + 0u])) + dot(rx5, float4(s_lut_h4[l2 + 1u])))
                                      + m3 * (dot(rx6, float4(s_lut_h4[l3 + 0u])) + dot(rx7, float4(s_lut_h4[l3 + 1u])));
                        }
                    }
                    float dot_e8 = simd_sum(msl_sanitize_f32(dot_lane));
                    if (simd_lane == 0u) {
                        float add_e8 = msl_sanitize_f32(scale_base * msl_sanitize_f32(dot_e8));
                        if (use_s_yacc) s_yacc[o - o_begin] = msl_sanitize_f32(s_yacc[o - o_begin] + add_e8);
                        else            y_row[o]            = msl_sanitize_f32(y_row[o] + add_e8);
                    }
                }
            }
            if (use_s_yacc) threadgroup_barrier(mem_flags::mem_threadgroup);
            else            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (r_tile > 0u) {
            msl_e8_gemm_b_tern_accum_tile(
                b_tern_2bit, s_ztern, s_yacc, y_row, use_s_yacc,
                o_begin, o_end, r_base, r_tile, b_packed_bytes, scale_scar, tid, tg_size
            );
            if (use_s_yacc) threadgroup_barrier(mem_flags::mem_threadgroup);
            else            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    if (use_s_yacc) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) {
            float v = msl_sanitize_f32(s_yacc[o - o_begin]);
            if (need_row_2e) v = msl_scale_2e_ftz_safe(v, row_inv_s1, row_inv_s2, row_e);
            y_row[o] = v;
        }
    } else if (need_row_2e) {
        for (uint o = o_begin + tid; o < o_end; o += tg_size) {
            y_row[o] = msl_scale_2e_ftz_safe(msl_sanitize_f32(y_row[o]), row_inv_s1, row_inv_s2, row_e);
        }
    }
}

/* ============================================================================
 * 5. Kernel 4: SCache O(1) Associative Memory Bus (Exact Match to scar_engine_cpu.c:1068-1335)
 * ============================================================================ */

/* Packs [hf_p, hw_p] -> qkv_in_out for indirect BUS_QKV_E8 GEMM */
kernel void k_pack_qkv_in_indirect(
    constant ScarMslBusParams& bp              [[buffer(0)]],
    device const float* pulse_hf               [[buffer(1)]],
    device const float* pulse_hw               [[buffer(2)]],
    device const uint*  d_tier_counts          [[buffer(3)]],
    device float*       qkv_in_out             [[buffer(4)]],
    uint pid                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (pid >= d_tier_counts[0]) return;
    uint Df = bp.d_form;
    uint Dw = bp.d_world;
    device float* dst = qkv_in_out + pid * (Df + Dw);
    for (uint c = tid; c < Df; c += tg_size) dst[c] = pulse_hf[pid * Df + c];
    for (uint c = tid; c < Dw; c += tg_size) dst[Df + c] = pulse_hw[pid * Dw + c];
}

/* Cleans Q/K (optional Behrens-Scharf + 1-Hop Causal Binding), V, beta, optional ProperTime SO(2), and optional Tri-Compass */
kernel void k_bus_prep_qkv_and_tricompass(
    constant ScarMslBusParams& bp              [[buffer(0)]],
    device const float* qkv_proj               [[buffer(1)]], /* [T_pulsos, out_qkv] */
    device const float* pulse_hw               [[buffer(2)]], /* [T_pulsos, d_world] */
    device const float* pulse_surprise         [[buffer(3)]], /* [T_pulsos] */
    device const uchar* pulse_ctrl             [[buffer(4)]], /* [T_pulsos] */
    device const uint*  pulse_offsets          [[buffer(5)]], /* [B + 1] */
    device const float* behrens_scharf         [[buffer(6)]], /* [16, d_key] */
    device const float* golden_u_lang          [[buffer(7)]], /* [8, d_world] */
    device float*       k_prev_state           [[buffer(8)]], /* [B, d_key] */
    device uchar*       has_prev_key           [[buffer(9)]], /* [B] */
    device float*       proper_time            [[buffer(10)]], /* [B] */
    device float*       h_origin_state         [[buffer(11)]], /* [B, d_world] */
    device float*       h_prev_state           [[buffer(12)]], /* [B, d_world] */
    device float*       q_all_out              [[buffer(13)]], /* [T_pulsos, d_key] */
    device float*       k_all_out              [[buffer(14)]], /* [T_pulsos, d_key] */
    device float*       v_all_out              [[buffer(15)]], /* [T_pulsos, d_bus] */
    device float*       bet_all_out            [[buffer(16)]], /* [T_pulsos, G] */
    device float*       tri_in_out             [[buffer(17)]], /* [T_pulsos, 3 * d_world] */
    device float*       pulse_hf_inout         [[buffer(18)]], /* [T_pulsos, d_form] */
    uint b                                     [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (b >= bp.B) return;
    uint p0 = pulse_offsets[b];
    uint p1 = pulse_offsets[b + 1u];
    if (p0 >= p1) return;

    uint Df = bp.d_form;
    uint Dk = bp.d_key;
    uint Db = bp.d_bus;
    uint Dw = bp.d_world;
    uint G  = max(bp.num_subspaces, 1u);
    uint out_qkv = (bp.qkv_rows >= (2u * Dk + Db + G))
        ? bp.qkv_rows
        : scar_core_model_qkv_rows(Dk, Db, G);

    /* ~24.19 KiB SRAM total (supports d_form/d_world/d_bus/d_key <= SCAR_METAL_MAX_MODEL_DIM = 2048 < 32 KiB limit);
     * k_prev streams directly in device state k_prev_state[b, Dk] with mem_device|mem_threadgroup barriers. */
    threadgroup float s_q[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_kclean[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_work[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_proj8[SCAR_BEHRENS_TOTAL_ROWS];
    threadgroup float s_red[32];

    device float* k_prev = k_prev_state   + ulong(b) * ulong(Dk);
    device float* h_orig = h_origin_state + ulong(b) * ulong(Dw);
    device float* h_prev = h_prev_state   + ulong(b) * ulong(Dw);

    bool has_prev = (has_prev_key[b] != 0u);
    if (has_prev) {
        (void)msl_sanitize_state_unit_vec_dev(k_prev, s_red, Dk, tid, tg_size);
    }

    bool in_prompt = false;
    if (bp.lean_mode == 0u && bp.has_tri_compass != 0u) {
        float orig_n2 = msl_sanitize_state_unit_vec_dev(h_orig, s_red, Dw, tid, tg_size);
        (void)msl_sanitize_state_unit_vec_dev(h_prev, s_red, Dw, tid, tg_size);
        in_prompt = (orig_n2 < SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32);
    }
    float prop_t   = scar_core_clamp_proper_time_f32(proper_time[b]);

    for (uint p = p0; p < p1; ++p) {
        device const float* yrow = qkv_proj + ulong(p) * ulong(out_qkv);
        device const float* hwp  = pulse_hw + ulong(p) * ulong(Dw);

        /* 1. unit_2e + optional Behrens-Scharf clean on Q and K */
        for (uint c = tid; c < Dk; c += tg_size) {
            s_q[c]      = yrow[c];
            s_kclean[c] = yrow[Dk + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_unit_row_2e_tg(s_q, s_red, Dk, tid, tg_size);
        msl_unit_row_2e_tg(s_kclean, s_red, Dk, tid, tg_size);

        if (bp.lean_mode == 0u && bp.has_behrens_scharf != 0u) {
            msl_behrens_scharf_clean_qk_generic<false>(
                s_q, s_kclean, behrens_scharf, s_proj8, s_red, Dk, tid, tg_size
            );
        }

        /* 1-hop causal key binding */
        if (has_prev) {
            for (uint c = tid; c < Dk; c += tg_size) {
                s_work[c] = SCAR_KEY_1HOP_CUR_W_F32 * s_kclean[c] +
                            SCAR_KEY_1HOP_PREV_W_F32 * k_prev[msl_rolled64_src(c, SCAR_KEY_1HOP_ROLL_SHIFT)];
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_work, s_red, Dk, tid, tg_size);
        } else {
            for (uint c = tid; c < Dk; c += tg_size) s_work[c] = s_kclean[c];
            has_prev = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint c = tid; c < Dk; c += tg_size) {
            k_prev[c]                                = s_kclean[c];
            q_all_out[ulong(p) * ulong(Dk) + ulong(c)] = s_q[c];
            k_all_out[ulong(p) * ulong(Dk) + ulong(c)] = s_work[c];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 2. Zero-preserving saturation on V + canonical WY beta + ProperTime */
        for (uint d = tid; d < Db; d += tg_size) s_work[d] = yrow[2u * Dk + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_zero_preserving_sat_tg(s_work, s_red, Db, tid, tg_size);
        for (uint d = tid; d < Db; d += tg_size) v_all_out[ulong(p) * ulong(Db) + ulong(d)] = s_work[d];

        float surp = pulse_surprise[p];
        for (uint g = tid; g < G; g += tg_size) {
            bet_all_out[ulong(p) * ulong(G) + ulong(g)] = scar_core_wy_beta_f32(surp, yrow[2u * Dk + Db + g]);
        }
        prop_t = scar_core_clamp_proper_time_f32(prop_t + surp);

        if (bp.enable_proper_time_phase != 0u) {
            msl_proper_time_so2_rotate_block64_dev(pulse_hf_inout + ulong(p) * ulong(Df), Df, prop_t, tid, tg_size);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 3. Tri-Compass + GoldenSlice (skipped in Scar Lean mode) */
        if (bp.lean_mode == 0u && bp.has_tri_compass != 0u) {
            uchar pctrl = pulse_ctrl[p];
            if (pctrl == SCAR_CTRL_PROMPT_START_U8) {
                for (uint c = tid; c < Dw; c += tg_size) h_orig[c] = hwp[c];
                in_prompt = true;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            } else if (in_prompt) {
                for (uint c = tid; c < Dw; c += tg_size) s_work[c] = h_orig[c] + hwp[c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
                for (uint c = tid; c < Dw; c += tg_size) h_orig[c] = s_work[c];
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (pctrl == SCAR_CTRL_PROMPT_END_U8) in_prompt = false;
            }

            msl_tricompass_build_dev(
                hwp, h_orig, h_prev, golden_u_lang, tri_in_out + ulong(p) * ulong(3u * Dw),
                s_proj8, s_red, Dw, tid, tg_size
            );
        }
    }

    if (tid == 0u) {
        proper_time[b] = scar_core_clamp_proper_time_f32(prop_t);
        if (has_prev) has_prev_key[b] = 1u;
    }
}

/* Single-source templated BiorthogonalDualWheel Cholesky + TRSM (threadgroup SRAM <= 64, device scratch > 64) */
template <typename CholPtr>
inline void msl_biorth_chol_trsm_generic(
    device float*       b_keys,
    device float*       b_duals,
    device const uchar* b_val,
    CholPtr             chol_buf,
    uint s_base,
    uint m_tile,
    uint Dk,
    uint tid,
    uint tg_size
) {
    msl_repair_biorth_bucket_keys_tg(b_keys, b_val, s_base, m_tile, Dk, tid, tg_size);
    const float lam = SCAR_BIORTH_LAMBDA_DEFAULT_F32;
    ulong num_pairs = (ulong(m_tile) * ulong(m_tile + 1u)) >> 1;
    for (ulong pair = ulong(tid); pair < num_pairs; pair += ulong(tg_size)) {
        uint i = uint(floor((-1.0f + sqrt(1.0f + 8.0f * float(pair))) * 0.5f));
        while (((ulong(i + 1u) * ulong(i + 2u)) >> 1) <= pair) ++i;
        while (((ulong(i) * ulong(i + 1u)) >> 1) > pair) --i;
        uint j = uint(pair - ((ulong(i) * ulong(i + 1u)) >> 1));
        uint gi = s_base + i;
        uint gj = s_base + j;
        float g_ij = 0.0f;
        if (b_val[gi] != 0u && b_val[gj] != 0u) {
            for (uint c = 0u; c < Dk; ++c) g_ij += msl_sanitize_f32(b_keys[gi * Dk + c]) * msl_sanitize_f32(b_keys[gj * Dk + c]);
            if (i == j) g_ij += lam;
        } else if (i == j) {
            g_ij = 1.0f;
        }
        chol_buf[ulong(i) * ulong(m_tile) + ulong(j)] = msl_sanitize_f32(g_ij);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint i = 0u; i < m_tile; ++i) {
            for (uint j = 0u; j <= i; ++j) {
                float sum_l = chol_buf[ulong(i) * ulong(m_tile) + ulong(j)];
                for (uint q = 0u; q < j; ++q) {
                    sum_l -= chol_buf[ulong(i) * ulong(m_tile) + ulong(q)] * chol_buf[ulong(j) * ulong(m_tile) + ulong(q)];
                }
                chol_buf[ulong(i) * ulong(m_tile) + ulong(j)] =
                    (i == j) ? sqrt(max(msl_sanitize_f32(sum_l), SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32))
                             : msl_sanitize_f32(sum_l / chol_buf[ulong(j) * ulong(m_tile) + ulong(j)]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint c = tid; c < Dk; c += tg_size) {
        for (uint i = 0u; i < m_tile; ++i) {
            uint gi = s_base + i;
            float sv = (b_val[gi] != 0u) ? msl_sanitize_f32(b_keys[gi * Dk + c]) : 0.0f;
            for (uint q = 0u; q < i; ++q) {
                sv -= chol_buf[ulong(i) * ulong(m_tile) + ulong(q)] * b_duals[(s_base + q) * Dk + c];
            }
            b_duals[gi * Dk + c] = msl_sanitize_f32(sv / chol_buf[ulong(i) * ulong(m_tile) + ulong(i)]);
        }
        for (int i = int(m_tile) - 1; i >= 0; --i) {
            uint ui = uint(i);
            uint gi = s_base + ui;
            float sv = b_duals[gi * Dk + c];
            for (uint q = ui + 1u; q < m_tile; ++q) {
                sv -= chol_buf[ulong(q) * ulong(m_tile) + ulong(ui)] * b_duals[(s_base + q) * Dk + c];
            }
            float y_val = msl_sanitize_f32(sv / chol_buf[ulong(ui) * ulong(m_tile) + ulong(ui)]);
            b_duals[gi * Dk + c] = (b_val[gi] != 0u) ? y_val : 0.0f;
        }
    }
}

inline void msl_biorth_chol_trsm_tg(
    device float*       b_keys,
    device float*       b_duals,
    device const uchar* b_val,
    threadgroup float*  chol_buf,
    uint s_base,
    uint m_tile,
    uint Dk,
    uint tid,
    uint tg_size
) {
    msl_biorth_chol_trsm_generic(b_keys, b_duals, b_val, chol_buf, s_base, m_tile, Dk, tid, tg_size);
}

inline void msl_biorth_chol_trsm_dev(
    device float*       b_keys,
    device float*       b_duals,
    device const uchar* b_val,
    device float*       chol_buf,
    uint s_base,
    uint m_tile,
    uint Dk,
    uint tid,
    uint tg_size
) {
    msl_biorth_chol_trsm_generic(b_keys, b_duals, b_val, chol_buf, s_base, m_tile, Dk, tid, tg_size);
}

/* Single-source 64-float Rademacher + normalized FWHT-64 SIMD32 load/store tile helper. */
inline void msl_fwht64_load_norm_simd32(
    device const float* src,
    uint src_base,
    threadgroup float* dst,
    uint dst_base,
    uint simd_lane
) {
    uint c0 = src_base + 2u * simd_lane;
    uint c1 = c0 + 1u;
    float rv0 = msl_sanitize_f32(src[c0]) * msl_rademacher0(c0 & 63u);
    float rv1 = msl_sanitize_f32(src[c1]) * msl_rademacher0(c1 & 63u);
    msl_fwht64_simd32_norm(rv0, rv1, simd_lane);
    dst[dst_base + 2u * simd_lane]      = rv0;
    dst[dst_base + 2u * simd_lane + 1u] = rv1;
}

/* Single-source 8-wide E8 octad dot-product helper over threadgroup or device source. */
template <bool SanitizeSrc, typename SrcPtr>
inline float msl_e8_octad_dot8_generic(
    SrcPtr src,
    uint base_r,
    device const float* cell
) {
    float acc = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        float sv = SanitizeSrc ? msl_sanitize_f32(src[base_r + k]) : src[base_r + k];
        acc += sv * cell[k];
    }
    return acc;
}

/* Single-source O(1) .uscar v2 cartridge query helper shared by k_scache_bus_o1_scan & k_uscar_v2_query_o1.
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
    OutBusPtr           out_bus,
    threadgroup float*  s_rot,    /* [>= min(Dw, 4096)] (64*active_simd_groups <= 1024 when Dw > 4096) */
    threadgroup float*  s_alpha,  /* [256] */
    threadgroup uint*   s_ctrl_u, /* [4] */
    threadgroup float*  s_ctrl_f, /* [4] */
    threadgroup float*  s_red,    /* [32] */
    uint tid,
    uint tg_size
) {
    if (uscar_num_cartridges == 0u || uscar_num_buckets == 0u || Dw == 0u || Db == 0u) {
        return 0u;
    }
    float loc_amax = 0.0f;
    for (uint c = tid; c < Dw; c += tg_size) {
        float av = msl_abs_f32(msl_sanitize_f32(hwp[c]));
        if (av > loc_amax) loc_amax = av;
    }
    float hw_amax = msl_tg_reduce_max(loc_amax, s_red, tid, tg_size);
    if (hw_amax <= 0.0f) {
        return 0u;
    }

    ulong dir_off  = *(device const ulong*)(uscar_mmap_base + ulong(SCAR_USCAR_HDR_DIR_OFFSET_BYTE));
    ulong meta_off = *(device const ulong*)(uscar_mmap_base + ulong(SCAR_USCAR_HDR_META_OFFSET_BYTE));
    device const ScarMslUScarBucketDir* bdirs = (device const ScarMslUScarBucketDir*)(uscar_mmap_base + dir_off);
    device const ScarMslUScarMeta* metas      = (device const ScarMslUScarMeta*)(uscar_mmap_base + meta_off);

    uint num_simd_groups = msl_num_simdgroups(tg_size);
    uint active_simd_groups = (num_simd_groups < 16u) ? num_simd_groups : 16u;
    uint simd_lane = tid & 31u;
    uint simd_id   = tid >> 5u;
    if (Dw <= SCAR_USCAR_SROT_CAP) {
        if ((Dw & 63u) == 0u) {
            for (uint blk = simd_id; blk < (Dw / 64u); blk += num_simd_groups) {
                uint base_c = blk * 64u;
                msl_fwht64_load_norm_simd32(hwp, base_c, s_rot, base_c, simd_lane);
            }
        } else {
            /* Match CPU scar_uscar_v2.c:393-396 verbatim copy when Dw % 64 != 0 (no garbage tail reads) */
            for (uint c = tid; c < Dw; c += tg_size) {
                s_rot[c] = msl_sanitize_f32(hwp[c]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint top_m = clamp(uscar_top_m == 0u ? 1u : uscar_top_m, 1u, min(SCAR_USCAR_TOP_M_MAX, uscar_num_buckets));
    {
        /* Wave 4+5: Cooperative SIMD-group Level-1 E8 centroid routing supporting arbitrary Dw > 4096 & Dw % 64 != 0 */
        uint e8_grps = Dw / 8u;
        uint my_tb0 = 0xFFFFFFFFu, my_tb1 = 0xFFFFFFFFu;
        float my_ts0 = -SCAR_FLT_MAX_F32, my_ts1 = -SCAR_FLT_MAX_F32;
        if (simd_id < active_simd_groups) {
            for (uint ub = simd_id; ub < uscar_num_buckets; ub += active_simd_groups) {
                device const uchar* cent_e8 = uscar_mmap_base + bdirs[ub].centroid_e8_off;
                float lane_dot = 0.0f;
                if (Dw <= SCAR_USCAR_SROT_CAP) {
                    for (uint g = simd_lane; g < e8_grps; g += 32u) {
                        uchar cd = cent_e8[g];
                        if (cd == 0u) continue;
                        device const float* cell = lut_e8_global + uint(cd) * 8u;
                        lane_dot += msl_e8_octad_dot8_generic<false>(s_rot, g * 8u, cell);
                    }
                } else if ((Dw & 63u) == 0u) {
                    /* Stream 64-float FWHT tiles into private per-SIMD slice s_rot[simd_id*64 .. +63] */
                    threadgroup float* my_tile = s_rot + simd_id * 64u;
                    uint n_blk64 = Dw / 64u;
                    for (uint blk = 0u; blk < n_blk64; ++blk) {
                        msl_fwht64_load_norm_simd32(hwp, blk * 64u, my_tile, 0u, simd_lane);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (simd_lane < 8u) {
                            uint g = blk * 8u + simd_lane;
                            uchar cd = cent_e8[g];
                            if (cd != 0u) {
                                device const float* cell = lut_e8_global + uint(cd) * 8u;
                                lane_dot += msl_e8_octad_dot8_generic<false>(my_tile, simd_lane * 8u, cell);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    for (uint g = simd_lane; g < e8_grps; g += 32u) {
                        uchar cd = cent_e8[g];
                        if (cd == 0u) continue;
                        device const float* cell = lut_e8_global + uint(cd) * 8u;
                        lane_dot += msl_e8_octad_dot8_generic<true>(hwp, g * 8u, cell);
                    }
                }
                float dot_c = simd_sum(lane_dot);
                if (simd_lane == 0u) {
                    if (dot_c > my_ts0) { my_ts1 = my_ts0; my_tb1 = my_tb0; my_ts0 = dot_c; my_tb0 = ub; }
                    else if (dot_c > my_ts1) { my_ts1 = dot_c; my_tb1 = ub; }
                }
            }
        }
        if (simd_lane == 0u && simd_id < 16u) {
            s_alpha[2u * simd_id + 0u]       = my_ts0;
            s_alpha[2u * simd_id + 1u]       = my_ts1;
            s_alpha[32u + 2u * simd_id + 0u] = as_type<float>(my_tb0);
            s_alpha[32u + 2u * simd_id + 1u] = as_type<float>(my_tb1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tb0 = 0xFFFFFFFFu, tb1 = 0xFFFFFFFFu;
            float ts0 = -SCAR_FLT_MAX_F32, ts1 = -SCAR_FLT_MAX_F32;
            uint n_cands = min(num_simd_groups, 16u) * 2u;
            for (uint ci = 0u; ci < n_cands; ++ci) {
                uint cb = as_type<uint>(s_alpha[32u + ci]);
                if (cb == 0xFFFFFFFFu) continue;
                float cs = s_alpha[ci];
                if (cs > ts0 || (cs == ts0 && cb < tb0)) {
                    ts1 = ts0; tb1 = tb0; ts0 = cs; tb0 = cb;
                } else if (cs > ts1 || (cs == ts1 && cb < tb1)) {
                    ts1 = cs; tb1 = cb;
                }
            }
            s_ctrl_u[0] = tb0;
            s_ctrl_u[1] = (top_m >= 2u) ? tb1 : 0xFFFFFFFFu;
            s_ctrl_u[2] = 0u; /* row_hit accumulator */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mi = 0u; mi < top_m; ++mi) {
        uint ub = s_ctrl_u[mi];
        if (ub == 0xFFFFFFFFu) continue;
        ScarMslUScarBucketDir bd = bdirs[ub];
        if (bd.active_count == 0u || bd.leaf_count == 0u) continue;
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

            /* Wave 4: Cooperative 1-pass coalesced leaf cosine + early-exit before touching dual_blk! */
            float raw_cos = msl_safe_state_cos_dev(hwp, poles_blk + ulong(lf) * ulong(Dw), s_red, Dw, tid, tg_size);
            float cap_g   = msl_c1_cap_resonance(raw_cos, cm.horizon_kappa);
            float gate_u  = 0.0f;
            if (cap_g > 0.0f) {
                float dual_coord   = msl_safe_state_dot_dev(hwp, dual_blk + ulong(lf) * ulong(Dw), s_red, Dw, tid, tg_size);
                float clamped_dual = scar_core_biorth_clamp_dual_f32(dual_coord / sg);
                gate_u = cap_g * clamped_dual;
            }
            if (gate_u > 0.0f) {
                uint r_eff = uint(cm.r_eff);
                device const float* a_mat = (device const float*)(uscar_mmap_base + cm.a_off);
                device const float* b_mat = (device const float*)(uscar_mmap_base + cm.b_off);
                for (uint r_base = 0u; r_base < r_eff; r_base += 256u) {
                    uint r_cnt = min(256u, r_eff - r_base);
                    /* Wave 4: Cooperative SIMD-group coalesced A projection (32 lanes along Dw per rank row) */
                    for (uint rl_idx = simd_id; rl_idx < r_cnt; rl_idx += num_simd_groups) {
                        uint r = r_base + rl_idx;
                        device const float* a_row = a_mat + ulong(r) * ulong(Dw);
                        float l_max = 0.0f;
                        float l_dp  = 0.0f;
                        for (uint c = simd_lane; c < Dw; c += 32u) {
                            float av = msl_sanitize_f32(a_row[c]);
                            float aa = msl_abs_f32(av);
                            if (aa > l_max) l_max = aa;
                            l_dp += hwp[c] * av;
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
                                        float av = (msl_sanitize_f32(a_row[c]) * s1) * s2;
                                        sc_dp += hwp[c] * av;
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
                        s_ctrl_u[2] = 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }
        }
    }
    return s_ctrl_u[2];
}

/* Single-source templated SlidingRing + Cached BiorthogonalDualWheel readout (shared by SCache & Ghost-Jump) */
template <uint TileCap, bool IsDeviceOut, typename OutBusPtr>
inline void msl_scache_ring_biorth_readout_generic(
    device const float* qp,
    uint rl,
    device const float* r_keys,
    device const float* r_vals,
    device const uchar* r_val,
    uint bslots,
    device const float* b_keys,
    device const float* b_duals,
    device const float* b_vals,
    device const uchar* b_val,
    uint Dk,
    uint Db,
    float tier_w1,
    float tier_w2,
    OutBusPtr           out_bus,
    threadgroup float*  s_scratch, /* [TileCap] */
    threadgroup float*  s_red,     /* [32] */
    uint tid,
    uint tg_size
) {
    if (rl > 0u) {
        float local_wsum = 0.0f;
        if (rl <= TileCap) {
            for (uint r = tid; r < rl; r += tg_size) {
                if (r_val[r] != 0u) {
                    float cs = msl_safe_state_cos_serial(qp, r_keys + ulong(r) * ulong(Dk), Dk);
                    float cw = msl_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                    s_scratch[r] = cw;
                    local_wsum += cw;
                } else {
                    s_scratch[r] = 0.0f;
                }
            }
            float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
            if (w_sum > SCAR_RING_WSUM_EPS_F32 && tier_w1 != 0.0f) {
                float inv_w = 1.0f / w_sum;
                for (uint d = tid; d < Db; d += tg_size) {
                    float acc_r = 0.0f;
                    for (uint r = 0u; r < rl; ++r) {
                        float cw = s_scratch[r];
                        if (cw > 0.0f) {
                            acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(r_vals[ulong(r) * ulong(Db) + ulong(d)])));
                        }
                    }
                    out_bus[d] = msl_sanitize_f32(out_bus[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                }
            }
            if (IsDeviceOut) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            else             threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint r = tid; r < rl; r += tg_size) {
                if (r_val[r] != 0u) {
                    float cs = msl_safe_state_cos_serial(qp, r_keys + ulong(r) * ulong(Dk), Dk);
                    local_wsum += msl_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                }
            }
            float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
            if (w_sum > SCAR_RING_WSUM_EPS_F32 && tier_w1 != 0.0f) {
                float inv_w = 1.0f / w_sum;
                for (uint r_base = 0u; r_base < rl; r_base += TileCap) {
                    uint r_cnt = min(TileCap, rl - r_base);
                    for (uint rl_idx = tid; rl_idx < r_cnt; rl_idx += tg_size) {
                        uint r = r_base + rl_idx;
                        if (r_val[r] != 0u) {
                            float cs = msl_safe_state_cos_serial(qp, r_keys + ulong(r) * ulong(Dk), Dk);
                            s_scratch[rl_idx] = msl_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                        } else {
                            s_scratch[rl_idx] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d = tid; d < Db; d += tg_size) {
                        float acc_r = 0.0f;
                        for (uint rl_idx = 0u; rl_idx < r_cnt; ++rl_idx) {
                            float cw = s_scratch[rl_idx];
                            if (cw > 0.0f) {
                                acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(r_vals[ulong(r_base + rl_idx) * ulong(Db) + ulong(d)])));
                            }
                        }
                        out_bus[d] = msl_sanitize_f32(out_bus[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                    }
                    if (IsDeviceOut) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    else             threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (bslots > 0u) {
        float local_max_bcos = SCAR_SCACHE_COS_INIT_F32;
        if (bslots <= TileCap) {
            for (uint s = tid; s < bslots; s += tg_size) {
                if (b_val[s] != 0u) {
                    float cs = msl_safe_state_cos_serial(qp, b_keys  + ulong(s) * ulong(Dk), Dk);
                    float dc = msl_safe_state_dot_serial(qp, b_duals + ulong(s) * ulong(Dk), Dk);
                    if (cs > local_max_bcos) local_max_bcos = cs;
                    s_scratch[s] = scar_core_biorth_clamp_dual_f32(dc);
                } else {
                    s_scratch[s] = 0.0f;
                }
            }
            float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
            float h_gate   = scar_core_biorth_hgate_f32(max_bcos);
            if (h_gate > 0.0f && tier_w2 != 0.0f) {
                for (uint d = tid; d < Db; d += tg_size) {
                    float acc_b = 0.0f;
                    for (uint s = 0u; s < bslots; ++s) {
                        float a_s = s_scratch[s] * h_gate;
                        if (a_s > 0.0f) {
                            acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(b_vals[ulong(s) * ulong(Db) + ulong(d)])));
                        }
                    }
                    out_bus[d] = msl_sanitize_f32(out_bus[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                }
            }
            if (IsDeviceOut) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            else             threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint s = tid; s < bslots; s += tg_size) {
                if (b_val[s] != 0u) {
                    float cs = msl_safe_state_cos_serial(qp, b_keys + ulong(s) * ulong(Dk), Dk);
                    if (cs > local_max_bcos) local_max_bcos = cs;
                }
            }
            float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
            float h_gate   = scar_core_biorth_hgate_f32(max_bcos);
            if (h_gate > 0.0f && tier_w2 != 0.0f) {
                for (uint s_base = 0u; s_base < bslots; s_base += TileCap) {
                    uint s_cnt = min(TileCap, bslots - s_base);
                    for (uint sl_idx = tid; sl_idx < s_cnt; sl_idx += tg_size) {
                        uint s = s_base + sl_idx;
                        if (b_val[s] != 0u) {
                            float dc = msl_safe_state_dot_serial(qp, b_duals + ulong(s) * ulong(Dk), Dk);
                            s_scratch[sl_idx] = scar_core_biorth_clamp_dual_f32(dc);
                        } else {
                            s_scratch[sl_idx] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d = tid; d < Db; d += tg_size) {
                        float acc_b = 0.0f;
                        for (uint sl_idx = 0u; sl_idx < s_cnt; ++sl_idx) {
                            float a_s = s_scratch[sl_idx] * h_gate;
                            if (a_s > 0.0f) {
                                acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(b_vals[ulong(s_base + sl_idx) * ulong(Db) + ulong(d)])));
                            }
                        }
                        out_bus[d] = msl_sanitize_f32(out_bus[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                    }
                    if (IsDeviceOut) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    else             threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

/* Kernel 4c: Exact Chunkwise WY + SlidingRing + Cached BiorthogonalDualWheel + USCARv2 + Saturation */
/* Single-source 32-lane SIMD 64-dim 2^E-safe unit normalization (0 B SRAM, 0 barriers, exact 2^E from 1e-42f to FLT_MAX) */
inline void msl_unit64_simd_pair(thread float& a0, thread float& a1) {
    a0 = msl_sanitize_f32(a0);
    a1 = msl_sanitize_f32(a1);
    float am = simd_max(max(msl_abs_f32(a0), msl_abs_f32(a1)));
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(am, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z == 0) {
        float x0 = (a0 * s1) * s2;
        float x1 = (a1 * s1) * s2;
        float n2 = simd_sum(x0 * x0 + x1 * x1);
        float inv_n = (n2 > 0.0f && scar_core_isfinite_f32(n2)) ? rsqrt(n2) : 0.0f;
        a0 = msl_sanitize_f32(x0 * inv_n);
        a1 = msl_sanitize_f32(x1 * inv_n);
    } else {
        a0 = 0.0f;
        a1 = 0.0f;
    }
}

kernel void k_scache_bus_o1_scan(
    constant ScarMslBusParams& bp              [[buffer(0)]],
    device const float* q_all                  [[buffer(1)]], /* [T_pulsos, d_key] */
    device const float* k_all                  [[buffer(2)]], /* [T_pulsos, d_key] */
    device const float* v_all                  [[buffer(3)]], /* [T_pulsos, d_bus] */
    device const float* bet_all                [[buffer(4)]], /* [T_pulsos, G] */
    device const float* tri_out                [[buffer(5)]], /* [T_pulsos, d_bus] */
    device const float* pulse_hw               [[buffer(6)]], /* [T_pulsos, d_world] */
    device const float* pulse_surprise         [[buffer(7)]], /* [T_pulsos] */
    device const uint*  pulse_offsets          [[buffer(8)]], /* [B + 1] */
    device const float* head_scalars           [[buffer(9)]], /* [16] */
    device const float* lut_e8_global          [[buffer(10)]],
    device const uchar* uscar_mmap_base        [[buffer(11)]],
    device float*       w_fast                 [[buffer(12)]], /* [B, G, d_sub, d_key] */
    device float*       ring_keys              [[buffer(13)]],
    device float*       ring_vals              [[buffer(14)]],
    device uchar*       ring_valid             [[buffer(15)]],
    device uint*        ring_head              [[buffer(16)]],
    device float*       biorth_keys            [[buffer(17)]],
    device float*       biorth_dual_keys       [[buffer(18)]],
    device float*       biorth_vals            [[buffer(19)]],
    device float*       biorth_world_anchors   [[buffer(20)]],
    device float*       biorth_salience        [[buffer(21)]],
    device uchar*       biorth_valid           [[buffer(22)]],
    device float*       pulse_bus_out          [[buffer(23)]],
    device float*       bio_chol_scratch       [[buffer(24)]],
    device atomic_uint* d_uscar_hits           [[buffer(25)]],
    uint b                                     [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    if (b >= bp.B) return;
    uint p0 = pulse_offsets[b];
    uint p1 = pulse_offsets[b + 1u];
    if (p0 >= p1) return;

    uint Dk = bp.d_key;
    uint Db = bp.d_bus;
    uint Dw = bp.d_world;
    uint G  = max(bp.num_subspaces, 1u);
    uint d_sub = Db / G;
    uint rl = bp.ring_len;
    uint bslots = bp.biorth_slots;
    uint bbuckets = (bp.biorth_buckets > 0u && bslots >= bp.biorth_buckets) ? bp.biorth_buckets : 1u;
    uint slots_per_bkt = (bslots > 0u) ? (bslots / bbuckets) : 0u;

    float tier_w0 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_WY]);
    float tier_w1 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_RING]);
    float tier_w2 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_BIORTH]);

    /* ~25.16 KiB SRAM total (well within 32 KiB Apple Silicon limit) */
    threadgroup float s_wy[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_scratch[SCAR_USCAR_SROT_CAP];
    threadgroup float s_alpha[256];
    threadgroup float s_red[32];
    threadgroup uint  s_ctrl_u[4];
    threadgroup float s_ctrl_f[4];

    device float* r_keys = ring_keys  + ulong(b) * ulong(rl) * ulong(Dk);
    device float* r_vals = ring_vals  + ulong(b) * ulong(rl) * ulong(Db);
    device uchar* r_val  = ring_valid + ulong(b) * ulong(rl);

    device float* b_keys  = biorth_keys          + ulong(b) * ulong(bslots) * ulong(Dk);
    device float* b_duals = biorth_dual_keys     + ulong(b) * ulong(bslots) * ulong(Dk);
    device float* b_vals  = biorth_vals          + ulong(b) * ulong(bslots) * ulong(Db);
    device float* b_wanc  = biorth_world_anchors + ulong(b) * ulong(bslots) * ulong(Dw);
    device float* b_sal   = biorth_salience      + ulong(b) * ulong(bslots);
    device uchar* b_val   = biorth_valid         + ulong(b) * ulong(bslots);
    uint num_simds        = msl_num_simdgroups(tg_size);

    for (uint p = p0; p < p1; ++p) {
        device const float* qp  = q_all    + ulong(p) * ulong(Dk);
        device const float* kp  = k_all    + ulong(p) * ulong(Dk);
        device const float* vp  = v_all    + ulong(p) * ulong(Db);
        device const float* bet = bet_all  + ulong(p) * ulong(G);
        device const float* hwp = pulse_hw + ulong(p) * ulong(Dw);
        float surp = pulse_surprise[p];

        /* 1. Exact Chunkwise WY Equivalent Update + Readout (coalesced 32-lane SIMD-per-row w_fast stream!) */
        const int is_mh = (bp.enable_scache_mh != 0u) ? 1 : 0;
        const uint w_kdim = scar_core_wy_head_key_dim(Dk, is_mh);
        for (uint gs = simd_id; gs < G * d_sub; gs += num_simds) {
            uint g = gs / d_sub;
            uint s = gs % d_sub;
            uint d_ch = scar_core_wy_bus_channel_ex(Db, G, d_sub, g, s, is_mh);
            uint k_off = scar_core_wy_head_key_off(g, is_mh);
            float b_val_g = bet[g];
            float gm = scar_core_wy_gamma_ex_f32(b_val_g, g, G, is_mh);

            device float* w_row = w_fast + ((ulong(b) * ulong(G) + ulong(g)) * ulong(d_sub) + ulong(s)) * ulong(w_kdim);
            if (is_mh != 0) {
                /* Per-head unit_2e(qp[k_off..+63]) and unit_2e(kp[k_off..+63]) in registers (0 B extra SRAM;
                 * leaves global unit q_all/k_all intact for SlidingRing & BiorthogonalDualWheel!) */
                uint c0 = simd_lane;
                uint c1 = simd_lane + 32u;
                float q0 = qp[k_off + c0], q1 = qp[k_off + c1];
                msl_unit64_simd_pair(q0, q1);
                float k0 = kp[k_off + c0], k1 = kp[k_off + c1];
                msl_unit64_simd_pair(k0, k1);
                float w0 = msl_sanitize_f32(w_row[c0]);
                float w1 = msl_sanitize_f32(w_row[c1]);
                float wk = simd_sum(msl_sanitize_f32(w0 * k0 + w1 * k1));
                float u_s = msl_sanitize_f32(b_val_g * (vp[d_ch] - gm * msl_sanitize_f32(wk)));
                float wn0 = msl_sanitize_f32(gm * w0 + u_s * k0);
                float wn1 = msl_sanitize_f32(gm * w1 + u_s * k1);
                w_row[c0] = wn0;
                w_row[c1] = wn1;
                float y_s = simd_sum(msl_sanitize_f32(wn0 * q0 + wn1 * q1));
                if (simd_lane == 0u) {
                    s_wy[d_ch] = msl_sanitize_f32(tier_w0 * msl_sanitize_f32(y_s));
                }
            } else {
                float wk_lane = 0.0f;
                for (uint c = simd_lane; c < Dk; c += 32u) {
                    wk_lane += msl_sanitize_f32(w_row[c]) * kp[c];
                }
                float wk  = simd_sum(msl_sanitize_f32(wk_lane));
                float u_s = msl_sanitize_f32(b_val_g * (vp[d_ch] - gm * msl_sanitize_f32(wk)));
                float y_lane = 0.0f;
                for (uint c = simd_lane; c < Dk; c += 32u) {
                    float wn = msl_sanitize_f32(gm * msl_sanitize_f32(w_row[c]) + u_s * kp[c]);
                    w_row[c] = wn;
                    y_lane += wn * qp[c];
                }
                float y_s = simd_sum(msl_sanitize_f32(y_lane));
                if (simd_lane == 0u) {
                    s_wy[d_ch] = msl_sanitize_f32(tier_w0 * msl_sanitize_f32(y_s));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2 & 3. SlidingRing + Cached BiorthogonalDualWheel Readout (unbounded rl/bslots) */
        msl_scache_ring_biorth_readout_generic<SCAR_USCAR_SROT_CAP, false>(
            qp, rl, r_keys, r_vals, r_val,
            bslots, b_keys, b_duals, b_vals, b_val,
            Dk, Db, tier_w1, tier_w2, s_wy, s_scratch, s_red, tid, tg_size
        );

        /* 4. Causal Updates to SlidingRing & Biorthogonal Shock Bank */
        if (rl > 0u && scar_core_ring_should_write_f32(surp, bp.s1_g0_theta, is_mh) != 0) {
            if (tid == 0u) s_ctrl_u[0] = ring_head[b] % rl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint hd = s_ctrl_u[0];
            for (uint c = tid; c < Dk; c += tg_size) r_keys[ulong(hd) * ulong(Dk) + ulong(c)] = kp[c];
            for (uint d = tid; d < Db; d += tg_size) r_vals[ulong(hd) * ulong(Db) + ulong(d)] = vp[d];
            if (tid == 0u) {
                r_val[hd]    = 1u;
                ring_head[b] = (hd + 1u) % rl;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (bslots > 0u && slots_per_bkt > 0u && surp >= bp.s2_surprise_theta) {
            if (tid == 0u) {
                uint hbits = 0u;
                for (uint bit = 0u; bit < SCAR_BIORTH_HASH_BITS && (bit * SCAR_BIORTH_HASH_STRIDE) < Dk; ++bit) {
                    if (kp[bit * SCAR_BIORTH_HASH_STRIDE] >= 0.0f) hbits |= (1u << bit);
                }
                uint bkt = hbits % bbuckets;
                uint s_base = bkt * slots_per_bkt;
                uint best_s = s_base;
                float min_sal = SCAR_FLT_MAX_F32;
                bool found_empty = false;
                for (uint s = s_base; s < s_base + slots_per_bkt; ++s) {
                    if (b_val[s] == 0u) {
                        if (!found_empty) {
                            best_s = s;
                            min_sal = -1.0f;
                            found_empty = true;
                        }
                        continue;
                    }
                    float sal_s = scar_core_biorth_decay_salience_f32(b_sal[s]);
                    b_sal[s] = sal_s;
                    if (!found_empty && sal_s < min_sal) {
                        min_sal = sal_s;
                        best_s = s;
                    }
                }
                s_ctrl_u[0] = (min_sal < surp) ? 1u : 0u;
                s_ctrl_u[1] = s_base;
                s_ctrl_u[2] = best_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (s_ctrl_u[0] != 0u) {
                uint s_base = s_ctrl_u[1];
                uint best_s = s_ctrl_u[2];
                uint m_tile = slots_per_bkt;
                for (uint c = tid; c < Dk; c += tg_size) b_keys[ulong(best_s) * ulong(Dk) + ulong(c)] = kp[c];
                for (uint d = tid; d < Db; d += tg_size) b_vals[ulong(best_s) * ulong(Db) + ulong(d)] = vp[d];
                for (uint w = tid; w < Dw; w += tg_size) b_wanc[ulong(best_s) * ulong(Dw) + ulong(w)] = hwp[w];
                if (tid == 0u) {
                    b_sal[best_s] = surp;
                    b_val[best_s] = 1u;
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                if (m_tile <= 64u) {
                    msl_biorth_chol_trsm_tg(
                        b_keys, b_duals, b_val, s_scratch,
                        s_base, m_tile, Dk, tid, tg_size
                    );
                } else {
                    device float* dev_chol = bio_chol_scratch + ulong(b) * ulong(m_tile) * ulong(m_tile);
                    msl_biorth_chol_trsm_dev(
                        b_keys, b_duals, b_val, dev_chol,
                        s_base, m_tile, Dk, tid, tg_size
                    );
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }

        /* 5. Optional Tri-Compass + Zero-Copy USCARv2 O(1) Cartridge Lookup */
        if (bp.lean_mode == 0u && bp.has_tri_compass != 0u) {
            for (uint d = tid; d < Db; d += tg_size) {
                s_wy[d] = msl_sanitize_f32(s_wy[d] + SCAR_TRICOMPASS_BUS_MIX_F32 * msl_sanitize_f32(tri_out[ulong(p) * ulong(Db) + ulong(d)]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (bp.has_uscar != 0u && bp.uscar_num_cartridges > 0u && bp.uscar_num_buckets > 0u) {
            uint uscar_hit = msl_uscar_v2_query_row_o1(
                hwp, uscar_mmap_base, lut_e8_global, Dw, Db,
                bp.uscar_num_buckets, bp.uscar_max_leaf_cap, bp.uscar_num_cartridges, bp.uscar_top_m,
                s_wy, s_scratch, s_alpha, s_ctrl_u, s_ctrl_f, s_red, tid, tg_size
            );
            if (tid == 0u && uscar_hit != 0u) {
                atomic_fetch_add_explicit(d_uscar_hits, 1u, memory_order_relaxed);
            }
        }

        /* 6. Zero-Preserving Saturation rsqrt(1 + ||raw||^2) */
        msl_zero_preserving_sat_tg(s_wy, s_red, Db, tid, tg_size);
        for (uint d = tid; d < Db; d += tg_size) pulse_bus_out[ulong(p) * ulong(Db) + ulong(d)] = s_wy[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Kernel 4c-MH: Fused Interleaved Multi-Head Pure-WY SCache Stage (l >= 1, 16.1 KiB SRAM << 32 KiB, 100% uniform barriers) */
kernel void k_scache_mh_inner_wy_scan(
    constant ScarMslBusParams& bp              [[buffer(0)]],
    device const float* y_qkv                  [[buffer(1)]], /* [T_pulsos, bp.qkv_rows] */
    device const float* pulse_surprise         [[buffer(2)]], /* [T_pulsos] */
    device const uint*  pulse_offsets          [[buffer(3)]], /* [B + 1] */
    device float*       w_fast_stage           [[buffer(4)]], /* [B, H, 64, 64] */
    device float*       pulse_bus_inout        [[buffer(5)]], /* [T_pulsos, Db] (+= 0.5f * sat(wy)) */
    uint b                                     [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    if (b >= bp.B) return;
    uint p0 = pulse_offsets[b];
    uint p1 = pulse_offsets[b + 1u];
    if (p0 >= p1) return;

    uint Dk = bp.d_key;
    uint Db = bp.d_bus;
    uint G  = max(bp.num_subspaces, 1u);
    uint qkv_rows = bp.qkv_rows;
    uint num_simds = msl_num_simdgroups(tg_size);

    /* 16.125 KiB SRAM total (well within 32 KiB Apple Silicon limit) */
    threadgroup float s_v[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_wy[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_red[32];

    for (uint p = p0; p < p1; ++p) {
        device const float* yrow = y_qkv + ulong(p) * ulong(qkv_rows);
        device const float* b_raw = yrow + 2u * Dk + Db;
        float surp = pulse_surprise[p];

        /* 1. Global zero-preserving saturation on V */
        for (uint d = tid; d < Db; d += tg_size) s_v[d] = msl_sanitize_f32(yrow[2u * Dk + d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_zero_preserving_sat_tg(s_v, s_red, Db, tid, tg_size);

        /* 2. Coalesced 32-lane SIMD-per-row Block-Diagonal 64x64 MH-WY Update + Readout */
        for (uint gs = simd_id; gs < Db; gs += num_simds) {
            uint g = gs >> 6;
            uint k_off = g * SCAR_MH_HEAD_DIM;
            float b_val_g = scar_core_wy_beta_f32(surp, b_raw[g]);
            float gm = scar_core_wy_gamma_ex_f32(b_val_g, g, G, 1);

            uint c0 = simd_lane;
            uint c1 = simd_lane + 32u;
            float q0 = yrow[k_off + c0], q1 = yrow[k_off + c1];
            msl_unit64_simd_pair(q0, q1);
            float k0 = yrow[Dk + k_off + c0], k1 = yrow[Dk + k_off + c1];
            msl_unit64_simd_pair(k0, k1);

            device float* w_row = w_fast_stage + (ulong(b) * ulong(Db) + ulong(gs)) * ulong(SCAR_MH_HEAD_DIM);
            float w0 = msl_sanitize_f32(w_row[c0]);
            float w1 = msl_sanitize_f32(w_row[c1]);
            float wk = simd_sum(msl_sanitize_f32(w0 * k0 + w1 * k1));
            float u_s = msl_sanitize_f32(b_val_g * (s_v[gs] - gm * msl_sanitize_f32(wk)));
            float wn0 = msl_sanitize_f32(gm * w0 + u_s * k0);
            float wn1 = msl_sanitize_f32(gm * w1 + u_s * k1);
            w_row[c0] = wn0;
            w_row[c1] = wn1;
            float y_s = simd_sum(msl_sanitize_f32(wn0 * q0 + wn1 * q1));
            if (simd_lane == 0u) s_wy[gs] = msl_sanitize_f32(y_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Global zero-preserving saturation + reversible residual injection into pulse_bus */
        msl_zero_preserving_sat_tg(s_wy, s_red, Db, tid, tg_size);
        device float* bus_dst = pulse_bus_inout + ulong(p) * ulong(Db);
        for (uint d = tid; d < Db; d += tg_size) {
            bus_dst[d] = msl_sanitize_f32(msl_sanitize_f32(bus_dst[d]) + SCAR_MH_STAGE_RES_SCALE_F32 * s_wy[d]);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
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

    /* ~17.16 KiB SRAM total (supports d_world <= 4096 well under 32 KiB limit) */
    threadgroup float s_rot[SCAR_USCAR_SROT_CAP];
    threadgroup float s_alpha[256];
    threadgroup uint  s_ctrl_u[4];
    threadgroup float s_ctrl_f[4];
    threadgroup float s_red[32];

    device const float* hwp = h_world       + ulong(row) * ulong(Dw);
    device float*       out = out_bus_delta + ulong(row) * ulong(Db);
    for (uint d = tid; d < Db; d += tg_size) out[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint hit = msl_uscar_v2_query_row_o1(
        hwp, uscar_mmap_base, lut_e8_global, Dw, Db,
        up.uscar_num_buckets, up.uscar_max_leaf_cap, up.uscar_num_cartridges, up.uscar_top_m,
        out, s_rot, s_alpha, s_ctrl_u, s_ctrl_f, s_red, tid, tg_size
    );
    if (tid == 0u && up.count_hits != 0u && hit != 0u) {
        atomic_fetch_add_explicit(d_uscar_hits, 1u, memory_order_relaxed);
    }
}

/* ============================================================================
 * 6. Kernel 5: Symplectic Cayley-Woodbury (r_tile = SCAR_CAYLEY_R_TILE_MAX, 2x2 Schur Complement + Strang)
 *              + In-Generator top_k 2-Bit MoS Specialist Routing
 *    Exact Match to scar_engine_cpu.c & scar_codec_simd.c!
 * ============================================================================ */

/* Wave 4 & 7A-2: Zero-stack-spill templated threadgroup linear solver (KTile = 24 or 8) */
template <uint KTile>
inline float msl_solve_rxr(
    threadgroup float* M,
    threadgroup float* rhs,
    uint r,
    threadgroup float* x_out
) {
    float min_piv = 1.0e30f;
    for (uint col = 0u; col < r; ++col) {
        uint piv = col;
        float max_v = msl_abs_f32(M[col * KTile + col]);
        if (!scar_core_isfinite_f32(max_v)) return 0.0f;
        for (uint row = col + 1u; row < r; ++row) {
            float av = msl_abs_f32(M[row * KTile + col]);
            if (!scar_core_isfinite_f32(av)) return 0.0f;
            if (av > max_v) { max_v = av; piv = row; }
        }
        if (max_v < min_piv) min_piv = max_v;
        if (max_v < SCAR_CAYLEY_GJ_PIV_F32) return 0.0f;
        if (piv != col) {
            for (uint j = col; j < r; ++j) {
                float t = M[col * KTile + j];
                M[col * KTile + j] = M[piv * KTile + j];
                M[piv * KTile + j] = t;
            }
            float tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr;
        }
        float inv_d = 1.0f / M[col * KTile + col];
        if (!scar_core_isfinite_f32(inv_d)) return 0.0f;
        for (uint row = col + 1u; row < r; ++row) {
            float f = M[row * KTile + col] * inv_d;
            for (uint j = col; j < r; ++j) M[row * KTile + j] -= f * M[col * KTile + j];
            rhs[row] -= f * rhs[col];
        }
    }
    for (int i = int(r) - 1; i >= 0; --i) {
        float s = rhs[i];
        for (uint j = uint(i) + 1u; j < r; ++j) s -= M[uint(i) * KTile + j] * x_out[j];
        float diag = M[uint(i) * KTile + uint(i)];
        if (!scar_core_isfinite_f32(diag) || msl_abs_f32(diag) < SCAR_CAYLEY_GJ_PIV_F32) return 0.0f;
        float xi = s / diag;
        if (!scar_core_isfinite_f32(xi)) return 0.0f;
        x_out[i] = xi;
    }
    return min_piv;
}

template <uint KTile>
inline void msl_schur_solve_tile(
    threadgroup const float* s_vtu, /* [KTile * KTile] */
    threadgroup const float* s_vtv, /* [KTile * (KTile + 1) / 2] packed lower-triangular symmetric */
    threadgroup const float* s_utu, /* [KTile * (KTile + 1) / 2] packed lower-triangular symmetric */
    threadgroup const float* s_b1,  /* [KTile] */
    threadgroup const float* s_b2,  /* [KTile] */
    uint r,
    float alpha,
    threadgroup float* s_z1,
    threadgroup float* s_z2,
    threadgroup float* s_lu_ws      /* [>= max(3*KTile^2 + 3*KTile, 2*KTile*(2*KTile + 1))] */
) {
    /* Solve A * [W_B | w1] = [B2 | b1] via Gauss-Jordan with partial pivoting using s_lu_ws SRAM */
    const uint kAugS = KTile + 1u;
    threadgroup float* A    = s_lu_ws;
    threadgroup float* aug  = A + KTile * KTile;
    threadgroup float* S    = aug + KTile * kAugS;
    threadgroup float* rhs2 = S + KTile * KTile;
    threadgroup float* z2   = rhs2 + KTile;
    uint nrhs = r + 1u;
    float gram_amax = 0.0f;
    bool gram_finite = scar_core_isfinite_f32(alpha);
    for (uint i = 0u; i < r; ++i) {
        if (!scar_core_isfinite_f32(s_b1[i]) || !scar_core_isfinite_f32(s_b2[i])) gram_finite = false;
        for (uint j = 0u; j < r; ++j) {
            float a1 = msl_abs_f32(s_vtu[i * KTile + j]);
            uint tri = scar_core_tri_sym_idx(i, j);
            float a2 = msl_abs_f32(s_vtv[tri]);
            float a3 = msl_abs_f32(s_utu[tri]);
            if (!scar_core_isfinite_f32(a1) || !scar_core_isfinite_f32(a2) || !scar_core_isfinite_f32(a3)) {
                gram_finite = false;
            }
            if (a1 > gram_amax) gram_amax = a1;
            if (a2 > gram_amax) gram_amax = a2;
            if (a3 > gram_amax) gram_amax = a3;
        }
    }
    if (!gram_finite) {
        for (uint i = 0u; i < r; ++i) { s_z1[i] = 0.0f; s_z2[i] = 0.0f; }
        return;
    }
    if (msl_abs_f32(alpha) * gram_amax <= SCAR_CAYLEY_SCHUR_MAX_SCALE_F32) {
        for (uint i = 0u; i < r; ++i) {
            for (uint j = 0u; j < r; ++j) {
                A[i * KTile + j]   = ((i == j) ? 1.0f : 0.0f) + alpha * s_vtu[i * KTile + j];
                aug[i * kAugS + j] = -alpha * s_vtv[scar_core_tri_sym_idx(i, j)];
            }
            aug[i * kAugS + r] = s_b1[i];
        }
        float min_piv_a = 1.0e30f;
        for (uint col = 0u; col < r; ++col) {
            uint piv = col;
            float max_v = msl_abs_f32(A[col * KTile + col]);
            if (!scar_core_isfinite_f32(max_v)) { min_piv_a = 0.0f; break; }
            for (uint row = col + 1u; row < r; ++row) {
                float av = msl_abs_f32(A[row * KTile + col]);
                if (!scar_core_isfinite_f32(av)) { min_piv_a = 0.0f; max_v = 0.0f; break; }
                if (av > max_v) { max_v = av; piv = row; }
            }
            if (max_v < min_piv_a) min_piv_a = max_v;
            if (max_v < SCAR_CAYLEY_SCHUR_PIV_F32) break;
            if (piv != col) {
                for (uint c = col; c < r; ++c) {
                    float t = A[col * KTile + c];
                    A[col * KTile + c] = A[piv * KTile + c];
                    A[piv * KTile + c] = t;
                }
                for (uint c = 0u; c < nrhs; ++c) {
                    float t = aug[col * kAugS + c];
                    aug[col * kAugS + c] = aug[piv * kAugS + c];
                    aug[piv * kAugS + c] = t;
                }
            }
            float inv_p = 1.0f / A[col * KTile + col];
            if (!scar_core_isfinite_f32(inv_p)) { min_piv_a = 0.0f; break; }
            A[col * KTile + col] = 1.0f;
            for (uint c = col + 1u; c < r; ++c) A[col * KTile + c] *= inv_p;
            for (uint c = 0u; c < nrhs; ++c) aug[col * kAugS + c] *= inv_p;
            for (uint row = 0u; row < r; ++row) {
                if (row == col) continue;
                float f = A[row * KTile + col];
                if (f == 0.0f) continue;
                A[row * KTile + col] = 0.0f;
                for (uint c = col + 1u; c < r; ++c) A[row * KTile + c] -= f * A[col * KTile + c];
                for (uint c = 0u; c < nrhs; ++c) aug[row * kAugS + c] -= f * aug[col * kAugS + c];
            }
        }

        if (scar_core_isfinite_f32(min_piv_a) && min_piv_a >= SCAR_CAYLEY_SCHUR_PIV_F32) {
            for (uint i = 0u; i < r; ++i) {
                float c2_w1 = 0.0f;
                for (uint k = 0u; k < r; ++k) c2_w1 += (alpha * s_utu[scar_core_tri_sym_idx(i, k)]) * aug[k * kAugS + r];
                rhs2[i] = s_b2[i] - c2_w1;
                for (uint j = 0u; j < r; ++j) {
                    float d2_ij = ((i == j) ? 1.0f : 0.0f) - alpha * s_vtu[j * KTile + i];
                    float c2_wb = 0.0f;
                    for (uint k = 0u; k < r; ++k) c2_wb += (alpha * s_utu[scar_core_tri_sym_idx(i, k)]) * aug[k * kAugS + j];
                    S[i * KTile + j] = d2_ij - c2_wb;
                }
            }
            float min_piv_s = msl_solve_rxr<KTile>(S, rhs2, r, z2);
            if (scar_core_isfinite_f32(min_piv_s) && min_piv_s >= SCAR_CAYLEY_SCHUR_PIV_F32) {
                bool z_ok = true;
                for (uint i = 0u; i < r; ++i) {
                    float wb_z2 = 0.0f;
                    for (uint j = 0u; j < r; ++j) wb_z2 += aug[i * kAugS + j] * z2[j];
                    float zi1 = aug[i * kAugS + r] - wb_z2;
                    float zi2 = z2[i];
                    if (!scar_core_isfinite_f32(zi1) || !scar_core_isfinite_f32(zi2)) z_ok = false;
                    s_z1[i] = zi1;
                    s_z2[i] = zi2;
                }
                if (z_ok) return;
            }
        }
    }

    /* Unconditionally nonsingular 2r x 2r partial-pivoting Gauss-Jordan fallback (det(I + alpha Omega) >= 1) */
    uint n2 = 2u * r;
    uint stride2 = n2 + 1u;
    for (uint i = 0u; i < r; ++i) {
        for (uint j = 0u; j < r; ++j) {
            uint tri = scar_core_tri_sym_idx(i, j);
            s_lu_ws[i * stride2 + j]              = ((i == j) ? 1.0f : 0.0f) + alpha * s_vtu[i * KTile + j];
            s_lu_ws[i * stride2 + (r + j)]        = -alpha * s_vtv[tri];
            s_lu_ws[(r + i) * stride2 + j]        =  alpha * s_utu[tri];
            s_lu_ws[(r + i) * stride2 + (r + j)]  = ((i == j) ? 1.0f : 0.0f) - alpha * s_vtu[j * KTile + i];
        }
        s_lu_ws[i * stride2 + n2]       = s_b1[i];
        s_lu_ws[(r + i) * stride2 + n2] = s_b2[i];
    }
    bool fb_ok = true;
    for (uint col = 0u; col < n2; ++col) {
        uint piv = col;
        float max_v = msl_abs_f32(s_lu_ws[col * stride2 + col]);
        if (!scar_core_isfinite_f32(max_v)) { fb_ok = false; break; }
        for (uint row = col + 1u; row < n2; ++row) {
            float av = msl_abs_f32(s_lu_ws[row * stride2 + col]);
            if (!scar_core_isfinite_f32(av)) { fb_ok = false; break; }
            if (av > max_v) { max_v = av; piv = row; }
        }
        if (!fb_ok || max_v < SCAR_CAYLEY_GJ_PIV_F32) { fb_ok = false; break; }
        if (piv != col) {
            for (uint c = col; c <= n2; ++c) {
                float t = s_lu_ws[col * stride2 + c];
                s_lu_ws[col * stride2 + c] = s_lu_ws[piv * stride2 + c];
                s_lu_ws[piv * stride2 + c] = t;
            }
        }
        float diag = s_lu_ws[col * stride2 + col];
        float inv_p = 1.0f / diag;
        if (!scar_core_isfinite_f32(inv_p)) { fb_ok = false; break; }
        s_lu_ws[col * stride2 + col] = 1.0f;
        for (uint c = col + 1u; c <= n2; ++c) s_lu_ws[col * stride2 + c] *= inv_p;
        for (uint row = 0u; row < n2; ++row) {
            if (row == col) continue;
            float f = s_lu_ws[row * stride2 + col];
            if (f == 0.0f) continue;
            s_lu_ws[row * stride2 + col] = 0.0f;
            for (uint c = col + 1u; c <= n2; ++c) s_lu_ws[row * stride2 + c] -= f * s_lu_ws[col * stride2 + c];
        }
    }
    for (uint i = 0u; i < r; ++i) {
        float zi1 = fb_ok ? s_lu_ws[i * stride2 + n2] : 0.0f;
        float zi2 = fb_ok ? s_lu_ws[(r + i) * stride2 + n2] : 0.0f;
        s_z1[i] = scar_core_isfinite_f32(zi1) ? zi1 : 0.0f;
        s_z2[i] = scar_core_isfinite_f32(zi2) ? zi2 : 0.0f;
    }
}

kernel void k_prep_flow_cond_indirect(
    constant ScarMslFlowPrepParams& fp         [[buffer(0)]],
    device const float* h_cond                 [[buffer(1)]],
    device const float* pulse_bus              [[buffer(2)]],
    device const uint*  idx_map                [[buffer(3)]],
    device const uint*  d_tier_counts          [[buffer(4)]],
    device float*       cond_padded_out        [[buffer(5)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (tg_id >= d_tier_counts[fp.tier_slot]) return;
    uint pid = idx_map[tg_id];
    msl_pack_flow_cond_dev(
        cond_padded_out + pid * fp.out_dim_padded,
        h_cond + pid * fp.d_cond, fp.d_cond,
        pulse_bus + pid * fp.d_bus, fp.d_bus,
        fp.has_tau4, fp.tau_val, fp.out_dim_padded, tid, tg_size
    );
}

/* Evaluates column r of combined (U_tot, V_tot) on-the-fly with exact 2^E unit-row normalization! */
inline float msl_eval_uv_factor(
    bool is_v,
    uint r_idx,
    uint c,
    uint D,
    uint r_cur,
    uint base_rank,
    uint mos_rank,
    device const float* uv_base_row,
    device const uchar* mos_u_2bit,
    device const uchar* mos_b_2bit,
    threadgroup const float* s_u_s1,
    threadgroup const float* s_u_s2,
    threadgroup const float* s_u_scale,
    threadgroup const float* s_v_s1,
    threadgroup const float* s_v_s2,
    threadgroup const float* s_v_scale,
    threadgroup const uint*  s_mos_row
) {
    if (r_idx < r_cur) {
        if (!is_v) {
            float raw = msl_sanitize_f32(uv_base_row[ulong(r_idx) * ulong(D) + ulong(c)]);
            return ((raw * s_u_s1[r_idx]) * s_u_s2[r_idx]) * s_u_scale[r_idx];
        } else {
            float raw = msl_sanitize_f32(uv_base_row[ulong(base_rank + r_idx) * ulong(D) + ulong(c)]);
            return ((raw * s_v_s1[r_idx]) * s_v_s2[r_idx]) * s_v_scale[r_idx];
        }
    }
    uint m_slot = r_idx - r_cur;
    uint er_row = s_mos_row[m_slot];
    uint row_bytes = scar_core_ternary_row_bytes(D);
    if (!is_v) {
        return msl_unpack_ternary_elem(mos_u_2bit + ulong(er_row) * ulong(row_bytes), c) * s_u_scale[r_idx];
    } else {
        return msl_unpack_ternary_elem(mos_b_2bit + ulong(er_row) * ulong(row_bytes), c) * s_v_scale[r_idx];
    }
}

/* Single-source 64-bit-indexed 2^E unit-row scale extractor for Cayley U/V generator pairs */
inline void msl_compute_uv_2e_scales_tg(
    device const float* u_row,
    device const float* v_row,
    uint r_count,
    uint D,
    threadgroup float* s_red,
    threadgroup float* s_u_s1,
    threadgroup float* s_u_s2,
    threadgroup float* s_u_scale,
    threadgroup float* s_v_s1,
    threadgroup float* s_v_s2,
    threadgroup float* s_v_scale,
    uint tid,
    uint tg_size
) {
    for (uint r = 0u; r < r_count; ++r) {
        ulong r_off = ulong(r) * ulong(D);
        float u_amax = 0.0f, v_amax = 0.0f;
        for (uint c = tid; c < D; c += tg_size) {
            float au = msl_abs_f32(msl_sanitize_f32(u_row[r_off + ulong(c)]));
            float av = msl_abs_f32(msl_sanitize_f32(v_row[r_off + ulong(c)]));
            if (au > u_amax) u_amax = au;
            if (av > v_amax) v_amax = av;
        }
        float amax_u = msl_tg_reduce_max(u_amax, s_red, tid, tg_size);
        float amax_v = msl_tg_reduce_max(v_amax, s_red, tid, tg_size);
        float us1, us2, uis1, uis2, vs1, vs2, vis1, vis2;
        int ue, uz, ve, vz;
        msl_pow2_scales_from_amax_2e(amax_u, us1, us2, uis1, uis2, ue, uz);
        msl_pow2_scales_from_amax_2e(amax_v, vs1, vs2, vis1, vis2, ve, vz);

        float u_sq = 0.0f, v_sq = 0.0f;
        for (uint c = tid; c < D; c += tg_size) {
            float ux = (msl_sanitize_f32(u_row[r_off + ulong(c)]) * us1) * us2;
            float vx = (msl_sanitize_f32(v_row[r_off + ulong(c)]) * vs1) * vs2;
            u_sq += ux * ux;
            v_sq += vx * vx;
        }
        float sum_u_sq = msl_tg_reduce_sum(u_sq, s_red, tid, tg_size);
        float sum_v_sq = msl_tg_reduce_sum(v_sq, s_red, tid, tg_size);
        if (tid == 0u) {
            s_u_s1[r] = us1; s_u_s2[r] = us2;
            s_u_scale[r] = (uz != 0) ? 0.0f : (1.0f / max(sqrt(sum_u_sq), SCAR_UNIT_NORM_EPS_F32));
            s_v_s1[r] = vs1; s_v_s2[r] = vs2;
            s_v_scale[r] = (vz != 0) ? 0.0f : (1.0f / max(sqrt(sum_v_sq), SCAR_UNIT_NORM_EPS_F32));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SCAR_MSL_MOS_CHUNK_SIMDS (SCAR_GPU_1D_BLOCK_256 >> 5u)
#define SCAR_MSL_CAYLEY_UV_TILE_C 64u
static_assert(2u * uint(SCAR_CAYLEY_R_TILE_MAX) * SCAR_MSL_CAYLEY_UV_TILE_C <= 2u * SCAR_METAL_MAX_MODEL_DIM,
              "Cayley U/V SRAM tile must fit inside s_cond_ab[2 * SCAR_METAL_MAX_MODEL_DIM]");
static_assert(3u * uint(SCAR_CAYLEY_R_TILE_MAX) * uint(SCAR_CAYLEY_R_TILE_MAX) + 3u * uint(SCAR_CAYLEY_R_TILE_MAX) <= 2u * SCAR_METAL_MAX_MODEL_DIM,
              "Cayley Schur scratch must fit inside s_cond_ab[2 * SCAR_METAL_MAX_MODEL_DIM]");
static_assert((2u * uint(SCAR_CAYLEY_R_TILE_MAX)) * (2u * uint(SCAR_CAYLEY_R_TILE_MAX) + 1u) <= 2u * SCAR_METAL_MAX_MODEL_DIM,
              "Cayley 2r x 2r fallback scratch must fit inside s_cond_ab[2 * SCAR_METAL_MAX_MODEL_DIM]");

kernel void k_cayley_mos_schur_strang_indirect(
    constant ScarMslCayleyMosParams& cp        [[buffer(0)]],
    device float*       h_state                [[buffer(1)]], /* [T_pulsos, D] */
    device const float* base_uv_gen            [[buffer(2)]], /* [T_pulsos, 2 * D * base_rank] */
    device const float* h_partner              [[buffer(3)]], /* [T_pulsos, d_partner] */
    device const float* pulse_bus              [[buffer(4)]], /* [T_pulsos, d_bus] */
    device const float* mos_poles              [[buffer(5)]], /* [E, d_pole] */
    device const float* mos_kg                 [[buffer(6)]], /* [2, E] */
    device const uchar* mos_u_2bit             [[buffer(7)]], /* [E * r_m, D / 4] */
    device const uchar* mos_a_2bit             [[buffer(8)]], /* [E * r_m, (d_partner + d_bus) / 4] */
    device const uchar* mos_b_2bit             [[buffer(9)]], /* [E * r_m, D / 4] */
    device const uint*  idx_map                [[buffer(10)]],
    device const uint*  d_tier_counts          [[buffer(11)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    if (tg_id >= d_tier_counts[cp.tier_slot]) return;
    uint pid = idx_map[tg_id];
    uint D   = cp.D;
    uint rb  = cp.base_rank;
    uint r_cur = (cp.base_active != 0u) ? min(rb, 48u) : 0u;

    /* Wave 7A-2: ~31.16 KiB SRAM total (31,908 B <= 32,768 B Apple Silicon limit via packed symmetric s_vtv/s_utu) */
    threadgroup float s_x[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_cond_ab[2u * SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_red[32];
    threadgroup float s_mos_chunk_g[SCAR_MSL_MOS_CHUNK_SIMDS];
    threadgroup float s_vtu[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
    threadgroup float s_vtv[SCAR_CAYLEY_R_TILE_TRI];
    threadgroup float s_utu[SCAR_CAYLEY_R_TILE_TRI];
    threadgroup float s_b1[SCAR_CAYLEY_R_TILE_MAX];
    threadgroup float s_b2[SCAR_CAYLEY_R_TILE_MAX];
    threadgroup float s_z1[SCAR_CAYLEY_R_TILE_MAX];
    threadgroup float s_z2[SCAR_CAYLEY_R_TILE_MAX];
    threadgroup float s_u_s1[64], s_u_s2[64], s_u_scale[64];
    threadgroup float s_v_s1[64], s_v_s2[64], s_v_scale[64];
    threadgroup uint  s_mos_row[64];
    threadgroup int   s_best_e[SCAR_MOS_MAX_TOPK];
    threadgroup float s_best_g[SCAR_MOS_MAX_TOPK];
    threadgroup float s_rmix_blk[64];
    threadgroup uint  s_r_mos_cnt;

    device float* x_global = h_state + pid * D;
    for (uint c = tid; c < D; c += tg_size) s_x[c] = msl_sanitize_f32(x_global[c]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 1. Compute exact 2^E unit-row normalization scales for base generator columns [0 .. r_cur-1] */
    device const float* uv_row = base_uv_gen + ulong(pid) * ulong(2u * D) * ulong(rb);
    msl_compute_uv_2e_scales_tg(
        uv_row, uv_row + ulong(rb) * ulong(D), r_cur, D, s_red,
        s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, tid, tg_size
    );

    /* 2. Route In-Generator top_k 2-bit MoS Specialists (scar_engine_cpu.c:681-764) */
    if (tid == 0u) s_r_mos_cnt = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((cp.has_mos & SCAR_MOS_EXEC_FLAG_ENABLED) != 0u && cp.num_mos_experts > 0u && cp.mos_rank > 0u && cp.mos_top_k > 0u) {
        uint Dp  = cp.d_partner;
        uint Db  = cp.d_bus;
        uint Dab = Dp + Db;
        uint E   = cp.num_mos_experts;
        uint K   = min(min(cp.mos_top_k, SCAR_MOS_MAX_TOPK), E);
        bool use_dc = ((cp.has_mos & SCAR_MOS_EXEC_FLAG_DUAL_CONE) != 0u) && ((cp.d_pole & 63u) == 0u);

        device const float* hp = h_partner + pid * Dp;
        device const float* hb = pulse_bus + pid * Db;
        for (uint c = tid; c < Dp; c += tg_size) s_cond_ab[c]      = hp[c];
        for (uint c = tid; c < Db; c += tg_size) s_cond_ab[Dp + c] = hb[c];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            for (uint s = 0u; s < SCAR_MOS_MAX_TOPK; ++s) { s_best_e[s] = -1; s_best_g[s] = 0.0f; }
        }
        uint num_simds = min(msl_num_simdgroups(tg_size), SCAR_MSL_MOS_CHUNK_SIMDS);
        for (uint e_base = 0u; e_base < E; e_base += num_simds) {
            uint e_cnt = min(num_simds, E - e_base);
            if (!use_dc) {
                if (simd_id < e_cnt) {
                    uint e = e_base + simd_id;
                    device const float* p_e = mos_poles + ulong(e) * ulong(cp.d_pole);
                    float cs_lane = 0.0f;
                    for (uint c = simd_lane; c < cp.d_pole; c += 32u) cs_lane += s_cond_ab[c] * p_e[c];
                    float cs = simd_sum(msl_sanitize_f32(cs_lane));
                    if (simd_lane == 0u) {
                        s_mos_chunk_g[simd_id] = scar_core_mos_effective_gate(cs, mos_kg[e], mos_kg[E + e]);
                    }
                }
            } else {
                float c0_lane = 0.0f;
                float c1_lane = 0.0f;
                uint e_cur = (simd_id < e_cnt) ? (e_base + simd_id) : 0u;
                device const float* p_e = mos_poles + ulong(e_cur) * ulong(cp.d_pole);
                for (uint b64 = 0u; b64 < cp.d_pole; b64 += 64u) {
                    if (tid == 0u) {
                        float rmix64[64];
                        for (uint k = 0u; k < 64u; ++k) rmix64[k] = s_cond_ab[b64 + k];
                        scar_core_mos_rmix_block64_f32(rmix64);
                        for (uint k = 0u; k < 64u; ++k) s_rmix_blk[k] = rmix64[k];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (simd_id < e_cnt) {
                        uint k0 = simd_lane;
                        uint k1 = simd_lane + 32u;
                        float p0 = p_e[b64 + k0];
                        float p1 = p_e[b64 + k1];
                        c0_lane += s_cond_ab[b64 + k0] * p0 + s_cond_ab[b64 + k1] * p1;
                        c1_lane += s_rmix_blk[k0]      * p0 + s_rmix_blk[k1]      * p1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (simd_id < e_cnt) {
                    float c0 = simd_sum(msl_sanitize_f32(c0_lane));
                    float c1 = simd_sum(msl_sanitize_f32(c1_lane));
                    if (simd_lane == 0u) {
                        s_mos_chunk_g[simd_id] = scar_core_mos_dual_cone_gate(c0, c1, mos_kg[e_cur], mos_kg[E + e_cur]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                for (uint ei = 0u; ei < e_cnt; ++ei) {
                    float gate = s_mos_chunk_g[ei];
                    if (gate <= 0.0f) continue;
                    uint e = e_base + ei;
                    for (uint slot = 0u; slot < K; ++slot) {
                        if (gate > s_best_g[slot]) {
                            for (uint sh = K - 1u; sh > slot; --sh) {
                                s_best_g[sh] = s_best_g[sh - 1u];
                                s_best_e[sh] = s_best_e[sh - 1u];
                            }
                            s_best_g[slot] = gate;
                            s_best_e[slot] = int(e);
                            break;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float inv_sqrt_ab = 1.0f / sqrt(float(max(Dab, 1u)));
        uint a_row_bytes  = scar_core_ternary_row_bytes(Dab);
        uint u_row_bytes  = scar_core_ternary_row_bytes(D);
        uint r_added = 0u;

        for (uint slot = 0u; slot < K; ++slot) {
            int e = s_best_e[slot];
            float gate = s_best_g[slot];
            if (e < 0 || gate <= 0.0f) break;
            float rt_g = sqrt(gate);

            for (uint j = 0u; j < cp.mos_rank && (r_cur + r_added) < 64u; ++j) {
                uint er_row = uint(e) * cp.mos_rank + j;
                float a_part = 0.0f, u_nnz = 0.0f, b_nnz = 0.0f;
                for (uint c = tid; c < Dab; c += tg_size) {
                    a_part += s_cond_ab[c] * msl_unpack_ternary_elem(mos_a_2bit + er_row * a_row_bytes, c);
                }
                for (uint c = tid; c < D; c += tg_size) {
                    float uv = msl_unpack_ternary_elem(mos_u_2bit + er_row * u_row_bytes, c);
                    float bv = msl_unpack_ternary_elem(mos_b_2bit + er_row * u_row_bytes, c);
                    u_nnz += uv * uv;
                    b_nnz += bv * bv;
                }
                float s_a_part = msl_tg_reduce_sum(a_part, s_red, tid, tg_size);
                float unrm     = msl_tg_reduce_sum(u_nnz, s_red, tid, tg_size);
                float bnrm     = msl_tg_reduce_sum(b_nnz, s_red, tid, tg_size);
                if (tid == 0u) {
                    uint dst_r = r_cur + r_added;
                    float s_j  = s_a_part * inv_sqrt_ab;
                    s_mos_row[r_added] = er_row;
                    s_u_s1[dst_r] = 1.0f; s_u_s2[dst_r] = 1.0f;
                    s_v_s1[dst_r] = 1.0f; s_v_s2[dst_r] = 1.0f;
                    s_u_scale[dst_r] = (unrm > 0.0f) ? (rt_g / sqrt(unrm)) : 0.0f;
                    s_v_scale[dst_r] = (bnrm > 0.0f) ? ((rt_g * s_j) / sqrt(bnrm)) : 0.0f;
                }
                r_added += 1u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid == 0u) s_r_mos_cnt = r_added;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r_tot = r_cur + s_r_mos_cnt;
    if (r_tot == 0u) return;

    /* 3. Wave 6A (V2.2): 2nd-Order Palindromic Strang Tiling (r_tile_max = SCAR_CAYLEY_R_TILE_MAX) + 2x2 Schur */
    if (cp.dt != 0.0f && scar_core_isfinite_f32(cp.dt)) {
    const uint kTile = uint(SCAR_CAYLEY_R_TILE_MAX);
    int num_tiles    = int((r_tot + (kTile - 1u)) / kTile);
    int num_substeps = scar_core_cayley_strang_num_substeps(num_tiles, cp.dt);

    for (int step = 0; step < num_substeps; ++step) {
        int t_idx_i = 0;
        float dt_sub = 0.0f;
        scar_core_cayley_strang_substep(num_tiles, step, 0, cp.dt, &t_idx_i, &dt_sub);
        uint t_idx = uint(t_idx_i);
        float alpha = 0.5f * dt_sub;
        uint r0 = t_idx * kTile;
        uint rt = min(kTile, r_tot - r0);

        /* Zero tile Gram matrices and projections (packed lower-triangular s_vtv/s_utu — zero race!) */
        for (uint ij = tid; ij < rt * rt; ij += tg_size) {
            uint i = ij / rt;
            uint j = ij % rt;
            s_vtu[i * kTile + j] = 0.0f;
        }
        uint rt_tri = (rt * (rt + 1u)) >> 1u;
        for (uint idx = tid; idx < rt_tri; idx += tg_size) {
            s_vtv[idx] = 0.0f;
            s_utu[idx] = 0.0f;
        }
        if (tid < rt) {
            s_b1[tid] = 0.0f;
            s_b2[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Reuse s_cond_ab[4096] as U[24][64] + V[24][64] SRAM tile cache (3,072 <= 4,096 floats!) */
        threadgroup float* s_u_tile = s_cond_ab;
        threadgroup float* s_v_tile = s_cond_ab + kTile * SCAR_MSL_CAYLEY_UV_TILE_C;
        for (uint c_base = 0u; c_base < D; c_base += SCAR_MSL_CAYLEY_UV_TILE_C) {
            uint c_cnt = min(SCAR_MSL_CAYLEY_UV_TILE_C, D - c_base);
            uint n_uv  = rt * c_cnt;
            for (uint idx = tid; idx < n_uv; idx += tg_size) {
                uint i = idx / c_cnt;
                uint cl = idx % c_cnt;
                uint c = c_base + cl;
                s_u_tile[i * SCAR_MSL_CAYLEY_UV_TILE_C + cl] = msl_eval_uv_factor(false, r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                s_v_tile[i * SCAR_MSL_CAYLEY_UV_TILE_C + cl] = msl_eval_uv_factor(true,  r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ij = tid; ij < rt * rt; ij += tg_size) {
                uint i = ij / rt;
                uint j = ij % rt;
                threadgroup const float* vi_p = s_v_tile + i * SCAR_MSL_CAYLEY_UV_TILE_C;
                threadgroup const float* uj_p = s_u_tile + j * SCAR_MSL_CAYLEY_UV_TILE_C;
                float vtu = 0.0f;
                if (j <= i) {
                    threadgroup const float* ui_p = s_u_tile + i * SCAR_MSL_CAYLEY_UV_TILE_C;
                    threadgroup const float* vj_p = s_v_tile + j * SCAR_MSL_CAYLEY_UV_TILE_C;
                    float vtv = 0.0f, utu = 0.0f;
                    for (uint cl = 0u; cl < c_cnt; ++cl) {
                        float ui = ui_p[cl], vi = vi_p[cl], uj = uj_p[cl], vj = vj_p[cl];
                        vtu += vi * uj;
                        vtv += vi * vj;
                        utu += ui * uj;
                    }
                    uint tri = scar_core_tri_sym_idx(i, j);
                    s_vtu[i * kTile + j] += vtu;
                    s_vtv[tri] += vtv;
                    s_utu[tri] += utu;
                } else {
                    for (uint cl = 0u; cl < c_cnt; ++cl) {
                        vtu += vi_p[cl] * uj_p[cl];
                    }
                    s_vtu[i * kTile + j] += vtu;
                }
            }
            if (tid < rt) {
                threadgroup const float* ui_p = s_u_tile + tid * SCAR_MSL_CAYLEY_UV_TILE_C;
                threadgroup const float* vi_p = s_v_tile + tid * SCAR_MSL_CAYLEY_UV_TILE_C;
                float vx = 0.0f, ux = 0.0f;
                for (uint cl = 0u; cl < c_cnt; ++cl) {
                    float xc = s_x[c_base + cl];
                    ux += ui_p[cl] * xc;
                    vx += vi_p[cl] * xc;
                }
                s_b1[tid] += vx;
                s_b2[tid] += ux;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            msl_schur_solve_tile<uint(SCAR_CAYLEY_R_TILE_MAX)>(s_vtu, s_vtv, s_utu, s_b1, s_b2, rt, alpha, s_z1, s_z2, s_cond_ab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < D; c += tg_size) {
            float pz = 0.0f;
            for (uint i = 0u; i < rt; ++i) {
                float ui = msl_eval_uv_factor(false, r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float vi = msl_eval_uv_factor(true,  r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                pz += ui * s_z1[i] - vi * s_z2[i];
            }
            s_x[c] = msl_sanitize_f32(s_x[c] - dt_sub * pz);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    for (uint c = tid; c < D; c += tg_size) x_global[c] = s_x[c];
}

/* ============================================================================
 * 7. Kernel 6: Reversible FWHT-64 + Block-64 Rank-1 Cayley Harmonic Mixer
 *    Exact Match to scar_apply_block_cayley_harmonic_mix (scar_engine_cpu.c:767-781)!
 * ============================================================================ */

kernel void k_fwht64_block_cayley_mixer_indirect(
    constant ScarMslMixerParams& mp            [[buffer(0)]],
    device float*       h_target               [[buffer(1)]], /* [T_pulsos, D] */
    device const float* mix_vel                [[buffer(2)]], /* [T_pulsos, D] */
    device const uint*  idx_map                [[buffer(3)]],
    device const uint*  d_tier_counts          [[buffer(4)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    if (tg_id >= d_tier_counts[mp.tier_slot]) return;
    uint pid = idx_map[tg_id];
    uint D   = mp.d_target;
    float alpha = 0.5f * mp.dt_mix;

    threadgroup float s_h[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_u[SCAR_METAL_MAX_MODEL_DIM];
    device float* h_row       = h_target + pid * D;
    device const float* v_row = mix_vel  + pid * D;

    uint num_blocks64    = D / 64u;
    uint num_simd_groups = msl_num_simdgroups(tg_size);

    for (uint blk = simd_id; blk < num_blocks64; blk += num_simd_groups) {
        uint base = blk * 64u;
        uint c0 = base + 2u * simd_lane;
        uint c1 = c0 + 1u;

        /* 1. Forward FWHT-64 (normalized by 1/8, prescale-safe at +-FLT_MAX) */
        float x0 = msl_sanitize_f32(h_row[c0]);
        float x1 = msl_sanitize_f32(h_row[c1]);
        msl_fwht64_simd32_norm(x0, x1, simd_lane);
        s_h[c0] = x0;
        s_h[c1] = x1;

        /* 2. Unit-normalize mix_vel[base..base+63] via 2^E in SIMD group */
        float m0 = msl_sanitize_f32(v_row[c0]);
        float m1 = msl_sanitize_f32(v_row[c1]);
        float lmax = max(msl_abs_f32(m0), msl_abs_f32(m1));
        for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            lmax = max(lmax, simd_shuffle_xor(lmax, ushort(mask)));
        }
        float s1, s2, is1, is2;
        int e_exp, is_z;
        msl_pow2_scales_from_amax_2e(lmax, s1, s2, is1, is2, e_exp, is_z);
        float ms0 = (m0 * s1) * s2;
        float ms1 = (m1 * s1) * s2;
        float sq = ms0 * ms0 + ms1 * ms1;
        for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            sq += simd_shuffle_xor(sq, ushort(mask));
        }
        float nrm_s = max(sqrt(sq), SCAR_UNIT_NORM_EPS_F32);
        float inv_n = (is_z != 0) ? 0.0f : (1.0f / nrm_s);
        float u0 = ms0 * inv_n;
        float u1 = ms1 * inv_n;
        s_u[c0] = u0;
        s_u[c1] = u1;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (is_z == 0) {
            /* v64[i] = u64[(i + 63) & 63] */
            float v0 = s_u[base + ((2u * simd_lane + 63u) & 63u)];
            float v1 = s_u[base + ((2u * simd_lane + 1u + 63u) & 63u)];

            float part_vtu = v0 * u0 + v1 * u1;
            float part_vx  = v0 * x0 + v1 * x1;
            float part_ux  = u0 * x0 + u1 * x1;
            for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
                part_vtu += simd_shuffle_xor(part_vtu, ushort(mask));
                part_vx  += simd_shuffle_xor(part_vx,  ushort(mask));
                part_ux  += simd_shuffle_xor(part_ux,  ushort(mask));
            }
            /* Closed-form 2x2 Cayley system:
             * [[1 + a*vtu, -a], [a, 1 - a*vtu]] * [z1; z2] = [vx; ux]
             * det = (1 - a^2 * vtu^2) + a^2 = 1 + a^2 * (1 - vtu^2) >= 1.0! */
            float a11 = 1.0f + alpha * part_vtu;
            float a12 = -alpha;
            float a21 =  alpha;
            float a22 = 1.0f - alpha * part_vtu;
            float inv_det = scar_core_safe_inv_det_f32(a11 * a22 - a12 * a21);
            float z1 = ( a22 * part_vx - a12 * part_ux) * inv_det;
            float z2 = (-a21 * part_vx + a11 * part_ux) * inv_det;
            x0 -= mp.dt_mix * (u0 * z1 - v0 * z2);
            x1 -= mp.dt_mix * (u1 * z1 - v1 * z2);
        }

        /* 3. Inverse FWHT-64 (normalized by 1/8, prescale-safe at +-FLT_MAX) */
        msl_fwht64_simd32_norm(x0, x1, simd_lane);
        h_row[c0] = x0;
        h_row[c1] = x1;
    }
}

/* ============================================================================
 * 8. Kernel 7: Update O(1) Causal Byte Boundary Ring recent_bytes[B, 64]
 * ============================================================================ */

kernel void k_update_recent_bytes(
    constant ScarMslFrontendParams& p          [[buffer(0)]],
    device const uchar* byte_ids               [[buffer(1)]],
    device uchar*       recent_bytes           [[buffer(2)]],
    device uint*        recent_len             [[buffer(3)]],
    uint b                                     [[thread_position_in_grid]]
) {
    if (b >= p.B || p.T == 0u) return;
    uint old_len = min(recent_len[b], SCAR_RECENT_BYTES_CAP);
    uchar tmp[SCAR_RECENT_BYTES_CAP];
    if (p.T >= SCAR_RECENT_BYTES_CAP) {
        uint start_t = p.T - SCAR_RECENT_BYTES_CAP;
        for (uint i = 0u; i < SCAR_RECENT_BYTES_CAP; ++i) tmp[i] = byte_ids[b * p.T + start_t + i];
        for (uint i = 0u; i < SCAR_RECENT_BYTES_CAP; ++i) recent_bytes[b * SCAR_RECENT_BYTES_CAP + i] = tmp[i];
        recent_len[b] = SCAR_RECENT_BYTES_CAP;
    } else {
        uint new_len = min(old_len + p.T, SCAR_RECENT_BYTES_CAP);
        uint keep_old = new_len - p.T;
        uint old_start = old_len - keep_old;
        for (uint i = 0u; i < keep_old; ++i) tmp[i] = recent_bytes[b * SCAR_RECENT_BYTES_CAP + old_start + i];
        for (uint i = 0u; i < p.T; ++i) tmp[keep_old + i] = byte_ids[b * p.T + i];
        for (uint i = 0u; i < new_len; ++i) recent_bytes[b * SCAR_RECENT_BYTES_CAP + i] = tmp[i];
        recent_len[b] = new_len;
    }
}

/* ============================================================================
 * 9. Kernel 8: Tsallis-1.5 SphericalCapSimplexHead + 0x00 Vacuum Abstention
 *    Exact Match to scar_engine_cpu.c:1516-1565!
 * ============================================================================ */

/* Single-source SIMD-group 3-anchor SphericalCapSimplexHead logit mixer
 * (shared by k_head_tsallis15_readout & k_gj_readout_step). */
template <bool ComputeWorldSup, typename HfPtr>
inline float msl_simplex_head_mix_logits_generic(
    HfPtr               hf_vec,
    device const float* hw_vec,
    device const float* bus_vec,
    device const float* out_form_anchors,
    device const float* out_world_anchors,
    device const float* out_bus_anchors,
    device float*       row_logits,
    float mix_w0,
    float mix_w1,
    float mix_w2,
    uint V,
    uint Df,
    uint Dw,
    uint Db,
    uint simd_lane,
    uint simd_id,
    uint num_simds
) {
    float local_max_sup = SCAR_SCACHE_COS_INIT_F32;
    for (uint v = simd_id; v < V; v += num_simds) {
        device const float* af = out_form_anchors  + ulong(v) * ulong(Df);
        device const float* aw = out_world_anchors + ulong(v) * ulong(Dw);
        device const float* ab = out_bus_anchors   + ulong(v) * ulong(Db);
        float cf_lane = 0.0f, cw_lane = 0.0f, cb_lane = 0.0f;
        for (uint c = simd_lane; c < Df; c += 32u) cf_lane += hf_vec[c]  * af[c];
        for (uint c = simd_lane; c < Dw; c += 32u) cw_lane += hw_vec[c]  * aw[c];
        for (uint c = simd_lane; c < Db; c += 32u) cb_lane += bus_vec[c] * ab[c];
        float cf = simd_sum(msl_sanitize_f32(cf_lane));
        float cw = simd_sum(msl_sanitize_f32(cw_lane));
        float cb = simd_sum(msl_sanitize_f32(cb_lane));
        if (simd_lane == 0u) {
            float mix_sum = msl_sanitize_f32(
                msl_sanitize_f32(mix_w0 * cf) +
                msl_sanitize_f32(mix_w1 * cw) +
                msl_sanitize_f32(mix_w2 * cb)
            );
            row_logits[v] = mix_sum;
            if (ComputeWorldSup && v > 0u) {
                float sup = scar_core_world_support_f32(cw, cb);
                if (sup > local_max_sup) local_max_sup = sup;
            }
        }
    }
    return local_max_sup;
}

kernel void k_head_tsallis15_readout(
    constant ScarMslHeadParams& hp             [[buffer(0)]],
    device const uint*  byte_to_pulse          [[buffer(1)]],
    device const float* hf_raw                 [[buffer(2)]],
    device const float* pulse_hf               [[buffer(3)]],
    device const float* pulse_hw               [[buffer(4)]],
    device const float* pulse_bus              [[buffer(5)]],
    device const float* out_form_anchors       [[buffer(6)]],
    device const float* out_world_anchors      [[buffer(7)]],
    device const float* out_bus_anchors        [[buffer(8)]],
    device const float* head_scalars           [[buffer(9)]],
    device float*       out_logits             [[buffer(10)]],
    device float*       out_probs              [[buffer(11)]],
    device uchar*       out_actions            [[buffer(12)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    uint total_bt = hp.B * hp.T;
    if (tg_id >= total_bt) return;

    uint pid = byte_to_pulse[tg_id];
    uint V   = hp.vocab_size;
    if (V == 0u) {
        if (tid == 0u) out_actions[tg_id] = 0u;
        return;
    }
    uint Df  = hp.d_form;
    uint Dw  = hp.d_world;
    uint Db  = hp.d_bus;

    threadgroup float s_hf[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_red[32];
    threadgroup uint  s_idx[32];

    for (uint c = tid; c < Df; c += tg_size) {
        s_hf[c] = pulse_hf[pid * Df + c] + SCAR_HEAD_HF_RAW_SKIP_W_F32 * hf_raw[tg_id * Df + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_hf, s_red, Df, tid, tg_size);

    device const float* p_hw = pulse_hw  + pid * Dw;
    device const float* p_bs = pulse_bus + pid * Db;
    device float* row_logits = out_logits + ulong(tg_id) * ulong(V);
    device float* row_probs  = out_probs  + ulong(tg_id) * ulong(V);

    float mix_w0    = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_FORM]);
    float mix_w1    = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_WORLD]);
    float mix_w2    = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_BUS]);
    float head_temp = msl_sanitize_f32(head_scalars[SCAR_HS_HEAD_TEMP]);

    float local_max_sup = msl_simplex_head_mix_logits_generic<true>(
        s_hf, p_hw, p_bs,
        out_form_anchors, out_world_anchors, out_bus_anchors, row_logits,
        mix_w0, mix_w1, mix_w2, V, Df, Dw, Db,
        simd_lane, simd_id, msl_num_simdgroups(tg_size)
    );
    float zmax = msl_apply_cap_gain_and_zmax_dev(
        row_logits, s_red, s_idx, head_temp, head_scalars[SCAR_HS_CAP_GAIN], V, tid, tg_size
    );
    float max_world_support = msl_tg_reduce_max(local_max_sup, s_red, tid, tg_size);

    msl_tsallis15_dev(row_logits, row_probs, s_red, zmax, V, tid, tg_size);

    if (scar_core_vacuum_should_abstain_f32(max_world_support, hp.vacuum_kappa)) {
        if (tid == 0u) out_actions[tg_id] = 0u;
    } else {
        float u_qmc = scar_core_noble8_qmc_u01_f32(ulong(tg_id), int(V), 0);
        uint chosen_v = msl_tg_tsallis15_select_qmc_u32(row_probs, 0u, V, u_qmc, s_red, s_idx, tid, tg_size);
        if (tid == 0u) {
            out_actions[tg_id] = (chosen_v == 0u) ? uchar(0u) : msl_vocab_token_to_nonvac_byte(chosen_v);
        }
    }
}

/* ============================================================================
 * 10. PointScarFlow 3D Deterministic Fibonacci S^2 -> Crystal Kernels (<= 4 MiB)
 *     Exact Match to scar_cpu_point_flow_3d_infer (scar_engine_cpu.c:1645-1778)!
 * ============================================================================ */

kernel void k_point_flow_3d_init(
    constant ScarMslPoint3DParams& pp          [[buffer(0)]],
    device const float* z_world_in             [[buffer(1)]], /* [d_world] */
    device const float* point3d_poles          [[buffer(2)]], /* [16 * d_world + 48] */
    device float*       zw_u_out               [[buffer(3)]], /* [d_world] */
    device float*       w_cap_out              [[buffer(4)]], /* [16] */
    device float*       target_centroid_out    [[buffer(5)]], /* [4] (xyz + pad) */
    device float*       xyz_out                [[buffer(6)]], /* [cnt, 3] for tile [p0..p0+cnt) */
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    uint Dw = pp.d_world;
    threadgroup float s_zw[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_scores[SCAR_P3D_NUM_ANCHORS];
    threadgroup float s_probs[SCAR_P3D_NUM_ANCHORS];
    threadgroup float s_red[32];

    for (uint c = tid; c < Dw; c += tg_size) {
        s_zw[c] = z_world_in[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_zw, s_red, Dw, tid, tg_size);

    for (uint c = tid; c < Dw; c += tg_size) {
        zw_u_out[c] = s_zw[c];
    }

    for (uint m = tid; m < SCAR_P3D_NUM_ANCHORS; m += tg_size) {
        device const float* pm = point3d_poles + m * Dw;
        float dot_m = 0.0f;
        for (uint c = 0u; c < Dw; ++c) {
            dot_m += s_zw[c] * pm[c];
        }
        s_scores[m] = SCAR_P3D_CAP_TEMP * dot_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_tsallis15_tg(s_scores, s_probs, s_red, SCAR_P3D_NUM_ANCHORS, tid, tg_size);

    if (tid < SCAR_P3D_NUM_ANCHORS) {
        w_cap_out[tid] = s_probs[tid];
    }
    if (tid == 0u) {
        device const float* p_dirs3 = point3d_poles + SCAR_P3D_NUM_ANCHORS * Dw;
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        for (uint m = 0u; m < SCAR_P3D_NUM_ANCHORS; ++m) {
            float wm = s_probs[m];
            cx += wm * p_dirs3[m * 3u + 0u];
            cy += wm * p_dirs3[m * 3u + 1u];
            cz += wm * p_dirs3[m * 3u + 2u];
        }
        target_centroid_out[0] = cx;
        target_centroid_out[1] = cy;
        target_centroid_out[2] = cz;
        target_centroid_out[3] = 0.0f;
    }

    /* Initialize Fibonacci sphere S^2 coordinates for [p0 .. p0 + cnt) */
    for (uint k = tid; k < pp.cnt; k += tg_size) {
        float pt3[3];
        scar_core_p3d_fibonacci_s2_point(pp.p0 + k, pp.num_points, pt3);
        xyz_out[k * 3u + 0u] = pt3[0];
        xyz_out[k * 3u + 1u] = pt3[1];
        xyz_out[k * 3u + 2u] = pt3[2];
    }
}

kernel void k_point_flow_3d_prep(
    constant ScarMslPoint3DParams& pp          [[buffer(0)]],
    device const float* zw_u                   [[buffer(1)]], /* [d_world] */
    device const float* xyz                    [[buffer(2)]], /* [batch_pts, 3] */
    device float*       vel_in_out             [[buffer(3)]], /* [cnt, d_world + 64] */
    uint k                                     [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (k >= pp.cnt) return;
    uint Dw = pp.d_world;
    uint in_vel = Dw + 64u;
    device float* dst = vel_in_out + k * in_vel;

    for (uint c = tid; c < Dw; c += tg_size) {
        dst[c] = zw_u[c];
    }

    threadgroup float s_emb[64];
    threadgroup float s_red[32];

    device const float* pt = xyz + (pp.p0 + k) * 3u;
    float px = pt[0];
    float py = pt[1];
    float pz = pt[2];

    for (uint f = tid; f < SCAR_P3D_HARMONIC_BANDS; f += tg_size) {
        float band4[4];
        scar_core_p3d_harmonic_band4(f, px, py, pz, pp.tau, band4);
        s_emb[f * 4u + 0u] = band4[0];
        s_emb[f * 4u + 1u] = band4[1];
        s_emb[f * 4u + 2u] = band4[2];
        s_emb[f * 4u + 3u] = band4[3];
    }
    if (tid == 0u) {
        float tau4[4];
        msl_encode_tau4(pp.tau, tau4);
        s_emb[60] = tau4[0];
        s_emb[61] = tau4[1];
        s_emb[62] = tau4[2];
        s_emb[63] = tau4[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_unit_row_2e_tg(s_emb, s_red, 64u, tid, tg_size);

    for (uint c = tid; c < 64u; c += tg_size) {
        dst[Dw + c] = s_emb[c];
    }
}

kernel void k_point_flow_3d_step(
    constant ScarMslPoint3DParams& pp          [[buffer(0)]],
    device const float* point3d_poles          [[buffer(1)]], /* [16 * d_world + 48] */
    device const float* w_cap                  [[buffer(2)]], /* [16] */
    device const float* target_centroid        [[buffer(3)]], /* [4] */
    device const float* vel_out                [[buffer(4)]], /* [cnt, 64] */
    device float*       xyz_inout              [[buffer(5)]], /* [batch_pts, 3] */
    uint k                                     [[thread_position_in_grid]]
) {
    if (k >= pp.cnt) return;
    device float* pt_dev = xyz_inout + (pp.p0 + k) * 3u;
    device const float* vf = vel_out + k * 64u;
    device const float* p_dirs3 = point3d_poles + SCAR_P3D_NUM_ANCHORS * pp.d_world;

    float pt_loc[3] = { pt_dev[0], pt_dev[1], pt_dev[2] };
    scar_core_p3d_polar_ot_e8_step_f32(pt_loc, vf, p_dirs3, w_cap, target_centroid, pp.dt);
    pt_dev[0] = pt_loc[0];
    pt_dev[1] = pt_loc[1];
    pt_dev[2] = pt_loc[2];
}

/* ============================================================================
 * 11. Frontier Scout Full-Fidelity d_key Speculative Ghost-Jump Lookahead Kernels
 *     (Zero s_hw[k % Dw] shortcut, Zero ScarBusStateO1 Mutation, Zero Mid-Rollout Sync,
 *      Supports df/dw/db/dk <= 4096 via Device Workspace Buffers, <= 16 KiB SRAM)
 * ============================================================================ */

/* Stage 1: Context Append + Canonical 7-Tap Fibonacci Wave + Rep1..3 + Morpheme Span +
 *          Mandatory GoldenSlice P_perp_lang + Pack x_qkv + Optional Tri-Compass Input */
kernel void k_gj_wave_goldenslice(
    constant ScarMslGhostJumpParams& gp        [[buffer(0)]],
    device const uchar* st_recent_bytes        [[buffer(1)]],
    device const uint*  st_recent_len          [[buffer(2)]],
    device const uchar* prefix_bytes           [[buffer(3)]],
    device const float* st_h_origin            [[buffer(4)]],
    device const float* st_h_prev              [[buffer(5)]],
    device const float* st_k_prev              [[buffer(6)]],
    device const uchar* st_has_prev_key        [[buffer(7)]],
    device const float* byte_form_poles        [[buffer(8)]],
    device const float* byte_world_poles       [[buffer(9)]],
    device const float* golden_u_lang          [[buffer(10)]],
    device const float* head_scalars           [[buffer(11)]],
    device uchar*       d_ctx                  [[buffer(12)]], /* [K_br, 64] */
    device uint*        d_clen                 [[buffer(13)]], /* [K_br] */
    device const uint*  d_cur_byte             [[buffer(14)]], /* [K_br] */
    device float*       d_virt_kprev           [[buffer(15)]], /* [K_br, dk] */
    device uint*        d_virt_has_kp          [[buffer(16)]], /* [K_br] */
    device float*       d_virt_horig           [[buffer(17)]], /* [dw] shared read-only after root */
    device float*       d_virt_hprev           [[buffer(18)]], /* [K_br, dw] */
    device float*       d_hf_raw               [[buffer(19)]], /* [n_rows, df] */
    device float*       d_hw_raw               [[buffer(20)]], /* [n_rows, dw] */
    device float*       d_hf_flow              [[buffer(21)]], /* [n_rows, df] */
    device float*       d_hw_flow              [[buffer(22)]], /* [n_rows, dw] */
    device float*       d_x_qkv                [[buffer(23)]], /* [n_rows, df + dw] */
    device float*       d_tri_in               [[buffer(24)]], /* [n_rows, 3 * dw] */
    device float*       d_root_hw_raw          [[buffer(25)]], /* [dw] */
    device float*       d_vhw_raw              [[buffer(26)]], /* [K_br, H_st, dw] */
    uint row                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (row >= gp.n_rows) return;
    uint V  = gp.V;
    uint Df = gp.df;
    uint Dw = gp.dw;
    uint Dk = gp.dk;
    bool is_root = (gp.step_idx == 0xFFFFFFFFu);

    threadgroup uint  s_ctx[SCAR_RECENT_BYTES_CAP];
    threadgroup uint  s_clen;
    threadgroup float s_red[32];
    threadgroup float s_proj8[SCAR_GOLDEN_SLICE_ROWS];

    device uchar* ctx_row = d_ctx + ulong(row) * ulong(SCAR_RECENT_BYTES_CAP);
    if (tid == 0u) {
        if (is_root) {
            uint rlen = min(st_recent_len[0], SCAR_RECENT_BYTES_CAP);
            uint plen = min(gp.prefix_len, SCAR_RECENT_BYTES_CAP);
            uint tot  = rlen + plen;
            uint keep = min(tot, SCAR_RECENT_BYTES_CAP);
            uint skip = tot - keep;
            for (uint i = 0u; i < keep; ++i) {
                uint src_i = skip + i;
                uint b_val = uint((src_i < rlen) ? st_recent_bytes[src_i] : prefix_bytes[src_i - rlen]);
                s_ctx[i]   = b_val;
                ctx_row[i] = uchar(b_val);
            }
            s_clen = keep;
            d_clen[0] = keep;
        } else {
            uint cl = min(d_clen[row], SCAR_RECENT_BYTES_CAP);
            for (uint i = 0u; i < cl; ++i) s_ctx[i] = uint(ctx_row[i]);
            uint cb = d_cur_byte[row] & 0xFFu;
            if (cl < SCAR_RECENT_BYTES_CAP) {
                s_ctx[cl++] = cb;
            } else {
                for (uint i = 0u; i < SCAR_RECENT_BYTES_CAP - 1u; ++i) s_ctx[i] = s_ctx[i + 1u];
                s_ctx[SCAR_RECENT_BYTES_CAP - 1u] = cb;
            }
            s_clen = cl;
            d_clen[row] = cl;
            for (uint i = 0u; i < cl; ++i) ctx_row[i] = uchar(s_ctx[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    device float* hf_raw_row  = d_hf_raw  + ulong(row) * ulong(Df);
    device float* hw_raw_row  = d_hw_raw  + ulong(row) * ulong(Dw);
    device float* hf_flow_row = d_hf_flow + ulong(row) * ulong(Df);
    device float* hw_flow_row = d_hw_flow + ulong(row) * ulong(Dw);

    /* Canonical ByteShockFrontEnd tail matching scar_ghost_frontend_tail (scar_engine_cpu.c:2401-2474) */
    uint clen = s_clen;
    if (clen == 0u) {
        for (uint c = tid; c < Df; c += tg_size) hf_raw_row[c] = byte_form_poles[c];
        for (uint c = tid; c < Dw; c += tg_size) hw_raw_row[c] = byte_world_poles[c];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(hf_raw_row, s_red, Df, tid, tg_size);
        msl_unit_row_2e_dev(hw_raw_row, s_red, Dw, tid, tg_size);
    } else {
        uchar tail_rev[14];
        uint tail_len = min(clen, 14u);
        for (uint lag = 0u; lag < tail_len; ++lag) {
            tail_rev[lag] = uchar(s_ctx[clen - 1u - lag] & 0xFFu);
        }
        msl_frontend_wave_rep_morpheme_generic<true, true>(
            tail_rev, tail_len, byte_form_poles, byte_world_poles, head_scalars,
            hf_raw_row, hw_raw_row, hw_flow_row, s_red, V, Df, Dw, tid, tg_size
        );
    }

    /* Snapshot raw hw + copy initial working flow vectors + initialize read-only root state copies */
    for (uint c = tid; c < Df; c += tg_size) hf_flow_row[c] = hf_raw_row[c];
    for (uint c = tid; c < Dw; c += tg_size) hw_flow_row[c] = hw_raw_row[c];
    if (is_root) {
        for (uint c = tid; c < Dw; c += tg_size) d_root_hw_raw[c] = hw_raw_row[c];
        uint has_kp0 = (st_has_prev_key[0] != 0u) ? 1u : 0u;
        for (uint c = tid; c < Dk; c += tg_size) d_virt_kprev[c] = st_k_prev[c];
        if (tid == 0u) d_virt_has_kp[0] = has_kp0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (has_kp0 != 0u) {
            (void)msl_sanitize_state_unit_vec_dev(d_virt_kprev, s_red, Dk, tid, tg_size);
        }

        if (gp.has_h_origin != 0u) {
            for (uint c = tid; c < Dw; c += tg_size) d_virt_horig[c] = st_h_origin[c];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            float orig_n2 = msl_sanitize_state_unit_vec_dev(d_virt_horig, s_red, Dw, tid, tg_size);
            if (orig_n2 < SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32) {
                for (uint c = tid; c < Dw; c += tg_size) d_virt_horig[c] = hw_raw_row[c];
            }
        } else {
            for (uint c = tid; c < Dw; c += tg_size) d_virt_horig[c] = hw_raw_row[c];
        }

        if (gp.has_h_prev != 0u) {
            for (uint c = tid; c < Dw; c += tg_size) d_virt_hprev[c] = st_h_prev[c];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            (void)msl_sanitize_state_unit_vec_dev(d_virt_hprev, s_red, Dw, tid, tg_size);
        } else {
            for (uint c = tid; c < Dw; c += tg_size) d_virt_hprev[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
        device float* vhw_raw_dst = d_vhw_raw + (ulong(row) * ulong(gp.H_st) + ulong(gp.step_idx)) * ulong(Dw);
        for (uint c = tid; c < Dw; c += tg_size) vhw_raw_dst[c] = hw_raw_row[c];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* Mandatory GoldenSlice P_perp_lang = I - U_lang^T U_lang on hw_flow */
    if (gp.has_golden_u != 0u) {
        msl_goldenslice_project_generic<true>(hw_flow_row, hw_flow_row, golden_u_lang, s_proj8, s_red, Dw, tid, tg_size);
    }

    /* Pack x_qkv = [hf_flow | hw_flow] for existing BUS_QKV_E8 GEMM */
    device float* x_qkv_row = d_x_qkv + ulong(row) * ulong(Df + Dw);
    for (uint c = tid; c < Df; c += tg_size) x_qkv_row[c]      = hf_flow_row[c];
    for (uint c = tid; c < Dw; c += tg_size) x_qkv_row[Df + c] = hw_flow_row[c];

    /* Optional Tri-Compass input [P_perp_lang(hw), unit(hw - h_origin), unit(hw - virt_h_prev)] */
    if (gp.lean_mode == 0u && gp.has_tri_compass != 0u) {
        msl_tricompass_build_dev(
            hw_flow_row, d_virt_horig, d_virt_hprev + ulong(row) * ulong(Dw),
            golden_u_lang, d_tri_in + ulong(row) * ulong(3u * Dw),
            s_proj8, s_red, Dw, tid, tg_size
        );
    }
}

/* Stage 3: True d_key Read-Only SCache Evaluation (Behrens-Scharf + 1-Hop k_prev +
 *          w_fast + Rank-1 Virtual WY Overlay + SlidingRing + BiorthogonalDualWheel +
 *          Tri-Compass + USCARv2 + Zero-Preserving Sat + Optional ProperTime + Cycle-0 Cond Pack) */
kernel void k_gj_scache_ro_dkey(
    constant ScarMslGhostJumpParams& gp        [[buffer(0)]],
    device const float* y_qkv                  [[buffer(1)]],  /* [n_rows, out_qkv] */
    device const float* behrens_scharf         [[buffer(2)]],  /* [16, dk] */
    device const float* head_scalars           [[buffer(3)]],  /* [16] */
    device const float* tri_out                [[buffer(4)]],  /* [n_rows, db] */
    device const float* uscar_y                [[buffer(5)]],  /* [n_rows, db] */
    device const float* st_w_fast              [[buffer(6)]],  /* [G, d_sub, dk] READ-ONLY */
    device const float* st_ring_keys           [[buffer(7)]],  /* [ring_len, dk] READ-ONLY */
    device const float* st_ring_vals           [[buffer(8)]],  /* [ring_len, db] READ-ONLY */
    device const uchar* st_ring_valid          [[buffer(9)]],  /* [ring_len] READ-ONLY */
    device const float* st_biorth_keys         [[buffer(10)]], /* [biorth_slots, dk] READ-ONLY */
    device const float* st_biorth_dual_keys    [[buffer(11)]], /* [biorth_slots, dk] READ-ONLY */
    device const float* st_biorth_vals         [[buffer(12)]], /* [biorth_slots, db] READ-ONLY */
    device const uchar* st_biorth_valid        [[buffer(13)]], /* [biorth_slots] READ-ONLY */
    device const float* st_proper_time         [[buffer(14)]], /* [1] READ-ONLY */
    device float*       d_virt_kprev           [[buffer(15)]], /* [K_br, dk] */
    device uint*        d_virt_has_kp          [[buffer(16)]], /* [K_br] */
    device float*       d_virt_dk              [[buffer(17)]], /* [K_br, H_st + 1, dk] */
    device float*       d_virt_du              [[buffer(18)]], /* [K_br, H_st + 1, db] */
    device float*       d_virt_gm              [[buffer(19)]], /* [K_br, H_st + 1, G] */
    device float*       d_q_tmp                [[buffer(20)]], /* [n_rows, dk] */
    device float*       d_k_tmp                [[buffer(21)]], /* [n_rows, dk] */
    device float*       d_v_tmp                [[buffer(22)]], /* [n_rows, db] */
    device float*       d_hf_flow              [[buffer(23)]], /* [n_rows, df] */
    device const float* d_hw_flow              [[buffer(24)]], /* [n_rows, dw] */
    device float*       d_bus_p                [[buffer(25)]], /* [n_rows, db] */
    device float*       d_cond_out             [[buffer(26)]], /* [n_rows, in_ff_padded] */
    uint row                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_width                            [[threads_per_simdgroup]],
    uint num_simds                             [[simdgroups_per_threadgroup]]
) {
    if (row >= gp.n_rows) return;
    uint Df = gp.df;
    uint Dw = gp.dw;
    uint Db = gp.db;
    uint Dk = gp.dk;
    uint G  = max(gp.num_subspaces, 1u);
    uint d_sub = Db / G;
    uint rl = gp.ring_len;
    uint bslots = gp.biorth_slots;
    uint H1 = gp.H_st + 1u;
    uint n_delta = (gp.step_idx == 0xFFFFFFFFu) ? 0u : (gp.step_idx + 1u);
    uint nd_use  = min(n_delta, SCAR_GHOST_MAX_VIRT_DELTAS);

    /* ~4.7 KiB SRAM total (works for df/dw/db/dk up to 4096+ and unbounded ring_len/biorth_slots!) */
    threadgroup float s_red[32];
    threadgroup float s_proj8[SCAR_BEHRENS_TOTAL_ROWS];
    threadgroup float s_dk_dot_k[SCAR_GHOST_MAX_VIRT_DELTAS];
    threadgroup float s_dk_dot_q[SCAR_GHOST_MAX_VIRT_DELTAS];
    threadgroup float s_decay_j[SCAR_GHOST_MAX_VIRT_DELTAS];
    threadgroup float s_decay_w0;
    threadgroup float s_scratch[1024];

    device const float* yrow      = y_qkv + ulong(row) * ulong(gp.out_qkv);
    device float*       q_row     = d_q_tmp + ulong(row) * ulong(Dk);
    device float*       k_row     = d_k_tmp + ulong(row) * ulong(Dk);
    device float*       v_row     = d_v_tmp + ulong(row) * ulong(Db);
    device float*       kprev_row = d_virt_kprev + ulong(row) * ulong(Dk);
    device float*       virt_dk_b = d_virt_dk + ulong(row) * ulong(H1) * ulong(Dk);
    device float*       virt_du_b = d_virt_du + ulong(row) * ulong(H1) * ulong(Db);
    device float*       virt_gm_b = d_virt_gm + ulong(row) * ulong(H1) * ulong(G);
    device float*       out_dk    = virt_dk_b + ulong(n_delta) * ulong(Dk);
    device float*       out_du    = virt_du_b + ulong(n_delta) * ulong(Db);
    device float*       out_gm    = virt_gm_b + ulong(n_delta) * ulong(G);
    device float*       bus_row   = d_bus_p   + ulong(row) * ulong(Db);

    /* 1. Normalize Q, K in true d_key space + optional Behrens-Scharf oblique cleaning */
    for (uint c = tid; c < Dk; c += tg_size) {
        q_row[c] = yrow[c];
        k_row[c] = yrow[Dk + c];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    msl_unit_row_2e_dev(q_row, s_red, Dk, tid, tg_size);
    msl_unit_row_2e_dev(k_row, s_red, Dk, tid, tg_size);

    if (gp.lean_mode == 0u && gp.has_behrens_scharf != 0u) {
        msl_behrens_scharf_clean_qk_generic<true>(
            q_row, k_row, behrens_scharf, s_proj8, s_red, Dk, tid, tg_size
        );
    }

    /* 2. Canonical 1-hop causal key binding -> out_dk */
    const uint has_kp = d_virt_has_kp[row];
    if (has_kp != 0u) {
        for (uint c = tid; c < Dk; c += tg_size) {
            out_dk[c] = SCAR_KEY_1HOP_CUR_W_F32 * k_row[c] +
                        SCAR_KEY_1HOP_PREV_W_F32 * kprev_row[msl_rolled64_src(c, SCAR_KEY_1HOP_ROLL_SHIFT)];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(out_dk, s_red, Dk, tid, tg_size);
    } else {
        for (uint c = tid; c < Dk; c += tg_size) out_dk[c] = k_row[c];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (tid == 0u && has_kp == 0u) d_virt_has_kp[row] = 1u;
    for (uint c = tid; c < Dk; c += tg_size) kprev_row[c] = k_row[c];

    /* 3. Zero-preserving saturation on V + optional Block-64 Planar SO(2) ProperTime on hf_flow */
    for (uint d = tid; d < Db; d += tg_size) v_row[d] = yrow[2u * Dk + d];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    msl_zero_preserving_sat_dev(v_row, s_red, Db, tid, tg_size);

    if (gp.enable_proper_time_phase != 0u) {
        float pt0    = scar_core_clamp_proper_time_f32(st_proper_time[0]);
        float prop_t = scar_core_clamp_proper_time_f32(pt0 + float(n_delta + 1u) * SCAR_GHOST_VIRT_SURPRISE_F32);
        msl_proper_time_so2_rotate_block64_dev(d_hf_flow + ulong(row) * ulong(Df), Df, prop_t, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 4. Read-only W_fast + Virtual Rank-n_delta WY Overlay in true d_key space (or per-head 64x64 in MH mode!) */
    const int is_mh = (gp.enable_scache_mh != 0u) ? 1 : 0;
    const uint w_kdim = scar_core_wy_head_key_dim(Dk, is_mh);
    threadgroup float s_q_head[SCAR_MH_HEAD_DIM];
    if (is_mh != 0) {
        /* Per-head unit_2e on out_dk (used exclusively by WY + virt_dk; keeps global q_row intact for Ring/Biorth!) */
        for (uint h = simd_id; h < G; h += num_simds) {
            uint k_off = h * SCAR_MH_HEAD_DIM;
            uint c0 = simd_lane;
            uint c1 = simd_lane + 32u;
            float k0 = out_dk[k_off + c0], k1 = out_dk[k_off + c1];
            msl_unit64_simd_pair(k0, k1);
            out_dk[k_off + c0] = k0;
            out_dk[k_off + c1] = k1;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    float k_dot_q = 0.0f;
    if (is_mh == 0) {
        for (uint j = 0u; j < nd_use; ++j) {
            device const float* dkj = virt_dk_b + ulong(j) * ulong(Dk);
            float lk = 0.0f, lq = 0.0f;
            for (uint c = tid; c < Dk; c += tg_size) {
                float dj = dkj[c];
                lk += dj * out_dk[c];
                lq += dj * q_row[c];
            }
            float rk = msl_tg_reduce_sum(lk, s_red, tid, tg_size);
            float rq = msl_tg_reduce_sum(lq, s_red, tid, tg_size);
            if (tid == 0u) {
                s_dk_dot_k[j] = msl_sanitize_f32(rk);
                s_dk_dot_q[j] = msl_sanitize_f32(rq);
            }
        }
        float kq_loc = 0.0f;
        for (uint c = tid; c < Dk; c += tg_size) kq_loc += out_dk[c] * q_row[c];
        k_dot_q = msl_sanitize_f32(msl_tg_reduce_sum(kq_loc, s_red, tid, tg_size));
    }

    float tier_w0 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_WY]);
    float tier_w1 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_RING]);
    float tier_w2 = msl_sanitize_f32(head_scalars[SCAR_HS_TIER_BIORTH]);
    device const float* b_raw = yrow + 2u * Dk + Db;

    for (uint g = 0u; g < G; ++g) {
        uint k_off = scar_core_wy_head_key_off(g, is_mh);
        float bet = scar_core_wy_beta_f32(SCAR_GHOST_VIRT_SURPRISE_F32, b_raw[g]);
        float gm  = scar_core_wy_gamma_ex_f32(bet, g, G, is_mh);
        if (is_mh != 0) {
            if (simd_id == 0u) {
                uint c0 = simd_lane;
                uint c1 = simd_lane + 32u;
                float q0 = msl_sanitize_f32(q_row[k_off + c0]);
                float q1 = msl_sanitize_f32(q_row[k_off + c1]);
                msl_unit64_simd_pair(q0, q1);
                s_q_head[c0] = q0;
                s_q_head[c1] = q1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < nd_use; ++j) {
                device const float* dkj_g = virt_dk_b + ulong(j) * ulong(Dk) + ulong(k_off);
                float lk = 0.0f, lq = 0.0f;
                for (uint c = tid; c < SCAR_MH_HEAD_DIM; c += tg_size) {
                    float dj = dkj_g[c];
                    lk += dj * out_dk[k_off + c];
                    lq += dj * s_q_head[c];
                }
                float rk = msl_tg_reduce_sum(lk, s_red, tid, tg_size);
                float rq = msl_tg_reduce_sum(lq, s_red, tid, tg_size);
                if (tid == 0u) {
                    s_dk_dot_k[j] = msl_sanitize_f32(rk);
                    s_dk_dot_q[j] = msl_sanitize_f32(rq);
                }
            }
            float kq_loc = 0.0f;
            for (uint c = tid; c < SCAR_MH_HEAD_DIM; c += tg_size) kq_loc += out_dk[k_off + c] * s_q_head[c];
            k_dot_q = msl_sanitize_f32(msl_tg_reduce_sum(kq_loc, s_red, tid, tg_size));
        }
        if (tid == 0u) {
            out_gm[g] = gm;
            float cum_w0 = 1.0f;
            for (int j = int(nd_use) - 1; j >= 0; --j) {
                s_decay_j[j] = cum_w0;
                float gm_j = msl_sanitize_f32(virt_gm_b[ulong(j) * ulong(G) + ulong(g)]);
                if (gm_j <= 0.0f) gm_j = 1.0f;
                cum_w0 *= gm_j;
            }
            s_decay_w0 = cum_w0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay_w0 = s_decay_w0;
        device const float* w_g = st_w_fast + ulong(g) * ulong(d_sub) * ulong(w_kdim);
        /* Coalesced SIMD-per-row single-pass fused (wk, wq) dot over w_fast with exact 2^E extreme fallback */
        for (uint s = simd_id; s < d_sub; s += num_simds) {
            uint d_ch = scar_core_wy_bus_channel_ex(Db, G, d_sub, g, s, is_mh);
            device const float* w_row = w_g + ulong(s) * ulong(w_kdim);
            float wk_lane = 0.0f;
            float wq_lane = 0.0f;
            float wv_amax_lane = 0.0f;
            uint  bad_lane = 0u;
            for (uint c = simd_lane; c < w_kdim; c += simd_width) {
                float raw_wv = w_row[c];
                if (!scar_core_isfinite_f32(raw_wv)) bad_lane = 1u;
                float wv = msl_sanitize_f32(raw_wv);
                float av = msl_abs_f32(wv);
                if (av > wv_amax_lane) wv_amax_lane = av;
                wk_lane += wv * out_dk[k_off + c];
                wq_lane += wv * ((is_mh != 0) ? s_q_head[c] : q_row[c]);
            }
            float wv_amax = simd_max(wv_amax_lane);
            uint  any_bad = simd_max(bad_lane);
            float wk_sum  = simd_sum(msl_sanitize_f32(wk_lane));
            float wq_sum  = simd_sum(msl_sanitize_f32(wq_lane));
            if (simd_lane == 0u) {
                if (any_bad != 0u || wv_amax > SCAR_SAT_FP32_AMAX_FALLBACK_F32 ||
                    !scar_core_isfinite_f32(wk_sum) || !scar_core_isfinite_f32(wq_sum)) {
                    wk_sum = msl_safe_state_dot_serial(out_dk + k_off, w_row, w_kdim);
                    wq_sum = (is_mh != 0)
                        ? msl_safe_state_dot_serial(s_q_head, w_row, w_kdim)
                        : msl_safe_state_dot_serial(q_row, w_row, w_kdim);
                }
                float wk = msl_sanitize_f32(decay_w0 * msl_sanitize_f32(wk_sum));
                float wq = msl_sanitize_f32(decay_w0 * msl_sanitize_f32(wq_sum));
                for (uint j = 0u; j < nd_use; ++j) {
                    float du_j = msl_sanitize_f32(s_decay_j[j] * msl_sanitize_f32(virt_du_b[ulong(j) * ulong(Db) + ulong(d_ch)]));
                    wk = msl_sanitize_f32(wk + msl_sanitize_f32(du_j * s_dk_dot_k[j]));
                    wq = msl_sanitize_f32(wq + msl_sanitize_f32(du_j * s_dk_dot_q[j]));
                }
                float u_s  = msl_sanitize_f32(bet * msl_sanitize_f32(v_row[d_ch] - msl_sanitize_f32(gm * wk)));
                out_du[d_ch] = u_s;
                float wy_y = msl_sanitize_f32(msl_sanitize_f32(gm * wq) + msl_sanitize_f32(u_s * k_dot_q));
                bus_row[d_ch] = msl_sanitize_f32(tier_w0 * wy_y);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 5 & 6. Read-Only SlidingRing + Cached BiorthogonalDualWheel in d_key space (unbounded rl/bslots) */
    msl_scache_ring_biorth_readout_generic<1024u, true>(
        q_row, rl, st_ring_keys, st_ring_vals, st_ring_valid,
        bslots, st_biorth_keys, st_biorth_dual_keys, st_biorth_vals, st_biorth_valid,
        Dk, Db, tier_w1, tier_w2, bus_row, s_scratch, s_red, tid, tg_size
    );

    /* 7. Combine Tri-Compass + USCARv2 + Zero-Preserving Saturation */
    if (gp.lean_mode == 0u && gp.has_tri_compass != 0u) {
        device const float* t_row = tri_out + ulong(row) * ulong(Db);
        for (uint d = tid; d < Db; d += tg_size) {
            bus_row[d] = msl_sanitize_f32(bus_row[d] + SCAR_TRICOMPASS_BUS_MIX_F32 * msl_sanitize_f32(t_row[d]));
        }
    }
    if (gp.has_uscar != 0u) {
        device const float* u_row = uscar_y + ulong(row) * ulong(Db);
        for (uint d = tid; d < Db; d += tg_size) {
            bus_row[d] = msl_sanitize_f32(bus_row[d] + msl_sanitize_f32(u_row[d]));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    msl_zero_preserving_sat_dev(bus_row, s_red, Db, tid, tg_size);

    /* 8. Prepare Cycle-0 FLOW_F conditioning vector [hw_flow | bus_p | tau4(stride) | 0] if num_cycles > 0 */
    if (gp.num_cycles > 0u && gp.in_ff_padded > 0u) {
        msl_pack_flow_cond_dev(
            d_cond_out + ulong(row) * ulong(gp.in_ff_padded),
            d_hw_flow + ulong(row) * ulong(Dw), Dw,
            bus_row, Db, 1u, SCAR_CAYLEY_CYCLE_TAU_STRIDE, gp.in_ff_padded, tid, tg_size
        );
    }
}

/* Stage 4: Batched Cycle-0 Symplectic Cayley-Woodbury Step (rb <= SCAR_GHOST_FLOW_RANK_CAP, D <= 4096, DRY msl_schur_solve_tile)
 *          + optional packing of next conditioning vector [h_state | bus_p | tau4(stride) | 0] */
kernel void k_gj_cayley_step(
    constant ScarMslGjCayleyParams& cp         [[buffer(0)]],
    device float*       h_state                [[buffer(1)]], /* [n_rows, D] in/out */
    device const float* u_gen                  [[buffer(2)]], /* [n_rows, rb * D] */
    device const float* v_gen                  [[buffer(3)]], /* [n_rows, rb * D] */
    device const float* bus_p                  [[buffer(4)]], /* [n_rows, d_bus] */
    device float*       cond_out               [[buffer(5)]], /* [n_rows, next_cond_padded] */
    uint row                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (row >= cp.n_rows) return;
    uint D  = cp.D;
    uint rb = min(cp.rb, SCAR_GHOST_FLOW_RANK_CAP);

    /* Wave 7A-2: ~2.1 KiB SRAM total (exact KTile = SCAR_GHOST_FLOW_RANK_CAP = 8, zero OOB!) */
    constexpr uint kGjTile = SCAR_GHOST_FLOW_RANK_CAP;
    constexpr uint kGjTri  = (kGjTile * (kGjTile + 1u)) >> 1u;
    constexpr uint kGjLuSz = (2u * kGjTile) * (2u * kGjTile + 1u);
    static_assert(3u * kGjTile * kGjTile + 3u * kGjTile <= kGjLuSz,
                  "Ghost-Jump Cayley Schur scratch must fit inside s_lu_gj");
    threadgroup float s_red[32];
    threadgroup float s_vtu[kGjTile * kGjTile];
    threadgroup float s_vtv[kGjTri];
    threadgroup float s_utu[kGjTri];
    threadgroup float s_b1[kGjTile];
    threadgroup float s_b2[kGjTile];
    threadgroup float s_z1[kGjTile];
    threadgroup float s_z2[kGjTile];
    threadgroup float s_u_s1[kGjTile], s_u_s2[kGjTile], s_u_scale[kGjTile];
    threadgroup float s_v_s1[kGjTile], s_v_s2[kGjTile], s_v_scale[kGjTile];
    threadgroup float s_lu_gj[kGjLuSz];

    device float* h_row = h_state + ulong(row) * ulong(D);

    if (cp.do_cayley != 0u && rb > 0u && cp.dt != 0.0f && scar_core_isfinite_f32(cp.dt)) {
        device const float* u_row = u_gen + ulong(row) * ulong(rb) * ulong(D);
        device const float* v_row = v_gen + ulong(row) * ulong(rb) * ulong(D);

        /* 1. Exact 2^E unit-row normalization scales for U[0..rb-1] and V[0..rb-1] */
        msl_compute_uv_2e_scales_tg(
            u_row, v_row, rb, D, s_red,
            s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, tid, tg_size
        );

        /* 2. Build r x r Gram blocks (rb <= 8 => rb*rb <= 64, packed symmetric s_vtv/s_utu) + RHS b1, b2 */
        for (uint ij = tid; ij < rb * rb; ij += tg_size) {
            uint i = ij / rb;
            uint j = ij % rb;
            float vi_s1 = s_v_s1[i], vi_s2 = s_v_s2[i], vi_sc = s_v_scale[i];
            float uj_s1 = s_u_s1[j], uj_s2 = s_u_s2[j], uj_sc = s_u_scale[j];
            device const float* vi_p = v_row + ulong(i) * ulong(D);
            device const float* uj_p = u_row + ulong(j) * ulong(D);
            float vtu = 0.0f;
            if (j <= i) {
                float ui_s1 = s_u_s1[i], ui_s2 = s_u_s2[i], ui_sc = s_u_scale[i];
                float vj_s1 = s_v_s1[j], vj_s2 = s_v_s2[j], vj_sc = s_v_scale[j];
                device const float* ui_p = u_row + ulong(i) * ulong(D);
                device const float* vj_p = v_row + ulong(j) * ulong(D);
                float vtv = 0.0f, utu = 0.0f;
                for (uint c = 0u; c < D; ++c) {
                    float ui = ((msl_sanitize_f32(ui_p[c]) * ui_s1) * ui_s2) * ui_sc;
                    float vi = ((msl_sanitize_f32(vi_p[c]) * vi_s1) * vi_s2) * vi_sc;
                    float uj = ((msl_sanitize_f32(uj_p[c]) * uj_s1) * uj_s2) * uj_sc;
                    float vj = ((msl_sanitize_f32(vj_p[c]) * vj_s1) * vj_s2) * vj_sc;
                    vtu += vi * uj;
                    vtv += vi * vj;
                    utu += ui * uj;
                }
                uint tri = scar_core_tri_sym_idx(i, j);
                s_vtu[i * kGjTile + j] = vtu;
                s_vtv[tri] = vtv;
                s_utu[tri] = utu;
            } else {
                for (uint c = 0u; c < D; ++c) {
                    float vi = ((msl_sanitize_f32(vi_p[c]) * vi_s1) * vi_s2) * vi_sc;
                    float uj = ((msl_sanitize_f32(uj_p[c]) * uj_s1) * uj_s2) * uj_sc;
                    vtu += vi * uj;
                }
                s_vtu[i * kGjTile + j] = vtu;
            }
        }
        for (uint i = tid; i < rb; i += tg_size) {
            float vx = 0.0f, ux = 0.0f;
            float ui_s1 = s_u_s1[i], ui_s2 = s_u_s2[i], ui_sc = s_u_scale[i];
            float vi_s1 = s_v_s1[i], vi_s2 = s_v_s2[i], vi_sc = s_v_scale[i];
            device const float* ui_p = u_row + ulong(i) * ulong(D);
            device const float* vi_p = v_row + ulong(i) * ulong(D);
            for (uint c = 0u; c < D; ++c) {
                float xc = msl_sanitize_f32(h_row[c]);
                float ui = ((msl_sanitize_f32(ui_p[c]) * ui_s1) * ui_s2) * ui_sc;
                float vi = ((msl_sanitize_f32(vi_p[c]) * vi_s1) * vi_s2) * vi_sc;
                ux += ui * xc;
                vx += vi * xc;
            }
            s_b1[i] = vx;
            s_b2[i] = ux;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            msl_schur_solve_tile<kGjTile>(s_vtu, s_vtv, s_utu, s_b1, s_b2, rb, 0.5f * cp.dt, s_z1, s_z2, s_lu_gj);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < D; c += tg_size) {
            float pz = 0.0f;
            for (uint i = 0u; i < rb; ++i) {
                float ui = ((msl_sanitize_f32(u_row[ulong(i) * ulong(D) + ulong(c)]) * s_u_s1[i]) * s_u_s2[i]) * s_u_scale[i];
                float vi = ((msl_sanitize_f32(v_row[ulong(i) * ulong(D) + ulong(c)]) * s_v_s1[i]) * s_v_s2[i]) * s_v_scale[i];
                pz += ui * s_z1[i] - vi * s_z2[i];
            }
            h_row[c] = msl_sanitize_f32(msl_sanitize_f32(h_row[c]) - cp.dt * pz);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (cp.pack_next_cond != 0u && cp.next_cond_padded > 0u) {
        msl_pack_flow_cond_dev(
            cond_out + ulong(row) * ulong(cp.next_cond_padded),
            h_row, D,
            bus_p + ulong(row) * ulong(cp.d_bus), cp.d_bus,
            1u, SCAR_CAYLEY_CYCLE_TAU_STRIDE, cp.next_cond_padded, tid, tg_size
        );
    }
}

/* Stage 5: SphericalCapSimplexHead + cap_gain (m_8) + Tsallis-1.5 + Value Alignment +
 *          Repulsive Cosine Anti-Loop + Root Top-K Deduplicated Seed OR Next Speculative Byte */
kernel void k_gj_readout_step(
    constant ScarMslGhostJumpParams& gp        [[buffer(0)]],
    device const float* d_hf_raw               [[buffer(1)]],  /* [n_rows, df] */
    device float*       d_hf_flow              [[buffer(2)]],  /* [n_rows, df] overwritten in-place as hf_byte */
    device const float* d_hw_flow              [[buffer(3)]],  /* [n_rows, dw] */
    device const float* d_bus_p                [[buffer(4)]],  /* [n_rows, db] */
    device const float* out_form_anchors       [[buffer(5)]],  /* [V, df] */
    device const float* out_world_anchors      [[buffer(6)]],  /* [V, dw] */
    device const float* out_bus_anchors        [[buffer(7)]],  /* [V, db] */
    device const float* head_scalars           [[buffer(8)]],  /* [16] */
    device const float* value_pole             [[buffer(9)]],  /* [dw] */
    device const float* byte_world_poles       [[buffer(10)]], /* [V, dw] */
    device const float* st_h_prev              [[buffer(11)]], /* [dw] READ-ONLY */
    device const float* st_biorth_world_anc    [[buffer(12)]], /* [biorth_slots, dw] READ-ONLY */
    device const uchar* st_biorth_valid        [[buffer(13)]], /* [biorth_slots] READ-ONLY */
    device const float* d_root_hw_raw          [[buffer(14)]], /* [dw] */
    device float*       d_vhw_flow             [[buffer(15)]], /* [K_br, H_st, dw] */
    device const float* d_vhw_raw              [[buffer(16)]], /* [K_br, H_st, dw] */
    device float*       d_logits               [[buffer(17)]], /* [K_br, V] */
    device float*       d_probs                [[buffer(18)]], /* [K_br, V] */
    device float*       d_root_logits          [[buffer(19)]], /* [V] */
    device float*       d_root_probs           [[buffer(20)]], /* [V] */
    device const uchar* d_ctx                  [[buffer(21)]], /* [K_br, 64] */
    device const uint*  d_clen                 [[buffer(22)]], /* [K_br] */
    device uint*        d_cur_byte             [[buffer(23)]], /* [K_br] */
    device float*       d_cum_score            [[buffer(24)]], /* [K_br] */
    device uchar*       d_seed_bytes           [[buffer(25)]], /* [K_br] */
    device uchar*       d_bbytes               [[buffer(26)]], /* [K_br, H_st] */
    device float*       d_bscores              [[buffer(27)]], /* [K_br] */
    uint row                                   [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (row >= gp.n_rows) return;
    uint V  = gp.V;
    uint Df = gp.df;
    uint Dw = gp.dw;
    uint Db = gp.db;
    bool is_root = (gp.step_idx == 0xFFFFFFFFu);

    threadgroup float s_red[32];
    threadgroup uint  s_idx[32];
    threadgroup uchar s_used_b[256];
    threadgroup float s_trans_conf;
    threadgroup uint  s_clen;

    device const float* hf_raw_row  = d_hf_raw  + ulong(row) * ulong(Df);
    device float*       hf_byte_row = d_hf_flow + ulong(row) * ulong(Df);
    device const float* hw_flow_row = d_hw_flow + ulong(row) * ulong(Dw);
    device const float* bus_row     = d_bus_p   + ulong(row) * ulong(Db);
    device float*       l_row       = d_logits  + ulong(row) * ulong(V);
    device float*       p_row       = d_probs   + ulong(row) * ulong(V);

    /* Read previous step's transition confidence BEFORE overwriting d_logits/d_probs */
    if (!is_root) {
        if (tid == 0u) {
            uint cb    = d_cur_byte[row] & 0xFFu;
            uint tok_v = cb % V;
            device const float* prev_l = (gp.step_idx == 0u) ? d_root_logits : l_row;
            device const float* prev_p = (gp.step_idx == 0u) ? d_root_probs  : p_row;
            s_trans_conf = scar_core_ghost_trans_conf_f32(prev_p[tok_v], prev_l[tok_v], head_scalars[SCAR_HS_HEAD_TEMP]);
            d_bbytes[ulong(row) * ulong(gp.H_st) + ulong(gp.step_idx)] = uchar(cb);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 1. hf_byte = unit_2e(hf_flow + SCAR_HEAD_HF_RAW_SKIP_W_F32 * hf_raw) */
    for (uint c = tid; c < Df; c += tg_size) {
        hf_byte_row[c] = msl_sanitize_f32(msl_sanitize_f32(hf_byte_row[c]) + SCAR_HEAD_HF_RAW_SKIP_W_F32 * msl_sanitize_f32(hf_raw_row[c]));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    msl_unit_row_2e_dev(hf_byte_row, s_red, Df, tid, tg_size);

    /* 2. SphericalCapSimplexHead logits (Wave 4: coalesced SIMD-group dot across Df/Dw/Db!) */
    float mix_w0 = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_FORM]);
    float mix_w1 = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_WORLD]);
    float mix_w2 = msl_sanitize_f32(head_scalars[SCAR_HS_MIX_BUS]);
    float h_temp = msl_sanitize_f32(head_scalars[SCAR_HS_HEAD_TEMP]);
    (void)msl_simplex_head_mix_logits_generic<false>(
        hf_byte_row, hw_flow_row, bus_row,
        out_form_anchors, out_world_anchors, out_bus_anchors, l_row,
        mix_w0, mix_w1, mix_w2, V, Df, Dw, Db,
        tid & 31u, tid >> 5u, msl_num_simdgroups(tg_size)
    );
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float zmax = msl_apply_cap_gain_and_zmax_dev(
        l_row, s_red, s_idx, h_temp, head_scalars[SCAR_HS_CAP_GAIN], V, tid, tg_size
    );
    msl_tsallis15_dev(l_row, p_row, s_red, zmax, V, tid, tg_size);

    if (is_root) {
        for (uint v = tid; v < V; v += tg_size) {
            d_root_logits[v] = l_row[v];
            d_root_probs[v]  = p_row[v];
        }
        for (uint i = tid; i < 256u; i += tg_size) s_used_b[i] = 0u;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* Select top-K distinct non-vacuum candidate starter bytes (Law 9: deduplicated on mapped uint8) */
        if (tid == 0u) {
            uint v_lo = (V > 1u) ? 1u : 0u;
            for (uint b_idx = 0u; b_idx < gp.K_br; ++b_idx) {
                uint best_v = ((b_idx + 1u) < V) ? (b_idx + 1u) : v_lo;
                float best_sc = -SCAR_FLT_MAX_F32;
                bool found_unused = false;
                for (uint v = v_lo; v < V; ++v) {
                    uchar cand_b = msl_vocab_token_to_nonvac_byte(v);
                    if (s_used_b[cand_b] != 0u) continue;
                    float lv = msl_sanitize_f32(l_row[v]);
                    if (!found_unused || lv > best_sc) {
                        best_sc = lv;
                        best_v  = v;
                        found_unused = true;
                    }
                }
                uchar chosen_b = msl_vocab_token_to_nonvac_byte(best_v);
                s_used_b[chosen_b] = 1u;
                d_seed_bytes[b_idx] = chosen_b;
            }
            if (gp.K_br >= 2u && gp.rep_tail_byte != 0u) {
                uchar rep_b = uchar(gp.rep_tail_byte & 0xFFu);
                if (rep_b != 0u && s_used_b[rep_b] == 0u) {
                    d_seed_bytes[gp.K_br - 1u] = rep_b;
                }
            }
        }
        return;
    }

    /* Branch step s = gp.step_idx: save hw_flow, compute value align + repulsive cosine anti-loop */
    uint s = gp.step_idx;
    device float*       vhw_flow_br  = d_vhw_flow + ulong(row) * ulong(gp.H_st) * ulong(Dw);
    device const float* vhw_raw_br   = d_vhw_raw  + ulong(row) * ulong(gp.H_st) * ulong(Dw);
    device float*       dst_hw_flow  = vhw_flow_br + ulong(s) * ulong(Dw);
    device const float* cur_hw_raw   = vhw_raw_br  + ulong(s) * ulong(Dw);
    for (uint c = tid; c < Dw; c += tg_size) dst_hw_flow[c] = hw_flow_row[c];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float max_loop_cos = -1.0f;
    if (gp.has_h_prev != 0u) {
        float hp_amax_loc = 0.0f;
        float hp_n2_loc   = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            float v  = msl_sanitize_f32(st_h_prev[c]);
            float av = msl_abs_f32(v);
            if (av > hp_amax_loc) hp_amax_loc = av;
            if (av < SCAR_SAT_FP32_AMAX_FALLBACK_F32) hp_n2_loc += v * v;
        }
        float hp_amax = msl_tg_reduce_max(hp_amax_loc, s_red, tid, tg_size);
        float hp_n2   = msl_tg_reduce_sum(hp_n2_loc,   s_red, tid, tg_size);
        if (hp_amax >= SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32 || hp_n2 > SCAR_GHOST_HPREV_N2_MIN_F32) {
            float cs = msl_safe_state_cos_dev(hw_flow_row, st_h_prev, s_red, Dw, tid, tg_size);
            if (cs > max_loop_cos) max_loop_cos = cs;
        }
    }
    if (gp.biorth_slots > 0u) {
        for (uint bs = 0u; bs < gp.biorth_slots; ++bs) {
            if (st_biorth_valid[bs] == 0u) continue;
            float cs = msl_safe_state_cos_dev(hw_flow_row, st_biorth_world_anc + ulong(bs) * ulong(Dw), s_red, Dw, tid, tg_size);
            if (cs > max_loop_cos) max_loop_cos = cs;
        }
    }
    {
        float loc_pr = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) loc_pr += cur_hw_raw[c] * d_root_hw_raw[c];
        float cs_pr = msl_sanitize_f32(msl_tg_reduce_sum(loc_pr, s_red, tid, tg_size));
        if (cs_pr > max_loop_cos) max_loop_cos = cs_pr;
    }
    for (uint ps = 0u; ps < s; ++ps) {
        device const float* prev_flow = vhw_flow_br + ulong(ps) * ulong(Dw);
        device const float* prev_raw  = vhw_raw_br  + ulong(ps) * ulong(Dw);
        float l1 = 0.0f, l2 = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            l1 += hw_flow_row[c] * prev_flow[c];
            l2 += cur_hw_raw[c]  * prev_raw[c];
        }
        float cs1 = msl_sanitize_f32(msl_tg_reduce_sum(l1, s_red, tid, tg_size));
        float cs2 = msl_sanitize_f32(msl_tg_reduce_sum(l2, s_red, tid, tg_size));
        if (cs1 > max_loop_cos) max_loop_cos = cs1;
        if (cs2 > max_loop_cos) max_loop_cos = cs2;
    }

    float val_align = 0.0f;
    if (gp.lean_mode == 0u && gp.has_value_pole != 0u) {
        float lva = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) lva += hw_flow_row[c] * msl_sanitize_f32(value_pole[c]);
        val_align = msl_sanitize_f32(SCAR_GHOST_VAL_POLE_W_F32 * msl_sanitize_f32(msl_tg_reduce_sum(lva, s_red, tid, tg_size)));
    }

    float pen_w = scar_core_ghost_clamp_penalty_f32(gp.anti_loop_penalty);
    float loop_rep = (pen_w > 0.0f)
        ? msl_sanitize_f32(pen_w * msl_c1_cap_resonance(max_loop_cos, SCAR_GHOST_LOOP_KAPPA_F32))
        : 0.0f;

    if (tid == 0u) {
        float new_cum = msl_sanitize_f32(d_cum_score[row] + msl_sanitize_f32(s_trans_conf + val_align - loop_rep));
        d_cum_score[row] = new_cum;
        if (s + 1u == gp.H_st) {
            d_bscores[row] = msl_sanitize_f32(new_cum / float(max(gp.H_st, 1u)));
        }
        s_clen = min(d_clen[row], SCAR_RECENT_BYTES_CAP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Select next speculative non-vacuum byte via penalized Tsallis-1.5 + Noble-8 QMC 128-bit (zero argmax) */
    if (s + 1u < gp.H_st) {
        uint v_lo = (V > 1u) ? 1u : 0u;
        float eff_temp_pen = scar_core_ghost_temp_denom_f32(head_scalars[SCAR_HS_HEAD_TEMP]);
        uint cl = s_clen;
        device const uchar* ctx_row = d_ctx + ulong(row) * ulong(SCAR_RECENT_BYTES_CAP);
        float u_qmc = scar_core_noble8_qmc_u01_f32(ulong(s) + 1ULL, int(row), int(cl));
        uint next_v = msl_tg_ghost_select_qmc_penalized_u32(
            l_row, ctx_row, cl, pen_w, eff_temp_pen, v_lo, V, u_qmc, s_red, s_idx, tid, tg_size
        );
        if (tid == 0u) {
            d_cur_byte[row] = uint(msl_vocab_token_to_nonvac_byte(next_v));
        }
    }
}

/* Broadcast root seed state (row 0) to branches 1..K_br-1 + set branch starter bytes & zero cum_score */
kernel void k_gj_seed_broadcast(
    constant ScarMslGhostJumpParams& gp        [[buffer(0)]],
    device const uchar* d_seed_bytes           [[buffer(1)]],
    device uchar*       d_ctx                  [[buffer(2)]],
    device uint*        d_clen                 [[buffer(3)]],
    device uint*        d_cur_byte             [[buffer(4)]],
    device float*       d_cum_score            [[buffer(5)]],
    device float*       d_virt_kprev           [[buffer(6)]],
    device uint*        d_virt_has_kp          [[buffer(7)]],
    device float*       d_virt_hprev           [[buffer(8)]],
    device float*       d_virt_dk              [[buffer(9)]],
    device float*       d_virt_du              [[buffer(10)]],
    device float*       d_virt_gm              [[buffer(11)]],
    uint br                                    [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (br >= gp.K_br) return;
    if (tid == 0u) {
        d_cur_byte[br]  = uint(d_seed_bytes[br]);
        d_cum_score[br] = 0.0f;
    }
    if (br == 0u) return;

    uint Dw = gp.dw;
    uint Db = gp.db;
    uint Dk = gp.dk;
    uint G  = max(gp.num_subspaces, 1u);
    uint H1 = gp.H_st + 1u;

    if (tid == 0u) {
        d_clen[br]        = d_clen[0];
        d_virt_has_kp[br] = d_virt_has_kp[0];
    }
    for (uint i = tid; i < SCAR_RECENT_BYTES_CAP; i += tg_size) d_ctx[ulong(br) * ulong(SCAR_RECENT_BYTES_CAP) + ulong(i)] = d_ctx[i];
    for (uint c = tid; c < Dk;  c += tg_size) {
        d_virt_kprev[ulong(br) * ulong(Dk) + ulong(c)]      = d_virt_kprev[c];
        d_virt_dk   [ulong(br) * ulong(H1) * ulong(Dk) + ulong(c)] = d_virt_dk[c];
    }
    for (uint c = tid; c < Dw;  c += tg_size) {
        d_virt_hprev[ulong(br) * ulong(Dw) + ulong(c)]      = d_virt_hprev[c];
    }
    for (uint c = tid; c < Db;  c += tg_size) {
        d_virt_du   [ulong(br) * ulong(H1) * ulong(Db) + ulong(c)] = d_virt_du[c];
    }
    for (uint g = tid; g < G;   g += tg_size) {
        d_virt_gm   [ulong(br) * ulong(H1) * ulong(G)  + ulong(g)] = d_virt_gm[g];
    }
}

/* ============================================================================
 * 13. Sovereign Scientific ScarCodec AOT Kernels (MIG-02 / MIG-06 / CHG-05):
 *     - scar_metal_sci2d_gather_kernel: Single-source SC2DSCAR v2 O(1) gather
 *       (unit lattice codeword -> FWHT-64 * 0.125 * signs64 -> post-butterfly
 *       bscale with 2^{-10}/2^{+10} split above 1e35f, bilateral Ruiz 2^E,
 *       per-rank 2-bit ternary scar, Gate G0 sentinel -1.0f, POPCNT & CSR spikes)
 *     - scar_metal_oblique_proj_apply_kernel: 2-pass in-place-safe O(dim*R)
 *       Behrens-Scharf / GoldenSlice oblique projector with per-frame 2^E
 *       equilibration and double-float (48-bit) compensated summation.
 * ============================================================================ */

/* Single-source FTZ-immune (v_lat * bscale) -> normalized (mantissa, exp2) split for Metal Sci2D decode & enc_rec_bits */
inline void msl_sci2d_frexp_prod_f32(float v_lat, uint bs_raw, thread float& out_m, thread int& out_e) {
    out_m = 0.0f;
    out_e = 0;
    int e_v = 0, e_bs = 0;
    float m_v = msl_frexp_ieee_bits(as_type<uint>(v_lat), e_v);
    float m_bs = msl_frexp_ieee_bits(bs_raw, e_bs);
    if (m_v != 0.0f && m_bs != 0.0f) {
        float p_lat = m_v * m_bs;
        int e_p = 0;
        out_m = msl_frexp_ieee_bits(as_type<uint>(p_lat), e_p);
        out_e = e_v + e_bs + e_p;
    }
}

/* Single-source SC2DSCAR v2 Block-64 decode core (shared by gather & full-matrix decode) */
inline void msl_sci2d_decode_one_block64(
    device const uchar* blob,
    device const float* e8_lut,
    device const float* d4_lut_default,
    device const float* signs64,
    constant ScarMslSci2DGatherParams& P,
    uint r,
    uint cb,
    uint tid,
    threadgroup float* s_buf,
    thread uint& out_u32,
    thread uint& out_valid
) {
    uint c0 = cb << 6;
    uint rem = P.cols - c0;
    uint valid = (rem >= 64u) ? 64u : rem;
    out_valid = valid;

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        if (tid < valid) {
            device const uint* raw_u = (device const uint*)(blob + P.codes_offset);
            out_u32 = raw_u[ulong(r) * ulong(P.cols) + ulong(c0 + tid)];
        } else {
            out_u32 = 0u;
        }
        return;
    }

    uint blk = r * P.blocks_per_row + cb;
    device const float* scales = (device const float*)(blob + P.scales_offset);
    /* Classify bscale via raw IEEE-754 bits to avoid Apple Silicon GPU hardware FTZ on subnormals */
    uint bs_raw = ((device const uint*)(blob + P.scales_offset))[blk];
    uint bs_exp = (bs_raw >> 23) & 0xFFu;
    uint bs_mag = bs_raw & 0x7FFFFFFFu;
    bool bs_finite = (bs_exp < 0xFFu);
    bool bs_is_neg = bs_finite && ((bs_raw & 0x80000000u) != 0u) && (bs_mag != 0u);
    bool bs_is_pos = (scar_core_f32_bits_is_pos_finite(bs_raw) != 0);
    ushort mu_h = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u && P.block_means_offset != 0u)
                      ? ((device const ushort*)(blob + P.block_means_offset))[blk]
                      : ushort(0u);
    bool mu_nz = (scar_core_f16_is_finite_nonzero(uint(mu_h)) != 0);
    ulong zm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u)
                   ? msl_popcnt_lookup(blob, P.zmask_offset, P.dir_words, P.zmask_active_cnt, blk)
                   : 0UL;
    ulong nzm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK) != 0u)
                    ? msl_popcnt_lookup(blob, P.nzero_offset, P.dir_words, P.nzero_active_cnt, blk)
                    : 0UL;
    ulong nm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                   ? msl_popcnt_lookup(blob, P.nan_offset, P.dir_words, P.nan_active_cnt, blk)
                   : 0UL;

    threadgroup uint* s_u32 = (threadgroup uint*)s_buf;

    /* Gate G0 fast path ONLY for negative sentinel (-1.0f) or (bscale == 0.0f && scar_rank == 0 && !mu_nz) */
    if (bs_is_neg || (!bs_is_pos && P.scar_rank == 0u && !mu_nz)) {
        uint g0_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                g0_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((nzm >> tid) & 1UL) != 0UL) {
                g0_bits = SCAR_IEEE_F32_NEG_ZERO_BITS;
            }
        }
        s_u32[tid] = g0_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        /* CHG-05: Load UNIT lattice codeword first, run FWHT-64 * 0.125 * signs64,
         * and combine lattice + scar in unified IEEE-754 (mantissa, exp2) space
         * (100% immune to Apple Silicon GPU FTZ on subnormal bscale/gamma & overflow > 1e35f). */
        float cw = 0.0f;
        if (bs_is_pos) {
            if (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                uint oct = tid >> 3;
                uint lane = tid & 7u;
                uchar code = blob[P.codes_offset + ulong(blk) * 8UL + oct];
                cw = e8_lut[uint(code) * 8u + lane];
            } else {
                device const float* d4 = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u)
                                             ? (scales + P.num_blocks)
                                             : d4_lut_default;
                uint tet = tid >> 2;
                uint lane = tid & 3u;
                uchar code = blob[P.codes_offset + ulong(blk) * 16UL + tet];
                cw = msl_sanitize_f32(d4[uint(code) * 4u + lane]);
            }
        }
        s_buf[tid] = cw;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v_lat = 0.0f;
        float lat_m = 0.0f;
        int lat_e = 0;
        if (bs_is_pos) {
            msl_fwht64_tg(s_buf, tid);
            v_lat = s_buf[tid] * signs64[tid];
            if (P.scar_rank > 0u || mu_nz) {
                msl_sci2d_frexp_prod_f32(v_lat, bs_raw, lat_m, lat_e);
            }
        }

        uint out_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                out_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((zm >> tid) & 1UL) != 0UL) {
                out_bits = (((nzm >> tid) & 1UL) != 0UL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0u;
            } else {
                device const uchar* p_deq = blob + P.deq_offset;
                device const ushort* row_m = (device const ushort*)p_deq;
                device const short*  row_e = (device const short*)(p_deq + ulong(P.rows) * 2UL);
                device const ushort* col_m = (device const ushort*)(p_deq + ulong(P.rows) * 4UL);
                device const short*  col_e = (device const short*)(p_deq + ulong(P.rows) * 4UL + ulong(P.cols) * 2UL);
                uint c = c0 + tid;
                if (P.scar_rank == 0u && !mu_nz) {
                    float out_v = bs_is_pos
                        ? msl_unscale_bilateral_prod_2e_f32(v_lat, bs_raw, row_m[r], int(row_e[r]), col_m[c], int(col_e[c]))
                        : 0.0f;
                    out_bits = as_type<uint>(out_v);
                } else {
                    float sc_m = 0.0f;
                    int sc_e = 0;
                    if (P.scar_rank > 0u) {
                        device const uint* gammas_u = (device const uint*)(blob + P.gamma_offset);
                        uint ta_rb = scar_core_ternary_row_bytes(P.cols);
                        uint tb_rb = scar_core_ternary_row_bytes(P.scar_rank);
                        device const uchar* tb_row = blob + P.tb_offset + ulong(r) * ulong(tb_rb);
                        for (uint k = 0u; k < P.scar_rank; ++k) {
                            float bv = msl_unpack_ternary_elem(tb_row, ulong(k));
                            if (bv == 0.0f) continue;
                            device const uchar* ta_row = blob + P.ta_offset + ulong(k) * ulong(ta_rb);
                            float av = msl_unpack_ternary_elem(ta_row, ulong(c));
                            if (av == 0.0f) continue;
                            int e_g = 0;
                            float m_g = msl_frexp_ieee_bits(gammas_u[k], e_g);
                            if (m_g != 0.0f) {
                                msl_add_scaled_2e_f32(sc_m, sc_e, (bv * av) * m_g, e_g, sc_m, sc_e);
                            }
                        }
                    }
                    if (mu_nz) {
                        float mu_f = scar_core_f16_bits_to_f32(uint(mu_h));
                        int mu_e = 0;
                        float mu_m = msl_frexp_ieee_bits(as_type<uint>(mu_f), mu_e);
                        if (mu_m != 0.0f) {
                            msl_add_scaled_2e_f32(sc_m, sc_e, mu_m, mu_e, sc_m, sc_e);
                        }
                    }
                    float eq_m = 0.0f;
                    int eq_e = 0;
                    msl_add_scaled_2e_f32(sc_m, sc_e, lat_m, lat_e, eq_m, eq_e);
                    float out_v = msl_unscale_bilateral_2e_f32(eq_m, row_m[r], int(row_e[r]) + eq_e, col_m[c], int(col_e[c]));
                    out_bits = as_type<uint>(out_v);
                }
            }
        }
        s_u32[tid] = out_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u && P.num_spikes > 0u && tid < valid) {
        device const uint* row_offs = (device const uint*)(blob + P.spikes_offset);
        ulong offs_aligned = scar_core_align64_u64((ulong(P.rows) + 1UL) * 4UL);
        device const uint* sp_u32 = (device const uint*)(blob + P.spikes_offset + offs_aligned);
        uint lo = row_offs[r];
        uint hi = row_offs[r + 1u];
        uint target_c = c0 + tid;
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1);
            if (sp_u32[ulong(mid) * 2UL] < target_c) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < row_offs[r + 1u] && sp_u32[ulong(lo) * 2UL] == target_c) {
            s_u32[tid] = sp_u32[ulong(lo) * 2UL + 1UL];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_u32 = (tid < valid) ? s_u32[tid] : 0u;
}

kernel void scar_metal_sci2d_gather_kernel(
    device const uchar* blob            [[buffer(0)]],
    device const float* e8_lut          [[buffer(1)]],
    device const float* d4_lut_default  [[buffer(2)]],
    device const float* signs64         [[buffer(3)]],
    device const uint*  row_indices     [[buffer(4)]],
    device const uint*  col_blk_indices [[buffer(5)]],
    device float*       out_blocks64    [[buffer(6)]],
    constant ScarMslSci2DGatherParams& P [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (tg_id >= P.num_queries || tid >= 64u) return;
    threadgroup float s_buf[64];

    uint r = row_indices[tg_id];
    uint cb = col_blk_indices[tg_id];
    device uint* out_u = (device uint*)(out_blocks64 + ulong(tg_id) * 64UL);
    if (r >= P.rows || cb >= P.blocks_per_row) {
        out_u[tid] = 0u;
        return;
    }

    uint out_u32 = 0u;
    uint valid = 0u;
    msl_sci2d_decode_one_block64(blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_buf, out_u32, valid);
    out_u[tid] = (tid < valid) ? out_u32 : 0u;
}

kernel void scar_metal_sci2d_decode_kernel(
    device const uchar* blob            [[buffer(0)]],
    device const float* e8_lut          [[buffer(1)]],
    device const float* d4_lut_default  [[buffer(2)]],
    device const float* signs64         [[buffer(3)]],
    device float*       out_mat         [[buffer(4)]],
    constant ScarMslSci2DGatherParams& P [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (tg_id >= P.num_blocks || tid >= 64u) return;
    threadgroup float s_buf[64];

    uint r = tg_id / P.blocks_per_row;
    uint cb = tg_id - r * P.blocks_per_row;
    if (r >= P.rows || cb >= P.blocks_per_row) return;

    uint out_u32 = 0u;
    uint valid = 0u;
    msl_sci2d_decode_one_block64(blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_buf, out_u32, valid);
    if (tid < valid) {
        ((device uint*)out_mat)[ulong(r) * ulong(P.cols) + ulong((cb << 6) + tid)] = out_u32;
    }
}

/* Template-specialized LUT SRAM for persistent grid-stride Block-64 quantizer (0 dead SRAM in E8, 1x D4 load/TG) */
template <bool UseE8> struct MslQuantLutSmem;
template <> struct MslQuantLutSmem<true> {
    half  e8_h[256][8]; /* 4 KiB 0-ULP exact Gosset E8 LUT */
    float d4[1][4];
    float d4_hn2[1];
};
template <> struct MslQuantLutSmem<false> {
    half  e8_h[1][8];
    float d4[256][4];   /* 4 KiB D4 VQ4 LUT staged ONCE per persistent TG */
    float d4_hn2[256];  /* 1 KiB */
};

/* Single-pass E8 O(8) Conway-Sloane / Cooperative 64-thread D4 VQ4 candidate evaluator (48-bit DD) */
template <bool UseE8>
inline float2 msl_sci2d_quant_eval_cand64(
    threadgroup const float*                 s_z,
    threadgroup const MslQuantLutSmem<UseE8>& s_lut,
    uint                                     d4_max_u,
    uint                                     d4_min_nz_u,
    float                                    sc_try,
    int                                      sc_try_exp,
    uint                                     tid,
    threadgroup uchar*                       s_cand_c,
    threadgroup float*                       s_cand_u,
    threadgroup float*                       s_red,
    threadgroup uint*                        s_ured,
    thread float&                            out_sc_eq,
    thread int&                              out_sc_exp
) {
    float inv_sc = scar_core_quant_safe_inv_scale_f32(sc_try);

    if (UseE8) {
        if (tid < 8u) {
            float v8[8];
            uint base8 = tid << 3;
            for (uint d = 0u; d < 8u; ++d) {
                v8[d] = msl_sanitize_f32(s_z[base8 + d] * inv_sc);
            }
            s_cand_c[tid] = scar_core_conway_sloane_encode_vec8(v8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint code = uint(s_cand_c[tid >> 3]);
        s_cand_u[tid] = float(s_lut.e8_h[code][tid & 7u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        /* 16 tetrads x 4 threads/tetrad x 64 LUT entries/thread + 2-step simd_shuffle_xor quad reduce */
        uint tet  = tid >> 2;
        uint lane = tid & 3u;
        uint base4 = tet << 2;
        float v0 = msl_sanitize_f32(s_z[base4 + 0u] * inv_sc);
        float v1 = msl_sanitize_f32(s_z[base4 + 1u] * inv_sc);
        float v2 = msl_sanitize_f32(s_z[base4 + 2u] * inv_sc);
        float v3 = msl_sanitize_f32(s_z[base4 + 3u] * inv_sc);
        uint amax_v4_u = max(
            max(as_type<uint>(v0) & 0x7FFFFFFFu, as_type<uint>(v1) & 0x7FFFFFFFu),
            max(as_type<uint>(v2) & 0x7FFFFFFFu, as_type<uint>(v3) & 0x7FFFFFFFu)
        );
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        int   best_exp  = -1000000000;
        float best_mant = 0.0f;
        uint  best_c    = 0u;
        if (amax_v4_u != 0u && d4_max_u != 0u) {
            uint c_start = lane << 6;
            uint c_end   = c_start + 64u;
            bool d4_fast = (sc_try_exp == 0) &&
                           (d4_max_u <= kHiBits) && (d4_min_nz_u >= kLoBits) &&
                           (amax_v4_u <= kHiBits) && (amax_v4_u >= kLoBits);
            if (d4_fast) {
                float best_s = 0.0f;
                for (uint c = c_start; c < c_end; ++c) {
                    if (c == 0u) continue;
                    float sc = ((v0 * s_lut.d4[c][0] + v2 * s_lut.d4[c][2])
                              + (v1 * s_lut.d4[c][1] + v3 * s_lut.d4[c][3]))
                              - s_lut.d4_hn2[c];
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = c;
                    }
                }
                if (best_s > 0.0f) {
                    best_mant = msl_frexp_ieee_bits(as_type<uint>(best_s), best_exp);
                }
            } else {
                /* Exact 2^E exponent-mantissa Voronoi search: 100% FTZ-immune & overflow-free
                 * across the entire [2^-149, FLT_MAX] x [2^-149, FLT_MAX] range, including
                 * mixed-scale custom LUTs and subnormal Pass-2 scales (sc_try_exp != 0). */
                int e_v_raw = 0;
                (void)msl_frexp_ieee_bits(amax_v4_u, e_v_raw);
                int e_v_eff = e_v_raw - sc_try_exp;
                float sv0 = msl_ldexp_2e_ftz_safe(v0, -e_v_raw);
                float sv1 = msl_ldexp_2e_ftz_safe(v1, -e_v_raw);
                float sv2 = msl_ldexp_2e_ftz_safe(v2, -e_v_raw);
                float sv3 = msl_ldexp_2e_ftz_safe(v3, -e_v_raw);
                for (uint c = c_start; c < c_end; ++c) {
                    if (c == 0u) continue;
                    float u0 = s_lut.d4[c][0], u1 = s_lut.d4[c][1], u2 = s_lut.d4[c][2], u3 = s_lut.d4[c][3];
                    uint umax_u = max(
                        max(as_type<uint>(u0) & 0x7FFFFFFFu, as_type<uint>(u1) & 0x7FFFFFFFu),
                        max(as_type<uint>(u2) & 0x7FFFFFFFu, as_type<uint>(u3) & 0x7FFFFFFFu)
                    );
                    if (umax_u == 0u) continue;
                    int e_u_c = 0;
                    (void)msl_frexp_ieee_bits(umax_u, e_u_c);
                    int de = e_u_c - e_v_eff;
                    if (de >= 3) continue;
                    float su0 = msl_ldexp_2e_ftz_safe(u0, -e_u_c);
                    float su1 = msl_ldexp_2e_ftz_safe(u1, -e_u_c);
                    float su2 = msl_ldexp_2e_ftz_safe(u2, -e_u_c);
                    float su3 = msl_ldexp_2e_ftz_safe(u3, -e_u_c);
                    float dot_su = (sv0 * su0 + sv2 * su2) + (sv1 * su1 + sv3 * su3);
                    if (dot_su <= 0.0f) continue;
                    float n2_su = (su0 * su0 + su2 * su2) + (su1 * su1 + su3 * su3);
                    float inner = 0.0f;
                    int inner_exp_off = de;
                    if (de >= -96) {
                        inner = dot_su - 0.5f * msl_pow2_exact_f32(de) * n2_su;
                    } else {
                        int e_d = 0;
                        (void)msl_frexp_ieee_bits(as_type<uint>(dot_su), e_d);
                        if (e_d - de >= 30) {
                            inner = dot_su;
                        } else {
                            inner = msl_ldexp_2e_ftz_safe(dot_su, -de) - 0.5f * n2_su;
                            inner_exp_off = 2 * de;
                        }
                    }
                    if (inner <= 0.0f) continue;
                    int e_in = 0;
                    float m_in = msl_frexp_ieee_bits(as_type<uint>(inner), e_in);
                    int sc_exp = inner_exp_off + e_in;
                    if (sc_exp > best_exp || (sc_exp == best_exp && m_in > best_mant)) {
                        best_exp  = sc_exp;
                        best_mant = m_in;
                        best_c    = c;
                    }
                }
            }
        }
        int   oe1 = simd_shuffle_xor(best_exp, ushort(1));
        float om1 = simd_shuffle_xor(best_mant, ushort(1));
        uint  oc1 = simd_shuffle_xor(best_c, ushort(1));
        if (oe1 > best_exp || (oe1 == best_exp && (om1 > best_mant || (om1 == best_mant && oc1 < best_c)))) {
            best_exp = oe1; best_mant = om1; best_c = oc1;
        }
        int   oe2 = simd_shuffle_xor(best_exp, ushort(2));
        float om2 = simd_shuffle_xor(best_mant, ushort(2));
        uint  oc2 = simd_shuffle_xor(best_c, ushort(2));
        if (oe2 > best_exp || (oe2 == best_exp && (om2 > best_mant || (om2 == best_mant && oc2 < best_c)))) {
            best_exp = oe2; best_mant = om2; best_c = oc2;
        }
        if (lane == 0u) s_cand_c[tet] = uchar(best_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint code = uint(s_cand_c[tet]);
        s_cand_u[tid] = s_lut.d4[code][lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float zi = s_z[tid];
    float ui = s_cand_u[tid];
    float ui_s = ui;
    int e_u = 0;
    if (!UseE8) {
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        uint u_amax_u = msl_tg_reduce_max_uint(as_type<uint>(ui) & 0x7FFFFFFFu, s_ured, tid, 64u);
        if (u_amax_u == 0u) {
            out_sc_eq = 0.0f;
            out_sc_exp = 0;
            return msl_tg_reduce_sum_dd(msl_two_prod(zi, zi), s_red, tid, 64u);
        }
        if (u_amax_u > kHiBits || u_amax_u < kLoBits) {
            float us1 = 1.0f, us2 = 1.0f, uis1 = 1.0f, uis2 = 1.0f;
            int u_iz = 0;
            msl_pow2_scales_from_amax_bits_2e(u_amax_u, us1, us2, uis1, uis2, e_u, u_iz);
            ui_s = (u_iz == 0) ? msl_scale_2e_ftz_safe(ui, us1, us2, -e_u) : 0.0f;
        }
    }
    float2 dot_zu_dd = msl_tg_reduce_sum_dd(msl_two_prod(zi, ui_s), s_red, tid, 64u);
    float2 dot_uu_dd = msl_tg_reduce_sum_dd(msl_two_prod(ui_s, ui_s), s_red, tid, 64u);
    float dot_zu = dot_zu_dd.x + dot_zu_dd.y;
    float dot_uu = dot_uu_dd.x + dot_uu_dd.y;
    float sc_eq = (dot_uu > 0.0f && dot_zu > 0.0f) ? msl_sanitize_f32(dot_zu / dot_uu) : 0.0f;
    out_sc_eq = sc_eq;
    out_sc_exp = -e_u;

    float2 prod_dd = msl_two_prod(sc_eq, ui_s);
    float2 diff_dd = msl_dd_add(float2(zi, 0.0f), float2(-prod_dd.x, -prod_dd.y));
    float di = msl_sanitize_f32(diff_dd.x + diff_dd.y);
    return msl_tg_reduce_sum_dd(msl_two_prod(di, di), s_red, tid, 64u);
}

inline void msl_sci2d_quant_write_zero_blk(
    uint blk_id,
    uint tid,
    uint code_bytes,
    uint scale_bits,
    device uchar* out_codes,
    device float* out_scales,
    device float* out_rec,
    uint has_out_rec
) {
    if (tid == 0u) ((device uint*)out_scales)[blk_id] = scale_bits;
    if (tid < code_bytes) out_codes[ulong(blk_id) * ulong(code_bytes) + tid] = 0u;
    if (has_out_rec != 0u) ((device uint*)out_rec)[ulong(blk_id) * 64UL + tid] = 0u;
}

template <bool UseE8> struct MslQuantSmem {
    float                  s_z[64];
    float                  s_work[64];
    float                  s_best_u[64];
    float                  s_cand_u[64];
    float                  s_red[64];
    uint                   s_ured[4];
    uchar                  s_best_c[16];
    uchar                  s_cand_c[16];
    MslQuantLutSmem<UseE8> s_lut;
};

/* Single-source persistent grid-stride Block-64 GPU Quantizer (stage LUT ONCE per TG!) */
template <bool UseE8>
inline void msl_sci2d_quantize_blocks_impl(
    device const float*               blocks64_in,
    device const float*               e8_lut,
    device const float*               d4_lut,
    device const float*               signs64,
    device uchar*                     out_codes,
    device float*                     out_scales,
    device float*                     out_rec,
    constant ScarMslSci2DQuantParams& P,
    threadgroup MslQuantSmem<UseE8>&  sm,
    uint tg_pos,
    uint num_tgs,
    uint tid
) {
    if (tid >= 64u) return;

    const uint code_bytes = UseE8 ? 8u : 16u;
    const float sg = (P.has_signs64 != 0u) ? msl_sanitize_f32(signs64[tid]) : 1.0f;

    /* Stage LUT ONCE per persistent threadgroup (eliminates 99%+ redundant global LUT traffic!) */
    uint d4_max_u = 0u;
    uint d4_min_nz_u = 0x7FFFFFFFu;
    if (UseE8) {
        for (uint k = 0u; k < 4u; ++k) {
            uint c = tid + (k << 6);
            for (uint d = 0u; d < 8u; ++d) {
                sm.s_lut.e8_h[c][d] = half(e8_lut[c * 8u + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint loc_max_u = 0u;
        uint loc_min_nz_u = 0x7FFFFFFFu;
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        for (uint k = 0u; k < 4u; ++k) {
            uint c = tid + (k << 6);
            if (c == 0u) {
                sm.s_lut.d4[0][0] = 0.0f; sm.s_lut.d4[0][1] = 0.0f; sm.s_lut.d4[0][2] = 0.0f; sm.s_lut.d4[0][3] = 0.0f;
                sm.s_lut.d4_hn2[0] = 0.0f;
            } else {
                float u0 = msl_sanitize_f32(d4_lut[c * 4u + 0u]);
                float u1 = msl_sanitize_f32(d4_lut[c * 4u + 1u]);
                float u2 = msl_sanitize_f32(d4_lut[c * 4u + 2u]);
                float u3 = msl_sanitize_f32(d4_lut[c * 4u + 3u]);
                sm.s_lut.d4[c][0] = u0; sm.s_lut.d4[c][1] = u1; sm.s_lut.d4[c][2] = u2; sm.s_lut.d4[c][3] = u3;
                uint b0 = as_type<uint>(u0) & 0x7FFFFFFFu;
                uint b1 = as_type<uint>(u1) & 0x7FFFFFFFu;
                uint b2 = as_type<uint>(u2) & 0x7FFFFFFFu;
                uint b3 = as_type<uint>(u3) & 0x7FFFFFFFu;
                uint am_u = max(max(b0, b1), max(b2, b3));
                if (am_u > loc_max_u) loc_max_u = am_u;
                if (b0 != 0u && b0 < loc_min_nz_u) loc_min_nz_u = b0;
                if (b1 != 0u && b1 < loc_min_nz_u) loc_min_nz_u = b1;
                if (b2 != 0u && b2 < loc_min_nz_u) loc_min_nz_u = b2;
                if (b3 != 0u && b3 < loc_min_nz_u) loc_min_nz_u = b3;
                sm.s_lut.d4_hn2[c] = (am_u <= kHiBits && am_u >= kLoBits)
                                         ? (0.5f * ((u0 * u0 + u2 * u2) + (u1 * u1 + u3 * u3)))
                                         : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d4_max_u    = msl_tg_reduce_max_uint(loc_max_u, sm.s_ured, tid, 64u);
        d4_min_nz_u = msl_tg_reduce_min_uint(loc_min_nz_u, sm.s_ured, tid, 64u);
    }

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        float xi = msl_sanitize_f32(blocks64_in[ulong(blk) * 64UL + tid]);
        uint max_in_u = msl_tg_reduce_max_uint(as_type<uint>(xi) & 0x7FFFFFFFu, sm.s_ured, tid, 64u);
        float bs1 = 1.0f, bs2 = 1.0f, binv1 = 1.0f, binv2 = 1.0f;
        int be_exp = 0, bis_z = 0;
        msl_pow2_scales_from_amax_bits_2e(max_in_u, bs1, bs2, binv1, binv2, be_exp, bis_z);
        if (bis_z != 0) {
            uint z_bits = (P.emit_g0_mask != 0u) ? as_type<uint>(SCAR_SCI2D_G0_SCALE_SENTINEL) : 0u;
            msl_sci2d_quant_write_zero_blk(blk, tid, code_bytes, z_bits, out_codes, out_scales, out_rec, P.has_out_rec);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        xi = msl_scale_2e_ftz_safe(xi, bs1, bs2, -be_exp);

        sm.s_work[tid] = xi * sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_fwht64_tg(sm.s_work, tid);
        float zi = msl_sanitize_f32(sm.s_work[tid]);
        sm.s_z[tid] = zi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 sum_sq_dd = msl_tg_reduce_sum_dd(msl_two_prod(zi, zi), sm.s_red, tid, 64u);
        float sum_sq = max(0.0f, sum_sq_dd.x + sum_sq_dd.y);
        float rms = sqrt(sum_sq * (1.0f / 64.0f));
        float max_z = msl_tg_reduce_max(msl_abs_f32(zi), sm.s_red, tid, 64u);

        float cands[3] = { 1.0f, 0.0f, 0.0f };
        uint n_stages = 1u;
        if (P.biorthogonal != 0u) {
            scar_core_quant_build_cands3(UseE8 ? 1 : 0, rms, max_z, cands);
            n_stages = 4u;
        } else {
            cands[0] = scar_core_quant_init_scale_f32(UseE8 ? 1 : 0, int(P.init_by_rms != 0u), rms, max_z);
        }
        float  best_sc     = 0.0f;
        int    best_sc_exp = 0;
        float2 best_err    = float2(SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32);
        for (uint st = 0u; st < n_stages; ++st) {
            float try_sc  = (st < 3u) ? cands[st] : best_sc;
            int   try_exp = (st < 3u) ? 0         : best_sc_exp;
            if (st > 0u && (!(try_sc > SCAR_QUANT_SCALE_MIN_F32) || !scar_core_isfinite_f32(try_sc))) {
                continue;
            }
            float sc_t = 0.0f;
            int sc_exp_t = 0;
            float2 err_t = msl_sci2d_quant_eval_cand64<UseE8>(
                sm.s_z, sm.s_lut, d4_max_u, d4_min_nz_u, try_sc, try_exp,
                tid, sm.s_cand_c, sm.s_cand_u, sm.s_red, sm.s_ured, sc_t, sc_exp_t
            );
            if (st == 0u || msl_dd_lt(err_t, best_err)) {
                best_err = err_t;
                best_sc = sc_t;
                best_sc_exp = sc_exp_t;
                sm.s_best_u[tid] = sm.s_cand_u[tid];
                if (tid < code_bytes) sm.s_best_c[tid] = sm.s_cand_c[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        int tot_e = be_exp + best_sc_exp;
        float sc_opt = (best_sc > 0.0f && scar_core_isfinite_f32(best_sc))
                           ? msl_ldexp_2e_ftz_safe(best_sc, tot_e)
                           : 0.0f;
        uint sc_u = as_type<uint>(sc_opt);
        bool sc_pos = (scar_core_f32_bits_is_pos_finite(sc_u) != 0);
        if (!sc_pos) {
            msl_sci2d_quant_write_zero_blk(blk, tid, code_bytes, 0u, out_codes, out_scales, out_rec, P.has_out_rec);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        if (tid == 0u) ((device uint*)out_scales)[blk] = sc_u;
        if (tid < code_bytes) out_codes[ulong(blk) * ulong(code_bytes) + tid] = sm.s_best_c[tid];

        if (P.has_out_rec != 0u) {
            float u_best = sm.s_best_u[tid];
            uint u_rec_amax_u = msl_tg_reduce_max_uint(as_type<uint>(u_best) & 0x7FFFFFFFu, sm.s_ured, tid, 64u);
            if (u_rec_amax_u == 0u) {
                ((device uint*)out_rec)[ulong(blk) * 64UL + tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float urs1 = 1.0f, urs2 = 1.0f, uris1 = 1.0f, uris2 = 1.0f;
            int e_u_rec = 0, ur_iz = 0;
            msl_pow2_scales_from_amax_bits_2e(u_rec_amax_u, urs1, urs2, uris1, uris2, e_u_rec, ur_iz);
            sm.s_work[tid] = (ur_iz == 0) ? msl_scale_2e_ftz_safe(u_best, urs1, urs2, -e_u_rec) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_fwht64_tg(sm.s_work, tid);
            float s_lat = (P.has_signs64 != 0u) ? msl_sanitize_f32(sm.s_work[tid] * sg) : sm.s_work[tid];
            uint s_lat_u = as_type<uint>(s_lat);
            float rv = 0.0f;
            if ((s_lat_u & 0x7FFFFFFFu) != 0u) {
                int e_lat = 0, e_sc = 0;
                float m_lat = msl_frexp_ieee_bits(s_lat_u, e_lat);
                float m_sc  = msl_frexp_ieee_bits(sc_u, e_sc);
                rv = msl_ldexp_2e_ftz_safe(m_lat * m_sc, e_lat + e_sc + e_u_rec);
            }
            ((device uint*)out_rec)[ulong(blk) * 64UL + tid] = as_type<uint>(rv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void scar_metal_sci2d_quantize_blocks_kernel(
    device const float*               blocks64_in [[buffer(0)]],
    device const float*               e8_lut      [[buffer(1)]],
    device const float*               d4_lut      [[buffer(2)]],
    device const float*               signs64     [[buffer(3)]],
    device uchar*                     out_codes   [[buffer(4)]],
    device float*                     out_scales  [[buffer(5)]],
    device float*                     out_rec     [[buffer(6)]],
    constant ScarMslSci2DQuantParams& P           [[buffer(7)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    threadgroup MslQuantSmem<false> sm;
    msl_sci2d_quantize_blocks_impl<false>(
        blocks64_in, e8_lut, d4_lut, signs64, out_codes, out_scales, out_rec, P, sm, tg_pos, num_tgs, tid
    );
}

kernel void scar_metal_sci2d_quantize_blocks_e8_kernel(
    device const float*               blocks64_in [[buffer(0)]],
    device const float*               e8_lut      [[buffer(1)]],
    device const float*               d4_lut      [[buffer(2)]],
    device const float*               signs64     [[buffer(3)]],
    device uchar*                     out_codes   [[buffer(4)]],
    device float*                     out_scales  [[buffer(5)]],
    device float*                     out_rec     [[buffer(6)]],
    constant ScarMslSci2DQuantParams& P           [[buffer(7)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    threadgroup MslQuantSmem<true> sm;
    msl_sci2d_quantize_blocks_impl<true>(
        blocks64_in, e8_lut, d4_lut, signs64, out_codes, out_scales, out_rec, P, sm, tg_pos, num_tgs, tid
    );
}

/* Normalized double-float + 32-bit exponent: (v.x + v.y) * 2^e, where v == (0,0) & e == 0
 * or |v.x| in [0.5, 1.0) — 100% immune to Apple Silicon GPU hardware FTZ & FP32 overflow/underflow
 * across the entire [2^-149, +-FLT_MAX]^3 product/sum space (shared by tiled-32 & fallback oblique kernels). */
struct MslDdExp {
    float2 v;
    int    e;
};

inline MslDdExp msl_dd_exp_norm(float2 s, int e) {
    MslDdExp r;
    float sx = msl_sanitize_f32(s.x);
    if ((as_type<uint>(sx) & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int es = 0;
    float mx = msl_frexp_ieee_bits(as_type<uint>(sx), es);
    float sy = msl_sanitize_f32(s.y);
    float my = 0.0f;
    if ((as_type<uint>(sy) & 0x7FFFFFFFu) != 0u) {
        int ey = 0;
        float m_sy = msl_frexp_ieee_bits(as_type<uint>(sy), ey);
        int dy = ey - es;
        if (dy >= -70 && dy <= 0) {
            my = m_sy * msl_pow2_exact_f32(dy);
        } else if (dy > 0) {
            my = msl_ldexp_2e_ftz_safe(m_sy, dy);
        }
    }
    float2 ren = msl_two_sum(mx, my);
    if ((as_type<uint>(ren.x) & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int er = 0;
    float fx = msl_frexp_ieee_bits(as_type<uint>(ren.x), er);
    float fy = (er == 0) ? ren.y
                         : ((er >= -120 && er <= 120) ? (ren.y * msl_pow2_exact_f32(-er)) : 0.0f);
    r.v = float2(fx, fy);
    r.e = e + es + er;
    return r;
}

inline MslDdExp msl_dd_exp_from_f32(float x) {
    MslDdExp r;
    float sx = msl_sanitize_f32(x);
    uint xb = as_type<uint>(sx);
    if ((xb & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int ex = 0;
    r.v = float2(msl_frexp_ieee_bits(xb, ex), 0.0f);
    r.e = ex;
    return r;
}

inline MslDdExp msl_dd_exp_mul_f32(float a, float b) {
    float sa = msl_sanitize_f32(a);
    float sb = msl_sanitize_f32(b);
    uint ua = as_type<uint>(sa), ub = as_type<uint>(sb);
    if ((ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) {
        MslDdExp z; z.v = float2(0.0f, 0.0f); z.e = 0; return z;
    }
    int ea = 0, eb = 0;
    float ma = msl_frexp_ieee_bits(ua, ea);
    float mb = msl_frexp_ieee_bits(ub, eb);
    return msl_dd_exp_norm(msl_two_prod(ma, mb), ea + eb);
}

inline MslDdExp msl_dd_exp_mul_dd(MslDdExp a, float b) {
    float sb = msl_sanitize_f32(b);
    uint ub = as_type<uint>(sb);
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) {
        MslDdExp z; z.v = float2(0.0f, 0.0f); z.e = 0; return z;
    }
    int eb = 0;
    float mb = msl_frexp_ieee_bits(ub, eb);
    float2 p = msl_dd_add(msl_two_prod(a.v.x, mb), float2(a.v.y * mb, 0.0f));
    return msl_dd_exp_norm(p, a.e + eb);
}

inline MslDdExp msl_dd_exp_add(MslDdExp a, MslDdExp b) {
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u) return b;
    if ((as_type<uint>(b.v.x) & 0x7FFFFFFFu) == 0u) return a;
    if (a.e < b.e) { MslDdExp tmp = a; a = b; b = tmp; }
    int de = a.e - b.e;
    if (de >= 56) return a;
    float sc = msl_pow2_exact_f32(-de); /* de in [0, 55] -> sc in [2^-55, 1.0], strictly normal */
    float2 bs = float2(b.v.x * sc, b.v.y * sc);
    return msl_dd_exp_norm(msl_dd_add(a.v, bs), a.e);
}

inline uint msl_dd_exp_to_f32_bits(MslDdExp a) {
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u) return 0u;
    float sum = msl_sanitize_f32(a.v.x + a.v.y);
    return as_type<uint>(msl_ldexp_2e_ftz_safe(sum, a.e));
}

inline MslDdExp msl_tg_reduce_sum_dd_exp(
    MslDdExp val,
    threadgroup float* s_hi,
    threadgroup float* s_lo,
    threadgroup int*   s_exp,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    MslDdExp sg = val;
    for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
        MslDdExp o;
        o.v.x = simd_shuffle_xor(sg.v.x, ushort(mask));
        o.v.y = simd_shuffle_xor(sg.v.y, ushort(mask));
        o.e   = simd_shuffle_xor(sg.e,   ushort(mask));
        if ((tid ^ mask) < tg_size) {
            sg = msl_dd_exp_add(sg, o);
        }
    }
    uint n_simds = (tg_size + 31u) >> 5u;
    if (lane == 0u) {
        s_hi[simd_id]  = sg.v.x;
        s_lo[simd_id]  = sg.v.y;
        s_exp[simd_id] = sg.e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    MslDdExp tot;
    tot.v = float2(0.0f, 0.0f);
    tot.e = 0;
    if (tid == 0u) {
        for (uint s = 0u; s < n_simds; ++s) {
            MslDdExp sv;
            sv.v = float2(s_hi[s], s_lo[s]);
            sv.e = s_exp[s];
            tot = msl_dd_exp_add(tot, sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

/* Shared fast-path guard for 48-bit DD oblique projection (algebraic zero-FTZ / zero-overflow proof):
 * With basis entries in [2^-16, 2^+16] and frame span <= 24 (2*16 + 24 + 69 = 125 <= 125),
 * EVERY nonzero product, fma tail, coeff_{hi,lo}, and Pass-2 u_j*coeff_{hi,lo} term is an exact
 * integer multiple of 2^-125 > 2^-126 (closed under addition -> zero FTZ erasure at any rank!)
 * and |u_j * coeff| <= 2^53 << 1e37f (zero FMA cutoff / zero overflow). */
inline bool msl_oblique_is_fast_range(ulong D, uint u_max_u, uint u_min_u, int te, uint amin_in_u, int is_z) {
    if (D > 1048576UL) return false;
    if (u_max_u > 0x47800000u || u_min_u < 0x37800000u) return false; /* basis entries in [2^-16, 2^+16] */
    if (is_z == 0 && amin_in_u != 0x7FFFFFFFu) {
        int e_min_in = 0;
        (void)msl_frexp_ieee_bits(amin_in_u, e_min_in);
        if ((te - (e_min_in - 1)) > 24) return false;
    }
    return true;
}

inline void msl_oblique_scan_basis_local(
    device const float* u_tilde_j,
    device const float* u_j,
    ulong n_u,
    uint tid,
    ulong stride,
    thread uint& out_max_u,
    thread uint& out_min_u
) {
    uint loc_max = 0u;
    uint loc_min = 0x7FFFFFFFu;
    for (ulong idx = ulong(tid); idx < n_u; idx += stride) {
        uint a1 = as_type<uint>(msl_sanitize_f32(u_tilde_j[idx])) & 0x7FFFFFFFu;
        uint a2 = as_type<uint>(msl_sanitize_f32(u_j[idx]))       & 0x7FFFFFFFu;
        if (a1 > loc_max) loc_max = a1;
        if (a2 > loc_max) loc_max = a2;
        if (a1 != 0u && a1 < loc_min) loc_min = a1;
        if (a2 != 0u && a2 < loc_min) loc_min = a2;
    }
    out_max_u = loc_max;
    out_min_u = loc_min;
}

template <uint CoeffStride>
inline uint msl_oblique_pass2_elem_fast(
    float raw_x,
    device const float* u_j_row,
    threadgroup const float* coeff_hi,
    threadgroup const float* coeff_lo,
    uint R,
    uint col_off,
    float s1,
    float s2,
    float is1,
    float is2,
    int te
) {
    float xs = msl_scale_2e_ftz_safe(raw_x, s1, s2, -te);
    float2 sub = float2(0.0f, 0.0f);
    for (uint r = 0u; r < R; ++r) {
        float uj = msl_sanitize_f32(u_j_row[r]);
        uint ci = r * CoeffStride + col_off;
        sub = msl_dd_fma_f32(sub, uj, coeff_hi[ci], coeff_lo[ci]);
    }
    float2 diff = msl_dd_add(float2(xs, 0.0f), float2(-sub.x, -sub.y));
    float res_s = msl_sanitize_f32(diff.x + diff.y);
    return as_type<uint>(msl_scale_2e_ftz_safe(res_s, is1, is2, te));
}

template <uint CoeffStride>
inline uint msl_oblique_pass2_elem_dd_exp(
    float raw_x,
    device const float* u_j_row,
    threadgroup const float* coeff_hi,
    threadgroup const float* coeff_lo,
    threadgroup const short* coeff_e,
    uint R,
    uint col_off
) {
    MslDdExp xv = msl_dd_exp_from_f32(raw_x);
    MslDdExp sub; sub.v = float2(0.0f, 0.0f); sub.e = 0;
    for (uint r = 0u; r < R; ++r) {
        uint ci = r * CoeffStride + col_off;
        MslDdExp cr;
        cr.v = float2(coeff_hi[ci], coeff_lo[ci]);
        cr.e = int(coeff_e[ci]);
        sub = msl_dd_exp_add(sub, msl_dd_exp_mul_dd(cr, u_j_row[r]));
    }
    sub.v = -sub.v;
    return msl_dd_exp_to_f32_bits(msl_dd_exp_add(xv, sub));
}

/* Single-source templated coalesced 32-frame tiled oblique projector (128 threads = 4x32,
 * MaxR=16 -> 7.69 KiB TG SRAM for high occupancy; MaxR=64 -> 22.69 KiB TG SRAM <= 32 KiB;
 * shares 1x coalesced HBM read of in_dt across all 4 simdgroups via x_tile[8][32]; 100% in-place safe). */
template <uint MaxR>
struct MslObliqueTiledSmem {
    float coeff_hi[MaxR * 32u];
    float coeff_lo[MaxR * 32u];
    float x_tile[8][32];
    uint  amax4_u[4][32];
    uint  amin4_u[4][32];
    float s1[32];
    float s2[32];
    float is1[32];
    float is2[32];
    int   e_exp[32];
    uint  u_max4[4];
    uint  u_min4[4];
    short coeff_e[MaxR * 32u];
    uchar is_z[32];
    uchar tile_fast;
    uchar pad_[3];
};

template <uint MaxR>
inline void msl_oblique_proj_apply_tiled32_impl(
    device const float* u_j,
    device const float* u_tilde_j,
    device const float* in_dt,
    device float*       out_dt,
    constant ScarMslObliqueProjParams& P,
    threadgroup MslObliqueTiledSmem<MaxR>& sm,
    uint tg_id,
    uint tid
) {
    ulong D = ulong(P.dim);
    ulong T = ulong(P.num_frames);
    uint  R = P.eff_rank;
    ulong t0 = ulong(tg_id) << 5;
    if (t0 >= T || R == 0u || R > MaxR || tid >= 128u) return;

    uint  ry = tid >> 5;   /* 0..3 (4 simdgroups) */
    uint  fx = tid & 31u;  /* 0..31 (32 contiguous frames -> 100% coalesced 128B bursts!) */
    ulong t  = t0 + ulong(fx);
    bool valid_t = (t < T);

    /* Step 0: Cooperative basis dynamic-range scan (4 floats/thread for 64x8 in L1; shares Step 1 barrier) */
    uint loc_umax_u = 0u, loc_umin_u = 0x7FFFFFFFu;
    msl_oblique_scan_basis_local(u_tilde_j, u_j, D * ulong(R), tid, 128UL, loc_umax_u, loc_umin_u);
    uint sg_umax = simd_max(loc_umax_u);
    uint sg_umin = simd_min(loc_umin_u);
    if (fx == 0u) {
        sm.u_max4[ry] = sg_umax;
        sm.u_min4[ry] = sg_umin;
    }

    /* Step 1: Coalesced FTZ-immune per-frame 2^E max + min_nz scan (exact down to 2^-149) */
    uint loc_amax_u = 0u;
    uint loc_amin_u = 0x7FFFFFFFu;
    if (valid_t) {
        for (ulong d = ulong(ry); d < D; d += 4UL) {
            uint ab = as_type<uint>(msl_sanitize_f32(in_dt[d * T + t])) & 0x7FFFFFFFu;
            if (ab > loc_amax_u) loc_amax_u = ab;
            if (ab != 0u && ab < loc_amin_u) loc_amin_u = ab;
        }
    }
    sm.amax4_u[ry][fx] = loc_amax_u;
    sm.amin4_u[ry][fx] = loc_amin_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ry == 0u) {
        uint am_u    = max(max(sm.amax4_u[0][fx], sm.amax4_u[1][fx]), max(sm.amax4_u[2][fx], sm.amax4_u[3][fx]));
        uint amin_u  = min(min(sm.amin4_u[0][fx], sm.amin4_u[1][fx]), min(sm.amin4_u[2][fx], sm.amin4_u[3][fx]));
        uint u_max_u = max(max(sm.u_max4[0], sm.u_max4[1]), max(sm.u_max4[2], sm.u_max4[3]));
        uint u_min_u = min(min(sm.u_min4[0], sm.u_min4[1]), min(sm.u_min4[2], sm.u_min4[3]));
        float ts1 = 1.0f, ts2 = 1.0f, tis1 = 1.0f, tis2 = 1.0f;
        int te = 0, tiz = 1;
        msl_pow2_scales_from_amax_bits_2e(am_u, ts1, ts2, tis1, tis2, te, tiz);
        sm.s1[fx]    = ts1;
        sm.s2[fx]    = ts2;
        sm.is1[fx]   = tis1;
        sm.is2[fx]   = tis2;
        sm.e_exp[fx] = te;
        sm.is_z[fx]  = uchar(tiz != 0 ? 1u : 0u);
        uint f_fast  = msl_oblique_is_fast_range(D, u_max_u, u_min_u, te, amin_u, tiz) ? 1u : 0u;
        uint t_fast  = simd_min(f_fast);
        if (fx == 0u) sm.tile_fast = uchar(t_fast);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_z      = (sm.is_z[fx] != 0u);
    bool tile_fast = (sm.tile_fast != 0u);
    constexpr uint R_PER_SG = MaxR >> 2;

    if (tile_fast) {
        float s1  = sm.s1[fx];
        float s2  = sm.s2[fx];
        float is1 = sm.is1[fx];
        float is2 = sm.is2[fx];
        int   te  = sm.e_exp[fx];

        /* Fast Path (Pass 1): Shared 1x coalesced load of in_dt[d0..d0+7][t] + 48-bit DD accumulation */
        float2 acc[R_PER_SG];
        for (uint q = 0u; q < R_PER_SG; ++q) acc[q] = float2(0.0f, 0.0f);

        for (ulong d0 = 0UL; d0 < D; d0 += 8UL) {
            ulong d_a = d0 + ulong(ry);
            ulong d_b = d0 + ulong(ry) + 4UL;
            sm.x_tile[ry][fx]      = (valid_t && !is_z && d_a < D)
                                         ? msl_scale_2e_ftz_safe(in_dt[d_a * T + t], s1, s2, -te)
                                         : 0.0f;
            sm.x_tile[ry + 4u][fx] = (valid_t && !is_z && d_b < D)
                                         ? msl_scale_2e_ftz_safe(in_dt[d_b * T + t], s1, s2, -te)
                                         : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && !is_z) {
                uint k_end = uint(min(8UL, D - d0));
                for (uint k = 0u; k < k_end; ++k) {
                    float xd = sm.x_tile[k][fx];
                    ulong u_row = (d0 + ulong(k)) * ulong(R);
                    for (uint q = 0u; q < R_PER_SG; ++q) {
                        uint r = ry + (q << 2);
                        if (r < R) {
                            float ut = msl_sanitize_f32(u_tilde_j[u_row + ulong(r)]);
                            acc[q] = msl_dd_add(acc[q], msl_two_prod(ut, xd));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint q = 0u; q < R_PER_SG; ++q) {
            uint r = ry + (q << 2);
            if (r < R) {
                uint ci = r * 32u + fx;
                sm.coeff_hi[ci] = msl_sanitize_f32(acc[q].x);
                sm.coeff_lo[ci] = msl_sanitize_f32(acc[q].y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Fast Path (Pass 2): Coalesced in-place-safe write out_dt[d, t] */
        if (valid_t) {
            for (ulong d = ulong(ry); d < D; d += 4UL) {
                ulong idx = d * T + t;
                if (is_z) {
                    out_dt[idx] = 0.0f;
                } else {
                    ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_fast<32u>(
                        in_dt[idx], u_j + d * ulong(R), sm.coeff_hi, sm.coeff_lo, R, fx, s1, s2, is1, is2, te
                    );
                }
            }
        }
    } else {
        /* Exact MslDdExp Path: 100% FTZ-immune & overflow-free for high-contrast frames & extreme bases */
        MslDdExp acc[R_PER_SG];
        for (uint q = 0u; q < R_PER_SG; ++q) { acc[q].v = float2(0.0f, 0.0f); acc[q].e = 0; }

        for (ulong d0 = 0UL; d0 < D; d0 += 8UL) {
            ulong d_a = d0 + ulong(ry);
            ulong d_b = d0 + ulong(ry) + 4UL;
            sm.x_tile[ry][fx]      = (valid_t && !is_z && d_a < D) ? msl_sanitize_f32(in_dt[d_a * T + t]) : 0.0f;
            sm.x_tile[ry + 4u][fx] = (valid_t && !is_z && d_b < D) ? msl_sanitize_f32(in_dt[d_b * T + t]) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && !is_z) {
                uint k_end = uint(min(8UL, D - d0));
                for (uint k = 0u; k < k_end; ++k) {
                    float xd = sm.x_tile[k][fx];
                    ulong u_row = (d0 + ulong(k)) * ulong(R);
                    for (uint q = 0u; q < R_PER_SG; ++q) {
                        uint r = ry + (q << 2);
                        if (r < R) {
                            acc[q] = msl_dd_exp_add(acc[q], msl_dd_exp_mul_f32(u_tilde_j[u_row + ulong(r)], xd));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint q = 0u; q < R_PER_SG; ++q) {
            uint r = ry + (q << 2);
            if (r < R) {
                uint ci = r * 32u + fx;
                sm.coeff_hi[ci] = acc[q].v.x;
                sm.coeff_lo[ci] = acc[q].v.y;
                sm.coeff_e[ci]  = short(acc[q].e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_t) {
            for (ulong d = ulong(ry); d < D; d += 4UL) {
                ulong idx = d * T + t;
                if (is_z) {
                    out_dt[idx] = 0.0f;
                } else {
                    ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_dd_exp<32u>(
                        in_dt[idx], u_j + d * ulong(R), sm.coeff_hi, sm.coeff_lo, sm.coeff_e, R, fx
                    );
                }
            }
        }
    }
}

kernel void scar_metal_oblique_proj_apply_tiled32_r16_kernel(
    device const float* u_j       [[buffer(0)]],
    device const float* u_tilde_j [[buffer(1)]],
    device const float* in_dt     [[buffer(2)]],
    device float*       out_dt    [[buffer(3)]],
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup MslObliqueTiledSmem<16u> sm;
    msl_oblique_proj_apply_tiled32_impl<16u>(u_j, u_tilde_j, in_dt, out_dt, P, sm, tg_id, tid);
}

kernel void scar_metal_oblique_proj_apply_tiled32_kernel(
    device const float* u_j       [[buffer(0)]],
    device const float* u_tilde_j [[buffer(1)]],
    device const float* in_dt     [[buffer(2)]],
    device float*       out_dt    [[buffer(3)]],
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup MslObliqueTiledSmem<64u> sm;
    msl_oblique_proj_apply_tiled32_impl<64u>(u_j, u_tilde_j, in_dt, out_dt, P, sm, tg_id, tid);
}

kernel void scar_metal_oblique_proj_apply_kernel(
    device const float* u_j       [[buffer(0)]], /* [dim, eff_rank] row-major */
    device const float* u_tilde_j [[buffer(1)]], /* [dim, eff_rank] row-major */
    device const float* in_dt     [[buffer(2)]], /* [dim, num_frames] row-major (may alias out_dt) */
    device float*       out_dt    [[buffer(3)]], /* [dim, num_frames] row-major */
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint t       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (t >= P.num_frames) return;
    ulong D = ulong(P.dim);
    ulong T = ulong(P.num_frames);
    uint  R = P.eff_rank;
    if (R == 0u) {
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = as_type<uint>(msl_sanitize_f32(in_dt[idx]));
        }
        return;
    }
    if (R > SCAR_OBLIQUE_PROJ_MAX_RANK) return;

    threadgroup float s_coeff_hi[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup float s_coeff_lo[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup short s_coeff_e[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup float s_red[64];
    threadgroup float s_red_lo[16];
    threadgroup int   s_red_e[16];
    threadgroup uint  s_ured[16];

    /* Basis + frame dynamic-range scan (FTZ-immune down to 2^-149 .. +-FLT_MAX) */
    uint loc_umax_u = 0u, loc_umin_u = 0x7FFFFFFFu;
    msl_oblique_scan_basis_local(u_tilde_j, u_j, D * ulong(R), tid, ulong(tg_size), loc_umax_u, loc_umin_u);
    uint u_max_u = msl_tg_reduce_max_uint(loc_umax_u, s_ured, tid, tg_size);
    uint u_min_u = msl_tg_reduce_min_uint(loc_umin_u, s_ured, tid, tg_size);

    uint local_amax_u = 0u, local_amin_u = 0x7FFFFFFFu;
    for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
        uint ab = as_type<uint>(msl_sanitize_f32(in_dt[d * T + ulong(t)])) & 0x7FFFFFFFu;
        if (ab > local_amax_u) local_amax_u = ab;
        if (ab != 0u && ab < local_amin_u) local_amin_u = ab;
    }
    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
    uint amin_u = msl_tg_reduce_min_uint(local_amin_u, s_ured, tid, tg_size);

    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_bits_2e(amax_u, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            out_dt[d * T + ulong(t)] = 0.0f;
        }
        return;
    }

    if (msl_oblique_is_fast_range(D, u_max_u, u_min_u, e_exp, amin_u, is_z)) {
        /* Pass 1: finish ALL s_coeff[0..R-1] BEFORE writing out_dt (in-place safe!) */
        for (uint r = 0u; r < R; ++r) {
            float2 acc = float2(0.0f, 0.0f);
            for (ulong k = ulong(tid); k < D; k += ulong(tg_size)) {
                float xk = msl_scale_2e_ftz_safe(in_dt[k * T + ulong(t)], s1, s2, -e_exp);
                float ut = msl_sanitize_f32(u_tilde_j[k * ulong(R) + ulong(r)]);
                acc = msl_dd_add(acc, msl_two_prod(ut, xk));
            }
            float2 tot = msl_tg_reduce_sum_dd(acc, s_red, tid, tg_size);
            if (tid == 0u) {
                s_coeff_hi[r] = msl_sanitize_f32(tot.x);
                s_coeff_lo[r] = msl_sanitize_f32(tot.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Pass 2: out[d, t] = 2^e * (in_s[d, t] - sum_r U_j[d, r] * coeff[r]) */
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_fast<1u>(
                in_dt[idx], u_j + d * ulong(R), s_coeff_hi, s_coeff_lo, R, 0u, s1, s2, inv_s1, inv_s2, e_exp
            );
        }
    } else {
        /* Exact MslDdExp Path: 100% FTZ-immune & overflow-free */
        for (uint r = 0u; r < R; ++r) {
            MslDdExp acc; acc.v = float2(0.0f, 0.0f); acc.e = 0;
            for (ulong k = ulong(tid); k < D; k += ulong(tg_size)) {
                acc = msl_dd_exp_add(acc, msl_dd_exp_mul_f32(u_tilde_j[k * ulong(R) + ulong(r)], in_dt[k * T + ulong(t)]));
            }
            MslDdExp tot = msl_tg_reduce_sum_dd_exp(acc, s_red, s_red_lo, s_red_e, tid, tg_size);
            if (tid == 0u) {
                s_coeff_hi[r] = tot.v.x;
                s_coeff_lo[r] = tot.v.y;
                s_coeff_e[r]  = short(tot.e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_dd_exp<1u>(
                in_dt[idx], u_j + d * ulong(R), s_coeff_hi, s_coeff_lo, s_coeff_e, R, 0u
            );
        }
    }
}

/* ============================================================================
 * 13. P4: 3D Spectral-Tucker SCARNDv1 & SZR6 v2 (14-Dtype) Zero-Copy GPU Kernels
 *     Algebraic FTZ/Overflow Proof for Fast 48-bit DD Path:
 *       - HUGE = 2^+16 (0x47800000u), TINY = 2^-40 (0x2B800000u), FALLBACK = 2^-40.
 *       - When !HUGE && !TINY: every nonzero factor in [2^-40, 2^+16] is an exact
 *         multiple of 2^-63 -> every product & fma tail is an exact multiple of
 *         2^-126 (ZERO FTZ under arbitrary cancellation) and |sum| <= 2048*2^32 = 2^43
 *         (ZERO overflow).
 *       - When !HUGE && TINY && |res_fast| >= 2^-40: every FTZ-dropped term is
 *         <= 2^+16 * 2^-126 = 2^-110 -> total error over <= 2048 terms <= 2^-99
 *         <= 2^-59 * |res_fast| (< 1/64 binary64 ULP).
 *       - Otherwise exact MslDdExp fallback executes (0-ULP FTZ-immune & overflow-free).
 * ============================================================================ */

#define SCAR_MSL_ND_HUGE_MAG_BITS      0x47800000u /* 2^+16 = 65536.0f */
#define SCAR_MSL_ND_TINY_MAG_BITS      0x2B800000u /* 2^-40 */
#define SCAR_MSL_ND_FALLBACK_MAG_BITS  0x2B800000u /* 2^-40 */
#define SCAR_MSL_ND_FLAG_HUGE          1u
#define SCAR_MSL_ND_FLAG_TINY          2u

inline uint msl_nd_range_flags_f32(float v) {
    uint mag = as_type<uint>(v) & 0x7FFFFFFFu;
    return ((mag > SCAR_MSL_ND_HUGE_MAG_BITS) ? SCAR_MSL_ND_FLAG_HUGE : 0u) |
           ((mag != 0u && mag < SCAR_MSL_ND_TINY_MAG_BITS) ? SCAR_MSL_ND_FLAG_TINY : 0u);
}

inline bool msl_nd_needs_dd_exp_fallback(uint flags, float res_fast) {
    if ((flags & SCAR_MSL_ND_FLAG_HUGE) != 0u) return true;
    if ((flags & SCAR_MSL_ND_FLAG_TINY) == 0u) return false;
    return (as_type<uint>(res_fast) & 0x7FFFFFFFu) < SCAR_MSL_ND_FALLBACK_MAG_BITS;
}

/* 3D Tucker Synthesis: dst[t, m] = zf[m] ? 0.0f : clamp(sum_{k=0}^{k_spec-1} U_spec[t, k] * emap[k, m])
 * Grid: ((m_spatial + 127) / 128, (d0 + 7) / 8, 1), TG: (128, 1, 1). 1 KiB TG SRAM! */
kernel void scar_metal_nd_synth_3d_kernel(
    device const uchar* blob            [[buffer(0)]], /* SCARNDv1 container bytes */
    device const float* emap            [[buffer(1)]], /* [k_spec, m_spatial] decoded 2D eigenmaps */
    device float*       dst_3d          [[buffer(2)]], /* [d0, m_spatial] */
    constant ScarMslNdSynthParams& P    [[buffer(3)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_ND_TILE_M) return;
    ulong m_sp = ulong(P.m_spatial);
    uint  d0   = P.d0;
    uint  k_sp = P.k_spec;
    ulong m    = (ulong(tg_id.x) << SCAR_ND_TILE_M_SHIFT) + ulong(tid);
    uint  t0   = tg_id.y << SCAR_ND_TILE_T_SHIFT;
    bool  valid_m = (m < m_sp);

    bool is_zf = false;
    if (valid_m && (P.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) {
        device const ulong* zf = (device const ulong*)(blob + P.zfiber_offset);
        is_zf = (((zf[m >> 6] >> (m & 63UL)) & 1UL) != 0UL);
    }
    bool is_nf = false;
    if (valid_m && (P.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) {
        device const ulong* nf = (device const ulong*)(blob + P.nan_fiber_offset);
        is_nf = (((nf[m >> 6] >> (m & 63UL)) & 1UL) != 0UL);
    }
    bool skip_tucker = is_zf || is_nf;

    device const float* u_spec = (device const float*)(blob + P.u_spec_offset);
    threadgroup float s_u[SCAR_ND_TILE_T][SCAR_ND_K_TILE];
    threadgroup uint  s_u_flags[SCAR_ND_TILE_T];

    float2 acc_fast[SCAR_ND_TILE_T];
    for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) acc_fast[r] = float2(0.0f, 0.0f);
    uint u_flags_seen = 0u;
    uint e_flags_seen = 0u;

    for (uint k0 = 0u; k0 < k_sp; k0 += SCAR_ND_K_TILE) {
        uint k_tile = min(SCAR_ND_K_TILE, k_sp - k0);
        uint rr0 = tid >> 5;       /* 0..3 */
        uint kk  = tid & 31u;      /* 0..31 */
        uint r0  = rr0;
        uint r1  = rr0 + 4u;
        float uv0 = (t0 + r0 < d0 && kk < k_tile)
            ? msl_sanitize_f32(u_spec[ulong(t0 + r0) * ulong(k_sp) + ulong(k0 + kk)])
            : 0.0f;
        float uv1 = (t0 + r1 < d0 && kk < k_tile)
            ? msl_sanitize_f32(u_spec[ulong(t0 + r1) * ulong(k_sp) + ulong(k0 + kk)])
            : 0.0f;
        s_u[r0][kk] = uv0;
        s_u[r1][kk] = uv1;
        uint sg_f0 = simd_or(msl_nd_range_flags_f32(uv0));
        uint sg_f1 = simd_or(msl_nd_range_flags_f32(uv1));
        if (kk == 0u) {
            s_u_flags[r0] = sg_f0;
            s_u_flags[r1] = sg_f1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_m && !skip_tucker) {
            u_flags_seen |= s_u_flags[0] | s_u_flags[1] | s_u_flags[2] | s_u_flags[3] |
                            s_u_flags[4] | s_u_flags[5] | s_u_flags[6] | s_u_flags[7];
            for (uint k = 0u; k < k_tile; ++k) {
                float ek = msl_sanitize_f32(emap[ulong(k0 + k) * m_sp + m]);
                e_flags_seen |= msl_nd_range_flags_f32(ek);
                for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
                    acc_fast[r] = msl_dd_add(acc_fast[r], msl_two_prod(s_u[r][k], ek));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_m) {
        device uint* dst_u = (device uint*)dst_3d;
        uint all_flags = u_flags_seen | e_flags_seen;
        bool has_popcnt_nan = ((P.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) && (P.nan_active_cnt > 0u);
        for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
            uint t = t0 + r;
            if (t >= d0) break;
            ulong flat_idx = ulong(t) * m_sp + m;
            uint bits = 0u;
            if (is_nf) {
                bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (!is_zf) {
                bool is_vox_nan = false;
                if (has_popcnt_nan) {
                    ulong nm_w = msl_popcnt_lookup(blob, P.nan_popcnt_offset, P.nan_dir_words, P.nan_active_cnt, uint(flat_idx >> 6));
                    is_vox_nan = (((nm_w >> (flat_idx & 63UL)) & 1UL) != 0UL);
                }
                if (is_vox_nan) {
                    bits = SCAR_IEEE_F32_QNAN_BITS;
                } else {
                    float res_fast = msl_sanitize_f32(acc_fast[r].x + acc_fast[r].y);
                    if (msl_nd_needs_dd_exp_fallback(all_flags, res_fast)) {
                        MslDdExp acc_e;
                        acc_e.v = float2(0.0f, 0.0f);
                        acc_e.e = 0;
                        ulong u_base = ulong(t) * ulong(k_sp);
                        for (uint k = 0u; k < k_sp; ++k) {
                            acc_e = msl_dd_exp_add(acc_e, msl_dd_exp_mul_f32(u_spec[u_base + ulong(k)], emap[ulong(k) * m_sp + m]));
                        }
                        bits = msl_dd_exp_to_f32_bits(acc_e);
                    } else {
                        bits = as_type<uint>(res_fast);
                    }
                }
            }
            dst_u[flat_idx] = bits;
        }
    }
}

/* Bit-exact 3D spike overlay (preserves sNaN/qNaN/-NaN/+-Inf/-0.0f via ScarMslNd3DSpike) */
kernel void scar_metal_nd_apply_spikes3d_kernel(
    device const uchar* blob            [[buffer(0)]],
    device uint*        dst_3d_u32      [[buffer(1)]],
    constant ScarMslNdSynthParams& P    [[buffer(2)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.num_3d_spikes) return;
    device const ScarMslNd3DSpike* sp = (device const ScarMslNd3DSpike*)(blob + P.spikes3d_offset);
    ScarMslNd3DSpike e = sp[gid];
    ulong total = ulong(P.d0) * ulong(P.m_spatial);
    if (ulong(e.flat_idx) < total) {
        dst_3d_u32[e.flat_idx] = e.exact_bits;
    }
}

/* 3D Tucker Spectral Projection: out_emap[k, m] = clamp(sum_{t=0}^{d0-1} U_spec[t, k] * work_3d[t, m])
 * Grid: ((m_spatial + 127) / 128, (k_spec + 7) / 8, 1), TG: (128, 1, 1). 1 KiB TG SRAM! */
kernel void scar_metal_nd_project_3d_kernel(
    device const float* work_3d         [[buffer(0)]], /* [d0, m_spatial] */
    device const float* u_spec          [[buffer(1)]], /* [d0, k_spec] */
    device float*       out_emap        [[buffer(2)]], /* [k_spec, m_spatial] */
    constant ScarMslNdProjParams& P     [[buffer(3)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_ND_TILE_M) return;
    ulong m_sp = ulong(P.m_spatial);
    uint  d0   = P.d0;
    uint  k_sp = P.k_spec;
    ulong m    = (ulong(tg_id.x) << SCAR_ND_TILE_M_SHIFT) + ulong(tid);
    uint  k0   = tg_id.y << SCAR_ND_TILE_T_SHIFT;
    bool  valid_m = (m < m_sp);

    threadgroup float s_u[SCAR_ND_K_TILE][SCAR_ND_TILE_T];
    threadgroup uint  s_u_flags[4];

    float2 acc_fast[SCAR_ND_TILE_T];
    for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) acc_fast[r] = float2(0.0f, 0.0f);
    uint u_flags_seen = 0u;
    uint w_flags_seen = 0u;

    for (uint t0 = 0u; t0 < d0; t0 += SCAR_ND_K_TILE) {
        uint t_tile = min(SCAR_ND_K_TILE, d0 - t0);
        uint sg_id = tid >> 5;
        uint lane  = tid & 31u;
        uint loc_f = 0u;
        for (uint idx = tid; idx < SCAR_ND_K_TILE * SCAR_ND_TILE_T; idx += SCAR_ND_TILE_M) {
            uint tt = idx >> SCAR_ND_TILE_T_SHIFT;
            uint kr = idx & (SCAR_ND_TILE_T - 1u);
            float uv = (tt < t_tile && k0 + kr < k_sp)
                ? msl_sanitize_f32(u_spec[ulong(t0 + tt) * ulong(k_sp) + ulong(k0 + kr)])
                : 0.0f;
            s_u[tt][kr] = uv;
            loc_f |= msl_nd_range_flags_f32(uv);
        }
        uint sg_f = simd_or(loc_f);
        if (lane == 0u) s_u_flags[sg_id] = sg_f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_m) {
            u_flags_seen |= s_u_flags[0] | s_u_flags[1] | s_u_flags[2] | s_u_flags[3];
            for (uint tt = 0u; tt < t_tile; ++tt) {
                float wt = msl_sanitize_f32(work_3d[ulong(t0 + tt) * m_sp + m]);
                w_flags_seen |= msl_nd_range_flags_f32(wt);
                for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
                    acc_fast[r] = msl_dd_add(acc_fast[r], msl_two_prod(s_u[tt][r], wt));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_m) {
        device uint* dst_u = (device uint*)out_emap;
        uint all_flags = u_flags_seen | w_flags_seen;
        for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
            uint k = k0 + r;
            if (k >= k_sp) break;
            float res_fast = msl_sanitize_f32(acc_fast[r].x + acc_fast[r].y);
            uint  bits;
            if (msl_nd_needs_dd_exp_fallback(all_flags, res_fast)) {
                MslDdExp acc_e;
                acc_e.v = float2(0.0f, 0.0f);
                acc_e.e = 0;
                for (uint t = 0u; t < d0; ++t) {
                    acc_e = msl_dd_exp_add(acc_e, msl_dd_exp_mul_f32(u_spec[ulong(t) * ulong(k_sp) + ulong(k)], work_3d[ulong(t) * m_sp + m]));
                }
                bits = msl_dd_exp_to_f32_bits(acc_e);
            } else {
                bits = as_type<uint>(res_fast);
            }
            dst_u[ulong(k) * m_sp + m] = bits;
        }
    }
}

/* Single-source width-based scalar store (reuses scar_core_zarr_dtype_natural_align + scar_core_maybe_bswap*) */
inline void msl_szr6_store_scalar(device uchar* dst_u8, ulong elem_slot, uint align_b, ulong val, int be) {
    if (align_b == 1u) {
        dst_u8[elem_slot] = uchar(val & 0xFFUL);
    } else if (align_b == 2u) {
        ((device ushort*)dst_u8)[elem_slot] = ushort(scar_core_maybe_bswap16_u32(uint(val), be));
    } else if (align_b == 4u) {
        ((device uint*)dst_u8)[elem_slot] = scar_core_maybe_bswap32(uint(val), be);
    } else if (align_b == 8u) {
        ((device ulong*)dst_u8)[elem_slot] = scar_core_maybe_bswap64(val, be);
    }
}

/* SZR6 v2 14-Dtype Unpack (handles RAW_CHUNK LE->LE/BE and decoded f32_rec -> all 14 dtypes LE/BE) */
kernel void scar_metal_szr6_v2_unpack_kernel(
    device const uchar* src_blob        [[buffer(0)]], /* Full SZR6 v2 bytes (for RAW_CHUNK) */
    device const uint*  f32_rec_u32     [[buffer(1)]], /* Decoded float32 bit patterns (dummy if RAW_CHUNK) */
    device uchar*       dst_u8          [[buffer(2)]], /* Naturally aligned contiguous output */
    constant ScarMslSzr6UnpackParams& P [[buffer(3)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.numel) return;
    uint dt      = P.dtype_u32;
    int  be      = (P.dst_big_endian != 0u) ? 1 : 0;
    uint align_b = scar_core_zarr_dtype_natural_align(dt);
    uint n_parts = (scar_core_zarr_dtype_is_complex(dt) != 0) ? 2u : 1u;

    if ((P.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u) {
        device const uchar* raw_p = src_blob + P.raw_pay_offset;
        for (uint part = 0u; part < n_parts; ++part) {
            ulong slot = ulong(gid) * ulong(n_parts) + ulong(part);
            ulong v = 0UL;
            if (align_b == 1u)      v = ulong(raw_p[slot]);
            else if (align_b == 2u) v = ulong(((device const ushort*)raw_p)[slot]);
            else if (align_b == 4u) v = ulong(((device const uint*)raw_p)[slot]);
            else if (align_b == 8u) v = ((device const ulong*)raw_p)[slot];
            msl_szr6_store_scalar(dst_u8, slot, align_b, v, be);
        }
        return;
    }

    int eff_exp2 = ((P.zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? P.f64_exp2_val : 0;
    if (scar_core_zarr_dtype_is_int(dt) != 0) {
        ulong u = scar_core_f32_exp2_to_u64_modular_pred(as_type<float>(f32_rec_u32[gid]), eff_exp2, dt);
        if (dt == SCAR_ZARR_DT_BOOL) u = (u != 0UL) ? 1UL : 0UL;
        msl_szr6_store_scalar(dst_u8, ulong(gid), align_b, u, be);
        return;
    }

    for (uint part = 0u; part < n_parts; ++part) {
        ulong slot = ulong(gid) * ulong(n_parts) + ulong(part);
        uint  fb   = f32_rec_u32[slot];
        ulong out_v = 0UL;
        if (dt == SCAR_ZARR_DT_F16) {
            out_v = ulong(scar_core_f32_to_f16_bits(as_type<float>(fb)));
        } else if (dt == SCAR_ZARR_DT_F32 || dt == SCAR_ZARR_DT_C64) {
            out_v = ulong(fb);
        } else if (dt == SCAR_ZARR_DT_F64 || dt == SCAR_ZARR_DT_C128) {
            out_v = scar_core_f32_ldexp_to_f64_bits(as_type<float>(fb), eff_exp2, 1);
        }
        msl_szr6_store_scalar(dst_u8, slot, align_b, out_v, be);
    }
}

/* SZR6 v2 Parallel Patch Overlay (EXACT_ELEM_U64 modular delta + F64_PATCH exact overwrite) */
kernel void scar_metal_szr6_v2_apply_patches_kernel(
    device const uchar* src_blob        [[buffer(0)]],
    device uchar*       dst_u8          [[buffer(1)]],
    constant ScarMslSzr6UnpackParams& P [[buffer(2)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.num_patches) return;
    device const ScarMslZarrPatchEntryU64* patches = (device const ScarMslZarrPatchEntryU64*)(src_blob + P.patch_offset);
    ScarMslZarrPatchEntryU64 pe = patches[gid];
    uint  ei      = pe.elem_idx;
    ulong payload = pe.payload_u64;
    uint  dt      = P.dtype_u32;
    int   be      = (P.dst_big_endian != 0u) ? 1 : 0;
    uint  align_b = scar_core_zarr_dtype_natural_align(dt);
    ulong f_lim   = (scar_core_zarr_dtype_is_complex(dt) != 0) ? (ulong(P.numel) * 2UL) : ulong(P.numel);

    if ((P.zflags & SCAR_ZND_FLAG_EXACT_ELEM_U64) != 0u) {
        if (ulong(ei) >= ulong(P.numel)) return;
        ulong cur = 0UL;
        if (align_b == 1u) {
            cur = (dt == SCAR_ZARR_DT_BOOL) ? ((dst_u8[ei] != uchar(0u)) ? 1UL : 0UL) : ulong(dst_u8[ei]);
        } else if (align_b == 2u) {
            cur = ulong(scar_core_maybe_bswap16_u32(uint(((device ushort*)dst_u8)[ei]), be));
        } else if (align_b == 4u) {
            cur = ulong(scar_core_maybe_bswap32(((device uint*)dst_u8)[ei], be));
        } else if (align_b == 8u) {
            cur = scar_core_maybe_bswap64(((device ulong*)dst_u8)[ei], be);
        }
        ulong res = cur + payload;
        if (dt == SCAR_ZARR_DT_BOOL) res = (res != 0UL) ? 1UL : 0UL;
        msl_szr6_store_scalar(dst_u8, ulong(ei), align_b, res, be);
    } else if ((P.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u) {
        if (ulong(ei) >= f_lim) return;
        msl_szr6_store_scalar(dst_u8, ulong(ei), align_b, payload, be);
    }
}

/* ============================================================================
 * 16. Round P5: Full End-to-End GPU Scientific Encode (SC2DSCAR v2 & SCARNDv1)
 *     FTZ-Immune IEEE-754 Total-Order Bitonic Median Infill, 600-Decade Ruiz
 *     Bilateral 2^E + FP16 Equilibration, Pad64, RecBits & 3D Spectral Gram
 * ============================================================================ */

inline uint msl_median_pair_f32_bits(uint lo_u, uint hi_u) {
    int ea = 0, eb = 0;
    float ma = msl_frexp_ieee_bits(lo_u, ea);
    float mb = msl_frexp_ieee_bits(hi_u, eb);
    MslDdExp a; a.v = float2(ma, 0.0f); a.e = ((lo_u & 0x7FFFFFFFu) != 0u) ? (ea - 1) : 0;
    MslDdExp b; b.v = float2(mb, 0.0f); b.e = ((hi_u & 0x7FFFFFFFu) != 0u) ? (eb - 1) : 0;
    return msl_dd_exp_to_f32_bits(msl_dd_exp_add(a, b));
}

/* Fused Step 1: Classify G0 / zmask / nzero / nanmask + Local Bitonic Median Infill + Row/Col Amax (64T/TG) */
kernel void scar_metal_sci2d_enc_classify_infill_amax_kernel(
    device const uint*                 src_u32       [[buffer(0)]],
    device uint*                       x_work_u32    [[buffer(1)]],
    device uchar*                      block_is_g0   [[buffer(2)]],
    device ulong*                      block_zmask   [[buffer(3)]],
    device ulong*                      block_nzero   [[buffer(4)]],
    device ulong*                      block_nan     [[buffer(5)]],
    device atomic_uint*                row_amax_u32  [[buffer(6)]],
    device atomic_uint*                col_amax_u32  [[buffer(7)]],
    device atomic_uint*                meta_counts   [[buffer(8)]], /* [3]: {partial_z, neg_zero, nan} */
    constant ScarMslSci2DEncPrepParams& P            [[buffer(9)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup ulong s_zm[2];
    threadgroup ulong s_nzm[2];
    threadgroup ulong s_nm[2];
    threadgroup uint  s_nz[2];
    threadgroup uint  s_sort[64];
    threadgroup uint  s_ured[4];

    const uint simd_id = tid >> 5;
    const uint lane    = tid & 31u;

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        ulong idx  = ulong(r) * ulong(P.cols) + ulong(c0 + tid);

        uint raw_b = (tid < valid) ? src_u32[idx] : 0u;
        uint abs_b = raw_b & 0x7FFFFFFFu;
        bool in_v  = (tid < valid);
        bool is_pz = in_v && (raw_b == 0x00000000u);
        bool is_nz0= in_v && (raw_b == SCAR_IEEE_F32_NEG_ZERO_BITS);
        bool is_zm = is_pz || is_nz0;
        bool is_nm = in_v && (abs_b > 0x7F800000u);
        bool is_inf= in_v && (abs_b == 0x7F800000u);
        bool is_fin_nz = in_v && !is_zm && !is_nm && !is_inf;

        uint lo_zm  = simd_or((simd_id == 0u && is_zm)  ? (1u << lane) : 0u);
        uint hi_zm  = simd_or((simd_id == 1u && is_zm)  ? (1u << lane) : 0u);
        uint lo_nzm = simd_or((simd_id == 0u && is_nz0) ? (1u << lane) : 0u);
        uint hi_nzm = simd_or((simd_id == 1u && is_nz0) ? (1u << lane) : 0u);
        uint lo_nm  = simd_or((simd_id == 0u && is_nm)  ? (1u << lane) : 0u);
        uint hi_nm  = simd_or((simd_id == 1u && is_nm)  ? (1u << lane) : 0u);
        uint nzc_s  = simd_sum(is_fin_nz ? 1u : 0u);

        if (lane == 0u) {
            s_zm[simd_id]  = (simd_id == 0u) ? ulong(lo_zm)  : (ulong(hi_zm)  << 32);
            s_nzm[simd_id] = (simd_id == 0u) ? ulong(lo_nzm) : (ulong(hi_nzm) << 32);
            s_nm[simd_id]  = (simd_id == 0u) ? ulong(lo_nm)  : (ulong(hi_nm)  << 32);
            s_nz[simd_id]  = nzc_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong zm     = s_zm[0]  | s_zm[1];
        ulong nzm    = s_nzm[0] | s_nzm[1];
        ulong nm     = s_nm[0]  | s_nm[1];
        uint  nz_cnt = s_nz[0]  + s_nz[1];

        uchar is_g0 = (nz_cnt == 0u) ? uchar(1u) : uchar(0u);
        ulong eff_zm  = (is_g0 == 0u && P.preserve_exact_zeros != 0u) ? zm : 0UL;
        ulong eff_nzm = (is_g0 != 0u || eff_zm != 0UL) ? nzm : 0UL;
        ulong infill_mask = (is_g0 == 0u) ? (eff_zm | nm) : 0UL;

        uint w_bits = is_fin_nz ? raw_b : 0u;
        if (infill_mask != 0UL) {
            /* 6-stage bitonic sort over exact IEEE-754 total-order uint keys (FTZ-immune!) */
            s_sort[tid] = is_fin_nz ? scar_core_f32_bits_to_total_order(raw_b) : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k_sz = 2u; k_sz <= 64u; k_sz <<= 1) {
                for (uint j_st = k_sz >> 1; j_st > 0u; j_st >>= 1) {
                    uint ixj = tid ^ j_st;
                    if (ixj > tid) {
                        uint a = s_sort[tid];
                        uint b = s_sort[ixj];
                        bool asc = ((tid & k_sz) == 0u);
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_sort[tid] = b;
                            s_sort[ixj] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            uint fill_b = 0u;
            if ((nz_cnt & 1u) != 0u) {
                fill_b = scar_core_total_order_to_f32_bits(s_sort[nz_cnt >> 1]);
            } else {
                uint lo_b = scar_core_total_order_to_f32_bits(s_sort[(nz_cnt >> 1) - 1u]);
                uint hi_b = scar_core_total_order_to_f32_bits(s_sort[nz_cnt >> 1]);
                fill_b = msl_median_pair_f32_bits(lo_b, hi_b);
            }
            if (in_v && (((infill_mask >> tid) & 1UL) != 0UL)) {
                w_bits = fill_b;
            }
        }

        if (in_v) {
            x_work_u32[idx] = w_bits;
        }
        uint w_abs = in_v ? (w_bits & 0x7FFFFFFFu) : 0u;
        uint row_blk_max = msl_tg_reduce_max_uint(w_abs, s_ured, tid, 64u);
        if (tid == 0u) {
            block_is_g0[blk] = is_g0;
            block_zmask[blk] = eff_zm;
            block_nzero[blk] = eff_nzm;
            block_nan[blk]   = nm;
            if (eff_zm != 0UL)  atomic_fetch_add_explicit(&meta_counts[0], 1u, memory_order_relaxed);
            if (eff_nzm != 0UL) atomic_fetch_add_explicit(&meta_counts[1], 1u, memory_order_relaxed);
            if (nm != 0UL)      atomic_fetch_add_explicit(&meta_counts[2], 1u, memory_order_relaxed);
            if (row_blk_max != 0u) {
                uint cur_r = atomic_load_explicit(&row_amax_u32[r], memory_order_relaxed);
                if (row_blk_max > cur_r) {
                    atomic_fetch_max_explicit(&row_amax_u32[r], row_blk_max, memory_order_relaxed);
                }
            }
        }
        if (w_abs != 0u) {
            uint c = c0 + tid;
            uint cur_c = atomic_load_explicit(&col_amax_u32[c], memory_order_relaxed);
            if (w_abs > cur_c) {
                atomic_fetch_max_explicit(&col_amax_u32[c], w_abs, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SCAR_MSL_RUIZ_KEY_EXP_BIAS   1024
#define SCAR_MSL_RUIZ_KEY_EXP_MAX    2047
#define SCAR_MSL_RUIZ_KEY_MANT_BITS  21u
#define SCAR_MSL_RUIZ_KEY_MANT_MASK  0x1FFFFFu
#define SCAR_MSL_RUIZ_KEY_F32_SHIFT  2u

/* FTZ-immune Ruiz 2^E + FP16 equilibration from normalized (m_in in [0.5, 1.0), e_in) with optional [0.25, 4.0] deadband */
inline void msl_ruiz_equilibrate_from_exp_mant(
    float m_in,
    int e_in,
    bool use_deadband,
    thread ushort& out_m_f16,
    thread short& out_exp2,
    thread float& out_m_q
) {
    if (!(m_in > 0.0f) || !scar_core_isfinite_f32(m_in)) {
        out_m_f16 = SCAR_FP16_ONE_BITS;
        out_exp2  = short(0);
        out_m_q   = 1.0f;
        return;
    }
    /* Exact [0.25, 4.0] identity deadband: 0.25 = 0.5 * 2^-1, 4.0 = 0.5 * 2^+3 */
    if (use_deadband && ((e_in >= -1 && e_in <= 2) || (e_in == 3 && m_in == 0.5f))) {
        out_m_f16 = SCAR_FP16_ONE_BITS;
        out_exp2  = short(0);
        out_m_q   = 1.0f;
        return;
    }
    float m = m_in * 2.0f; /* [1.0, 2.0) */
    int   e = e_in - 1;
    if (e < -300) { e = -300; m = 1.0f; }
    if (e >  130) { e =  130; m = 2.0f - (1.0f / 1024.0f); }
    ushort mf = scar_core_f32_to_f16_bits(m);
    if (mf >= SCAR_FP16_TWO_BITS) {
        if (e < 130) { ++e; mf = SCAR_FP16_ONE_BITS; }
        else { mf = SCAR_FP16_MAX_LT2_BITS; }
    }
    if (mf < SCAR_FP16_ONE_BITS) mf = SCAR_FP16_ONE_BITS;
    out_m_f16 = mf;
    out_exp2  = short(e);
    out_m_q   = msl_f16_to_f32(mf);
}

/* Step 2 Pass-1 Ruiz on GPU (1 TG x 256T): Zero-Sync col_first spread decision -> meta_counts[3] + Pass-1 axis */
kernel void scar_metal_sci2d_enc_ruiz_pass1_kernel(
    device const uint*                 row_amax_u32 [[buffer(0)]],
    device const uint*                 col_amax_u32 [[buffer(1)]],
    device uint*                       meta_counts  [[buffer(2)]],
    device ushort*                     row_m_f16    [[buffer(3)]],
    device short*                      row_exp2     [[buffer(4)]],
    device float*                      row_m_q      [[buffer(5)]],
    device ushort*                     col_m_f16    [[buffer(6)]],
    device short*                      col_exp2     [[buffer(7)]],
    device float*                      col_m_q      [[buffer(8)]],
    constant ScarMslSci2DEncPrepParams& P           [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_GPU_1D_BLOCK_256) return;
    threadgroup uint s_ured[8];
    threadgroup uint s_cf;

    uint r_max_loc = 0u, r_min_loc = 0x7FFFFFFFu;
    for (uint r = tid; r < P.rows; r += SCAR_GPU_1D_BLOCK_256) {
        uint v = row_amax_u32[r] & 0x7FFFFFFFu;
        if (v > 0u && v < 0x7F800000u) {
            if (v > r_max_loc) r_max_loc = v;
            if (v < r_min_loc) r_min_loc = v;
        }
    }
    uint c_max_loc = 0u, c_min_loc = 0x7FFFFFFFu;
    for (uint c = tid; c < P.cols; c += SCAR_GPU_1D_BLOCK_256) {
        uint v = col_amax_u32[c] & 0x7FFFFFFFu;
        if (v > 0u && v < 0x7F800000u) {
            if (v > c_max_loc) c_max_loc = v;
            if (v < c_min_loc) c_min_loc = v;
        }
    }
    uint r_max_u = msl_tg_reduce_max_uint(r_max_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint r_min_u = msl_tg_reduce_min_uint(r_min_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint c_max_u = msl_tg_reduce_max_uint(c_max_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint c_min_u = msl_tg_reduce_min_uint(c_min_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);

    if (tid == 0u) {
        float rm_sp = 0.5f, cm_sp = 0.5f;
        int   re_sp = 1,    ce_sp = 1;
        if (r_max_u > 0u && r_min_u < 0x7F800000u) {
            int ema = 0, emi = 0, er = 0;
            float mma = msl_frexp_ieee_bits(r_max_u, ema);
            float mmi = msl_frexp_ieee_bits(r_min_u, emi);
            rm_sp = msl_frexp_ieee_bits(as_type<uint>(mma / mmi), er);
            re_sp = ema - emi + er;
        }
        if (c_max_u > 0u && c_min_u < 0x7F800000u) {
            int ema = 0, emi = 0, er = 0;
            float mma = msl_frexp_ieee_bits(c_max_u, ema);
            float mmi = msl_frexp_ieee_bits(c_min_u, emi);
            cm_sp = msl_frexp_ieee_bits(as_type<uint>(mma / mmi), er);
            ce_sp = ema - emi + er;
        }
        int th_e = 0;
        float th_m = msl_frexp_ieee_bits(as_type<uint>(SCAR_BSCALE_SPLIT_THRESH_F32), th_e);
        bool col_gt_thr = (ce_sp > th_e) || (ce_sp == th_e && cm_sp > th_m);
        bool col_gt_row = (ce_sp > re_sp) || (ce_sp == re_sp && cm_sp > rm_sp);
        uint cf = (col_gt_thr && col_gt_row) ? 1u : 0u;
        meta_counts[3] = cf;
        s_cf = cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_cf != 0u) {
        for (uint c = tid; c < P.cols; c += SCAR_GPU_1D_BLOCK_256) {
            int ec = 0;
            float mc = msl_frexp_ieee_bits(col_amax_u32[c] & 0x7FFFFFFFu, ec);
            ushort mf; short ef; float mq;
            msl_ruiz_equilibrate_from_exp_mant(mc, ec, false, mf, ef, mq);
            col_m_f16[c] = mf; col_exp2[c] = ef; col_m_q[c] = mq;
        }
    } else {
        for (uint r = tid; r < P.rows; r += SCAR_GPU_1D_BLOCK_256) {
            int er = 0;
            float mr = msl_frexp_ieee_bits(row_amax_u32[r] & 0x7FFFFFFFu, er);
            ushort mf; short ef; float mq;
            msl_ruiz_equilibrate_from_exp_mant(mr, er, false, mf, ef, mq);
            row_m_f16[r] = mf; row_exp2[r] = ef; row_m_q[r] = mq;
        }
    }
}

/* Step 2 Pass-2 Ruiz Scaled Axis Amax (600-decade FTZ-immune monotonic 32-bit key, Zero-Sync GPU col_first) */
kernel void scar_metal_sci2d_enc_ruiz_pass2_amax_kernel(
    device const uint*                 x_work_u32   [[buffer(0)]],
    device const float*                row_m_q      [[buffer(1)]],
    device const short*                row_exp2     [[buffer(2)]],
    device const uint*                 row_amax_u32 [[buffer(3)]],
    device const float*                col_m_q      [[buffer(4)]],
    device const short*                col_exp2     [[buffer(5)]],
    device const uint*                 col_amax_u32 [[buffer(6)]],
    device const uint*                 meta_counts  [[buffer(7)]],
    device atomic_uint*                axis2_amax_enc [[buffer(8)]],
    constant ScarMslSci2DEncPrepParams& P           [[buffer(9)]],
    uint gid     [[thread_position_in_grid]],
    uint gstride [[threads_per_grid]]
) {
    uint col_first = meta_counts[3];
    ulong numel = ulong(P.rows) * ulong(P.cols);
    for (ulong idx = ulong(gid); idx < numel; idx += ulong(gstride)) {
        uint w_u = x_work_u32[idx];
        uint abs_u = w_u & 0x7FFFFFFFu;
        if (abs_u == 0u || abs_u >= 0x7F800000u) continue;

        uint r = uint(idx / ulong(P.cols));
        uint c = uint(idx - ulong(r) * ulong(P.cols));
        uint a1 = (col_first != 0u) ? c : r;
        uint a2 = (col_first != 0u) ? r : c;
        uint a1_amax = (col_first != 0u) ? col_amax_u32[a1] : row_amax_u32[a1];
        if (a1_amax == 0u) continue;

        float a1_mq = (col_first != 0u) ? col_m_q[a1] : row_m_q[a1];
        int   a1_e2 = int((col_first != 0u) ? col_exp2[a1] : row_exp2[a1]);
        int ew = 0, er = 0;
        float mw = msl_frexp_ieee_bits(abs_u, ew);
        float rat = mw / a1_mq;
        float mr = msl_frexp_ieee_bits(as_type<uint>(rat), er);
        int e_tot = ew - a1_e2 + er;
        int e_bias = clamp(e_tot + SCAR_MSL_RUIZ_KEY_EXP_BIAS, 1, SCAR_MSL_RUIZ_KEY_EXP_MAX);
        uint m21 = (as_type<uint>(mr) & 0x007FFFFFu) >> SCAR_MSL_RUIZ_KEY_F32_SHIFT;
        uint enc = (uint(e_bias) << SCAR_MSL_RUIZ_KEY_MANT_BITS) | m21;

        uint cur = atomic_load_explicit(&axis2_amax_enc[a2], memory_order_relaxed);
        if (enc > cur) {
            atomic_fetch_max_explicit(&axis2_amax_enc[a2], enc, memory_order_relaxed);
        }
    }
}

/* Step 2 Pass-2 Finalize on GPU (1 TG x 256T): Zero-Sync decode 32-bit key + deadband [0.25, 4.0] */
kernel void scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel(
    device const uint*                 axis2_amax_enc [[buffer(0)]],
    device const uint*                 meta_counts    [[buffer(1)]],
    device ushort*                     row_m_f16      [[buffer(2)]],
    device short*                      row_exp2       [[buffer(3)]],
    device float*                      row_m_q        [[buffer(4)]],
    device ushort*                     col_m_f16      [[buffer(5)]],
    device short*                      col_exp2       [[buffer(6)]],
    device float*                      col_m_q        [[buffer(7)]],
    constant ScarMslSci2DEncPrepParams& P             [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_GPU_1D_BLOCK_256) return;
    uint col_first = meta_counts[3];
    uint n_a2 = (col_first != 0u) ? P.rows : P.cols;
    for (uint a2 = tid; a2 < n_a2; a2 += SCAR_GPU_1D_BLOCK_256) {
        uint enc = axis2_amax_enc[a2];
        float ma = 0.0f;
        int   ea = 0;
        if (enc != 0u) {
            ea = int(enc >> SCAR_MSL_RUIZ_KEY_MANT_BITS) - SCAR_MSL_RUIZ_KEY_EXP_BIAS;
            uint m23 = (enc & SCAR_MSL_RUIZ_KEY_MANT_MASK) << SCAR_MSL_RUIZ_KEY_F32_SHIFT;
            ma = as_type<float>(0x3F000000u | m23);
        }
        ushort mf; short ef; float mq;
        msl_ruiz_equilibrate_from_exp_mant(ma, ea, col_first != 0u, mf, ef, mq);
        if (col_first != 0u) {
            row_m_f16[a2] = mf; row_exp2[a2] = ef; row_m_q[a2] = mq;
        } else {
            col_m_f16[a2] = mf; col_exp2[a2] = ef; col_m_q[a2] = mq;
        }
    }
}

/* Step 2 Apply Bilateral Ruiz 2^E + FP16 Directly into Padded [num_blocks * 64] Buffer (0 host repacking!)
 * Also applies mean tail-padding for valid < 64 & masked lanes, computes per-block FP16 DC mean,
 * and atomically accumulates scale-invariant Q8 auto-gate stats into meta_counts[4..6]. */
kernel void scar_metal_sci2d_enc_ruiz_apply_pad64_kernel(
    device const uint*                 x_work_u32       [[buffer(0)]],
    device const uchar*                block_is_g0      [[buffer(1)]],
    device const ulong*                block_zmask      [[buffer(2)]],
    device const ulong*                block_nan        [[buffer(3)]],
    device const float*                row_m_q          [[buffer(4)]],
    device const short*                row_exp2         [[buffer(5)]],
    device const uint*                 row_amax_u32     [[buffer(6)]],
    device const float*                col_m_q          [[buffer(7)]],
    device const short*                col_exp2         [[buffer(8)]],
    device const uint*                 col_amax_u32     [[buffer(9)]],
    device uint*                       out_blk64_u      [[buffer(10)]],
    device ushort*                     out_blk_means    [[buffer(11)]],
    device atomic_uint*                meta_counts      [[buffer(12)]],
    constant ScarMslSci2DEncPrepParams& P               [[buffer(13)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup float s_eq[64];
    threadgroup float s_sum[64];
    threadgroup float s_tot[64];
    threadgroup uint  s_cnt[64];

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        bool is_g0 = (block_is_g0[blk] != 0u);
        ulong skip = is_g0 ? ~0UL : (block_zmask[blk] | block_nan[blk]);
        bool active_lane = (!is_g0 && tid < valid && (((skip >> tid) & 1UL) == 0UL));

        float eq_v = 0.0f;
        if (active_lane && row_amax_u32[r] != 0u) {
            uint c = c0 + tid;
            if (col_amax_u32[c] != 0u) {
                uint w_u = x_work_u32[ulong(r) * ulong(P.cols) + ulong(c)];
                if ((w_u & 0x7FFFFFFFu) != 0u) {
                    int ew = 0;
                    float mw = msl_frexp_ieee_bits(w_u, ew);
                    float q  = mw / (row_m_q[r] * col_m_q[c]);
                    int tot_e = int(row_exp2[r]) + int(col_exp2[c]);
                    eq_v = msl_ldexp_2e_ftz_safe(q, ew - tot_e);
                }
            }
        }
        s_eq[tid]  = eq_v;
        s_sum[tid] = active_lane ? eq_v : 0.0f;
        s_tot[tid] = active_lane ? (eq_v * eq_v) : 0.0f;
        s_cnt[tid] = active_lane ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_sum[tid] += s_sum[tid + stride];
                s_tot[tid] += s_tot[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint cnt = s_cnt[0];
        float mu_f = (cnt > 0u) ? msl_sanitize_f32(s_sum[0] / float(cnt)) : 0.0f;
        float out_v = active_lane ? s_eq[tid] : (is_g0 ? 0.0f : mu_f);
        out_blk64_u[ulong(blk) * 64UL + tid] = as_type<uint>(out_v);

        if (tid == 0u) {
            ushort mu_h = ushort(0u);
            if (!is_g0 && cnt > 0u && P.allow_block_mean != 0u) {
                uint h32 = scar_core_sci2d_quant_mean_f16_f32(mu_f);
                atomic_fetch_add_explicit(&meta_counts[5], 1u, memory_order_relaxed);
                uint q8 = 0u;
                int dc_ok = scar_core_sci2d_blkmean_eval_dc_f32(s_sum[0], s_tot[0], cnt, h32, &q8);
                if (q8 > 0u) {
                    /* Exact 64-bit atomic carry accumulation into (meta_counts[4] lo32, meta_counts[6] hi32) */
                    uint old_lo = atomic_fetch_add_explicit(&meta_counts[4], q8, memory_order_relaxed);
                    if (old_lo > (0xFFFFFFFFu - q8)) {
                        atomic_fetch_add_explicit(&meta_counts[6], 1u, memory_order_relaxed);
                    }
                }
                mu_h = (dc_ok != 0) ? ushort(h32) : ushort(0u);
            }
            out_blk_means[blk] = mu_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Step 2b Zero-Sync Auto-Gated Block-64 DC Centering (runs in the same command buffer!) */
kernel void scar_metal_sci2d_enc_center_blk64_kernel(
    device const uchar*                block_is_g0      [[buffer(0)]],
    device const ulong*                block_zmask      [[buffer(1)]],
    device const ulong*                block_nan        [[buffer(2)]],
    device uint*                       io_blk64_u       [[buffer(3)]],
    device ushort*                     io_blk_means     [[buffer(4)]],
    device uint*                       meta_counts      [[buffer(5)]],
    constant ScarMslSci2DEncPrepParams& P               [[buffer(6)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    ulong dc_q8_sum64 = (ulong(meta_counts[6]) << 32) | ulong(meta_counts[4]);
    bool do_mean = (P.allow_block_mean != 0u &&
                    scar_core_sci2d_blkmean_q8_gate_passes_u64(dc_q8_sum64, ulong(meta_counts[5])) != 0);
    if (tg_pos == 0u && tid == 0u) {
        meta_counts[7] = do_mean ? 1u : 0u;
    }
    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        if (!do_mean) {
            if (tid == 0u) io_blk_means[blk] = ushort(0u);
            continue;
        }
        if (block_is_g0[blk] != 0u) {
            if (tid == 0u) io_blk_means[blk] = ushort(0u);
            continue;
        }
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        ulong skip = block_zmask[blk] | block_nan[blk];
        bool active_lane = (tid < valid && (((skip >> tid) & 1UL) == 0UL));
        float mu_q = scar_core_f16_bits_to_f32(uint(io_blk_means[blk]));
        float v = active_lane ? msl_sanitize_f32(as_type<float>(io_blk64_u[ulong(blk) * 64UL + tid]) - mu_q) : 0.0f;
        io_blk64_u[ulong(blk) * 64UL + tid] = as_type<uint>(v);
    }
}

/* Step 5 Reconstruct Exact IEEE-754 rec_bits Directly from (codes, scales, block_means, LUT, signs64, deq) —
 * 100% immune to FP32 subnormal truncation & 0-ULP bit-identical to CPU/CUDA/Metal decoders! */
kernel void scar_metal_sci2d_enc_rec_bits_kernel(
    device const uchar*               codes_u8    [[buffer(0)]],
    device const uint*                scales_u32  [[buffer(1)]],
    device const ushort*              blk_means   [[buffer(2)]],
    device const uint*                meta_counts [[buffer(3)]],
    device const float*               e8_lut      [[buffer(4)]],
    device const float*               d4_lut      [[buffer(5)]],
    device const float*               signs64     [[buffer(6)]],
    device const uchar*               block_is_g0 [[buffer(7)]],
    device const ulong*               block_zmask [[buffer(8)]],
    device const ulong*               block_nzero [[buffer(9)]],
    device const ulong*               block_nan   [[buffer(10)]],
    device const ushort*              row_m_f16   [[buffer(11)]],
    device const short*               row_exp2    [[buffer(12)]],
    device const ushort*              col_m_f16   [[buffer(13)]],
    device const short*               col_exp2    [[buffer(14)]],
    device uint*                      out_rec_u32 [[buffer(15)]],
    constant ScarMslSci2DEncRecParams& P          [[buffer(16)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup float s_buf[64];
    const float sg = signs64[tid];
    const bool use_bm = (meta_counts[7] != 0u);

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);

        uint bs_raw = scales_u32[blk];
        bool bs_pos = (scar_core_f32_bits_is_pos_finite(bs_raw) != 0);
        ushort mu_h = use_bm ? blk_means[blk] : ushort(0u);
        bool mu_nz  = (scar_core_f16_is_finite_nonzero(uint(mu_h)) != 0);
        bool is_g0  = (block_is_g0[blk] != 0u) || (!bs_pos && !mu_nz);

        float v_lat = 0.0f;
        if (!is_g0 && bs_pos) {
            float cw = 0.0f;
            if (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                uchar code = codes_u8[ulong(blk) * 8UL + (tid >> 3)];
                cw = e8_lut[uint(code) * 8u + (tid & 7u)];
            } else {
                uchar code = codes_u8[ulong(blk) * 16UL + (tid >> 2)];
                cw = msl_sanitize_f32(d4_lut[uint(code) * 4u + (tid & 3u)]);
            }
            s_buf[tid] = cw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_fwht64_tg(s_buf, tid);
            v_lat = s_buf[tid] * sg;
        }
        if (tid < valid) {
            uint c = c0 + tid;
            ulong zm  = block_zmask[blk];
            ulong nzm = block_nzero[blk];
            ulong nm  = block_nan[blk];
            uint rb = 0u;
            if (((nm >> tid) & 1UL) != 0UL) {
                rb = SCAR_IEEE_F32_QNAN_BITS;
            } else if (is_g0 || (((zm >> tid) & 1UL) != 0UL)) {
                rb = (((nzm >> tid) & 1UL) != 0UL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
            } else if (!mu_nz) {
                float rv = msl_unscale_bilateral_prod_2e_f32(v_lat, bs_raw, row_m_f16[r], int(row_exp2[r]), col_m_f16[c], int(col_exp2[c]));
                rb = as_type<uint>(rv);
            } else {
                float lat_m = 0.0f;
                int lat_e = 0;
                if (bs_pos) {
                    msl_sci2d_frexp_prod_f32(v_lat, bs_raw, lat_m, lat_e);
                }
                float mu_f = scar_core_f16_bits_to_f32(uint(mu_h));
                int mu_e = 0;
                float mu_m = msl_frexp_ieee_bits(as_type<uint>(mu_f), mu_e);
                float eq_m = 0.0f;
                int eq_e = 0;
                msl_add_scaled_2e_f32(mu_m, mu_e, lat_m, lat_e, eq_m, eq_e);
                float rv = msl_unscale_bilateral_2e_f32(eq_m, row_m_f16[r], int(row_exp2[r]) + eq_e, col_m_f16[c], int(col_exp2[c]));
                rb = as_type<uint>(rv);
            }
            out_rec_u32[ulong(r) * ulong(P.cols) + ulong(c)] = rb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Round P5: 3D Spectral Gram G[i, j] = (gs1*gs2)^2 * sum_m W[i,m]*W[j,m] via 100% FTZ-immune MslDdExp */
kernel void scar_metal_nd_gram_kernel(
    device const float*          work_3d      [[buffer(0)]],
    device const ulong*          zfiber       [[buffer(1)]],
    device float4*               out_gram_dde [[buffer(2)]], /* [d0 * d0]: (v.x, v.y, as_type<float>(e), 0) */
    constant ScarMslNdGramParams& P           [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    uint i = tg_pos.y;
    uint j = tg_pos.x;
    if (i >= P.d0 || j >= P.d0 || j < i || tid >= SCAR_GPU_1D_BLOCK_256) return;

    float gs1 = as_type<float>(P.gs1_bits);
    float gs2 = as_type<float>(P.gs2_bits);
    ulong ms  = ulong(P.m_spatial);
    ulong stp = ulong(max(P.step_m, 1u));
    ulong n_samples = (ms + stp - 1UL) / stp;

    MslDdExp acc;
    acc.v = float2(0.0f, 0.0f);
    acc.e = 0;
    for (ulong s = ulong(tid); s < n_samples; s += ulong(SCAR_GPU_1D_BLOCK_256)) {
        ulong m = s * stp;
        if (P.has_zfiber != 0u && (((zfiber[m >> 6] >> (m & 63UL)) & 1UL) != 0UL)) continue;
        /* Pass raw FP32 directly into FTZ-immune msl_dd_exp_mul_f32 (zero subnormal wipeout!) */
        acc = msl_dd_exp_add(acc, msl_dd_exp_mul_f32(work_3d[ulong(i) * ms + m], work_3d[ulong(j) * ms + m]));
    }

    threadgroup float s_hi[8];
    threadgroup float s_lo[8];
    threadgroup int   s_exp[8];
    MslDdExp tot = msl_tg_reduce_sum_dd_exp(acc, s_hi, s_lo, s_exp, tid, SCAR_GPU_1D_BLOCK_256);
    if (tid == 0u) {
        tot = msl_dd_exp_mul_dd(tot, gs1);
        tot = msl_dd_exp_mul_dd(tot, gs2);
        tot = msl_dd_exp_mul_dd(tot, gs1);
        tot = msl_dd_exp_mul_dd(tot, gs2);
        float4 res = float4(tot.v.x, tot.v.y, as_type<float>(tot.e), 0.0f);
        out_gram_dde[ulong(i) * ulong(P.d0) + ulong(j)] = res;
        if (i != j) {
            out_gram_dde[ulong(j) * ulong(P.d0) + ulong(i)] = res;
        }
    }
}

/* Paper 0 Theorem 2(3): Gosset E8-MultiShell 0-ULP Block-64 encode + decode kernel (1.25 bpp).
 * Each 64-thread threadgroup processes one 64-element block (8 octades):
 *   - encodes each octade via scar_core_conway_sloane_encode_vec8_ms (codes in [0..240], 2-bit shell in [0..3])
 *   - packs the 8x2-bit shells into uint16_t via scar_core_e8_ms_pack_blk64
 *   - unpacks & reconstructs mu_g * LUT_E8[code_g] (0-ULP dyadic multipliers) into out_rec64. */
kernel void scar_metal_e8_ms_encode_decode_block64_kernel(
    device const float*  in_blocks64  [[buffer(0)]],
    device const float*  e8_lut256    [[buffer(1)]],
    device uchar*        out_codes8   [[buffer(2)]],
    device ushort*       out_shells16 [[buffer(3)]],
    device float*        out_rec64    [[buffer(4)]],
    constant uint&       num_blocks   [[buffer(5)]],
    uint                 tg_idx       [[threadgroup_position_in_grid]],
    uint                 tid          [[thread_index_in_threadgroup]]
) {
    if (tg_idx >= num_blocks) return;

    threadgroup float s_x[64];
    threadgroup uchar s_c[8];
    threadgroup uchar s_sh[8];
    threadgroup uint  s_packed;

    ulong base64 = ulong(tg_idx) * 64UL;
    if (tid < 64u) {
        s_x[tid] = msl_sanitize_f32(in_blocks64[base64 + ulong(tid)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        float v8[8];
        uint o = tid << 3;
        for (uint k = 0u; k < 8u; ++k) {
            v8[k] = s_x[o + k];
        }
        uchar sh2 = 0u;
        uchar code = scar_core_conway_sloane_encode_vec8_ms(v8, &sh2);
        s_c[tid] = code;
        s_sh[tid] = sh2;
        out_codes8[ulong(tg_idx) * 8UL + ulong(tid)] = code;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uchar sh_local[8];
        for (uint g = 0u; g < 8u; ++g) sh_local[g] = s_sh[g];
        uint pk = scar_core_e8_ms_pack_blk64(sh_local);
        s_packed = pk;
        out_shells16[tg_idx] = ushort(pk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint oct  = tid >> 3;
        uint lane = tid & 7u;
        uint code = uint(s_c[oct]);
        uint sh2  = scar_core_e8_ms_unpack_octad(s_packed, oct);
        out_rec64[base64 + ulong(tid)] = (code != 0u && code <= 240u)
            ? (scar_core_e8_ms_shell_mul_f32(sh2) * e8_lut256[code * 8u + lane])
            : 0.0f;
    }
}

/* ============================================================================
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Metal Zero-Copy Kernels
 *   - 100% Zero-Sync inside 1 MTLCommandBuffer / token
 *   - Exact Orthogonal-Adjoint SC2DSCAR v2 Block-GEMV (E8 / E8-MS / D4 / INT4-B64,
 *     FWHT-64 / FWHT-512 / FWHT-1024, COL_SPIKE_FP16, 2-bit & INT4_SCAR)
 *   - GPU-only MoE Top-K (K <= 8, Tsallis-1.5 sparse routing) via ScarGpuMoeExpertSlot[]
 *   - Inherited DeltaNet + Transplanted Sovereign SCache MH O(1) + .uscar v2
 *   - Hyper-Connections (hc_count = 4/1) + Layer-1 PLE/Engram fuse
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC
 *   - Strict <= 8 KiB SRAM per kernel, zero ad-hoc eps, 100% Post-Transformer Tsallis-1.5 + Noble-8 QMC.
 * ============================================================================ */

inline ushort msl_qw4_ld_u16(device const uchar* base, ulong off) {
    return ushort(base[off]) | (ushort(base[off + 1UL]) << 8);
}

inline short msl_qw4_ld_i16(device const uchar* base, ulong off) {
    return as_type<short>(msl_qw4_ld_u16(base, off));
}

inline uint msl_qw4_ld_u32(device const uchar* base, ulong off) {
    return uint(base[off])
         | (uint(base[off + 1UL]) << 8)
         | (uint(base[off + 2UL]) << 16)
         | (uint(base[off + 3UL]) << 24);
}

inline bool msl_qw4_bits_is_pos_finite(uint u) {
    return scar_core_f32_bits_is_pos_finite(u) != 0;
}

inline bool msl_qw4_bits_is_nonzero_finite(uint u) {
    return scar_core_f32_bits_is_nonzero_finite(u) != 0;
}

inline void msl_qw4_fma_2e_bits(
    uint au,
    uint bu,
    thread float& acc_m,
    thread int& acc_e
) {
    scar_core_fma_2e_bits(au, bu, &acc_m, &acc_e);
}

/* Wave B2 / Stage B-2: Single-source scalar IEEE FP16 -> finite FP32 (delegates to scar_math_2e_core.inc). */
inline float msl_qw4_f16_to_f32_finite(ushort sh) {
    return scar_core_f16_bits_to_f32_finite(uint(sh));
}

inline uint msl_qw4_block_scale_bits(
    device const uchar* blob,
    ScarGpuBlockGemvParams gp,
    uint blk
) {
    uint sidx = scar_core_sci2d_scale_idx(blk, gp.subflags2d);
    if ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) {
        ushort sh = *(reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset) + ulong(sidx) * 2UL));
        return as_type<uint>(msl_qw4_f16_to_f32_finite(sh));
    }
    return *(reinterpret_cast<device const uint*>(blob + ulong(gp.scales_offset) + ulong(sidx) * 4UL));
}

/* Wave B2: Single-source FWHT power-of-two normalization factor shared by msl_qw4_fwht_pow2_tg & k_qw4_gemv_prep_tiles. */
inline float msl_qw4_fwht_inv_sqrt(uint n) {
    return scar_core_qw4_fwht_inv_sqrt_f32(n);
}

inline void msl_qw4_fwht_pow2_tg(
    threadgroup float* s_buf,
    uint n,
    uint tid,
    uint tg_size
) {
    uint half_n = n >> 1;
    for (uint h = 1u; h < n; h <<= 1) {
        uint step = h << 1;
        for (uint p = tid; p < half_n; p += tg_size) {
            uint blk = p / h;
            uint off = p - blk * h;
            uint i0 = blk * step + off;
            uint i1 = i0 + h;
            float a = s_buf[i0];
            float b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sqrt = msl_qw4_fwht_inv_sqrt(n);
    for (uint i = tid; i < n; i += tg_size) {
        s_buf[i] *= inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool IsDevice, typename InPtr, typename OutPtr>
inline void msl_qw4_rms_norm_2e_generic(
    InPtr x_in,
    device const float* w_opt,
    bool has_w,
    bool add_one_w,
    uint dim,
    OutPtr out_y,
    threadgroup float* s_red,
    threadgroup uint* s_ured,
    uint tid,
    uint tg_size
) {
    uint local_amax_u = 0u;
    for (uint c = tid; c < dim; c += tg_size) {
        uint ax_u = as_type<uint>(msl_sanitize_f32(x_in[c])) & 0x7FFFFFFFu;
        if (ax_u > local_amax_u) local_amax_u = ax_u;
    }
    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
    if (amax_u == 0u) {
        for (uint c = tid; c < dim; c += tg_size) out_y[c] = 0.0f;
        if (IsDevice) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    int e_max = 0;
    (void)msl_frexp_ieee_bits(amax_u, e_max);
    float lsum = 0.0f;
    for (uint c = tid; c < dim; c += tg_size) {
        float sv = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(x_in[c]), -e_max);
        lsum += sv * sv;
    }
    float sum2 = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    float inv_rms_s = scar_core_qw4_sat_inv_rms_2e_f32(sum2 / float(dim), e_max);
    for (uint c = tid; c < dim; c += tg_size) {
        float sv = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(x_in[c]), -e_max);
        float v  = sv * inv_rms_s;
        if (has_w) {
            float ws = msl_sanitize_f32(w_opt[c]);
            v *= add_one_w ? msl_sanitize_f32(1.0f + ws) : ws;
        }
        out_y[c] = msl_sanitize_f32(v);
    }
    if (IsDevice) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool IsDevice, bool SatL2 = false, typename VecPtr>
inline uint msl_qw4_unit_row_2e_knorm_generic(
    VecPtr vec,
    uint dim,
    threadgroup float* s_red,
    threadgroup uint* s_ured,
    uint tid,
    uint tg_size
) {
    uint local_amax_u = 0u;
    for (uint c = tid; c < dim; c += tg_size) {
        float sv = msl_sanitize_f32(vec[c]);
        vec[c] = sv;
        uint ax_u = as_type<uint>(sv) & 0x7FFFFFFFu;
        if (ax_u > local_amax_u) local_amax_u = ax_u;
    }
    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
    if (amax_u == 0u) {
        for (uint c = tid; c < dim; c += tg_size) vec[c] = 0.0f;
        if (IsDevice) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return 0u;
    }
    int e_max = 0;
    (void)msl_frexp_ieee_bits(amax_u, e_max);
    float2 lsum_dd = float2(0.0f, 0.0f);
    for (uint c = tid; c < dim; c += tg_size) {
        float xs = msl_ldexp_2e_ftz_safe(vec[c], -e_max);
        float p  = xs * xs;
        float pe = fma(xs, xs, -p);
        lsum_dd = msl_dd_add(lsum_dd, float2(p, pe));
    }
    float2 sum_sq_dd = msl_tg_reduce_sum_dd(lsum_dd, s_red, tid, tg_size);
    float sum_sq = max(sum_sq_dd.x + sum_sq_dd.y, 0.0f);
    float inv_nrm = 0.0f;
    float nrm_s = 0.0f;
    if (SatL2) {
        inv_nrm = scar_core_qw4_sat_inv_rms_2e_f32(sum_sq, e_max);
    } else {
        float s0 = sqrt(sum_sq);
        float p_hi = s0 * s0;
        float p_lo = fma(s0, s0, -p_hi);
        float rem = (sum_sq_dd.x - p_hi) + (sum_sq_dd.y - p_lo);
        nrm_s = max(s0 + ((s0 > 0.0f) ? (rem / (2.0f * s0)) : 0.0f), SCAR_UNIT_NORM_EPS_F32);
        inv_nrm = 1.0f / nrm_s;
    }
    for (uint c = tid; c < dim; c += tg_size) {
        vec[c] = msl_sanitize_f32(msl_ldexp_2e_ftz_safe(vec[c], -e_max) * inv_nrm);
    }
    if (IsDevice) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return SatL2 ? 1u : scar_core_qw4_knorm_pack_u32(nrm_s, e_max);
}

template <bool IsDevice, bool SatL2 = false, typename VecPtr>
inline bool msl_qw4_unit_row_2e_generic(
    VecPtr vec,
    uint dim,
    threadgroup float* s_red,
    threadgroup uint* s_ured,
    uint tid,
    uint tg_size
) {
    return msl_qw4_unit_row_2e_knorm_generic<IsDevice, SatL2>(vec, dim, s_red, s_ured, tid, tg_size) != 0u;
}

/* Wave 2J-1a DRY: 32-lane SIMDgroup 2^E unit-norm (0 TG barriers inside! Exact AGX-FTZ & DD parity with msl_qw4_unit_row_2e_knorm_generic). */
template <typename VecPtr>
inline void msl_qw4_simd32_unit_row_2e(VecPtr vec, uint dim, uint lane) {
    uint local_amax_u = 0u;
    for (uint c = lane; c < dim; c += 32u) {
        float sv = msl_sanitize_f32(vec[c]);
        vec[c] = sv;
        uint ax_u = as_type<uint>(sv) & 0x7FFFFFFFu;
        if (ax_u > local_amax_u) local_amax_u = ax_u;
    }
    uint amax_u = simd_max(local_amax_u);
    if (amax_u == 0u) {
        for (uint c = lane; c < dim; c += 32u) vec[c] = 0.0f;
        return;
    }
    int e_max = 0;
    (void)msl_frexp_ieee_bits(amax_u, e_max);
    float2 sg = float2(0.0f, 0.0f);
    for (uint c = lane; c < dim; c += 32u) {
        float xs = msl_ldexp_2e_ftz_safe(vec[c], -e_max);
        float p  = xs * xs;
        float pe = fma(xs, xs, -p);
        sg = msl_dd_add(sg, float2(p, pe));
    }
    for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
        float o_hi = simd_shuffle_xor(sg.x, ushort(mask));
        float o_lo = simd_shuffle_xor(sg.y, ushort(mask));
        sg = msl_dd_add(sg, float2(o_hi, o_lo));
    }
    float sum_sq = max(sg.x + sg.y, 0.0f);
    float s0     = sqrt(sum_sq);
    float p_hi   = s0 * s0;
    float p_lo   = fma(s0, s0, -p_hi);
    float rem    = (sg.x - p_hi) + (sg.y - p_lo);
    float nrm_s  = max(s0 + ((s0 > 0.0f) ? (rem / (2.0f * s0)) : 0.0f), SCAR_UNIT_NORM_EPS_F32);
    float inv_n  = 1.0f / nrm_s;
    for (uint c = lane; c < dim; c += 32u) {
        vec[c] = msl_sanitize_f32(msl_ldexp_2e_ftz_safe(vec[c], -e_max) * inv_n);
    }
}

/* Wave 2J-1a/2K-1 DRY: 32-lane SIMDgroup SO(2)-time-invariant NoPE Walsh-Rademacher H_8 bucket routing
 * (0 TG barriers inside! Used by BOTH 6a & 6b for exact chunked/single-token & C99/Metal/CUDA parity). */
inline uint msl_qw4_simd32_biorth_route_bucket_tg(
    threadgroup const float* ku,
    uint c_start,
    uint hd,
    uint kb,
    uint tid,
    uint tg_size
) {
    if (kb <= 1u || hd == 0u) return 0u;
    uint cs = (c_start < hd) ? c_start : 0u;
    if (tg_size < 32u) {
        return (tid == 0u) ? scar_core_qw4_biorth_route_bucket_ex_f32(ku, cs, hd, kb) : 0u;
    }
    if (tid < 32u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
        for (uint c = cs + tid; c < hd; c += 32u) {
            float kc = ku[c];
            s0 += kc * scar_core_qw4_walsh_sign0_f32(c);
            if (kb > 2u)  s1 += kc * scar_core_qw4_walsh_sign1_f32(c);
            if (kb > 4u)  s2 += kc * scar_core_qw4_walsh_sign2_f32(c);
            if (kb > 8u)  s3 += kc * scar_core_qw4_walsh_sign3_f32(c);
            if (kb > 16u) s4 += kc * scar_core_qw4_walsh_sign4_f32(c);
            if (kb > 32u) s5 += kc * scar_core_qw4_walsh_sign5_f32(c);
            if (kb > 64u) s6 += kc * scar_core_qw4_walsh_sign6_f32(c);
        }
        s0 = simd_sum(s0);
        if (kb > 2u)  s1 = simd_sum(s1);
        if (kb > 4u)  s2 = simd_sum(s2);
        if (kb > 8u)  s3 = simd_sum(s3);
        if (kb > 16u) s4 = simd_sum(s4);
        if (kb > 32u) s5 = simd_sum(s5);
        if (kb > 64u) s6 = simd_sum(s6);
        if (tid == 0u) {
            return scar_core_qw4_biorth_bucket_from_proj(s0, s1, s2, s3, s4, s5, s6, kb);
        }
    }
    return 0u;
}

/* Wave Q: Component-5 Block-64 planar SO(2) head rotation on [0..rot_dim-1] (0-ULP Cody-Waite uint32 step). */
template <typename VecPtr>
inline void msl_qw4_so2_rotate_head_generic(
    VecPtr head_vec,
    uint rot_dim,
    uint step_u32,
    int neg_sign,
    float base_freq,
    uint tid,
    uint tg_size
) {
    if (rot_dim < 2u || step_u32 == 0u) return;
    uint half_r = rot_dim >> 1;
    for (uint k = tid; k < half_r; k += tg_size) {
        float inv_f = scar_core_so2_inv_freq_base_f32(k, rot_dim, base_freq);
        float ang   = scar_core_so2_angle_u32_f32(step_u32, neg_sign, inv_f);
        float y0 = 0.0f, y1 = 0.0f;
        scar_core_so2_rotate_pair_f32(head_vec[k], head_vec[half_r + k], ang, &y0, &y1);
        head_vec[k]          = y0;
        head_vec[half_r + k] = y1;
    }
}

/* Wave 2J-4 DRY: Single-source row-r, rank-k TB weight unpacker (2-bit ternary or INT4_SCAR) & 2^E scar accumulator.
 * Templated on GpPtr so both `constant ScarGpuBlockGemvParams*` (k_qw4_embed_lookup) and
 * `thread const ScarGpuBlockGemvParams*` (k_qw4_block_gemm / k_qw4_block_gemm_i4_sgm) bind cleanly. */
template <typename GpPtr>
inline float msl_qw4_scar_tb_val_f32(
    device const uchar* blob,
    GpPtr               gp,
    bool                use_i4_scar,
    uint                r,
    uint                k
) {
    if (!use_i4_scar) {
        uint tb_stride = scar_core_ternary_row_bytes(gp->scar_rank);
        ulong tb_row = ulong(gp->tb_offset) + ulong(r) * ulong(tb_stride);
        return scar_core_unpack_ternary_elem(blob[tb_row + ulong(k >> 2)], k & 3u);
    }
    ulong tb_bpr    = (ulong(gp->rows) + 63UL) >> 6;
    ulong tb_sc_off = scar_core_int4_blk64_scales_off(gp->scar_rank, gp->rows);
    uint  rblk      = r >> 6;
    uint  rsub      = r & 63u;
    ulong blk_id    = ulong(k) * tb_bpr + ulong(rblk);
    ushort sc_h     = msl_qw4_ld_u16(blob, ulong(gp->tb_offset) + tb_sc_off + blk_id * 2UL);
    if (sc_h == 0u) return 0.0f;
    uchar pk = blob[ulong(gp->tb_offset) + blk_id * 32UL + ulong(rsub >> 1)];
    int qv = scar_core_int4_unpack_nibble_i32((rsub & 1u) != 0u ? uint(pk >> 4) : uint(pk & 0x0Fu));
    return (qv != 0) ? (float(qv) * msl_qw4_f16_to_f32_finite(sc_h)) : 0.0f;
}

inline void msl_qw4_scar_add_term_2e(
    float         bv,
    float         zd,
    int           ze,
    bool          use_i4_scar,
    thread float& acc_m,
    thread int&   acc_e
) {
    if (bv == 0.0f || zd == 0.0f) return;
    if (!use_i4_scar) {
        msl_add_scaled_2e_f32(acc_m, acc_e, bv * zd, ze, acc_m, acc_e);
    } else {
        int pe = 0;
        float pm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(bv * zd)), pe);
        if (pm != 0.0f) {
            msl_add_scaled_2e_f32(acc_m, acc_e, pm, ze + pe, acc_m, acc_e);
        }
    }
}

/* Wave 2J-4 / U2C-1 DRY: Single-source 2 KiB 0.0-ULP on-chip SRAM lattice LUT union shared by
 * k_qw4_block_gemv, k_qw4_block_gemm, and k_qw4_block_gemm_i4_sgm (eliminates 4.02 GiB/tok DRAM scatter-gathers). */
union alignas(16) Qw4LatLutSmem {
    char4  e8_2x[512];   /* 256 octads x 2 char4: 2*e8 in {-4..+4} (E8/Twisted) */
    char4  d4_q[256];    /* 256 quads  x 1 char4: d4_f32 * inv_shell_mul in {-5..+5} */
    ushort e8h_u16[SCAR_E8H10_LUT_LEN]; /* 256 (modes 7/8) or 1024 (mode 9) packed 2-bit E8H orbits */
    uint4  e8h_u4[128];  /* 128 x 16B coalesced load alias for E8H-10b orbit table (0 B extra SRAM!) */
};
static_assert(sizeof(Qw4LatLutSmem) == 2048u, "Qw4LatLutSmem must be 2048 B");

/* Twisted-E8 octad unpackers (overloaded for SRAM Qw4LatLutSmem* and vectorized device float4* e8_lut). */
inline void msl_qw4_e8_unpack_octad_f32(
    threadgroup const Qw4LatLutSmem* s_lut,
    uchar                            code,
    thread float                     out8[8]
) {
    uint loff = uint(code) * 2u;
    float4 a = float4(s_lut->e8_2x[loff + 0u]) * 0.5f;
    float4 b = float4(s_lut->e8_2x[loff + 1u]) * 0.5f;
    out8[0] = a.x; out8[1] = a.y; out8[2] = a.z; out8[3] = a.w;
    out8[4] = b.x; out8[5] = b.y; out8[6] = b.z; out8[7] = b.w;
}

inline void msl_qw4_e8_unpack_octad_f32(
    device const float4* e8_lut4,
    uchar                code,
    thread float         out8[8]
) {
    uint loff = uint(code) * 2u;
    float4 a = e8_lut4[loff + 0u];
    float4 b = e8_lut4[loff + 1u];
    out8[0] = a.x; out8[1] = a.y; out8[2] = a.z; out8[3] = a.w;
    out8[4] = b.x; out8[5] = b.y; out8[6] = b.z; out8[7] = b.w;
}

template <typename LutPtr>
inline void msl_qw4_twisted_decode_octad_f32(
    LutPtr         lut,
    uint           codec_mode,
    uchar          c1,
    uchar          c2,
    uchar          c3,
    uint           m2,
    thread float4& out_lv0,
    thread float4& out_lv1
) {
    float w8[8];
    if (c1 != 0u) {
        msl_qw4_e8_unpack_octad_f32(lut, c1, w8);
        if (codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8 && m2 > 0u) {
            scar_core_twisted_e8_butterfly_inplace_f32(m2 - 1u, 0, w8);
        }
    } else {
        for (uint k = 0u; k < 8u; ++k) w8[k] = 0.0f;
    }
    float u[8];
    if (c2 != 0u) {
        msl_qw4_e8_unpack_octad_f32(lut, c2, u);
        scar_core_twisted_e8_add_plane_f32(m2, SCAR_TWISTED_E8_RHO1_F32, u, w8);
    }
    if (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 && c3 != 0u) {
        msl_qw4_e8_unpack_octad_f32(lut, c3, u);
        scar_core_twisted_e8_add_plane_f32(1u, SCAR_TWISTED_E8_RHO2_F32, u, w8);
    }
    out_lv0 = float4(w8[0], w8[1], w8[2], w8[3]);
    out_lv1 = float4(w8[4], w8[5], w8[6], w8[7]);
}

/* Single-source branchless algebraic SRAM Construction-A E8H octad decode for modes 7, 8 & 9
 * (reuses 2 KiB Qw4LatLutSmem.e8h_u16, 4x less SRAM load BW, 0 B extra SRAM, fail-closed on 0xFFFFu). */
inline void msl_qw4_e8h_sram_octad_f32(
    threadgroup const Qw4LatLutSmem& s_lut,
    uint                             oi,
    uint                             h4,
    uint                             rot_m,
    thread float4&                   out_lv0,
    thread float4&                   out_lv1
) {
    if (oi == 0u || oi >= SCAR_E8H10_LUT_LEN) {
        out_lv0 = float4(0.0f);
        out_lv1 = float4(0.0f);
        return;
    }
    uint pk = uint(s_lut.e8h_u16[oi]);
    if (pk == 0xFFFFu) {
        out_lv0 = float4(0.0f);
        out_lv1 = float4(0.0f);
        return;
    }
    uint hm = scar_core_e8h_hamming84_mask(h4);
    uint4 d0 = (uint4(pk) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    uint4 d1 = (uint4(pk) >> uint4(8u, 10u, 12u, 14u)) & 3u;
    uint4 h0 = (uint4(hm) >> uint4(0u, 1u, 2u, 3u)) & 1u;
    uint4 h1 = (uint4(hm) >> uint4(4u, 5u, 6u, 7u)) & 1u;
    float4 a = as_type<float4>(as_type<uint4>(float4(d0) + 0.5f) | (((d0 ^ h0) & 1u) << 31u));
    float4 b = as_type<float4>(as_type<uint4>(float4(d1) + 0.5f) | (((d1 ^ h1) & 1u) << 31u));
    if (rot_m != 0u) {
        float w8[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        scar_core_twisted_e8_butterfly_inplace_f32(rot_m - 1u, 0, w8);
        out_lv0 = float4(w8[0], w8[1], w8[2], w8[3]);
        out_lv1 = float4(w8[4], w8[5], w8[6], w8[7]);
    } else {
        out_lv0 = a;
        out_lv1 = b;
    }
}

inline float msl_qw4_e8h_octad_dot_f32(
    threadgroup const Qw4LatLutSmem& s_lut,
    uint                             oi,
    uint                             h4,
    float4                           x0,
    float4                           x1,
    float                            acc = 0.0f
) {
    float4 a, b;
    msl_qw4_e8h_sram_octad_f32(s_lut, oi, h4, 0u, a, b);
    return acc + dot(a, x0) + dot(b, x1);
}

/* Kernel QW4-1: O(1) single- or batched-row SC2DSCAR v2 embed_tokens lookup replicated to h_state[B * hc_count * D].
 * ep.mode == 0u: single token row = ep.aux0; ep.mode == 1u: batched row = token_ids[tg_pos.y].
 * Grid = (n_tiles, B, 1), tg_size = 256 (<= 4.1 KiB SRAM, handles FWHT-64/512/1024 + all codecs 0..9 + scars + col spikes). */
kernel void k_qw4_embed_lookup(
    constant ScarGpuBlockGemvParams& gp   [[buffer(0)]],
    device const uchar*              blob [[buffer(1)]],
    device const float*              e8_lut [[buffer(2)]],
    device const float*              d4_lut [[buffer(3)]],
    device const float*              signs64 [[buffer(4)]],
    device float*                    h_state [[buffer(5)]],
    constant ScarGpuQw4ElemParams&   ep   [[buffer(6)]], /* mode: 0=aux0, 1=token_ids[b]; aux0=token_id; aux1=hc_count */
    device const uint*               token_ids [[buffer(7)]],
    device const ushort*             e8h10_lut [[buffer(8)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_x    = tg_pos.x;
    uint batch_b = tg_pos.y;
    uint tg_size = tg_size2.x;
    uint row = (ep.mode == 1u) ? token_ids[batch_b] : ep.aux0;
    uint hc_count = max(ep.aux1, 1u);
    if (row >= gp.rows) return;
    bool use_fwht_w  = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u);
    bool use_e8_ms   = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u);
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint padded_cols = gp.blocks_per_row << 6;
    uint n_tiles = padded_cols / tile_w;
    if (tg_x >= n_tiles) return;

    threadgroup float s_tile[1024]; /* 4 KiB */
    threadgroup int   s_bmax[16];   /* 64 B: per-block exponent frame for overflow-free FWHT */
    uint c0 = tg_x * tile_w;
    uint cb0 = c0 >> 6;
    uint n_blks_tile = tile_w >> 6;
    uint c_stride = scar_core_sci2d_code_stride(gp.codec_mode);

    for (uint b = tid; b < n_blks_tile; b += tg_size) {
        uint blk = row * gp.blocks_per_row + cb0 + b;
        uint bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
        int be = SCAR_QW4_EMPTY_EXP_SENTINEL;
        if (msl_qw4_bits_is_pos_finite(bs_u)) {
            (void)msl_frexp_ieee_bits(bs_u, be);
        }
        s_bmax[b] = be;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int max_be = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint b = 0u; b < n_blks_tile; ++b) {
        if (s_bmax[b] > max_be) max_be = s_bmax[b];
    }
    bool tile_has_base = (max_be > SCAR_QW4_EMPTY_EXP_FLOOR);
    if (!tile_has_base) max_be = 0;

    if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
        uint n_octs = tile_w >> 3;
        bool is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8);
        device const float4* e8_lut4 = reinterpret_cast<device const float4*>(e8_lut);
        for (uint oct = tid; oct < n_octs; oct += tg_size) {
            uint blk_loc = oct >> 3;
            uint g       = oct & 7u;
            uint blk     = row * gp.blocks_per_row + cb0 + blk_loc;
            uint bs_u    = msl_qw4_block_scale_bits(blob, gp, blk);
            float4 lv0 = float4(0.0f), lv1 = float4(0.0f);
            if (msl_qw4_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = msl_frexp_ieee_bits(bs_u, be);
                float bs_scaled = msl_ldexp_2e_ftz_safe(bm, be - max_be);
                ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
                uchar c1 = blob[coff + ulong(g)];
                uchar c2 = blob[coff + 8UL + ulong(g)];
                uchar c3 = is_triple ? blob[coff + 16UL + ulong(g)] : uchar(0u);
                if ((c1 | c2 | c3) != 0u) {
                    uint m2 = 0u;
                    if (scar_core_sci2d_twisted_rot_active(gp.codec_mode, uint(c1), uint(c2)) != 0) {
                        ushort rot16 = msl_qw4_ld_u16(blob, ulong(gp.shells_offset) + ulong(blk) * 2UL);
                        m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
                    }
                    msl_qw4_twisted_decode_octad_f32(e8_lut4, gp.codec_mode, c1, c2, c3, m2, lv0, lv1);
                    lv0 *= bs_scaled;
                    lv1 *= bs_scaled;
                }
            }
            s_tile[oct * 8u + 0u] = lv0.x; s_tile[oct * 8u + 1u] = lv0.y;
            s_tile[oct * 8u + 2u] = lv0.z; s_tile[oct * 8u + 3u] = lv0.w;
            s_tile[oct * 8u + 4u] = lv1.x; s_tile[oct * 8u + 5u] = lv1.y;
            s_tile[oct * 8u + 6u] = lv1.z; s_tile[oct * 8u + 7u] = lv1.w;
        }
    } else if (scar_core_sci2d_is_e8h(gp.codec_mode) != 0 ||
               scar_core_sci2d_is_e8h10(gp.codec_mode) != 0) {
        uint n_octs   = tile_w >> 3;
        bool is_10b   = (scar_core_sci2d_is_e8h10(gp.codec_mode) != 0);
        bool is_holo4 = (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B);
        uint max_oi   = is_10b ? SCAR_E8H10_MAX_ORBIT : 255u;
        for (uint oct = tid; oct < n_octs; oct += tg_size) {
            uint blk_loc = oct >> 3;
            uint g       = oct & 7u;
            uint blk     = row * gp.blocks_per_row + cb0 + blk_loc;
            uint bs_u    = msl_qw4_block_scale_bits(blob, gp, blk);
            float w8[8]  = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            if (msl_qw4_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = msl_frexp_ieee_bits(bs_u, be);
                float bs_scaled = msl_ldexp_2e_ftz_safe(bm, be - max_be);
                ulong coff = ulong(gp.codes_offset) + ulong(blk) * 12UL;
                uint lo8   = uint(blob[coff + ulong(g)]);
                ushort aux16 = (is_holo4 || is_10b)
                    ? msl_qw4_ld_u16(blob, ulong(gp.shells_offset) + ulong(blk) * 2UL) : ushort(0u);
                uint oi = is_10b ? scar_core_e8h10_unpack_oi(lo8, uint(aux16), g) : lo8;
                if (oi != 0u && oi <= max_oi) {
                    uint h4 = scar_core_e8h_unpack_h4(uint(blob[coff + 8UL + ulong(g >> 1)]), g);
                    if (is_10b) {
                        scar_core_e8h10_decode_pack_octad_f32(uint(e8h10_lut[oi]), h4, w8);
                    } else {
                        uint rm = is_holo4 ? scar_core_e8_ms_unpack_octad(uint(aux16), g) : 0u;
                        scar_core_e8h_decode_octad_f32(oi, h4, rm, w8);
                    }
                    for (uint k = 0u; k < 8u; ++k) w8[k] *= bs_scaled;
                }
            }
            for (uint k = 0u; k < 8u; ++k) s_tile[oct * 8u + k] = w8[k];
        }
    } else {
        for (uint i = tid; i < tile_w; i += tg_size) {
            uint blk_loc = i >> 6;
            uint lane = i & 63u;
            uint blk = row * gp.blocks_per_row + cb0 + blk_loc;
            uint bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
            float val = 0.0f;
            if (msl_qw4_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = msl_frexp_ieee_bits(bs_u, be);
                float bs_scaled = msl_ldexp_2e_ftz_safe(bm, be - max_be);
                ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
                if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                    uchar pk = blob[coff + ulong(lane >> 1)];
                    int qv = scar_core_int4_unpack_nibble_i32((lane & 1u) != 0u ? uint(pk >> 4) : uint(pk & 0x0Fu));
                    val = float(qv) * bs_scaled;
                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                    uchar code = blob[coff + ulong(lane >> 3)];
                    if (code != 0u) {
                        float smul = 1.0f;
                        if (use_e8_ms) {
                            ushort sh16 = msl_qw4_ld_u16(blob, ulong(gp.shells_offset) + ulong(blk) * 2UL);
                            smul = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(uint(sh16), lane >> 3));
                        }
                        val = e8_lut[uint(code) * 8u + (lane & 7u)] * smul * bs_scaled;
                    }
                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                    uchar code = blob[coff + ulong(lane >> 2)];
                    if (code != 0u) {
                        val = d4_lut[uint(code) * 4u + (lane & 3u)] * bs_scaled;
                    }
                }
            }
            s_tile[i] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_fwht_w) {
        msl_qw4_fwht_pow2_tg(s_tile, tile_w, tid, tg_size);
        for (uint i = tid; i < tile_w; i += tg_size) {
            s_tile[i] *= scar_core_rademacher0_sign(i);
        }
    } else if (gp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
        msl_qw4_fwht_pow2_tg(s_tile, 64u, tid, tg_size);
        for (uint i = tid; i < 64u; i += tg_size) {
            s_tile[i] *= signs64[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Add low-rank scar & COL_SPIKE_FP16 in unrotated Ruiz-equilibrated space, then 0-ULP bilateral unscale */
    ulong deq = ulong(gp.deq_offset);
    ushort rm_h = msl_qw4_ld_u16(blob, deq + ulong(row) * 2UL);
    int    re2  = int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(row) * 2UL));
    ulong cm_off = deq + ulong(gp.rows) * 4UL;
    ulong ce_off = cm_off + ulong(gp.cols) * 2UL;

    for (uint i = tid; i < tile_w; i += tg_size) {
        uint c = c0 + i;
        if (c >= gp.cols) continue;
        float eq_m = 0.0f;
        int   eq_e = 0;
        if (tile_has_base) {
            uint bu = as_type<uint>(msl_sanitize_f32(s_tile[i]));
            if ((bu & 0x7FFFFFFFu) != 0u) {
                int be_adj = 0;
                eq_m = msl_frexp_ieee_bits(bu, be_adj);
                eq_e = max_be + be_adj;
            }
        }

        if (gp.scar_rank > 0u) {
            uint  ta_stride = !use_i4_scar ? scar_core_ternary_row_bytes(gp.cols) : 0u;
            ulong ta_sc_off = use_i4_scar  ? scar_core_int4_blk64_scales_off(gp.scar_rank, gp.cols) : 0UL;
            uint  cblk      = c >> 6;
            uint  csub      = c & 63u;
            for (uint k = 0u; k < gp.scar_rank; ++k) {
                float tb_v = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, row, k);
                if (tb_v == 0.0f) continue;
                if (!use_i4_scar) {
                    ulong ta_row = ulong(gp.ta_offset) + ulong(k) * ulong(ta_stride);
                    float ta_v = scar_core_unpack_ternary_elem(blob[ta_row + ulong(c >> 2)], c & 3u);
                    if (ta_v == 0.0f) continue;
                    uint gk_u = msl_qw4_ld_u32(blob, ulong(gp.gamma_offset) + ulong(k) * 4UL);
                    if (!msl_qw4_bits_is_nonzero_finite(gk_u)) continue;
                    int ge = 0;
                    float gm = msl_frexp_ieee_bits(gk_u, ge);
                    msl_add_scaled_2e_f32(eq_m, eq_e, gm * (tb_v * ta_v), ge, eq_m, eq_e);
                } else {
                    ulong a_id = ulong(k) * ulong(gp.blocks_per_row) + ulong(cblk);
                    ushort a_sc_h = msl_qw4_ld_u16(blob, ulong(gp.ta_offset) + ta_sc_off + a_id * 2UL);
                    if (a_sc_h == 0u) continue;
                    uchar apk = blob[ulong(gp.ta_offset) + a_id * 32UL + ulong(csub >> 1)];
                    int aq = scar_core_int4_unpack_nibble_i32((csub & 1u) != 0u ? uint(apk >> 4) : uint(apk & 0x0Fu));
                    if (aq == 0) continue;
                    uint gk_u = msl_qw4_ld_u32(blob, ulong(gp.gamma_offset) + ulong(k) * 4UL);
                    if (!msl_qw4_bits_is_nonzero_finite(gk_u)) continue;
                    int ge = 0, pe = 0;
                    float gm = msl_frexp_ieee_bits(gk_u, ge);
                    float prod = msl_sanitize_f32(tb_v * (float(aq) * msl_qw4_f16_to_f32_finite(a_sc_h)));
                    float pm = msl_frexp_ieee_bits(as_type<uint>(prod), pe);
                    if (pm != 0.0f) {
                        int me = 0;
                        float mm = msl_frexp_ieee_bits(as_type<uint>(gm * pm), me);
                        msl_add_scaled_2e_f32(eq_m, eq_e, mm, ge + pe + me, eq_m, eq_e);
                    }
                }
            }
        }

        if (gp.num_col_spikes > 0u) {
            ulong sp_off = ulong(gp.spikes_offset);
            ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
            uint lo = 0u, hi = gp.num_col_spikes;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1);
                uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(mid) * 4UL);
                if (cid < c) lo = mid + 1u; else hi = mid;
            }
            if (lo < gp.num_col_spikes && msl_qw4_ld_u32(blob, sp_off + ulong(lo) * 4UL) == c) {
                ushort vh = msl_qw4_ld_u16(blob, vals_off + (ulong(lo) * ulong(gp.rows) + ulong(row)) * 2UL);
                float sv = scar_core_f16_bits_to_f32(uint(vh));
                int se = 0;
                float sm = msl_frexp_ieee_bits(as_type<uint>(sv), se);
                if (sm != 0.0f) {
                    msl_add_scaled_2e_f32(eq_m, eq_e, sm, se, eq_m, eq_e);
                }
            }
        }

        ushort cm_h = msl_qw4_ld_u16(blob, cm_off + ulong(c) * 2UL);
        int    ce2  = int(msl_qw4_ld_i16(blob, ce_off + ulong(c) * 2UL));
        float out_v = (eq_m != 0.0f)
            ? msl_sanitize_f32(msl_unscale_bilateral_2e_f32(eq_m, rm_h, re2 + eq_e, cm_h, ce2))
            : 0.0f;
        ulong h_base = ulong(batch_b) * ulong(hc_count) * ulong(gp.cols);
        for (uint s = 0u; s < hc_count; ++s) {
            h_state[h_base + ulong(s) * ulong(gp.cols) + ulong(c)] = out_v;
        }
    }
}

/* Kernel QW4-1b: O(1) RAW_FP16 embed_tokens lookup replicated to h_state[B * hc_count * D] (Full-ZC / tied Apex Backbone).
 * ep.mode == 0u: single token row = ep.aux0; ep.mode == 1u: batched row = token_ids[gid.y];
 * ep.dim = D; ep.aux1 = hc_count; ep.num_groups = vocab_size. Grid = (D, B, 1). */
kernel void k_qw4_embed_lookup_raw_f16(
    device const ushort*           raw_f16   [[buffer(0)]],
    device float*                  h_state   [[buffer(1)]],
    constant ScarGpuQw4ElemParams& ep        [[buffer(2)]],
    device const uint*             token_ids [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    uint D = ep.dim;
    if (c >= D) return;
    uint row = (ep.mode == 1u) ? token_ids[b] : ep.aux0;
    if (row >= ep.num_groups) return;
    float v = msl_qw4_f16_to_f32_finite(raw_f16[ulong(row) * ulong(D) + ulong(c)]);
    uint hc_count = max(ep.aux1, 1u);
    ulong h_base = ulong(b) * ulong(hc_count) * ulong(D) + ulong(c);
    for (uint s = 0u; s < hc_count; ++s) {
        h_state[h_base + ulong(s) * ulong(D)] = v;
    }
}

/* Vectorized IEEE FP16x4 -> finite FP32x4 conversion (zeroes NaN/Inf via bitmask, AGX-FTZ-safe on FP16 subnormals). */
inline float4 msl_qw4_f16x4_to_f32x4_finite(ushort4 bits) {
    ushort4 exp_bits = bits & ushort4(0x7C00u);
    bool4 is_nan_inf = (exp_bits == ushort4(0x7C00u));
    bool4 is_sub     = (exp_bits == ushort4(0u)) && ((bits & ushort4(0x03FFu)) != ushort4(0u));
    float4 v = select(float4(as_type<half4>(bits)), float4(0.0f), is_nan_inf);
    if (any(is_sub)) {
        if (is_sub.x) v.x = scar_core_f16_bits_to_f32(uint(bits.x));
        if (is_sub.y) v.y = scar_core_f16_bits_to_f32(uint(bits.y));
        if (is_sub.z) v.z = scar_core_f16_bits_to_f32(uint(bits.z));
        if (is_sub.w) v.w = scar_core_f16_bits_to_f32(uint(bits.w));
    }
    return v;
}

/* Single-source signed 4-bit INT4_BLK64 16-element unpack via hardware extract_bits (matches scar_core_int4_unpack_nibble_i32). */
inline void msl_qw4_int4_unpack16_u2(
    uint2 w2,
    thread float4& q0,
    thread float4& q1,
    thread float4& q2,
    thread float4& q3
) {
    int w0 = int(w2.x);
    int w1 = int(w2.y);
    q0 = float4(extract_bits(w0,  0, 4), extract_bits(w0,  4, 4),
                extract_bits(w0,  8, 4), extract_bits(w0, 12, 4));
    q1 = float4(extract_bits(w0, 16, 4), extract_bits(w0, 20, 4),
                extract_bits(w0, 24, 4), extract_bits(w0, 28, 4));
    q2 = float4(extract_bits(w1,  0, 4), extract_bits(w1,  4, 4),
                extract_bits(w1,  8, 4), extract_bits(w1, 12, 4));
    q3 = float4(extract_bits(w1, 16, 4), extract_bits(w1, 20, 4),
                extract_bits(w1, 24, 4), extract_bits(w1, 28, 4));
}

/* Signed 4-bit INT4_BLK64 16-element dot product (word-streamed 4-GPR unpack, 0.0-ULP left-to-right association). */
inline float msl_qw4_int4_dot16_u2(uint2 w2, float4 x0, float4 x1, float4 x2, float4 x3) {
    int w0 = int(w2.x);
    float acc = dot(float4(extract_bits(w0,  0, 4), extract_bits(w0,  4, 4),
                           extract_bits(w0,  8, 4), extract_bits(w0, 12, 4)), x0);
    acc += dot(float4(extract_bits(w0, 16, 4), extract_bits(w0, 20, 4),
                      extract_bits(w0, 24, 4), extract_bits(w0, 28, 4)), x1);
    int w1 = int(w2.y);
    acc += dot(float4(extract_bits(w1,  0, 4), extract_bits(w1,  4, 4),
                      extract_bits(w1,  8, 4), extract_bits(w1, 12, 4)), x2);
    acc += dot(float4(extract_bits(w1, 16, 4), extract_bits(w1, 20, 4),
                      extract_bits(w1, 24, 4), extract_bits(w1, 28, 4)), x3);
    return acc;
}

/* Single-source 2^E alpha-scaling & C^1 activation epilogue shared by k_qw4_raw_f16_gemv, k_qw4_raw_f16_gemm & k_qw4_elem_op (RAW_ACT). */
inline float msl_qw4_raw_f16_epilogue(float sum_s, int row_max_e, uint use_alpha, float alpha, uint mode) {
    float sum = 0.0f;
    uint su = as_type<uint>(sum_s);
    if (row_max_e > SCAR_QW4_EMPTY_EXP_SENTINEL && msl_qw4_bits_is_nonzero_finite(su)) {
        if (use_alpha != 0u) {
            uint au = as_type<uint>(msl_sanitize_f32(alpha));
            if ((au & 0x7FFFFFFFu) != 0u) {
                int ae = 0, se = 0;
                float am = msl_frexp_ieee_bits(au, ae);
                float sm = msl_frexp_ieee_bits(su, se);
                if (sm != 0.0f) {
                    sum = msl_ldexp_2e_ftz_safe(sm * am, row_max_e + se + ae);
                }
            }
        } else {
            sum = msl_ldexp_2e_ftz_safe(sum_s, row_max_e);
        }
    }
    return scar_core_qw4_apply_raw_act_f32(sum, mode);
}

/* Single-source DeltaNet C^1 decay/gate helper shared by k_qw4_deltanet_recur & k_qw4_deltanet_recur_batch. */
inline void msl_qw4_deltanet_gate_params(
    float a_log_v,
    float dt_bias_v,
    float a_raw_v,
    float b_raw_v,
    thread float& out_alpha,
    thread float& out_beta
) {
    float a_out = 0.0f, b_out = 0.0f;
    scar_core_qw4_deltanet_gates_f32(a_log_v, dt_bias_v, a_raw_v, b_raw_v, &a_out, &b_out);
    out_alpha = a_out;
    out_beta  = b_out;
}

/* Wave B2/B3: Single-source normal-range predicate (|x| in {0} U [2^-40, 2^40], rejects NaN/Inf/subnormals).
 * Shared by msl_qw4_simd32_dot_2e_tg_dev, msl_qw4_raw_f16_vec4_chunk_step, k_qw4_raw_f16_gemv,
 * k_qw4_raw_f16_gemm & k_qw4_scache_mh_update. */
inline bool msl_qw4_f32x4_is_fast_normal(float4 xv4) {
    uint4 ax = as_type<uint4>(xv4) & uint4(0x7FFFFFFFu);
    bool4 bad = (ax != uint4(0u)) &&
                ((ax < uint4(SCAR_QW4_RAW_FAST_ABS_LO_BITS)) ||
                 (ax > uint4(SCAR_QW4_RAW_FAST_ABS_HI_BITS)));
    return !any(bad);
}

/* SIMD32 hybrid normal-range / exact 2^E product-exponent dot product (threadgroup a x device b):
 * zero TG barriers, Law-7 FTZ/overflow/contrast-immune, Law-8 16B alignment guarded. */
template <typename PtrA>
inline void msl_qw4_simd32_dot_2e_exact_generic(
    PtrA a,
    device const float* b,
    uint len,
    uint lane,
    thread float& out_dot_s,
    thread int&   out_max_ep
) {
    int local_max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (len <= 256u) {
        float p_m[8];
        int   p_e[8];
        uint  cnt = 0u;
        for (uint c = lane; c < len; c += 32u) {
            uint au = as_type<uint>(msl_sanitize_f32(a[c]));
            uint bu = as_type<uint>(msl_sanitize_f32(b[c]));
            float pm = 0.0f;
            int   pe = SCAR_QW4_EMPTY_EXP_SENTINEL;
            if ((au & 0x7FFFFFFFu) != 0u && (bu & 0x7FFFFFFFu) != 0u) {
                int ea = 0, eb = 0;
                float am = msl_frexp_ieee_bits(au, ea);
                float bm = msl_frexp_ieee_bits(bu, eb);
                pm = am * bm;
                pe = ea + eb;
                if (pe > local_max_ep) local_max_ep = pe;
            }
            p_m[cnt] = pm;
            p_e[cnt] = pe;
            cnt++;
        }
        int max_ep = simd_max(local_max_ep);
        float acc = 0.0f;
        if (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) {
            for (uint k = 0u; k < cnt; ++k) {
                int de = p_e[k] - max_ep;
                if (p_m[k] != 0.0f && de >= -60) {
                    acc += p_m[k] * msl_pow2_exact_f32(de);
                }
            }
        }
        out_dot_s  = simd_sum(acc);
        out_max_ep = max_ep;
        return;
    }
    for (uint c = lane; c < len; c += 32u) {
        uint au = as_type<uint>(msl_sanitize_f32(a[c]));
        uint bu = as_type<uint>(msl_sanitize_f32(b[c]));
        if ((au & 0x7FFFFFFFu) != 0u && (bu & 0x7FFFFFFFu) != 0u) {
            int ea = 0, eb = 0;
            (void)msl_frexp_ieee_bits(au, ea);
            (void)msl_frexp_ieee_bits(bu, eb);
            int pe = ea + eb;
            if (pe > local_max_ep) local_max_ep = pe;
        }
    }
    int max_ep = simd_max(local_max_ep);
    float acc = 0.0f;
    if (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) {
        for (uint c = lane; c < len; c += 32u) {
            uint au = as_type<uint>(msl_sanitize_f32(a[c]));
            uint bu = as_type<uint>(msl_sanitize_f32(b[c]));
            if ((au & 0x7FFFFFFFu) != 0u && (bu & 0x7FFFFFFFu) != 0u) {
                int ea = 0, eb = 0;
                float am = msl_frexp_ieee_bits(au, ea);
                float bm = msl_frexp_ieee_bits(bu, eb);
                int de = (ea + eb) - max_ep;
                if (de >= -60) {
                    acc += (am * bm) * msl_pow2_exact_f32(de);
                }
            }
        }
    }
    out_dot_s  = simd_sum(acc);
    out_max_ep = max_ep;
}

/* Wave 2L-1 DRY: 128-bit aligned vector load overloads for threadgroup & device address spaces (zero scalar load regression). */
inline float4 msl_load_aligned_f32x4(threadgroup const float* a, uint c4) {
    return reinterpret_cast<threadgroup const float4*>(a)[c4];
}
inline float4 msl_load_aligned_f32x4(device const float* a, uint c4) {
    return reinterpret_cast<device const float4*>(a)[c4];
}

template <typename PtrA>
inline void msl_qw4_simd32_dot_2e_tg_dev(
    PtrA a,
    device const float* b,
    uint len,
    uint lane,
    thread float& out_dot_s,
    thread int&   out_max_ep
) {
    if ((len & 3u) == 0u && len <= SCAR_QW4_MAX_HEAD_DIM &&
        (ulong(a) & 15UL) == 0UL && (ulong(b) & 15UL) == 0UL) {
        uint n4 = len >> 2;
        bool ok = true;
        float acc = 0.0f;
        device const float4* b4 = reinterpret_cast<device const float4*>(b);
        for (uint c4 = lane; c4 < n4; c4 += 32u) {
            float4 va = msl_load_aligned_f32x4(a, c4);
            float4 vb = b4[c4];
            if (!msl_qw4_f32x4_is_fast_normal(va) || !msl_qw4_f32x4_is_fast_normal(vb)) {
                ok = false;
            } else {
                acc += dot(va, vb);
            }
        }
        if (simd_min(ok ? 1u : 0u) != 0u) {
            float s = simd_sum(acc);
            if (scar_core_isfinite_f32(s)) {
                out_dot_s  = s;
                out_max_ep = 0;
                return;
            }
        }
    }
    msl_qw4_simd32_dot_2e_exact_generic(a, b, len, lane, out_dot_s, out_max_ep);
}

/* Wave 2G-1 DRY: FP16x4 fast-normal check (rejects NaN, Inf, and FP16 subnormals for Law-7 AGX-FTZ safety). */
inline bool msl_qw4_f16x4_is_fast_normal(ushort4 uh) {
    ushort4 eb = uh & ushort4(0x7C00u);
    ushort4 mn = uh & ushort4(0x03FFu);
    bool4 bad_h = (eb == ushort4(0x7C00u)) || ((eb == ushort4(0u)) && (mn != ushort4(0u)));
    return !any(bad_h);
}

template <typename PtrA>
inline void msl_qw4_simd32_dot_2e_exact_f16_generic(
    PtrA a,
    device const ushort* b_u16,
    uint len,
    uint lane,
    thread float& out_dot_s,
    thread int&   out_max_ep
) {
    int local_max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint c = lane; c < len; c += 32u) {
        uint au = as_type<uint>(msl_sanitize_f32(a[c]));
        uint bu = as_type<uint>(msl_qw4_f16_to_f32_finite(b_u16[c]));
        if ((au & 0x7FFFFFFFu) != 0u && (bu & 0x7FFFFFFFu) != 0u) {
            int ea = 0, eb = 0;
            (void)msl_frexp_ieee_bits(au, ea);
            (void)msl_frexp_ieee_bits(bu, eb);
            int pe = ea + eb;
            if (pe > local_max_ep) local_max_ep = pe;
        }
    }
    int max_ep = simd_max(local_max_ep);
    float acc = 0.0f;
    if (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) {
        for (uint c = lane; c < len; c += 32u) {
            uint au = as_type<uint>(msl_sanitize_f32(a[c]));
            uint bu = as_type<uint>(msl_qw4_f16_to_f32_finite(b_u16[c]));
            if ((au & 0x7FFFFFFFu) != 0u && (bu & 0x7FFFFFFFu) != 0u) {
                int ea = 0, eb = 0;
                float am = msl_frexp_ieee_bits(au, ea);
                float bm = msl_frexp_ieee_bits(bu, eb);
                int de = (ea + eb) - max_ep;
                if (de >= -60) {
                    acc += (am * bm) * msl_pow2_exact_f32(de);
                }
            }
        }
    }
    out_dot_s  = simd_sum(acc);
    out_max_ep = max_ep;
}

/* Wave 2D-2/2L-1: SIMD32 hybrid normal / exact 2^E dot product (<PtrA> float a x device FP16 ushort b_u16).
 * Law-7 AGX-FTZ-immune via msl_qw4_f16_to_f32_finite; Law-8 16B/8B alignment guarded on float4/ushort4 fast path. */
template <typename PtrA>
inline void msl_qw4_simd32_dot_2e_tg_dev_f16(
    PtrA a,
    device const ushort* b_u16,
    uint len,
    uint lane,
    thread float& out_dot_s,
    thread int&   out_max_ep
) {
    if ((len & 3u) == 0u && len <= SCAR_QW4_MAX_HEAD_DIM &&
        (ulong(a) & 15UL) == 0UL && (ulong(b_u16) & 7UL) == 0UL) {
        uint n4 = len >> 2;
        bool ok = true;
        float acc = 0.0f;
        device const ushort4* b4 = reinterpret_cast<device const ushort4*>(b_u16);
        for (uint c4 = lane; c4 < n4; c4 += 32u) {
            float4 va = msl_load_aligned_f32x4(a, c4);
            ushort4 uh = b4[c4];
            if (!msl_qw4_f32x4_is_fast_normal(va) || !msl_qw4_f16x4_is_fast_normal(uh)) {
                ok = false;
            } else {
                float4 vb = float4(as_type<half4>(uh));
                acc += dot(va, vb);
            }
        }
        if (simd_min(ok ? 1u : 0u) != 0u) {
            float s = simd_sum(acc);
            if (scar_core_isfinite_f32(s)) {
                out_dot_s  = s;
                out_max_ep = 0;
                return;
            }
        }
    }
    msl_qw4_simd32_dot_2e_exact_f16_generic(a, b_u16, len, lane, out_dot_s, out_max_ep);
}

/* Wave 2D-2: Single-source inline Ring K/V element loader (FP32 exact or 2^E-equilibrated FP16 decode). */
inline float msl_qw4_ring_load_f32(
    device const float* ring_buf,
    ulong row_base,
    uint c,
    uint hd,
    uint rl,
    uint gslot,
    bool is_fp16,
    bool is_v,
    device const uint* ring_aux,
    uint kvexp_off
) {
    if (!is_fp16) return msl_sanitize_f32(ring_buf[row_base + ulong(c)]);
    uint hkv = c / hd;
    uint pk  = ring_aux[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(gslot)];
    int e    = is_v ? scar_core_qw4_ring_fp16_unpack_v_exp(pk) : scar_core_qw4_ring_fp16_unpack_k_exp(pk);
    ushort sh = (reinterpret_cast<device const ushort*>(ring_buf))[row_base + ulong(c)];
    return scar_core_qw4_ring_fp16_decode_elem_f32(uint(sh), e);
}

/* Indirect slot + multi-pool resolver shared by standalone Block-GEMV (mode=0) & MoE (mode=1/2/3). */
inline device const uchar* msl_qw4_resolve_gemv_slot(
    ScarGpuBlockGemvParams standalone_gp,
    device const uchar* blob_base0,
    device const uchar* blob_base1,
    device const uchar* blob_base2,
    device const uchar* blob_base3,
    device const ScarGpuMoeExpertSlot* moe_slots,
    device const uint* topk_ids,
    ScarGpuQw4ElemParams ep, /* mode: 0=standalone, 1=moe_gate_up, 2=moe_down, 3=direct_slot(aux0) */
    uint slot_y,
    thread ScarGpuBlockGemvParams& out_gp
) {
    if (ep.mode == 0u) {
        out_gp = standalone_gp;
        return blob_base0;
    }
    ScarGpuMoeExpertSlot sl;
    if (ep.mode == 1u || ep.mode == 5u) {
        uint eid = topk_ids[slot_y];
        sl = moe_slots[eid * 2u + 0u];
    } else if (ep.mode == 2u) {
        uint eid = topk_ids[slot_y];
        sl = moe_slots[eid * 2u + 1u];
    } else {
        sl = moe_slots[ep.aux0];
    }
    out_gp = sl.gemv;
    uint pidx = sl.pool_idx & 3u;
    device const uchar* base = (pidx == 1u) ? blob_base1
                             : ((pidx == 2u) ? blob_base2
                             : ((pidx == 3u) ? blob_base3 : blob_base0));
    return base + ulong(sl.blob_rel_offset);
}

/* Single-source per-column 2^E prescaling helper shared by k_qw4_gemv_prep_tiles & k_qw4_gemv_prep_tiles_blk64. */
inline void msl_qw4_prep_tile_elem_2e(
    device const uchar* blob,
    ulong cm_off,
    ulong ce_off,
    device const float* xr,
    uint c,
    uint cols,
    thread float& out_xm,
    thread int&   out_xe,
    thread int&   io_local_te
) {
    out_xm = 0.0f;
    out_xe = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (c < cols) {
        float cm_q = msl_qw4_f16_to_f32_finite(msl_qw4_ld_u16(blob, cm_off + ulong(c) * 2UL));
        int   ce2  = int(msl_qw4_ld_i16(blob, ce_off + ulong(c) * 2UL));
        uint  xv_u = as_type<uint>(msl_sanitize_f32(xr[c]));
        if ((xv_u & 0x7FFFFFFFu) != 0u && cm_q != 0.0f) {
            int fe = 0;
            float fm = msl_frexp_ieee_bits(xv_u, fe);
            int fe2 = 0;
            float pm = msl_frexp_ieee_bits(as_type<uint>(fm * cm_q), fe2);
            out_xm = pm;
            out_xe = fe + fe2 + ce2;
            if (out_xe > io_local_te) io_local_te = out_xe;
        }
    }
}

/* Wave B1 / 2F-2: Scan tile_e[0..n_tiles-1] once per SIMDgroup (or per token in GEMM).
 * Returns true iff FP16 block scales are active and all non-empty tiles span <= max_span. */
inline bool msl_qw4_scan_tile_e_span(
    device const int* tile_e,
    ulong t_off,
    uint n_tiles,
    uint lane,
    bool fp16_scales,
    thread int& out_max_e,
    int max_span = SCAR_QW4_FAST_TILE_E_SPAN
) {
    out_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (!fp16_scales) return false;
    int l_min = (-SCAR_QW4_EMPTY_EXP_SENTINEL);
    int l_max = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint ti = lane; ti < n_tiles; ti += 32u) {
        int te = tile_e[t_off + ulong(ti)];
        if (te > SCAR_QW4_EMPTY_EXP_FLOOR) {
            if (te < l_min) l_min = te;
            if (te > l_max) l_max = te;
        }
    }
    int t_min = simd_min(l_min);
    int t_max = simd_max(l_max);
    out_max_e = t_max;
    if (t_max <= SCAR_QW4_EMPTY_EXP_FLOOR || t_min > t_max) return false;
    return (long(t_max) - long(t_min)) <= long(max_span);
}

/* Stage 2F-2: Single-source chunk & slot resolver shared by k_qw4_block_gemm & k_qw4_block_gemm_i4_sgm.
 * Sets out_t_cnt = 0u when tg_y is out of bounds or chunk is empty (caller returns uniformly). */
inline device const uchar* msl_qw4_resolve_gemm_chunk(
    constant ScarGpuBlockGemvParams&   standalone_gp,
    device const uchar*                blob_base0,
    device const uchar*                blob_base1,
    device const uchar*                blob_base2,
    device const uchar*                blob_base3,
    device const ScarGpuMoeExpertSlot* moe_slots,
    device const ScarGpuMoeGemmChunk*  chunks,
    device const uint*                 assign_dst,
    device const uint*                 moe_meta,
    constant ScarGpuQw4ElemParams&     ep,
    uint                               tg_y,
    uint                               max_tm,
    thread uint&                       out_start_a,
    thread uint&                       out_t_cnt,
    thread ScarGpuBlockGemvParams&     out_gp
) {
    out_start_a = 0u;
    out_t_cnt   = 0u;
    if (ep.mode == 0u) {
        out_start_a = tg_y * max_tm;
        if (out_start_a >= ep.aux0) return blob_base0;
        out_t_cnt = min(max_tm, ep.aux0 - out_start_a);
        out_gp    = standalone_gp;
        return blob_base0;
    }
    if (ep.num_groups != 0u && tg_y >= moe_meta[1]) return blob_base0;
    ScarGpuMoeGemmChunk ch = chunks[tg_y];
    out_start_a = ch.start_assign;
    out_t_cnt   = min(ch.t_cnt, max_tm);
    if (out_t_cnt == 0u) return blob_base0;
    ScarGpuQw4ElemParams res_ep = {};
    res_ep.mode = 3u;
    res_ep.aux0 = ch.slot_idx * 2u + ((ep.mode == 2u) ? 1u : 0u);
    return msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, assign_dst, res_ep, 0u, out_gp);
}

/* Stage 2F-2 / Wave 2J-4 DRY: Single-source exact 2^E COL_SPIKE_FP16 term accumulators shared by k_qw4_block_gemv, k_qw4_block_gemm & k_qw4_block_gemm_i4_sgm. */
inline void msl_qw4_col_spike_accum_xm_2e(
    float         v_finite,
    float         xm,
    int           xe,
    thread float& acc_m,
    thread int&   acc_e
) {
    if (v_finite == 0.0f || xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) return;
    int pe = 0;
    float pm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(v_finite * xm)), pe);
    if (pm != 0.0f) {
        msl_add_scaled_2e_f32(acc_m, acc_e, pm, xe + pe, acc_m, acc_e);
    }
}

inline void msl_qw4_col_spike_term_2e(
    float               v_finite,
    device const float* x_col_m,
    device const int*   x_col_e,
    ulong               s_t,
    uint                cid,
    thread float&       acc_m,
    thread int&         acc_e
) {
    msl_qw4_col_spike_accum_xm_2e(v_finite, x_col_m[s_t + ulong(cid)], x_col_e[s_t + ulong(cid)], acc_m, acc_e);
}

/* Stage 2F-2: Single-source SIMD32 exact 2^E raw-FP16 row dot shared by k_qw4_raw_f16_gemm & k_qw4_raw_f16_gemm_sgm cold fallback. */
inline float msl_qw4_raw_f16_row_exact_2e(
    device const ushort* w_row,
    device const float*  x_row,
    uint                 cols,
    uint                 use_alpha,
    float                alpha,
    uint                 mode,
    uint                 lane
) {
    float lane_m = 0.0f;
    int   lane_e = 0;
    for (uint c = lane; c < cols; c += 32u) {
        uint wu = as_type<uint>(msl_qw4_f16_to_f32_finite(w_row[c]));
        uint xu = as_type<uint>(msl_sanitize_f32(x_row[c]));
        msl_qw4_fma_2e_bits(wu, xu, lane_m, lane_e);
    }
    int lane_e_eff = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
    int row_max_e  = simd_max(lane_e_eff);
    float lane_s = (row_max_e > SCAR_QW4_EMPTY_EXP_SENTINEL && lane_m != 0.0f)
        ? msl_ldexp_2e_ftz_safe(lane_m, lane_e - row_max_e) : 0.0f;
    float sum_s = simd_sum(lane_s);
    return (lane == 0u) ? msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, alpha, mode) : 0.0f;
}

/* Wave 2I-1/2I-2 DRY: Scalar Law-7 FP16/pow2/sub-half helpers (hoisted above SCAR_MSL_ENABLE_SGM so non-SGM AOT builds cleanly). */
inline half msl_qw4_f16_bits_to_half_finite(ushort sh) {
    ushort mag = sh & ushort(0x7FFFu);
    return (mag == ushort(0u) || mag >= ushort(0x7C00u)) ? half(0.0h) : as_type<half>(sh);
}

/* Wave 2I-1 DRY: 0.0-ULP AGX-FTZ-immune pure-integer power-of-2 scaling (zero FP32 multiply -> zero FTZ/overflow;
 * handles any normal FP32 input/output across exp_delta in [-254, +254], falling back to msl_ldexp_2e_ftz_safe). */
inline float msl_qw4_f32_scale_pow2_f32(float raw, uint raw_ax, int exp_delta) {
    if (raw_ax == 0u) return 0.0f;
    uint be = raw_ax >> 23u;
    if (be >= 1u && be <= 254u && exp_delta >= -254 && exp_delta <= 254) {
        int nbe = int(be) + exp_delta;
        if (nbe >= 1 && nbe <= 254) {
            return as_type<float>((as_type<uint>(raw) & 0x807FFFFFu) | (uint(nbe) << 23u));
        }
    }
    return msl_ldexp_2e_ftz_safe(raw, exp_delta);
}

/* Stage 2F-2/2I-2: Exact Holder sub-half rounding-error bound (FTZ- & FP32-underflow-immune)
 * shared by k_qw4_block_gemm_i4_sgm, k_qw4_raw_f16_gemm_sgm, SCACHE_PREP_Q_SO2 & k_qw4_scache_score_precomp.
 * Inspects pre-multiply raw_ax != 0 so [1e30, 1e-16] / [1e20, 1e-20] underflow never wipes loc_sub;
 * uses exact |scaled_v - float(half(scaled_v))| (<= 2^-25 for [2^-24, 2^-14)) so real LLM tokens have ~0% false fallback
 * while catching [1.0, 2.682e-7] (11.1% subnormal rounding) and [1.0, 1e-10] 100% deterministically! */
inline float msl_qw4_sgm_subhalf_err(uint raw_ax, float scaled_v) {
    if (raw_ax == 0u) return 0.0f;
    uint ax = as_type<uint>(scaled_v) & 0x7FFFFFFFu;
    if (ax >= SCAR_QW4_FAST_BS_MIN_BITS) return 0.0f; /* >= 2^-14: full 10-bit normal FP16 */
    if (ax < 0x00800000u) return msl_pow2_exact_f32(-120); /* FP32 subnormal/underflow -> FTZ-immune sentinel */
    return fabs(scaled_v - float(half(scaled_v)));
}

/* Wave 2J-2 DRY: 4-lane vectorized Holder sub-half error accumulator shared by i4_sgm & raw_f16_sgm (hoisted above SCAR_MSL_ENABLE_SGM). */
inline float msl_qw4_sgm_subhalf_err4(float4 rv, float4 fv) {
    return msl_qw4_sgm_subhalf_err(as_type<uint>(rv.x) & 0x7FFFFFFFu, fv.x) +
           msl_qw4_sgm_subhalf_err(as_type<uint>(rv.y) & 0x7FFFFFFFu, fv.y) +
           msl_qw4_sgm_subhalf_err(as_type<uint>(rv.z) & 0x7FFFFFFFu, fv.z) +
           msl_qw4_sgm_subhalf_err(as_type<uint>(rv.w) & 0x7FFFFFFFu, fv.w);
}

#if (!defined(SCAR_MSL_ENABLE_SGM) || (SCAR_MSL_ENABLE_SGM != 0)) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230)
/* Stage 2F-2 / Wave 2I-1 / 2J-2: Single-source templated Apple7+ simdgroup_matrix MMA micro-step & SRAM store.
 * Streams a single ma fragment across MR row blocks (MT+1 operand regs instead of MR+MT) and supports:
 *   <2,2> in k_qw4_raw_f16_gemm_sgm & k_qw4_scache_score_precomp (16x16/SG),
 *   <2,4,4,4> in k_qw4_block_gemm_i4_sgm half-skip t_cnt<=32 (16x32/SG, 4x1 SGs 100% busy),
 *   <4,4,4,4> in k_qw4_block_gemm_i4_sgm full tile t_cnt>32 (32x32/SG, 2x2 SGs). */
template <uint MR, uint MT, uint MR_CAP = MR, uint MT_CAP = MT>
inline void msl_qw4_sgm_mma_step(
    threadgroup const half* s_w_base,
    threadgroup const half* s_x_base,
    uint sg_r,
    uint sg_t,
    uint k_off,
    ulong a_stride,
    ulong b_stride,
    thread simdgroup_float8x8 acc[MR_CAP][MT_CAP]
) {
    static_assert(MR <= MR_CAP && MT <= MT_CAP, "msl_qw4_sgm_mma_step tile exceeds accumulator capacity");
    simdgroup_half8x8 mb[MT];
    #pragma unroll
    for (uint j = 0u; j < MT; ++j) {
        simdgroup_load(mb[j], s_x_base + ulong(sg_t + j * 8u) * b_stride + ulong(k_off), b_stride, ulong2(0, 0), true);
    }
    #pragma unroll
    for (uint i = 0u; i < MR; ++i) {
        simdgroup_half8x8 ma;
        simdgroup_load(ma, s_w_base + ulong(sg_r + i * 8u) * a_stride + ulong(k_off), a_stride, ulong2(0, 0), false);
        #pragma unroll
        for (uint j = 0u; j < MT; ++j) {
            simdgroup_multiply_accumulate(acc[i][j], ma, mb[j], acc[i][j]);
        }
    }
}

template <uint MR, uint MT, uint MR_CAP = MR, uint MT_CAP = MT>
inline void msl_qw4_sgm_store(
    thread simdgroup_float8x8 acc[MR_CAP][MT_CAP],
    threadgroup float* s_out_base,
    uint sg_r,
    uint sg_t,
    ulong out_stride
) {
    static_assert(MR <= MR_CAP && MT <= MT_CAP, "msl_qw4_sgm_store tile exceeds accumulator capacity");
    #pragma unroll
    for (uint i = 0u; i < MR; ++i) {
        #pragma unroll
        for (uint j = 0u; j < MT; ++j) {
            simdgroup_store(acc[i][j], s_out_base + ulong(sg_r + i * 8u) * out_stride + ulong(sg_t + j * 8u), out_stride, ulong2(0, 0), false);
        }
    }
}
#endif

/* Wave B1: Exact slow-path 2^E block accumulation helper shared by k_qw4_block_gemv & k_qw4_block_gemm. */
inline void msl_qw4_block_accum_2e(
    float p,
    uint  bs_u,
    int   te,
    thread float& lane_m,
    thread int&   lane_e
) {
    int b_e = 0, d_e = 0;
    float b_m = msl_frexp_ieee_bits(bs_u, b_e);
    float d_m = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(p * b_m)), d_e);
    if (d_m != 0.0f) {
        msl_add_scaled_2e_f32(lane_m, lane_e, d_m, te + b_e + d_e, lane_m, lane_e);
    }
}

/* Wave B1/B2: Hybrid normal-range fast-path / Law-7 2^E fallback block accumulator (zero simd_shuffle_xor in fast path!).
 * Proof of zero AGX FTZ (even under arbitrary 24-bit cancellation!) & zero overflow in fast path:
 *   |p| in [2^-24, 2^80], bs in [2^-14, 2^16), t_scale = 2^(te - t_max_e) in [2^-64, 1]
 *   => |term| >= 2^-102 => ULP(term) >= 2^-125 > 2^-126 (exact integer multiples of 2^-125 => Sterbenz cancel never subnormal!),
 *   and |term| < 2^96 << 2^128 (zero overflow even for unnormalized FWHT_WIDE). */
inline void msl_qw4_block_accum_hybrid(
    float p,
    uint  bs_u,
    int   te,
    bool  fast_ok,
    float t_scale,
    uint  sub4,
    thread float& fast_acc,
    thread float& lane_m,
    thread int&   lane_e
) {
    if (fast_ok) {
        if (te > SCAR_QW4_EMPTY_EXP_FLOOR && p != 0.0f) {
            uint p_abs_u = as_type<uint>(p) & 0x7FFFFFFFu;
            if (bs_u >= SCAR_QW4_FAST_BS_MIN_BITS &&
                p_abs_u >= SCAR_QW4_FAST_PDOT_MIN_BITS &&
                p_abs_u <= SCAR_QW4_FAST_PDOT_MAX_BITS) {
                fast_acc += p * (as_type<float>(bs_u) * t_scale);
            } else {
                msl_qw4_block_accum_2e(p, bs_u, te, lane_m, lane_e);
            }
        }
    } else {
        p += simd_shuffle_xor(p, 1u);
        p += simd_shuffle_xor(p, 2u);
        if (sub4 == 0u && te > SCAR_QW4_EMPTY_EXP_FLOOR && p != 0.0f) {
            msl_qw4_block_accum_2e(p, bs_u, te, lane_m, lane_e);
        }
    }
}

/* Wave B2: Reduce normal-range fast accumulator across all 32 SIMD lanes ONCE, then merge into (lane_m, lane_e) on lane 0 ONLY. */
inline void msl_qw4_merge_fast_acc_2e(
    float fast_acc,
    int   t_max_e,
    uint  lane,
    thread float& lane_m,
    thread int&   lane_e
) {
    float fsum = simd_sum(msl_sanitize_f32(fast_acc));
    if (lane == 0u) {
        uint fu = as_type<uint>(msl_sanitize_f32(fsum));
        if ((fu & 0x7FFFFFFFu) != 0u) {
            int fe = 0;
            float fm = msl_frexp_ieee_bits(fu, fe);
            if (fm != 0.0f) {
                msl_add_scaled_2e_f32(lane_m, lane_e, fm, t_max_e + fe, lane_m, lane_e);
            }
        }
    }
}

/* Wave B1: Single-source row/token finalizer shared by k_qw4_block_gemv & k_qw4_block_gemm. */
inline float msl_qw4_block_finalize_row_2e(
    float  fast_acc,
    int    t_max_e,
    bool   fast_only,
    float  lane_m,
    int    lane_e,
    ushort rm_h,
    int    re2,
    uint   lane
) {
    float row_sum = 0.0f;
    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (fast_only) {
        row_sum = simd_sum(msl_sanitize_f32(fast_acc));
        row_max_e = t_max_e;
    } else {
        int lane_e_key = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
        row_max_e = simd_max(lane_e_key);
        float row_val = (lane_m != 0.0f && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR)
            ? msl_ldexp_2e_ftz_safe(lane_m, lane_e - row_max_e) : 0.0f;
        row_sum = simd_sum(msl_sanitize_f32(row_val));
    }
    if (lane == 0u && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR && row_sum != 0.0f) {
        return msl_sanitize_f32(
            msl_unscale_bilateral_2e_f32(msl_sanitize_f32(row_sum), rm_h, re2, SCAR_FP16_ONE_BITS, row_max_e));
    }
    return 0.0f;
}

/* Wave B1/B2: Single-source hybrid normal-range / Law-7 2^E 128-col chunk step shared by k_qw4_raw_f16_gemv & k_qw4_raw_f16_gemm.
 * Normal-range fast-path proof: |x| in {0} U [2^-40, 2^40] & finite FP16 |w| in [2^-24, 2^16) => |w*x| in [2^-64, 2^56]. */
inline void msl_qw4_raw_f16_vec4_chunk_step(
    float4 w4,
    float4 xv4,
    bool   in_bounds,
    uint   lane,
    thread float& fast_acc,
    thread float& row_m,
    thread int&   row_e
) {
    bool ok = !in_bounds || msl_qw4_f32x4_is_fast_normal(xv4);
    if (simd_min(ok ? 1u : 0u) != 0u) {
        if (in_bounds) {
            fast_acc += dot(w4, xv4);
        }
        return;
    }
    float4 xm4 = float4(0.0f);
    int4   xe4 = int4(SCAR_QW4_EMPTY_EXP_SENTINEL);
    int local_emax = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (in_bounds) {
        /* Only active finite non-zero (w, x) pairs set e_chunk (zero-weight 1e35 immunity!). */
        uint xu0 = as_type<uint>(msl_sanitize_f32(xv4.x));
        uint xu1 = as_type<uint>(msl_sanitize_f32(xv4.y));
        uint xu2 = as_type<uint>(msl_sanitize_f32(xv4.z));
        uint xu3 = as_type<uint>(msl_sanitize_f32(xv4.w));
        if (w4.x != 0.0f && (xu0 & 0x7FFFFFFFu) != 0u) { int e = 0; xm4.x = msl_frexp_ieee_bits(xu0, e); xe4.x = e; if (e > local_emax) local_emax = e; }
        if (w4.y != 0.0f && (xu1 & 0x7FFFFFFFu) != 0u) { int e = 0; xm4.y = msl_frexp_ieee_bits(xu1, e); xe4.y = e; if (e > local_emax) local_emax = e; }
        if (w4.z != 0.0f && (xu2 & 0x7FFFFFFFu) != 0u) { int e = 0; xm4.z = msl_frexp_ieee_bits(xu2, e); xe4.z = e; if (e > local_emax) local_emax = e; }
        if (w4.w != 0.0f && (xu3 & 0x7FFFFFFFu) != 0u) { int e = 0; xm4.w = msl_frexp_ieee_bits(xu3, e); xe4.w = e; if (e > local_emax) local_emax = e; }
    }
    int e_chunk = simd_max(local_emax);
    if (e_chunk > SCAR_QW4_EMPTY_EXP_FLOOR) {
        float4 xs4 = float4(
            (xm4.x != 0.0f && (xe4.x - e_chunk) >= -125) ? (xm4.x * msl_pow2_exact_f32(xe4.x - e_chunk)) : 0.0f,
            (xm4.y != 0.0f && (xe4.y - e_chunk) >= -125) ? (xm4.y * msl_pow2_exact_f32(xe4.y - e_chunk)) : 0.0f,
            (xm4.z != 0.0f && (xe4.z - e_chunk) >= -125) ? (xm4.z * msl_pow2_exact_f32(xe4.z - e_chunk)) : 0.0f,
            (xm4.w != 0.0f && (xe4.w - e_chunk) >= -125) ? (xm4.w * msl_pow2_exact_f32(xe4.w - e_chunk)) : 0.0f);
        float chunk_sum = simd_sum(dot(w4, xs4));
        if (lane == 0u && chunk_sum != 0.0f) {
            uint cu = as_type<uint>(msl_sanitize_f32(chunk_sum));
            if ((cu & 0x7FFFFFFFu) != 0u) {
                int ce = 0;
                float cm = msl_frexp_ieee_bits(cu, ce);
                msl_add_scaled_2e_f32(row_m, row_e, cm, e_chunk + ce, row_m, row_e);
            }
        }
    }
}

/* Wave B1: Single-source vec4 finalizer merging fast_acc + (row_m, row_e) into (sum_s, row_max_e). */
inline void msl_qw4_raw_f16_vec4_finalize(
    float fast_acc,
    float row_m,
    int   row_e,
    uint  lane,
    thread float& out_sum_s,
    thread int&   out_row_max_e
) {
    float fsum = simd_sum(msl_sanitize_f32(fast_acc));
    if (lane == 0u) {
        uint fu = as_type<uint>(msl_sanitize_f32(fsum));
        if (row_m == 0.0f) {
            if ((fu & 0x7FFFFFFFu) != 0u) {
                int fe = 0;
                out_sum_s = msl_frexp_ieee_bits(fu, fe);
                out_row_max_e = fe;
            }
        } else {
            if ((fu & 0x7FFFFFFFu) != 0u) {
                int fe = 0;
                float fm = msl_frexp_ieee_bits(fu, fe);
                if (fm != 0.0f) {
                    msl_add_scaled_2e_f32(row_m, row_e, fm, fe, row_m, row_e);
                }
            }
            if (row_m != 0.0f) {
                out_sum_s = row_m;
                out_row_max_e = row_e;
            }
        }
    }
}

inline int4 msl_qw4_round_clamp_lat_i4(float4 v) {
    int4 out = int4(0);
    if (scar_core_isfinite_f32(v.x)) out.x = int(clamp(rint(v.x), -8.0f, 8.0f));
    if (scar_core_isfinite_f32(v.y)) out.y = int(clamp(rint(v.y), -8.0f, 8.0f));
    if (scar_core_isfinite_f32(v.z)) out.z = int(clamp(rint(v.z), -8.0f, 8.0f));
    if (scar_core_isfinite_f32(v.w)) out.w = int(clamp(rint(v.w), -8.0f, 8.0f));
    return out;
}

inline void msl_qw4_init_lat_lut_smem(
    uint                       codec_mode,
    device const float4*       e8_lut4,
    device const float4*       d4_lut4,
    device const uint4*        e8h10_lut4,
    threadgroup Qw4LatLutSmem& s_lut,
    uint                       tid,
    uint                       tg_size
) {
    if (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8 || scar_core_sci2d_is_twisted_e8(codec_mode) != 0) {
        for (uint i = tid; i < 512u; i += tg_size) {
            s_lut.e8_2x[i] = char4(msl_qw4_round_clamp_lat_i4(e8_lut4[i] * 2.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (scar_core_sci2d_is_e8h(codec_mode) != 0) {
        for (uint oi = tid; oi < 256u; oi += tg_size) {
            s_lut.e8h_u16[oi] = ushort(scar_core_e8h_orbit_pack_u16(oi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (scar_core_sci2d_is_e8h10(codec_mode) != 0) {
        for (uint i = tid; i < 128u; i += tg_size) {
            s_lut.e8h_u4[i] = e8h10_lut4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
        for (uint i = tid; i < 256u; i += tg_size) {
            s_lut.d4_q[i] = char4(msl_qw4_round_clamp_lat_i4(d4_lut4[i] * scar_core_d4_canon_inv_shell_mul_f32(i)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float4 msl_qw4_d4_unpack_quad_f32x4(
    threadgroup const Qw4LatLutSmem& s_lut,
    uchar                            code
) {
    return float4(s_lut.d4_q[uint(code)]) * scar_core_d4_canon_shell_mul_f32(uint(code));
}

inline float msl_qw4_e8_octad_dot_f32(
    threadgroup const Qw4LatLutSmem& s_lut,
    uchar                            code,
    float                            smul,
    float4                           x0,
    float4                           x1,
    float                            acc = 0.0f
) {
    uint loff = uint(code) * 2u;
    float d = dot(float4(s_lut.e8_2x[loff + 0u]), x0) + dot(float4(s_lut.e8_2x[loff + 1u]), x1);
    return fma(d, 0.5f * smul, acc);
}

inline float msl_qw4_d4_quad_dot_f32(
    threadgroup const Qw4LatLutSmem& s_lut,
    uchar                            code,
    float4                           x0
) {
    return dot(msl_qw4_d4_unpack_quad_f32x4(s_lut, code), x0);
}

/* Wave 2J-4 / U2B / U2C-1 DRY: Single-source 16-column sub4 block dot across INT4_BLK64, GOSSET_E8 (+E8-MS), E8H_12B, E8H_14B_PURE & D4_VQ4. */
inline float msl_qw4_block_sub4_dot(
    device const uchar*                  blob,
    thread const ScarGpuBlockGemvParams& gp,
    threadgroup const Qw4LatLutSmem&     s_lut,
    uint                                 blk,
    uint                                 c_stride,
    bool                                 use_e8_ms,
    uint                                 sub4,
    device const float4*                 xblk4
) {
    ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
    if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        uint xb = sub4 * 4u;
        uint2 w2 = *(reinterpret_cast<device const uint2*>(blob + coff + ulong(sub4) * 8UL));
        return msl_qw4_int4_dot16_u2(w2, xblk4[xb + 0u], xblk4[xb + 1u], xblk4[xb + 2u], xblk4[xb + 3u]);
    }
    float pd = 0.0f;
    if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
        ushort c2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
        if (c2 != 0u) {
            ushort sh16 = use_e8_ms
                ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
                : ushort(0u);
            uchar code0 = uchar(c2 & 0xFFu);
            if (code0 != 0u) {
                uint g0 = sub4 * 2u;
                float smul0 = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(uint(sh16), g0)) : 1.0f;
                pd = msl_qw4_e8_octad_dot_f32(s_lut, code0, smul0, xblk4[g0 * 2u + 0u], xblk4[g0 * 2u + 1u], pd);
            }
            uchar code1 = uchar(c2 >> 8u);
            if (code1 != 0u) {
                uint g1 = sub4 * 2u + 1u;
                float smul1 = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(uint(sh16), g1)) : 1.0f;
                pd = msl_qw4_e8_octad_dot_f32(s_lut, code1, smul1, xblk4[g1 * 2u + 0u], xblk4[g1 * 2u + 1u], pd);
            }
        }
    } else if (gp.codec_mode == SCAR_SCI2D_CODEC_E8H_12B) {
        ushort orb2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
        if (orb2 != 0u) {
            uchar hp = blob[coff + 8UL + ulong(sub4)];
            uint oi0 = uint(orb2 & 0xFFu);
            if (oi0 != 0u) {
                uint g0 = sub4 * 2u;
                pd = msl_qw4_e8h_octad_dot_f32(s_lut, oi0, scar_core_e8h_unpack_h4(uint(hp), 0u), xblk4[g0 * 2u + 0u], xblk4[g0 * 2u + 1u], pd);
            }
            uint oi1 = uint(orb2 >> 8u);
            if (oi1 != 0u) {
                uint g1 = sub4 * 2u + 1u;
                pd = msl_qw4_e8h_octad_dot_f32(s_lut, oi1, scar_core_e8h_unpack_h4(uint(hp), 1u), xblk4[g1 * 2u + 0u], xblk4[g1 * 2u + 1u], pd);
            }
        }
    } else if (scar_core_sci2d_is_e8h10(gp.codec_mode) != 0) {
        ushort orb2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
        ushort hi16 = *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL));
        uint hi4 = (uint(hi16) >> (sub4 * 4u)) & 0xFu;
        if ((uint(orb2) | hi4) != 0u) {
            uchar hp  = blob[coff + 8UL + ulong(sub4)];
            uint  g0  = sub4 * 2u;
            uint  oi0 = scar_core_e8h10_unpack_oi(uint(orb2), uint(hi16), g0);
            if (oi0 != 0u && oi0 <= SCAR_E8H10_MAX_ORBIT) {
                pd = msl_qw4_e8h_octad_dot_f32(s_lut, oi0, scar_core_e8h_unpack_h4(uint(hp), 0u), xblk4[g0 * 2u + 0u], xblk4[g0 * 2u + 1u], pd);
            }
            uint  g1  = g0 + 1u;
            uint  oi1 = scar_core_e8h10_unpack_oi(uint(orb2) >> 8u, uint(hi16), g1);
            if (oi1 != 0u && oi1 <= SCAR_E8H10_MAX_ORBIT) {
                pd = msl_qw4_e8h_octad_dot_f32(s_lut, oi1, scar_core_e8h_unpack_h4(uint(hp), 1u), xblk4[g1 * 2u + 0u], xblk4[g1 * 2u + 1u], pd);
            }
        }
    } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
        uint c4 = *(reinterpret_cast<device const uint*>(blob + coff + ulong(sub4) * 4UL));
        if (c4 != 0u) {
            uint g_base = sub4 * 4u;
            #pragma unroll
            for (uint qg = 0u; qg < 4u; ++qg) {
                uchar code = uchar((c4 >> (qg * 8u)) & 0xFFu);
                if (code != 0u) {
                    pd += msl_qw4_d4_quad_dot_f32(s_lut, code, xblk4[g_base + qg]);
                }
            }
        }
    }
    return pd;
}

/* Shared register-only Twisted-E8 sub4 code/rot16 loader with fast zero-skip (GEMV + GEMM fast & slow + SGM). */
inline bool msl_qw4_twisted_load_sub4_codes(
    device const uchar*                  blob,
    thread const ScarGpuBlockGemvParams& gp,
    ulong                                coff,
    uint                                 blk,
    uint                                 sub4,
    thread ushort&                       out_p1,
    thread ushort&                       out_p2,
    thread ushort&                       out_p3,
    thread ushort&                       out_rot16
) {
    bool is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8);
    ushort p1 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
    ushort p2 = *(reinterpret_cast<device const ushort*>(blob + coff + 8UL + ulong(sub4) * 2UL));
    ushort p3 = is_triple ? *(reinterpret_cast<device const ushort*>(blob + coff + 16UL + ulong(sub4) * 2UL)) : ushort(0u);
    if ((p1 | p2 | p3) == 0u) return false;
    out_p1    = p1;
    out_p2    = p2;
    out_p3    = p3;
    out_rot16 = (scar_core_sci2d_twisted_rot_active(gp.codec_mode, uint(p1), uint(p2)) != 0)
        ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
        : ushort(0u);
    return true;
}

/* Twisted-E8 & HOLO4_E8H orthogonal-duality B=1 GEMV sub4 dot: 0 Q_m compute, reads UNSCALED Q_pl^T x slices from x_rot tail
 * via exact algebraic offset xblk4 + plane * twist_pstride_f4 + g2 (0.5f * rho folds into 1 FMA!). */
inline float msl_qw4_block_sub4_dot_twisted_gemv(
    device const uchar*                  blob,
    thread const ScarGpuBlockGemvParams& gp,
    threadgroup const Qw4LatLutSmem&     s_lut,
    uint                                 blk,
    uint                                 c_stride,
    uint                                 sub4,
    device const float4*                 xblk4,
    ulong                                twist_pstride_f4
) {
    ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
    if (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) {
        ushort orb2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
        if (orb2 == 0u) return 0.0f;
        uchar  hp    = blob[coff + 8UL + ulong(sub4)];
        ushort rot16 = *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL));
        float  pd    = 0.0f;
        for (uint og = 0u; og < 2u; ++og) {
            uchar oi = uchar((orb2 >> (og * 8u)) & 0xFFu);
            if (oi == 0u) continue;
            uint g  = sub4 * 2u + og;
            uint h4 = scar_core_e8h_unpack_h4(uint(hp), og);
            uint rm = scar_core_e8_ms_unpack_octad(uint(rot16), g);
            device const float4* xt = xblk4 + ulong(rm) * twist_pstride_f4 + ulong(g * 2u);
            pd = msl_qw4_e8h_octad_dot_f32(s_lut, oi, h4, xt[0], xt[1], pd);
        }
        return pd;
    }
    ushort p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
    if (!msl_qw4_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, p1, p2, p3, rot16)) return 0.0f;
    bool is_joint  = (gp.codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8);
    bool is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8);
    float pd = 0.0f;
    for (uint og = 0u; og < 2u; ++og) {
        uint g  = sub4 * 2u + og;
        uint g2 = g * 2u;
        uchar c1 = uchar((p1 >> (og * 8u)) & 0xFFu);
        uchar c2 = uchar((p2 >> (og * 8u)) & 0xFFu);
        uint m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
        if (c1 != 0u) {
            device const float4* xt1 = is_joint
                ? (xblk4 + ulong(m2) * twist_pstride_f4 + ulong(g2))
                : (xblk4 + ulong(g2));
            pd = msl_qw4_e8_octad_dot_f32(s_lut, c1, 1.0f, xt1[0], xt1[1], pd);
        }
        if (c2 != 0u) {
            device const float4* xt2 = xblk4 + ulong(m2 + 1u) * twist_pstride_f4 + ulong(g2);
            pd = msl_qw4_e8_octad_dot_f32(s_lut, c2, SCAR_TWISTED_E8_RHO1_F32, xt2[0], xt2[1], pd);
        }
        if (is_triple) {
            uchar c3 = uchar((p3 >> (og * 8u)) & 0xFFu);
            if (c3 != 0u) {
                device const float4* xt3 = xblk4 + 2UL * twist_pstride_f4 + ulong(g2);
                pd = msl_qw4_e8_octad_dot_f32(s_lut, c3, SCAR_TWISTED_E8_RHO2_F32, xt3[0], xt3[1], pd);
            }
        }
    }
    return pd;
}

/* Wave U2B / U2C-1 DRY: Single-source direct octad-decode sub4 dot for ALL codecs 0..9 (no extra x_rot planes required).
 * Shared by k_qw4_block_gemm slow path AND k_qw4_block_gemm_i4_sgm Step C exact 2^E fallback (ep.beta == 0.0f). */
inline float msl_qw4_block_sub4_dot_direct(
    device const uchar*                  blob,
    thread const ScarGpuBlockGemvParams& gp,
    threadgroup const Qw4LatLutSmem&     s_lut,
    uint                                 blk,
    uint                                 c_stride,
    bool                                 use_e8_ms,
    uint                                 sub4,
    device const float4*                 xblk4
) {
    if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
        ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
        ushort p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
        if (!msl_qw4_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, p1, p2, p3, rot16)) return 0.0f;
        float pd = 0.0f;
        for (uint og = 0u; og < 2u; ++og) {
            uchar c1 = uchar((p1 >> (og * 8u)) & 0xFFu);
            uchar c2 = uchar((p2 >> (og * 8u)) & 0xFFu);
            uchar c3 = uchar((p3 >> (og * 8u)) & 0xFFu);
            if ((c1 | c2 | c3) == 0u) continue;
            uint g  = sub4 * 2u + og;
            uint m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
            float4 lv0, lv1;
            msl_qw4_twisted_decode_octad_f32(&s_lut, gp.codec_mode, c1, c2, c3, m2, lv0, lv1);
            pd += dot(lv0, xblk4[g * 2u + 0u]) + dot(lv1, xblk4[g * 2u + 1u]);
        }
        return pd;
    }
    if (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) {
        ulong coff = ulong(gp.codes_offset) + ulong(blk) * 12UL;
        ushort orb2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
        if (orb2 == 0u) return 0.0f;
        uchar  hp    = blob[coff + 8UL + ulong(sub4)];
        ushort rot16 = *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL));
        float  pd    = 0.0f;
        for (uint og = 0u; og < 2u; ++og) {
            uchar oi = uchar((orb2 >> (og * 8u)) & 0xFFu);
            if (oi == 0u) continue;
            uint g  = sub4 * 2u + og;
            uint h4 = scar_core_e8h_unpack_h4(uint(hp), og);
            uint rm = scar_core_e8_ms_unpack_octad(uint(rot16), g);
            float4 lv0, lv1;
            msl_qw4_e8h_sram_octad_f32(s_lut, oi, h4, rm, lv0, lv1);
            pd += dot(lv0, xblk4[g * 2u + 0u]) + dot(lv1, xblk4[g * 2u + 1u]);
        }
        return pd;
    }
    return msl_qw4_block_sub4_dot(blob, gp, s_lut, blk, c_stride, use_e8_ms, sub4, xblk4);
}

inline void msl_qw4_col_spikes_accum_row_2e(
    device const uchar* blob,
    ulong               sp_off,
    ulong               vals_off,
    uint                num_col_spikes,
    uint                rows,
    uint                cols,
    uint                r,
    uint                k_start,
    uint                k_step,
    device const float* x_col_m,
    device const int*   x_col_e,
    ulong               s_t,
    thread float&       acc_m,
    thread int&         acc_e
) {
    for (uint k = k_start; k < num_col_spikes; k += k_step) {
        ushort vh = msl_qw4_ld_u16(blob, vals_off + (ulong(k) * ulong(rows) + ulong(r)) * 2UL);
        if (vh == 0u) continue;
        uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(k) * 4UL);
        if (cid >= cols) continue;
        msl_qw4_col_spike_term_2e(msl_qw4_f16_to_f32_finite(vh), x_col_m, x_col_e, s_t, cid, acc_m, acc_e);
    }
}

/* Kernel QW4-2a: Per-tile 2^E prescaling & exact 3-branch orthogonal adjoint input preparation.
 * Writes x_col_m[padded_cols], x_col_e[padded_cols], x_rot[padded_cols], tile_e[n_tiles] to device scratch.
 * Grid = (n_tiles, n_slots, 1), tg_size = 256 (<= 4.2 KiB SRAM!). */
kernel void k_qw4_gemv_prep_tiles(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_in          [[buffer(4)]],
    device const float*                signs64       [[buffer(5)]],
    device float*                      out_x_col_m   [[buffer(6)]],
    device int*                        out_x_col_e   [[buffer(7)]],
    device float*                      out_x_rot     [[buffer(8)]],
    device int*                        out_tile_e    [[buffer(9)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(10)]], /* mode: 0=standalone(batch), 1=moe_gu, 2=moe_dn, 3=direct, 5=grouped_moe_gu; num_groups=indirect_guard */
    device const uint*                 assign_tok    [[buffer(11)]], /* used iff ep.mode == 5u */
    device const uint*                 moe_meta      [[buffer(12)]], /* [0]=total_assign (used iff ep.num_groups != 0u) */
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint slot_y = tg_pos.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
        moe_slots, topk_ids, ep, slot_y, gp);
    bool use_fwht_w = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u);
    uint extra_planes = scar_core_sci2d_twisted_extra_planes(gp.codec_mode);
    bool emit_twist = (extra_planes > 0u) && (ep.beta != 0.0f);
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint padded_cols = gp.blocks_per_row << 6;
    uint n_tiles = padded_cols / tile_w;
    if (tg_pos.x >= n_tiles) return;

    device const float* xr = x_in;
    if (ep.mode == 5u) {
        xr = x_in + ulong(assign_tok[slot_y]) * ulong(ep.aux1);
    } else if (ep.mode == 0u || ep.mode == 2u) {
        xr = x_in + ulong(slot_y) * ulong(ep.aux1);
    }
    ulong s_off = ulong(slot_y) * ulong(ep.dim);
    ulong t_off = ulong(slot_y) * ulong(ep.group_dim);

    threadgroup float s_tile[1024]; /* 4 KiB */
    threadgroup int   s_emax[32];   /* 128 B */

    uint c0 = tg_pos.x * tile_w;
    ulong cm_off = ulong(gp.deq_offset) + ulong(gp.rows) * 4UL;
    ulong ce_off = cm_off + ulong(gp.cols) * 2UL;

    bool reg_fits = (tile_w <= tg_size * 4u);
    bool need_col_out = (gp.scar_rank > 0u || gp.num_col_spikes > 0u || !reg_fits);
    float r_xm[4];
    int   r_xe[4];

    int local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
    uint ridx = 0u;
    for (uint i = tid; i < tile_w; i += tg_size) {
        uint c = c0 + i;
        float xm = 0.0f;
        int   xe = SCAR_QW4_EMPTY_EXP_SENTINEL;
        msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c, gp.cols, xm, xe, local_te);
        if (ridx < 4u) {
            r_xm[ridx] = xm;
            r_xe[ridx] = xe;
        }
        if (need_col_out) {
            out_x_col_m[s_off + ulong(c)] = xm;
            out_x_col_e[s_off + ulong(c)] = xe;
        }
        ridx++;
    }
    int sg_max = simd_max(local_te);
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    if (lane == 0u) s_emax[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int m = SCAR_QW4_EMPTY_EXP_SENTINEL;
    uint n_sg = msl_num_simdgroups(tg_size);
    for (uint s = 0u; s < n_sg; ++s) {
        if (s_emax[s] > m) m = s_emax[s];
    }
    if (tid == 0u) {
        out_tile_e[t_off + ulong(tg_pos.x)] = m; /* preserve SCAR_QW4_EMPTY_EXP_SENTINEL empty-tile sentinel */
    }
    int te = (m == SCAR_QW4_EMPTY_EXP_SENTINEL) ? 0 : m;

    /* INT4_BLK64 without FWHT_WIDE requires no rotation -> direct write to out_x_rot (0 s_tile traffic, 1 barrier total!). */
    if (!use_fwht_w && gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        uint widx = 0u;
        for (uint i = tid; i < tile_w; i += tg_size) {
            uint c = c0 + i;
            float xm = (widx < 4u) ? r_xm[widx] : out_x_col_m[s_off + ulong(c)];
            int   xe = (widx < 4u) ? r_xe[widx] : out_x_col_e[s_off + ulong(c)];
            out_x_rot[s_off + ulong(c)] = (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm, xe - te) : 0.0f;
            widx++;
        }
        return;
    }

    /* Wave B2: Zero-barrier register SIMD-shuffle FWHT for stages h=1..16 + fused sign & inv_sqrt store (15 -> 6 barriers on n=1024!). */
    uint fwht_n = use_fwht_w ? tile_w : 64u;
    if (((tg_size & 31u) == 0u) && (tg_size >= 32u) && (fwht_n >= 64u) && ((fwht_n & 31u) == 0u)) {
        uint sidx = 0u;
        for (uint i = tid; i < fwht_n; i += tg_size) {
            uint c = c0 + i;
            float xm = (sidx < 4u) ? r_xm[sidx] : out_x_col_m[s_off + ulong(c)];
            int   xe = (sidx < 4u) ? r_xe[sidx] : out_x_col_e[s_off + ulong(c)];
            float sv = (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm, xe - te) : 0.0f;
            float v  = sv * (use_fwht_w ? scar_core_rademacher0_sign(i) : signs64[i]);
            #pragma unroll
            for (uint h = 1u; h < 32u; h <<= 1) {
                float peer = simd_shuffle_xor(v, h);
                v = ((lane & h) == 0u) ? (v + peer) : (peer - v);
            }
            s_tile[i] = v;
            sidx++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_n = fwht_n >> 1;
        for (uint h = 32u; h < half_n; h <<= 1) {
            uint step = h << 1;
            for (uint p = tid; p < half_n; p += tg_size) {
                uint blk = p / h;
                uint off = p - blk * h;
                uint i0 = blk * step + off;
                uint i1 = i0 + h;
                float a = s_tile[i0];
                float b = s_tile[i1];
                s_tile[i0] = a + b;
                s_tile[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float inv_sqrt = msl_qw4_fwht_inv_sqrt(fwht_n);
        for (uint p = tid; p < half_n; p += tg_size) {
            float a = s_tile[p];
            float b = s_tile[p + half_n];
            float v0 = (a + b) * inv_sqrt;
            float v1 = (a - b) * inv_sqrt;
            out_x_rot[s_off + ulong(c0 + p)]          = v0;
            out_x_rot[s_off + ulong(c0 + p + half_n)] = v1;
            if (emit_twist) {
                s_tile[p]          = v0;
                s_tile[p + half_n] = v1;
            }
        }
        if (emit_twist) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        /* Law-3 fallback for unusual non-multiple-of-32 tg_size */
        uint sidx = 0u;
        for (uint i = tid; i < tile_w; i += tg_size) {
            uint c = c0 + i;
            float xm = (sidx < 4u) ? r_xm[sidx] : out_x_col_m[s_off + ulong(c)];
            int   xe = (sidx < 4u) ? r_xe[sidx] : out_x_col_e[s_off + ulong(c)];
            float sv = (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm, xe - te) : 0.0f;
            s_tile[i] = sv * (use_fwht_w ? scar_core_rademacher0_sign(i) : signs64[i]);
            sidx++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_qw4_fwht_pow2_tg(s_tile, fwht_n, tid, tg_size);

        for (uint i = tid; i < tile_w; i += tg_size) {
            out_x_rot[s_off + ulong(c0 + i)] = s_tile[i];
        }
    }

    /* Single unified Law-3 TG-uniform Twisted-E8 / HOLO4_E8H Q_m^T x emission (power-of-2 shift/mask + float4 stores, 0 udiv!). */
    if (emit_twist) {
        uint n_octs     = fwht_n >> 3;
        uint oct_shift  = ctz(n_octs);
        uint oct_mask   = n_octs - 1u;
        uint total_work = n_octs * extra_planes;
        ulong twist_cap  = ulong(num_tgs.y);
        ulong twist_base = twist_cap * ulong(ep.dim);
        for (uint idx = tid; idx < total_work; idx += tg_size) {
            uint pl  = idx >> oct_shift;
            uint oct = idx & oct_mask;
            float v[8];
            for (uint k = 0u; k < 8u; ++k) v[k] = s_tile[oct * 8u + k];
            scar_core_twisted_e8_butterfly_inplace_f32(pl, 1, v);
            ulong dst_off = twist_base + (ulong(pl) * twist_cap + ulong(slot_y)) * ulong(ep.dim) + ulong(c0 + oct * 8u);
            device float4* dst4 = reinterpret_cast<device float4*>(out_x_rot + dst_off);
            dst4[0] = float4(v[0], v[1], v[2], v[3]);
            dst4[1] = float4(v[4], v[5], v[6], v[7]);
        }
    }
}

/* Kernel QW4-2a2 (Wave B1 / 2K-2.B / U2B): Zero-SRAM, Zero-Barrier 1-SIMDgroup-per-Tile Prescaler for INT4_BLK64, GOSSET_E8, D4_VQ4 & E8H_12B
 * non-FWHT_WIDE (tile_w == 64) matrices. Performs 0.0-ULP register-only FWHT-64 via 5 simd_shuffle_xor butterfly stages.
 * Exact 0.0-ULP parity with k_qw4_gemv_prep_tiles (incl. empty-tile SCAR_QW4_EMPTY_EXP_SENTINEL sentinel & padded tail zero-fill).
 * Grid = (ceil(n_tiles / n_sg), n_slots, 1), tg_size = 32*n_sg (typically 128 = 4 tiles/TG, 0 B SRAM, 0 barriers!). */
kernel void k_qw4_gemv_prep_tiles_blk64(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_in          [[buffer(4)]],
    device const float*                signs64       [[buffer(5)]],
    device float*                      out_x_col_m   [[buffer(6)]],
    device int*                        out_x_col_e   [[buffer(7)]],
    device float*                      out_x_rot     [[buffer(8)]],
    device int*                        out_tile_e    [[buffer(9)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(10)]],
    device const uint*                 assign_tok    [[buffer(11)]],
    device const uint*                 moe_meta      [[buffer(12)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint n_sg    = tg_size >> 5;
    uint sg_id   = tid >> 5;
    uint lane    = tid & 31u;
    if (n_sg == 0u || sg_id >= n_sg) return;

    uint slot_y = tg_pos.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
        moe_slots, topk_ids, ep, slot_y, gp);
    bool use_fwht_w = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u);
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    bool codec_ok = (scar_core_sci2d_code_stride(gp.codec_mode) != 0u) &&
                    (scar_core_sci2d_twisted_extra_planes(gp.codec_mode) == 0u) &&
                    (scar_core_sci2d_is_e8h10(gp.codec_mode) == 0);
    if (use_fwht_w || !codec_ok || tile_w != 64u) return;

    uint n_tiles  = gp.blocks_per_row;
    uint tile_idx = tg_pos.x * n_sg + sg_id;
    if (tile_idx >= n_tiles) return;

    device const float* xr = x_in;
    if (ep.mode == 5u) {
        xr = x_in + ulong(assign_tok[slot_y]) * ulong(ep.aux1);
    } else if (ep.mode == 0u || ep.mode == 2u) {
        xr = x_in + ulong(slot_y) * ulong(ep.aux1);
    }
    ulong s_off = ulong(slot_y) * ulong(ep.dim);
    ulong t_off = ulong(slot_y) * ulong(ep.group_dim);

    uint c0 = tile_idx * 64u;
    uint c_a = c0 + lane;
    uint c_b = c0 + lane + 32u;
    ulong cm_off = ulong(gp.deq_offset) + ulong(gp.rows) * 4UL;
    ulong ce_off = cm_off + ulong(gp.cols) * 2UL;

    float xm0 = 0.0f, xm1 = 0.0f;
    int   xe0 = SCAR_QW4_EMPTY_EXP_SENTINEL, xe1 = SCAR_QW4_EMPTY_EXP_SENTINEL;
    int   local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
    msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c_a, gp.cols, xm0, xe0, local_te);
    msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c_b, gp.cols, xm1, xe1, local_te);

    if (gp.scar_rank > 0u || gp.num_col_spikes > 0u) {
        out_x_col_m[s_off + ulong(c_a)] = xm0;
        out_x_col_e[s_off + ulong(c_a)] = xe0;
        out_x_col_m[s_off + ulong(c_b)] = xm1;
        out_x_col_e[s_off + ulong(c_b)] = xe1;
    }

    int m = simd_max(local_te);
    if (lane == 0u) {
        out_tile_e[t_off + ulong(tile_idx)] = m; /* preserve SCAR_QW4_EMPTY_EXP_SENTINEL empty-tile sentinel */
    }
    int te = (m == SCAR_QW4_EMPTY_EXP_SENTINEL) ? 0 : m;
    float sv0 = (xm0 != 0.0f && xe0 > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm0, xe0 - te) : 0.0f;
    float sv1 = (xm1 != 0.0f && xe1 > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm1, xe1 - te) : 0.0f;
    if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        out_x_rot[s_off + ulong(c_a)] = sv0;
        out_x_rot[s_off + ulong(c_b)] = sv1;
        return;
    }

    float a0 = sv0 * signs64[lane];
    float a1 = sv1 * signs64[lane + 32u];
    #pragma unroll
    for (uint h = 1u; h < 32u; h <<= 1) {
        float p0 = simd_shuffle_xor(a0, h);
        float p1 = simd_shuffle_xor(a1, h);
        a0 = ((lane & h) == 0u) ? (a0 + p0) : (p0 - a0);
        a1 = ((lane & h) == 0u) ? (a1 + p1) : (p1 - a1);
    }
    out_x_rot[s_off + ulong(c_a)] = (a0 + a1) * SCAR_FWHT64_NORM_SCALE;
    out_x_rot[s_off + ulong(c_b)] = (a0 - a1) * SCAR_FWHT64_NORM_SCALE;
}

/* Kernel QW4-2b: Precompute gamma-hoisted normalized gamma[k] * dot(TA[k,:], x_col) in exact per-rank 2^E frame.
 * Guarantees |out_z_scar| in [0.5, 1.0) or 0.0f (zero gamma loads in k_qw4_block_gemv!).
 * Grid = (max(scar_rank, 1), n_slots, 1), tg_size = 128 (<= 512 B SRAM). */
kernel void k_qw4_gemv_prep_scar(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_col_m       [[buffer(4)]],
    device const int*                  x_col_e       [[buffer(5)]],
    device const int*                  tile_e        [[buffer(6)]],
    device float*                      out_z_scar    [[buffer(7)]], /* [n_slots * 64] normalized gamma[k]*dot */
    device int*                        out_z_e       [[buffer(8)]], /* [n_slots * 64] per-rank 2^E exponent */
    constant ScarGpuQw4ElemParams&     ep            [[buffer(9)]], /* mode, aux0, dim=scratch_stride, group_dim=tile_stride, num_groups=indirect_guard */
    device const uint*                 moe_meta      [[buffer(11)]], /* [0]=total_assign (used iff ep.num_groups != 0u) */
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    (void)tile_e;
    uint tg_size = tg_size2.x;
    uint slot_y = tg_pos.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
        moe_slots, topk_ids, ep, slot_y, gp);

    uint k = tg_pos.x;
    if (k >= gp.scar_rank) return;

    uint gk_u = msl_qw4_ld_u32(blob, ulong(gp.gamma_offset) + ulong(k) * 4UL);
    if (!msl_qw4_bits_is_nonzero_finite(gk_u)) {
        if (tid == 0u) {
            ulong z_idx = ulong(slot_y) * 64UL + ulong(k);
            out_z_scar[z_idx] = 0.0f;
            out_z_e[z_idx]    = 0;
        }
        return;
    }

    threadgroup int   s_emax[32];
    threadgroup float s_red[32];

    ulong s_off = ulong(slot_y) * ulong(ep.dim);
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    float lane_m = 0.0f;
    int   lane_e = 0;

    if (!use_i4_scar) {
        uint ta_stride = scar_core_ternary_row_bytes(gp.cols);
        ulong ta_row = ulong(gp.ta_offset) + ulong(k) * ulong(ta_stride);
        for (uint c = tid; c < gp.cols; c += tg_size) {
            float xm = x_col_m[s_off + ulong(c)];
            int   xe = x_col_e[s_off + ulong(c)];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            float tv = scar_core_unpack_ternary_elem(blob[ta_row + ulong(c >> 2)], c & 3u);
            if (tv != 0.0f) {
                msl_add_scaled_2e_f32(lane_m, lane_e, tv * xm, xe, lane_m, lane_e);
            }
        }
    } else {
        ulong ta_sc_off = scar_core_int4_blk64_scales_off(gp.scar_rank, gp.cols);
        for (uint c = tid; c < gp.cols; c += tg_size) {
            float xm = x_col_m[s_off + ulong(c)];
            int   xe = x_col_e[s_off + ulong(c)];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            uint cb = c >> 6;
            uint sub = c & 63u;
            ulong blk_id = ulong(k) * ulong(gp.blocks_per_row) + ulong(cb);
            ushort sc_h = msl_qw4_ld_u16(blob, ulong(gp.ta_offset) + ta_sc_off + blk_id * 2UL);
            if (sc_h == 0u) continue;
            uchar pk = blob[ulong(gp.ta_offset) + blk_id * 32UL + ulong(sub >> 1)];
            int qv = scar_core_int4_unpack_nibble_i32((sub & 1u) != 0u ? uint(pk >> 4) : uint(pk & 0x0Fu));
            if (qv != 0) {
                float sc = msl_qw4_f16_to_f32_finite(sc_h);
                int pe = 0;
                float pm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(float(qv) * sc * xm)), pe);
                if (pm != 0.0f) {
                    msl_add_scaled_2e_f32(lane_m, lane_e, pm, xe + pe, lane_m, lane_e);
                }
            }
        }
    }

    int l_key = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
    int sg_m = simd_max(l_key);
    if ((tid & 31u) == 0u) s_emax[tid >> 5] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int m = SCAR_QW4_EMPTY_EXP_SENTINEL;
        uint n_sg = msl_num_simdgroups(tg_size);
        for (uint s = 0u; s < n_sg; ++s) { if (s_emax[s] > m) m = s_emax[s]; }
        s_emax[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int rk_e = s_emax[0];
    float lval = (lane_m != 0.0f && rk_e > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(lane_m, lane_e - rk_e) : 0.0f;
    float dot = msl_tg_reduce_sum(lval, s_red, tid, tg_size);
    if (tid == 0u) {
        ulong z_idx = ulong(slot_y) * 64UL + ulong(k);
        float z_out = 0.0f;
        int   e_out = 0;
        if (rk_e > SCAR_QW4_EMPTY_EXP_FLOOR) {
            uint du = as_type<uint>(msl_sanitize_f32(dot));
            if ((du & 0x7FFFFFFFu) != 0u) {
                int de = 0, ge = 0;
                float dm = msl_frexp_ieee_bits(du, de);
                float gm = msl_frexp_ieee_bits(gk_u, ge);
                float prod = dm * gm;
                int pe = 0;
                if (fabs(prod) < 0.5f) {
                    prod *= 2.0f;
                    pe = -1;
                }
                z_out = prod;
                e_out = rk_e + de + ge + pe;
            }
        }
        out_z_scar[z_idx] = z_out;
        out_z_e[z_idx]    = e_out;
    }
}

/* Kernel QW4-2c (Wave B2 / 2J-4 / 2K-2.A): Adaptive {1, 2, 4}-Row/SG ({4, 8, 16}-Row/TG) Orthogonal-Adjoint Block-GEMV.
 * Register-diet (< 76 GPRs <= 104 M2 cliff), 512 B cooperative s_tile_e/s_tile_scale[64] + 2 KiB Qw4LatLutSmem
 * (3,328 B <= 4,096 B total SRAM -> 8/8 TGs/core max occupancy), coalesced 32-bit/16-bit D4/E8 code loads,
 * paired INT4_SCAR TB byte sharing, and grid-stride safe up to V = 248,320+.
 * Grid = (min(ceil(rows / rptg), 32768), n_slots, 1), tg_size = 128 (4 SIMDgroups). */
kernel void k_qw4_block_gemv(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_col_m       [[buffer(4)]],
    device const int*                  x_col_e       [[buffer(5)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device const float*                z_scar        [[buffer(8)]],
    device const int*                  z_e_buf       [[buffer(9)]],
    device const float*                e8_lut        [[buffer(10)]],
    device const float*                d4_lut        [[buffer(11)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]], /* mode, aux0, aux1=y_stride, dim=scratch_stride, group_dim=tile_stride */
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device const uint4*                e8h10_lut4    [[buffer(19)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint slot_y = tg_pos.y;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
        moe_slots, topk_ids, ep, slot_y, gp);

    ulong s_off = ulong(slot_y) * ulong(ep.dim);
    ulong t_off = ulong(slot_y) * ulong(ep.group_dim);
    device float* yr = (ep.mode == 1u || ep.mode == 2u) ? (out_y + ulong(slot_y) * ulong(ep.aux1)) : out_y;

    uint sg_id  = tid >> 5;
    uint lane   = tid & 31u;
    uint group4 = lane >> 2;
    uint sub4   = lane & 3u;
    uint bpr    = gp.blocks_per_row;
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift = ctz(blks_per_tile);
    uint c_stride = scar_core_sci2d_code_stride(gp.codec_mode);
    bool use_e8_ms        = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u);
    bool use_xrot_duality = (scar_core_sci2d_twisted_extra_planes(gp.codec_mode) != 0u);
    ulong twist_pstride_f4 = (ulong(num_tgs.y) * ulong(ep.dim)) >> 2;
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    bool fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
    uint n_tiles     = (bpr + blks_per_tile - 1u) >> tile_shift;
    int  t_max_e     = SCAR_QW4_EMPTY_EXP_SENTINEL;
    bool fast_ok     = msl_qw4_scan_tile_e_span(tile_e, t_off, n_tiles, lane, fp16_scales, t_max_e);
    bool has_extra   = (gp.scar_rank > 0u || gp.num_col_spikes > 0u);
    ulong deq = ulong(gp.deq_offset);
    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + s_off);
    device const float4* e8_lut4 = reinterpret_cast<device const float4*>(e8_lut);
    device const float4* d4_lut4 = reinterpret_cast<device const float4*>(d4_lut);
    threadgroup Qw4LatLutSmem s_lut;
    msl_qw4_init_lat_lut_smem(gp.codec_mode, e8_lut4, d4_lut4, e8h10_lut4, s_lut, tid, tg_size);

    /* Cooperative SRAM cache for tile_e/tile_scale[0..63] (covers n_tiles <= 64 incl. d_model=2048/4096 FWHT-64, -16 GPRs!)
     * and z_scar/z_e[0..63] + INT4_SCAR tb_sc[0..63] (total SRAM = 3,328 B <= 4,096 B -> 8/8 TGs/core!). */
    constexpr uint TILE_CACHE_CAP = 64u;
    threadgroup int   s_tile_e[TILE_CACHE_CAP];
    threadgroup float s_tile_scale[TILE_CACHE_CAP];
    threadgroup float s_z_scar[64];
    threadgroup int   s_z_e[64];
    threadgroup float s_tb_sc[64];
    bool cache_tiles = (n_tiles <= TILE_CACHE_CAP);
    uint sr_cache    = min(gp.scar_rank, 64u);
    if (cache_tiles || sr_cache > 0u) {
        if (cache_tiles && tid < n_tiles) {
            int tv = tile_e[t_off + ulong(tid)];
            s_tile_e[tid]     = tv;
            s_tile_scale[tid] = (fast_ok && tv > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_pow2_exact_f32(tv - t_max_e) : 0.0f;
        }
        if (tid < sr_cache) {
            ulong z_idx   = ulong(slot_y) * 64UL + ulong(tid);
            s_z_scar[tid] = z_scar[z_idx];
            s_z_e[tid]    = z_e_buf[z_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong tb_bpr    = (ulong(gp.rows) + 63UL) >> 6;
    ulong tb_sc_off = scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);

    static_assert(SCAR_QW4_GEMV_MAX_ROWS_PER_TG == 16u, "k_qw4_block_gemv max rows/TG == 4 SGs x 4 rows/SG == 16 dividing 64");
    const uint rps  = scar_core_qw4_block_gemv_rows_per_sg(gp.rows, num_tgs.y);
    const uint rptg = rps << 2;

    /* Law-3 TG-uniform outer loop ({4, 8, 16} rows/TG all divide 64 => uniform rblk_tg = tg_r0 >> 6). */
    for (uint tg_r0 = tg_pos.x * rptg; tg_r0 < gp.rows; tg_r0 += num_tgs.x * rptg) {
        if (sr_cache > 0u && use_i4_scar) {
            uint rblk_tg = tg_r0 >> 6;
            if (tid < sr_cache) {
                ulong blk_id = ulong(tid) * tb_bpr + ulong(rblk_tg);
                ushort sc_h = msl_qw4_ld_u16(blob, ulong(gp.tb_offset) + tb_sc_off + blk_id * 2UL);
                s_tb_sc[tid] = (sc_h != 0u) ? msl_qw4_f16_to_f32_finite(sc_h) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint r0 = tg_r0 + sg_id * rps;
        if (r0 < gp.rows) {
            uint r_rem = min(rps, gp.rows - r0);
            float fast_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float lane_m[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
            int   lane_e[4]   = { 0,    0,    0,    0    };

            for (uint cb0 = 0u; cb0 < bpr; cb0 += 8u) {
                uint cb = cb0 + group4;
                if (fast_ok) {
                    if (cb < bpr) {
                        uint t_idx = cb >> tile_shift;
                        int te = cache_tiles ? s_tile_e[t_idx] : tile_e[t_off + ulong(t_idx)];
                        if (te > SCAR_QW4_EMPTY_EXP_FLOOR) {
                            float t_scale = cache_tiles ? s_tile_scale[t_idx] : msl_pow2_exact_f32(te - t_max_e);
                            device const float4* xblk4 = x_rot4 + ulong(cb) * 16UL;
                            #pragma unroll
                            for (uint sub = 0u; sub < 4u; ++sub) {
                                if (sub < r_rem) {
                                    uint blk = (r0 + sub) * bpr + cb;
                                    uint bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
                                    if (msl_qw4_bits_is_pos_finite(bs_u)) {
                                        float pd = use_xrot_duality
                                            ? msl_qw4_block_sub4_dot_twisted_gemv(
                                                  blob, gp, s_lut, blk, c_stride, sub4, xblk4, twist_pstride_f4)
                                            : msl_qw4_block_sub4_dot(blob, gp, s_lut, blk, c_stride, use_e8_ms, sub4, xblk4);
                                        msl_qw4_block_accum_hybrid(pd, bs_u, te, true, t_scale, sub4,
                                                                   fast_acc[sub], lane_m[sub], lane_e[sub]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    int te = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    if (cb < bpr) {
                        uint t_idx = cb >> tile_shift;
                        te = cache_tiles ? s_tile_e[t_idx] : tile_e[t_off + ulong(t_idx)];
                    }
                    device const float4* xblk4 = x_rot4 + ulong(cb) * 16UL;
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        if (sub < r_rem) {
                            uint  bs_u = 0u;
                            float pd   = 0.0f;
                            if (cb < bpr && te > SCAR_QW4_EMPTY_EXP_FLOOR) {
                                uint blk = (r0 + sub) * bpr + cb;
                                bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
                                if (msl_qw4_bits_is_pos_finite(bs_u)) {
                                    pd = use_xrot_duality
                                        ? msl_qw4_block_sub4_dot_twisted_gemv(
                                              blob, gp, s_lut, blk, c_stride, sub4, xblk4, twist_pstride_f4)
                                        : msl_qw4_block_sub4_dot(blob, gp, s_lut, blk, c_stride, use_e8_ms, sub4, xblk4);
                                }
                            }
                            msl_qw4_block_accum_hybrid(pd, bs_u, te, false, 1.0f, sub4,
                                                       fast_acc[sub], lane_m[sub], lane_e[sub]);
                        }
                    }
                }
            }

            uint fast_only_mask = 0u;
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    bool f_only = fast_ok && !has_extra && (simd_max((lane_m[sub] != 0.0f) ? 1u : 0u) == 0u);
                    if (f_only) {
                        fast_only_mask |= (1u << sub);
                    } else if (fast_ok) {
                        msl_qw4_merge_fast_acc_2e(fast_acc[sub], t_max_e, lane, lane_m[sub], lane_e[sub]);
                    }
                }
            }

            /* Optional low-rank scar using TG-cached z_scar/z_e/tb_sc & paired INT4_SCAR byte sharing ((r0,r1) & (r2,r3))! */
            if (gp.scar_rank > 0u) {
                if (!use_i4_scar) {
                    uint tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                    for (uint k = lane; k < gp.scar_rank; k += 32u) {
                        float zd = (k < sr_cache) ? s_z_scar[k] : z_scar[ulong(slot_y) * 64UL + ulong(k)];
                        if (zd == 0.0f) continue;
                        int ze = (k < sr_cache) ? s_z_e[k] : z_e_buf[ulong(slot_y) * 64UL + ulong(k)];
                        #pragma unroll
                        for (uint sub = 0u; sub < 4u; ++sub) {
                            if (sub < r_rem) {
                                ulong tb_row = ulong(gp.tb_offset) + ulong(r0 + sub) * ulong(tb_stride);
                                float tb_v = scar_core_unpack_ternary_elem(blob[tb_row + ulong(k >> 2)], k & 3u);
                                msl_qw4_scar_add_term_2e(tb_v, zd, ze, false, lane_m[sub], lane_e[sub]);
                            }
                        }
                    }
                } else {
                    uint rblk = r0 >> 6;
                    bool has_r1 = (r_rem > 1u);
                    bool has_r2 = (r_rem > 2u);
                    bool has_r3 = (r_rem > 3u);
                    for (uint k = lane; k < gp.scar_rank; k += 32u) {
                        ulong blk_id = ulong(k) * tb_bpr + ulong(rblk);
                        float sc_f = (k < sr_cache)
                            ? s_tb_sc[k]
                            : msl_qw4_f16_to_f32_finite(msl_qw4_ld_u16(blob, ulong(gp.tb_offset) + tb_sc_off + blk_id * 2UL));
                        if (sc_f == 0.0f) continue;
                        float zd = (k < sr_cache) ? s_z_scar[k] : z_scar[ulong(slot_y) * 64UL + ulong(k)];
                        if (zd == 0.0f) continue;
                        int ze = (k < sr_cache) ? s_z_e[k] : z_e_buf[ulong(slot_y) * 64UL + ulong(k)];
                        uchar pk0 = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong((r0 & 63u) >> 1)];
                        uint nib0 = ((r0 & 1u) != 0u) ? uint(pk0 >> 4) : uint(pk0 & 0x0Fu);
                        int qv0 = scar_core_int4_unpack_nibble_i32(nib0);
                        if (qv0 != 0) {
                            msl_qw4_scar_add_term_2e(float(qv0) * sc_f, zd, ze, true, lane_m[0], lane_e[0]);
                        }
                        if (has_r1) {
                            int qv1 = scar_core_int4_unpack_nibble_i32(uint(pk0 >> 4));
                            if (qv1 != 0) {
                                msl_qw4_scar_add_term_2e(float(qv1) * sc_f, zd, ze, true, lane_m[1], lane_e[1]);
                            }
                        }
                        if (has_r2) {
                            uchar pk2 = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong(((r0 + 2u) & 63u) >> 1)];
                            int qv2 = scar_core_int4_unpack_nibble_i32(uint(pk2 & 0x0Fu));
                            if (qv2 != 0) {
                                msl_qw4_scar_add_term_2e(float(qv2) * sc_f, zd, ze, true, lane_m[2], lane_e[2]);
                            }
                            if (has_r3) {
                                int qv3 = scar_core_int4_unpack_nibble_i32(uint(pk2 >> 4));
                                if (qv3 != 0) {
                                    msl_qw4_scar_add_term_2e(float(qv3) * sc_f, zd, ze, true, lane_m[3], lane_e[3]);
                                }
                            }
                        }
                    }
                }
            }

            /* Optional COL_SPIKE_FP16 in exact per-column 2^E exponent frame (shared xm/xe load across all r_rem rows!) */
            if (gp.num_col_spikes > 0u) {
                ulong sp_off = ulong(gp.spikes_offset);
                ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
                for (uint k = lane; k < gp.num_col_spikes; k += 32u) {
                    uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(k) * 4UL);
                    if (cid >= gp.cols) continue;
                    float xm = x_col_m[s_off + ulong(cid)];
                    int   xe = x_col_e[s_off + ulong(cid)];
                    if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                    ulong col_base = vals_off + ulong(k) * ulong(gp.rows) * 2UL;
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        if (sub < r_rem) {
                            ushort vh = msl_qw4_ld_u16(blob, col_base + ulong(r0 + sub) * 2UL);
                            if (vh != 0u) {
                                msl_qw4_col_spike_accum_xm_2e(msl_qw4_f16_to_f32_finite(vh), xm, xe, lane_m[sub], lane_e[sub]);
                            }
                        }
                    }
                }
            }

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    uint r = r0 + sub;
                    ushort rm_h = (lane == 0u) ? msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL) : ushort(0u);
                    int    re2  = (lane == 0u) ? int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL)) : 0;
                    bool f_only = ((fast_only_mask >> sub) & 1u) != 0u;
                    float y_val = msl_qw4_block_finalize_row_2e(
                        fast_acc[sub], t_max_e, f_only, lane_m[sub], lane_e[sub], rm_h, re2, lane);
                    if (lane == 0u) {
                        yr[r] = y_val;
                    }
                }
            }
        }

        /* Mandatory WAR barrier before next grid-stride tg_r0 overwrites s_tb_sc[64]! */
        if (sr_cache > 0u && use_i4_scar) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Kernel QW4-2d (Wave C/B2): Weight-Reusing Batched Block-GEMM (4 rows/TG x up to TM=8 tokens/TG, register-diet!).
 * Serves dense/shared batch (ep.mode==0u), grouped MoE gate_up (ep.mode==1u), and grouped MoE down (ep.mode==2u).
 * Law-7 strict per-token 2^E exponent isolation (zero cross-token FTZ wipeout across 1e30..1e-25 contrast).
 * Grid = (min((rows+3)/4, 32768), num_chunks, 1), tg_size = 128 (4 SIMDgroups, ZERO threadgroup barriers). */
kernel void k_qw4_block_gemm(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base0    [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const ScarGpuMoeGemmChunk*  chunks        [[buffer(3)]],
    device const float*                x_col_m       [[buffer(4)]],
    device const int*                  x_col_e       [[buffer(5)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device const float*                z_scar        [[buffer(8)]],
    device const int*                  z_e_buf       [[buffer(9)]],
    device const float*                e8_lut        [[buffer(10)]],
    device const float*                d4_lut        [[buffer(11)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]], /* mode:0=batch,1=moe_gu,2=moe_dn; aux0=B; aux1=y_stride; dim=scr_stride; group_dim=tile_stride; num_groups=ind_guard */
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device const uint*                 assign_dst    [[buffer(17)]], /* used iff ep.mode == 2u */
    device const uint*                 moe_meta      [[buffer(18)]], /* [1]=num_chunks (used iff ep.num_groups != 0u) */
    device const uint4*                e8h10_lut4    [[buffer(19)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint start_a = 0u;
    uint t_cnt   = 0u;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemm_chunk(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, chunks, assign_dst, moe_meta, ep, tg_pos.y, SCAR_QW4_GEMM_TM,
        start_a, t_cnt, gp);
    if (t_cnt == 0u) return;

    uint sg_id  = tid >> 5;
    uint lane   = tid & 31u;
    uint group4 = lane >> 2;
    uint sub4   = lane & 3u;
    uint bpr    = gp.blocks_per_row;
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift = ctz(blks_per_tile);
    uint c_stride = scar_core_sci2d_code_stride(gp.codec_mode);
    bool use_e8_ms   = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u);
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    bool fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
    uint n_tiles     = (bpr + blks_per_tile - 1u) >> tile_shift;
    bool has_extra   = (gp.scar_rank > 0u || gp.num_col_spikes > 0u);
    ulong deq = ulong(gp.deq_offset);
    ulong scr_stride  = ulong(ep.dim);
    ulong tile_stride = ulong(ep.group_dim);
    ulong base_s_off  = ulong(start_a) * scr_stride;
    ulong base_t_off  = ulong(start_a) * tile_stride;
    ulong y_stride    = ulong((ep.aux1 > 0u) ? ep.aux1 : gp.rows);

    device const float4* e8_lut4 = reinterpret_cast<device const float4*>(e8_lut);
    device const float4* d4_lut4 = reinterpret_cast<device const float4*>(d4_lut);
    threadgroup Qw4LatLutSmem s_lut;
    msl_qw4_init_lat_lut_smem(gp.codec_mode, e8_lut4, d4_lut4, e8h10_lut4, s_lut, tid, tg_size);

    int  t_max_e[SCAR_QW4_GEMM_TM];
    uint fast_ok_mask = 0u;
    for (uint t = 0u; t < SCAR_QW4_GEMM_TM; ++t) t_max_e[t] = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint t = 0u; t < t_cnt; ++t) {
        if (msl_qw4_scan_tile_e_span(tile_e, base_t_off + ulong(t) * tile_stride, n_tiles, lane, fp16_scales, t_max_e[t])) {
            fast_ok_mask |= (1u << t);
        }
    }

    const uint full_t_mask = (t_cnt >= 32u) ? 0xFFFFFFFFu : ((1u << t_cnt) - 1u);
    const bool all_fast_ok = (fast_ok_mask == full_t_mask);

    static_assert(SCAR_QW4_GEMM_ROWS_PER_TG == 4u, "k_qw4_block_gemm requires 4 SGs x 1 row/SG == 4 rows/TG");
    for (uint r = tg_pos.x * SCAR_QW4_GEMM_ROWS_PER_TG + sg_id; r < gp.rows; r += num_tgs.x * SCAR_QW4_GEMM_ROWS_PER_TG) {
        ushort rm_h = msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL);
        int    re2  = int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL));
        uint row_blk0 = r * bpr;

        float fast_acc[SCAR_QW4_GEMM_TM];
        float lane_m[SCAR_QW4_GEMM_TM];
        int   lane_e[SCAR_QW4_GEMM_TM];
        for (uint t = 0u; t < SCAR_QW4_GEMM_TM; ++t) {
            fast_acc[t] = 0.0f;
            lane_m[t]   = 0.0f;
            lane_e[t]   = 0;
        }

        if (all_fast_ok) {
            /* Fast weight-reusing path: all t_cnt tokens have f_ok == true (zero simd_shuffle_xor!). */
            for (uint cb = group4; cb < bpr; cb += 8u) {
                uint t_idx = cb >> tile_shift;
                uint blk = row_blk0 + cb;
                uint bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
                if (!msl_qw4_bits_is_pos_finite(bs_u)) continue;
                ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);

                if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                    /* Streaming register-diet INT4_BLK64 path: zero pdot[8] / te_v[8] arrays live! */
                    uint2 w2 = *(reinterpret_cast<device const uint2*>(blob + coff + ulong(sub4) * 8UL));
                    float4 q0, q1, q2, q3;
                    msl_qw4_int4_unpack16_u2(w2, q0, q1, q2, q3);
                    ulong xb4 = ulong(cb) * 16UL + ulong(sub4) * 4UL;
                    for (uint t = 0u; t < t_cnt; ++t) {
                        int te = tile_e[base_t_off + ulong(t) * tile_stride + ulong(t_idx)];
                        if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                        device const float4* xr4 = reinterpret_cast<device const float4*>(x_rot + base_s_off + ulong(t) * scr_stride) + xb4;
                        float pd = dot(q0, xr4[0]) + dot(q1, xr4[1]) + dot(q2, xr4[2]) + dot(q3, xr4[3]);
                        float ts = msl_pow2_exact_f32(te - t_max_e[t]);
                        msl_qw4_block_accum_hybrid(pd, bs_u, te, true, ts, sub4, fast_acc[t], lane_m[t], lane_e[t]);
                    }
                } else {
                    int te_v[SCAR_QW4_GEMM_TM];
                    bool any_active = false;
                    for (uint t = 0u; t < t_cnt; ++t) {
                        int tv = tile_e[base_t_off + ulong(t) * tile_stride + ulong(t_idx)];
                        te_v[t] = tv;
                        if (tv > SCAR_QW4_EMPTY_EXP_FLOOR) any_active = true;
                    }
                    if (!any_active) continue;

                    float pdot[SCAR_QW4_GEMM_TM];
                    for (uint t = 0u; t < t_cnt; ++t) pdot[t] = 0.0f;

                    if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                        ushort c2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
                        if (c2 != 0u) {
                            ushort sh16 = use_e8_ms
                                ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
                                : ushort(0u);
                            for (uint og = 0u; og < 2u; ++og) {
                                uchar code = uchar((c2 >> (og * 8u)) & 0xFFu);
                                if (code == 0u) continue;
                                uint g = sub4 * 2u + og;
                                float smul = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(uint(sh16), g)) : 1.0f;
                                uint  loff = uint(code) * 2u;
                                float s    = 0.5f * smul;
                                float4 lv0 = float4(s_lut.e8_2x[loff + 0u]) * s;
                                float4 lv1 = float4(s_lut.e8_2x[loff + 1u]) * s;
                                ulong xb4 = ulong(cb) * 16UL + ulong(g) * 2UL;
                                for (uint t = 0u; t < t_cnt; ++t) {
                                    if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                    device const float4* xr4 = reinterpret_cast<device const float4*>(x_rot + base_s_off + ulong(t) * scr_stride) + xb4;
                                    pdot[t] += dot(lv0, xr4[0]) + dot(lv1, xr4[1]);
                                }
                            }
                        }
                    } else if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
                        ushort p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
                        if (msl_qw4_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, p1, p2, p3, rot16)) {
                            for (uint og = 0u; og < 2u; ++og) {
                                uchar c1 = uchar((p1 >> (og * 8u)) & 0xFFu);
                                uchar c2 = uchar((p2 >> (og * 8u)) & 0xFFu);
                                uchar c3 = uchar((p3 >> (og * 8u)) & 0xFFu);
                                if ((c1 | c2 | c3) == 0u) continue;
                                uint g  = sub4 * 2u + og;
                                uint m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
                                float4 lv0, lv1;
                                msl_qw4_twisted_decode_octad_f32(&s_lut, gp.codec_mode, c1, c2, c3, m2, lv0, lv1);
                                ulong xb4 = ulong(cb) * 16UL + ulong(g) * 2UL;
                                for (uint t = 0u; t < t_cnt; ++t) {
                                    if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                    device const float4* xr4 = reinterpret_cast<device const float4*>(x_rot + base_s_off + ulong(t) * scr_stride) + xb4;
                                    pdot[t] += dot(lv0, xr4[0]) + dot(lv1, xr4[1]);
                                }
                            }
                        }
                    } else if (scar_core_sci2d_is_e8h(gp.codec_mode) != 0 ||
                               scar_core_sci2d_is_e8h10(gp.codec_mode) != 0) {
                        ushort orb2     = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
                        bool   is_10b   = (scar_core_sci2d_is_e8h10(gp.codec_mode) != 0);
                        bool   is_holo4 = (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B);
                        ushort aux16    = (is_holo4 || is_10b)
                            ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
                            : ushort(0u);
                        uint hi4 = is_10b ? ((uint(aux16) >> (sub4 * 4u)) & 0xFu) : 0u;
                        if ((uint(orb2) | hi4) != 0u) {
                            uchar hp     = blob[coff + 8UL + ulong(sub4)];
                            uint  max_oi = is_10b ? SCAR_E8H10_MAX_ORBIT : 255u;
                            for (uint og = 0u; og < 2u; ++og) {
                                uint g   = sub4 * 2u + og;
                                uint lo8 = (uint(orb2) >> (og * 8u)) & 0xFFu;
                                uint oi  = is_10b ? scar_core_e8h10_unpack_oi(lo8, uint(aux16), g) : lo8;
                                if (oi == 0u || oi > max_oi) continue;
                                uint h4 = scar_core_e8h_unpack_h4(uint(hp), og);
                                uint rm = is_holo4 ? scar_core_e8_ms_unpack_octad(uint(aux16), g) : 0u;
                                float4 lv0, lv1;
                                msl_qw4_e8h_sram_octad_f32(s_lut, oi, h4, rm, lv0, lv1);
                                ulong xb4 = ulong(cb) * 16UL + ulong(g) * 2UL;
                                for (uint t = 0u; t < t_cnt; ++t) {
                                    if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                    device const float4* xr4 = reinterpret_cast<device const float4*>(x_rot + base_s_off + ulong(t) * scr_stride) + xb4;
                                    pdot[t] += dot(lv0, xr4[0]) + dot(lv1, xr4[1]);
                                }
                            }
                        }
                    } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                        uint c4 = *(reinterpret_cast<device const uint*>(blob + coff + ulong(sub4) * 4UL));
                        if (c4 != 0u) {
                            for (uint qg = 0u; qg < 4u; ++qg) {
                                uchar code = uchar((c4 >> (qg * 8u)) & 0xFFu);
                                if (code == 0u) continue;
                                uint g = sub4 * 4u + qg;
                                float4 dv = msl_qw4_d4_unpack_quad_f32x4(s_lut, code);
                                ulong xb4 = ulong(cb) * 16UL + ulong(g);
                                for (uint t = 0u; t < t_cnt; ++t) {
                                    if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                    device const float4* xr4 = reinterpret_cast<device const float4*>(x_rot + base_s_off + ulong(t) * scr_stride) + xb4;
                                    pdot[t] += dot(dv, xr4[0]);
                                }
                            }
                        }
                    }

                    for (uint t = 0u; t < t_cnt; ++t) {
                        if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                        float ts = msl_pow2_exact_f32(te_v[t] - t_max_e[t]);
                        msl_qw4_block_accum_hybrid(pdot[t], bs_u, te_v[t], true, ts, sub4,
                                                   fast_acc[t], lane_m[t], lane_e[t]);
                    }
                }
            }
        } else {
            /* Law-3 100% SIMDgroup-uniform fallback when any token uses 2^E simd_shuffle_xor (zero early continues,
             * and zero cold-path register hoisting across msl_qw4_block_accum_hybrid to protect hot-path PSO occupancy!). */
            for (uint cb0 = 0u; cb0 < bpr; cb0 += 8u) {
                uint cb = cb0 + group4;
                bool cb_ok = (cb < bpr);
                uint t_idx = cb_ok ? (cb >> tile_shift) : 0u;
                uint blk   = cb_ok ? (row_blk0 + cb) : 0u;
                uint bs_u  = cb_ok ? msl_qw4_block_scale_bits(blob, gp, blk) : 0u;
                bool bs_ok = cb_ok && msl_qw4_bits_is_pos_finite(bs_u);
                for (uint t = 0u; t < t_cnt; ++t) {
                    bool f_ok = ((fast_ok_mask >> t) & 1u) != 0u;
                    int  te   = cb_ok ? tile_e[base_t_off + ulong(t) * tile_stride + ulong(t_idx)] : SCAR_QW4_EMPTY_EXP_SENTINEL;
                    float pd  = 0.0f;
                    if (bs_ok && te > SCAR_QW4_EMPTY_EXP_FLOOR) {
                        device const float4* xblk4 = reinterpret_cast<device const float4*>(
                            x_rot + base_s_off + ulong(t) * scr_stride) + ulong(cb) * 16UL;
                        pd = msl_qw4_block_sub4_dot_direct(blob, gp, s_lut, blk, c_stride, use_e8_ms, sub4, xblk4);
                    }
                    float ts = (f_ok && te > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_pow2_exact_f32(te - t_max_e[t]) : 1.0f;
                    msl_qw4_block_accum_hybrid(pd, bs_ok ? bs_u : 0u, te, f_ok, ts, sub4,
                                               fast_acc[t], lane_m[t], lane_e[t]);
                }
            }
        }

        uint fast_only_mask = 0u;
        for (uint t = 0u; t < t_cnt; ++t) {
            bool f_ok = ((fast_ok_mask >> t) & 1u) != 0u;
            bool f_only = f_ok && !has_extra && (simd_max((lane_m[t] != 0.0f) ? 1u : 0u) == 0u);
            if (f_only) {
                fast_only_mask |= (1u << t);
            } else if (f_ok) {
                msl_qw4_merge_fast_acc_2e(fast_acc[t], t_max_e[t], lane, lane_m[t], lane_e[t]);
            }
        }

        /* Optional low-rank scar (unpack TB once across all t_cnt tokens via DRY msl_qw4_scar_tb_val_f32!) */
        if (gp.scar_rank > 0u) {
            for (uint k = lane; k < gp.scar_rank; k += 32u) {
                float bv = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, r, k);
                if (bv == 0.0f) continue;
                for (uint t = 0u; t < t_cnt; ++t) {
                    ulong z_idx = ulong(start_a + t) * 64UL + ulong(k);
                    msl_qw4_scar_add_term_2e(bv, z_scar[z_idx], z_e_buf[z_idx], use_i4_scar, lane_m[t], lane_e[t]);
                }
            }
        }

        /* Optional COL_SPIKE_FP16 (load spike weight once across all t_cnt tokens!) */
        if (gp.num_col_spikes > 0u) {
            ulong sp_off = ulong(gp.spikes_offset);
            ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
            for (uint k = lane; k < gp.num_col_spikes; k += 32u) {
                ushort vh = msl_qw4_ld_u16(blob, vals_off + (ulong(k) * ulong(gp.rows) + ulong(r)) * 2UL);
                if (vh == 0u) continue;
                uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(k) * 4UL);
                if (cid >= gp.cols) continue;
                float v = msl_qw4_f16_to_f32_finite(vh);
                for (uint t = 0u; t < t_cnt; ++t) {
                    msl_qw4_col_spike_term_2e(v, x_col_m, x_col_e, base_s_off + ulong(t) * scr_stride, cid, lane_m[t], lane_e[t]);
                }
            }
        }

        for (uint t = 0u; t < t_cnt; ++t) {
            bool f_only = ((fast_only_mask >> t) & 1u) != 0u;
            float y_val = msl_qw4_block_finalize_row_2e(fast_acc[t], t_max_e[t], f_only,
                                                        lane_m[t], lane_e[t], rm_h, re2, lane);
            if (lane == 0u) {
                ulong dst_row = (ep.mode == 2u) ? ulong(assign_dst[start_a + t]) : ulong(start_a + t);
                out_y[dst_row * y_stride + ulong(r)] = y_val;
            }
        }
    }
}

#if (!defined(SCAR_MSL_ENABLE_SGM) || (SCAR_MSL_ENABLE_SGM != 0)) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230)
/* Kernel QW4-2e (Stage 2F-2 / Wave 2J-4 / Wave U2B / Wave U2C-1): Unified Apple7+ simdgroup_matrix<half,8,8> SRAM-Tiled SC2DSCAR v2 Prefill GEMM.
 * Supports ALL codecs 0..9 (D4_VQ4, GOSSET_E8 [+E8-MS], INT4_BLK64, Twisted-E8 [3..6], E8H [7..9]), FWHT_WIDE,
 * COL_SPIKE_FP16, SCALE_TILE512, AND low-rank scar (2-bit & INT4_SCAR, r <= 64).
 * 64 rows/TG x up to 64 tokens/TG (4 SGs x 32x32 when t_cnt>32, 4x1 16x32 half-skip when t_cnt<=32),
 * 21,616 B SRAM (<= 21,840 B, 3 TG/core on M2), OUT_STRIDE=68 (0-byte bank-conflict padding), MTLMathModeSafe.
 * Strict Law-7 guarantees: per-token tile_e span<=8, positive-normal FP16 block scale [2^-14..2^12) (INT4) / [2^-12..2^12) (lattice),
 * pre- & post-(scar+spike) per-cell Holder guard (X + rotated-W s_row_wsub) + bijective 0x7FC00000u cold-cell handoff to Step C (0 WAW race!).
 * Buffer slots match k_qw4_block_gemm identically (0..19).
 * Grid = (min((rows+63)/64, 32768), num_chunks, 1), tg_size = 128. */
kernel void k_qw4_block_gemm_i4_sgm(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base0    [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const ScarGpuMoeGemmChunk*  chunks        [[buffer(3)]],
    device const float*                x_col_m       [[buffer(4)]],
    device const int*                  x_col_e       [[buffer(5)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device const float*                z_scar        [[buffer(8)]],
    device const int*                  z_e_buf       [[buffer(9)]],
    device const float*                e8_lut        [[buffer(10)]],
    device const float*                d4_lut        [[buffer(11)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device const uint*                 assign_dst    [[buffer(17)]],
    device const uint*                 moe_meta      [[buffer(18)]],
    device const uint4*                e8h10_lut4    [[buffer(19)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint start_a = 0u;
    uint t_cnt   = 0u;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemm_chunk(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, chunks, assign_dst, moe_meta, ep, tg_pos.y, SCAR_QW4_SGM_TM,
        start_a, t_cnt, gp);
    if (t_cnt == 0u) return;

    constexpr uint W_STRIDE   = 72u; /* 64 + 8: 16B-aligned simdgroup_load stride, bank-conflict-free */
    constexpr uint OUT_STRIDE = 68u; /* 64 + 4: 16B-aligned simdgroup_store stride, 0-byte padding (17408B <= 18432B) */
    union alignas(16) SgmI4Smem {
        struct {
            half W[SCAR_QW4_SGM_ROWS_PER_TG][W_STRIDE];
            half X[SCAR_QW4_SGM_TM][W_STRIDE];
        } wx;
        float out[SCAR_QW4_SGM_ROWS_PER_TG][OUT_STRIDE];
    };
    static_assert(SCAR_QW4_SGM_ROWS_PER_TG == 64u && SCAR_QW4_SGM_TM == 64u, "k_qw4_block_gemm_i4_sgm requires 64x64 tile");
    static_assert(sizeof(SgmI4Smem) + sizeof(Qw4LatLutSmem) + 1136u <= 21840u,
                  "k_qw4_block_gemm_i4_sgm SRAM must stay <= 21840 B (3 TGs/core on M2)");

    threadgroup SgmI4Smem     s_mem;
    threadgroup Qw4LatLutSmem s_lut;
    threadgroup int   s_tmax[SCAR_QW4_SGM_TM];
    threadgroup float s_row_max_w[SCAR_QW4_SGM_ROWS_PER_TG];
    threadgroup float s_row_wsub[SCAR_QW4_SGM_ROWS_PER_TG];
    threadgroup float s_tok_sub_abs[SCAR_QW4_SGM_TM];
    threadgroup float s_tb_sc[16];
    threadgroup uint  s_sg_mask_lo[4];
    threadgroup uint  s_sg_mask_hi[4];
    threadgroup uint  s_bad_w[4];

    device const float4* e8_lut4 = reinterpret_cast<device const float4*>(e8_lut);
    device const float4* d4_lut4 = reinterpret_cast<device const float4*>(d4_lut);
    msl_qw4_init_lat_lut_smem(gp.codec_mode, e8_lut4, d4_lut4, e8h10_lut4, s_lut, tid, tg_size);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint bpr   = gp.blocks_per_row;
    uint tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift = ctz(blks_per_tile);
    uint n_tiles    = (bpr + blks_per_tile - 1u) >> tile_shift;
    uint c_stride   = scar_core_sci2d_code_stride(gp.codec_mode);
    bool use_e8_ms  = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u);
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    bool fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
    bool codec_ok    = (c_stride != 0u) && (gp.scar_rank <= 64u);
    bool has_wsub    = (scar_core_sci2d_twisted_extra_planes(gp.codec_mode) != 0u);
    uint  min_bexp   = (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64)
        ? SCAR_QW4_SGM_F16_SCALE_EXP_MIN
        : SCAR_QW4_SGM_LAT_F16_SCALE_EXP_MIN;
    float row_mw_mul = scar_core_qw4_sgm_row_mw_mul_f32(gp.codec_mode, gp.subflags2d);
    ulong deq        = ulong(gp.deq_offset);
    ulong scr_stride = ulong(ep.dim);
    ulong tile_stride = ulong(ep.group_dim);
    ulong base_s_off = ulong(start_a) * scr_stride;
    ulong base_t_off = ulong(start_a) * tile_stride;
    ulong y_stride   = ulong((ep.aux1 > 0u) ? ep.aux1 : gp.rows);
    bool has_hi_t    = (t_cnt > 32u);
    uint full_lo     = (t_cnt >= 32u) ? 0xFFFFFFFFu : ((1u << t_cnt) - 1u);
    uint full_hi     = (t_cnt <= 32u) ? 0u : ((t_cnt >= 64u) ? 0xFFFFFFFFu : ((1u << (t_cnt - 32u)) - 1u));

    /* Step A: Per-token tile_e span scan once per TG (Law-3 SIMD-uniform across all 32 lanes of each SG). */
    uint loc_cold_lo = 0u;
    uint loc_cold_hi = 0u;
    for (uint t = sg_id; t < t_cnt; t += 4u) {
        int tmax = SCAR_QW4_EMPTY_EXP_SENTINEL;
        bool span_ok = msl_qw4_scan_tile_e_span(
            tile_e, base_t_off + ulong(t) * tile_stride, n_tiles, lane, fp16_scales, tmax, SCAR_QW4_SGM_MAX_EXP_SPAN);
        bool tok_ok = codec_ok && fp16_scales && (span_ok || tmax <= SCAR_QW4_EMPTY_EXP_FLOOR);
        if (lane == 0u) {
            s_tmax[t] = tmax;
            if (!tok_ok) {
                if (t < 32u) loc_cold_lo |= (1u << t);
                else         loc_cold_hi |= (1u << (t - 32u));
            }
        }
    }
    if (lane == 0u) {
        s_sg_mask_lo[sg_id] = loc_cold_lo;
        s_sg_mask_hi[sg_id] = loc_cold_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_cold_lo = (s_sg_mask_lo[0] | s_sg_mask_lo[1] | s_sg_mask_lo[2] | s_sg_mask_lo[3]) & full_lo;
    uint base_cold_hi = (s_sg_mask_hi[0] | s_sg_mask_hi[1] | s_sg_mask_hi[2] | s_sg_mask_hi[3]) & full_hi;
    bool base_all_cold = (base_cold_lo == full_lo) && (base_cold_hi == full_hi);

    uint wr0  = tid >> 2;          /* 0..31 */
    uint sub4 = tid & 3u;          /* 0..3 */
    uint wc   = sub4 * 16u;        /* 0, 16, 32, 48 */
    uint sg_r = has_hi_t ? ((sg_id >> 1) * 32u) : (sg_id * 16u);
    uint sg_t = has_hi_t ? ((sg_id & 1u) * 32u) : 0u;
    ulong sp_off   = ulong(gp.spikes_offset);
    ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
    bool t_hot0    = (wr0 < t_cnt) && (((base_cold_lo >> wr0) & 1u) == 0u);
    bool t_hot1    = has_hi_t && ((wr0 + 32u) < t_cnt) && (((base_cold_hi >> wr0) & 1u) == 0u);
    uint x_passes  = has_hi_t ? 2u : 1u;

    /* Step B: TG-uniform grid-stride outer loop over 64-row tiles (Law 3). */
    for (uint row0 = tg_pos.x * SCAR_QW4_SGM_ROWS_PER_TG;
         row0 < gp.rows;
         row0 += num_tgs.x * SCAR_QW4_SGM_ROWS_PER_TG) {
        uint r_cnt = min(SCAR_QW4_SGM_ROWS_PER_TG, gp.rows - row0);
        bool all_cold = base_all_cold;

        if (!base_all_cold) {
            /* Disjoint lexical scope for simdgroup_float8x8 acc[4][4] (freed BEFORE epilogue & Step C!). */
            {
                simdgroup_float8x8 acc[4][4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }
                if (has_hi_t) {
                    #pragma unroll
                    for (uint i = 2u; i < 4u; ++i) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        }
                    }
                }
                bool  tile_bad_w = false;
                float row_sc0 = 0.0f, row_sc1 = 0.0f;
                float row_ws0 = 0.0f, row_ws1 = 0.0f;
                float tok_sub0 = 0.0f, tok_sub1 = 0.0f;

                for (uint cb = 0u; cb < bpr; ++cb) {
                    bool blk_safe = true;
                    #pragma clang loop unroll(disable)
                    for (uint pass = 0u; pass < 2u; ++pass) {
                        uint r_l = pass * 32u + wr0;
                        uint gr  = row0 + r_l;
                        bool w_valid = false;
                        if (gr < gp.rows) {
                            uint blk = gr * bpr + cb;
                            uint sidx = scar_core_sci2d_scale_idx(blk, gp.subflags2d);
                            ushort sh = msl_qw4_ld_u16(blob, ulong(gp.scales_offset) + ulong(sidx) * 2UL);
                            bool pos_fin = ((sh & 0x8000u) == 0u) && ((sh & 0x7FFFu) != 0u) && ((sh & 0x7C00u) != 0x7C00u);
                            uint bexp = (sh >> 10) & 0x1Fu;
                            bool p_safe = (!pos_fin) || (bexp >= min_bexp && bexp <= SCAR_QW4_SGM_F16_SCALE_EXP_MAX);
                            blk_safe = blk_safe && p_safe;
                            if (pos_fin && p_safe) {
                                w_valid = true;
                                half  sc   = as_type<half>(sh);
                                float sc_f = float(sc);
                                if (sub4 == 0u) {
                                    if (pass == 0u) row_sc0 = max(row_sc0, sc_f);
                                    else            row_sc1 = max(row_sc1, sc_f);
                                }
                                ulong coff = ulong(gp.codes_offset) + ulong(blk) * ulong(c_stride);
                                threadgroup half4* w4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.W[r_l][wc]);
                                if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                                    uint2 w2 = *(reinterpret_cast<device const uint2*>(blob + coff + ulong(sub4) * 8UL));
                                    uint v0 = w2.x, v1 = w2.y;
                                    #pragma unroll
                                    for (uint k = 0u; k < 8u; ++k) {
                                        int q0 = extract_bits(int(v0), k * 4u, 4u);
                                        int q1 = extract_bits(int(v1), k * 4u, 4u);
                                        s_mem.wx.W[r_l][wc + k]      = half(q0) * sc;
                                        s_mem.wx.W[r_l][wc + 8u + k] = half(q1) * sc;
                                    }
                                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                                    ushort c2 = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
                                    ushort sh16 = (c2 != 0u && use_e8_ms)
                                        ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
                                        : ushort(0u);
                                    #pragma unroll
                                    for (uint og = 0u; og < 2u; ++og) {
                                        uint g = sub4 * 2u + og;
                                        uchar code = uchar((c2 >> (og * 8u)) & 0xFFu);
                                        if (code == 0u) {
                                            w4[og * 2u + 0u] = half4(0.0h);
                                            w4[og * 2u + 1u] = half4(0.0h);
                                        } else {
                                            float smul = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(uint(sh16), g)) : 1.0f;
                                            float eff_sc = (0.5f * smul) * sc_f;
                                            uint loff = uint(code) * 2u;
                                            w4[og * 2u + 0u] = half4(float4(s_lut.e8_2x[loff + 0u]) * eff_sc);
                                            w4[og * 2u + 1u] = half4(float4(s_lut.e8_2x[loff + 1u]) * eff_sc);
                                        }
                                    }
                                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                                    uint c4 = *(reinterpret_cast<device const uint*>(blob + coff + ulong(sub4) * 4UL));
                                    #pragma unroll
                                    for (uint qg = 0u; qg < 4u; ++qg) {
                                        uchar code = uchar((c4 >> (qg * 8u)) & 0xFFu);
                                        if (code == 0u) {
                                            w4[qg] = half4(0.0h);
                                        } else {
                                            w4[qg] = half4(msl_qw4_d4_unpack_quad_f32x4(s_lut, code) * sc_f);
                                        }
                                    }
                                } else if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
                                    ushort p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
                                    if (!msl_qw4_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, p1, p2, p3, rot16)) {
                                        w_valid = false;
                                    } else {
                                        float ws_step = 0.0f;
                                        for (uint og = 0u; og < 2u; ++og) {
                                            uchar c1 = uchar((p1 >> (og * 8u)) & 0xFFu);
                                            uchar c2 = uchar((p2 >> (og * 8u)) & 0xFFu);
                                            uchar c3 = uchar((p3 >> (og * 8u)) & 0xFFu);
                                            if ((c1 | c2 | c3) == 0u) {
                                                w4[og * 2u + 0u] = half4(0.0h);
                                                w4[og * 2u + 1u] = half4(0.0h);
                                            } else {
                                                uint g  = sub4 * 2u + og;
                                                uint m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
                                                float4 lv0, lv1;
                                                msl_qw4_twisted_decode_octad_f32(&s_lut, gp.codec_mode, c1, c2, c3, m2, lv0, lv1);
                                                float4 fv0 = lv0 * sc_f;
                                                float4 fv1 = lv1 * sc_f;
                                                ws_step += msl_qw4_sgm_subhalf_err4(lv0, fv0) + msl_qw4_sgm_subhalf_err4(lv1, fv1);
                                                w4[og * 2u + 0u] = half4(fv0);
                                                w4[og * 2u + 1u] = half4(fv1);
                                            }
                                        }
                                        if (pass == 0u) row_ws0 += ws_step;
                                        else            row_ws1 += ws_step;
                                    }
                                } else if (scar_core_sci2d_is_e8h(gp.codec_mode) != 0 ||
                                           scar_core_sci2d_is_e8h10(gp.codec_mode) != 0) {
                                    ushort orb2   = *(reinterpret_cast<device const ushort*>(blob + coff + ulong(sub4) * 2UL));
                                    bool   is_10b = (scar_core_sci2d_is_e8h10(gp.codec_mode) != 0);
                                    ushort aux16  = (has_wsub || is_10b)
                                        ? *(reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset) + ulong(blk) * 2UL))
                                        : ushort(0u);
                                    uint hi4 = is_10b ? ((uint(aux16) >> (sub4 * 4u)) & 0xFu) : 0u;
                                    if ((uint(orb2) | hi4) == 0u) {
                                        w_valid = false;
                                    } else {
                                        uchar hp     = blob[coff + 8UL + ulong(sub4)];
                                        uint  max_oi = is_10b ? SCAR_E8H10_MAX_ORBIT : 255u;
                                        float ws_step = 0.0f;
                                        for (uint og = 0u; og < 2u; ++og) {
                                            uint g   = sub4 * 2u + og;
                                            uint lo8 = (uint(orb2) >> (og * 8u)) & 0xFFu;
                                            uint oi  = is_10b ? scar_core_e8h10_unpack_oi(lo8, uint(aux16), g) : lo8;
                                            if (oi == 0u || oi > max_oi) {
                                                w4[og * 2u + 0u] = half4(0.0h);
                                                w4[og * 2u + 1u] = half4(0.0h);
                                            } else {
                                                uint h4 = scar_core_e8h_unpack_h4(uint(hp), og);
                                                uint rm = has_wsub ? scar_core_e8_ms_unpack_octad(uint(aux16), g) : 0u;
                                                float4 lv0, lv1;
                                                msl_qw4_e8h_sram_octad_f32(s_lut, oi, h4, rm, lv0, lv1);
                                                float4 fv0 = lv0 * sc_f;
                                                float4 fv1 = lv1 * sc_f;
                                                if (rm != 0u) {
                                                    ws_step += msl_qw4_sgm_subhalf_err4(lv0, fv0) + msl_qw4_sgm_subhalf_err4(lv1, fv1);
                                                }
                                                w4[og * 2u + 0u] = half4(fv0);
                                                w4[og * 2u + 1u] = half4(fv1);
                                            }
                                        }
                                        if (has_wsub) {
                                            if (pass == 0u) row_ws0 += ws_step;
                                            else            row_ws1 += ws_step;
                                        }
                                    }
                                }
                            }
                        }
                        if (!w_valid) {
                            threadgroup half4* w4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.W[r_l][wc]);
                            w4[0] = half4(0.0h); w4[1] = half4(0.0h);
                            w4[2] = half4(0.0h); w4[3] = half4(0.0h);
                        }
                    }

                    uint sg_w_ok = simd_min(blk_safe ? 1u : 0u);
                    if (lane == 0u) s_bad_w[sg_id] = sg_w_ok;

                    for (uint pass = 0u; pass < x_passes; ++pass) {
                        uint t_l = pass * 32u + wr0;
                        bool t_hot = (pass == 0u) ? t_hot0 : t_hot1;
                        bool x_valid = false;
                        if (t_hot) {
                            int te = tile_e[base_t_off + ulong(t_l) * tile_stride + ulong(cb >> tile_shift)];
                            if (te > SCAR_QW4_EMPTY_EXP_FLOOR) {
                                x_valid = true;
                                float ts = msl_pow2_exact_f32(te - s_tmax[t_l]);
                                device const float4* xr4 = reinterpret_cast<device const float4*>(
                                    x_rot + base_s_off + ulong(t_l) * scr_stride) + ulong(cb) * 16UL + ulong(sub4) * 4UL;
                                threadgroup half4* x4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.X[t_l][wc]);
                                float sub_step = 0.0f;
                                #pragma unroll
                                for (uint k = 0u; k < 4u; ++k) {
                                    float4 rv = xr4[k];
                                    float4 fv = rv * ts;
                                    sub_step += msl_qw4_sgm_subhalf_err4(rv, fv);
                                    x4[k] = half4(fv);
                                }
                                if (pass == 0u) tok_sub0 += sub_step;
                                else            tok_sub1 += sub_step;
                            }
                        }
                        if (!x_valid) {
                            threadgroup half4* x4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.X[t_l][wc]);
                            x4[0] = half4(0.0h); x4[1] = half4(0.0h);
                            x4[2] = half4(0.0h); x4[3] = half4(0.0h);
                        }
                    }

                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if ((s_bad_w[0] & s_bad_w[1] & s_bad_w[2] & s_bad_w[3]) == 0u) {
                        tile_bad_w = true;
                        break;
                    }
                    if (has_hi_t) {
                        #pragma unroll
                        for (uint k = 0u; k < 64u; k += 8u) {
                            msl_qw4_sgm_mma_step<4u, 4u, 4u, 4u>(&s_mem.wx.W[0][0], &s_mem.wx.X[0][0], sg_r, sg_t, k, W_STRIDE, W_STRIDE, acc);
                        }
                    } else {
                        #pragma unroll
                        for (uint k = 0u; k < 64u; k += 8u) {
                            msl_qw4_sgm_mma_step<2u, 4u, 4u, 4u>(&s_mem.wx.W[0][0], &s_mem.wx.X[0][0], sg_r, sg_t, k, W_STRIDE, W_STRIDE, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tile_bad_w) {
                    all_cold = true;
                } else {
                    tok_sub0 += simd_shuffle_xor(tok_sub0, 1u);
                    tok_sub0 += simd_shuffle_xor(tok_sub0, 2u);
                    if (has_wsub) {
                        row_ws0 += simd_shuffle_xor(row_ws0, 1u);
                        row_ws0 += simd_shuffle_xor(row_ws0, 2u);
                        row_ws1 += simd_shuffle_xor(row_ws1, 1u);
                        row_ws1 += simd_shuffle_xor(row_ws1, 2u);
                    }
                    if (has_hi_t) {
                        tok_sub1 += simd_shuffle_xor(tok_sub1, 1u);
                        tok_sub1 += simd_shuffle_xor(tok_sub1, 2u);
                    }
                    if (sub4 == 0u) {
                        s_row_max_w[wr0]       = row_mw_mul * row_sc0;
                        s_row_max_w[wr0 + 32u] = row_mw_mul * row_sc1;
                        if (has_wsub) {
                            s_row_wsub[wr0]       = row_ws0;
                            s_row_wsub[wr0 + 32u] = row_ws1;
                        }
                        s_tok_sub_abs[wr0]     = tok_sub0;
                        if (has_hi_t) s_tok_sub_abs[wr0 + 32u] = tok_sub1;
                    }
                    if (has_hi_t) {
                        msl_qw4_sgm_store<4u, 4u, 4u, 4u>(acc, &s_mem.out[0][0], sg_r, sg_t, OUT_STRIDE);
                    } else {
                        msl_qw4_sgm_store<2u, 4u, 4u, 4u>(acc, &s_mem.out[0][0], sg_r, sg_t, OUT_STRIDE);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        /* 1-pass coalesced hot epilogue (hoisted per-row deq, row_mw & 2-bit/INT4_SCAR r<=16 TB;
         * bijective 0x7FC00000u cold-cell handoff in s_mem.out -> 0 B extra SRAM, 0 WAW race with Step C!). */
        uint tg_any_cold = 0u;
        if (!all_cold) {
            bool hoist_tb = (gp.scar_rank > 0u && gp.scar_rank <= 16u);
            if (hoist_tb && use_i4_scar) {
                if (tid < gp.scar_rank) {
                    ulong tb_bpr    = (ulong(gp.rows) + 63UL) >> 6;
                    ulong tb_sc_off = scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);
                    ulong blk_id    = ulong(tid) * tb_bpr + ulong(row0 >> 6);
                    ushort sc_h     = msl_qw4_ld_u16(blob, ulong(gp.tb_offset) + tb_sc_off + blk_id * 2UL);
                    s_tb_sc[tid]    = (sc_h != 0u) ? msl_qw4_f16_to_f32_finite(sc_h) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint loc_any_cold = 0u;
            uint r_l = tid & 63u;
            if (r_l < r_cnt) {
                uint   r          = row0 + r_l;
                float  row_mw     = s_row_max_w[r_l];
                float  row_wsub   = has_wsub ? s_row_wsub[r_l] : 0.0f;
                ushort rm_h       = msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL);
                int    re2        = int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL));
                uint   tb_u32     = 0u;
                ulong  tb_i4_u64  = 0UL;
                uint   tb_nz_mask = 0u;
                if (hoist_tb) {
                    if (!use_i4_scar) {
                        uint tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                        ulong tb_row = ulong(gp.tb_offset) + ulong(r) * ulong(tb_stride);
                        for (uint bi = 0u; bi < tb_stride; ++bi) {
                            tb_u32 |= (uint(blob[tb_row + ulong(bi)]) << (bi * 8u));
                        }
                        for (uint k = 0u; k < gp.scar_rank; ++k) {
                            uint c2 = (tb_u32 >> (k * 2u)) & 3u;
                            if (c2 == 1u || c2 == 2u) tb_nz_mask |= (1u << k);
                        }
                    } else {
                        ulong tb_bpr = (ulong(gp.rows) + 63UL) >> 6;
                        uint  rblk   = r >> 6;
                        uint  rsub   = r & 63u;
                        for (uint k = 0u; k < gp.scar_rank; ++k) {
                            if (s_tb_sc[k] == 0.0f) continue;
                            ulong blk_id = ulong(k) * tb_bpr + ulong(rblk);
                            uchar pk     = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong(rsub >> 1)];
                            uint  nib    = ((rsub & 1u) != 0u) ? uint(pk >> 4) : uint(pk & 0x0Fu);
                            if (scar_core_int4_unpack_nibble_i32(nib) != 0) {
                                tb_i4_u64  |= (ulong(nib) << (k * 4u));
                                tb_nz_mask |= (1u << k);
                            }
                        }
                    }
                }
                for (uint t_l = (tid >> 6); t_l < t_cnt; t_l += 2u) {
                    bool tok_cold = (t_l < 32u) ? (((base_cold_lo >> t_l) & 1u) != 0u)
                                                : (((base_cold_hi >> (t_l - 32u)) & 1u) != 0u);
                    if (tok_cold) {
                        s_mem.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                        loc_any_cold = 1u;
                        continue;
                    }
                    float raw_v   = s_mem.out[r_l][t_l];
                    float tok_sub = s_tok_sub_abs[t_l];
                    if (scar_core_qw4_sgm_holder_fail_f32(raw_v, row_mw, tok_sub) != 0 ||
                        (has_wsub && scar_core_qw4_sgm_holder_fail_f32(raw_v, SCAR_QW4_SGM_MAX_XROT_ABS_F32, row_wsub) != 0)) {
                        s_mem.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                        loc_any_cold = 1u;
                        continue;
                    }
                    int   tmax  = s_tmax[t_l];
                    float y_val = 0.0f;
                    if (gp.scar_rank == 0u && gp.num_col_spikes == 0u) {
                        if (tmax > SCAR_QW4_EMPTY_EXP_FLOOR && raw_v != 0.0f) {
                            y_val = msl_sanitize_f32(
                                msl_unscale_bilateral_2e_f32(msl_sanitize_f32(raw_v), rm_h, re2, SCAR_FP16_ONE_BITS, tmax));
                        }
                    } else {
                        float acc_m = 0.0f;
                        int   acc_e = 0;
                        if (tmax > SCAR_QW4_EMPTY_EXP_FLOOR && raw_v != 0.0f) {
                            uint ru = as_type<uint>(msl_sanitize_f32(raw_v));
                            if ((ru & 0x7FFFFFFFu) != 0u) {
                                int fe = 0;
                                acc_m = msl_frexp_ieee_bits(ru, fe);
                                acc_e = tmax + fe;
                            }
                        }
                        if (gp.scar_rank > 0u && (!hoist_tb || tb_nz_mask != 0u)) {
                            ulong z_base = ulong(start_a + t_l) * 64UL;
                            if (hoist_tb) {
                                uint m_k = tb_nz_mask;
                                while (m_k != 0u) {
                                    uint k = ctz(m_k);
                                    m_k &= (m_k - 1u);
                                    float zd = z_scar[z_base + ulong(k)];
                                    if (zd == 0.0f) continue;
                                    float bv = !use_i4_scar
                                        ? (((tb_u32 >> (k * 2u)) & 3u) == 1u ? 1.0f : -1.0f)
                                        : (float(scar_core_int4_unpack_nibble_i32(uint((tb_i4_u64 >> (k * 4u)) & 0x0FUL))) * s_tb_sc[k]);
                                    msl_qw4_scar_add_term_2e(bv, zd, z_e_buf[z_base + ulong(k)], use_i4_scar, acc_m, acc_e);
                                }
                            } else {
                                for (uint k = 0u; k < gp.scar_rank; ++k) {
                                    float bv = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, r, k);
                                    if (bv == 0.0f) continue;
                                    float zd = z_scar[z_base + ulong(k)];
                                    if (zd != 0.0f) {
                                        msl_qw4_scar_add_term_2e(bv, zd, z_e_buf[z_base + ulong(k)], use_i4_scar, acc_m, acc_e);
                                    }
                                }
                            }
                        }
                        if (gp.num_col_spikes > 0u) {
                            ulong s_t = base_s_off + ulong(t_l) * scr_stride;
                            msl_qw4_col_spikes_accum_row_2e(
                                blob, sp_off, vals_off, gp.num_col_spikes, gp.rows, gp.cols, r, 0u, 1u,
                                x_col_m, x_col_e, s_t, acc_m, acc_e);
                        }
                        /* Post-(scar + spike) Law-7 bilinear Holder + >=8-bit cancellation guard (catches normal FP16 truncation!). */
                        if (row_mw > 0.0f && tmax > SCAR_QW4_EMPTY_EXP_FLOOR) {
                            float post_raw = (acc_m != 0.0f)
                                ? msl_ldexp_2e_ftz_safe(acc_m, scar_core_sat_add_i32(acc_e, -tmax))
                                : 0.0f;
                            if (scar_core_qw4_sgm_post_scar_fail_f32(raw_v, post_raw, row_mw, tok_sub) != 0 ||
                                (has_wsub && scar_core_qw4_sgm_holder_fail_f32(post_raw, SCAR_QW4_SGM_MAX_XROT_ABS_F32, row_wsub) != 0)) {
                                s_mem.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                                loc_any_cold = 1u;
                                continue;
                            }
                        }
                        if (acc_m != 0.0f) {
                            y_val = msl_sanitize_f32(
                                msl_unscale_bilateral_2e_f32(msl_sanitize_f32(acc_m), rm_h, re2, SCAR_FP16_ONE_BITS, acc_e));
                        }
                    }
                    ulong dst_row = (ep.mode == 2u) ? ulong(assign_dst[start_a + t_l]) : ulong(start_a + t_l);
                    out_y[dst_row * y_stride + ulong(r)] = y_val;
                }
            }
            uint sg_c = simd_or(loc_any_cold);
            if (lane == 0u) s_sg_mask_lo[sg_id] = sg_c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_any_cold = s_sg_mask_lo[0] | s_sg_mask_lo[1] | s_sg_mask_lo[2] | s_sg_mask_lo[3];
        }

        /* Step C: TG-uniform per-cell exact 2^E fallback strictly for cells marked SCAR_IEEE_F32_QNAN_BITS (0 WAW race!). */
        if (all_cold || tg_any_cold != 0u) {
            uint group4 = lane >> 2;
            uint lsub4  = lane & 3u;
            for (uint r_l = sg_id; r_l < r_cnt; r_l += 4u) {
                uint m_lo = full_lo;
                uint m_hi = full_hi;
                if (!all_cold) {
                    bool f0 = (lane < t_cnt) && (as_type<uint>(s_mem.out[r_l][lane]) == SCAR_IEEE_F32_QNAN_BITS);
                    m_lo = simd_or(f0 ? (1u << lane) : 0u);
                    m_hi = 0u;
                    if (has_hi_t) {
                        uint t1 = 32u + lane;
                        bool f1 = (t1 < t_cnt) && (as_type<uint>(s_mem.out[r_l][t1]) == SCAR_IEEE_F32_QNAN_BITS);
                        m_hi = simd_or(f1 ? (1u << lane) : 0u);
                    }
                }
                if ((m_lo | m_hi) == 0u) continue;
                uint r = row0 + r_l;
                ushort rm_h = msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL);
                int    re2  = int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL));
                uint row_blk0 = r * bpr;
                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    uint m = (half_i == 0u) ? m_lo : m_hi;
                    uint t_base = half_i * 32u;
                    while (m != 0u) {
                        uint t = t_base + ctz(m);
                        m &= (m - 1u);
                        float lane_m = 0.0f;
                        int   lane_e = 0;
                        ulong s_t = base_s_off + ulong(t) * scr_stride;
                        ulong t_t = base_t_off + ulong(t) * tile_stride;
                        device const float4* xr_tok4 = reinterpret_cast<device const float4*>(x_rot + s_t);
                        for (uint cb0 = 0u; cb0 < bpr; cb0 += 8u) {
                            uint  cb   = cb0 + group4;
                            float pd   = 0.0f;
                            uint  bs_u = 0u;
                            int   te   = SCAR_QW4_EMPTY_EXP_SENTINEL;
                            if (cb < bpr) {
                                te = tile_e[t_t + ulong(cb >> tile_shift)];
                                if (te > SCAR_QW4_EMPTY_EXP_FLOOR) {
                                    uint blk = row_blk0 + cb;
                                    bs_u = msl_qw4_block_scale_bits(blob, gp, blk);
                                    if (msl_qw4_bits_is_pos_finite(bs_u)) {
                                        pd = msl_qw4_block_sub4_dot_direct(
                                            blob, gp, s_lut, blk, c_stride, use_e8_ms, lsub4, xr_tok4 + ulong(cb) * 16UL);
                                    }
                                }
                            }
                            float p = pd + simd_shuffle_xor(pd, 1u);
                            p += simd_shuffle_xor(p, 2u);
                            if (lsub4 == 0u && p != 0.0f) {
                                msl_qw4_block_accum_2e(p, bs_u, te, lane_m, lane_e);
                            }
                        }
                        if (gp.scar_rank > 0u) {
                            ulong z_base = ulong(start_a + t) * 64UL;
                            for (uint k = lane; k < gp.scar_rank; k += 32u) {
                                float zd = z_scar[z_base + ulong(k)];
                                if (zd == 0.0f) continue;
                                float bv = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, r, k);
                                msl_qw4_scar_add_term_2e(bv, zd, z_e_buf[z_base + ulong(k)], use_i4_scar, lane_m, lane_e);
                            }
                        }
                        if (gp.num_col_spikes > 0u) {
                            msl_qw4_col_spikes_accum_row_2e(
                                blob, sp_off, vals_off, gp.num_col_spikes, gp.rows, gp.cols, r, lane, 32u,
                                x_col_m, x_col_e, s_t, lane_m, lane_e);
                        }
                        float y_val = msl_qw4_block_finalize_row_2e(0.0f, 0, false, lane_m, lane_e, rm_h, re2, lane);
                        if (lane == 0u) {
                            ulong dst_row = (ep.mode == 2u) ? ulong(assign_dst[start_a + t]) : ulong(start_a + t);
                            out_y[dst_row * y_stride + ulong(r)] = y_val;
                        }
                    }
                }
            }
        }

        /* Mandatory Law-3 WAR barrier before next grid-stride row0 overwrites s_mem / s_row_max_w / s_tok_sub_abs. */
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

/* Kernel QW4-3 (Wave B2 / 2J-4 / 2K-2.C): Vectorized 128-Col Raw FP16 matvec (adaptive {1,2,4} rows/SG) + fused B=1 HC4 contraction.
 * ep.aux0 != 0u enables 2^E-exact pre-activation scaling by ep.alpha.
 * ep.aux1 != 0u enables host-verified 8B-aligned ushort4/float4 chunked path (cols % 4 == 0 && rel_off % 8 == 0).
 * ep.mode: 0=raw, 1=c1_logistic, 2=c1_x_logistic, 3=2*c1_logistic, 4=SCAR_QW4_RAW_ACT_HC4_CONTRACT (1 channel d/SG = 4 channels d/TG). */
kernel void k_qw4_raw_f16_gemv(
    device const ushort*           w_f16      [[buffer(0)]],
    device const float*            x_in       [[buffer(1)]],
    device float*                  out_y      [[buffer(2)]],
    constant ScarGpuQw4ElemParams& ep         [[buffer(3)]],
    device const float*            h_norm_opt [[buffer(4)]],
    uint tg_x    [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint rows  = ep.dim;
    uint cols  = ep.group_dim;
    const bool fuse_hc4 = (ep.mode == SCAR_QW4_RAW_ACT_HC4_CONTRACT);
    if (fuse_hc4 && ((rows & 3u) != 0u || rows == 0u)) return;
    const uint D_hc     = rows >> 2;
    const uint ep_act   = fuse_hc4 ? SCAR_QW4_RAW_ACT_NONE : ep.mode;
    bool use_vec4 = (ep.aux1 != 0u) && ((cols & 3u) == 0u);
    device const float4* x_in4 = reinterpret_cast<device const float4*>(x_in);

    /* Wave B2: TG-uniform x_in normal-range pre-check ONCE per TG (eliminates 64x simd_min/row on hc_down!). */
    threadgroup uint s_x_ok[32];
    bool x_all_normal = false;
    if (use_vec4) {
        uint n4 = cols >> 2;
        uint loc_ok = 1u;
        for (uint i = tid; i < n4; i += tg_size) {
            if (!msl_qw4_f32x4_is_fast_normal(x_in4[i])) {
                loc_ok = 0u;
                break;
            }
        }
        uint sg_ok = simd_min(loc_ok);
        if (lane == 0u) s_x_ok[sg_id] = sg_ok;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = msl_num_simdgroups(tg_size);
        uint all_ok = 1u;
        for (uint s = 0u; s < n_sg; ++s) all_ok &= s_x_ok[s];
        x_all_normal = (all_ok != 0u);
    }

    static_assert(SCAR_QW4_RAW_GEMV_ROWS_PER_TG == 16u, "k_qw4_raw_f16_gemv max rows/TG == 4 SGs x 4 rows/SG == 16");
    static_assert(SCAR_QW4_HC_UP_CHANNELS_PER_TG == 4u, "SCAR_QW4_RAW_ACT_HC4_CONTRACT requires 4 SGs x 1 channel/SG == 4 channels/TG");
    const uint work_items = fuse_hc4 ? D_hc : rows;
    const uint rps        = fuse_hc4 ? 1u : scar_core_qw4_raw_gemv_rows_per_sg(rows);
    const uint rptg       = rps << 2;
    const uint row_step   = fuse_hc4 ? D_hc : 1u;
    for (uint tg_r0 = tg_x * rptg; tg_r0 < work_items; tg_r0 += num_tgs * rptg) {
        uint r0 = tg_r0 + sg_id * rps;
        if (r0 >= work_items) continue;
        uint r_rem = fuse_hc4 ? 4u : min(rps, rows - r0);
        float raw_vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        if (use_vec4 && x_all_normal) {
            /* Zero-simd_min 4-row/SG fast path sharing x_in4[c4] across all 4 rows (or 4 strided HC4 streams)! */
            bool has_1 = (r_rem > 1u);
            bool has_2 = (r_rem > 2u);
            bool has_3 = (r_rem > 3u);
            device const ushort4* wr4_0 = reinterpret_cast<device const ushort4*>(w_f16 + ulong(r0 + 0u * row_step) * ulong(cols));
            device const ushort4* wr4_1 = has_1 ? reinterpret_cast<device const ushort4*>(w_f16 + ulong(r0 + 1u * row_step) * ulong(cols)) : wr4_0;
            device const ushort4* wr4_2 = has_2 ? reinterpret_cast<device const ushort4*>(w_f16 + ulong(r0 + 2u * row_step) * ulong(cols)) : wr4_0;
            device const ushort4* wr4_3 = has_3 ? reinterpret_cast<device const ushort4*>(w_f16 + ulong(r0 + 3u * row_step) * ulong(cols)) : wr4_0;
            uint n4 = cols >> 2;
            float fast_acc0 = 0.0f, fast_acc1 = 0.0f, fast_acc2 = 0.0f, fast_acc3 = 0.0f;
            for (uint c4 = lane; c4 < n4; c4 += 32u) {
                float4 xv4 = x_in4[c4];
                fast_acc0 += dot(msl_qw4_f16x4_to_f32x4_finite(wr4_0[c4]), xv4);
                if (has_1) fast_acc1 += dot(msl_qw4_f16x4_to_f32x4_finite(wr4_1[c4]), xv4);
                if (has_2) fast_acc2 += dot(msl_qw4_f16x4_to_f32x4_finite(wr4_2[c4]), xv4);
                if (has_3) fast_acc3 += dot(msl_qw4_f16x4_to_f32x4_finite(wr4_3[c4]), xv4);
            }
            float accs[4] = { fast_acc0, fast_acc1, fast_acc2, fast_acc3 };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    float sum_s = 0.0f;
                    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_raw_f16_vec4_finalize(accs[sub], 0.0f, 0, lane, sum_s, row_max_e);
                    if (lane == 0u) {
                        raw_vals[sub] = msl_qw4_raw_f16_epilogue(sum_s, row_max_e, ep.aux0, ep.alpha, ep_act);
                    }
                }
            }
        } else if (use_vec4) {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(w_f16 + ulong(r0 + sub * row_step) * ulong(cols));
                    float fast_acc = 0.0f, row_m = 0.0f;
                    int   row_e = 0;
                    for (uint base_c = 0u; base_c < cols; base_c += 128u) {
                        uint c = base_c + lane * 4u;
                        bool in_bounds = (c < cols);
                        float4 xv4 = in_bounds ? x_in4[c >> 2] : float4(0.0f);
                        float4 w4  = in_bounds ? msl_qw4_f16x4_to_f32x4_finite(wr4[c >> 2]) : float4(0.0f);
                        msl_qw4_raw_f16_vec4_chunk_step(w4, xv4, in_bounds, lane, fast_acc, row_m, row_e);
                    }
                    float sum_s = 0.0f;
                    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_raw_f16_vec4_finalize(fast_acc, row_m, row_e, lane, sum_s, row_max_e);
                    if (lane == 0u) {
                        raw_vals[sub] = msl_qw4_raw_f16_epilogue(sum_s, row_max_e, ep.aux0, ep.alpha, ep_act);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    float y_val = msl_qw4_raw_f16_row_exact_2e(
                        w_f16 + ulong(r0 + sub * row_step) * ulong(cols), x_in, cols, ep.aux0, ep.alpha, ep_act, lane);
                    if (lane == 0u) {
                        raw_vals[sub] = y_val;
                    }
                }
            }
        }

        if (lane == 0u) {
            if (fuse_hc4) {
                out_y[r0] = scar_core_qw4_hc4_contract_2e_f32(
                    h_norm_opt[r0 + 0u * D_hc],
                    h_norm_opt[r0 + 1u * D_hc],
                    h_norm_opt[r0 + 2u * D_hc],
                    h_norm_opt[r0 + 3u * D_hc],
                    raw_vals[0], raw_vals[1], raw_vals[2], raw_vals[3]);
            } else {
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    if (sub < r_rem) {
                        out_y[r0 + sub] = raw_vals[sub];
                    }
                }
            }
        }
    }
}

/* Kernel QW4-3b (Wave C/B2): Batched Weight-Reusing Raw FP16 GEMM (4 rows/TG x up to TM=8 tokens/TG) with per-token normal-range pre-check.
 * Strictly per-token 2^E e_chunk/row_m/row_e isolation (zero cross-token FTZ or 0*1e35 wipeout!).
 * ep.dim=rows, ep.group_dim=cols, ep.num_groups=B, ep.mode=0..3, ep.aux0=(use_alpha?1:0)|(use_vec4?2:0), ep.aux1=y_stride. */
kernel void k_qw4_raw_f16_gemm(
    device const ushort*           w_f16 [[buffer(0)]],
    device const float*            x_in  [[buffer(1)]], /* [B * cols] */
    device float*                  out_y [[buffer(2)]], /* [B * y_stride] */
    constant ScarGpuQw4ElemParams& ep    [[buffer(3)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint b0 = tg_pos.y * SCAR_QW4_RAW_GEMM_TM;
    uint B  = ep.num_groups;
    if (b0 >= B) return;
    uint t_cnt = min(SCAR_QW4_RAW_GEMM_TM, B - b0);

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint rows  = ep.dim;
    uint cols  = ep.group_dim;
    ulong y_stride = ulong((ep.aux1 > 0u) ? ep.aux1 : rows);
    uint use_alpha = ep.aux0 & 1u;
    bool use_vec4  = ((ep.aux0 & 2u) != 0u) && ((cols & 3u) == 0u);

    /* Wave B2: Per-token TG-uniform normal-range bitmask (1 bit per t < t_cnt; 1 adversarial token never slows the other 7!). */
    threadgroup uint s_tok_mask[32];
    uint x_norm_mask = 0u;
    uint full_mask   = (1u << t_cnt) - 1u;
    if (use_vec4) {
        uint n4 = cols >> 2;
        uint loc_mask = full_mask;
        for (uint t = 0u; t < t_cnt; ++t) {
            device const float4* xt4 = reinterpret_cast<device const float4*>(x_in + ulong(b0 + t) * ulong(cols));
            for (uint i = tid; i < n4; i += tg_size) {
                if (!msl_qw4_f32x4_is_fast_normal(xt4[i])) {
                    loc_mask &= ~(1u << t);
                    break;
                }
            }
        }
        uint sg_mask = simd_and(loc_mask);
        if (lane == 0u) s_tok_mask[sg_id] = sg_mask;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = msl_num_simdgroups(tg_size);
        uint m = full_mask;
        for (uint s = 0u; s < n_sg; ++s) m &= s_tok_mask[s];
        x_norm_mask = m;
    }

    static_assert(SCAR_QW4_GEMM_ROWS_PER_TG == 4u, "k_qw4_raw_f16_gemm requires 4 SGs x 1 row/SG == 4 rows/TG");
    for (uint r = tg_pos.x * SCAR_QW4_GEMM_ROWS_PER_TG + sg_id; r < rows; r += num_tgs.x * SCAR_QW4_GEMM_ROWS_PER_TG) {
        ulong base = ulong(r) * ulong(cols);

        if (use_vec4) {
            device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(w_f16 + base);
            if (x_norm_mask == full_mask) {
                /* All tokens normal-range: zero simd_min, zero row_m/row_e registers! */
                uint n4 = cols >> 2;
                float fast_acc[SCAR_QW4_RAW_GEMM_TM];
                for (uint t = 0u; t < SCAR_QW4_RAW_GEMM_TM; ++t) fast_acc[t] = 0.0f;
                for (uint c4 = lane; c4 < n4; c4 += 32u) {
                    float4 w4 = msl_qw4_f16x4_to_f32x4_finite(wr4[c4]);
                    for (uint t = 0u; t < t_cnt; ++t) {
                        device const float4* xt4 = reinterpret_cast<device const float4*>(x_in + ulong(b0 + t) * ulong(cols));
                        fast_acc[t] += dot(w4, xt4[c4]);
                    }
                }
                for (uint t = 0u; t < t_cnt; ++t) {
                    float sum_s = 0.0f;
                    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_raw_f16_vec4_finalize(fast_acc[t], 0.0f, 0, lane, sum_s, row_max_e);
                    if (lane == 0u) {
                        out_y[ulong(b0 + t) * y_stride + ulong(r)] =
                            msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, ep.alpha, ep.mode);
                    }
                }
            } else {
                float fast_acc[SCAR_QW4_RAW_GEMM_TM];
                float row_m[SCAR_QW4_RAW_GEMM_TM];
                int   row_e[SCAR_QW4_RAW_GEMM_TM];
                for (uint t = 0u; t < SCAR_QW4_RAW_GEMM_TM; ++t) {
                    fast_acc[t] = 0.0f;
                    row_m[t] = 0.0f;
                    row_e[t] = 0;
                }

                for (uint base_c = 0u; base_c < cols; base_c += 128u) {
                    uint c = base_c + lane * 4u;
                    bool in_bounds = (c < cols);
                    float4 w4 = in_bounds ? msl_qw4_f16x4_to_f32x4_finite(wr4[c >> 2]) : float4(0.0f);
                    for (uint t = 0u; t < t_cnt; ++t) {
                        device const float4* xt4 = reinterpret_cast<device const float4*>(x_in + ulong(b0 + t) * ulong(cols));
                        float4 xv4 = in_bounds ? xt4[c >> 2] : float4(0.0f);
                        if (((x_norm_mask >> t) & 1u) != 0u) {
                            if (in_bounds) fast_acc[t] += dot(w4, xv4);
                        } else {
                            msl_qw4_raw_f16_vec4_chunk_step(w4, xv4, in_bounds, lane, fast_acc[t], row_m[t], row_e[t]);
                        }
                    }
                }
                for (uint t = 0u; t < t_cnt; ++t) {
                    float sum_s = 0.0f;
                    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_raw_f16_vec4_finalize(fast_acc[t], row_m[t], row_e[t], lane, sum_s, row_max_e);
                    if (lane == 0u) {
                        out_y[ulong(b0 + t) * y_stride + ulong(r)] =
                            msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, ep.alpha, ep.mode);
                    }
                }
            }
        } else {
            for (uint t = 0u; t < t_cnt; ++t) {
                float y_val = msl_qw4_raw_f16_row_exact_2e(
                    w_f16 + base, x_in + ulong(b0 + t) * ulong(cols), cols, use_alpha, ep.alpha, ep.mode, lane);
                if (lane == 0u) {
                    out_y[ulong(b0 + t) * y_stride + ulong(r)] = y_val;
                }
            }
        }
    }
}

#if (!defined(SCAR_MSL_ENABLE_SGM) || (SCAR_MSL_ENABLE_SGM != 0)) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230)
/* Kernel QW4-3c (Stage 2F-2): Apple7+ simdgroup_matrix<half,8,8> SRAM-Tiled Raw FP16 Prefill GEMM.
 * 32 rows/TG x up to 32 tokens/TG x K_STEP=64 (4 SGs x 16x16), 9.52 KiB union SRAM (<= 16 KiB, 6 TG/core),
 * OUT_STRIDE=36 (0-byte bank-conflict padding), MTLMathModeSafe.
 * Law-8 host-verified ushort4/float4 loads (ep.aux0 & 2u && cols % 4 == 0) with scalar fallback for odd/unaligned inputs.
 * Branchless IEEE-754 bit-max Step A + per-cell Holder guard (scar_core_qw4_sgm_holder_fail_f32) +
 * 1-pass coalesced hot epilogue (0 WAW race, 0 s_row_cold SRAM) + TG-uniform per-cell exact 2^E Step C fallback.
 * Grid = (min((rows+31)/32, 32768), ceil(B/32), 1), tg_size = 128. */
kernel void k_qw4_raw_f16_gemm_sgm(
    device const ushort*           w_f16 [[buffer(0)]],
    device const float*            x_in  [[buffer(1)]], /* [B * cols] */
    device float*                  out_y [[buffer(2)]], /* [B * y_stride] */
    constant ScarGpuQw4ElemParams& ep    [[buffer(3)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    uint b0 = tg_pos.y * SCAR_QW4_SGM_RAW_TM;
    uint B  = ep.num_groups;
    if (b0 >= B) return;
    uint t_cnt = min(SCAR_QW4_SGM_RAW_TM, B - b0);

    constexpr uint F16_STRIDE = 72u; /* 64 + 8: 16B-aligned simdgroup_load stride, bank-conflict-free */
    constexpr uint OUT_STRIDE = 36u; /* 32 + 4: 16B-aligned simdgroup_store stride, 0-byte padding (4608B <= 9216B) */
    union alignas(16) SgmF16Smem {
        struct {
            half W[SCAR_QW4_SGM_RAW_ROWS_PER_TG][F16_STRIDE];
            half X[SCAR_QW4_SGM_RAW_TM][F16_STRIDE];
        } wx;
        float out[SCAR_QW4_SGM_RAW_ROWS_PER_TG][OUT_STRIDE];
    };
    static_assert(SCAR_QW4_SGM_RAW_ROWS_PER_TG == 32u && SCAR_QW4_SGM_RAW_TM == 32u,
                  "k_qw4_raw_f16_gemm_sgm requires 32x32 tile");
    static_assert(sizeof(SgmF16Smem) + 528u <= 16384u, "k_qw4_raw_f16_gemm_sgm SRAM must stay <= 16 KiB");

    threadgroup SgmF16Smem s_mem;
    threadgroup int   s_x_emax[SCAR_QW4_SGM_RAW_TM];
    threadgroup float s_x_inv[SCAR_QW4_SGM_RAW_TM];
    threadgroup float s_row_max_w[SCAR_QW4_SGM_RAW_ROWS_PER_TG];
    threadgroup float s_tok_sub_abs[SCAR_QW4_SGM_RAW_TM];
    threadgroup uint  s_sg_mask[4];

    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
    uint rows  = ep.dim;
    uint cols  = ep.group_dim;
    ulong y_stride = ulong((ep.aux1 > 0u) ? ep.aux1 : rows);
    uint use_alpha = ep.aux0 & 1u;
    bool use_vec4  = ((ep.aux0 & 2u) != 0u) && ((cols & 3u) == 0u);
    uint full_tok_mask = (t_cnt == 32u) ? 0xFFFFFFFFu : ((1u << t_cnt) - 1u);

    /* Step A: Branchless IEEE-754 unsigned bit-max + AGX-DAZ subnormal guard once per TG (Law-3 SIMD-uniform; 1 frexp/tok). */
    uint loc_cold = 0u;
    for (uint t = sg_id; t < t_cnt; t += 4u) {
        device const float* xt = x_in + ulong(b0 + t) * ulong(cols);
        uint max_ax  = 0u;
        uint has_sub = 0u;
        if (use_vec4) {
            device const float4* xt4 = reinterpret_cast<device const float4*>(xt);
            uint n4 = cols >> 2;
            for (uint c4 = lane; c4 < n4; c4 += 32u) {
                float4 v = xt4[c4];
                uint ax0 = as_type<uint>(v.x) & 0x7FFFFFFFu;
                uint ax1 = as_type<uint>(v.y) & 0x7FFFFFFFu;
                uint ax2 = as_type<uint>(v.z) & 0x7FFFFFFFu;
                uint ax3 = as_type<uint>(v.w) & 0x7FFFFFFFu;
                max_ax = max(max_ax, max(max(ax0, ax1), max(ax2, ax3)));
                has_sub |= uint((ax0 - 1u) < 0x007FFFFFu) | uint((ax1 - 1u) < 0x007FFFFFu) |
                           uint((ax2 - 1u) < 0x007FFFFFu) | uint((ax3 - 1u) < 0x007FFFFFu);
            }
        } else {
            for (uint c = lane; c < cols; c += 32u) {
                uint ax = as_type<uint>(xt[c]) & 0x7FFFFFFFu;
                max_ax = max(max_ax, ax);
                has_sub |= uint((ax - 1u) < 0x007FFFFFu);
            }
        }
        uint tmax_ax = simd_max(max_ax);
        uint any_sub = simd_or(has_sub);
        if (lane == 0u) {
            int  tmax   = SCAR_QW4_EMPTY_EXP_SENTINEL;
            bool tok_ok = false;
            if (tmax_ax >= 0x7F800000u) {
                tok_ok = false; /* NaN/Inf -> route token to exact 2^E fallback */
            } else if (tmax_ax == 0u) {
                tok_ok = true;  /* all +-0.0f */
            } else {
                (void)msl_frexp_ieee_bits(tmax_ax, tmax);
                /* Law-7 AGX DAZ guard: if tmax < 0 (x_inv > 1.0f) and any FP32 subnormal is present,
                 * rv * x_inv would flush subnormals to 0 before scaling up -> route token to exact 2^E Step C! */
                tok_ok = (tmax >= -100 && tmax <= 100) && !(tmax < 0 && any_sub != 0u);
            }
            s_x_emax[t] = tmax;
            s_x_inv[t]  = (tok_ok && tmax > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_pow2_exact_f32(-tmax) : 0.0f;
            if (!tok_ok) loc_cold |= (1u << t);
        }
    }
    if (lane == 0u) s_sg_mask[sg_id] = loc_cold;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_cold_mask = (s_sg_mask[0] | s_sg_mask[1] | s_sg_mask[2] | s_sg_mask[3]) & full_tok_mask;
    bool all_cold = (base_cold_mask == full_tok_mask);

    uint wr   = tid >> 2;          /* 0..31 */
    uint sub4 = tid & 3u;          /* 0..3 */
    uint wc   = sub4 * 16u;        /* 0, 16, 32, 48 */
    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_t = (sg_id & 1u) * 16u;
    bool  t_hot  = (wr < t_cnt) && (((base_cold_mask >> wr) & 1u) == 0u);
    float x_inv  = t_hot ? s_x_inv[wr] : 0.0f;
    bool  t_load = t_hot && (x_inv != 0.0f);
    device const float* x_row = t_load ? (x_in + ulong(b0 + wr) * ulong(cols)) : x_in;

    /* Step B: TG-uniform grid-stride outer loop over 32-row tiles (Law 3). */
    for (uint row0 = tg_pos.x * SCAR_QW4_SGM_RAW_ROWS_PER_TG;
         row0 < rows;
         row0 += num_tgs.x * SCAR_QW4_SGM_RAW_ROWS_PER_TG) {
        uint r_cnt = min(SCAR_QW4_SGM_RAW_ROWS_PER_TG, rows - row0);
        uint tg_any_cold = 0u;

        if (!all_cold) {
            /* Disjoint lexical scope for simdgroup_float8x8 acc[2][2] (freed BEFORE epilogue & Step C!). */
            {
                simdgroup_float8x8 acc[2][2];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }
                uint gr    = row0 + wr;
                bool r_ok  = (gr < rows);
                device const ushort* w_row = r_ok ? (w_f16 + ulong(gr) * ulong(cols)) : w_f16;
                uint  loc_wmax_u = 0u;
                float loc_sub    = 0.0f;

                for (uint c0 = 0u; c0 < cols; c0 += 64u) {
                    if (use_vec4) {
                        device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(w_row);
                        device const float4*  xr4 = reinterpret_cast<device const float4*>(x_row);
                        threadgroup half4* sw4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.W[wr][wc]);
                        threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(&s_mem.wx.X[wr][wc]);
                        #pragma unroll
                        for (uint k = 0u; k < 4u; ++k) {
                            uint c = c0 + wc + k * 4u;
                            if (r_ok && c < cols) {
                                ushort4 sh4 = wr4[c >> 2];
                                half h0 = msl_qw4_f16_bits_to_half_finite(sh4.x);
                                half h1 = msl_qw4_f16_bits_to_half_finite(sh4.y);
                                half h2 = msl_qw4_f16_bits_to_half_finite(sh4.z);
                                half h3 = msl_qw4_f16_bits_to_half_finite(sh4.w);
                                sw4[k] = half4(h0, h1, h2, h3);
                                uint u0 = uint(as_type<ushort>(h0) & ushort(0x7FFFu));
                                uint u1 = uint(as_type<ushort>(h1) & ushort(0x7FFFu));
                                uint u2 = uint(as_type<ushort>(h2) & ushort(0x7FFFu));
                                uint u3 = uint(as_type<ushort>(h3) & ushort(0x7FFFu));
                                loc_wmax_u = max(loc_wmax_u, max(max(u0, u1), max(u2, u3)));
                            } else {
                                sw4[k] = half4(0.0h);
                            }
                            if (t_load && c < cols) {
                                float4 rv = xr4[c >> 2];
                                float4 fv = rv * x_inv;
                                loc_sub += msl_qw4_sgm_subhalf_err4(rv, fv);
                                sx4[k] = half4(fv);
                            } else {
                                sx4[k] = half4(0.0h);
                            }
                        }
                    } else {
                        for (uint k = 0u; k < 16u; ++k) {
                            uint c = c0 + wc + k;
                            if (r_ok && c < cols) {
                                half wh = msl_qw4_f16_bits_to_half_finite(w_row[c]);
                                s_mem.wx.W[wr][wc + k] = wh;
                                loc_wmax_u = max(loc_wmax_u, uint(as_type<ushort>(wh) & ushort(0x7FFFu)));
                            } else {
                                s_mem.wx.W[wr][wc + k] = half(0.0h);
                            }
                            if (t_load && c < cols) {
                                float xr = x_row[c];
                                float xv = xr * x_inv;
                                loc_sub += msl_qw4_sgm_subhalf_err(as_type<uint>(xr) & 0x7FFFFFFFu, xv);
                                s_mem.wx.X[wr][wc + k] = half(xv);
                            } else {
                                s_mem.wx.X[wr][wc + k] = half(0.0h);
                            }
                        }
                    }

                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint k = 0u; k < 64u; k += 8u) {
                        msl_qw4_sgm_mma_step<2u, 2u>(&s_mem.wx.W[0][0], &s_mem.wx.X[0][0], sg_r, sg_t, k, F16_STRIDE, F16_STRIDE, acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                loc_wmax_u = max(loc_wmax_u, simd_shuffle_xor(loc_wmax_u, 1u));
                loc_wmax_u = max(loc_wmax_u, simd_shuffle_xor(loc_wmax_u, 2u));
                loc_sub += simd_shuffle_xor(loc_sub, 1u);
                loc_sub += simd_shuffle_xor(loc_sub, 2u);
                if (sub4 == 0u) {
                    s_row_max_w[wr]   = msl_qw4_f16_to_f32_finite(ushort(loc_wmax_u));
                    s_tok_sub_abs[wr] = loc_sub;
                }
                msl_qw4_sgm_store<2u, 2u>(acc, &s_mem.out[0][0], sg_r, sg_t, OUT_STRIDE);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            /* 1-pass coalesced hot epilogue (hoisted per-row row_mw -> 8x fewer SRAM loads,
             * 100% coalesced 128B stores; s_mem.out stays immutable for Step C!). */
            uint loc_any_cold = 0u;
            if (lane < r_cnt) {
                uint  r      = row0 + lane;
                float row_mw = s_row_max_w[lane];
                for (uint t_l = sg_id; t_l < t_cnt; t_l += 4u) {
                    if (((base_cold_mask >> t_l) & 1u) != 0u) {
                        loc_any_cold = 1u;
                        continue;
                    }
                    float raw_v = s_mem.out[lane][t_l];
                    if (scar_core_qw4_sgm_holder_fail_f32(raw_v, row_mw, s_tok_sub_abs[t_l]) != 0) {
                        loc_any_cold = 1u;
                        continue;
                    }
                    float sum_s = 0.0f;
                    int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    int   x_emax = s_x_emax[t_l];
                    if (x_emax > SCAR_QW4_EMPTY_EXP_FLOOR && raw_v != 0.0f) {
                        uint ru = as_type<uint>(msl_sanitize_f32(raw_v));
                        if ((ru & 0x7FFFFFFFu) != 0u) {
                            int fe = 0;
                            sum_s     = msl_frexp_ieee_bits(ru, fe);
                            row_max_e = x_emax + fe;
                        }
                    }
                    out_y[ulong(b0 + t_l) * y_stride + ulong(r)] =
                        msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, ep.alpha, ep.mode);
                }
            }
            uint sg_c = simd_or(loc_any_cold);
            if (lane == 0u) s_sg_mask[sg_id] = sg_c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_any_cold = s_sg_mask[0] | s_sg_mask[1] | s_sg_mask[2] | s_sg_mask[3];
        }

        /* Step C: TG-uniform per-cell exact 2^E fallback (msl_qw4_raw_f16_row_exact_2e) strictly on cold (r_l, t) cells! */
        if (all_cold || tg_any_cold != 0u) {
            for (uint r_l = sg_id; r_l < r_cnt; r_l += 4u) {
                uint m = full_tok_mask;
                if (!all_cold) {
                    float row_mw = s_row_max_w[r_l];
                    bool fail = (lane < t_cnt) &&
                                ((((base_cold_mask >> lane) & 1u) != 0u) ||
                                 (scar_core_qw4_sgm_holder_fail_f32(s_mem.out[r_l][lane], row_mw, s_tok_sub_abs[lane]) != 0));
                    m = simd_or(fail ? (1u << lane) : 0u);
                }
                if (m == 0u) continue;
                uint r = row0 + r_l;
                device const ushort* w_row = w_f16 + ulong(r) * ulong(cols);
                while (m != 0u) {
                    uint t = ctz(m);
                    m &= (m - 1u);
                    float y_val = msl_qw4_raw_f16_row_exact_2e(
                        w_row, x_in + ulong(b0 + t) * ulong(cols), cols, use_alpha, ep.alpha, ep.mode, lane);
                    if (lane == 0u) {
                        out_y[ulong(b0 + t) * y_stride + ulong(r)] = y_val;
                    }
                }
            }
        }

        /* Mandatory Law-3 WAR barrier before next grid-stride row0 overwrites s_mem. */
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

/* Kernel QW4-4: GPU-Only MoE Top-K Routing with Sovereign Tsallis-1.5 Sparse Weights.
 * Grid = (B, 1, 1), tg_size = 128 (<= 4 KiB SRAM; handles B=1 and batched prefill B<=128 seamlessly). */
kernel void k_qw4_moe_route_tsallis15(
    constant ScarGpuMoeRouteParams& mp   [[buffer(0)]],
    device const float*             scores [[buffer(1)]],       /* [B * num_experts] */
    device uint*                    out_topk_ids [[buffer(2)]], /* [B * 8] */
    device float*                   out_topk_w   [[buffer(3)]], /* [B * 8] */
    uint batch_b [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_top_val[SCAR_MOE_MAX_TOPK];
    threadgroup float s_top_w[SCAR_MOE_MAX_TOPK];
    threadgroup float s_red[32];

    uint E = mp.num_experts;
    uint K = min(mp.top_k, min(E, SCAR_MOE_MAX_TOPK));
    device const float* sc_b = scores + ulong(batch_b) * ulong(E);
    device uint*  ids_b = out_topk_ids + ulong(batch_b) * ulong(SCAR_MOE_MAX_TOPK);
    device float* w_b   = out_topk_w   + ulong(batch_b) * ulong(SCAR_MOE_MAX_TOPK);

    if (tid == 0u) {
        uint top_ids[SCAR_MOE_MAX_TOPK];
        float top_val[SCAR_MOE_MAX_TOPK];
        for (uint k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
            top_ids[k] = 0xFFFFFFFFu;
            top_val[k] = -SCAR_FLT_MAX_F32;
        }
        for (uint e = 0u; e < E; ++e) {
            float sc = msl_sanitize_f32(sc_b[e]);
            if (K > 0u && top_ids[K - 1u] != 0xFFFFFFFFu && sc <= top_val[K - 1u]) continue;
            for (uint k = 0u; k < K; ++k) {
                if (top_ids[k] == 0xFFFFFFFFu || sc > top_val[k]) {
                    for (uint j = K - 1u; j > k; --j) {
                        top_val[j] = top_val[j - 1u];
                        top_ids[j] = top_ids[j - 1u];
                    }
                    top_val[k] = sc;
                    top_ids[k] = e;
                    break;
                }
            }
        }
        float inv_t_moe = scar_core_tsallis15_simplex_inv_temp_f32(K);
        for (uint k = 0u; k < K; ++k) {
            ids_b[k]     = (top_ids[k] == 0xFFFFFFFFu) ? 0u : top_ids[k];
            s_top_val[k] = msl_sanitize_f32(msl_sanitize_f32(top_val[k]) * inv_t_moe);
        }
        for (uint k = K; k < SCAR_MOE_MAX_TOPK; ++k) {
            ids_b[k]     = 0u;
            w_b[k]       = 0.0f;
            s_top_val[k] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (K == 1u) {
        if (tid == 0u) w_b[0] = 1.0f;
    } else if (K > 1u) {
        (void)msl_tsallis15_tg(s_top_val, s_top_w, s_red, K, tid, tg_size);
        if (tid < K) w_b[tid] = s_top_w[tid];
    }
}

/* Kernel QW4-4b (Wave C/B2/2F-3): 100% GPU-Side MoE Group Sort & Indirect Dispatch Builder.
 *   - E <= SCAR_QW4_MOE_COUNT_SORT_MAX_E (1024): O(B*K + E) deterministic counting sort (B <= 2048, A <= 16384).
 *   - E > 1024: Law-3 tg_size-agnostic 1024-element bitonic fallback (B <= 128, A <= 1024, E up to 4M).
 * Emits assign_{eid,tok,dst}, ScarGpuMoeGemmChunk[], moe_meta[2]={total_assign, num_chunks}, and
 * ScarGpuIndirectArgs[7] with all grid dims clamped >= 1u (zero {0,0,0} indirect dispatches!).
 * Grid = (1, 1, 1), tg_size = 256 (8 KiB SRAM total, Law-3/Law-7 safe). */
kernel void k_qw4_moe_group_sort(
    constant ScarGpuMoeGroupSortParams& gp [[buffer(0)]],
    device const uint*        topk_ids     [[buffer(1)]], /* [B * 8] */
    device const float*       topk_w       [[buffer(2)]], /* [B * 8] */
    device uint*              assign_eid   [[buffer(3)]], /* [SCAR_QW4_MOE_GROUP_MAX_ASSIGN] */
    device uint*              assign_tok   [[buffer(4)]], /* [SCAR_QW4_MOE_GROUP_MAX_ASSIGN] */
    device uint*              assign_dst   [[buffer(5)]], /* [SCAR_QW4_MOE_GROUP_MAX_ASSIGN] */
    device ScarGpuMoeGemmChunk* out_chunks [[buffer(6)]], /* [SCAR_QW4_MOE_GROUP_MAX_ASSIGN] */
    device uint*              moe_meta     [[buffer(7)]], /* [2]: total_assign, num_chunks */
    device ScarGpuIndirectArgs* ind_args   [[buffer(8)]], /* [SCAR_QW4_MOE_IND_COUNT = 7] */
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    static_assert((1u << SCAR_QW4_MOE_SORT_EID_SHIFT) == SCAR_QW4_MOE_MAX_ASSIGN,
                  "SCAR_QW4_MOE_SORT_EID_SHIFT must equal log2(SCAR_QW4_MOE_MAX_ASSIGN)");
    static_assert(SCAR_QW4_MOE_GROUP_MAX_BATCH * SCAR_MOE_MAX_TOPK == SCAR_QW4_MOE_GROUP_MAX_ASSIGN,
                  "SCAR_QW4_MOE_GROUP_MAX_ASSIGN must equal GROUP_MAX_BATCH * SCAR_MOE_MAX_TOPK");
    threadgroup atomic_uint s_cnt[SCAR_QW4_MOE_COUNT_SORT_MAX_E]; /* 4 KiB */
    threadgroup uint        s_keys[SCAR_QW4_MOE_MAX_ASSIGN];      /* 4 KiB */

    const uint K      = min(gp.top_k, SCAR_MOE_MAX_TOPK);
    const uint E      = gp.num_experts;
    const uint max_tm = (gp.chunk_tm > 0u) ? min(gp.chunk_tm, SCAR_QW4_SGM_TM) : SCAR_QW4_GEMM_TM;
    uint total_a  = 0u;
    uint n_chunks = 0u;

    if (E <= SCAR_QW4_MOE_COUNT_SORT_MAX_E) {
        /* TG-uniform fast deterministic counting sort: B <= 2048, A <= 16384 */
        const uint B       = min(gp.batch_size, SCAR_QW4_MOE_GROUP_MAX_BATCH);
        const uint n_pairs = B * K;

        for (uint e = tid; e < E; e += tg_size) {
            atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (K > 0u && E > 0u) {
            for (uint idx = tid; idx < n_pairs; idx += tg_size) {
                uint b   = idx / K;
                uint k   = idx - b * K;
                uint eid = topk_ids[b * SCAR_MOE_MAX_TOPK + k];
                float w  = topk_w[b * SCAR_MOE_MAX_TOPK + k];
                if (eid < E && scar_core_isfinite_f32(w) && w > 0.0f) {
                    atomic_fetch_add_explicit(&s_cnt[eid], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            for (uint e = 0u; e < E; ++e) {
                uint cnt = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
                atomic_store_explicit(&s_cnt[e], total_a, memory_order_relaxed);
                uint off = 0u;
                while (off < cnt) {
                    uint tc = min(max_tm, cnt - off);
                    if (n_chunks < SCAR_QW4_MOE_GROUP_MAX_ASSIGN) {
                        ScarGpuMoeGemmChunk ch;
                        ch.slot_idx     = e;
                        ch.start_assign = total_a + off;
                        ch.t_cnt        = tc;
                        ch.flags        = 0u;
                        out_chunks[n_chunks++] = ch;
                    }
                    off += tc;
                }
                total_a += cnt;
            }
            if (K > 0u && E > 0u && total_a > 0u) {
                for (uint b = 0u; b < B; ++b) {
                    ulong row_off = ulong(b) * ulong(SCAR_MOE_MAX_TOPK);
                    uint  dst_row = b * K;
                    for (uint k = 0u; k < K; ++k) {
                        uint  eid = topk_ids[row_off + ulong(k)];
                        float w   = topk_w[row_off + ulong(k)];
                        if (eid < E && scar_core_isfinite_f32(w) && w > 0.0f) {
                            uint pos = atomic_load_explicit(&s_cnt[eid], memory_order_relaxed);
                            atomic_store_explicit(&s_cnt[eid], pos + 1u, memory_order_relaxed);
                            if (pos < SCAR_QW4_MOE_GROUP_MAX_ASSIGN) {
                                assign_eid[pos] = eid;
                                assign_tok[pos] = b;
                                assign_dst[pos] = dst_row + k;
                            }
                        }
                    }
                }
            }
        }
    } else {
        /* TG-uniform Law-3 1024-element bitonic fallback for E > 1024 (B <= 128, A <= 1024) */
        const uint B             = min(gp.batch_size, SCAR_QW4_PREFILL_MAX_BATCH);
        const uint n_pairs       = B * K;
        const uint max_valid_eid = (1u << (32u - SCAR_QW4_MOE_SORT_EID_SHIFT)) - 1u;

        for (uint idx = tid; idx < SCAR_QW4_MOE_MAX_ASSIGN; idx += tg_size) {
            uint key = 0xFFFFFFFFu;
            if (K > 0u && idx < n_pairs) {
                uint b   = idx / K;
                uint k   = idx - b * K;
                uint eid = topk_ids[b * SCAR_MOE_MAX_TOPK + k];
                float w  = topk_w[b * SCAR_MOE_MAX_TOPK + k];
                if (eid < E && eid < max_valid_eid && scar_core_isfinite_f32(w) && w > 0.0f) {
                    key = (eid << SCAR_QW4_MOE_SORT_EID_SHIFT) | (b << 3) | k;
                }
            }
            s_keys[idx] = key;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= SCAR_QW4_MOE_MAX_ASSIGN; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint i = tid; i < SCAR_QW4_MOE_MAX_ASSIGN; i += tg_size) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0u);
                        uint ki = s_keys[i];
                        uint kj = s_keys[ixj];
                        if ((asc && ki > kj) || (!asc && ki < kj)) {
                            s_keys[i]   = kj;
                            s_keys[ixj] = ki;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid == 0u) {
            uint cur_eid   = 0xFFFFFFFFu;
            uint run_start = 0u;
            uint run_cnt   = 0u;

            for (uint i = 0u; i < SCAR_QW4_MOE_MAX_ASSIGN; ++i) {
                uint key = s_keys[i];
                if (key == 0xFFFFFFFFu) break;
                uint eid = key >> SCAR_QW4_MOE_SORT_EID_SHIFT;
                uint b   = (key >> 3) & (SCAR_QW4_PREFILL_MAX_BATCH - 1u);
                uint k   = key & (SCAR_MOE_MAX_TOPK - 1u);
                assign_eid[total_a] = eid;
                assign_tok[total_a] = b;
                assign_dst[total_a] = b * K + k;

                if (eid == cur_eid && run_cnt < max_tm) {
                    run_cnt++;
                } else {
                    if (run_cnt > 0u) {
                        ScarGpuMoeGemmChunk ch;
                        ch.slot_idx     = cur_eid;
                        ch.start_assign = run_start;
                        ch.t_cnt        = run_cnt;
                        ch.flags        = 0u;
                        out_chunks[n_chunks++] = ch;
                    }
                    cur_eid   = eid;
                    run_start = total_a;
                    run_cnt   = 1u;
                }
                total_a++;
            }
            if (run_cnt > 0u) {
                ScarGpuMoeGemmChunk ch;
                ch.slot_idx     = cur_eid;
                ch.start_assign = run_start;
                ch.t_cnt        = run_cnt;
                ch.flags        = 0u;
                out_chunks[n_chunks++] = ch;
            }
        }
    }

    if (tid == 0u) {
        moe_meta[0] = total_a;
        moe_meta[1] = n_chunks;

        uint y_a = max(total_a, 1u);
        uint y_c = max(n_chunks, 1u);
        ind_args[SCAR_QW4_MOE_IND_PREP_GU].threadgroupsPerGrid[0] = max(gp.max_tiles_gu, 1u);
        ind_args[SCAR_QW4_MOE_IND_PREP_GU].threadgroupsPerGrid[1] = y_a;
        ind_args[SCAR_QW4_MOE_IND_PREP_GU].threadgroupsPerGrid[2] = 1u;

        ind_args[SCAR_QW4_MOE_IND_SCAR_GU].threadgroupsPerGrid[0] = max(gp.max_scar_gu, 1u);
        ind_args[SCAR_QW4_MOE_IND_SCAR_GU].threadgroupsPerGrid[1] = y_a;
        ind_args[SCAR_QW4_MOE_IND_SCAR_GU].threadgroupsPerGrid[2] = 1u;

        ind_args[SCAR_QW4_MOE_IND_GU].threadgroupsPerGrid[0]      = max(gp.row_tgs_gu, 1u);
        ind_args[SCAR_QW4_MOE_IND_GU].threadgroupsPerGrid[1]      = y_c;
        ind_args[SCAR_QW4_MOE_IND_GU].threadgroupsPerGrid[2]      = 1u;

        ind_args[SCAR_QW4_MOE_IND_ACT].threadgroupsPerGrid[0]     = max(gp.act_tgs, 1u);
        ind_args[SCAR_QW4_MOE_IND_ACT].threadgroupsPerGrid[1]     = y_a;
        ind_args[SCAR_QW4_MOE_IND_ACT].threadgroupsPerGrid[2]     = 1u;

        ind_args[SCAR_QW4_MOE_IND_PREP_DN].threadgroupsPerGrid[0] = max(gp.max_tiles_dn, 1u);
        ind_args[SCAR_QW4_MOE_IND_PREP_DN].threadgroupsPerGrid[1] = y_a;
        ind_args[SCAR_QW4_MOE_IND_PREP_DN].threadgroupsPerGrid[2] = 1u;

        ind_args[SCAR_QW4_MOE_IND_SCAR_DN].threadgroupsPerGrid[0] = max(gp.max_scar_dn, 1u);
        ind_args[SCAR_QW4_MOE_IND_SCAR_DN].threadgroupsPerGrid[1] = y_a;
        ind_args[SCAR_QW4_MOE_IND_SCAR_DN].threadgroupsPerGrid[2] = 1u;

        ind_args[SCAR_QW4_MOE_IND_DN].threadgroupsPerGrid[0]      = max(gp.row_tgs_dn, 1u);
        ind_args[SCAR_QW4_MOE_IND_DN].threadgroupsPerGrid[1]      = y_c;
        ind_args[SCAR_QW4_MOE_IND_DN].threadgroupsPerGrid[2]      = 1u;
    }
}

/* Kernel QW4-5a: DeltaNet Circular Depthwise Conv1d + C^1 Rational Gate (B == 1 & register-resident batched B <= SCAR_QW4_PREFILL_MAX_BATCH). */
kernel void k_qw4_deltanet_conv(
    constant ScarGpuDeltaNetStepParams& dp [[buffer(0)]],
    device const float*  qkv_in   [[buffer(1)]], /* [B * qkv_total] */
    device const ushort* conv_w   [[buffer(2)]], /* [qkv_total * conv_kernel] FP16 */
    device float*        conv_ring [[buffer(3)]], /* [conv_kernel * qkv_total] */
    device float*        qkv_out  [[buffer(4)]], /* [B * qkv_total] */
    uint gid [[thread_position_in_grid]]
) {
    uint qkv_total = 2u * dp.num_k_heads * dp.k_head_dim + dp.num_v_heads * dp.v_head_dim;
    if (gid >= qkv_total) return;
    uint ck = min(max(dp.conv_kernel, 1u), 16u);
    uint B  = max(dp.batch_size, 1u);
    ulong wbase = ulong(gid) * ulong(ck);

    if (B == 1u) {
        uint pos = dp.conv_pos % ck;
        conv_ring[ulong(pos) * ulong(qkv_total) + ulong(gid)] = msl_sanitize_f32(qkv_in[gid]);
        float acc_m = 0.0f;
        int   acc_e = 0;
        for (uint k = 0u; k < ck; ++k) {
            uint lag  = ck - 1u - k;
            uint slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
            uint wu = as_type<uint>(msl_qw4_f16_to_f32_finite(conv_w[wbase + ulong(k)]));
            uint xu = as_type<uint>(msl_sanitize_f32(conv_ring[ulong(slot) * ulong(qkv_total) + ulong(gid)]));
            msl_qw4_fma_2e_bits(wu, xu, acc_m, acc_e);
        }
        float acc = msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f);
        qkv_out[gid] = scar_core_c1_x_logistic_f32(acc);
        return;
    }

    if (ck == 4u) {
        float4 w4 = float4(
            msl_qw4_f16_to_f32_finite(conv_w[wbase + 0UL]),
            msl_qw4_f16_to_f32_finite(conv_w[wbase + 1UL]),
            msl_qw4_f16_to_f32_finite(conv_w[wbase + 2UL]),
            msl_qw4_f16_to_f32_finite(conv_w[wbase + 3UL])
        );
        bool w_fast = msl_qw4_f32x4_is_fast_normal(w4);
        uint pos0 = dp.conv_pos & 3u;
        float r0 = msl_sanitize_f32(conv_ring[ulong((pos0 + 1u) & 3u) * ulong(qkv_total) + ulong(gid)]);
        float r1 = msl_sanitize_f32(conv_ring[ulong((pos0 + 2u) & 3u) * ulong(qkv_total) + ulong(gid)]);
        float r2 = msl_sanitize_f32(conv_ring[ulong((pos0 + 3u) & 3u) * ulong(qkv_total) + ulong(gid)]);
        float r_prev0 = r0;
        for (uint b = 0u; b < B; ++b) {
            ulong b_off = ulong(b) * ulong(qkv_total) + ulong(gid);
            float r3 = msl_sanitize_f32(qkv_in[b_off]);
            float4 x4 = float4(r0, r1, r2, r3);
            float acc = 0.0f;
            if (w_fast && msl_qw4_f32x4_is_fast_normal(x4)) {
                acc = msl_sanitize_f32(dot(w4, x4));
            } else {
                float acc_m = 0.0f;
                int   acc_e = 0;
                msl_qw4_fma_2e_bits(as_type<uint>(w4.x), as_type<uint>(r0), acc_m, acc_e);
                msl_qw4_fma_2e_bits(as_type<uint>(w4.y), as_type<uint>(r1), acc_m, acc_e);
                msl_qw4_fma_2e_bits(as_type<uint>(w4.z), as_type<uint>(r2), acc_m, acc_e);
                msl_qw4_fma_2e_bits(as_type<uint>(w4.w), as_type<uint>(r3), acc_m, acc_e);
                acc = msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f);
            }
            qkv_out[b_off] = scar_core_c1_x_logistic_f32(acc);
            r_prev0 = r0;
            r0 = r1;
            r1 = r2;
            r2 = r3;
        }
        uint last_pos = (pos0 + B - 1u) & 3u;
        conv_ring[ulong((last_pos + 1u) & 3u) * ulong(qkv_total) + ulong(gid)] = r_prev0;
        conv_ring[ulong((last_pos + 2u) & 3u) * ulong(qkv_total) + ulong(gid)] = r0;
        conv_ring[ulong((last_pos + 3u) & 3u) * ulong(qkv_total) + ulong(gid)] = r1;
        conv_ring[ulong(last_pos)             * ulong(qkv_total) + ulong(gid)] = r2;
        return;
    }

    uint  wu_reg[16];
    float ring_reg[16];
    for (uint k = 0u; k < ck; ++k) {
        wu_reg[k]   = as_type<uint>(msl_qw4_f16_to_f32_finite(conv_w[wbase + ulong(k)]));
        ring_reg[k] = msl_sanitize_f32(conv_ring[ulong(k) * ulong(qkv_total) + ulong(gid)]);
    }
    uint pos = dp.conv_pos % ck;
    for (uint b = 0u; b < B; ++b) {
        ulong b_off = ulong(b) * ulong(qkv_total) + ulong(gid);
        ring_reg[pos] = msl_sanitize_f32(qkv_in[b_off]);
        float acc_m = 0.0f;
        int   acc_e = 0;
        for (uint k = 0u; k < ck; ++k) {
            uint lag  = ck - 1u - k;
            uint slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
            msl_qw4_fma_2e_bits(wu_reg[k], as_type<uint>(ring_reg[slot]), acc_m, acc_e);
        }
        float acc = msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f);
        qkv_out[b_off] = scar_core_c1_x_logistic_f32(acc);
        pos = (pos + 1u) % ck;
    }
    for (uint k = 0u; k < ck; ++k) {
        conv_ring[ulong(k) * ulong(qkv_total) + ulong(gid)] = ring_reg[k];
    }
}

/* Kernel QW4-5b: DeltaNet Strictly O(1) Matrix Recurrence + 2^E RMS Norm + C^1 Gate.
 * Grid = (num_v_heads, 1, 1), tg_size = 128 (<= 4 KiB SRAM, zero ad-hoc eps, zero exp!). */
kernel void k_qw4_deltanet_recur(
    constant ScarGpuDeltaNetStepParams& dp [[buffer(0)]],
    device const float* qkv_conv [[buffer(1)]],
    device const float* z_raw    [[buffer(2)]],
    device const float* a_raw    [[buffer(3)]],
    device const float* b_raw    [[buffer(4)]],
    device const float* a_log    [[buffer(5)]],
    device const float* dt_bias  [[buffer(6)]],
    device const float* norm_w   [[buffer(7)]],
    device float*       state_s  [[buffer(8)]], /* [num_v_heads * k_head_dim * v_head_dim] */
    device float*       out_y    [[buffer(9)]], /* [num_v_heads * v_head_dim] */
    uint vh      [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (vh >= dp.num_v_heads) return;
    uint kd = dp.k_head_dim;
    uint vd = dp.v_head_dim;
    uint group_v = max(dp.num_v_heads / max(dp.num_k_heads, 1u), 1u);
    uint kh = vh / group_v;
    uint q_dim = dp.num_k_heads * kd;

    threadgroup float s_S[4096];        /* 16 KiB SRAM tile for 1R+1W coalesced state update (all kd <= 256!) */
    threadgroup float s_tile_red[128];  /* 512 B partial reductions across <= 4 SIMDgroups x <= 32 cols */
    threadgroup float s_delta[32];      /* 128 B disjoint delta buffer (eliminates WAR hazard with s_tile_red[0*32+lane]!) */
    threadgroup float s_q[256];         /* 1 KiB */
    threadgroup float s_k[256];         /* 1 KiB */
    threadgroup float s_y[256];         /* 1 KiB */
    threadgroup float s_red[32];        /* 128 B */
    threadgroup uint  s_ured[32];       /* 128 B (total = 19.875 KiB <= 32 KiB) */

    for (uint i = tid; i < kd; i += tg_size) {
        s_q[i] = msl_sanitize_f32(qkv_conv[ulong(kh) * ulong(kd) + ulong(i)]);
        s_k[i] = msl_sanitize_f32(qkv_conv[ulong(q_dim) + ulong(kh) * ulong(kd) + ulong(i)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_qw4_unit_row_2e_generic<false, true>(s_q, kd, s_red, s_ured, tid, tg_size);
    msl_qw4_unit_row_2e_generic<false, true>(s_k, kd, s_red, s_ured, tid, tg_size);
    float q_scale = rsqrt(float(kd));
    for (uint i = tid; i < kd; i += tg_size) {
        s_q[i] = msl_sanitize_f32(s_q[i] * q_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float alpha = 0.0f, beta = 0.0f;
    msl_qw4_deltanet_gate_params(a_log[vh], dt_bias[vh], a_raw[vh], b_raw[vh], alpha, beta);

    device const float* v_head = qkv_conv + ulong(2u * q_dim) + ulong(vh) * ulong(vd);
    device float* S = state_s + ulong(vh) * ulong(kd) * ulong(vd);

    uint n_sg  = msl_num_simdgroups(tg_size);
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;

    if (kd <= 256u && n_sg <= 4u && tg_size >= 32u && (tg_size & 31u) == 0u) {
        uint j_tile_w = (kd <= 128u) ? 32u : 16u;
        for (uint j0 = 0u; j0 < vd; j0 += j_tile_w) {
            uint j_cnt = min(j_tile_w, vd - j0);
            float pred_p = 0.0f;
            if (lane < j_cnt) {
                uint j = j0 + lane;
                for (uint i = sg_id; i < kd; i += n_sg) {
                    float sv = msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)] * alpha);
                    s_S[i * j_tile_w + lane] = sv;
                    pred_p += sv * s_k[i];
                }
                s_tile_red[sg_id * 32u + lane] = pred_p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && lane < j_cnt) {
                float pred = 0.0f;
                for (uint s = 0u; s < n_sg; ++s) pred += s_tile_red[s * 32u + lane];
                float delta = (beta > 0.0f)
                    ? msl_sanitize_f32(beta * (msl_sanitize_f32(v_head[j0 + lane]) - msl_sanitize_f32(pred)))
                    : 0.0f;
                s_delta[lane] = delta;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float d_j = (lane < j_cnt) ? s_delta[lane] : 0.0f;
            float y_p = 0.0f;
            if (lane < j_cnt) {
                uint j = j0 + lane;
                for (uint i = sg_id; i < kd; i += n_sg) {
                    float sv = msl_sanitize_f32(s_S[i * j_tile_w + lane] + s_k[i] * d_j);
                    S[ulong(i) * ulong(vd) + ulong(j)] = sv;
                    y_p += sv * s_q[i];
                }
                s_tile_red[sg_id * 32u + lane] = y_p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && lane < j_cnt) {
                float yv = 0.0f;
                for (uint s = 0u; s < n_sg; ++s) yv += s_tile_red[s * 32u + lane];
                s_y[j0 + lane] = msl_sanitize_f32(yv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        /* Fallback (2R + 1W, no first DRAM write) for unusual tg_size > 128. */
        for (uint j = tid; j < vd; j += tg_size) {
            float pred = 0.0f;
            for (uint i = 0u; i < kd; ++i) {
                float sv = msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)] * alpha);
                pred += sv * s_k[i];
            }
            float delta = (beta > 0.0f)
                ? msl_sanitize_f32(beta * (msl_sanitize_f32(v_head[j]) - msl_sanitize_f32(pred)))
                : 0.0f;
            float yv = 0.0f;
            for (uint i = 0u; i < kd; ++i) {
                float sv = msl_sanitize_f32(msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)] * alpha) + s_k[i] * delta);
                S[ulong(i) * ulong(vd) + ulong(j)] = sv;
                yv += sv * s_q[i];
            }
            s_y[j] = msl_sanitize_f32(yv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dp.has_norm != 0u) {
        /* Qwen4MoeTextRMSNormGated uses direct weight w (add_one_w = false) */
        msl_qw4_rms_norm_2e_generic<false>(s_y, norm_w, true, false, vd, s_y, s_red, s_ured, tid, tg_size);
    }
    for (uint j = tid; j < vd; j += tg_size) {
        float yv = s_y[j];
        if (dp.has_z_gate != 0u) {
            /* Official output_gate_type = "sigmoid" -> pure C^1 logistic gate */
            float zv = msl_sanitize_f32(z_raw[ulong(vh) * ulong(vd) + ulong(j)]);
            yv *= scar_core_c1_logistic_f32(zv);
        }
        out_y[ulong(vh) * ulong(vd) + ulong(j)] = msl_sanitize_f32(yv);
    }
}

/* Wave 2G-1 DRY: Template register-resident DeltaNet recurrence (<4u> = 16-lane V_TILE=8 for kd<=128,
 * <5u> = 32-lane V_TILE=4 for 128<kd<=256; S stays 100% in registers with 0 TG barriers in b-loop). */
template <uint SubShift>
inline void msl_qw4_dn_recur_batch_reg(
    device const float* qkv_conv,
    threadgroup const float* s_alpha,
    threadgroup const float* s_beta,
    device float* S,
    device float* out_y,
    uint B, uint kd, uint vd, uint vh, uint kh,
    uint q_dim, uint v_total, uint qkv_total,
    uint vt, uint sg_id, uint lane
) {
    constexpr uint SubMask   = (1u << SubShift) - 1u;
    constexpr uint ColsPerSg = 32u >> SubShift;
    constexpr uint VTile     = 4u * ColsPerSg;
    uint sub_col  = (ColsPerSg > 1u) ? (lane >> SubShift) : 0u;
    uint sub_lane = lane & SubMask;
    uint j        = vt * VTile + sg_id * ColsPerSg + sub_col;
    float r_S[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = sub_lane + (r << SubShift);
        r_S[r] = (j < vd && i < kd) ? msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)]) : 0.0f;
    }
    for (uint b = 0u; b < B; ++b) {
        ulong b_qkv = ulong(b) * ulong(qkv_total);
        device const float* q_h = qkv_conv + b_qkv + ulong(kh) * ulong(kd);
        device const float* k_h = q_h + ulong(q_dim);
        float alpha_b = s_alpha[b];
        float beta_b  = s_beta[b];
        float v_j = (j < vd) ? msl_sanitize_f32(qkv_conv[b_qkv + ulong(2u * q_dim) + ulong(vh) * ulong(vd) + ulong(j)]) : 0.0f;

        float r_k[8];
        float pred_p = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = sub_lane + (r << SubShift);
            float kv = (i < kd) ? msl_sanitize_f32(k_h[i]) : 0.0f;
            r_k[r] = kv;
            float sv = msl_sanitize_f32(r_S[r] * alpha_b);
            r_S[r] = sv;
            pred_p += sv * kv;
        }
        if (SubShift >= 5u) pred_p += simd_shuffle_xor(pred_p, 16u);
        pred_p += simd_shuffle_xor(pred_p, 8u);
        pred_p += simd_shuffle_xor(pred_p, 4u);
        pred_p += simd_shuffle_xor(pred_p, 2u);
        pred_p += simd_shuffle_xor(pred_p, 1u);

        float delta = (beta_b > 0.0f) ? msl_sanitize_f32(beta_b * (v_j - msl_sanitize_f32(pred_p))) : 0.0f;
        float y_p = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = sub_lane + (r << SubShift);
            float qv = (i < kd) ? msl_sanitize_f32(q_h[i]) : 0.0f;
            float sv = msl_sanitize_f32(r_S[r] + r_k[r] * delta);
            r_S[r] = sv;
            y_p += sv * qv;
        }
        if (SubShift >= 5u) y_p += simd_shuffle_xor(y_p, 16u);
        y_p += simd_shuffle_xor(y_p, 8u);
        y_p += simd_shuffle_xor(y_p, 4u);
        y_p += simd_shuffle_xor(y_p, 2u);
        y_p += simd_shuffle_xor(y_p, 1u);
        if (sub_lane == 0u && j < vd) {
            out_y[ulong(b) * ulong(v_total) + ulong(vh) * ulong(vd) + ulong(j)] = msl_sanitize_f32(y_p);
        }
    }
    if (j < vd) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = sub_lane + (r << SubShift);
            if (i < kd) S[ulong(i) * ulong(vd) + ulong(j)] = r_S[r];
        }
    }
}

/* Kernel QW4-5c (Wave 2G-1): Register-Resident SIMD-16/32 Batched DeltaNet Recurrence (B <= 128 tokens, 1 KiB SRAM, 0 TG barriers in b-loop!).
 * Pre-condition: Q/K in qkv_conv are SatL2=true unit-normalized & Q scaled by rsqrt(kd) via SCAR_QW4_ELEM_MODE_DN_PREP_QK.
 * Post-condition: raw out_y[B * v_total] written; caller invokes SCAR_QW4_ELEM_MODE_RMS_2E (with optional z-gate) if has_norm||has_z_gate.
 * Grid = (num_v_heads, ceil(vd / V_TILE), 1), tg_size = 128 (V_TILE=8 for kd<=128, V_TILE=4 for 128<kd<=256, vd for fallback). */
kernel void k_qw4_deltanet_recur_batch(
    constant ScarGpuDeltaNetStepParams& dp [[buffer(0)]],
    device const float* qkv_conv [[buffer(1)]], /* [B * qkv_total] (pre-normalized Q/K) */
    device const float* z_raw    [[buffer(2)]], /* unused (post-norm+z-gate hoisted to k_qw4_elem_op) */
    device const float* a_raw    [[buffer(3)]], /* [B * num_v_heads] */
    device const float* b_raw    [[buffer(4)]], /* [B * num_v_heads] */
    device const float* a_log    [[buffer(5)]],
    device const float* dt_bias  [[buffer(6)]],
    device const float* norm_w   [[buffer(7)]], /* unused (hoisted) */
    device float*       state_s  [[buffer(8)]], /* [num_v_heads * k_head_dim * v_head_dim] */
    device float*       out_y    [[buffer(9)]], /* [B * v_total] */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    (void)z_raw;
    (void)norm_w;
    uint tg_size = tg_size2.x;
    uint vh = tg_pos.x;
    uint vt = tg_pos.y;
    if (vh >= dp.num_v_heads) return;
    uint B  = min(max(dp.batch_size, 1u), SCAR_QW4_PREFILL_MAX_BATCH);
    uint kd = dp.k_head_dim;
    uint vd = dp.v_head_dim;
    uint nv = dp.num_v_heads;
    uint group_v = max(nv / max(dp.num_k_heads, 1u), 1u);
    uint kh = vh / group_v;
    uint q_dim = dp.num_k_heads * kd;
    uint v_total = nv * vd;
    uint qkv_total = 2u * q_dim + v_total;

    threadgroup float s_alpha[SCAR_QW4_PREFILL_MAX_BATCH]; /* 512 B */
    threadgroup float s_beta[SCAR_QW4_PREFILL_MAX_BATCH];  /* 512 B (total = 1 KiB!) */

    float al = a_log[vh];
    float dt = dt_bias[vh];
    for (uint b = tid; b < B; b += tg_size) {
        float a_b = 0.0f, bt_b = 0.0f;
        msl_qw4_deltanet_gate_params(al, dt, a_raw[ulong(b) * ulong(nv) + ulong(vh)],
                                     b_raw[ulong(b) * ulong(nv) + ulong(vh)], a_b, bt_b);
        s_alpha[b] = a_b;
        s_beta[b]  = bt_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* S = state_s + ulong(vh) * ulong(kd) * ulong(vd);
    uint sg_id = tid >> 5u;
    uint lane  = tid & 31u;

    if (kd <= 128u && tg_size == 128u) {
        msl_qw4_dn_recur_batch_reg<4u>(qkv_conv, s_alpha, s_beta, S, out_y,
                                       B, kd, vd, vh, kh, q_dim, v_total, qkv_total, vt, sg_id, lane);
    } else if (kd <= 256u && tg_size == 128u) {
        msl_qw4_dn_recur_batch_reg<5u>(qkv_conv, s_alpha, s_beta, S, out_y,
                                       B, kd, vd, vh, kh, q_dim, v_total, qkv_total, vt, sg_id, lane);
    } else if (vt == 0u) {
        /* Law-3 uniform fallback for unusual kd > 256 or tg_size != 128 */
        for (uint b = 0u; b < B; ++b) {
            ulong b_qkv = ulong(b) * ulong(qkv_total);
            device const float* q_h = qkv_conv + b_qkv + ulong(kh) * ulong(kd);
            device const float* k_h = q_h + ulong(q_dim);
            device const float* v_head = qkv_conv + b_qkv + ulong(2u * q_dim) + ulong(vh) * ulong(vd);
            float alpha_b = s_alpha[b];
            float beta_b  = s_beta[b];
            for (uint j = tid; j < vd; j += tg_size) {
                float pred = 0.0f;
                for (uint i = 0u; i < kd; ++i) {
                    pred += msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)] * alpha_b) * msl_sanitize_f32(k_h[i]);
                }
                float delta = (beta_b > 0.0f)
                    ? msl_sanitize_f32(beta_b * (msl_sanitize_f32(v_head[j]) - msl_sanitize_f32(pred)))
                    : 0.0f;
                float yv = 0.0f;
                for (uint i = 0u; i < kd; ++i) {
                    float sv = msl_sanitize_f32(msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)] * alpha_b) + msl_sanitize_f32(k_h[i]) * delta);
                    S[ulong(i) * ulong(vd) + ulong(j)] = sv;
                    yv += sv * msl_sanitize_f32(q_h[i]);
                }
                out_y[ulong(b) * ulong(v_total) + ulong(vh) * ulong(vd) + ulong(j)] = msl_sanitize_f32(yv);
            }
        }
    }
}

/* Wave 2H-2 DRY: 0.0-ULP AGX-FTZ-immune normal pow2 fast-path scale for finite FP16 in [-30, 30]
 * (maps finite FP16 [2^-24, 65504] to strictly normal FP32 [2^-54, 2^46]; returns 0.0f outside [-30, 30] or when disabled). */
inline float msl_qw4_fp16_fast_scale_f32(bool enabled, int ex) {
    return (enabled && ex >= -30 && ex <= 30) ? msl_pow2_exact_f32(ex) : 0.0f;
}

/* Wave 2H-2 DRY: Unified FP32/2^E-FP16 Biorth element loader (hoisted exponent + 0.0-ULP normal pow2 fast path)
 * for Cholesky, Admission & Drain. Caller passes fast_scale = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex). */
inline float msl_qw4_biorth_load_f32(
    device const float*  buf_f,
    device const ushort* buf_h,
    uint  m,
    uint  c,
    uint  hd,
    bool  is_bfp16,
    int   ex,
    float fast_scale
) {
    ulong idx = ulong(m) * ulong(hd) + ulong(c);
    if (!is_bfp16) return msl_sanitize_f32(buf_f[idx]);
    float fm = msl_qw4_f16_to_f32_finite(buf_h[idx]);
    if (fm == 0.0f) return 0.0f;
    return (fast_scale != 0.0f) ? (fm * fast_scale) : msl_ldexp_2e_ftz_safe(fm, ex);
}

/* Wave 2H-1/2H-2 (Component 9): Parallel Cooperative Cholesky + TRSM Biorthogonal G^{-1} Rebuild in d_L_h
 * (slim zero-poles: computes G^{-1} and u_loo only; Law-7-guarded 48-bit DD Gram with exact 2^E fallback; supports FP32 & 2^E-FP16). */
inline void msl_qw4_biorth_parallel_chol_trsm(
    device const float*  bk_h,     /* [M, hd] FP32 (used when !is_bfp16) */
    device const ushort* bk_u16,   /* [M, hd] 2^E-FP16 (used when is_bfp16; exact 2B-stride slice!) */
    bool                 is_bfp16,
    device const uint*   bke_h,    /* [M] packed (k_exp, v_exp) when is_bfp16 */
    uint                 M,
    uint                 bmax,
    uint                 hd,
    device float*        d_L,      /* [bmax * bmax] per-(head,bucket) scratch */
    device float*        d_inv,    /* [bmax * bmax] persistent per-(head,bucket) G^{-1} */
    device float*        uloo_h,   /* [M] */
    threadgroup uint*    s_ured,
    threadgroup uint&    s_chol_ok,
    uint                 tid,
    uint                 tg_size
) {
    if (M == 0u || M > bmax || bmax > SCAR_QW4_MAX_BIORTH_SLOTS || hd == 0u) {
        if (tid == 0u) s_chol_ok = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    const ulong b_stride = ulong(bmax);
    const float lam = scar_core_qw4_biorth_ridge_f32(M, hd);

    uint local_bk_extreme = 0u;
    for (uint mi = 0u; mi < M; ++mi) {
        int   ex_m = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[mi]) : 0;
        float fs_m = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_m);
        for (uint ci = tid; ci < hd; ci += tg_size) {
            float kv = msl_qw4_biorth_load_f32(bk_h, bk_u16, mi, ci, hd, is_bfp16, ex_m, fs_m);
            if (scar_core_qw4_biorth_dd_is_normal_f32(kv) == 0) local_bk_extreme = 1u;
        }
    }
    uint bk_fast_dd = (msl_tg_reduce_max_uint(local_bk_extreme, s_ured, tid, tg_size) == 0u) ? 1u : 0u;

    for (uint idx = tid; idx < M * M; idx += tg_size) {
        uint i = idx / M;
        uint j = idx - i * M;
        float dot = 0.0f;
        if (j <= i) {
            int   ex_i = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[i]) : 0;
            int   ex_j = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[j]) : 0;
            float fs_i = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_i);
            float fs_j = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_j);
            if (bk_fast_dd != 0u) {
                float2 dd = float2(0.0f, 0.0f);
                for (uint c = 0u; c < hd; ++c) {
                    float ki_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, i, c, hd, is_bfp16, ex_i, fs_i);
                    float kj_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, j, c, hd, is_bfp16, ex_j, fs_j);
                    dd = msl_dd_add(dd, msl_two_prod(ki_c, kj_c));
                }
                if (i == j) dd = msl_dd_add(dd, float2(lam, 0.0f));
                dot = dd.x + dd.y;
            } else {
                float gm = 0.0f;
                int   ge = 0;
                for (uint c = 0u; c < hd; ++c) {
                    float ki_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, i, c, hd, is_bfp16, ex_i, fs_i);
                    float kj_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, j, c, hd, is_bfp16, ex_j, fs_j);
                    msl_qw4_fma_2e_bits(as_type<uint>(ki_c), as_type<uint>(kj_c), gm, ge);
                }
                if (i == j) {
                    msl_qw4_fma_2e_bits(as_type<uint>(lam), as_type<uint>(1.0f), gm, ge);
                }
                dot = (gm != 0.0f) ? msl_ldexp_2e_ftz_safe(gm, ge) : 0.0f;
            }
        }
        d_L[ulong(i) * b_stride + ulong(j)] = dot;
    }
    if (tid == 0u) s_chol_ok = 1u;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < M; ++k) {
        if (tid == 0u) {
            float diag = d_L[ulong(k) * b_stride + ulong(k)];
            if (!scar_core_isfinite_f32(diag) || !(diag > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) {
                s_chol_ok = 0u;
            } else {
                d_L[ulong(k) * b_stride + ulong(k)] = sqrt(diag);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (s_chol_ok == 0u) break;

        float inv_lkk = 1.0f / d_L[ulong(k) * b_stride + ulong(k)];
        uint local_bad = 0u;
        for (uint i = k + 1u + tid; i < M; i += tg_size) {
            float lv = d_L[ulong(i) * b_stride + ulong(k)] * inv_lkk;
            if (!scar_core_isfinite_f32(lv)) { local_bad = 1u; lv = 0.0f; }
            d_L[ulong(i) * b_stride + ulong(k)] = lv;
        }
        uint any_bad = msl_tg_reduce_max_uint(local_bad, s_ured, tid, tg_size);
        if (tid == 0u && any_bad != 0u) s_chol_ok = 0u;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (s_chol_ok == 0u) break;

        uint rem = M - k - 1u;
        uint total_rem = rem * rem;
        for (uint p = tid; p < total_rem; p += tg_size) {
            uint ii = p / rem;
            uint jj = p - ii * rem;
            if (jj <= ii) {
                uint i = k + 1u + ii;
                uint j = k + 1u + jj;
                d_L[ulong(i) * b_stride + ulong(j)] -=
                    d_L[ulong(i) * b_stride + ulong(k)] * d_L[ulong(j) * b_stride + ulong(k)];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (s_chol_ok != 0u) {
        uint local_bad = 0u;
        for (uint col = tid; col < M; col += tg_size) {
            for (uint i = 0u; i < col; ++i) {
                d_inv[ulong(i) * b_stride + ulong(col)] = 0.0f;
            }
            for (uint i = col; i < M; ++i) {
                float s = (i == col) ? 1.0f : 0.0f;
                for (uint k = col; k < i; ++k) {
                    s -= d_L[ulong(i) * b_stride + ulong(k)] * d_inv[ulong(k) * b_stride + ulong(col)];
                }
                float yv = s / d_L[ulong(i) * b_stride + ulong(i)];
                if (!scar_core_isfinite_f32(yv)) { local_bad = 1u; yv = 0.0f; }
                d_inv[ulong(i) * b_stride + ulong(col)] = yv;
            }
            for (int i = int(M) - 1; i >= 0; --i) {
                uint ui = uint(i);
                float s = d_inv[ulong(ui) * b_stride + ulong(col)];
                for (uint k = ui + 1u; k < M; ++k) {
                    s -= d_L[ulong(k) * b_stride + ulong(ui)] * d_inv[ulong(k) * b_stride + ulong(col)];
                }
                float iv = s / d_L[ulong(ui) * b_stride + ulong(ui)];
                int env_ok = (ui == col)
                    ? scar_core_qw4_biorth_woodbury_diag_ok_f32(iv, lam)
                    : scar_core_qw4_biorth_woodbury_offdiag_ok_f32(iv, lam);
                if (env_ok == 0) { local_bad = 1u; iv = 0.0f; }
                d_inv[ulong(ui) * b_stride + ulong(col)] = iv;
            }
        }
        uint any_bad = msl_tg_reduce_max_uint(local_bad, s_ured, tid, tg_size);
        if (tid == 0u && any_bad != 0u) s_chol_ok = 0u;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (s_chol_ok == 0u) {
        for (uint m = tid; m < M; m += tg_size) uloo_h[m] = 0.0f;
    } else {
        for (uint m = tid; m < M; m += tg_size) {
            uloo_h[m] = scar_core_qw4_loo_uniqueness_f32(d_inv[ulong(m) * b_stride + ulong(m)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

/* Wave B3/2H-1 (Component 9): Slim O(M^2) Schur-Woodbury incremental update of G^{-1} = (K K^T + lam I)^{-1}
 * and u_loo (zero dual poles bp_h, zero Steps D/F, 4x fewer FMAs, 7.25 KiB TG SRAM!). */
inline void msl_qw4_biorth_woodbury_update(
    device float*       uloo_h,   /* [M] */
    device float*       ginv_h,   /* [bmax * bmax] */
    threadgroup const float* s_ku,  /* [hd] new unit key */
    threadgroup const float* s_g,   /* [bc_old] precomputed <bk_h[m], s_ku> from admission */
    threadgroup float*  s_u,      /* [bmax] cached column G^{-1}[:, slot] */
    threadgroup float*  s_w,      /* [bmax] Schur vector w = G^{-1}_- g */
    threadgroup float*  s_red,    /* [32] */
    threadgroup uint*   s_ured,   /* [32] */
    threadgroup uint&   s_wb_ok,
    uint                slot,
    uint                bc_old,
    uint                M,
    uint                bmax,
    uint                hd,
    float               lam,
    uint                tid,
    uint                tg_size
) {
    if (tid == 0u) s_wb_ok = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (M == 0u || M > bmax || slot >= M || hd == 0u || hd > SCAR_QW4_MAX_HEAD_DIM) {
        if (tid == 0u) s_wb_ok = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    const ulong b_stride = ulong(bmax);

    if (M == 1u) {
        float2 kn2_l = float2(0.0f, 0.0f);
        for (uint c = tid; c < hd; c += tg_size) {
            float kv = s_ku[c];
            kn2_l = msl_dd_add(kn2_l, msl_two_prod(kv, kv));
        }
        float2 kn2_dd = msl_tg_reduce_sum_dd(kn2_l, s_red, tid, tg_size);
        float gamma = (kn2_dd.x + kn2_dd.y) + lam;
        if (!scar_core_isfinite_f32(gamma) || !(gamma > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) {
            if (tid == 0u) s_wb_ok = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        float beta = 1.0f / gamma;
        if (tid == 0u) {
            ginv_h[0] = beta;
            uloo_h[0] = scar_core_qw4_loo_uniqueness_f32(beta);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        return;
    }

    const bool is_replace = (slot < bc_old);

    if (is_replace) {
        for (uint i = tid; i < M; i += tg_size) {
            s_u[i] = ginv_h[ulong(i) * b_stride + ulong(slot)];
        }
    } else {
        for (uint i = tid; i < M; i += tg_size) s_u[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tau = 0.0f;
    if (is_replace) {
        float d_ss = s_u[slot];
        if (scar_core_qw4_biorth_woodbury_diag_ok_f32(d_ss, lam) == 0) {
            if (tid == 0u) s_wb_ok = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        tau = 1.0f / d_ss;
    }

    const uint m_old = is_replace ? M : bc_old;
    /* Wave 2J-1a: Step 3 already computed exact 48-bit DD z_full = G^{-1} g into s_w[0..bc_old-1] (0 B extra SRAM!).
     * For !is_replace (slot == bc_old): z_full[0..bc_old-1] == z_excl identically, and s_w[slot] is zeroed below.
     * For is_replace (slot < bc_old): since tau = 1 / u[slot], (z_i - u_i*g_s) - tau*(z_s - u_s*g_s)*u_i === z_i - (tau*z_s)*u_i! */
    float ts = is_replace ? (tau * s_w[slot]) : 0.0f;
    if (is_replace && !scar_core_isfinite_f32(ts)) {
        if (tid == 0u) s_wb_ok = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < M; i += tg_size) {
        s_w[i] = (i == slot) ? 0.0f : (s_w[i] - ts * s_u[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kn2_l = float2(0.0f, 0.0f);
    for (uint c = tid; c < hd; c += tg_size) {
        float kv = s_ku[c];
        kn2_l = msl_dd_add(kn2_l, msl_two_prod(kv, kv));
    }
    float2 gw_l = float2(0.0f, 0.0f);
    for (uint i = tid; i < m_old; i += tg_size) {
        if (i != slot) {
            gw_l = msl_dd_add(gw_l, msl_two_prod(s_g[i], s_w[i]));
        }
    }
    float2 kn2_dd = msl_tg_reduce_sum_dd(kn2_l, s_red, tid, tg_size);
    float2 gw_dd  = msl_tg_reduce_sum_dd(gw_l,  s_red, tid, tg_size);
    float gamma = (kn2_dd.x + kn2_dd.y) + lam;
    float alpha = gamma - (gw_dd.x + gw_dd.y);
    if (scar_core_qw4_biorth_woodbury_alpha_ok_f32(alpha, lam, gamma) == 0) {
        if (tid == 0u) s_wb_ok = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    float beta = 1.0f / alpha;

    uint local_bad = 0u;
    uint mm = M * M;
    for (uint idx = tid; idx < mm; idx += tg_size) {
        uint i = idx / M;
        uint j = idx - i * M;
        float nv = 0.0f;
        if (i == slot && j == slot) {
            nv = beta;
        } else if (i == slot) {
            nv = -beta * s_w[j];
        } else if (j == slot) {
            nv = -beta * s_w[i];
        } else {
            float wi_wj = s_w[i] * s_w[j];
            float b_ww  = beta * wi_wj;
            if (!scar_core_isfinite_f32(wi_wj) || !scar_core_isfinite_f32(b_ww)) local_bad = 1u;
            float2 dlt = msl_two_prod(beta, wi_wj);
            float raw_dlt = b_ww;
            if (is_replace) {
                float ui_uj = s_u[i] * s_u[j];
                float t_uu  = tau * ui_uj;
                raw_dlt = b_ww - t_uu;
                if (!scar_core_isfinite_f32(ui_uj) || !scar_core_isfinite_f32(t_uu) ||
                    !scar_core_isfinite_f32(raw_dlt)) {
                    local_bad = 1u;
                }
                dlt = msl_dd_add(dlt, msl_two_prod(-tau, ui_uj));
            }
            float dlt_s = dlt.x + dlt.y;
            if (!scar_core_isfinite_f32(dlt_s)) local_bad = 1u;
            nv = ginv_h[ulong(i) * b_stride + ulong(j)] + dlt_s;
        }
        if (i == j) {
            if (scar_core_qw4_biorth_woodbury_diag_ok_f32(nv, lam) == 0) local_bad = 1u;
        } else {
            if (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(nv, lam) == 0) local_bad = 1u;
        }
        ginv_h[ulong(i) * b_stride + ulong(j)] = nv;
    }
    uint any_bad = msl_tg_reduce_max_uint(local_bad, s_ured, tid, tg_size);
    if (tid == 0u && any_bad != 0u) s_wb_ok = 0u;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (s_wb_ok == 0u) return;

    for (uint m = tid; m < M; m += tg_size) {
        uloo_h[m] = scar_core_qw4_loo_uniqueness_f32(ginv_h[ulong(m) * b_stride + ulong(m)]);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

/* Wave 2G-1 DRY: Shared Law-7/8 W_fast row dot product (float4 fast-normal + exact 2^E fallback). */
template <typename BPtr>
inline void msl_qw4_wfast_dot_2e(
    device const float* w_row,
    BPtr                x_vec,
    uint                sub_d,
    thread float&       out_dm,
    thread int&         out_de,
    thread bool&        out_fast_ok,
    thread float&       out_fast_f
) {
    out_dm      = 0.0f;
    out_de      = 0;
    out_fast_ok = false;
    out_fast_f  = 0.0f;
    if ((sub_d & 3u) == 0u &&
        (ulong(w_row) & 15UL) == 0UL &&
        (ulong(x_vec) & 15UL) == 0UL) {
        device const float4* w4p = reinterpret_cast<device const float4*>(w_row);
        uint n4 = sub_d >> 2u;
        float acc_f = 0.0f;
        bool ok4 = true;
        for (uint j4 = 0u; j4 < n4; ++j4) {
            float4 wv = w4p[j4];
            float4 xv = float4(x_vec[j4 * 4u + 0u], x_vec[j4 * 4u + 1u], x_vec[j4 * 4u + 2u], x_vec[j4 * 4u + 3u]);
            if (!msl_qw4_f32x4_is_fast_normal(wv) || !msl_qw4_f32x4_is_fast_normal(xv)) {
                ok4 = false;
                break;
            }
            acc_f += dot(wv, xv);
        }
        if (ok4 && scar_core_isfinite_f32(acc_f)) {
            out_fast_ok = true;
            out_fast_f  = acc_f;
            if (acc_f != 0.0f) out_dm = msl_frexp_ieee_bits(as_type<uint>(acc_f), out_de);
            return;
        }
    }
    for (uint j = 0u; j < sub_d; ++j) {
        msl_qw4_fma_2e_bits(as_type<uint>(msl_sanitize_f32(w_row[ulong(j)])),
                            as_type<uint>(x_vec[j]), out_dm, out_de);
    }
}

/* Wave 2M-1 DRY: Single-source exact 2^E cooperative MasterCtrlRing bounding-ball sealer (Law-3 uniform,
 * AGX-FTZ-immune). Shared by single-token 3b and chunk-end 3b in k_qw4_scache_mh_update. */
inline void msl_qw4_seal_hier_block(
    uint w_blk,
    uint n_hblk,
    uint n_kv,
    uint hd,
    uint kv_dim,
    uint rl,
    uint rot_dim,
    bool is_fp16,
    uint kvexp_off,
    device const float* ring_k,
    device const uint*  ring_attn_q15,
    device float*       hier_balls,
    threadgroup float*  s_red,
    threadgroup uint*   s_ured,
    uint tid,
    uint tg_size
) {
    uint s_lo     = w_blk << SCAR_QW4_HIER_BLOCK_SHIFT;
    uint h_stride = scar_core_qw4_hier_ball_stride(hd);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
        device float* ball = hier_balls + (ulong(hkv) * ulong(n_hblk) + ulong(w_blk)) * ulong(h_stride);
        device float* cb   = ball + SCAR_QW4_HIER_BALL_META_FLOATS;
        uint bad_l = 0u;
        if (is_fp16) {
            for (uint j = tid; j < SCAR_QW4_HIER_BLOCK_SIZE; j += tg_size) {
                uint pk = ring_attn_q15[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(s_lo + j)];
                int ke  = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
                if (ke < -SCAR_QW4_HIER_FP16_EXP_LIMIT || ke > SCAR_QW4_HIER_FP16_EXP_LIMIT) bad_l = 1u;
            }
        }
        uint any_bad = msl_tg_reduce_max_uint(bad_l, s_ured, tid, tg_size);
        if (any_bad != 0u) continue;

        uint c_amax_l = 0u;
        for (uint c = tid; c < hd; c += tg_size) {
            float acc = 0.0f;
            for (uint j = 0u; j < SCAR_QW4_HIER_BLOCK_SIZE; ++j) {
                uint gs = s_lo + j;
                float kv = msl_qw4_ring_load_f32(ring_k, ulong(gs) * ulong(kv_dim),
                                                 hkv * hd + c, hd, rl, gs, is_fp16, false, ring_attn_q15, kvexp_off);
                if (!scar_core_isfinite_f32(kv)) bad_l = 1u;
                if (!is_fp16) {
                    uint ku = as_type<uint>(kv) & 0x7FFFFFFFu;
                    if (ku != 0u && ku < SCAR_QW4_HIER_MIN_NORM_BITS_U32) bad_l = 1u;
                }
                if (scar_core_abs_f32(kv) >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                acc += SCAR_QW4_HIER_INV_BLOCK_F32 * kv;
            }
            if (!scar_core_isfinite_f32(acc) || scar_core_abs_f32(acc) >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
            cb[c] = acc;
            uint au = as_type<uint>(acc) & 0x7FFFFFFFu;
            if (au > c_amax_l) c_amax_l = au;
        }
        any_bad = msl_tg_reduce_max_uint(bad_l, s_ured, tid, tg_size);
        uint c_amax_u = msl_tg_reduce_max_uint(c_amax_l, s_ured, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (any_bad != 0u) continue;

        float c_norm = 0.0f;
        if (c_amax_u > 0u) {
            int ec = 0;
            (void)msl_frexp_ieee_bits(c_amax_u, ec);
            float cn2_l = 0.0f;
            for (uint c = tid; c < hd; c += tg_size) {
                float v = msl_ldexp_2e_ftz_safe(cb[c], -ec);
                cn2_l += v * v;
            }
            float cn2 = msl_tg_reduce_sum(cn2_l, s_red, tid, tg_size);
            if (cn2 > 0.0f) {
                if (ec >= 126) bad_l = 1u;
                else c_norm = msl_ldexp_2e_ftz_safe(sqrt(cn2), ec);
            }
        }
        if (!scar_core_isfinite_f32(c_norm) || c_norm >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;

        float r_rot_l  = 0.0f;
        float r_nope_l = 0.0f;
        for (uint j = tid; j < SCAR_QW4_HIER_BLOCK_SIZE; j += tg_size) {
            uint gs = s_lo + j;
            ulong row_b = ulong(gs) * ulong(kv_dim);
            uint am_rot = 0u, am_nope = 0u;
            for (uint c = 0u; c < hd; ++c) {
                float kv = msl_qw4_ring_load_f32(ring_k, row_b, hkv * hd + c, hd, rl, gs, is_fp16, false, ring_attn_q15, kvexp_off);
                float hd_diff = 0.5f * kv - 0.5f * cb[c];
                uint du = as_type<uint>(hd_diff) & 0x7FFFFFFFu;
                if (c < rot_dim) { if (du > am_rot)  am_rot  = du; }
                else             { if (du > am_nope) am_nope = du; }
            }
            if (am_rot > 0u) {
                int er = 0;
                (void)msl_frexp_ieee_bits(am_rot, er);
                if (er >= 125) {
                    bad_l = 1u;
                } else {
                    float s2 = 0.0f;
                    for (uint c = 0u; c < rot_dim; ++c) {
                        float kv = msl_qw4_ring_load_f32(ring_k, row_b, hkv * hd + c, hd, rl, gs, is_fp16, false, ring_attn_q15, kvexp_off);
                        float v = msl_ldexp_2e_ftz_safe(0.5f * kv - 0.5f * cb[c], -er);
                        s2 += v * v;
                    }
                    float rn = (s2 > 0.0f) ? msl_ldexp_2e_ftz_safe(sqrt(s2), er + 1) : 0.0f;
                    if (!scar_core_isfinite_f32(rn) || rn >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                    else if (rn > r_rot_l) r_rot_l = rn;
                }
            }
            if (am_nope > 0u) {
                int en = 0;
                (void)msl_frexp_ieee_bits(am_nope, en);
                if (en >= 125) {
                    bad_l = 1u;
                } else {
                    float s2 = 0.0f;
                    for (uint c = rot_dim; c < hd; ++c) {
                        float kv = msl_qw4_ring_load_f32(ring_k, row_b, hkv * hd + c, hd, rl, gs, is_fp16, false, ring_attn_q15, kvexp_off);
                        float v = msl_ldexp_2e_ftz_safe(0.5f * kv - 0.5f * cb[c], -en);
                        s2 += v * v;
                    }
                    float rn = (s2 > 0.0f) ? msl_ldexp_2e_ftz_safe(sqrt(s2), en + 1) : 0.0f;
                    if (!scar_core_isfinite_f32(rn) || rn >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                    else if (rn > r_nope_l) r_nope_l = rn;
                }
            }
        }
        any_bad = msl_tg_reduce_max_uint(bad_l, s_ured, tid, tg_size);
        float r_rot  = msl_tg_reduce_max(r_rot_l,  s_red, tid, tg_size);
        float r_nope = msl_tg_reduce_max(r_nope_l, s_red, tid, tg_size);
        if (any_bad == 0u && scar_core_isfinite_f32(r_rot) && scar_core_isfinite_f32(r_nope) &&
            r_rot < SCAR_CS_SAT_CEIL_F32 && r_nope < SCAR_CS_SAT_CEIL_F32) {
            if (tid == 0u) {
                ball[SCAR_QW4_HIER_BALL_R_ROT_OFF]  = r_rot;
                ball[SCAR_QW4_HIER_BALL_R_NOPE_OFF] = r_nope;
                ball[SCAR_QW4_HIER_BALL_CNORM_OFF]  = c_norm;
                ball[SCAR_QW4_HIER_BALL_VALID_OFF]  = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* Kernel QW4-6a: Wave L1/B3/2G-1/2H-2/2I-1/2M-2 Transplanted Sovereign Native GQA SCache MH State Prep & Ring/W_fast Update
 * (Supports both single-token mode and chunked T_chunk<=64 mode via SCAR_QW4_SC_CTRL_CHUNK_BIT:
 *  per-head 2^E Q/K norms + Disjoint Pinned Sinks + W_fast + Eviction Stash for Multi-TG 6b + Ring + gated qu_D).
 * Grid = (1, 1, 1), tg_size = 256 (~5 KiB SRAM; paired with Grid=(n_kv,1 or kb,1) k_qw4_scache_mh_biorth_update). */
kernel void k_qw4_scache_mh_update(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device float*       q_raw           [[buffer(1)]],  /* [q_in_dim * (1 + has_q_gate)] (single-token) */
    device float*       k_raw           [[buffer(2)]],  /* [t_cnt * kv_in_dim] */
    device const float* v_raw           [[buffer(3)]],  /* [t_cnt * kv_in_dim] */
    device const float* q_norm_w        [[buffer(4)]],  /* optional [head_dim] */
    device const float* k_norm_w        [[buffer(5)]],  /* optional [head_dim] */
    device float*       w_fast          [[buffer(6)]],  /* [h_kv_sub * sub_d * sub_d] */
    device float*       ring_k          [[buffer(7)]],  /* [ring_len * kv_in_dim] */
    device float*       ring_v          [[buffer(8)]],  /* [ring_len * kv_in_dim] */
    device uint*        ring_attn_q15   [[buffer(9)]],  /* [n_kv * ring_len + aux] */
    device float*       d_work_sc       [[buffer(10)]], /* [D + 3*kv_in_dim + 2*n_kv + n_kv*kb*b_sub^2 + chunk_stash] */
    device uint*        d_sc_meta       [[buffer(11)]], /* [8 + 4*n_kv*kb + ...] */
    device float*       sink_k          [[buffer(12)]], /* [max(sink_len,1) * kv_in_dim] */
    device float*       sink_v          [[buffer(13)]], /* [max(sink_len,1) * kv_in_dim] */
    device float*       hier_balls      [[buffer(14)]], /* Stage 2D-4 [n_kv * n_hblk * (hd + 4)] (or dummy) */
    device uint*        d_sc_dirty_log  [[buffer(15)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
    device uint*        d_intra_q15     [[buffer(16)]], /* Wave 2M-2 dedicated [n_kv * SCAR_QW4_SC_PRE_BLK] intra-chunk Q15 (or dummy) */
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint D        = sp.d_model;
    uint o_in     = sp.q_in_dim;
    uint kv_dim   = sp.kv_in_dim;
    uint hd       = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_q      = max(sp.n_q_heads, 1u);
    uint n_kv     = max(sp.n_kv_heads, 1u);
    uint gqa_rep  = max(n_q / n_kv, 1u);
    uint sub_d    = max(sp.sub_d, 1u);
    uint h_kv_sub = max(sp.h_kv_sub, 1u);
    bool chunk_en  = (scar_core_qw4_sc_pre_ctrl_chunk(sp.bank_ctrl_flags) != 0);
    bool drain_iq15 = chunk_en && (scar_core_qw4_bank_ctrl_q15_only_sb0(sp.bank_ctrl_flags) == 0);
    uint t_cnt     = chunk_en ? min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK) : 1u;

    device float* qu_D          = d_work_sc + 0UL;
    device float* k_phase0      = qu_D      + ulong(D);
    device float* ku_kv         = k_phase0  + ulong(kv_dim); /* reused to stash verbatim k_old_rot after W_fast */
    device float* pred          = ku_kv        + ulong(kv_dim); /* reused to stash sanitized v_old after W_fast */
    device float* s_attn_stash  = pred         + ulong(kv_dim); /* [n_kv] precomputed finite s_attn for Kernel 6b */
    device float* surp_stash    = s_attn_stash + ulong(n_kv);   /* [n_kv] per-KV-head WY surprise surp_h for Kernel 6b */

    threadgroup float s_ku[SCAR_QW4_MAX_HEAD_DIM];
    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    threadgroup ulong s_el_attn[32];
    threadgroup uint  s_el_birth[32];
    threadgroup uint  s_el_slot[32];
    threadgroup uint  s_vslot;

    /* Unconditionally clear transient Biorth eviction handoff flag before any branch */
    if (tid == 0u) d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = 0u;

    /* Optional per-head zero-centered 2^E RMS norm on single-token q_raw / k_raw (1 + w) */
    if (!chunk_en && sp.q_norm_dim > 0u) {
        for (uint g = 0u; g < n_q; ++g) {
            msl_qw4_rms_norm_2e_generic<true>(q_raw + ulong(g) * ulong(hd), q_norm_w, true, true,
                                              hd, q_raw + ulong(g) * ulong(hd), s_red, s_ured, tid, tg_size);
        }
    }
    if (!chunk_en && sp.k_norm_dim > 0u) {
        for (uint g = 0u; g < n_kv; ++g) {
            msl_qw4_rms_norm_2e_generic<true>(k_raw + ulong(g) * ulong(hd), k_norm_w, true, true,
                                              hd, k_raw + ulong(g) * ulong(hd), s_red, s_ured, tid, tg_size);
        }
    }

    uint rl        = min(max(sp.ring_len, 1u), (uint)SCAR_QW4_MAX_RING_LEN);
    uint sink_len  = min(sp.sink_len, min((uint)SCAR_QW4_MAX_SINK_LEN, rl));
    uint rot_dim   = scar_core_qw4_so2_eff_dim(sp.so2_phase_dim, hd);
    float so2_base = sp.so2_base_freq;
    uint nb        = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint kb        = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint b_tot_cfg = (sp.biorth_slots > 0u) ? min(sp.biorth_slots, (uint)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS) : 0u;
    uint b_sub     = (b_tot_cfg > 0u) ? min(max(b_tot_cfg / kb, 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS) : 0u;
    uint wb_req    = (nb >= 2u) ? scar_core_qw4_bank_cfg_write_bank(sp.bank_cfg) : 0u;
    if (wb_req >= nb) wb_req = 0u;
    bool is_fp16   = (scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags) != 0);
    bool has_tag   = (scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags) != 0);
    bool is_el     = (scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags) != 0);
    int  has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el ? 1 : 0);
    uint birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint tag_off   = scar_core_qw4_ring_aux_tag_off(n_kv, rl, has_birth);
    uint kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag ? 1 : 0);

    ulong chunk_base = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv, kb, b_sub)) : 0UL;
    ulong rec_stride = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv)) : 0UL;

    /* Wave 2J-1a/2J-1b: Hoist full per-subblock W_fast decay spectrum alpha_b(b, h_kv_sub) once before sb loop (128 caps = 512 B, total ~5.25 KiB <= 8 KiB). */
    constexpr uint ALPHA_CACHE_CAP = 128u;
    threadgroup float s_alpha_b[ALPHA_CACHE_CAP];
    uint n_alpha_cache = min(h_kv_sub, ALPHA_CACHE_CAP);
    for (uint b = tid; b < n_alpha_cache; b += tg_size) {
        s_alpha_b[b] = scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_biorth_evict = 0u;
    uint last_evict_step  = 0u;
    uint last_wb          = wb_req;
    float last_surp       = 0.0f;
    uint evicted          = d_sc_meta[4];
    uint sink_cnt         = min(d_sc_meta[2], sink_len);
    static_assert(SCAR_QW4_HIER_MAX_BLOCKS <= 64u, "dirty_hblk_mask requires SCAR_QW4_HIER_MAX_BLOCKS <= 64");
    ulong dirty_hblk_mask = 0UL;

    for (uint sb = 0u; sb < t_cnt; ++sb) {
        uint cur_step = sp.step_idx + sb;
        device float*       k_sb = k_raw + ulong(sb) * ulong(kv_dim);
        device const float* v_sb = v_raw + ulong(sb) * ulong(kv_dim);

        uint wb      = wb_req;
        uint b_off   = 0u;
        uint b_cap   = rl;
        uint b_pol   = SCAR_QW4_BANK_PROMOTE | (is_el ? SCAR_QW4_BANK_ELASTIC : 0u);
        uint rpos    = d_sc_meta[0];
        uint rval    = d_sc_meta[1];
        uint b_wc    = 0u;
        uint bst_off = 0u;
        if (nb >= 2u) {
            uint bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, wb);
            bst_off      = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, wb);
            b_off        = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
            b_cap        = max(d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF], 1u);
            b_pol        = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
            rpos         = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
            rval         = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
            b_wc         = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF];
            if ((b_pol & SCAR_QW4_BANK_FREEZE_ONCE) != 0u && rval >= b_cap) {
                wb      = 0u;
                bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, 0u);
                bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, 0u);
                b_off   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
                b_cap   = max(d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF], 1u);
                b_pol   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
                rpos    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
                rval    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
                b_wc    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF];
            }
        }
        if (rpos >= b_cap) rpos = rpos % b_cap;
        if (rval > b_cap)  rval = b_cap;
        last_wb = wb;

        /* 2. Disjoint 3-Tier Eviction BEFORE overwriting slot gslot (0.0-ULP bit-identity while rval < b_cap) */
        bool evicting_now  = (rval >= b_cap);
        bool elastic_evict = (scar_core_qw4_bank_should_elastic_evict(
            evicting_now ? 1 : 0, wb, b_pol, sink_cnt, sink_len) != 0);
        uint vslot = rpos;
        if (elastic_evict) {
            uint tail_len = scar_core_qw4_elastic_tail_len(b_cap);
            uint tail_birth_floor = 0u;
            if (nb <= 1u) {
                tail_birth_floor = cur_step - tail_len;
            } else {
                uint lo = 0u, hi = cur_step;
                while (lo < hi) {
                    uint mid = lo + ((hi - lo) >> 1) + 1u;
                    uint lcnt = 0u;
                    for (uint s = tid; s < b_cap; s += tg_size) {
                        if (ring_attn_q15[ulong(birth_off) + ulong(b_off + s)] >= mid) lcnt++;
                    }
                    uint cnt = msl_tg_reduce_sum_uint(lcnt, s_ured, tid, tg_size);
                    if (cnt >= tail_len) lo = mid;
                    else hi = mid - 1u;
                }
                tail_birth_floor = lo;
            }
            uint  l_best_s     = rpos;
            ulong l_best_attn  = ~0UL;
            uint  l_best_birth = 0xFFFFFFFFu;
            for (uint s = tid; s < b_cap; s += tg_size) {
                uint rb = ring_attn_q15[ulong(birth_off) + ulong(b_off + s)];
                if (rb >= tail_birth_floor) continue;
                ulong asum = 0UL;
                for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                    asum += ulong(ring_attn_q15[ulong(hkv) * ulong(rl) + ulong(b_off + s)]);
                }
                if (asum < l_best_attn ||
                    (asum == l_best_attn && (rb < l_best_birth || (rb == l_best_birth && s < l_best_s)))) {
                    l_best_attn  = asum;
                    l_best_birth = rb;
                    l_best_s     = s;
                }
            }
            uint el_n_sg = (tg_size + 31u) >> 5u;
            uint el_sg   = tid >> 5u;
            uint el_lane = tid & 31u;
            if (el_sg < el_n_sg) {
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    uint  alo_o = simd_shuffle_down(uint(l_best_attn & 0xFFFFFFFFUL), off);
                    uint  ahi_o = simd_shuffle_down(uint(l_best_attn >> 32u), off);
                    ulong a_o   = (ulong(ahi_o) << 32u) | ulong(alo_o);
                    uint  b_o   = simd_shuffle_down(l_best_birth, off);
                    uint  s_o   = simd_shuffle_down(l_best_s, off);
                    if (el_lane + off < 32u && (tid + off) < tg_size && a_o != ~0UL &&
                        (a_o < l_best_attn ||
                         (a_o == l_best_attn && (b_o < l_best_birth || (b_o == l_best_birth && s_o < l_best_s))))) {
                        l_best_attn  = a_o;
                        l_best_birth = b_o;
                        l_best_s     = s_o;
                    }
                }
                if (el_lane == 0u && el_sg < 32u) {
                    s_el_attn[el_sg]  = l_best_attn;
                    s_el_birth[el_sg] = l_best_birth;
                    s_el_slot[el_sg]  = l_best_s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint  best_s     = rpos;
                ulong best_attn  = ~0UL;
                uint  best_birth = 0xFFFFFFFFu;
                uint  n_red      = min(el_n_sg, 32u);
                for (uint t = 0u; t < n_red; ++t) {
                    ulong a_t = s_el_attn[t];
                    uint  b_t = s_el_birth[t];
                    uint  s_t = s_el_slot[t];
                    if (a_t == ~0UL) continue;
                    if (a_t < best_attn ||
                        (a_t == best_attn && (b_t < best_birth || (b_t == best_birth && s_t < best_s)))) {
                        best_attn  = a_t;
                        best_birth = b_t;
                        best_s     = s_t;
                    }
                }
                s_vslot = (best_attn == ~0UL) ? rpos : best_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            vslot = s_vslot;
        }
        uint gslot = b_off + vslot;
        float surp = 0.0f;
        bool did_promote = false;

        if (evicting_now) {
            ulong ev_row = ulong(gslot) * ulong(kv_dim);

            if (wb == 0u && sink_cnt < sink_len) {
                ulong s_row = ulong(sink_cnt) * ulong(kv_dim);
                for (uint c = tid; c < kv_dim; c += tg_size) {
                    sink_k[s_row + ulong(c)] = msl_qw4_ring_load_f32(ring_k, ev_row, c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                    sink_v[s_row + ulong(c)] = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true,  ring_attn_q15, kvexp_off);
                }
                sink_cnt += 1u;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            } else if ((b_pol & SCAR_QW4_BANK_PROMOTE) != 0u) {
                uint evict_step = (has_birth != 0)
                    ? ring_attn_q15[ulong(birth_off) + ulong(gslot)]
                    : ((cur_step >= rl) ? (cur_step - rl) : 0u);
                for (uint c = tid; c < kv_dim; c += tg_size) {
                    k_phase0[c] = msl_qw4_ring_load_f32(ring_k, ev_row, c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (rot_dim >= 2u) {
                    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                        msl_qw4_so2_rotate_head_generic(k_phase0 + ulong(hkv) * ulong(hd), rot_dim, evict_step, 1, so2_base, tid, tg_size);
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }

                for (uint c = tid; c < kv_dim; c += tg_size) {
                    ku_kv[c] = k_phase0[c];
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (tg_size >= 32u && (tg_size & 31u) == 0u) {
                    uint sg_id = tid >> 5u;
                    uint lane  = tid & 31u;
                    uint n_sg  = tg_size >> 5u;
                    for (uint b = sg_id; b < h_kv_sub; b += n_sg) {
                        msl_qw4_simd32_unit_row_2e(ku_kv + ulong(b) * ulong(sub_d), sub_d, lane);
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                } else {
                    for (uint b = 0u; b < h_kv_sub; ++b) {
                        (void)msl_qw4_unit_row_2e_generic<true>(ku_kv + ulong(b) * ulong(sub_d), sub_d, s_red, s_ured, tid, tg_size);
                    }
                }

                uint local_amax_u = 0u;
                for (uint c = tid; c < kv_dim; c += tg_size) {
                    uint b = c / sub_d;
                    uint i = c - b * sub_d;
                    float alpha_b = (b < n_alpha_cache) ? s_alpha_b[b] : scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
                    ulong w_off = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
                    ulong k_off = ulong(b) * ulong(sub_d);
                    float dm = 0.0f, dummy_f = 0.0f;
                    int   de = 0;
                    bool  fast_ok = false;
                    msl_qw4_wfast_dot_2e(w_fast + w_off, ku_kv + k_off, sub_d, dm, de, fast_ok, dummy_f);
                    float p_c = 0.0f;
                    if (dm != 0.0f) {
                        int ae = 0;
                        float am = msl_frexp_ieee_bits(as_type<uint>(alpha_b), ae);
                        p_c = msl_ldexp_2e_ftz_safe(dm * am, de + ae);
                    }
                    pred[c] = p_c;
                    float vo_c = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                    uint vu = as_type<uint>(vo_c) & 0x7FFFFFFFu;
                    uint pu = as_type<uint>(p_c) & 0x7FFFFFFFu;
                    if (vu > local_amax_u) local_amax_u = vu;
                    if (pu > local_amax_u) local_amax_u = pu;
                }
                uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                if (amax_u > 0u) {
                    int e_sc = 0;
                    (void)msl_frexp_ieee_bits(amax_u, e_sc);
                    float err2_tot = 0.0f, vn2_tot = 0.0f;
                    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                        uint h_lo = hkv * hd;
                        uint h_hi = min(h_lo + hd, kv_dim);
                        uint local_ah = 0u;
                        for (uint c = h_lo + tid; c < h_hi; c += tg_size) {
                            float vo_c = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                            uint vu = as_type<uint>(vo_c) & 0x7FFFFFFFu;
                            uint pu = as_type<uint>(msl_sanitize_f32(pred[c])) & 0x7FFFFFFFu;
                            if (vu > local_ah) local_ah = vu;
                            if (pu > local_ah) local_ah = pu;
                        }
                        uint amax_h = msl_tg_reduce_max_uint(local_ah, s_ured, tid, tg_size);
                        if (amax_h > 0u) {
                            int e_h = 0;
                            (void)msl_frexp_ieee_bits(amax_h, e_h);
                            float err2_hl = 0.0f, vn2_hl = 0.0f;
                            for (uint c = h_lo + tid; c < h_hi; c += tg_size) {
                                float vo_c = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                                float vs = msl_ldexp_2e_ftz_safe(vo_c, -e_h);
                                float ps = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(pred[c]), -e_h);
                                float ev_s = vs - ps;
                                err2_hl += ev_s * ev_s;
                                vn2_hl  += vs * vs;
                            }
                            float err2_h  = msl_tg_reduce_sum(err2_hl, s_red, tid, tg_size);
                            float vn2_h   = msl_tg_reduce_sum(vn2_hl,  s_red, tid, tg_size);
                            float one_h   = msl_ldexp_2e_ftz_safe(1.0f, -e_h);
                            float denom_h = sqrt(vn2_h) + one_h;
                            float sh      = 0.0f;
                            if (scar_core_isfinite_f32(denom_h) && denom_h > 0.0f) {
                                sh = scar_core_clamp_unit_f32(sqrt(err2_h) / denom_h);
                            } else if (err2_h > 0.0f) {
                                sh = 1.0f;
                            }
                            if (tid == 0u) surp_stash[hkv] = sh;
                            int d2e = 2 * (e_h - e_sc);
                            err2_tot += msl_ldexp_2e_ftz_safe(err2_h, d2e);
                            vn2_tot  += msl_ldexp_2e_ftz_safe(vn2_h,  d2e);
                        } else {
                            if (tid == 0u) surp_stash[hkv] = 0.0f;
                        }
                    }
                    float one_s = msl_ldexp_2e_ftz_safe(1.0f, -e_sc);
                    float denom = sqrt(vn2_tot) + one_s;
                    if (scar_core_isfinite_f32(denom) && denom > 0.0f) {
                        surp = scar_core_clamp_unit_f32(sqrt(err2_tot) / denom);
                    } else if (err2_tot > 0.0f) {
                        surp = 1.0f;
                    }
                } else {
                    for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
                        surp_stash[hkv] = 0.0f;
                    }
                }

                uint qtr_pos_u = as_type<uint>(SCAR_QW4_WFAST_LR_F32);
                uint qtr_neg_u = as_type<uint>(-SCAR_QW4_WFAST_LR_F32);
                for (uint c = tid; c < kv_dim; c += tg_size) {
                    float vo_c = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                    float sm = 0.0f;
                    int   se = 0;
                    msl_qw4_fma_2e_bits(qtr_pos_u, as_type<uint>(vo_c), sm, se);
                    msl_qw4_fma_2e_bits(qtr_neg_u, as_type<uint>(msl_sanitize_f32(pred[c])), sm, se);
                    pred[c] = (sm != 0.0f) ? msl_ldexp_2e_ftz_safe(sm, se) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                /* Wave 2J-1a/1b: Subblock-outer 32-bit W_fast update (hoisted s_alpha_b, 0 64-bit divs, dynamic pow2 shift guard!). */
                uint blk_elems_u32 = sub_d * sub_d;
                bool sub_pow2 = ((sub_d & (sub_d - 1u)) == 0u);
                uint sub_sh   = sub_pow2 ? ctz(sub_d) : 0u;
                uint sub_mask = sub_d - 1u;
                for (uint b = 0u; b < h_kv_sub; ++b) {
                    float alpha_b = (b < n_alpha_cache) ? s_alpha_b[b] : scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
                    ulong base   = ulong(b) * ulong(sub_d);
                    ulong wf_off = ulong(b) * ulong(blk_elems_u32);
                    for (uint rem = tid; rem < blk_elems_u32; rem += tg_size) {
                        uint i = sub_pow2 ? (rem >> sub_sh) : (rem / sub_d);
                        uint j = sub_pow2 ? (rem & sub_mask) : (rem - i * sub_d);
                        ulong idx = wf_off + ulong(rem);
                        float wf_v = msl_sanitize_f32(w_fast[idx]);
                        float sv_v = pred[base + ulong(i)];
                        float ku_v = ku_kv[base + ulong(j)];
                        if (msl_qw4_f32x4_is_fast_normal(float4(wf_v, sv_v, ku_v, 0.0f))) {
                            w_fast[idx] = msl_sanitize_f32(alpha_b * wf_v + sv_v * ku_v);
                        } else {
                            float wm = 0.0f;
                            int   we = 0;
                            msl_qw4_fma_2e_bits(as_type<uint>(alpha_b), as_type<uint>(wf_v), wm, we);
                            msl_qw4_fma_2e_bits(as_type<uint>(sv_v),    as_type<uint>(ku_v), wm, we);
                            w_fast[idx] = (wm != 0.0f) ? msl_ldexp_2e_ftz_safe(wm, we) : 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                if (!chunk_en) {
                    /* Single-token handoff: stash verbatim (k_old_rot, v_old, s_attn[hkv]) in FP32 BEFORE Step 3 overwrites ring! */
                    for (uint c = tid; c < kv_dim; c += tg_size) {
                        ku_kv[c] = msl_qw4_ring_load_f32(ring_k, ev_row, c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                        pred[c]  = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true,  ring_attn_q15, kvexp_off);
                    }
                    device const uint* birth_ptr = (has_birth != 0) ? (ring_attn_q15 + ulong(birth_off)) : nullptr;
                    for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
                        device const uint* attn_h = ring_attn_q15 + ulong(hkv) * ulong(rl);
                        uint max_nb = scar_core_qw4_ring_nb_max_q15_u32(attn_h, birth_ptr, b_off, b_cap, vslot, evict_step);
                        s_attn_stash[hkv] = scar_core_qw4_attn_sat_sal_f32(
                            scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb), gqa_rep);
                    }
                } else {
                    /* Wave 2H-2 Chunked handoff: hoisted 2^E unit_row + 7-char H_8 bucket + sequential SEMA into chunk_stash[sb]!
                     * Law-7: raw uint32_t payloads (kn_u32, meta_sb, evict_step) transported strictly via device uint* (zero sNaN/subnormal float ops). */
                    ulong rbase = chunk_base + ulong(sb) * rec_stride;
                    device float* rec_ku    = d_work_sc + rbase;
                    device float* rec_v     = rec_ku    + ulong(kv_dim);
                    device uint*  rec_knorm = reinterpret_cast<device uint*>(rec_v + ulong(kv_dim));
                    device float* rec_seff  = reinterpret_cast<device float*>(rec_knorm + ulong(n_kv));
                    device uint*  rec_meta  = reinterpret_cast<device uint*>(rec_seff  + ulong(n_kv));
                    device uint*  rec_estep = rec_meta  + ulong(n_kv);
                    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                        uint h_lo = hkv * hd;
                        for (uint c = tid; c < hd; c += tg_size) {
                            s_ku[c] = msl_qw4_ring_load_f32(ring_k, ev_row, h_lo + c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                            rec_v[ulong(h_lo + c)] = msl_qw4_ring_load_f32(ring_v, ev_row, h_lo + c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint kn_u32 = msl_qw4_unit_row_2e_knorm_generic<false>(s_ku, hd, s_red, s_ured, tid, tg_size);
                        for (uint c = tid; c < hd; c += tg_size) {
                            rec_ku[ulong(h_lo + c)] = s_ku[c];
                        }
                        uint bk_routed = (kn_u32 != 0u && kb > 1u)
                            ? msl_qw4_simd32_biorth_route_bucket_tg(
                                  s_ku, scar_core_qw4_biorth_route_c_start(hd, rot_dim), hd, kb, tid, tg_size)
                            : 0u;
                        if (tid == 0u) {
                            uint meta0 = scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb);
                            float prev_e = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                            if (prev_e < 0.0f) prev_e = 0.0f;
                            float s_base = 0.0f;
                            uint  bk     = 0u;
                            if (kn_u32 != 0u) {
                                device const uint* attn_h    = ring_attn_q15 + ulong(hkv) * ulong(rl);
                                device const uint* birth_ptr = (has_birth != 0) ? (ring_attn_q15 + ulong(birth_off)) : nullptr;
                                uint max_nb = scar_core_qw4_ring_nb_max_q15_u32(attn_h, birth_ptr, b_off, b_cap, vslot, evict_step);
                                float sa = scar_core_qw4_attn_sat_sal_f32(
                                    scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb), gqa_rep);
                                float sh = msl_sanitize_f32(surp_stash[hkv]);
                                s_base = scar_core_qw4_biorth_base_sal_f32(sa, sh);
                                bk = bk_routed;
                            }
                            float s_eff = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_e);
                            d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(s_eff);
                            rec_knorm[hkv] = kn_u32;
                            rec_seff[hkv]  = s_eff;
                            rec_meta[hkv]  = (kn_u32 != 0u) ? scar_core_qw4_chunk_meta_pack_u32(bk) : 0u;
                        }
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    }
                    if (tid == 0u) rec_estep[0] = evict_step;
                }
                did_promote      = true;
                any_biorth_evict = 1u;
                last_evict_step  = evict_step;
                evicted          = 1u;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        if (chunk_en && !did_promote) {
            ulong rbase = chunk_base + ulong(sb) * rec_stride;
            device uint* rec_meta = reinterpret_cast<device uint*>(d_work_sc + rbase + 2UL * ulong(kv_dim) + 2UL * ulong(n_kv));
            for (uint hkv = tid; hkv < n_kv; hkv += tg_size) rec_meta[hkv] = 0u;
        }
        last_surp = surp;

        /* 3. Write current token (SO(2)-rotated k_sb, v_sb) & initialize ring_attn_q15 (draining intra-chunk Q15 in chunk mode) */
        ulong r_row = ulong(gslot) * ulong(kv_dim);
        if (!is_fp16) {
            for (uint c = tid; c < kv_dim; c += tg_size) {
                ring_k[r_row + ulong(c)] = msl_sanitize_f32(k_sb[c]);
                ring_v[r_row + ulong(c)] = msl_sanitize_f32(v_sb[c]);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (rot_dim >= 2u) {
                for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                    msl_qw4_so2_rotate_head_generic(ring_k + r_row + ulong(hkv) * ulong(hd), rot_dim, cur_step, 0, so2_base, tid, tg_size);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        } else {
            for (uint c = tid; c < kv_dim; c += tg_size) {
                k_sb[c] = msl_sanitize_f32(k_sb[c]);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (rot_dim >= 2u) {
                for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                    msl_qw4_so2_rotate_head_generic(k_sb + ulong(hkv) * ulong(hd), rot_dim, cur_step, 0, so2_base, tid, tg_size);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
            device ushort* rkh = reinterpret_cast<device ushort*>(ring_k) + r_row;
            device ushort* rvh = reinterpret_cast<device ushort*>(ring_v) + r_row;
            for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                ulong ho = ulong(hkv) * ulong(hd);
                uint lak = 0u, lav = 0u;
                for (uint c = tid; c < hd; c += tg_size) {
                    uint uk = as_type<uint>(k_sb[ho + ulong(c)]) & 0x7FFFFFFFu;
                    uint uv = as_type<uint>(msl_sanitize_f32(v_sb[ho + ulong(c)])) & 0x7FFFFFFFu;
                    if (uk > lak) lak = uk;
                    if (uv > lav) lav = uv;
                }
                uint amax_k = msl_tg_reduce_max_uint(lak, s_ured, tid, tg_size);
                uint amax_v = msl_tg_reduce_max_uint(lav, s_ured, tid, tg_size);
                int ke = scar_core_qw4_ring_fp16_exp_from_amax_u32(amax_k);
                int ve = scar_core_qw4_ring_fp16_exp_from_amax_u32(amax_v);
                if (tid == 0u) {
                    ring_attn_q15[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(gslot)] =
                        scar_core_qw4_ring_fp16_pack_exp_u32(ke, ve);
                }
                for (uint c = tid; c < hd; c += tg_size) {
                    rkh[ho + ulong(c)] = ushort(scar_core_qw4_ring_fp16_encode_elem_u16(k_sb[ho + ulong(c)], ke));
                    rvh[ho + ulong(c)] = ushort(scar_core_qw4_ring_fp16_encode_elem_u16(v_sb[ho + ulong(c)], ve));
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
            uint init_q15 = 0u;
            if (drain_iq15) {
                ulong iq_idx = ulong(hkv) * ulong(SCAR_QW4_SC_PRE_BLK) + ulong(sb);
                init_q15 = d_intra_q15[iq_idx];
                d_intra_q15[iq_idx] = 0u;
            }
            ring_attn_q15[ulong(hkv) * ulong(rl) + ulong(gslot)] = init_q15;
        }
        if (has_birth != 0 && tid == 0u) {
            ring_attn_q15[ulong(birth_off) + ulong(gslot)] = cur_step;
        }
        if (has_tag && tid == 0u) {
            ring_attn_q15[ulong(tag_off) + ulong(gslot)] = ((b_pol & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? sp.write_tag : 0u;
        }
        if (!chunk_en && tid == 0u && scar_core_qw4_sc_pre_ctrl_en(sp.bank_ctrl_flags) != 0 && gslot < rl) {
            d_sc_dirty_log[gslot >> 5u] |= (1u << (gslot & 31u));
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint rpos_next = (rpos + 1u) % b_cap;
        uint rval_now  = (rval < b_cap) ? (rval + 1u) : b_cap;
        if (tid == 0u) {
            if (nb >= 2u) {
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF] = rpos_next;
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF] = rval_now;
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF]   = b_wc + 1u;
                if (wb == 0u) {
                    d_sc_meta[0] = rpos_next;
                    d_sc_meta[1] = rval_now;
                }
            } else {
                d_sc_meta[0] = rpos_next;
                d_sc_meta[1] = rval_now;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 3b. Stage 2D-4 / Wave 2M-1: MasterCtrlRing bounding-ball invalidation & exact 2^E cooperative sealing */
        if (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE) {
            uint n_hblk = scar_core_qw4_hier_num_blocks(rl);
            uint w_blk  = gslot >> SCAR_QW4_HIER_BLOCK_SHIFT;
            if (w_blk < n_hblk) {
                uint h_stride = scar_core_qw4_hier_ball_stride(hd);
                for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
                    hier_balls[(ulong(hkv) * ulong(n_hblk) + ulong(w_blk)) * ulong(h_stride) + ulong(SCAR_QW4_HIER_BALL_VALID_OFF)] = 0.0f;
                }
                if (chunk_en) {
                    dirty_hblk_mask |= (1UL << w_blk);
                } else {
                    uint s_lo = w_blk << SCAR_QW4_HIER_BLOCK_SHIFT;
                    uint s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
                    if (scar_core_qw4_hier_should_seal_block(gslot, elastic_evict ? 1 : 0, s_lo, s_hi, b_off, rval_now) != 0) {
                        msl_qw4_seal_hier_block(w_blk, n_hblk, n_kv, hd, kv_dim, rl, rot_dim, is_fp16, kvexp_off,
                                                ring_k, ring_attn_q15, hier_balls, s_red, s_ured, tid, tg_size);
                    }
                }
            }
        }
    }

    /* Wave 2M-1: Chunk-end exact 2^E sealing of all dirtied MasterCtrlRing blocks wholly filled inside a bank. */
    if (dirty_hblk_mask != 0UL) {
        uint n_hblk = scar_core_qw4_hier_num_blocks(rl);
        ulong rem_mask = dirty_hblk_mask;
        while (rem_mask != 0UL) {
            uint w_blk = uint(ctz(rem_mask));
            rem_mask &= (rem_mask - 1UL);
            uint s_lo = w_blk << SCAR_QW4_HIER_BLOCK_SHIFT;
            uint s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
            bool full_in_bank = false;
            if (nb <= 1u) {
                full_in_bank = (s_hi <= min(d_sc_meta[1], rl));
            } else {
                for (uint b = 0u; b < nb; ++b) {
                    uint bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, b);
                    uint bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, b);
                    uint bo = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
                    uint bc = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF];
                    uint br = min(d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF], bc);
                    if (s_lo >= bo && s_hi <= bo + br) {
                        full_in_bank = true;
                        break;
                    }
                }
            }
            if (full_in_bank) {
                msl_qw4_seal_hier_block(w_blk, n_hblk, n_kv, hd, kv_dim, rl, rot_dim, is_fp16, kvexp_off,
                                        ring_k, ring_attn_q15, hier_balls, s_red, s_ured, tid, tg_size);
            }
        }
    }

    if (tid == 0u) {
        d_sc_meta[2] = sink_cnt;
        d_sc_meta[SCAR_QW4_SC_META_INNOV_IDX]        = as_type<uint>(last_surp);
        d_sc_meta[4]                                 = evicted;
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = any_biorth_evict;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_STEP_IDX]   = last_evict_step;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_BANK_IDX]   = last_wb;
    }

    /* 4. Compute full D-dim unit-normalized qu_D at d_work_sc[0..D-1] ONLY when query or remember capture needs it */
    if (!chunk_en && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_QUERY) != 0u) {
        uint q_fold = scar_core_qw4_uscar_q_fold(o_in, D);
        for (uint c = tid; c < D; c += tg_size) {
            qu_D[c] = scar_core_qw4_fold_mean_2e_f32(q_raw, c, D, o_in, q_fold);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        (void)msl_qw4_unit_row_2e_generic<true>(qu_D, D, s_red, s_ured, tid, tg_size);
    }
}

/* Kernel QW4-6b: Wave B3/2H-1/2H-2/2J-1b Multi-TG Parallel Slim Per-(KV-Head,Bucket) Behrens-Scharf BiorthogonalDualWheel Update
 * (Single-token Grid=(n_kv, 1, 1) OR Chunked bucket-parallel Grid=(n_kv, kb, 1), tg_size = multiple of 32 <= 256,
 *  7.32 KiB TG SRAM <= 8 KiB, 14 buffers: FP32 & 2^E-FP16 co-located bkvexp + quantize-before-Gram + NoPE override + atomic CAS drain + O(M^2) Woodbury). */
kernel void k_qw4_scache_mh_biorth_update(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device float*       d_work_sc       [[buffer(1)]],  /* [D + 3*kv_in_dim + 2*n_kv + n_kv*kb*b_sub^2 + chunk_stash] */
    device uint*        d_sc_meta       [[buffer(2)]],  /* [8 + 4*n_kv*kb + ...] */
    device float*       biorth_k        [[buffer(3)]],  /* [n_kv * bmax * hd] unit SO(2)-rotated (FP32 or FP16) */
    device float*       biorth_v        [[buffer(4)]],  /* [n_kv * bmax * hd] (FP32 or FP16) */
    device uint*        biorth_knorm    [[buffer(5)]],  /* [n_kv * bmax] knorm (+ [n_kv * bmax] co-located bkvexp when BIORTH_FP16) */
    device float*       biorth_sal      [[buffer(6)]],  /* [n_kv * bmax] */
    device uint*        biorth_birth    [[buffer(7)]],  /* [n_kv * bmax] */
    device float*       biorth_u_loo    [[buffer(8)]],  /* [n_kv * bmax] */
    device uint*        biorth_attn_q15 [[buffer(9)]],  /* [n_kv * bmax] */
    device float*       biorth_ginv     [[buffer(10)]], /* [n_kv * kb * b_sub * b_sub] persistent G^{-1} */
    device float*       d_drain_buf     [[buffer(11)]], /* anchor-only [n_kv * CAP * (2*hd + 2)] (d_dummy otherwise) */
    device atomic_uint* d_drain_meta    [[buffer(12)]], /* anchor-only [n_kv] lock-free atomic CAS counts (d_dummy otherwise) */
    device atomic_uint* d_sc_dirty_log  [[buffer(13)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size  = tg_size2.x;
    uint hkv      = tg_pos.x;
    uint bk_tg    = tg_pos.y;
    uint n_kv     = max(sp.n_kv_heads, 1u);
    uint kb       = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    bool chunk_en = (scar_core_qw4_sc_pre_ctrl_chunk(sp.bank_ctrl_flags) != 0);
    if (hkv >= n_kv || (chunk_en ? (bk_tg >= kb) : (bk_tg != 0u)) ||
        sp.biorth_slots == 0u || sp.ring_len == 0u ||
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] == 0u) {
        return;
    }

    uint D        = sp.d_model;
    uint kv_dim   = sp.kv_in_dim;
    uint hd       = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_q      = max(sp.n_q_heads, 1u);
    uint gqa_rep  = max(n_q / n_kv, 1u);
    uint rl       = min(max(sp.ring_len, 1u), (uint)SCAR_QW4_MAX_RING_LEN);
    uint b_tot    = min(max(sp.biorth_slots, 1u), (uint)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint b_sub    = min(max(b_tot / kb, 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    bool is_bfp16 = (scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags) != 0);
    uint t_cnt    = chunk_en ? min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK) : 1u;
    uint rot_dim  = scar_core_qw4_so2_eff_dim(sp.so2_phase_dim, hd);

    device float* k_phase0     = d_work_sc    + ulong(D);
    device float* k_old_rot    = k_phase0     + ulong(kv_dim);
    device float* v_old_stash  = k_old_rot    + ulong(kv_dim);
    device float* s_attn_stash = v_old_stash  + ulong(kv_dim);
    device float* surp_stash   = s_attn_stash + ulong(n_kv);
    device float* d_L_base     = d_work_sc    + ulong(scar_core_qw4_work_sc_dl_off(D, kv_dim, n_kv));
    ulong chunk_base           = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv, kb, b_sub)) : 0UL;
    ulong rec_stride           = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv)) : 0UL;
    device uint* bke_all       = is_bfp16 ? (biorth_knorm + ulong(scar_core_qw4_biorth_bkvexp_off(n_kv, b_tot))) : nullptr;

    /* 7.32 KiB TG SRAM (<= 8 KiB, covers hd <= 1024 & b_sub <= 256, 4 TG/core on Apple AGX!) */
    threadgroup float s_ku[SCAR_QW4_MAX_HEAD_DIM];         /* 4 KiB: unit SO(2)-rotated evicted key */
    threadgroup float s_g[SCAR_QW4_MAX_BIORTH_SLOTS];      /* 1 KiB: adm g_hi -> scalar <bk_h[m], s_ku> */
    threadgroup float s_u[SCAR_QW4_MAX_BIORTH_SLOTS];      /* 1 KiB: adm g_lo -> Woodbury G^{-1}[:, slot] */
    threadgroup float s_w[SCAR_QW4_MAX_BIORTH_SLOTS];      /* 1 KiB: Schur vector w */
    threadgroup float s_red[32];                           /* 128 B */
    threadgroup uint  s_ured[32];                          /* 128 B */
    threadgroup atomic_uint s_mut_mask[SCAR_QW4_BIORTH_BUCKET_MASK_WORDS]; /* 32 B: Wave 2J-1b NoPE semantic override bitmask */
    const bool nope_en = (scar_core_qw4_biorth_nope_enabled(hd, rot_dim) != 0);
    threadgroup uint  s_bk;
    threadgroup uint  s_slot;
    threadgroup uint  s_new_cnt;
    threadgroup uint  s_do_write;
    threadgroup uint  s_wb_ok;
    threadgroup uint  s_chol_ok;
    threadgroup uint  s_drain_slot;
    threadgroup uint  s_evict_birth;
    threadgroup float s_evict_score;
    threadgroup float s_proj_sq;

    /* 1. Drain previous step's Biorth Q15 recall hits (single-token: all kb buckets; chunked: strictly bucket bk_tg!) */
    uint bk_lo = chunk_en ? bk_tg : 0u;
    uint bk_hi = chunk_en ? (bk_tg + 1u) : kb;
    for (uint bk_i = bk_lo; bk_i < bk_hi; ++bk_i) {
        uint meta_i = scar_core_qw4_sc_meta_kv_off(hkv, bk_i, kb);
        uint bc_i   = min(d_sc_meta[meta_i + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
        if (bc_i > 0u) {
            ulong base_i = ulong(hkv) * ulong(b_tot) + ulong(bk_i) * ulong(b_sub);
            for (uint m = tid; m < bc_i; m += tg_size) {
                uint qh_acc = biorth_attn_q15[base_i + ulong(m)];
                if (qh_acc > 0u) {
                    biorth_sal[base_i + ulong(m)] = scar_core_qw4_biorth_recall_boost_f32(
                        biorth_sal[base_i + ulong(m)], qh_acc, gqa_rep);
                    biorth_attn_q15[base_i + ulong(m)] = 0u;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint meta0 = scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb);

    for (uint sb = 0u; sb < t_cnt; ++sb) {
        uint  knorm_u32 = 0u;
        uint  bk        = 0u;
        float s_eff_in  = 0.0f;
        uint  cur_step  = sp.step_idx + sb;
        uint  evict_step_sb = 0u;
        device const float* v_old_h = nullptr;

        if (!chunk_en) {
            device const float* k_rot_h = k_old_rot + ulong(hkv) * ulong(hd);
            v_old_h = v_old_stash + ulong(hkv) * ulong(hd);
            for (uint c = tid; c < hd; c += tg_size) s_ku[c] = msl_sanitize_f32(k_rot_h[c]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            knorm_u32 = msl_qw4_unit_row_2e_knorm_generic<false>(s_ku, hd, s_red, s_ured, tid, tg_size);
            if (knorm_u32 == 0u) {
                if (tid == 0u) {
                    float prev_e = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                    d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(scar_core_qw4_biorth_sal_ema_f32(0.0f, prev_e));
                }
                return;
            }
            if (kb > 1u) {
                uint bk_r = msl_qw4_simd32_biorth_route_bucket_tg(
                    s_ku, scar_core_qw4_biorth_route_c_start(hd, rot_dim), hd, kb, tid, tg_size);
                if (tid == 0u) s_bk = bk_r;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bk = s_bk;
            }
            uint nb_b = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
            int  hb_b = scar_core_qw4_ring_aux_has_birth(nb_b, scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags));
            evict_step_sb = (hb_b != 0) ? d_sc_meta[SCAR_QW4_SC_META_EVICT_STEP_IDX] : ((cur_step >= rl) ? (cur_step - rl) : 0u);
        } else {
            ulong rbase = chunk_base + ulong(sb) * rec_stride;
            device const float* rec_ku    = d_work_sc + rbase;
            device const float* rec_v     = rec_ku    + ulong(kv_dim);
            device const uint*  rec_knorm = reinterpret_cast<device const uint*>(rec_v + ulong(kv_dim));
            device const float* rec_seff  = reinterpret_cast<device const float*>(rec_knorm + ulong(n_kv));
            device const uint*  rec_meta  = reinterpret_cast<device const uint*>(rec_seff  + ulong(n_kv));
            device const uint*  rec_estep = rec_meta  + ulong(n_kv);
            uint meta_sb = rec_meta[hkv];
            if (scar_core_qw4_chunk_meta_valid(meta_sb) == 0 ||
                scar_core_qw4_chunk_meta_bucket(meta_sb) != bk_tg) continue; /* Law-3 100% uniform! */
            bk            = bk_tg;
            knorm_u32     = rec_knorm[hkv];
            s_eff_in      = msl_sanitize_f32(rec_seff[hkv]);
            evict_step_sb = rec_estep[0];
            v_old_h       = rec_v + ulong(hkv) * ulong(hd);
            for (uint c = tid; c < hd; c += tg_size) s_ku[c] = rec_ku[ulong(hkv) * ulong(hd) + ulong(c)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Wave 2H-2: Quantize-before-Gram under BIORTH_FP16 so G^{-1} matches stored FP16 keys exactly! */
        int  ke_new = 0;
        int  ve_new = 0;
        uint pk_new = 0u;
        if (is_bfp16) {
            uint lak = 0u, lav = 0u;
            for (uint c = tid; c < hd; c += tg_size) {
                uint uk = as_type<uint>(s_ku[c]) & 0x7FFFFFFFu;
                uint uv = as_type<uint>(msl_sanitize_f32(v_old_h[c])) & 0x7FFFFFFFu;
                if (uk > lak) lak = uk;
                if (uv > lav) lav = uv;
            }
            uint amax_k = msl_tg_reduce_max_uint(lak, s_ured, tid, tg_size);
            uint amax_v = msl_tg_reduce_max_uint(lav, s_ured, tid, tg_size);
            ke_new = scar_core_qw4_ring_fp16_exp_from_amax_u32(amax_k);
            ve_new = scar_core_qw4_ring_fp16_exp_from_amax_u32(amax_v);
            pk_new = scar_core_qw4_ring_fp16_pack_exp_u32(ke_new, ve_new);
            for (uint c = tid; c < hd; c += tg_size) {
                ushort kh = ushort(scar_core_qw4_ring_fp16_encode_elem_u16(s_ku[c], ke_new));
                float  kd = msl_qw4_f16_to_f32_finite(kh);
                s_ku[c]   = (kd != 0.0f) ? msl_ldexp_2e_ftz_safe(kd, ke_new) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint meta_h = scar_core_qw4_sc_meta_kv_off(hkv, bk, kb);
        uint bc     = min(d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
        const ulong h_slot_base = ulong(hkv) * ulong(b_tot) + ulong(bk) * ulong(b_sub);
        const ulong h_vec_base  = h_slot_base * ulong(hd);
        device float*  d_L_h    = d_L_base + (ulong(hkv) * ulong(kb) + ulong(bk)) * ulong(b_sub) * ulong(b_sub);
        device float*  ginv_h   = biorth_ginv + (ulong(hkv) * ulong(kb) + ulong(bk)) * ulong(b_sub) * ulong(b_sub);
        device float*  bk_h     = biorth_k     + h_vec_base;
        device float*  bv_h     = biorth_v     + h_vec_base;
        device ushort* bk_u16   = reinterpret_cast<device ushort*>(biorth_k) + h_vec_base;
        device ushort* bv_u16   = reinterpret_cast<device ushort*>(biorth_v) + h_vec_base;
        device uint*   bkn_h    = biorth_knorm + h_slot_base;
        device uint*   bke_h    = is_bfp16 ? (bke_all + h_slot_base) : nullptr;
        device float*  bsal_h   = biorth_sal   + h_slot_base;
        device uint*   bb_h     = biorth_birth + h_slot_base;
        device float*  uloo_h   = biorth_u_loo + h_slot_base;
        device uint*   ba_h     = biorth_attn_q15 + h_slot_base;

        /* 2c. Lazy G^{-1} Cholesky rebuild before admission if invalid (persists GINV_VALID even if do_write == 0) */
        uint ginv_valid = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF];
        if (bc > 0u && ginv_valid == 0u) {
            msl_qw4_biorth_parallel_chol_trsm(bk_h, bk_u16, is_bfp16, bke_h, bc, b_sub, hd, d_L_h, ginv_h, uloo_h,
                                              s_ured, s_chol_ok, tid, tg_size);
            if (tid == 0u) {
                uint ok_v = (s_chol_ok != 0u) ? 1u : 0u;
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = ok_v;
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            ginv_valid = (s_chol_ok != 0u) ? 1u : 0u;
        }

        /* 3. SIMD-group barrier-free g[m] = <bk_h[m], s_ku> + fused NoPE semantic override mask + parallel 48-bit DD proj_sq = g^T G^{-1} g */
        float ku_nope_n2 = 0.0f;
        if (bc > 0u) {
            if (nope_en) {
                if (tid < SCAR_QW4_BIORTH_BUCKET_MASK_WORDS) atomic_store_explicit(&s_mut_mask[tid], 0u, memory_order_relaxed);
                float ln2 = 0.0f;
                for (uint c = rot_dim + tid; c < hd; c += tg_size) {
                    float kv = s_ku[c];
                    ln2 += kv * kv;
                }
                /* msl_tg_reduce_sum executes threadgroup_barrier before returning, synchronizing s_mut_mask zeroing for free! */
                ku_nope_n2 = msl_tg_reduce_sum(ln2, s_red, tid, tg_size);
            }
            if (tg_size >= 32u && (tg_size & 31u) == 0u) {
                uint n_sg  = msl_num_simdgroups(tg_size);
                uint sg_id = tid >> 5;
                uint lane  = tid & 31u;
                for (uint m = sg_id; m < bc; m += n_sg) {
                    int   ex_m = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]) : 0;
                    float fs_m = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_m);
                    float2 lk_dd = float2(0.0f, 0.0f);
                    float l_ndot = 0.0f, l_mn2 = 0.0f;
                    for (uint c = lane; c < hd; c += 32u) {
                        float km_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, m, c, hd, is_bfp16, ex_m, fs_m);
                        float ku_c = s_ku[c];
                        lk_dd = msl_dd_add(lk_dd, msl_two_prod(ku_c, km_c));
                        if (nope_en && c >= rot_dim) {
                            l_ndot += ku_c * km_c;
                            l_mn2  += km_c * km_c;
                        }
                    }
                    for (ushort off = 16u; off > 0u; off >>= 1) {
                        float2 ok = float2(simd_shuffle_xor(lk_dd.x, off), simd_shuffle_xor(lk_dd.y, off));
                        lk_dd = msl_dd_add(lk_dd, ok);
                    }
                    if (nope_en) {
                        l_ndot = simd_sum(l_ndot);
                        l_mn2  = simd_sum(l_mn2);
                    }
                    if (lane == 0u) {
                        s_g[m] = lk_dd.x;
                        s_u[m] = lk_dd.y;
                        if (nope_en && scar_core_qw4_biorth_nope_cos_hit(l_ndot, ku_nope_n2, l_mn2) != 0) {
                            atomic_fetch_or_explicit(&s_mut_mask[m >> 5u], 1u << (m & 31u), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint m = 0u; m < bc; ++m) {
                    int   ex_m = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]) : 0;
                    float fs_m = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_m);
                    float2 lk_dd = float2(0.0f, 0.0f);
                    float l_ndot = 0.0f, l_mn2 = 0.0f;
                    for (uint c = tid; c < hd; c += tg_size) {
                        float km_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, m, c, hd, is_bfp16, ex_m, fs_m);
                        float ku_c = s_ku[c];
                        lk_dd = msl_dd_add(lk_dd, msl_two_prod(ku_c, km_c));
                        if (nope_en && c >= rot_dim) {
                            l_ndot += ku_c * km_c;
                            l_mn2  += km_c * km_c;
                        }
                    }
                    float2 dk_dd = msl_tg_reduce_sum_dd(lk_dd, s_red, tid, tg_size);
                    float  ndot  = nope_en ? msl_tg_reduce_sum(l_ndot, s_red, tid, tg_size) : 0.0f;
                    float  mn2   = nope_en ? msl_tg_reduce_sum(l_mn2,  s_red, tid, tg_size) : 0.0f;
                    if (tid == 0u) {
                        s_g[m] = dk_dd.x;
                        s_u[m] = dk_dd.y;
                        if (nope_en && scar_core_qw4_biorth_nope_cos_hit(ndot, ku_nope_n2, mn2) != 0) {
                            atomic_fetch_or_explicit(&s_mut_mask[m >> 5u], 1u << (m & 31u), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint local_ginv_bad = (ginv_valid == 0u) ? 1u : 0u;
            float lam_adm  = scar_core_qw4_biorth_ridge_f32(bc, hd);
            float2 proj_l  = float2(0.0f, 0.0f);
            float g2_max_l = 0.0f;
            for (uint i = tid; i < bc; i += tg_size) {
                float2 gi = float2(s_g[i], s_u[i]);
                float g2_v = (scar_core_isfinite_f32(gi.x) && scar_core_isfinite_f32(gi.y))
                    ? scar_core_qw4_biorth_fallback_g2_f32(gi.x + gi.y) : 1.0f;
                if (g2_v > g2_max_l) g2_max_l = g2_v;
                if (ginv_valid != 0u) {
                    ulong row_off = ulong(i) * ulong(b_sub);
                    float g_ii = ginv_h[row_off + ulong(i)];
                    if (scar_core_qw4_biorth_woodbury_diag_ok_f32(g_ii, lam_adm) == 0) {
                        local_ginv_bad = 1u;
                    } else {
                        float2 row_dd = float2(0.0f, 0.0f);
                        for (uint j = 0u; j < bc; ++j) {
                            float g_ij = ginv_h[row_off + ulong(j)];
                            int elem_ok = (i == j)
                                ? scar_core_qw4_biorth_woodbury_diag_ok_f32(g_ij, lam_adm)
                                : scar_core_qw4_biorth_woodbury_offdiag_ok_f32(g_ij, lam_adm);
                            if (elem_ok == 0) { local_ginv_bad = 1u; break; }
                            float2 pj = msl_two_prod(g_ij, s_g[j]);
                            row_dd = msl_dd_add(row_dd, msl_dd_add(pj, float2(msl_sanitize_f32(g_ij * s_u[j]), 0.0f)));
                        }
                        float w_i = row_dd.x + row_dd.y;
                        if (!scar_core_isfinite_f32(w_i)) local_ginv_bad = 1u;
                        s_w[i] = w_i;
                        float2 pt = msl_two_prod(gi.x, row_dd.x);
                        float  pc = msl_sanitize_f32(gi.x * row_dd.y + gi.y * row_dd.x);
                        proj_l = msl_dd_add(proj_l, msl_dd_add(pt, float2(pc, 0.0f)));
                    }
                }
            }
            uint any_ginv_bad = msl_tg_reduce_max_uint(local_ginv_bad, s_ured, tid, tg_size);
            float2 proj_dd    = msl_tg_reduce_sum_dd(proj_l, s_red, tid, tg_size);
            uint g2_max_u     = msl_tg_reduce_max_uint(as_type<uint>(g2_max_l) & 0x7FFFFFFFu, s_ured, tid, tg_size);
            if (tid == 0u) {
                float p_val = proj_dd.x + proj_dd.y;
                if (any_ginv_bad != 0u || scar_core_qw4_biorth_proj_sq_ok_f32(p_val) == 0) {
                    s_proj_sq = as_type<float>(g2_max_u);
                    d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] = 0u;
                } else {
                    s_proj_sq = p_val;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else if (tid == 0u) {
            s_proj_sq = 0.0f;
        }

        /* 4. Exact canonical order 0..bc-1 admission & eviction selection in L1 SRAM */
        if (tid == 0u) {
            uint dup_slot = 0xFFFFFFFFu;
            float best_cos = SCAR_SCACHE_COS_INIT_F32;
            for (uint m = 0u; m < bc; ++m) {
                float dk = s_g[m] + s_u[m];
                s_g[m] = dk;
                if (dk >= SCAR_QW4_BIORTH_DEDUP_COS_F32 && dk > best_cos) {
                    float cv = is_bfp16
                        ? scar_core_qw4_vec_cos_2e_f32_f16(v_old_h, bv_u16 + ulong(m) * ulong(hd), hd)
                        : scar_core_qw4_vec_cos_2e_f32(v_old_h, bv_h + ulong(m) * ulong(hd), hd);
                    if (cv >= SCAR_QW4_BIORTH_DEDUP_VCOS_F32) {
                        best_cos = dk;
                        dup_slot = m;
                    }
                }
            }
            float proj_sq = s_proj_sq;
            float r_perp_sq = scar_core_isfinite_f32(proj_sq)
                ? (1.0f - scar_core_clamp_unit_f32(proj_sq))
                : 0.0f;

            float s_eff = s_eff_in;
            if (!chunk_en) {
                float surp     = msl_sanitize_f32(surp_stash[hkv]);
                float s_attn   = msl_sanitize_f32(s_attn_stash[hkv]);
                float s_base   = scar_core_qw4_biorth_base_sal_f32(s_attn, surp);
                float prev_ema = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                if (prev_ema < 0.0f) prev_ema = 0.0f;
                s_eff = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_ema);
                d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(s_eff);
            }

            uint slot = 0u;
            uint new_cnt = bc;
            uint dw = 0u;
            uint drain_slot = 0xFFFFFFFFu;
            uint ev_birth = 0u;
            float ev_score = 0.0f;
            if (dup_slot != 0xFFFFFFFFu) {
                if (s_eff > bsal_h[dup_slot]) {
                    slot = dup_slot;
                    dw = 1u;
                }
            } else {
                float cand_score = scar_core_qw4_biorth_cand_score_f32(r_perp_sq, s_eff);
                if (r_perp_sq > 0.0f && cand_score >= sp.surp_thresh) {
                    /* Wave 2J-1b / 2M-2: Precision-guarded Top-1 NoPE temporal override (0.975f, 0.50x, 0 extra TG SRAM!) */
                    uint  best_sup_slot = 0xFFFFFFFFu;
                    float best_sup_cos  = 0.0f;
                    if (nope_en && bc > 0u) {
                        for (uint w = 0u; w < SCAR_QW4_BIORTH_BUCKET_MASK_WORDS; ++w) {
                            uint wm = atomic_load_explicit(&s_mut_mask[w], memory_order_relaxed);
                            while (wm != 0u) {
                                uint bbit = ctz(wm);
                                wm &= (wm - 1u);
                                uint m = (w << 5u) + bbit;
                                if (m < bc && scar_core_qw4_biorth_supersede_eligible_f32(evict_step_sb, bb_h[m], s_eff, bsal_h[m]) != 0) {
                                    float cv = is_bfp16
                                        ? scar_core_qw4_vec_cos_2e_f32_f16(v_old_h, bv_u16 + ulong(m) * ulong(hd), hd)
                                        : scar_core_qw4_vec_cos_2e_f32(v_old_h, bv_h + ulong(m) * ulong(hd), hd);
                                    if (cv < SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32) {
                                        int   ex_m = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]) : 0;
                                        float fs_m = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_m);
                                        float ndot = 0.0f, mn2 = 0.0f;
                                        for (uint c = rot_dim; c < hd; ++c) {
                                            float km_c = msl_qw4_biorth_load_f32(bk_h, bk_u16, m, c, hd, is_bfp16, ex_m, fs_m);
                                            ndot += s_ku[c] * km_c;
                                            mn2  += km_c * km_c;
                                        }
                                        float ncos = scar_core_qw4_biorth_nope_cos_score_f32(ndot, ku_nope_n2, mn2);
                                        if (ncos > best_sup_cos) {
                                            best_sup_cos  = ncos;
                                            best_sup_slot = m;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (bc < b_sub) {
                        slot = bc;
                        new_cnt = bc + 1u;
                        dw = 1u;
                    } else {
                        uint min_slot = 0u;
                        float bs0 = (best_sup_slot == 0u)
                            ? scar_core_qw4_biorth_supersede_sal_f32(bsal_h[0]) : bsal_h[0];
                        float min_score = scar_core_qw4_biorth_slot_score_f32(
                            uloo_h[0], bs0,
                            scar_core_qw4_biorth_age_factor_f32(cur_step, bb_h[0], sp.sal_decay));
                        for (uint m = 1u; m < b_sub; ++m) {
                            float bsm = (m == best_sup_slot)
                                ? scar_core_qw4_biorth_supersede_sal_f32(bsal_h[m]) : bsal_h[m];
                            float sc_m = scar_core_qw4_biorth_slot_score_f32(
                                uloo_h[m], bsm,
                                scar_core_qw4_biorth_age_factor_f32(cur_step, bb_h[m], sp.sal_decay));
                            if (sc_m < min_score) { min_score = sc_m; min_slot = m; }
                        }
                        if (cand_score > min_score) {
                            slot = min_slot;
                            dw = 1u;
                            if (min_slot != best_sup_slot && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DRAIN) != 0u) {
                                uint dcnt = atomic_load_explicit(&d_drain_meta[hkv], memory_order_relaxed);
                                while (dcnt < SCAR_QW4_RRR_DRAIN_RING_CAP) {
                                    if (atomic_compare_exchange_weak_explicit(
                                            &d_drain_meta[hkv], &dcnt, dcnt + 1u,
                                            memory_order_relaxed, memory_order_relaxed)) {
                                        drain_slot = dcnt;
                                        ev_birth   = bb_h[min_slot];
                                        ev_score   = min_score;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (dw != 0u && best_sup_slot < bc && best_sup_slot != slot) {
                        bsal_h[best_sup_slot] = scar_core_qw4_biorth_supersede_sal_f32(bsal_h[best_sup_slot]);
                    }
                }
            }
            if (dw != 0u) {
                bsal_h[slot] = s_eff;
                bb_h[slot]   = evict_step_sb;
                ba_h[slot]   = 0u;
            }
            s_slot = slot;
            s_new_cnt = new_cnt;
            s_do_write = dw;
            s_drain_slot = drain_slot;
            s_evict_birth = ev_birth;
            s_evict_score = ev_score;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 5. Commit slot & update G^{-1} and u_loo via slim O(M^2) Schur-Woodbury or Cholesky refresh */
        if (s_do_write != 0u) {
            uint slot = s_slot;
            uint M    = s_new_cnt;
            if (tid == 0u) {
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF] = M;
                bkn_h[slot] = knorm_u32;
                if (!chunk_en && scar_core_qw4_sc_pre_ctrl_en(sp.bank_ctrl_flags) != 0) {
                    uint m_phys = bk * b_sub + slot;
                    if (m_phys < b_tot) {
                        uint d_off = scar_core_qw4_sc_dirty_ring_words(rl) +
                                     hkv * scar_core_qw4_sc_dirty_biorth_words(b_tot) +
                                     (m_phys >> 5u);
                        atomic_fetch_or_explicit(&d_sc_dirty_log[d_off], (1u << (m_phys & 31u)), memory_order_relaxed);
                    }
                }
            }
            ulong b_row = ulong(slot) * ulong(hd);
            /* Zero-Sync saturating drain of displaced full-slot BEFORE overwriting bke_h/bk_h/bv_h! */
            if (s_drain_slot < SCAR_QW4_RRR_DRAIN_RING_CAP) {
                const ulong dr_stride = ulong(scar_core_qw4_rrr_drain_rec_floats(hd));
                device float* dst_rec = d_drain_buf +
                    (ulong(hkv) * ulong(SCAR_QW4_RRR_DRAIN_RING_CAP) + ulong(s_drain_slot)) * dr_stride;
                uint  pk_dr = is_bfp16 ? bke_h[slot] : 0u;
                int   ek_dr = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(pk_dr) : 0;
                int   ev_dr = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_v_exp(pk_dr) : 0;
                float fk_dr = msl_qw4_fp16_fast_scale_f32(is_bfp16, ek_dr);
                float fv_dr = msl_qw4_fp16_fast_scale_f32(is_bfp16, ev_dr);
                for (uint c = tid; c < hd; c += tg_size) {
                    dst_rec[ulong(c)]             = msl_qw4_biorth_load_f32(bk_h, bk_u16, slot, c, hd, is_bfp16, ek_dr, fk_dr);
                    dst_rec[ulong(hd) + ulong(c)] = msl_qw4_biorth_load_f32(bv_h, bv_u16, slot, c, hd, is_bfp16, ev_dr, fv_dr);
                }
                if (rot_dim >= 2u) {
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    msl_qw4_so2_rotate_head_generic(dst_rec, rot_dim, s_evict_birth, 1, sp.so2_base_freq, tid, tg_size);
                }
                if (tid == 0u) {
                    dst_rec[2UL * ulong(hd)]       = float(s_evict_birth);
                    dst_rec[2UL * ulong(hd) + 1UL] = s_evict_score;
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
            if (!is_bfp16) {
                for (uint c = tid; c < hd; c += tg_size) {
                    bk_h[b_row + ulong(c)] = s_ku[c];
                    bv_h[b_row + ulong(c)] = msl_sanitize_f32(v_old_h[c]);
                }
            } else {
                if (tid == 0u) bke_h[slot] = pk_new;
                for (uint c = tid; c < hd; c += tg_size) {
                    bk_u16[b_row + ulong(c)] = ushort(scar_core_qw4_ring_fp16_encode_elem_u16(s_ku[c], ke_new));
                    bv_u16[b_row + ulong(c)] = ushort(scar_core_qw4_ring_fp16_encode_elem_u16(msl_sanitize_f32(v_old_h[c]), ve_new));
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            ginv_valid  = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF];
            uint ginv_writes = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF];
            float lam_new = scar_core_qw4_biorth_ridge_f32(M, hd);
            float lam_old = (bc > 0u) ? scar_core_qw4_biorth_ridge_f32(bc, hd) : lam_new;

            bool try_wb = (M == 1u) ||
                          (ginv_valid != 0u && lam_new == lam_old && ginv_writes < SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD);
            if (try_wb) {
                msl_qw4_biorth_woodbury_update(uloo_h, ginv_h, s_ku, s_g, s_u, s_w,
                                               s_red, s_ured, s_wb_ok,
                                               slot, bc, M, b_sub, hd, lam_new, tid, tg_size);
            } else {
                if (tid == 0u) s_wb_ok = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (s_wb_ok != 0u) {
                if (tid == 0u) {
                    d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = 1u;
                    d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = (M == 1u) ? 0u : (ginv_writes + 1u);
                }
            } else {
                msl_qw4_biorth_parallel_chol_trsm(bk_h, bk_u16, is_bfp16, bke_h, M, b_sub, hd, d_L_h, ginv_h, uloo_h,
                                                  s_ured, s_chol_ok, tid, tg_size);
                if (tid == 0u) {
                    d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = (s_chol_ok != 0u) ? 1u : 0u;
                    d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

inline uint msl_qw4_map_ring_slot(
    uint idx,
    uint nb,
    threadgroup const uint* s_boff,
    threadgroup const uint* s_brval
) {
    if (nb <= 1u) return idx;
    uint rem = idx;
    for (uint b = 0u; b < nb; ++b) {
        uint rv = s_brval[b];
        if (rem < rv) return s_boff[b] + rem;
        rem -= rv;
    }
    return idx;
}

inline uint msl_qw4_map_biorth_slot_pref(
    uint m_lin,
    uint kb,
    uint b_sub,
    bool all_full,
    threadgroup const uint* s_bpref
) {
    uint bk = 0u, ml = 0u;
    scar_core_qw4_map_biorth_slot_pref(m_lin, kb, b_sub, all_full ? 1 : 0, s_bpref, &bk, &ml);
    return bk * b_sub + ml;
}

/* Single-source 2^E score scaler shared by msl_qw4_ring_slot_score_sg, k_qw4_scache_score_precomp & k_qw4_scache_mh_recall (0.0-ULP). */
inline float msl_qw4_scale_dot_2e_f32(
    float dot_s,
    int max_ep,
    int k_exp,
    float isd_m,
    int isd_e
) {
    if (max_ep <= SCAR_QW4_EMPTY_EXP_FLOOR || dot_s == 0.0f) return 0.0f;
    int de = 0;
    float dm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(dot_s)), de);
    return (dm != 0.0f) ? msl_ldexp_2e_ftz_safe(dm * isd_m, max_ep + k_exp + de + isd_e) : 0.0f;
}

/* Wave 2H-1/2H-2 DRY: Exact 2^E Biorth score scaler folding bit-exact packed 32-bit ||k_rot||_2 + optional FP16 k_exp (0.0-ULP Law-7). */
inline float msl_qw4_scale_dot_2e_knorm_f32(
    float dot_s,
    int max_ep,
    int k_exp,
    uint knorm_u32,
    float isd_m,
    int isd_e
) {
    if (knorm_u32 == 0u || max_ep <= SCAR_QW4_EMPTY_EXP_FLOOR || dot_s == 0.0f) return 0.0f;
    float km = 0.0f;
    int   ke = 0;
    scar_core_qw4_knorm_unpack_f32(knorm_u32, &km, &ke);
    int de = 0;
    float dm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(dot_s)), de);
    return (dm != 0.0f) ? msl_ldexp_2e_ftz_safe((dm * km) * isd_m, max_ep + ke + k_exp + de + isd_e) : 0.0f;
}

/* Single-source SIMDgroup ring-slot 2^E score helper (shared by Stage 1 & Stage 2 for 0.0-ULP parity) */
inline float msl_qw4_ring_slot_score_sg(
    threadgroup const float* s_qtmp,
    device const float* ring_k,
    device atomic_uint* ring_attn_q15,
    uint gs,
    uint hkv,
    uint hd,
    uint kv_dim,
    ulong kv_hoff,
    uint rl,
    bool is_fp16,
    uint kvexp_off,
    float isd_m,
    int isd_e,
    uint lane
) {
    float dot_s = 0.0f;
    int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
    int   k_exp  = 0;
    if (!is_fp16) {
        device const float* kptr = ring_k + ulong(gs) * ulong(kv_dim) + kv_hoff;
        msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, kptr, hd, lane, dot_s, max_ep);
    } else {
        uint pk = atomic_load_explicit(&ring_attn_q15[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(gs)], memory_order_relaxed);
        k_exp = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
        device const ushort* kptr_h = reinterpret_cast<device const ushort*>(ring_k) + ulong(gs) * ulong(kv_dim) + kv_hoff;
        msl_qw4_simd32_dot_2e_tg_dev_f16(s_qtmp, kptr_h, hd, lane, dot_s, max_ep);
    }
    if (lane == 0u) {
        return msl_qw4_scale_dot_2e_f32(dot_s, max_ep, k_exp, isd_m, isd_e);
    }
    return 0.0f;
}

/* Wave 2H-2 DRY: Shared bank + Biorth metadata & in-place prefix-sum loader (-512 B SRAM, no s_bcnt[128])
 * shared by k_qw4_scache_score_precomp (6p), k_qw4_scache_mh_recall (6c), and k_qw4_scache_mh_recall_chunk (6c_chunk). */
inline void msl_qw4_scache_load_meta_prefix(
    uint nb, uint kb, uint b_sub, uint rl, uint bmax, uint n_kv, uint hkv, uint rmask,
    device const uint* d_sc_meta,
    threadgroup uint* s_boff, threadgroup uint* s_brval, threadgroup uint* s_bpref,
    uint tid, uint tg_size,
    thread uint& out_rval_now, thread uint& out_bcnt, thread bool& out_bio_all_full
) {
    uint rval_now = 0u;
    if (nb <= 1u) {
        rval_now = min(d_sc_meta[1], rl);
        if (tid == 0u) { s_boff[0] = 0u; s_brval[0] = rval_now; }
    } else {
        for (uint b = tid; b < nb; b += tg_size) {
            uint bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, b);
            uint bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, b);
            uint cap_b   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF];
            s_boff[b]    = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
            s_brval[b]   = ((rmask & (1u << b)) != 0u)
                ? min(d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF], cap_b) : 0u;
        }
    }
    for (uint k = tid; k < kb; k += tg_size) {
        uint mh_k = scar_core_qw4_sc_meta_kv_off(hkv, k, kb);
        s_bpref[k + 1u] = min(d_sc_meta[mh_k + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_bpref[0] = 0u;
        for (uint k = 0u; k < kb; ++k) s_bpref[k + 1u] += s_bpref[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nb >= 2u) {
        for (uint b = 0u; b < nb; ++b) rval_now += s_brval[b];
        rval_now = min(rval_now, rl);
    }
    uint bcnt = min(s_bpref[kb], bmax);
    out_rval_now     = rval_now;
    out_bcnt         = bcnt;
    out_bio_all_full = (scar_core_qw4_biorth_all_full(bcnt, kb, b_sub) != 0);
}

/* Kernel QW4-6p (Wave 2H-1/2I-1/2I-2): In-Place GQA-8 simdgroup_matrix<half,8,8> Block Score Precompute
 * (Grid = (n_kv, max(ceil((rl + bmax)/32), 1), 1), tg_size = 128, ~26.9 KiB TG SRAM <= 32 KiB on Apple AGX).
 * Reads pre-rotated Q_rot [t_blk * n_q * hd] from d_work_d (and optional pre-quantized [q_meta | q_f16] from dead d_work_e + o0_off
 * when SCAR_QW4_SC_CTRL_Q_PRE_F16 is set: 0 redundant Q scans, half4 d0+=128 tile loads cutting barriers -75% for hd<=256 & hd%4==0!),
 * caches the 32-key K tile ONCE in s_k_cache[32][264] for hd <= 256 (1x K DRAM read across all Q blocks, zero Pass-1/ldexp on
 * RING_FP16/BIORTH_FP16; streams [0..31] slices when hd > 256), enforces exact two-sided Law-7 Holder + AGX-FTZ subnormal guards
 * with exact 2^E fallback, and zeroes d_sc_dirty_log at (hkv==0, k_tile==0) BEFORE n_pre==0 early exit. */
kernel void k_qw4_scache_score_precomp(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device const float* q_rot           [[buffer(1)]], /* [t_blk * n_q * hd] pre-rotated SO(2) in d_work_d */
    device const float* ring_k          [[buffer(2)]], /* [ring_len * kv_in_dim] (FP32 or FP16) */
    device const float* biorth_k        [[buffer(3)]], /* [n_kv * biorth_slots * head_dim] unit SO(2)-rotated */
    device const uint*  d_sc_meta       [[buffer(4)]],
    device atomic_uint* ring_attn_q15   [[buffer(5)]], /* for kvexp_off when ring_fp16 */
    device float*       d_sc_pre_scores [[buffer(6)]], /* [(SCAR_QW4_SC_PRE_BLK + 1) * n_q * (rl + bmax + sink_len)] */
    device uint*        d_sc_dirty_log  [[buffer(7)]], /* [ring_words + n_kv * biorth_words] */
    device const uint*  biorth_knorm    [[buffer(8)]], /* [n_kv * biorth_slots] packed 32-bit 2^E ||k_rot||_2 */
    device const uint*  q_pre_f16       [[buffer(9)]], /* Wave 2I-2: optional [q_meta(2*u32/head) | q_f16(hd*half/head)] in dead d_work_e + o0_off */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size    = tg_size2.x;
    uint hkv        = tg_pos.x;
    uint k_tile_idx = tg_pos.y;
    uint n_kv       = max(sp.n_kv_heads, 1u);
    uint n_q        = max(sp.n_q_heads, 1u);
    uint t_blk      = min(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), (uint)SCAR_QW4_SC_PRE_BLK);
    if (hkv >= n_kv || t_blk == 0u) return;

    uint rl       = min(max(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    uint bmax     = min(max(sp.biorth_slots, 1u), SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint sink_len = min(sp.sink_len, min(SCAR_QW4_MAX_SINK_LEN, rl));
    if (hkv == 0u && k_tile_idx == 0u) {
        uint dwords = scar_core_qw4_sc_dirty_log_words(rl, n_kv, bmax);
        for (uint w = tid; w < dwords; w += tg_size) d_sc_dirty_log[w] = 0u;
    }

    uint hd       = min(max(sp.head_dim, 1u), SCAR_QW4_MAX_HEAD_DIM);
    uint kv_dim   = sp.kv_in_dim;
    uint gqa_rep  = max(n_q / n_kv, 1u);
    uint nb       = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint kb       = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint b_sub    = min(max(bmax / kb, 1u), SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    uint rmask    = scar_core_qw4_bank_cfg_read_mask(sp.bank_cfg);
    bool is_fp16  = (scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags) != 0);
    bool is_bfp16 = (scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags) != 0);
    bool has_tag  = (scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags) != 0);
    bool is_el    = (scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags) != 0);
    int  has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el ? 1 : 0);
    uint kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag ? 1 : 0);

    threadgroup uint  s_boff[SCAR_QW4_MAX_RING_BANKS];
    threadgroup uint  s_brval[SCAR_QW4_MAX_RING_BANKS];
    threadgroup uint  s_bpref[SCAR_QW4_MAX_BIORTH_BUCKETS + 1u];

    uint rval_now = 0u;
    uint bcnt     = 0u;
    bool bio_all_full = false;
    msl_qw4_scache_load_meta_prefix(nb, kb, b_sub, rl, bmax, n_kv, hkv, rmask,
                                    d_sc_meta, s_boff, s_brval, s_bpref, tid, tg_size,
                                    rval_now, bcnt, bio_all_full);
    uint n_pre = rval_now + bcnt;
    uint k0 = k_tile_idx * SCAR_QW4_SC_PRE_SGM_K_TILE;
    if (k0 >= n_pre) return;
    uint k_cnt = min((uint)SCAR_QW4_SC_PRE_SGM_K_TILE, n_pre - k0);

    threadgroup uint  s_pslot[32];
    threadgroup uint  s_ksrc[32];
    threadgroup uchar s_k_is_bio[32];
    threadgroup int   s_k_extra_e[32];
    threadgroup uint  s_k_knorm[32];

    ulong kv_hoff = ulong(hkv) * ulong(hd);
    ulong b_sbase = ulong(hkv) * ulong(bmax);
    ulong b_vbase = b_sbase * ulong(hd);
    device const float*  bk_h   = biorth_k + b_vbase;
    device const ushort* bk_u16 = reinterpret_cast<device const ushort*>(biorth_k) + b_vbase;
    device const ushort* rk_u16 = reinterpret_cast<device const ushort*>(ring_k);
    device const uint*   bke_h  = is_bfp16
        ? (biorth_knorm + ulong(scar_core_qw4_biorth_bkvexp_off(n_kv, bmax)) + b_sbase) : nullptr;
    ulong slot_stride = ulong(rl + bmax + sink_len);

    const bool chunk_en = (scar_core_qw4_sc_pre_ctrl_chunk(sp.bank_ctrl_flags) != 0);
    for (uint ki = tid; ki < k_cnt; ki += tg_size) {
        uint idx = k0 + ki;
        if (idx < rval_now) {
            uint gs = msl_qw4_map_ring_slot(idx, nb, s_boff, s_brval);
            s_pslot[ki]    = chunk_en ? idx : gs;
            s_ksrc[ki]     = gs;
            s_k_is_bio[ki] = 0u;
            s_k_knorm[ki]  = 0u;
            if (is_fp16) {
                uint pk = atomic_load_explicit(&ring_attn_q15[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(gs)], memory_order_relaxed);
                s_k_extra_e[ki] = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
            } else {
                s_k_extra_e[ki] = 0;
            }
        } else {
            uint m_phys = msl_qw4_map_biorth_slot_pref(idx - rval_now, kb, b_sub, bio_all_full, s_bpref);
            s_pslot[ki]     = chunk_en ? idx : (rl + m_phys);
            s_ksrc[ki]      = m_phys;
            s_k_is_bio[ki]  = 1u;
            s_k_extra_e[ki] = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m_phys]) : 0;
            s_k_knorm[ki]   = biorth_knorm[b_sbase + ulong(m_phys)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ring_beta = (scar_core_isfinite_f32(sp.ring_beta) && sp.ring_beta > 0.0f)
        ? sp.ring_beta : SCAR_QW4_SCACHE_RING_BETA_F32;
    int isd_e = 0;
    float isd_m = msl_frexp_ieee_bits(as_type<uint>(ring_beta * rsqrt(float(hd))), isd_e);

    uint Q_M   = t_blk * gqa_rep;
    uint n_sg  = msl_num_simdgroups(tg_size);
    uint sg_id = tid >> 5u;
    uint lane  = tid & 31u;

#if (!defined(SCAR_MSL_ENABLE_SGM) || (SCAR_MSL_ENABLE_SGM != 0)) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230)
    /* Wave 2L-1: t_blk == 1 (B=1 decode 6p) routes to exact 0.0-ULP FP32 2^E cooperative SG path below (zero half MMA drift!). */
    if (tg_size == 128u && t_blk >= 2u) {
        constexpr uint K_CACHE_STRIDE = 264u; /* 264 halfs = 528 B (16B-aligned, 528 % 128 == 16 B bank-conflict-free) */
        constexpr uint Q_TILE_STRIDE  = 136u; /* 136 halfs = 272 B (16B-aligned, 272 % 128 == 16 B bank-conflict-free; cuts barriers -75% for hd<=256!) */
        static_assert(K_CACHE_STRIDE >= 256u && ((K_CACHE_STRIDE * sizeof(half)) & 15u) == 0u,
                      "s_k_cache row stride must hold 256 halfs with 16B alignment");
        static_assert(Q_TILE_STRIDE >= 128u && ((Q_TILE_STRIDE * sizeof(half)) & 15u) == 0u,
                      "u_sgm.Q row stride must hold 128 halfs with 16B alignment");
        alignas(16) threadgroup union {
            half  Q[32][Q_TILE_STRIDE]; /* 8,704 B */
            float out[32][32];          /* 4,096 B (disjoint lifetime after MMA loop!) */
        } u_sgm;
        alignas(16) threadgroup half s_k_cache[32][K_CACHE_STRIDE]; /* 16,896 B (~26.9 KiB total TG SRAM <= 32 KiB) */
        threadgroup int   s_k_exp[32];
        threadgroup uchar s_k_oob[32];
        threadgroup float s_k_sub[32];
        threadgroup float s_k_amax[32];
        threadgroup int   s_q_exp[32];
        threadgroup uchar s_q_oob[32];
        threadgroup float s_q_sub[32];
        threadgroup uint  s_q_row[32];

        const bool cache_k       = (hd <= 256u);
        const bool use_q_pre_f16 = (scar_core_qw4_bank_ctrl_q_pre_f16(sp.bank_ctrl_flags) != 0) &&
                                   (hd >= SCAR_QW4_Q_PRE_F16_MIN_HD);
        const bool fast_q128     = cache_k && use_q_pre_f16 && ((hd & 3u) == 0u);
        const uint hd_pad        = (hd + 31u) & ~31u;
        device const half* q_pre_h = use_q_pre_f16
            ? reinterpret_cast<device const half*>(q_pre_f16 + ulong(t_blk) * ulong(n_q) * 2UL) : nullptr;

        /* Pass 1: 1x DRAM preload into s_k_cache for hd <= 256 (both FP16 & FP32 K); zero Pass-1 DRAM read for FP16 K when hd > 256! */
        for (uint ki = sg_id; ki < 32u; ki += 4u) {
            if (ki >= k_cnt) {
                if (cache_k) {
                    for (uint d = lane; d < hd_pad; d += 32u) s_k_cache[ki][d] = half(0.0h);
                }
                continue;
            }
            bool is_bio   = (s_k_is_bio[ki] != 0u);
            uint ksrc     = s_ksrc[ki];
            bool k_is_f16 = ((!is_bio && is_fp16) || (is_bio && is_bfp16));
            if (k_is_f16) {
                if (cache_k) {
                    device const ushort* kh = is_bio
                        ? (bk_u16 + ulong(ksrc) * ulong(hd))
                        : (rk_u16 + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                    uint  h_amax_l = 0u;
                    float sub_l    = 0.0f;
                    for (uint d = lane; d < hd_pad; d += 32u) {
                        ushort h_raw = (d < hd) ? kh[d] : ushort(0u);
                        uint   h_mag = uint(h_raw & ushort(0x7FFFu));
                        s_k_cache[ki][d] = msl_qw4_f16_bits_to_half_finite(h_raw);
                        if (h_mag > 0u && h_mag < 0x7C00u) {
                            if (h_mag > h_amax_l) h_amax_l = h_mag;
                            if (h_mag < 0x0400u) sub_l += msl_qw4_f16_to_f32_finite(ushort(h_mag));
                        }
                    }
                    uint  h_amax = simd_max(h_amax_l);
                    float k_sub  = simd_sum(sub_l);
                    if (lane == 0u) {
                        s_k_exp[ki]  = 0;
                        s_k_oob[ki]  = 0u;
                        s_k_sub[ki]  = k_sub;
                        s_k_amax[ki] = (h_amax > 0u) ? msl_qw4_f16_to_f32_finite(ushort(h_amax)) : 0.0f;
                    }
                } else {
                    if (lane == 0u) {
                        s_k_exp[ki]  = 0;
                        s_k_oob[ki]  = 0u;
                        s_k_sub[ki]  = 0.0f;
                        s_k_amax[ki] = 0.0f;
                    }
                }
            } else {
                device const float* kf = is_bio
                    ? (bk_h + ulong(ksrc) * ulong(hd))
                    : (ring_k + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                if (cache_k) {
                    float r_k[8];
                    uint  amax_l = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint d = (j << 5u) + lane;
                        float rv = (d < hd) ? msl_sanitize_f32(kf[d]) : 0.0f;
                        r_k[j] = rv;
                        uint u = as_type<uint>(rv) & 0x7FFFFFFFu;
                        if (u > amax_l) amax_l = u;
                    }
                    uint amax_u = simd_max(amax_l);
                    int  ke     = 0;
                    uchar oob   = 0u;
                    if (amax_u != 0u) {
                        (void)msl_frexp_ieee_bits(amax_u, ke);
                        oob = (ke < -100 || ke > 100) ? 1u : 0u;
                    }
                    float sub_l = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint d = (j << 5u) + lane;
                        if (d < hd_pad) {
                            half kh_v = half(0.0h);
                            if (d < hd && oob == 0u) {
                                float raw   = r_k[j];
                                uint raw_ax = as_type<uint>(raw) & 0x7FFFFFFFu;
                                float ks    = msl_qw4_f32_scale_pow2_f32(raw, raw_ax, -ke);
                                kh_v        = half(ks);
                                sub_l      += msl_qw4_sgm_subhalf_err(raw_ax, ks);
                            }
                            s_k_cache[ki][d] = kh_v;
                        }
                    }
                    float k_sub = simd_sum(sub_l);
                    if (lane == 0u) {
                        s_k_exp[ki]  = ke;
                        s_k_oob[ki]  = oob;
                        s_k_sub[ki]  = k_sub;
                        s_k_amax[ki] = (amax_u != 0u) ? 1.0f : 0.0f;
                    }
                } else {
                    uint amax_l = 0u;
                    for (uint c = lane; c < hd; c += 32u) {
                        uint u = as_type<uint>(msl_sanitize_f32(kf[c])) & 0x7FFFFFFFu;
                        if (u > amax_l) amax_l = u;
                    }
                    uint amax_u = simd_max(amax_l);
                    if (lane == 0u) {
                        if (amax_u == 0u) {
                            s_k_exp[ki]  = 0;
                            s_k_oob[ki]  = 0u;
                            s_k_amax[ki] = 0.0f;
                        } else {
                            int ke = 0;
                            (void)msl_frexp_ieee_bits(amax_u, ke);
                            s_k_exp[ki]  = ke;
                            s_k_oob[ki]  = (ke < -100 || ke > 100) ? 1u : 0u;
                            s_k_amax[ki] = 1.0f;
                        }
                        s_k_sub[ki] = 0.0f;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_t = (sg_id & 1u) * 16u;

        /* Pass 2: Tile Q_M = t_blk * gqa_rep in 32-query blocks against cached/streamed 32-key tile via 4-SG MMA */
        for (uint q0 = 0u; q0 < Q_M; q0 += 32u) {
            uint q_cnt = min(32u, Q_M - q0);

            /* 2a. Hoist q_row once per q0; when use_q_pre_f16 load precomputed (q_exp, q_oob, q_sub) in 1 step (0 Q scan!) */
            if (tid < q_cnt) {
                uint q_lin = q0 + tid;
                uint sb    = q_lin / gqa_rep;
                uint hq    = hkv * gqa_rep + (q_lin - sb * gqa_rep);
                uint q_row = sb * n_q + hq;
                s_q_row[tid] = q_row;
                if (use_q_pre_f16) {
                    uint pk = q_pre_f16[ulong(q_row) * 2UL + 0UL];
                    s_q_exp[tid] = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
                    s_q_oob[tid] = uchar(scar_core_qw4_ring_fp16_unpack_v_exp(pk) != 0 ? 1u : 0u);
                    s_q_sub[tid] = as_type<float>(q_pre_f16[ulong(q_row) * 2UL + 1UL]);
                }
            }
            if (!use_q_pre_f16) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint qi = sg_id; qi < q_cnt; qi += 4u) {
                    device const float* qp = q_rot + ulong(s_q_row[qi]) * ulong(hd);
                    uint amax_l = 0u;
                    for (uint c = lane; c < hd; c += 32u) {
                        uint u = as_type<uint>(msl_sanitize_f32(qp[c])) & 0x7FFFFFFFu;
                        if (u > amax_l) amax_l = u;
                    }
                    uint amax_u = simd_max(amax_l);
                    if (lane == 0u) {
                        if (amax_u == 0u) {
                            s_q_exp[qi] = 0;
                            s_q_oob[qi] = 0u;
                        } else {
                            int qe = 0;
                            (void)msl_frexp_ieee_bits(amax_u, qe);
                            s_q_exp[qi] = qe;
                            s_q_oob[qi] = (qe < -100 || qe > 100) ? 1u : 0u;
                        }
                        s_q_sub[qi] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            if (fast_q128) {
                /* Wave 2I-2 Fast Path: hd <= 256, hd % 4 == 0, K cached in s_k_cache, Q pre-quantized in q_pre_h:
                 * 1x half4 load/thread covers 128 cols -> 2 iterations & 4 barriers per q0 for hd=256 (-75% barriers!). */
                uint c4 = lane << 2u;
                for (uint d0 = 0u; d0 < hd; d0 += 128u) {
                    uint d = d0 + c4;
                    bool d_in4 = (d < hd);
                    for (uint qi = sg_id; qi < 32u; qi += 4u) {
                        half4 qv = half4(0.0h);
                        if (qi < q_cnt && d_in4 && s_q_oob[qi] == 0u) {
                            device const half* qrow_h = q_pre_h + ulong(s_q_row[qi]) * ulong(hd);
                            qv = *reinterpret_cast<device const half4*>(qrow_h + ulong(d));
                        }
                        *reinterpret_cast<threadgroup half4*>(&u_sgm.Q[qi][c4]) = qv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint d_lim = min(128u, hd - d0);
                    threadgroup const half* k_ptr = &s_k_cache[0][0] + ulong(d0);
                    for (uint k_off = 0u; k_off < d_lim; k_off += 8u) {
                        msl_qw4_sgm_mma_step<2u, 2u>(&u_sgm.Q[0][0], k_ptr, sg_r, sg_t, k_off,
                                                     ulong(Q_TILE_STRIDE), ulong(K_CACHE_STRIDE), acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (uint d0 = 0u; d0 < hd; d0 += 32u) {
                    uint d = d0 + lane;
                    bool d_in = (d < hd);

                    /* Load Q[32][32] from pre-quantized q_pre_h or on-the-fly FP32 q_rot */
                    if (use_q_pre_f16) {
                        for (uint qi = sg_id; qi < 32u; qi += 4u) {
                            half qh_v = (qi < q_cnt && d_in && s_q_oob[qi] == 0u)
                                ? q_pre_h[ulong(s_q_row[qi]) * ulong(hd) + ulong(d)] : half(0.0h);
                            u_sgm.Q[qi][lane] = qh_v;
                        }
                    } else {
                        for (uint qi = sg_id; qi < 32u; qi += 4u) {
                            half qh_v = half(0.0h);
                            float err_q = 0.0f;
                            if (qi < q_cnt && d_in && s_q_oob[qi] == 0u) {
                                float raw   = msl_sanitize_f32(q_rot[ulong(s_q_row[qi]) * ulong(hd) + ulong(d)]);
                                uint raw_ax = as_type<uint>(raw) & 0x7FFFFFFFu;
                                float qs    = msl_qw4_f32_scale_pow2_f32(raw, raw_ax, -s_q_exp[qi]);
                                qh_v        = half(qs);
                                err_q       = msl_qw4_sgm_subhalf_err(raw_ax, qs);
                            }
                            u_sgm.Q[qi][lane] = qh_v;
                            if (qi < q_cnt) {
                                float r_err = simd_sum(err_q);
                                if (lane == 0u) s_q_sub[qi] += r_err;
                            }
                        }
                    }

                    /* Streaming K[32][32] into s_k_cache[ki][0..31] ONLY when hd > 256 (0 DRAM reads when hd <= 256!) */
                    if (!cache_k) {
                        for (uint ki = sg_id; ki < 32u; ki += 4u) {
                            half  kh_v    = half(0.0h);
                            float err_k   = 0.0f;
                            uint  h_mag_l = 0u;
                            bool  is_bio  = (ki < k_cnt) && (s_k_is_bio[ki] != 0u);
                            bool  k_f16   = (ki < k_cnt) && ((!is_bio && is_fp16) || (is_bio && is_bfp16));
                            if (ki < k_cnt && d_in && s_k_oob[ki] == 0u) {
                                uint ksrc = s_ksrc[ki];
                                if (k_f16) {
                                    ushort h_raw = is_bio
                                        ? bk_u16[ulong(ksrc) * ulong(hd) + ulong(d)]
                                        : rk_u16[ulong(ksrc) * ulong(kv_dim) + kv_hoff + ulong(d)];
                                    uint h_mag = uint(h_raw & ushort(0x7FFFu));
                                    kh_v = msl_qw4_f16_bits_to_half_finite(h_raw);
                                    if (q0 == 0u && h_mag > 0u && h_mag < 0x7C00u) {
                                        h_mag_l = h_mag;
                                        if (h_mag < 0x0400u) err_k = msl_qw4_f16_to_f32_finite(ushort(h_mag));
                                    }
                                } else {
                                    float raw = is_bio
                                        ? msl_sanitize_f32(bk_h[ulong(ksrc) * ulong(hd) + ulong(d)])
                                        : msl_sanitize_f32(ring_k[ulong(ksrc) * ulong(kv_dim) + kv_hoff + ulong(d)]);
                                    uint raw_ax = as_type<uint>(raw) & 0x7FFFFFFFu;
                                    float ks    = msl_qw4_f32_scale_pow2_f32(raw, raw_ax, -s_k_exp[ki]);
                                    kh_v        = half(ks);
                                    if (q0 == 0u) err_k = msl_qw4_sgm_subhalf_err(raw_ax, ks);
                                }
                            }
                            s_k_cache[ki][lane] = kh_v;
                            if (q0 == 0u && ki < k_cnt) {
                                float r_err = simd_sum(err_k);
                                uint  r_am  = simd_max(h_mag_l);
                                if (lane == 0u) {
                                    s_k_sub[ki] += r_err;
                                    if (k_f16 && r_am > 0u) {
                                        s_k_amax[ki] = max(s_k_amax[ki], msl_qw4_f16_to_f32_finite(ushort(r_am)));
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    threadgroup const half* k_ptr = cache_k ? (&s_k_cache[0][0] + ulong(d0)) : &s_k_cache[0][0];
                    for (uint k_off = 0u; k_off < 32u; k_off += 8u) {
                        msl_qw4_sgm_mma_step<2u, 2u>(&u_sgm.Q[0][0], k_ptr, sg_r, sg_t, k_off,
                                                     ulong(Q_TILE_STRIDE), ulong(K_CACHE_STRIDE), acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            /* Store 32x32 MMA tile into aliased u_sgm.out */
            msl_qw4_sgm_store<2u, 2u>(acc, &u_sgm.out[0][0], sg_r, sg_t, 32UL);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* Epilogue: 1 SG per query row, 32 lanes = 32 keys; zero-atomic exact 2^E fallback on cold pairs */
            for (uint qi = sg_id; qi < q_cnt; qi += 4u) {
                ulong q_row = ulong(s_q_row[qi]);
                ulong row_out_base = q_row * slot_stride;

                bool need_fb = false;
                if (lane < k_cnt) {
                    float dot_h    = u_sgm.out[qi][lane];
                    float k_am     = s_k_amax[lane];
                    float k_am_eff = max(k_am, 1.0f);
                    float q_term   = (k_am > 0.0f) ? (s_q_sub[qi] * k_am_eff) : 0.0f;
                    float sub_err  = q_term + s_k_sub[lane];
                    float abs_dh   = fabs(dot_h);
                    need_fb = (s_q_oob[qi] != 0u) || (s_k_oob[lane] != 0u) ||
                              !scar_core_isfinite_f32(dot_h) ||
                              ((sub_err > 0.0f) && (sub_err > 1.0e-4f * max(abs_dh, 1.0e-7f * k_am_eff) || abs_dh < 1.0e-5f * k_am_eff));
                    if (!need_fb) {
                        int tot_e = s_q_exp[qi] + s_k_exp[lane];
                        float sc_v = (s_k_is_bio[lane] != 0u)
                            ? msl_qw4_scale_dot_2e_knorm_f32(dot_h, tot_e, s_k_extra_e[lane], s_k_knorm[lane], isd_m, isd_e)
                            : msl_qw4_scale_dot_2e_f32(dot_h, tot_e, s_k_extra_e[lane], isd_m, isd_e);
                        d_sc_pre_scores[row_out_base + ulong(s_pslot[lane])] = sc_v;
                    }
                }
                uint fb_mask = simd_or((lane < k_cnt && need_fb) ? (1u << lane) : 0u);
                if (fb_mask != 0u) {
                    device const float* qp = q_rot + q_row * ulong(hd);
                    while (fb_mask != 0u) {
                        uint fk = ctz(fb_mask);
                        fb_mask &= (fb_mask - 1u);
                        bool is_bio = (s_k_is_bio[fk] != 0u);
                        uint ksrc   = s_ksrc[fk];
                        float dot_s = 0.0f;
                        int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                        if ((!is_bio && is_fp16) || (is_bio && is_bfp16)) {
                            device const ushort* kh = is_bio
                                ? (bk_u16 + ulong(ksrc) * ulong(hd))
                                : (rk_u16 + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                            msl_qw4_simd32_dot_2e_exact_f16_generic(qp, kh, hd, lane, dot_s, max_ep);
                        } else {
                            device const float* kf = is_bio
                                ? (bk_h + ulong(ksrc) * ulong(hd))
                                : (ring_k + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                            msl_qw4_simd32_dot_2e_exact_generic(qp, kf, hd, lane, dot_s, max_ep);
                        }
                        if (lane == 0u) {
                            float sc_v = is_bio
                                ? msl_qw4_scale_dot_2e_knorm_f32(dot_s, max_ep, s_k_extra_e[fk], s_k_knorm[fk], isd_m, isd_e)
                                : msl_qw4_scale_dot_2e_f32(dot_s, max_ep, s_k_extra_e[fk], isd_m, isd_e);
                            d_sc_pre_scores[row_out_base + ulong(s_pslot[fk])] = sc_v;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
#endif

    /* Law-3 / non-SGM fallback: exact 2^E cooperative SG dots across k_cnt x Q_M */
    if (sg_id < n_sg) {
        for (uint ki = sg_id; ki < k_cnt; ki += n_sg) {
            bool is_bio = (s_k_is_bio[ki] != 0u);
            uint ksrc   = s_ksrc[ki];
            uint p_slot = s_pslot[ki];
            for (uint q_lin = 0u; q_lin < Q_M; ++q_lin) {
                uint sb = q_lin / gqa_rep;
                uint hq = hkv * gqa_rep + (q_lin - sb * gqa_rep);
                device const float* qp = q_rot + (ulong(sb) * ulong(n_q) + ulong(hq)) * ulong(hd);
                float dot_s = 0.0f;
                int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                if ((!is_bio && is_fp16) || (is_bio && is_bfp16)) {
                    device const ushort* kh = is_bio
                        ? (bk_u16 + ulong(ksrc) * ulong(hd))
                        : (rk_u16 + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                    msl_qw4_simd32_dot_2e_tg_dev_f16(qp, kh, hd, lane, dot_s, max_ep);
                } else {
                    device const float* kf = is_bio
                        ? (bk_h + ulong(ksrc) * ulong(hd))
                        : (ring_k + ulong(ksrc) * ulong(kv_dim) + kv_hoff);
                    msl_qw4_simd32_dot_2e_tg_dev(qp, kf, hd, lane, dot_s, max_ep);
                }
                if (lane == 0u) {
                    float sc_v = is_bio
                        ? msl_qw4_scale_dot_2e_knorm_f32(dot_s, max_ep, s_k_extra_e[ki], s_k_knorm[ki], isd_m, isd_e)
                        : msl_qw4_scale_dot_2e_f32(dot_s, max_ep, s_k_extra_e[ki], isd_m, isd_e);
                    d_sc_pre_scores[(ulong(sb) * ulong(n_q) + ulong(hq)) * slot_stride + ulong(p_slot)] = sc_v;
                }
            }
        }
    }
}

/* Wave 2G-1/2H-1/2H-2 DRY: Unified Ring/Sink/Biorth(+FP16)/Intra-Chunk value element loader for 6c & 6c_chunk. */
inline float msl_qw4_scache_load_v_elem(
    uint j, uint c, uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub, bool bio_all_full,
    uint hd, uint kv_dim, ulong kv_hoff, uint rl, uint hkv, bool is_fp16, bool is_bfp16, uint kvexp_off,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    device const float* ring_v, device const ushort* rv_u16, device atomic_uint* ring_attn_q15,
    device const float* sink_v, device const float* bv_h, device const ushort* bv_u16,
    device const uint* bke_h, device const float* chunk_v_raw, thread int& out_v_exp
) {
    out_v_exp = 0;
    if (j < rval_now) {
        uint gs = msl_qw4_map_ring_slot(j, nb, s_boff, s_brval);
        if (!is_fp16) {
            return ring_v[ulong(gs) * ulong(kv_dim) + kv_hoff + ulong(c)];
        }
        uint pk = atomic_load_explicit(&ring_attn_q15[ulong(kvexp_off) + ulong(hkv) * ulong(rl) + ulong(gs)], memory_order_relaxed);
        out_v_exp = scar_core_qw4_ring_fp16_unpack_v_exp(pk);
        return msl_qw4_f16_to_f32_finite(rv_u16[ulong(gs) * ulong(kv_dim) + kv_hoff + ulong(c)]);
    }
    if (j < rval_now + sink_cnt) {
        return sink_v[ulong(j - rval_now) * ulong(kv_dim) + kv_hoff + ulong(c)];
    }
    if (j < rval_now + sink_cnt + bcnt) {
        uint m_phys = msl_qw4_map_biorth_slot_pref(j - rval_now - sink_cnt, kb, b_sub, bio_all_full, s_bpref);
        if (!is_bfp16) {
            return bv_h[ulong(m_phys) * ulong(hd) + ulong(c)];
        }
        out_v_exp = scar_core_qw4_ring_fp16_unpack_v_exp(bke_h[m_phys]);
        return msl_qw4_f16_to_f32_finite(bv_u16[ulong(m_phys) * ulong(hd) + ulong(c)]);
    }
    uint ic = j - (rval_now + sink_cnt + bcnt);
    return msl_sanitize_f32(chunk_v_raw[ulong(ic) * ulong(kv_dim) + kv_hoff + ulong(c)]);
}

/* Wave 2H-1/2H-2 DRY: Unified templated score reader for 6c (ChunkEn=false) and 100% read-only 6c_chunk (ChunkEn=true). */
template <bool ChunkEn>
inline float msl_qw4_scache_read_score(
    uint idx, bool pre_en, uint rval_now, uint sink_cnt, uint bcnt, uint rl, uint nb, uint kb, uint b_sub, bool bio_all_full,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    threadgroup const float* s_sink_scores, threadgroup const float* s_intra_scores,
    device const float* d_pre, device const float* d_work
) {
    if (!ChunkEn && !pre_en) return d_work[idx];
    if (idx < rval_now) {
        return d_pre[ChunkEn ? idx : msl_qw4_map_ring_slot(idx, nb, s_boff, s_brval)];
    }
    if (idx < rval_now + sink_cnt) {
        return s_sink_scores[idx - rval_now];
    }
    if (!ChunkEn || idx < rval_now + sink_cnt + bcnt) {
        return d_pre[ChunkEn ? (idx - sink_cnt) : (rl + msl_qw4_map_biorth_slot_pref(idx - rval_now - sink_cnt, kb, b_sub, bio_all_full, s_bpref))];
    }
    return s_intra_scores[idx - (rval_now + sink_cnt + bcnt)];
}

/* Wave 2H-2 DRY: Shared 1-pass (n_tot<=4352) / 2-pass exact active-set filter (4352 < n_tot <= 10312) loader for 6c & 6c_chunk. */
template <bool ChunkEn>
inline bool msl_qw4_scache_load_active_set(
    uint n_tot, bool pre_en, uint rval_now, uint sink_cnt, uint bcnt, uint rl, uint nb, uint kb, uint b_sub, bool bio_all_full,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    threadgroup const float* s_sink_scores, threadgroup const float* s_intra_scores,
    device const float* d_pre, device const float* d_work,
    threadgroup float* s_red, threadgroup uint* s_ured,
    uint tid, uint tg_size,
    thread float (&r_sc)[17], thread ushort (&r_idx)[17],
    thread uint& out_my_cnt, thread uint& out_n_u, thread float& out_zmax
) {
    uint my_cnt = 0u;
    if (tg_size == 256u && n_tot <= 17u * 256u) {
        uint n_u = (n_tot + 255u) >> 8u;
        float lmax = -SCAR_FLT_MAX_F32;
        for (uint u = 0u; u < n_u; ++u) {
            uint idx = u * 256u + tid;
            if (idx < n_tot) {
                float z = msl_sanitize_f32(msl_qw4_scache_read_score<ChunkEn>(
                    idx, pre_en, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                    s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, d_work));
                if (z > lmax) lmax = z;
                r_sc[my_cnt]  = z;
                r_idx[my_cnt] = ushort(idx);
                my_cnt++;
            }
        }
        out_zmax   = msl_tg_reduce_max(lmax, s_red, tid, 256u);
        out_my_cnt = my_cnt;
        out_n_u    = n_u;
        return true;
    }
    float lmax = -SCAR_FLT_MAX_F32;
    for (uint idx = tid; idx < n_tot; idx += tg_size) {
        float z = msl_sanitize_f32(msl_qw4_scache_read_score<ChunkEn>(
            idx, pre_en, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
            s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, d_work));
        if (z > lmax) lmax = z;
    }
    float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
    out_zmax = zmax;
    if (tg_size == 256u) {
        uint my_ovf = 0u;
        for (uint idx = tid; idx < n_tot; idx += 256u) {
            float z = msl_sanitize_f32(msl_qw4_scache_read_score<ChunkEn>(
                idx, pre_en, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, d_work));
            if (z == zmax || (z - zmax) >= -SCAR_QW4_SAMP_FILTER_MARGIN_F32) {
                if (my_cnt < 17u) {
                    r_sc[my_cnt]  = z;
                    r_idx[my_cnt] = ushort(idx);
                    my_cnt++;
                } else {
                    my_ovf = 1u;
                }
            }
        }
        if (msl_tg_reduce_max_uint(my_ovf, s_ured, tid, 256u) == 0u) {
            out_my_cnt = my_cnt;
            out_n_u    = msl_tg_reduce_max_uint(my_cnt, s_ured, tid, 256u);
            return true;
        }
    }
    out_my_cnt = 0u;
    out_n_u    = 0u;
    return false;
}

/* Wave 2H-1/2H-2/2M-2 DRY: Single-source non-local Q15 attention reinforcement update (ring, biorth & intra-chunk [0..sb-1]!). */
inline void msl_qw4_scache_add_q15_slot(
    uint j, float pr, uint q15_unit, uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub,
    bool bio_all_full, uint rl, uint hkv, uint bmax, int has_birth, uint birth_off, uint step_idx, uint cur_slot,
    uint ring_age_extra, uint sb_chunk,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    device atomic_uint* ring_attn_q15, device atomic_uint* biorth_attn_q15, device atomic_uint* d_intra_q15
) {
    uint qv = scar_core_qw4_prob_to_q15_u32(pr, q15_unit);
    if (qv == 0u) return;
    if (j < rval_now) {
        uint gs = msl_qw4_map_ring_slot(j, nb, s_boff, s_brval);
        uint ring_age = (has_birth != 0)
            ? scar_core_qw4_ring_birth_age_u32(step_idx, atomic_load_explicit(&ring_attn_q15[ulong(birth_off) + ulong(gs)], memory_order_relaxed))
            : (scar_core_qw4_ring_age_u32(cur_slot, gs, rl) + ring_age_extra);
        uint q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, ring_age);
        if (q_scaled > 0u) {
            msl_atomic_sat_add_q15_u32(&ring_attn_q15[ulong(hkv) * ulong(rl) + ulong(gs)], q_scaled);
        }
    } else if (j >= rval_now + sink_cnt && j < rval_now + sink_cnt + bcnt) {
        uint m_phys = msl_qw4_map_biorth_slot_pref(j - (rval_now + sink_cnt), kb, b_sub, bio_all_full, s_bpref);
        msl_atomic_sat_add_q15_u32(&biorth_attn_q15[ulong(hkv) * ulong(bmax) + ulong(m_phys)], qv);
    } else if (d_intra_q15 != nullptr && j >= rval_now + sink_cnt + bcnt) {
        uint u = j - (rval_now + sink_cnt + bcnt);
        if (u < sb_chunk && u < (uint)SCAR_QW4_SC_PRE_BLK) {
            uint q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, sb_chunk - u);
            if (q_scaled > 0u) {
                msl_atomic_sat_add_q15_u32(&d_intra_q15[ulong(hkv) * ulong(SCAR_QW4_SC_PRE_BLK) + ulong(u)], q_scaled);
            }
        }
    }
}

/* Wave 2H-1/2H-2 DRY: Single-source fast-normal tiled V accumulation with per-channel Law-7 2^E mask (shared by 6c & 6c_chunk). */
inline void msl_qw4_scache_accum_cand_tile(
    uint cnt, threadgroup const ushort* s_cand_idx, threadgroup const float* s_cand_val,
    device float* yh, threadgroup atomic_uint* s_v_slow_mask,
    uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub, bool bio_all_full,
    uint hd, uint kv_dim, ulong kv_hoff, uint rl, uint hkv, bool is_fp16, bool is_bfp16, uint kvexp_off,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    device const float* ring_v, device const ushort* rv_u16, device atomic_uint* ring_attn_q15,
    device const float* sink_v, device const float* bv_h, device const ushort* bv_u16,
    device const uint* bke_h, device const float* chunk_v_raw, uint tid, uint tg_size
) {
    for (uint c = tid; c < hd; c += tg_size) {
        if ((atomic_load_explicit(&s_v_slow_mask[c >> 5u], memory_order_relaxed) & (1u << (c & 31u))) != 0u) continue;
        float y_cur = yh[c];
        bool  v_ok  = true;
        for (uint k = 0u; k < cnt; ++k) {
            uint  j  = uint(s_cand_idx[k]);
            float pr = s_cand_val[k];
            int v_exp = 0;
            float vv = msl_qw4_scache_load_v_elem(j, c, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                                  hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                                  ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, chunk_v_raw, v_exp);
            float v_scale = msl_qw4_fp16_fast_scale_f32(true, v_exp);
            if (v_scale != 0.0f) {
                float v_eff = (v_exp == 0) ? vv : (vv * v_scale);
                if (msl_qw4_f32x4_is_fast_normal(float4(pr, vv, v_eff, y_cur))) {
                    y_cur += pr * v_eff;
                    if (scar_core_isfinite_f32(y_cur)) continue;
                }
            }
            v_ok = false;
            break;
        }
        if (v_ok) {
            yh[c] = msl_sanitize_f32(y_cur);
        } else {
            atomic_fetch_or_explicit(&s_v_slow_mask[c >> 5u], (1u << (c & 31u)), memory_order_relaxed);
        }
    }
}

/* Wave 2H-1/2H-2 DRY: Single-source cold Law-7 2^E fallback V accumulation over d_work[0..n_tot) for marked channels in 6c. */
inline void msl_qw4_scache_accum_slow_v_2e(
    uint n_tot, device const float* d_work, device float* yh, threadgroup atomic_uint* s_v_slow_mask,
    uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub, bool bio_all_full,
    uint hd, uint kv_dim, ulong kv_hoff, uint rl, uint hkv, bool is_fp16, bool is_bfp16, uint kvexp_off,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    device const float* ring_v, device const ushort* rv_u16, device atomic_uint* ring_attn_q15,
    device const float* sink_v, device const float* bv_h, device const ushort* bv_u16,
    device const uint* bke_h, device const float* chunk_v_raw, uint tid, uint tg_size
) {
    for (uint c = tid; c < hd; c += tg_size) {
        if ((atomic_load_explicit(&s_v_slow_mask[c >> 5u], memory_order_relaxed) & (1u << (c & 31u))) != 0u) {
            float ym = 0.0f;
            int   ye = 0;
            for (uint j = 0u; j < n_tot; ++j) {
                float pr = d_work[j];
                if (!(pr > 0.0f)) continue;
                int v_exp = 0;
                float vv = msl_qw4_scache_load_v_elem(j, c, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                                      hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                                      ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, chunk_v_raw, v_exp);
                scar_core_fma_2e_bits_exp(as_type<uint>(pr), as_type<uint>(vv), v_exp, &ym, &ye);
            }
            yh[c] = (ym != 0.0f) ? msl_ldexp_2e_ftz_safe(ym, ye) : 0.0f;
        }
    }
}

/* Wave 2H-2 DRY: Shared register-resident Tsallis-1.5 bisection + Q15 reinforcement + SIMD compaction + tiled V accum (6c & 6c_chunk). */
inline void msl_qw4_scache_reg_tsallis15_accum(
    thread float (&r_sc)[17], thread const ushort (&r_idx)[17],
    uint my_cnt, uint n_u, uint n_tot, float zmax, uint q15_unit,
    uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub, bool bio_all_full,
    uint hd, uint kv_dim, ulong kv_hoff, uint rl, uint hkv, uint bmax,
    bool is_fp16, bool is_bfp16, int has_birth, uint birth_off, uint kvexp_off,
    uint step_eff, uint cur_slot_eff, uint ring_age_extra, uint sb_chunk,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    threadgroup float* s_red, threadgroup uint* s_ured,
    threadgroup ushort* s_cand_idx, threadgroup float* s_cand_val, threadgroup atomic_uint* s_v_slow_mask,
    device const float* ring_v, device const ushort* rv_u16, device atomic_uint* ring_attn_q15,
    device const float* sink_v, device const float* bv_h, device const ushort* bv_u16,
    device const uint* bke_h, device atomic_uint* biorth_attn_q15, device atomic_uint* d_intra_q15,
    device const float* chunk_v_raw,
    device float* yh, uint tid, uint lane, uint sg_id,
    thread float& out_tau, thread float& out_inv_p, thread float& out_uval, thread bool& out_use_tie,
    thread float& out_p_ns, thread float& out_p_ns_32
) {
    float lo = SCAR_TSALLIS15_LO_F32;
    float hi = scar_core_tsallis15_hi_f32(n_tot);
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F32; ++it) {
        float mid = 0.5f * (lo + hi);
        float lp  = 0.0f;
        for (uint u = 0u; u < my_cnt; ++u) {
            float z = max(r_sc[u] - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
            float d = 0.5f * (z - mid);
            if (d > 0.0f) lp += d * d;
        }
        if (msl_tg_reduce_sum(lp, s_red, tid, 256u) > 1.0f) lo = mid;
        else                                                hi = mid;
    }
    float tau = 0.5f * (lo + hi);

    float lp_tot = 0.0f;
    float l_tie  = 0.0f;
    uint  tie_m  = 0u;
    for (uint u = 0u; u < my_cnt; ++u) {
        float raw_z = r_sc[u];
        if (raw_z == zmax) { l_tie += 1.0f; tie_m |= (1u << u); }
        float z = max(raw_z - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
        float d = 0.5f * (z - tau);
        float p = (d > 0.0f) ? (d * d) : 0.0f;
        r_sc[u] = p;
        lp_tot += p;
    }
    float p_tot   = msl_tg_reduce_sum(lp_tot, s_red, tid, 256u);
    float l_pns   = 0.0f;
    float l_pns32 = 0.0f;
    bool  use_tie = !(p_tot > SCAR_TSALLIS15_PSUM_EPS_F32);
    float inv_p   = use_tie ? 0.0f : (1.0f / p_tot);
    float uval    = 0.0f;
    if (!use_tie) {
        for (uint u = 0u; u < my_cnt; ++u) {
            float p = r_sc[u] * inv_p;
            r_sc[u] = p;
            if (p > 0.0f) {
                uint sidx = uint(r_idx[u]);
                if (sidx < rval_now || sidx >= rval_now + sink_cnt) {
                    l_pns   += p;
                    l_pns32 += p * sqrt(p);
                }
                msl_qw4_scache_add_q15_slot(sidx, p, q15_unit, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                                            rl, hkv, bmax, has_birth, birth_off, step_eff, cur_slot_eff, ring_age_extra, sb_chunk,
                                            s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, d_intra_q15);
            }
        }
    } else {
        float n_tie = msl_tg_reduce_sum(l_tie, s_red, tid, 256u);
        uval = 1.0f / ((n_tie > 0.0f) ? n_tie : float(n_tot));
        for (uint u = 0u; u < my_cnt; ++u) {
            float p = (n_tie <= 0.0f || (tie_m & (1u << u)) != 0u) ? uval : 0.0f;
            r_sc[u] = p;
            if (p > 0.0f) {
                uint sidx = uint(r_idx[u]);
                if (sidx < rval_now || sidx >= rval_now + sink_cnt) {
                    l_pns   += p;
                    l_pns32 += p * sqrt(p);
                }
                msl_qw4_scache_add_q15_slot(sidx, p, q15_unit, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                                            rl, hkv, bmax, has_birth, birth_off, step_eff, cur_slot_eff, ring_age_extra, sb_chunk,
                                            s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, d_intra_q15);
            }
        }
    }
    out_tau     = tau;
    out_inv_p   = inv_p;
    out_uval    = uval;
    out_use_tie = use_tie;
    out_p_ns    = msl_tg_reduce_sum(l_pns,   s_red, tid, 256u);
    out_p_ns_32 = msl_tg_reduce_sum(l_pns32, s_red, tid, 256u);

    uint buf_cnt = 0u;
    for (uint u = 0u; u < n_u; ++u) {
        float pr    = (u < my_cnt) ? r_sc[u] : 0.0f;
        uint  idx   = (u < my_cnt) ? uint(r_idx[u]) : 0u;
        uint  keep  = (pr > 0.0f) ? 1u : 0u;
        uint  sg_ex  = simd_prefix_exclusive_sum(keep);
        uint  sg_tot = simd_sum(keep);
        uint  bank   = (u & 1u) << 3u;
        if (lane == 0u) s_ured[bank + sg_id] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_base = 0u;
        for (uint s = 0u; s < sg_id; ++s) sg_base += s_ured[bank + s];
        uint win_tot = sg_base;
        for (uint s = sg_id; s < 8u; ++s) win_tot += s_ured[bank + s];
        if (win_tot == 0u) continue;

        uint pos = sg_base + sg_ex;
        if (buf_cnt + win_tot <= SCAR_QW4_SC_RECALL_FAST_CANDS) {
            if (keep != 0u) {
                s_cand_idx[buf_cnt + pos] = ushort(idx);
                s_cand_val[buf_cnt + pos] = pr;
            }
            buf_cnt += win_tot;
        } else {
            if (buf_cnt > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                msl_qw4_scache_accum_cand_tile(buf_cnt, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                               rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                               hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                               ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, chunk_v_raw, tid, 256u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf_cnt = 0u;
            }
            for (uint off = 0u; off < win_tot; off += SCAR_QW4_SC_RECALL_FAST_CANDS) {
                uint t_cnt_w = min((uint)SCAR_QW4_SC_RECALL_FAST_CANDS, win_tot - off);
                if (keep != 0u && pos >= off && pos < off + t_cnt_w) {
                    s_cand_idx[pos - off] = ushort(idx);
                    s_cand_val[pos - off] = pr;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                msl_qw4_scache_accum_cand_tile(t_cnt_w, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                               rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                               hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                               ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, chunk_v_raw, tid, 256u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (buf_cnt > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_qw4_scache_accum_cand_tile(buf_cnt, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                       rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                       hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                       ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, chunk_v_raw, tid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 2H-2/2J-1b DRY: Shared sink-excluded Tsallis-1.5 dispersion gated W_fast associative gist epilogue (6c & 6c_chunk). */
inline void msl_qw4_scache_apply_wfast_gist(
    uint evicted, float p_ns, float p_ns_32, uint hd, uint sub_d, uint blk_per_h, uint hkv,
    device const float* qh_raw, device const float* w_fast, device float* yh,
    threadgroup float* s_qtmp, threadgroup float* s_red, threadgroup uint* s_ured,
    uint tid, uint tg_size
) {
    if (evicted == 0u) return;
    float g_wf = scar_core_qw4_wfast_disp_gate_f32(p_ns, p_ns_32);
    if (!(g_wf > 0.0f)) return;
    uint one_u = as_type<uint>(1.0f);
    int wf_e = 0;
    float wf_m = msl_frexp_ieee_bits(as_type<uint>(g_wf), wf_e);
    for (uint c = tid; c < hd; c += tg_size) {
        s_qtmp[c] = msl_sanitize_f32(qh_raw[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool sg_ok = (tg_size >= 32u) && ((tg_size & 31u) == 0u);
    if (sg_ok) {
        uint sg_id = tid >> 5u;
        uint lane  = tid & 31u;
        uint n_sg  = tg_size >> 5u;
        for (uint bi = sg_id; bi < blk_per_h; bi += n_sg) {
            msl_qw4_simd32_unit_row_2e(s_qtmp + ulong(bi) * ulong(sub_d), sub_d, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint bi = 0u; bi < blk_per_h; ++bi) {
            (void)msl_qw4_unit_row_2e_generic<false>(s_qtmp + ulong(bi) * ulong(sub_d), sub_d, s_red, s_ured, tid, tg_size);
        }
    }
    /* Wave 2J-1a: Coalesced 16-lane half-warp W_fast float4 matvec (8x less L1/L2 traffic; Law-3 even-padded loop & strict 16-lane xor reduction!). */
    if (sg_ok && (sub_d & 3u) == 0u &&
        (ulong(w_fast) & 15UL) == 0UL && (ulong(s_qtmp) & 15UL) == 0UL) {
        uint h_id    = tid >> 4u;
        uint h_lane  = tid & 15u;
        uint n_hw    = tg_size >> 4u;
        uint n4      = sub_d >> 2u;
        uint hd_even = (hd + 1u) & ~1u;
        for (uint c = h_id; c < hd_even; c += n_hw) {
            bool c_valid = (c < hd);
            uint bi = c_valid ? (c / sub_d) : 0u;
            uint i  = c_valid ? (c - bi * sub_d) : 0u;
            uint b  = hkv * blk_per_h + bi;
            ulong w_off = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
            uint  q_off = bi * sub_d;
            float acc_f = 0.0f;
            uint  bad_l = 0u;
            if (c_valid) {
                device const float4* w4p = reinterpret_cast<device const float4*>(w_fast + w_off);
                for (uint j4 = h_lane; j4 < n4; j4 += 16u) {
                    float4 wv = w4p[j4];
                    float4 xv = float4(s_qtmp[q_off + j4 * 4u + 0u], s_qtmp[q_off + j4 * 4u + 1u],
                                       s_qtmp[q_off + j4 * 4u + 2u], s_qtmp[q_off + j4 * 4u + 3u]);
                    if (!msl_qw4_f32x4_is_fast_normal(wv) || !msl_qw4_f32x4_is_fast_normal(xv)) {
                        bad_l = 1u;
                    } else {
                        acc_f += dot(wv, xv);
                    }
                }
            }
            for (uint mask = 8u; mask >= 1u; mask >>= 1u) {
                acc_f += simd_shuffle_xor(acc_f, ushort(mask));
                bad_l |= simd_shuffle_xor(bad_l, ushort(mask));
            }
            if (h_lane == 0u && c_valid) {
                float y_cur = yh[c];
                if (bad_l == 0u && scar_core_isfinite_f32(acc_f) &&
                    msl_qw4_f32x4_is_fast_normal(float4(acc_f, g_wf, y_cur, 0.0f))) {
                    float y_out = y_cur + g_wf * acc_f;
                    if (scar_core_isfinite_f32(y_out)) {
                        yh[c] = msl_sanitize_f32(y_out);
                        continue;
                    }
                }
                float dm = 0.0f, dummy_f = 0.0f;
                int   de = 0;
                bool  fast_ok = false;
                msl_qw4_wfast_dot_2e(w_fast + w_off, s_qtmp + q_off, sub_d, dm, de, fast_ok, dummy_f);
                float ym = 0.0f;
                int   ye = 0;
                msl_qw4_fma_2e_bits(one_u, as_type<uint>(y_cur), ym, ye);
                if (dm != 0.0f) {
                    msl_add_scaled_2e_f32(ym, ye, dm * wf_m, de + wf_e, ym, ye);
                }
                yh[c] = (ym != 0.0f) ? msl_ldexp_2e_ftz_safe(ym, ye) : 0.0f;
            }
        }
        return;
    }
    for (uint c = tid; c < hd; c += tg_size) {
        uint bi = c / sub_d;
        uint i  = c - bi * sub_d;
        uint b  = hkv * blk_per_h + bi;
        ulong w_off = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
        uint q_off = bi * sub_d;
        float dm = 0.0f, acc_f = 0.0f;
        int   de = 0;
        bool  fast_ok = false;
        msl_qw4_wfast_dot_2e(w_fast + w_off, s_qtmp + q_off, sub_d, dm, de, fast_ok, acc_f);
        float y_cur = yh[c];
        if (fast_ok && msl_qw4_f32x4_is_fast_normal(float4(acc_f, g_wf, y_cur, 0.0f))) {
            float y_out = y_cur + g_wf * acc_f;
            if (scar_core_isfinite_f32(y_out)) {
                yh[c] = msl_sanitize_f32(y_out);
                continue;
            }
        }
        float ym = 0.0f;
        int   ye = 0;
        msl_qw4_fma_2e_bits(one_u, as_type<uint>(y_cur), ym, ye);
        if (dm != 0.0f) {
            msl_add_scaled_2e_f32(ym, ye, dm * wf_m, de + wf_e, ym, ye);
        }
        yh[c] = (ym != 0.0f) ? msl_ldexp_2e_ftz_safe(ym, ye) : 0.0f;
    }
}

/* Kernel QW4-6c: Wave 2H-1/2H-2 Multi-TG Streaming Joint Competitive Tsallis-1.5 Recall
 * (~5.74 KiB TG SRAM <= 8 KiB -> 4 TG/core on Apple AGX! Supports BIORTH_FP16, kb<=128, biorth<=8192 (n_tot<=10248) via
 *  zero-DRAM r_sc[17] + 2-pass exact active-set filter (z >= zmax - 2.0001f) + Law-3 uniform dense d_work fallback). */
kernel void k_qw4_scache_mh_recall(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device const float* q_raw           [[buffer(1)]],  /* [q_in_dim * (1 + has_q_gate)] */
    device const float* w_fast          [[buffer(2)]],  /* [h_kv_sub * sub_d * sub_d] */
    device const float* ring_k          [[buffer(3)]],  /* [ring_len * kv_in_dim] */
    device const float* ring_v          [[buffer(4)]],  /* [ring_len * kv_in_dim] */
    device const float* biorth_v        [[buffer(5)]],  /* [n_kv * biorth_slots * head_dim] (FP32 or FP16) */
    device const float* biorth_k        [[buffer(6)]],  /* [n_kv * biorth_slots * head_dim] unit SO(2)-rotated (FP32 or FP16) */
    device const uint*  d_sc_meta       [[buffer(7)]],  /* [8 + 4*n_kv*kb + ...] */
    device float*       y_sc            [[buffer(8)]],  /* [q_in_dim] */
    device const float* sink_k          [[buffer(9)]],  /* [max(sink_len,1) * kv_in_dim] */
    device const float* sink_v          [[buffer(10)]], /* [max(sink_len,1) * kv_in_dim] */
    device atomic_uint* ring_attn_q15   [[buffer(11)]], /* [n_kv * ring_len + aux] */
    device atomic_uint* biorth_attn_q15 [[buffer(12)]], /* [n_kv * biorth_slots] */
    device const float* hier_balls      [[buffer(13)]], /* Stage 2D-4 [n_kv * n_hblk * (hd + 4)] (or dummy) */
    device atomic_uint* d_hit_buf       [[buffer(14)]], /* Stage 2D-4 [4] @16B: [1]=hier_pruned_blocks */
    device float*       d_sc_pre_scores [[buffer(15)]], /* Wave 2H-1 RW [(SC_PRE_BLK + 1) or 1] * n_q * (rl + bmax + sink_len) */
    device const uint*  d_sc_dirty_log  [[buffer(16)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
    device const uint*  biorth_knorm    [[buffer(17)]], /* Wave 2H-1/2H-2 [n_kv * bmax] knorm (+ co-located bkvexp if BIORTH_FP16) */
    uint hq      [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint n_q = max(sp.n_q_heads, 1u);
    if (hq >= n_q) return;

    uint kv_dim   = sp.kv_in_dim;
    uint hd       = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_kv     = max(sp.n_kv_heads, 1u);
    uint gqa_rep  = max(n_q / n_kv, 1u);
    uint sub_d    = max(sp.sub_d, 1u);
    uint blk_per_h = max(hd / sub_d, 1u);
    uint rl       = min(max(sp.ring_len, 1u), (uint)SCAR_QW4_MAX_RING_LEN);
    uint bmax     = min(max(sp.biorth_slots, 1u), (uint)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint sink_len = min(sp.sink_len, min((uint)SCAR_QW4_MAX_SINK_LEN, rl));
    uint nb       = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint kb       = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint b_sub    = min(max(bmax / kb, 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    uint rmask    = scar_core_qw4_bank_cfg_read_mask(sp.bank_cfg);
    bool is_fp16  = (scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags) != 0);
    bool is_bfp16 = (scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags) != 0);
    bool has_tag  = (scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags) != 0);
    bool is_el    = (scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags) != 0);
    int  has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el ? 1 : 0);
    uint birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag ? 1 : 0);
    uint sink_cnt = min(d_sc_meta[2], sink_len);
    uint evicted  = d_sc_meta[4];
    uint rot_dim  = scar_core_qw4_so2_eff_dim(sp.so2_phase_dim, hd);
    uint q15_unit = scar_core_qw4_q15_unit_u32(gqa_rep);

    /* ~5.74 KiB TG SRAM (<= 8 KiB -> 4 TG/core occupancy on Apple AGX!) */
    alignas(16) threadgroup float s_qtmp[SCAR_QW4_MAX_HEAD_DIM];             /* 4,096 B */
    threadgroup ushort            s_cand_idx[SCAR_QW4_SC_RECALL_FAST_CANDS]; /* 128 B */
    threadgroup float             s_cand_val[SCAR_QW4_SC_RECALL_FAST_CANDS]; /* 256 B */
    threadgroup ushort            s_dirty_slots[2u * SCAR_QW4_SC_PRE_BLK];   /* 256 B */
    threadgroup float             s_sink_scores[SCAR_QW4_MAX_SINK_LEN];      /* 32 B */
    threadgroup float             s_red[32];                                 /* 128 B */
    threadgroup uint              s_ured[32];                                /* 128 B */
    threadgroup uint              s_boff[SCAR_QW4_MAX_RING_BANKS];           /* 32 B */
    threadgroup uint              s_brval[SCAR_QW4_MAX_RING_BANKS];          /* 32 B */
    threadgroup uint              s_bpref[SCAR_QW4_MAX_BIORTH_BUCKETS + 1u]; /* 516 B */
    threadgroup uchar             s_blk_elig[SCAR_QW4_HIER_MAX_BLOCKS];      /* 64 B */
    threadgroup uchar             s_blk_pruned[SCAR_QW4_HIER_MAX_BLOCKS];    /* 64 B */
    threadgroup uint              s_hier_meta[2];                            /* 8 B */
    threadgroup uint              s_dirty_cnt;                               /* 4 B */
    threadgroup uint              s_dirty_ovf;                               /* 4 B */
    threadgroup atomic_uint       s_v_slow_mask[32];                         /* 128 B */

    uint hkv = hq / gqa_rep;
    uint rval_now = 0u;
    uint bcnt     = 0u;
    bool bio_all_full = false;
    msl_qw4_scache_load_meta_prefix(nb, kb, b_sub, rl, bmax, n_kv, hkv, rmask,
                                    d_sc_meta, s_boff, s_brval, s_bpref, tid, tg_size,
                                    rval_now, bcnt, bio_all_full);
    uint n_tot = min(rval_now + sink_cnt + bcnt, (uint)SCAR_QW4_MAX_JOINT_SLOTS);

    device const float* qh = q_raw + ulong(hq) * ulong(hd);
    device float*       yh = y_sc  + ulong(hq) * ulong(hd);
    if (n_tot == 0u) {
        for (uint c = tid; c < hd; c += tg_size) yh[c] = 0.0f;
        return;
    }

    ulong kv_hoff = ulong(hkv) * ulong(hd);
    ulong b_sbase = ulong(hkv) * ulong(bmax);
    ulong b_vbase = b_sbase * ulong(hd);
    uint n_sg    = msl_num_simdgroups(tg_size);
    uint sg_id   = tid >> 5u;
    uint lane    = tid & 31u;

    for (uint c = tid; c < hd; c += tg_size) {
        s_qtmp[c] = msl_sanitize_f32(qh[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rot_dim >= 2u) {
        msl_qw4_so2_rotate_head_generic(s_qtmp, rot_dim, sp.step_idx, 0, sp.so2_base_freq, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_hblk   = (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE && n_tot > 1u)
        ? scar_core_qw4_hier_num_blocks(rl) : 0u;
    uint h_stride = scar_core_qw4_hier_ball_stride(hd);
    uint n_elig_blks = 0u;
    if (n_hblk > 0u) {
        if (tid == 0u) {
            uint ne = 0u;
            uint top_e = 0u;
            for (uint blk = 0u; blk < SCAR_QW4_HIER_MAX_BLOCKS; ++blk) {
                s_blk_elig[blk]   = 0u;
                s_blk_pruned[blk] = 0u;
            }
            device const float* h_balls = hier_balls + ulong(hkv) * ulong(n_hblk) * ulong(h_stride);
            for (uint blk = 0u; blk < n_hblk; ++blk) {
                if (h_balls[ulong(blk) * ulong(h_stride) + ulong(SCAR_QW4_HIER_BALL_VALID_OFF)] != 1.0f) continue;
                uint s_lo = blk << SCAR_QW4_HIER_BLOCK_SHIFT;
                uint s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
                bool inside = false;
                for (uint b = 0u; b < nb; ++b) {
                    if (s_lo >= s_boff[b] && s_hi <= s_boff[b] + s_brval[b]) { inside = true; break; }
                }
                if (inside) { s_blk_elig[blk] = 1u; top_e = blk; ne++; }
            }
            if (ne > 0u && ne * SCAR_QW4_HIER_BLOCK_SIZE == rval_now && sink_cnt == 0u && bcnt == 0u) {
                s_blk_elig[top_e] = 0u;
                ne--;
            }
            s_hier_meta[0] = ne;
            s_hier_meta[1] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n_elig_blks = s_hier_meta[0];
    }

    float ring_beta = (scar_core_isfinite_f32(sp.ring_beta) && sp.ring_beta > 0.0f)
        ? sp.ring_beta : SCAR_QW4_SCACHE_RING_BETA_F32;
    int isd_e = 0;
    float isd_m = msl_frexp_ieee_bits(as_type<uint>(ring_beta * rsqrt(float(hd))), isd_e);
    device const float*  bk_h   = biorth_k     + b_vbase;
    device const ushort* bk_u16 = reinterpret_cast<device const ushort*>(biorth_k) + b_vbase;
    device const uint*   bkn_h  = biorth_knorm + b_sbase;
    device const uint*   bke_h  = is_bfp16
        ? (biorth_knorm + ulong(scar_core_qw4_biorth_bkvexp_off(n_kv, bmax)) + b_sbase) : nullptr;

    ulong slot_stride = ulong(rl + bmax + sink_len);
    uint  pre_sub_b   = scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags);
    bool  pre_en      = (scar_core_qw4_sc_pre_ctrl_en(sp.bank_ctrl_flags) != 0) &&
                        (n_elig_blks == 0u) && (pre_sub_b < (uint)SCAR_QW4_SC_PRE_BLK);
    device float* d_pre  = d_sc_pre_scores + (ulong(pre_en ? pre_sub_b : 0u) * ulong(n_q) + ulong(hq)) * slot_stride;
    device float* d_work = d_sc_pre_scores + (ulong(pre_en ? SCAR_QW4_SC_PRE_BLK : 0u) * ulong(n_q) + ulong(hq)) * slot_stride;

    /* 1. Compute scores: either bitset-driven dirty patching on d_pre + sinks, OR full dense d_work eval */
    if (pre_en) {
        if (tid == 0u) {
            constexpr uint MAX_DIRTY = 2u * SCAR_QW4_SC_PRE_BLK;
            uint r_words = scar_core_qw4_sc_dirty_ring_words(rl);
            uint b_words = scar_core_qw4_sc_dirty_biorth_words(bmax);
            uint bio_off = r_words + hkv * b_words;
            uint cnt = 0u;
            uint ovf = 0u;
            for (uint w = 0u; w < r_words; ++w) {
                uint bits = d_sc_dirty_log[w];
                while (bits != 0u) {
                    uint b_i = ctz(bits);
                    bits &= (bits - 1u);
                    uint gs = (w << 5u) + b_i;
                    if (gs < rl) {
                        if (cnt < MAX_DIRTY) s_dirty_slots[cnt++] = ushort(gs);
                        else                 ovf = 1u;
                    }
                }
            }
            for (uint w = 0u; w < b_words; ++w) {
                uint bits = d_sc_dirty_log[bio_off + w];
                while (bits != 0u) {
                    uint b_i = ctz(bits);
                    bits &= (bits - 1u);
                    uint mp = (w << 5u) + b_i;
                    if (mp < bmax) {
                        if (cnt < MAX_DIRTY) s_dirty_slots[cnt++] = ushort(rl + mp);
                        else                 ovf = 1u;
                    }
                }
            }
            s_dirty_cnt = cnt;
            s_dirty_ovf = ovf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_dirty_ovf != 0u) {
            pre_en = false;
        } else {
            uint n_dirty = s_dirty_cnt;
            if (sg_id < n_sg) {
                for (uint d = sg_id; d < n_dirty; d += n_sg) {
                    uint p_slot = uint(s_dirty_slots[d]);
                    if (p_slot < rl) {
                        float sc_v = msl_qw4_ring_slot_score_sg(
                            s_qtmp, ring_k, ring_attn_q15, p_slot, hkv, hd, kv_dim, kv_hoff, rl, is_fp16, kvexp_off, isd_m, isd_e, lane);
                        if (lane == 0u) d_pre[p_slot] = sc_v;
                    } else {
                        uint m_phys = p_slot - rl;
                        float dot_s = 0.0f;
                        int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                        int   k_exp  = 0;
                        if (!is_bfp16) {
                            msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, bk_h + ulong(m_phys) * ulong(hd), hd, lane, dot_s, max_ep);
                        } else {
                            k_exp = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m_phys]);
                            msl_qw4_simd32_dot_2e_tg_dev_f16(s_qtmp, bk_u16 + ulong(m_phys) * ulong(hd), hd, lane, dot_s, max_ep);
                        }
                        if (lane == 0u) d_pre[p_slot] = msl_qw4_scale_dot_2e_knorm_f32(dot_s, max_ep, k_exp, bkn_h[m_phys], isd_m, isd_e);
                    }
                }
                for (uint s = sg_id; s < sink_cnt; s += n_sg) {
                    device const float* sk_p = sink_k + ulong(s) * ulong(kv_dim) + kv_hoff;
                    float dot_s = 0.0f;
                    int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, sk_p, hd, lane, dot_s, max_ep);
                    if (lane == 0u) s_sink_scores[s] = msl_qw4_scale_dot_2e_f32(dot_s, max_ep, 0, isd_m, isd_e);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    if (!pre_en) {
        if (sg_id < n_sg) {
            for (uint idx = sg_id; idx < n_tot; idx += n_sg) {
                if (idx < rval_now) {
                    uint gs = msl_qw4_map_ring_slot(idx, nb, s_boff, s_brval);
                    uint blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
                    if (n_elig_blks > 0u && blk < n_hblk && s_blk_elig[blk] != 0u) {
                        if (lane == 0u) d_work[idx] = -SCAR_FLT_MAX_F32;
                        continue;
                    }
                    float sc_v = msl_qw4_ring_slot_score_sg(
                        s_qtmp, ring_k, ring_attn_q15, gs, hkv, hd, kv_dim, kv_hoff, rl, is_fp16, kvexp_off, isd_m, isd_e, lane);
                    if (lane == 0u) d_work[idx] = sc_v;
                } else if (idx < rval_now + sink_cnt) {
                    device const float* kptr = sink_k + ulong(idx - rval_now) * ulong(kv_dim) + kv_hoff;
                    float dot_s = 0.0f;
                    int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, kptr, hd, lane, dot_s, max_ep);
                    if (lane == 0u) d_work[idx] = msl_qw4_scale_dot_2e_f32(dot_s, max_ep, 0, isd_m, isd_e);
                } else {
                    uint m_phys = msl_qw4_map_biorth_slot_pref(idx - rval_now - sink_cnt, kb, b_sub, bio_all_full, s_bpref);
                    float dot_s = 0.0f;
                    int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                    int   k_exp  = 0;
                    if (!is_bfp16) {
                        msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, bk_h + ulong(m_phys) * ulong(hd), hd, lane, dot_s, max_ep);
                    } else {
                        k_exp = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m_phys]);
                        msl_qw4_simd32_dot_2e_tg_dev_f16(s_qtmp, bk_u16 + ulong(m_phys) * ulong(hd), hd, lane, dot_s, max_ep);
                    }
                    if (lane == 0u) d_work[idx] = msl_qw4_scale_dot_2e_knorm_f32(dot_s, max_ep, k_exp, bkn_h[m_phys], isd_m, isd_e);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* Stage 2D-4: Stage-1 subset tau_sub lower bound + Cauchy-Schwarz block pruning + Stage-2 unpruned eval */
    bool have_exact_tau = false;
    float exact_zmax = 0.0f;
    float exact_tau_rel = 0.0f;
    if (n_elig_blks > 0u) {
        float lmax_e = -SCAR_FLT_MAX_F32;
        for (uint i = tid; i < n_tot; i += tg_size) {
            float z = msl_sanitize_f32(d_work[i]);
            if (z > lmax_e) lmax_e = z;
        }
        float zmax_eval = msl_tg_reduce_max(lmax_e, s_red, tid, tg_size);
        if (scar_core_isfinite_f32(zmax_eval) && zmax_eval > -SCAR_CS_SAT_CEIL_F32) {
            float tau_rel = msl_tsallis15_bisect_tau_generic(d_work, s_red, zmax_eval, n_tot, tid, tg_size);
            float tau_sub = zmax_eval + tau_rel;
            uint l_qr_u = 0u, l_qn_u = 0u;
            for (uint c = tid; c < hd; c += tg_size) {
                uint qu = as_type<uint>(s_qtmp[c]) & 0x7FFFFFFFu;
                if (c < rot_dim) { if (qu > l_qr_u) l_qr_u = qu; }
                else             { if (qu > l_qn_u) l_qn_u = qu; }
            }
            uint qr_u = msl_tg_reduce_max_uint(l_qr_u, s_ured, tid, tg_size);
            uint qn_u = msl_tg_reduce_max_uint(l_qn_u, s_ured, tid, tg_size);
            float q_rot_n = 0.0f, q_nope_n = 0.0f;
            if (qr_u > 0u) {
                int er = 0; (void)msl_frexp_ieee_bits(qr_u, er);
                float s2 = 0.0f;
                for (uint c = tid; c < rot_dim; c += tg_size) {
                    float v = msl_ldexp_2e_ftz_safe(s_qtmp[c], -er);
                    s2 += v * v;
                }
                float tot = msl_tg_reduce_sum(s2, s_red, tid, tg_size);
                q_rot_n = (tot > 0.0f && er < 126) ? msl_ldexp_2e_ftz_safe(sqrt(tot), er) : ((tot > 0.0f) ? 1.0e38f : 0.0f);
            }
            if (qn_u > 0u) {
                int en = 0; (void)msl_frexp_ieee_bits(qn_u, en);
                float s2 = 0.0f;
                for (uint c = rot_dim + tid; c < hd; c += tg_size) {
                    float v = msl_ldexp_2e_ftz_safe(s_qtmp[c], -en);
                    s2 += v * v;
                }
                float tot = msl_tg_reduce_sum(s2, s_red, tid, tg_size);
                q_nope_n = (tot > 0.0f && en < 126) ? msl_ldexp_2e_ftz_safe(sqrt(tot), en) : ((tot > 0.0f) ? 1.0e38f : 0.0f);
            }
            if (scar_core_isfinite_f32(tau_sub) && q_rot_n < SCAR_CS_SAT_CEIL_F32 && q_nope_n < SCAR_CS_SAT_CEIL_F32) {
                float rscale_f = ring_beta * rsqrt(float(hd));
                device const float* h_balls = hier_balls + ulong(hkv) * ulong(n_hblk) * ulong(h_stride);
                if (sg_id < n_sg) {
                    for (uint blk = sg_id; blk < n_hblk; blk += n_sg) {
                        if (s_blk_elig[blk] == 0u) continue;
                        device const float* ball = h_balls + ulong(blk) * ulong(h_stride);
                        float dot_s = 0.0f;
                        int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                        msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, ball + SCAR_QW4_HIER_BALL_META_FLOATS, hd, lane, dot_s, max_ep);
                        if (lane == 0u) {
                            float dot_f = 0.0f;
                            if (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dot_s != 0.0f) {
                                dot_f = (max_ep > 120) ? 1.0e38f : msl_ldexp_2e_ftz_safe(msl_sanitize_f32(dot_s), max_ep);
                            }
                            float ub = scar_core_cs_ball_upper_bound_f32(
                                dot_f, q_nope_n, ball[SCAR_QW4_HIER_BALL_R_NOPE_OFF],
                                q_rot_n, ball[SCAR_QW4_HIER_BALL_R_ROT_OFF],
                                ball[SCAR_QW4_HIER_BALL_CNORM_OFF], rscale_f);
                            if (scar_core_tsallis15_can_prune_f32(ub, tau_sub) != 0) s_blk_pruned[blk] = 1u;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint np = 0u;
                    for (uint blk = 0u; blk < n_hblk; ++blk) np += uint(s_blk_pruned[blk]);
                    s_hier_meta[1] = np;
                    if (np > 0u) {
                        atomic_fetch_add_explicit(&d_hit_buf[SCAR_QW4_HIT_BUF_PRUNED_OFF], np, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (s_hier_meta[1] == n_elig_blks) {
                    have_exact_tau = true;
                    exact_zmax     = zmax_eval;
                    exact_tau_rel  = tau_rel;
                }
            }
        }
        if (!have_exact_tau) {
            if (sg_id < n_sg) {
                for (uint idx = sg_id; idx < rval_now; idx += n_sg) {
                    uint gs = msl_qw4_map_ring_slot(idx, nb, s_boff, s_brval);
                    uint blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
                    if (blk >= n_hblk || s_blk_elig[blk] == 0u || s_blk_pruned[blk] != 0u) continue;
                    float sc_v = msl_qw4_ring_slot_score_sg(
                        s_qtmp, ring_k, ring_attn_q15, gs, hkv, hd, kv_dim, kv_hoff, rl, is_fp16, kvexp_off, isd_m, isd_e, lane);
                    if (lane == 0u) d_work[idx] = sc_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    /* 2 & 3. Zero-DRAM Register-Resident Exact Tsallis-1.5 (+ 2-Pass Active-Set Filter for 4352 < n_tot <= 10248) */
    uint rpos_next = d_sc_meta[0];
    if (rpos_next >= rl) rpos_next = rpos_next % rl;
    uint cur_slot = (rpos_next == 0u) ? (rl - 1u) : (rpos_next - 1u);
    device const float*  bv_h   = biorth_v + b_vbase;
    device const ushort* bv_u16 = reinterpret_cast<device const ushort*>(biorth_v) + b_vbase;
    device const ushort* rv_u16 = reinterpret_cast<device const ushort*>(ring_v);
    float p_ns    = 0.0f;
    float p_ns_32 = 0.0f;
    bool handled_fast = false;

    if (n_tot == 1u) {
        handled_fast = true;
        bool slot0_is_content = (rval_now > 0u || sink_cnt == 0u);
        p_ns    = slot0_is_content ? 1.0f : 0.0f;
        p_ns_32 = p_ns;
        if (tid == 0u) {
            s_cand_idx[0] = 0u;
            s_cand_val[0] = 1.0f;
            msl_qw4_scache_add_q15_slot(0u, 1.0f, q15_unit, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                                        rl, hkv, bmax, has_birth, birth_off, sp.step_idx, cur_slot, 0u, 0u,
                                        s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, nullptr);
        }
        for (uint w = tid; w < 32u; w += tg_size) atomic_store_explicit(&s_v_slow_mask[w], 0u, memory_order_relaxed);
        for (uint c = tid; c < hd; c += tg_size) yh[c] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_qw4_scache_accum_cand_tile(1u, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                       rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                       hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                       ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, nullptr, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < hd; c += tg_size) {
            if ((atomic_load_explicit(&s_v_slow_mask[c >> 5u], memory_order_relaxed) & (1u << (c & 31u))) != 0u) {
                int v_exp = 0;
                float vv = msl_qw4_scache_load_v_elem(0u, c, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                                      hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                                      ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, nullptr, v_exp);
                yh[c] = (vv != 0.0f) ? msl_ldexp_2e_ftz_safe(vv, v_exp) : 0.0f;
            }
        }
    } else if (!have_exact_tau && tg_size == 256u) {
        float  r_sc[17];
        ushort r_idx[17];
        uint   my_cnt   = 0u;
        uint   n_u      = 0u;
        float  zmax     = -SCAR_FLT_MAX_F32;
        bool   reg_ok   = false;

        reg_ok = msl_qw4_scache_load_active_set<false>(
            n_tot, pre_en, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
            s_boff, s_brval, s_bpref, s_sink_scores, nullptr, d_pre, d_work,
            s_red, s_ured, tid, 256u, r_sc, r_idx, my_cnt, n_u, zmax);

        if (reg_ok) {
            handled_fast = true;
            for (uint w = tid; w < 32u; w += 256u) atomic_store_explicit(&s_v_slow_mask[w], 0u, memory_order_relaxed);
            for (uint c = tid; c < hd; c += 256u) yh[c] = 0.0f;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            float unused_tau = 0.0f, unused_inv_p = 0.0f, unused_uval = 0.0f;
            bool  unused_tie = false;
            msl_qw4_scache_reg_tsallis15_accum(
                r_sc, r_idx, my_cnt, n_u, n_tot, zmax, q15_unit,
                rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                hd, kv_dim, kv_hoff, rl, hkv, bmax,
                is_fp16, is_bfp16, has_birth, birth_off, kvexp_off,
                sp.step_idx, cur_slot, 0u, 0u,
                s_boff, s_brval, s_bpref, s_red, s_ured, s_cand_idx, s_cand_val, s_v_slow_mask,
                ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, biorth_attn_q15, nullptr, nullptr,
                yh, tid, lane, sg_id,
                unused_tau, unused_inv_p, unused_uval, unused_tie, p_ns, p_ns_32);

            uint l_slow = 0u;
            for (uint w = tid; w < 32u; w += 256u) {
                l_slow |= atomic_load_explicit(&s_v_slow_mask[w], memory_order_relaxed);
            }
            uint any_slow = msl_tg_reduce_max_uint((l_slow != 0u) ? 1u : 0u, s_ured, tid, 256u);
            if (any_slow != 0u) {
                for (uint j = tid; j < n_tot; j += 256u) d_work[j] = 0.0f;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (uint u = 0u; u < my_cnt; ++u) d_work[uint(r_idx[u])] = r_sc[u];
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                msl_qw4_scache_accum_slow_v_2e(n_tot, d_work, yh, s_v_slow_mask,
                                               rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                               hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                               ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, nullptr, tid, 256u);
            }
        }
    }

    if (!handled_fast) {
        /* Law-3 uniform dense d_work fallback (have_exact_tau / hier_prune, non-256 tg_size, or active-set overflow) */
        if (have_exact_tau) {
            msl_tsallis15_probs_from_tau_generic(d_work, d_work, s_red, exact_zmax, exact_tau_rel, n_tot, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            float lmax = -SCAR_FLT_MAX_F32;
            for (uint i = tid; i < n_tot; i += tg_size) {
                float z = msl_sanitize_f32(msl_qw4_scache_read_score<false>(
                    i, pre_en, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                    s_boff, s_brval, s_bpref, s_sink_scores, nullptr, d_pre, d_work));
                if (pre_en) d_work[i] = z;
                if (z > lmax) lmax = z;
            }
            if (pre_en) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
            (void)msl_tsallis15_probs_generic(d_work, d_work, s_red, zmax, n_tot, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        float l_pns   = 0.0f;
        float l_pns32 = 0.0f;
        for (uint j = tid; j < n_tot; j += tg_size) {
            float pr = d_work[j];
            if (pr > 0.0f) {
                if (j < rval_now || j >= rval_now + sink_cnt) {
                    l_pns   += pr;
                    l_pns32 += pr * sqrt(pr);
                }
                msl_qw4_scache_add_q15_slot(j, pr, q15_unit, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                                            rl, hkv, bmax, has_birth, birth_off, sp.step_idx, cur_slot, 0u, 0u,
                                            s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, nullptr);
            }
        }
        p_ns    = msl_tg_reduce_sum(l_pns,   s_red, tid, tg_size);
        p_ns_32 = msl_tg_reduce_sum(l_pns32, s_red, tid, tg_size);

        for (uint w = tid; w < 32u; w += tg_size) atomic_store_explicit(&s_v_slow_mask[w], 0u, memory_order_relaxed);
        for (uint c = tid; c < hd; c += tg_size) yh[c] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint base = 0u; base < n_tot; base += SCAR_QW4_SC_RECALL_FAST_CANDS) {
            if (tid == 0u) {
                uint t_nz = 0u;
                uint end  = min(base + SCAR_QW4_SC_RECALL_FAST_CANDS, n_tot);
                for (uint j = base; j < end; ++j) {
                    float pr = d_work[j];
                    if (pr > 0.0f) {
                        s_cand_idx[t_nz] = ushort(j);
                        s_cand_val[t_nz] = pr;
                        t_nz++;
                    }
                }
                s_ured[0] = t_nz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint t_nz = s_ured[0];
            if (t_nz > 0u) {
                msl_qw4_scache_accum_cand_tile(t_nz, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                               rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                               hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                               ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, nullptr, tid, tg_size);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        msl_qw4_scache_accum_slow_v_2e(n_tot, d_work, yh, s_v_slow_mask,
                                       rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                       hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                       ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, nullptr, tid, tg_size);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* 4. Sink-excluded Tsallis-1.5 dispersion gated W_fast associative gist (reads untouched phase-0 q_raw!) */
    msl_qw4_scache_apply_wfast_gist(evicted, p_ns, p_ns_32, hd, sub_d, blk_per_h, hkv,
                                    qh, w_fast, yh, s_qtmp, s_red, s_ured, tid, tg_size);
}

/* Kernel QW4-6c-chunk (Wave 2H-2/2M-2): Dedicated 100% Zero-Write Chunked Parallel Joint Competitive Tsallis-1.5 Recall
 * (Grid = (n_q, t_cnt, 1), tg_size = 256, ~6.10 KiB TG SRAM <= 8 KiB -> 4 TG/core on Apple AGX, 16 bindings:
 *  Combines pre-chunk Ring/Biorth scores from read-only d_sc_pre_scores + Sink + causal intra-chunk [0..sb] scores,
 *  uses r_sc[17] + 2-pass exact active-set filter + 100% zero-write streaming & cold Law-7 2^E fallbacks, exact ring_age_extra,
 *  and untouched phase-0 q_raw (with explicit q_stride for Q-gated layers) for W_fast). */
kernel void k_qw4_scache_mh_recall_chunk(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device const float* q_raw           [[buffer(1)]],  /* [t_cnt * q_stride] phase-0 for W_fast */
    device const float* qk_rot          [[buffer(2)]],  /* d_work_d: [t_cnt*n_q*hd] q_rot + [t_cnt*n_kv*hd] k_rot */
    device const float* v_chunk         [[buffer(3)]],  /* [t_cnt * kv_in_dim] */
    device const float* w_fast          [[buffer(4)]],  /* [h_kv_sub * sub_d * sub_d] */
    device const float* ring_v          [[buffer(5)]],  /* [ring_len * kv_in_dim] */
    device const float* biorth_v        [[buffer(6)]],  /* [n_kv * biorth_slots * head_dim] */
    device const uint*  d_sc_meta       [[buffer(7)]],  /* [8 + 4*n_kv*kb + ...] */
    device float*       y_sc            [[buffer(8)]],  /* [t_cnt * q_in_dim] */
    device const float* sink_k          [[buffer(9)]],  /* [max(sink_len,1) * kv_in_dim] */
    device const float* sink_v          [[buffer(10)]], /* [max(sink_len,1) * kv_in_dim] */
    device atomic_uint* ring_attn_q15   [[buffer(11)]], /* [n_kv * ring_len + aux] */
    device atomic_uint* biorth_attn_q15 [[buffer(12)]], /* [n_kv * biorth_slots] */
    device const float* d_sc_pre_scores [[buffer(13)]], /* READ-ONLY [(SC_PRE_BLK + 1) * n_q * (rl + bmax + sink_len)] */
    device const uint*  biorth_knorm    [[buffer(14)]], /* [n_kv * bmax] (+ co-located bkvexp if BIORTH_FP16) */
    device atomic_uint* d_intra_q15     [[buffer(15)]], /* Wave 2M-2 dedicated [n_kv * SCAR_QW4_SC_PRE_BLK] intra-chunk Q15 */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    uint hq      = tg_pos.x;
    uint sb    = tg_pos.y;
    uint n_q   = max(sp.n_q_heads, 1u);
    uint t_cnt = min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK);
    if (hq >= n_q || sb >= t_cnt) return;

    uint kv_dim    = sp.kv_in_dim;
    uint o_in      = sp.q_in_dim;
    uint hd        = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_kv      = max(sp.n_kv_heads, 1u);
    uint gqa_rep   = max(n_q / n_kv, 1u);
    uint sub_d     = max(sp.sub_d, 1u);
    uint blk_per_h = max(hd / sub_d, 1u);
    uint rl        = min(max(sp.ring_len, 1u), (uint)SCAR_QW4_MAX_RING_LEN);
    uint bmax      = min(max(sp.biorth_slots, 1u), (uint)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint sink_len  = min(sp.sink_len, min((uint)SCAR_QW4_MAX_SINK_LEN, rl));
    uint nb        = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint kb        = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint b_sub     = min(max(bmax / kb, 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    uint rmask     = scar_core_qw4_bank_cfg_read_mask(sp.bank_cfg);
    bool is_fp16   = (scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags) != 0);
    bool is_bfp16  = (scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags) != 0);
    bool has_qgate = (scar_core_qw4_bank_ctrl_has_q_gate(sp.bank_ctrl_flags) != 0);
    bool has_tag   = (scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags) != 0);
    bool is_el     = (scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags) != 0);
    int  has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el ? 1 : 0);
    uint birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag ? 1 : 0);
    uint sink_cnt  = min(d_sc_meta[2], sink_len);
    uint evicted   = d_sc_meta[4];
    uint q15_unit  = scar_core_qw4_q15_unit_u32(gqa_rep);
    if (scar_core_qw4_bank_ctrl_q15_only_sb0(sp.bank_ctrl_flags) != 0 && sb != 0u) {
        q15_unit = 0u;
    }
    uint q_stride  = has_qgate ? (2u * o_in) : o_in;

    /* ~6.10 KiB TG SRAM (<= 8 KiB -> 4 TG/core occupancy on Apple AGX!) */
    alignas(16) threadgroup float s_qtmp[SCAR_QW4_MAX_HEAD_DIM];             /* 4,096 B */
    threadgroup ushort            s_cand_idx[SCAR_QW4_SC_RECALL_FAST_CANDS]; /* 128 B */
    threadgroup float             s_cand_val[SCAR_QW4_SC_RECALL_FAST_CANDS]; /* 256 B */
    threadgroup float             s_sink_scores[SCAR_QW4_MAX_SINK_LEN];      /* 32 B */
    threadgroup float             s_intra_scores[SCAR_QW4_SC_PRE_BLK];       /* 256 B */
    threadgroup float             s_red[32];                                 /* 128 B */
    threadgroup uint              s_ured[32];                                /* 128 B */
    threadgroup uint              s_boff[SCAR_QW4_MAX_RING_BANKS];           /* 32 B */
    threadgroup uint              s_brval[SCAR_QW4_MAX_RING_BANKS];          /* 32 B */
    threadgroup uint              s_bpref[SCAR_QW4_MAX_BIORTH_BUCKETS + 1u]; /* 516 B */
    threadgroup atomic_uint       s_v_slow_mask[32];                         /* 128 B */

    uint hkv = hq / gqa_rep;
    uint rval_now = 0u;
    uint bcnt     = 0u;
    bool bio_all_full = false;
    msl_qw4_scache_load_meta_prefix(nb, kb, b_sub, rl, bmax, n_kv, hkv, rmask,
                                    d_sc_meta, s_boff, s_brval, s_bpref, tid, tg_size,
                                    rval_now, bcnt, bio_all_full);
    uint n_tot = min(rval_now + sink_cnt + bcnt + (sb + 1u), (uint)SCAR_QW4_MAX_CHUNK_JOINT_SLOTS);

    device float* yh = y_sc + (ulong(sb) * ulong(n_q) + ulong(hq)) * ulong(hd);
    ulong kv_hoff = ulong(hkv) * ulong(hd);
    ulong b_sbase = ulong(hkv) * ulong(bmax);
    ulong b_vbase = b_sbase * ulong(hd);
    uint n_sg  = msl_num_simdgroups(tg_size);
    uint sg_id = tid >> 5u;
    uint lane  = tid & 31u;

    /* 1. Load pre-rotated q_rot[sb, hq] & evaluate Sink + strictly causal intra-chunk [0..sb] scores */
    device const float* q_rot_h    = qk_rot + (ulong(sb) * ulong(n_q) + ulong(hq)) * ulong(hd);
    device const float* k_rot_base = qk_rot + ulong(t_cnt) * ulong(n_q) * ulong(hd);
    for (uint c = tid; c < hd; c += tg_size) s_qtmp[c] = msl_sanitize_f32(q_rot_h[c]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ring_beta = (scar_core_isfinite_f32(sp.ring_beta) && sp.ring_beta > 0.0f)
        ? sp.ring_beta : SCAR_QW4_SCACHE_RING_BETA_F32;
    int isd_e = 0;
    float isd_m = msl_frexp_ieee_bits(as_type<uint>(ring_beta * rsqrt(float(hd))), isd_e);

    if (sg_id < n_sg) {
        for (uint s = sg_id; s < sink_cnt; s += n_sg) {
            device const float* sk_p = sink_k + ulong(s) * ulong(kv_dim) + kv_hoff;
            float dot_s = 0.0f;
            int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
            msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, sk_p, hd, lane, dot_s, max_ep);
            if (lane == 0u) s_sink_scores[s] = msl_qw4_scale_dot_2e_f32(dot_s, max_ep, 0, isd_m, isd_e);
        }
        for (uint m = sg_id; m <= sb; m += n_sg) {
            device const float* km_p = k_rot_base + (ulong(m) * ulong(n_kv) + ulong(hkv)) * ulong(hd);
            float dot_s = 0.0f;
            int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
            msl_qw4_simd32_dot_2e_tg_dev(s_qtmp, km_p, hd, lane, dot_s, max_ep);
            if (lane == 0u) s_intra_scores[m] = msl_qw4_scale_dot_2e_f32(dot_s, max_ep, 0, isd_m, isd_e);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong slot_stride = ulong(rl + bmax + sink_len);
    device const float*  d_pre  = d_sc_pre_scores + (ulong(sb) * ulong(n_q) + ulong(hq)) * slot_stride;
    device const float*  bv_h   = biorth_v + b_vbase;
    device const ushort* bv_u16 = reinterpret_cast<device const ushort*>(biorth_v) + b_vbase;
    device const ushort* rv_u16 = reinterpret_cast<device const ushort*>(ring_v);
    device const uint*   bke_h  = is_bfp16
        ? (biorth_knorm + ulong(scar_core_qw4_biorth_bkvexp_off(n_kv, bmax)) + b_sbase) : nullptr;

    uint rpos_pre = d_sc_meta[0];
    if (rpos_pre >= rl) rpos_pre = rpos_pre % rl;
    uint cur_slot_pre = (rpos_pre == 0u) ? (rl - 1u) : (rpos_pre - 1u);
    uint step_sb      = sp.step_idx + sb;

    float zmax    = -SCAR_FLT_MAX_F32;
    float tau     = 0.0f;
    float inv_p   = 0.0f;
    float uval    = 0.0f;
    bool  use_tie = false;
    float p_ns    = 0.0f;
    float p_ns_32 = 0.0f;

    for (uint w = tid; w < 32u; w += tg_size) atomic_store_explicit(&s_v_slow_mask[w], 0u, memory_order_relaxed);
    for (uint c = tid; c < hd; c += tg_size) yh[c] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (n_tot == 1u) {
        p_ns    = 1.0f;
        p_ns_32 = 1.0f;
        if (tid == 0u) {
            s_cand_idx[0] = 0u;
            s_cand_val[0] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_qw4_scache_accum_cand_tile(1u, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                       rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                       hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                       ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, v_chunk, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float  r_sc[17];
        ushort r_idx[17];
        uint   my_cnt  = 0u;
        uint   n_u     = 0u;
        bool   reg_ok  = msl_qw4_scache_load_active_set<true>(
            n_tot, true, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
            s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, nullptr,
            s_red, s_ured, tid, tg_size, r_sc, r_idx, my_cnt, n_u, zmax);

        if (reg_ok) {
            msl_qw4_scache_reg_tsallis15_accum(
                r_sc, r_idx, my_cnt, n_u, n_tot, zmax, q15_unit,
                rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                hd, kv_dim, kv_hoff, rl, hkv, bmax,
                is_fp16, is_bfp16, has_birth, birth_off, kvexp_off,
                step_sb, cur_slot_pre, 1u + sb, sb,
                s_boff, s_brval, s_bpref, s_red, s_ured, s_cand_idx, s_cand_val, s_v_slow_mask,
                ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, biorth_attn_q15, d_intra_q15, v_chunk,
                yh, tid, lane, sg_id,
                tau, inv_p, uval, use_tie, p_ns, p_ns_32);
        } else {
            /* 100% Zero-Write streaming Tsallis-1.5 bisection + tiled V accumulation (handles any active-set overflow!) */
            float lo = SCAR_TSALLIS15_LO_F32;
            float hi = scar_core_tsallis15_hi_f32(n_tot);
            for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F32; ++it) {
                float mid = 0.5f * (lo + hi);
                float lp  = 0.0f;
                for (uint idx = tid; idx < n_tot; idx += tg_size) {
                    float raw_z = msl_sanitize_f32(msl_qw4_scache_read_score<true>(
                        idx, true, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                        s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, nullptr));
                    float z = max(raw_z - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
                    float d = 0.5f * (z - mid);
                    if (d > 0.0f) lp += d * d;
                }
                if (msl_tg_reduce_sum(lp, s_red, tid, tg_size) > 1.0f) lo = mid;
                else                                                   hi = mid;
            }
            tau = 0.5f * (lo + hi);

            float lp_tot = 0.0f;
            float l_tie  = 0.0f;
            for (uint idx = tid; idx < n_tot; idx += tg_size) {
                float raw_z = msl_sanitize_f32(msl_qw4_scache_read_score<true>(
                    idx, true, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                    s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, nullptr));
                if (raw_z == zmax) l_tie += 1.0f;
                float z = max(raw_z - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
                float d = 0.5f * (z - tau);
                if (d > 0.0f) lp_tot += d * d;
            }
            float p_tot = msl_tg_reduce_sum(lp_tot, s_red, tid, tg_size);
            use_tie = !(p_tot > SCAR_TSALLIS15_PSUM_EPS_F32);
            if (!use_tie) {
                inv_p = 1.0f / p_tot;
            } else {
                float n_tie = msl_tg_reduce_sum(l_tie, s_red, tid, tg_size);
                uval = 1.0f / ((n_tie > 0.0f) ? n_tie : float(n_tot));
            }

            float l_pns   = 0.0f;
            float l_pns32 = 0.0f;
            for (uint base = 0u; base < n_tot; base += SCAR_QW4_SC_RECALL_FAST_CANDS) {
                if (tid == 0u) {
                    uint t_nz = 0u;
                    uint end  = min(base + SCAR_QW4_SC_RECALL_FAST_CANDS, n_tot);
                    for (uint j = base; j < end; ++j) {
                        float raw_z = msl_sanitize_f32(msl_qw4_scache_read_score<true>(
                            j, true, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                            s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, nullptr));
                        float pr = 0.0f;
                        if (!use_tie) {
                            float z = max(raw_z - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
                            float d = 0.5f * (z - tau);
                            if (d > 0.0f) pr = (d * d) * inv_p;
                        } else if (raw_z == zmax) {
                            pr = uval;
                        }
                        if (pr > 0.0f) {
                            if (j < rval_now || j >= rval_now + sink_cnt) {
                                l_pns   += pr;
                                l_pns32 += pr * sqrt(pr);
                            }
                            msl_qw4_scache_add_q15_slot(j, pr, q15_unit, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full,
                                                        rl, hkv, bmax, has_birth, birth_off, step_sb, cur_slot_pre, 1u + sb, sb,
                                                        s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, d_intra_q15);
                            s_cand_idx[t_nz] = ushort(j);
                            s_cand_val[t_nz] = pr;
                            t_nz++;
                        }
                    }
                    s_ured[0] = t_nz;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint t_nz = s_ured[0];
                if (t_nz > 0u) {
                    msl_qw4_scache_accum_cand_tile(t_nz, s_cand_idx, s_cand_val, yh, s_v_slow_mask,
                                                   rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                                   hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                                   ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, v_chunk, tid, tg_size);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            p_ns    = msl_tg_reduce_sum(l_pns,   s_red, tid, tg_size);
            p_ns_32 = msl_tg_reduce_sum(l_pns32, s_red, tid, tg_size);
        }
    }

    /* 100% Zero-Write Cold Law-7 2^E Fallback V Accumulation (recomputes p_j on-the-fly from read-only scores!) */
    uint l_slow = 0u;
    for (uint w = tid; w < 32u; w += tg_size) {
        l_slow |= atomic_load_explicit(&s_v_slow_mask[w], memory_order_relaxed);
    }
    uint any_slow = msl_tg_reduce_max_uint((l_slow != 0u) ? 1u : 0u, s_ured, tid, tg_size);
    if (any_slow != 0u) {
        for (uint c = tid; c < hd; c += tg_size) {
            if ((atomic_load_explicit(&s_v_slow_mask[c >> 5u], memory_order_relaxed) & (1u << (c & 31u))) != 0u) {
                float ym = 0.0f;
                int   ye = 0;
                for (uint j = 0u; j < n_tot; ++j) {
                    float pr = 0.0f;
                    if (n_tot == 1u) {
                        pr = 1.0f;
                    } else {
                        float raw_z = msl_sanitize_f32(msl_qw4_scache_read_score<true>(
                            j, true, rval_now, sink_cnt, bcnt, rl, nb, kb, b_sub, bio_all_full,
                            s_boff, s_brval, s_bpref, s_sink_scores, s_intra_scores, d_pre, nullptr));
                        if (!use_tie) {
                            float z = max(raw_z - zmax, SCAR_TSALLIS15_SHIFT_MIN_F32);
                            float d = 0.5f * (z - tau);
                            if (d > 0.0f) pr = (d * d) * inv_p;
                        } else if (raw_z == zmax) {
                            pr = uval;
                        }
                    }
                    if (!(pr > 0.0f)) continue;
                    int v_exp = 0;
                    float vv = msl_qw4_scache_load_v_elem(j, c, rval_now, sink_cnt, bcnt, nb, kb, b_sub, bio_all_full, hd, kv_dim, kv_hoff, rl,
                                                          hkv, is_fp16, is_bfp16, kvexp_off, s_boff, s_brval, s_bpref,
                                                          ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, v_chunk, v_exp);
                    scar_core_fma_2e_bits_exp(as_type<uint>(pr), as_type<uint>(vv), v_exp, &ym, &ye);
                }
                yh[c] = (ym != 0.0f) ? msl_ldexp_2e_ftz_safe(ym, ye) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* 4. Sink-excluded Tsallis-1.5 dispersion gated W_fast associative gist (reads untouched phase-0 q_raw with exact q_stride!) */
    msl_qw4_scache_apply_wfast_gist(evicted, p_ns, p_ns_32, hd, sub_d, blk_per_h, hkv,
                                    q_raw + ulong(sb) * ulong(q_stride) + ulong(hq) * ulong(hd),
                                    w_fast, yh, s_qtmp, s_red, s_ured, tid, tg_size);
}

/* Single-source per-stream PLE/Engram RMS + 2^E gate + gv + norm_conv helper (shared by B <= 1 and B > 1 Phase 1). */
static inline void msl_qw4_engram_fuse_stream(
    device float*       ks,
    device const float* vs,
    device float*       hs,
    device float*       gvs,
    device const float* nk,
    device const float* nq,
    device const float* nc,
    uint flags,
    bool has_conv,
    uint D,
    float isd_m,
    int   isd_e,
    threadgroup float* s_red,
    threadgroup uint*  s_ured,
    uint tid,
    uint tg_size
) {
    if ((flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY) != 0u) {
        msl_qw4_rms_norm_2e_generic<true>(ks, nk, true, true, D, ks, s_red, s_ured, tid, tg_size);
    }
    bool has_nq = ((flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY) != 0u);
    if (has_nq) {
        msl_qw4_rms_norm_2e_generic<true>(hs, nq, true, true, D, gvs, s_red, s_ured, tid, tg_size);
    }
    float lm = 0.0f;
    int   le = 0;
    for (uint c = tid; c < D; c += tg_size) {
        uint qu = as_type<uint>(msl_sanitize_f32(has_nq ? gvs[c] : hs[c]));
        uint ku = as_type<uint>(msl_sanitize_f32(ks[c]));
        msl_qw4_fma_2e_bits(qu, ku, lm, le);
    }
    uint eb = (lm != 0.0f) ? uint(le + (-SCAR_QW4_EMPTY_EXP_SENTINEL)) : 0u;
    uint max_eb = msl_tg_reduce_max_uint(eb, s_ured, tid, tg_size);
    float ls = (max_eb > 0u && lm != 0.0f)
        ? msl_ldexp_2e_ftz_safe(lm, le - (int(max_eb) - (-SCAR_QW4_EMPTY_EXP_SENTINEL))) : 0.0f;
    float dot_s = msl_tg_reduce_sum(ls, s_red, tid, tg_size);
    int de = 0;
    float dm = (max_eb > 0u && dot_s != 0.0f) ? msl_frexp_ieee_bits(as_type<uint>(dot_s), de) : 0.0f;
    float raw_g = (max_eb > 0u && dm != 0.0f)
        ? msl_ldexp_2e_ftz_safe(dm * isd_m, (int(max_eb) - (-SCAR_QW4_EMPTY_EXP_SENTINEL)) + de + isd_e) : 0.0f;
    float gate = scar_core_c1_logistic_f32(scar_core_signed_sqrt_f32(msl_sanitize_f32(raw_g)));
    for (uint c = tid; c < D; c += tg_size) {
        gvs[c] = msl_sanitize_f32(gate * msl_sanitize_f32(vs[c]));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (has_conv) {
        if ((flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV) != 0u) {
            msl_qw4_rms_norm_2e_generic<true>(gvs, nc, true, true, D, ks, s_red, s_ured, tid, tg_size);
        } else {
            for (uint c = tid; c < D; c += tg_size) ks[c] = gvs[c];
        }
    } else {
        for (uint c = tid; c < D; c += tg_size) {
            hs[c] = msl_sanitize_f32(msl_sanitize_f32(hs[c]) + msl_sanitize_f32(gvs[c]));
        }
    }
}

/* Kernel QW4-7: Layer-1 PLE/Engram Fuse (Qwen4MoeTextPLELayer exact equation:
 * B <= 1: single-dispatch exact path;
 * B > 1 (!BATCH_CONV_ONLY): Phase 1 Grid=(n_streams, B, 1) per-token RMS + gate + gv + norm_conv (uses exact b*hc*D h_state stride!);
 * B > 1 (BATCH_CONV_ONLY):  Phase 2 Grid=(ceil(pr/tg), 1, 1) stackless causal dilated conv1d (0.0-ULP for any B > ple_rlen). */
kernel void k_qw4_engram_fuse(
    constant ScarGpuEngramFuseParams& fp [[buffer(0)]],
    device float*        k_ple      [[buffer(1)]], /* [B * pr] (reused as conv_in after dot!) */
    device const float*  v_ple      [[buffer(2)]], /* [B * D] */
    device const float*  norm_key   [[buffer(3)]], /* optional [pr] (flags & 2u) */
    device const ushort* conv_w     [[buffer(4)]], /* optional [pr * conv_kernel] FP16 (flags & 1u) */
    device float*        conv_ring  [[buffer(5)]], /* optional [ring_len * pr] (flags & 1u) */
    device float*        h_state    [[buffer(6)]], /* [B * hc_count * D] */
    device const float*  norm_query [[buffer(7)]], /* optional [pr] (flags & 4u) */
    device const float*  norm_conv  [[buffer(8)]], /* optional [pr] (flags & 8u) */
    device float*        gv_scratch [[buffer(9)]], /* [B * pr] scratch: query_normed -> gv */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    uint tg_size = tg_size2.x;
    uint D  = fp.d_model;
    uint pr = fp.e_dim;
    uint hc_eff = max(fp.hc_count, 1u);
    uint n_streams = (fp.hc_count > 0u && ulong(pr) == ulong(fp.hc_count) * ulong(D)) ? fp.hc_count : 1u;
    uint ck       = fp.conv_kernel;
    uint dil      = max(fp.conv_dilation, 1u);
    uint ple_rlen = ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_CONV) != 0u && ck > 0u) ? scar_core_ple_conv_ring_len(ck, dil) : 0u;
    bool has_conv = (ple_rlen > 0u);

    /* Wave 2H-1 Batched Prefill Path (B > 1, 2 dispatches instead of B_m!) */
    if (fp.batch_size > 1u) {
        if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY) != 0u) {
            uint c = tg_pos.x * tg_size + tid;
            if (c >= pr || !has_conv || ck == 0u) return;
            uint B_m      = fp.batch_size;
            uint rlen     = ple_rlen;
            uint pos0     = fp.conv_pos % rlen;
            uint stream_s = c / D;
            uint d_in_s   = c - stream_s * D;
            ulong wb      = ulong(c) * ulong(ck);

            for (uint b = 0u; b < B_m; ++b) {
                float acc_m = 0.0f;
                int   acc_e = 0;
                for (uint k = 0u; k < ck; ++k) {
                    uint lag = (ck - 1u - k) * dil;
                    float x_val;
                    if (lag <= b) {
                        x_val = msl_sanitize_f32(k_ple[ulong(b - lag) * ulong(pr) + ulong(c)]);
                    } else {
                        uint delta = lag - b;
                        uint slot  = (pos0 >= delta) ? (pos0 - delta) : (pos0 + (rlen - delta));
                        x_val = msl_sanitize_f32(conv_ring[ulong(slot) * ulong(pr) + ulong(c)]);
                    }
                    uint wu = as_type<uint>(scar_core_f16_bits_to_f32(uint(conv_w[wb + ulong(k)])));
                    msl_qw4_fma_2e_bits(wu, as_type<uint>(x_val), acc_m, acc_e);
                }
                float cv = scar_core_c1_x_logistic_f32(
                    msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f));
                ulong h_idx = (ulong(b) * ulong(hc_eff) + ulong(stream_s)) * ulong(D) + ulong(d_in_s);
                ulong g_idx = ulong(b) * ulong(pr) + ulong(c);
                h_state[h_idx] = msl_sanitize_f32(msl_sanitize_f32(h_state[h_idx]) + msl_sanitize_f32(gv_scratch[g_idx]) + cv);
            }
            uint b_start = (B_m > rlen) ? (B_m - rlen) : 0u;
            for (uint b = b_start; b < B_m; ++b) {
                uint slot = (pos0 + b) % rlen;
                conv_ring[ulong(slot) * ulong(pr) + ulong(c)] = msl_sanitize_f32(k_ple[ulong(b) * ulong(pr) + ulong(c)]);
            }
            return;
        }

        uint s = tg_pos.x;
        uint b = tg_pos.y;
        if (s >= n_streams || b >= fp.batch_size) return;

        int isd_e = 0;
        float isd_m = msl_frexp_ieee_bits(as_type<uint>(rsqrt(float(D))), isd_e);
        ulong k_off = ulong(b) * ulong(pr) + ulong(s) * ulong(D);
        ulong n_off = ulong(s) * ulong(D);
        ulong h_off = (ulong(b) * ulong(hc_eff) + ulong(s)) * ulong(D);
        ulong v_off = ulong(b) * ulong(D);
        msl_qw4_engram_fuse_stream(k_ple + k_off, v_ple + v_off, h_state + h_off, gv_scratch + k_off,
                                   norm_key + n_off, norm_query + n_off, norm_conv + n_off,
                                   fp.flags, has_conv, D, isd_m, isd_e, s_red, s_ured, tid, tg_size);
        return;
    }

    int isd_e = 0;
    float isd_m = msl_frexp_ieee_bits(as_type<uint>(rsqrt(float(D))), isd_e);
    for (uint s = 0u; s < n_streams; ++s) {
        ulong off = ulong(s) * ulong(D);
        msl_qw4_engram_fuse_stream(k_ple + off, v_ple, h_state + off, gv_scratch + off,
                                   norm_key + off, norm_query + off, norm_conv + off,
                                   fp.flags, has_conv, D, isd_m, isd_e, s_red, s_ured, tid, tg_size);
    }

    if (has_conv) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint rlen = ple_rlen;
        uint pos  = fp.conv_pos % rlen;
        for (uint c = tid; c < pr; c += tg_size) {
            conv_ring[ulong(pos) * ulong(pr) + ulong(c)] = msl_sanitize_f32(k_ple[c]);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint c = tid; c < pr; c += tg_size) {
            float acc_m = 0.0f;
            int   acc_e = 0;
            ulong wb = ulong(c) * ulong(ck);
            for (uint k = 0u; k < ck; ++k) {
                uint lag  = (ck - 1u - k) * dil;
                uint slot = (pos >= lag) ? (pos - lag) : (pos + (rlen - lag));
                uint wu = as_type<uint>(scar_core_f16_bits_to_f32(uint(conv_w[wb + ulong(k)])));
                uint xu = as_type<uint>(msl_sanitize_f32(conv_ring[ulong(slot) * ulong(pr) + ulong(c)]));
                msl_qw4_fma_2e_bits(wu, xu, acc_m, acc_e);
            }
            float cv = scar_core_c1_x_logistic_f32(
                msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f));
            h_state[c] = msl_sanitize_f32(msl_sanitize_f32(h_state[c]) + msl_sanitize_f32(gv_scratch[c]) + cv);
        }
    }
}

/* Kernel QW4-8: Unified Elementwise / Grouped 2^E RMS / C^1 Gate-Mul / Residual / MoE Accum / SCache Finish / HC Contract / QSA De-interleave / SO(2) Q-Prep / Raw Act.
 * Supports both B == 1 (tg_pos.y == 0) and batched prefill B <= SCAR_QW4_PREFILL_MAX_BATCH (tg_pos.y == b) across all 14 modes (0..13)! */
kernel void k_qw4_elem_op(
    constant ScarGpuQw4ElemParams& ep [[buffer(0)]],
    device const float* buf_a   [[buffer(1)]],
    device const float* buf_b   [[buffer(2)]],
    device const float* buf_c   [[buffer(3)]],
    device float*       buf_out [[buffer(4)]],
    device float*       buf_d   [[buffer(5)]], /* dedicated shared_gate[B] (read-only) in mode==3u; optional q_pre_f16 out in mode==10u when bit31 set */
    device const uint*  aux_meta [[buffer(6)]], /* mode==1u (ep.num_groups!=0u): [0]=total_assign guard; mode==3u ((ep.aux1&2u)!=0u && b==0u): [0..K-1] router-order perm */
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size2.x;
    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    if (ep.mode == SCAR_QW4_ELEM_MODE_RMS_2E) {
        /* Grouped 2^E RMS norm (+ optional row_stride & C^1 z-gate via scar_core_qw4_pack_rms_aux0):
         * Grid=(num_groups, B, 1), dim=group_dim, group_dim=per_group_w, aux0=packed, aux1=add_one_w */
        uint g  = tg_pos.x;
        uint b  = tg_pos.y;
        uint ng = max(ep.num_groups, 1u);
        uint rstride = scar_core_qw4_rms_aux0_row_stride(ep.aux0);
        ulong tok_stride = (rstride != 0u) ? ulong(rstride) : (ulong(ng) * ulong(ep.dim));
        ulong x_off = ulong(b) * tok_stride + ulong(g) * ulong(ep.dim);
        ulong w_off = (ep.group_dim != 0u) ? (ulong(g) * ulong(ep.dim)) : 0UL;
        bool has_w    = (scar_core_qw4_rms_aux0_has_w(ep.aux0) != 0);
        bool skip_rms = (scar_core_qw4_rms_aux0_skip_rms(ep.aux0) != 0);
        bool apply_z  = (scar_core_qw4_rms_aux0_apply_z_gate(ep.aux0) != 0);
        if (!skip_rms) {
            msl_qw4_rms_norm_2e_generic<true>(buf_a + x_off, buf_b + w_off, has_w, ep.aux1 != 0u,
                                              ep.dim, buf_out + x_off, s_red, s_ured, tid, tg_size);
        }
        if (apply_z) {
            for (uint c = tid; c < ep.dim; c += tg_size) {
                float yv = skip_rms ? msl_sanitize_f32(buf_a[x_off + ulong(c)]) : buf_out[x_off + ulong(c)];
                float zv = msl_sanitize_f32(buf_c[x_off + ulong(c)]);
                buf_out[x_off + ulong(c)] = msl_sanitize_f32(yv * scar_core_c1_logistic_f32(zv));
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_C1_GATE_MUL) {
        /* C^1 gated mul: buf_a = gate_up[slot_y * 2*inter], buf_out = act[slot_y * inter] */
        uint slot_y = tg_pos.y;
        if (ep.num_groups != 0u && slot_y >= aux_meta[0]) return;
        uint inter = ep.dim;
        uint i = tg_pos.x * tg_size + tid;
        if (i < inter) {
            device const float* gu = buf_a + ulong(slot_y) * (2UL * ulong(inter));
            device float* act = buf_out + ulong(slot_y) * ulong(inter);
            float g = msl_sanitize_f32(gu[ulong(i)]);
            float u = msl_sanitize_f32(gu[ulong(inter) + ulong(i)]);
            act[ulong(i)] = msl_sanitize_f32(scar_core_c1_x_logistic_f32(g) * u);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_RES_ADD) {
        /* Residual add into hc_count streams: buf_out[(b*hc + s)*D + c] += (aux0 ? buf_b[b*hc + s] : 1.0f) * buf_a[b*D + c] */
        uint b  = tg_pos.y;
        uint D  = ep.dim;
        uint hc = max(ep.num_groups, 1u);
        uint c  = tg_pos.x * tg_size + tid;
        if (c < D) {
            float add = msl_sanitize_f32(buf_a[ulong(b) * ulong(D) + ulong(c)]);
            ulong h_base = ulong(b) * ulong(hc) * ulong(D);
            ulong i_base = ulong(b) * ulong(hc);
            for (uint s = 0u; s < hc; ++s) {
                float iw = (ep.aux0 != 0u) ? msl_sanitize_f32(buf_b[i_base + ulong(s)]) : 1.0f;
                buf_out[h_base + ulong(s) * ulong(D) + ulong(c)] =
                    msl_sanitize_f32(buf_out[h_base + ulong(s) * ulong(D) + ulong(c)] + iw * add);
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_MOE_ACCUM) {
        /* MoE weighted accumulate: buf_a=exp_out[B*k_stride*D], buf_b=topk_w[B*8], buf_c=sh_out[B*D], buf_d=sh_gate[B], buf_out=y[B*D].
         * ep.aux1 bit 0: has_shared_gate; bit 1 (B==1 decode Hit/Miss overlap): aux_meta[k] maps original router order k -> exp_out slot (0-ULP cache-invariant!). */
        uint b = tg_pos.y;
        uint D = ep.dim;
        uint K = min(ep.num_groups, (uint)SCAR_MOE_MAX_TOPK);
        uint k_stride = (ep.group_dim > 0u) ? ep.group_dim : K;
        bool use_perm = ((ep.aux1 & 2u) != 0u) && (b == 0u);
        uint c = tg_pos.x * tg_size + tid;
        if (c < D) {
            float acc = 0.0f;
            ulong a_base = ulong(b) * ulong(k_stride) * ulong(D);
            ulong w_base = ulong(b) * ulong(SCAR_MOE_MAX_TOPK);
            for (uint k = 0u; k < K; ++k) {
                float w = buf_b[w_base + ulong(k)];
                if (scar_core_isfinite_f32(w) && w > 0.0f) {
                    uint src_k = use_perm ? aux_meta[k] : k;
                    if (src_k < k_stride) {
                        acc += w * msl_sanitize_f32(buf_a[a_base + ulong(src_k) * ulong(D) + ulong(c)]);
                    }
                }
            }
            if (ep.aux0 != 0u) {
                float sg = ((ep.aux1 & 1u) != 0u) ? msl_sanitize_f32(buf_d[b]) : 1.0f;
                acc += sg * msl_sanitize_f32(buf_c[ulong(b) * ulong(D) + ulong(c)]);
            }
            buf_out[ulong(b) * ulong(D) + ulong(c)] = msl_sanitize_f32(acc);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_HC_COLLAPSE) {
        /* Collapse hc_count streams into buf_out[b*D + c] (average) */
        uint b  = tg_pos.y;
        uint D  = ep.dim;
        uint hc = max(ep.num_groups, 1u);
        float inv_hc = (hc == 4u) ? SCAR_QW4_HC4_MEAN_SCALE_F32 : (1.0f / float(hc));
        uint c = tg_pos.x * tg_size + tid;
        if (c < D) {
            float acc = 0.0f;
            ulong a_base = ulong(b) * ulong(hc) * ulong(D);
            for (uint s = 0u; s < hc; ++s) {
                acc += msl_sanitize_f32(buf_a[a_base + ulong(s) * ulong(D) + ulong(c)]) * inv_hc;
            }
            buf_out[ulong(b) * ulong(D) + ulong(c)] = msl_sanitize_f32(acc);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_SCACHE_FINISH) {
        /* SCache finish: buf_a=y_sc[B*o_in], buf_b=uscar_tmp[B*D] (if aux0), buf_c=q_raw[B*2*o_in] (if aux1 has_gate), buf_out=y_o_in[B*o_in] */
        uint b    = tg_pos.y;
        uint o_in = ep.dim;
        uint D    = max(ep.group_dim, 1u);
        uint idx  = tg_pos.x * tg_size + tid;
        if (idx < o_in) {
            uint c = idx % D;
            ulong o_off = ulong(b) * ulong(o_in) + ulong(idx);
            float v = msl_sanitize_f32(buf_a[o_off]);
            if (ep.aux0 != 0u) v = msl_sanitize_f32(v + SCAR_QW4_USCAR_INJ_SCALE_F32 * msl_sanitize_f32(buf_b[ulong(b) * ulong(D) + ulong(c)]));
            if (ep.aux1 != 0u) {
                ulong g_off = ulong(b) * (2UL * ulong(o_in)) + ulong(o_in) + ulong(idx);
                v = msl_sanitize_f32(v * scar_core_c1_logistic_f32(msl_sanitize_f32(buf_c[g_off])));
            }
            buf_out[o_off] = v;
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_HC_CONTRACT) {
        /* Unified Hyper-Connection gated input/output contraction: buf_a=h_norm[B*hc*D], buf_b=mix_raw[B*hc*D], buf_out=y[B*D] */
        uint b  = tg_pos.y;
        uint D  = ep.dim;
        uint hc = ep.num_groups;
        uint c  = tg_pos.x * tg_size + tid;
        if (c < D) {
            if (hc == 0u) {
                buf_out[ulong(b) * ulong(D) + ulong(c)] = 0.0f;
            } else if (hc == 4u) {
                ulong h_base = ulong(b) * 4UL * ulong(D) + ulong(c);
                buf_out[ulong(b) * ulong(D) + ulong(c)] = scar_core_qw4_hc4_contract_2e_f32(
                    buf_a[h_base + 0UL * ulong(D)],
                    buf_a[h_base + 1UL * ulong(D)],
                    buf_a[h_base + 2UL * ulong(D)],
                    buf_a[h_base + 3UL * ulong(D)],
                    buf_b[h_base + 0UL * ulong(D)],
                    buf_b[h_base + 1UL * ulong(D)],
                    buf_b[h_base + 2UL * ulong(D)],
                    buf_b[h_base + 3UL * ulong(D)]);
            } else {
                float acc_m = 0.0f;
                int   acc_e = 0;
                ulong h_base = ulong(b) * ulong(hc) * ulong(D);
                for (uint s = 0u; s < hc; ++s) {
                    ulong idx = h_base + ulong(s) * ulong(D) + ulong(c);
                    uint hu = as_type<uint>(msl_sanitize_f32(buf_a[idx]));
                    uint gu = as_type<uint>(scar_core_c1_logistic_f32(msl_sanitize_f32(buf_b[idx])));
                    msl_qw4_fma_2e_bits(hu, gu, acc_m, acc_e);
                }
                float val = 0.0f;
                if (acc_m != 0.0f) {
                    int ie = 0;
                    float im = msl_frexp_ieee_bits(as_type<uint>(1.0f / float(hc)), ie);
                    val = msl_ldexp_2e_ftz_safe(acc_m * im, acc_e + ie);
                }
                buf_out[ulong(b) * ulong(D) + ulong(c)] = msl_sanitize_f32(val);
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE) {
        /* Out-of-place QSA per-head [B, H, 2*hd] -> [B, Q(o_in), gate(o_in)] de-interleave */
        uint b    = tg_pos.y;
        uint o_in = ep.dim;
        uint hd   = max(ep.group_dim, 1u);
        uint idx  = tg_pos.x * tg_size + tid;
        if (idx < o_in) {
            uint h_i = idx / hd;
            uint d_i = idx - h_i * hd;
            ulong b_off    = ulong(b) * (2UL * ulong(o_in));
            ulong src_base = b_off + ulong(h_i) * (2UL * ulong(hd)) + ulong(d_i);
            buf_out[b_off + ulong(idx)]                    = msl_sanitize_f32(buf_a[src_base]);
            buf_out[b_off + ulong(o_in) + ulong(idx)]      = msl_sanitize_f32(buf_a[src_base + ulong(hd)]);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS) {
        /* Wave D1: Anchor-layer Online-RRR observation capture into buf_out[obs_idx * (2*D + 4)]:
         *   [0..D-1]   = qu_D (from buf_a = d_work_sc)
         *   [D..2*D-1] = folded mean of y_sc (from buf_b = d_work_e + o_off, length o_in = ep.group_dim)
         *   [2*D]      = surp/innov (from aux_meta[SCAR_QW4_SC_META_INNOV_IDX]) */
        uint D      = ep.dim;
        uint o_in   = ep.group_dim;
        uint q_fold = (ep.aux0 > 0u) ? ep.aux0 : scar_core_qw4_uscar_q_fold(o_in, D);
        uint obs_i  = ep.aux1;
        uint c      = tg_pos.x * tg_size + tid;
        if (c < D) {
            ulong dst_base = ulong(obs_i) * ulong(scar_core_qw4_uscar_cap_row_floats(D));
            buf_out[dst_base + ulong(c)] = msl_sanitize_f32(buf_a[ulong(c)]);
            buf_out[dst_base + ulong(D) + ulong(c)] = scar_core_qw4_fold_mean_2e_f32(buf_b, c, D, o_in, q_fold);
            if (c == 0u) {
                buf_out[dst_base + 2UL * ulong(D)] = msl_sanitize_f32(as_type<float>(aux_meta[SCAR_QW4_SC_META_INNOV_IDX]));
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_DN_PREP_QK) {
        /* Wave 2G-1: Hoisted DeltaNet SatL2=true Q/K 2^E unit norm + Q rsqrt(kd) scaling in-place inside qkv_conv.
         * Grid = (2 * nk, B, 1), dim = kd, num_groups = nk, group_dim = qkv_total, alpha = rsqrt(kd). */
        uint g = tg_pos.x;
        uint b = tg_pos.y;
        ulong off = ulong(b) * ulong(ep.group_dim) + ulong(g) * ulong(ep.dim);
        (void)msl_qw4_unit_row_2e_generic<true, true>(buf_out + off, ep.dim, s_red, s_ured, tid, tg_size);
        if (g < ep.num_groups) {
            for (uint i = tid; i < ep.dim; i += tg_size) {
                buf_out[off + ulong(i)] = msl_sanitize_f32(buf_out[off + ulong(i)] * ep.alpha);
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2) {
        /* Wave 2H-1/2H-2/2I-2: Pack & SO(2)-rotate Q (tg_pos.x < n_q) and optional K (tg_pos.x >= n_q) into dead d_work_d
         * without mutating phase-0 q_raw (buf_a) or k_raw (buf_b); when SCAR_QW4_SO2_PREP_QPRE_F16_BIT is set in ep.aux1,
         * simultaneously pre-quantize [q_meta(2*u32/head) | q_f16(hd*half/head)] into dead buf_d (d_work_e + o0_off)!
         * Grid = (n_q [+ n_kv], t_cnt, 1), dim = hd, num_groups = n_q, group_dim = q_stride, aux0 = step_base, aux1 = rot_dim | [QPRE_F16_BIT], alpha = so2_base_freq. */
        uint gx      = tg_pos.x;
        uint b       = tg_pos.y;
        uint hd      = ep.dim;
        uint n_q     = max(ep.num_groups, 1u);
        uint t_cnt   = max(num_tgs.y, 1u);
        uint rot_dim = scar_core_qw4_so2_prep_rot_dim(ep.aux1);
        bool want_qpre = (scar_core_qw4_so2_prep_qpre_f16(ep.aux1) != 0) &&
                         (hd >= SCAR_QW4_Q_PRE_F16_MIN_HD) &&
                         (hd <= SCAR_QW4_MAX_HEAD_DIM) &&
                         (t_cnt <= SCAR_QW4_SC_PRE_BLK);
        if (hd > 0u) {
            if (gx < n_q) {
                ulong q_row   = ulong(b) * ulong(n_q) + ulong(gx);
                ulong src_off = ulong(b) * ulong(ep.group_dim) + ulong(gx) * ulong(hd);
                ulong dst_off = q_row * ulong(hd);
                for (uint c = tid; c < hd; c += tg_size) {
                    buf_out[dst_off + ulong(c)] = msl_sanitize_f32(buf_a[src_off + ulong(c)]);
                }
                if (rot_dim >= 2u) {
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    msl_qw4_so2_rotate_head_generic(buf_out + dst_off, rot_dim, ep.aux0 + b, 0, ep.alpha, tid, tg_size);
                }
                if (want_qpre) {
                    /* Law-3 uniform barrier: ensure copy and/or SO(2) cross-thread pair writes are visible to full TG. */
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    uint amax_l = 0u;
                    for (uint c = tid; c < hd; c += tg_size) {
                        uint u = as_type<uint>(msl_sanitize_f32(buf_out[dst_off + ulong(c)])) & 0x7FFFFFFFu;
                        if (u > amax_l) amax_l = u;
                    }
                    uint amax_u = msl_tg_reduce_max_uint(amax_l, s_ured, tid, tg_size);
                    int  qe  = 0;
                    uint oob = 0u;
                    if (amax_u != 0u) {
                        (void)msl_frexp_ieee_bits(amax_u, qe);
                        oob = (qe < -100 || qe > 100) ? 1u : 0u;
                    }
                    ulong meta_words = ulong(t_cnt) * ulong(n_q) * 2UL;
                    device uint* q_meta = reinterpret_cast<device uint*>(buf_d);
                    device half* q_f16  = reinterpret_cast<device half*>(q_meta + meta_words) + q_row * ulong(hd);
                    if (amax_u == 0u || oob != 0u) {
                        for (uint c = tid; c < hd; c += tg_size) q_f16[c] = half(0.0h);
                        if (tid == 0u) {
                            q_meta[q_row * 2UL + 0UL] = scar_core_qw4_ring_fp16_pack_exp_u32(0, int(oob));
                            q_meta[q_row * 2UL + 1UL] = 0u;
                        }
                    } else {
                        /* 0.0-ULP bit-identical to 6p's sequential d0=0,32,64,... simd_sum order for all hd <= 1024! */
                        float q_sub = 0.0f;
                        uint  n_sg  = (tg_size + 31u) >> 5u;
                        uint  sg    = tid >> 5u;
                        uint  ln    = tid & 31u;
                        for (uint d0 = 0u; d0 < hd; d0 += tg_size) {
                            uint  c     = d0 + tid;
                            float err_l = 0.0f;
                            if (c < hd) {
                                float raw   = msl_sanitize_f32(buf_out[dst_off + ulong(c)]);
                                uint raw_ax = as_type<uint>(raw) & 0x7FFFFFFFu;
                                float qs    = msl_qw4_f32_scale_pow2_f32(raw, raw_ax, -qe);
                                q_f16[c]    = half(qs);
                                err_l       = msl_qw4_sgm_subhalf_err(raw_ax, qs);
                            }
                            float sg_e = simd_sum(err_l);
                            if (ln == 0u) s_red[sg] = sg_e;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (tid == 0u) {
                                for (uint s = 0u; s < n_sg; ++s) q_sub += s_red[s];
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                        if (tid == 0u) {
                            q_meta[q_row * 2UL + 0UL] = scar_core_qw4_ring_fp16_pack_exp_u32(qe, 0);
                            q_meta[q_row * 2UL + 1UL] = as_type<uint>(q_sub);
                        }
                    }
                }
            } else if (num_tgs.x > n_q) {
                uint hkv  = gx - n_q;
                uint n_kv = num_tgs.x - n_q;
                ulong src_off = (ulong(b) * ulong(n_kv) + ulong(hkv)) * ulong(hd);
                ulong dst_off = ulong(t_cnt) * ulong(n_q) * ulong(hd) + (ulong(b) * ulong(n_kv) + ulong(hkv)) * ulong(hd);
                for (uint c = tid; c < hd; c += tg_size) {
                    buf_out[dst_off + ulong(c)] = msl_sanitize_f32(buf_b[src_off + ulong(c)]);
                }
                if (rot_dim >= 2u) {
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    msl_qw4_so2_rotate_head_generic(buf_out + dst_off, rot_dim, ep.aux0 + b, 0, ep.alpha, tid, tg_size);
                }
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_CALIB_ACCUM) {
        /* Wave 2J-4: Zero-Sync 2^E calibration accumulator (zero atomics, 1 thread per c < D / e < E across B_sub tokens).
         * Grid = (ceil(max(D, E)/tg_size), 1, 1); ep.dim=D, ep.num_groups=E, ep.group_dim=x_stride, ep.aux0=B_sub, ep.aux1=K.
         * buf_a=norm_in[B_sub*x_stride], buf_b=topk_w[B_sub*8], aux_meta=topk_ids[B_sub*8],
         * buf_out=[gu_m(D) | gu_e_i32(D)], buf_d=[exp_m(E) | exp_e_i32(E)]. */
        uint idx      = tg_pos.x * tg_size + tid;
        uint D        = ep.dim;
        uint E        = ep.num_groups;
        uint x_stride = max(ep.group_dim, D);
        uint B_sub    = ep.aux0;
        uint K        = min(ep.aux1, (uint)SCAR_MOE_MAX_TOPK);
        if (idx < D && B_sub > 0u) {
            device int* gu_e = reinterpret_cast<device int*>(buf_out + ulong(D));
            float acc_m = buf_out[idx];
            int   acc_e = gu_e[idx];
            for (uint b = 0u; b < B_sub; ++b) {
                uint xu = as_type<uint>(msl_sanitize_f32(buf_a[ulong(b) * ulong(x_stride) + ulong(idx)]));
                msl_qw4_fma_2e_bits(xu, xu, acc_m, acc_e);
            }
            buf_out[idx] = acc_m;
            gu_e[idx]    = acc_e;
        }
        if (idx < E && B_sub > 0u && K > 0u) {
            device int* exp_e = reinterpret_cast<device int*>(buf_d + ulong(E));
            float acc_m = buf_d[idx];
            int   acc_e = exp_e[idx];
            for (uint b = 0u; b < B_sub; ++b) {
                ulong tk_base = ulong(b) * ulong(SCAR_MOE_MAX_TOPK);
                for (uint k = 0u; k < K; ++k) {
                    if (aux_meta[tk_base + ulong(k)] == idx) {
                        float w = buf_b[tk_base + ulong(k)];
                        if (scar_core_isfinite_f32(w) && w > 0.0f) {
                            msl_qw4_fma_2e_bits(as_type<uint>(w), 0x3F800000u, acc_m, acc_e);
                        }
                    }
                }
            }
            buf_d[idx] = acc_m;
            exp_e[idx] = acc_e;
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_MOE_WARM_COUNT) {
        /* Wave 2L-1: Zero-atomic O(log A) binary-search GPU multi-window expert frequency accumulator over sorted d_moe_assign_eid.
         * Grid = (1, 1, 1); ep.dim = num_experts, ep.group_dim = max_assign, ep.aux0 = (w_off == 0 ? 0 : 1).
         * buf_a = d_moe_assign_eid[slot], aux_meta = d_moe_meta[slot], buf_out = d_moe_warm_cnt[slot]. */
        uint E = ep.dim;
        device const uint* eid_p = reinterpret_cast<device const uint*>(buf_a);
        device uint*       cnt_p = reinterpret_cast<device uint*>(buf_out);
        uint total_a = min(aux_meta[0], ep.group_dim);
        for (uint e = tid; e < E; e += tg_size) {
            uint lo = 0u, hi = total_a;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                if (eid_p[mid] < e) lo = mid + 1u;
                else                hi = mid;
            }
            uint lb = lo;
            lo = lb; hi = total_a;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                if (eid_p[mid] <= e) lo = mid + 1u;
                else                 hi = mid;
            }
            uint run = lo - lb;
            cnt_p[e] = (ep.aux0 == 0u) ? run : (cnt_p[e] + run);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_RAW_ACT) {
        /* Wave U2A.2: In-place 2^E alpha-scaled SCAR_QW4_RAW_ACT_* epilogue (reuses msl_qw4_raw_f16_epilogue; Grid=(ceil(dim/tg), B, 1)). */
        uint b = tg_pos.y;
        uint i = tg_pos.x * tg_size + tid;
        if (i < ep.dim) {
            ulong idx = ulong(b) * ulong(ep.dim) + ulong(i);
            buf_out[idx] = msl_qw4_raw_f16_epilogue(msl_sanitize_f32(buf_a[idx]), 0, ep.aux0, ep.alpha, ep.aux1);
        }
    }
}

/* Kernel QW4-10a: Parallel Stage 1 of Sovereign Tsallis-1.5 Sampler (Grid = (SCAR_QW4_SAMP_NUM_TGS, 1, 1), tg_size = 256).
 * Computes pre-sanitize any_finite, inv_temp scaling, presence-once anti-loop penalty via SRAM bloom filter,
 * per-TG zmax + exact per-TG Top-8 (Wave 2M-3, zero extra vocab scan), and resets d_cand_cnt[0] = 0u. */
kernel void k_qw4_tsallis15_stage1(
    constant ScarGpuQw4SampleParams& sp [[buffer(0)]],
    device const float* logits_in       [[buffer(1)]],
    device float*       logits_work     [[buffer(2)]],
    device const uint*  recent_tokens   [[buffer(3)]],
    device uint*        tg_any_fin      [[buffer(4)]], /* [SCAR_QW4_SAMP_NUM_TGS] */
    device float*       tg_zmax         [[buffer(5)]], /* [SCAR_QW4_SAMP_NUM_TGS] */
    device atomic_uint* d_cand_cnt      [[buffer(6)]], /* [1] */
    device float*       tg_top8_val     [[buffer(7)]], /* [SCAR_QW4_SAMP_NUM_TGS * SCAR_CAP_MARGIN_TOP_K] */
    device uint*        tg_top8_cnt     [[buffer(8)]], /* [SCAR_QW4_SAMP_NUM_TGS] */
    uint tg_x    [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tg_x == 0u && tid == 0u) {
        atomic_store_explicit(&d_cand_cnt[0], 0u, memory_order_relaxed);
    }
    threadgroup uint  s_rec[SCAR_QW4_RECENT_RING_CAP];
    threadgroup uint  s_cyc[SCAR_QW4_REACTIVE_MAX_PERIOD];
    threadgroup uint  s_bloom[8];
    threadgroup float s_red[32];
    threadgroup uint  s_idx[32];

    uint V = sp.vocab_size;
    float al_pen = msl_sanitize_f32(sp.anti_loop_pen);
    float r_pen  = msl_sanitize_f32(sp.reactive_pen);
    uint rlen = (al_pen > 0.0f || r_pen > 0.0f) ? min(sp.recent_len, SCAR_QW4_RECENT_RING_CAP) : 0u;
    uint cyc_p = (r_pen > 0.0f) ? min(scar_core_qw4_samp_cycle_period(sp.cycle_meta), min(rlen, SCAR_QW4_REACTIVE_MAX_PERIOD)) : 0u;
    uint rpos  = scar_core_qw4_samp_cycle_rpos(sp.cycle_meta);
    uint lnext = (r_pen > 0.0f) ? sp.loop_next_tok : SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    for (uint b = tid; b < 8u; b += tg_size) s_bloom[b] = 0u;
    for (uint r = tid; r < rlen; r += tg_size) s_rec[r] = recent_tokens[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (al_pen > 0.0f) {
            for (uint r = 0u; r < rlen; ++r) {
                uint rt = s_rec[r];
                s_bloom[(rt >> 5) & 7u] |= (1u << (rt & 31u));
            }
        }
        if (cyc_p > 0u) {
            for (uint k = 0u; k < cyc_p; ++k) {
                uint ct = s_rec[scar_core_qw4_recent_chron_idx(rlen, rpos, k)];
                s_cyc[k] = ct;
                s_bloom[(ct >> 5) & 7u] |= (1u << (ct & 31u));
            }
        }
        if (lnext < V) {
            s_bloom[(lnext >> 5) & 7u] |= (1u << (lnext & 31u));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_t = scar_core_qw4_sanitize_inv_temp_f32(sp.inv_temp);
    uint  local_fin = 0u;
    float loc_top[SCAR_CAP_MARGIN_TOP_K];
    for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) loc_top[j] = -SCAR_FLT_MAX_F32;
    uint  loc_cnt = 0u;
    ulong stride = ulong(num_tgs) * ulong(tg_size);
    for (ulong i64 = ulong(tg_x) * ulong(tg_size) + ulong(tid); i64 < ulong(V); i64 += stride) {
        uint i = uint(i64);
        float lv = logits_in[i];
        if (scar_core_isfinite_f32(lv)) local_fin = 1u;
        float v = msl_sanitize_f32(lv);
        if ((rlen > 0u || lnext < V) && ((s_bloom[(i >> 5) & 7u] & (1u << (i & 31u))) != 0u)) {
            if (al_pen > 0.0f) {
                for (uint r = 0u; r < rlen; ++r) {
                    if (s_rec[r] == i) {
                        v = msl_sanitize_f32(v - al_pen);
                        break; /* presence-once pre-temp repulsion: never ban repeated structural tokens */
                    }
                }
            }
            if (r_pen > 0.0f) {
                for (uint k = 0u; k < cyc_p; ++k) {
                    if (s_cyc[k] == i) {
                        v = msl_sanitize_f32(v - r_pen);
                        break;
                    }
                }
                if (i == lnext) {
                    v = msl_sanitize_f32(v - r_pen);
                }
            }
        }
        v = msl_sanitize_f32(v * inv_t);
        logits_work[i] = v;
        msl_top8_insert_f32(loc_top, loc_cnt, v);
    }

    uint any_f = msl_tg_reduce_max_uint(local_fin, s_idx, tid, tg_size);
    uint cur = 0u;
    uint k_out = 0u;
    float zmax = -SCAR_FLT_MAX_F32;
    for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) {
        float cand_v = (cur < loc_cnt) ? loc_top[cur] : -SCAR_FLT_MAX_F32;
        float best_v = msl_tg_reduce_max(cand_v, s_red, tid, tg_size);
        uint  cand_t = (cur < loc_cnt && cand_v == best_v) ? tid : 0xFFFFFFFFu;
        uint  win_t  = msl_tg_reduce_min_uint(cand_t, s_idx, tid, tg_size);
        if (win_t == 0xFFFFFFFFu) break;
        if (tid == win_t) ++cur;
        if (j == 0u) zmax = best_v;
        if (tid == 0u) tg_top8_val[tg_x * SCAR_CAP_MARGIN_TOP_K + j] = best_v;
        k_out = j + 1u;
    }
    if (tid == 0u) {
        tg_any_fin[tg_x]  = any_f;
        tg_zmax[tg_x]     = zmax;
        tg_top8_cnt[tg_x] = k_out;
    }
}

/* Kernel QW4-10b: Parallel Stage 2 Exact Support Filter (Grid = (SCAR_QW4_SAMP_NUM_TGS, 1, 1), tg_size = 256).
 * Exact mathematical bound for Tsallis-1.5: p_i > 0 => (z_i - zmax) >= -2.0 (margin -2.0001f, Sterbenz-exact). */
kernel void k_qw4_tsallis15_stage2(
    constant ScarGpuQw4SampleParams& sp [[buffer(0)]],
    device const float* logits_work     [[buffer(1)]],
    device const uint*  tg_any_fin      [[buffer(2)]],
    device const float* tg_zmax         [[buffer(3)]],
    device atomic_uint* d_cand_cnt      [[buffer(4)]],
    device uint*        d_cand_idx      [[buffer(5)]],
    device float*       d_cand_val      [[buffer(6)]],
    uint tg_x    [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint V = sp.vocab_size;
    if (V <= 1u) return;

    threadgroup float s_red[32];
    threadgroup uint  s_idx[32];

    uint  l_fin = 0u;
    float l_max = -SCAR_FLT_MAX_F32;
    for (uint g = tid; g < num_tgs; g += tg_size) {
        if (tg_any_fin[g] != 0u) l_fin = 1u;
        float zm = tg_zmax[g];
        if (zm > l_max) l_max = zm;
    }
    uint  any_fin = msl_tg_reduce_max_uint(l_fin, s_idx, tid, tg_size);
    float zmax    = msl_tg_reduce_max(l_max, s_red, tid, tg_size);
    if (any_fin == 0u) return;

    ulong stride = ulong(num_tgs) * ulong(tg_size);
    for (ulong i64 = ulong(tg_x) * ulong(tg_size) + ulong(tid); i64 < ulong(V); i64 += stride) {
        float z = logits_work[i64];
        if ((z - zmax) >= -SCAR_QW4_SAMP_FILTER_MARGIN_F32) {
            if (atomic_load_explicit(&d_cand_cnt[0], memory_order_relaxed) <= SCAR_QW4_SAMP_MAX_CANDS) {
                uint pos = atomic_fetch_add_explicit(&d_cand_cnt[0], 1u, memory_order_relaxed);
                if (pos < SCAR_QW4_SAMP_MAX_CANDS) {
                    d_cand_idx[pos] = uint(i64);
                    d_cand_val[pos] = z;
                }
            }
        }
    }
}

/* Kernel QW4-10c: Stage 3 Sovereign Post-Transformer Readout (Tsallis-1.5 + Zero-Sync m_8 Auto-Temp + 0xFFFFFFFFu Vacuum + Noble-8 QMC).
 * Fast path (1 <= cand_cnt <= 1024): ascending-ID bitonic sort in SRAM (12.25 KiB) -> exact msl_tsallis15_tg + QMC.
 * Fallback (cand_cnt == 0 || cand_cnt > 1024): seamless exact full-vocab msl_tsallis15_dev + QMC. */
kernel void k_qw4_tsallis15_stage3(
    constant ScarGpuQw4SampleParams& sp [[buffer(0)]],
    device const float* logits_work     [[buffer(1)]],
    device float*       probs_work      [[buffer(2)]],
    device const uint*  tg_any_fin      [[buffer(3)]],
    device const float* tg_zmax         [[buffer(4)]],
    device const uint*  d_cand_cnt      [[buffer(5)]],
    device const uint*  d_cand_idx      [[buffer(6)]],
    device const float* d_cand_val      [[buffer(7)]],
    device uint*        out_meta        [[buffer(8)]], /* [5]: chosen_tok, is_vacuum, support_size, as_uint(max_prob), as_uint(cap_margin_m8) */
    device const float* tg_top8_val     [[buffer(9)]], /* [SCAR_QW4_SAMP_NUM_TGS * SCAR_CAP_MARGIN_TOP_K] */
    device const uint*  tg_top8_cnt     [[buffer(10)]],/* [SCAR_QW4_SAMP_NUM_TGS] */
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint V = sp.vocab_size;
    if (V == 0u) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u;
            out_meta[2] = 0u;
            out_meta[3] = 0u;
            out_meta[4] = 0u;
        }
        return;
    }

    threadgroup uint  s_cidx[SCAR_QW4_SAMP_MAX_CANDS];   /* 4 KiB */
    threadgroup float s_cval[SCAR_QW4_SAMP_MAX_CANDS];   /* 4 KiB */
    threadgroup float s_cprobs[SCAR_QW4_SAMP_MAX_CANDS]; /* 4 KiB */
    threadgroup float s_red[32];                         /* 128 B */
    threadgroup uint  s_idx[32];                         /* 128 B */

    uint  l_fin = 0u;
    float l_max = -SCAR_FLT_MAX_F32;
    for (uint g = tid; g < SCAR_QW4_SAMP_NUM_TGS; g += tg_size) {
        if (tg_any_fin[g] != 0u) l_fin = 1u;
        float zm = tg_zmax[g];
        if (zm > l_max) l_max = zm;
    }
    uint  any_fin = msl_tg_reduce_max_uint(l_fin, s_idx, tid, tg_size);
    float zmax    = msl_tg_reduce_max(l_max, s_red, tid, tg_size);
    if (any_fin == 0u) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u;
            out_meta[2] = 0u;
            out_meta[3] = 0u;
            out_meta[4] = 0u;
        }
        return;
    }

    if (V == 1u) {
        if (tid == 0u) {
            bool is_vac = (1.0f < sp.vacuum_kappa);
            out_meta[0] = is_vac ? SCAR_QW4_VACUUM_TOKEN_SENTINEL : 0u;
            out_meta[1] = is_vac ? 1u : 0u;
            out_meta[2] = 1u;
            out_meta[3] = as_type<uint>(1.0f);
            out_meta[4] = 0u;
        }
        return;
    }

    uint ccnt = d_cand_cnt[0];
    /* Wave 2M-3: Always-on exact Top-8 margin m_8 via Stage-1 per-TG Top-8 SRAM merge (0 DRAM vocab scan, 0.0-ULP when cap_gain==0). */
    const float inv_t = scar_core_qw4_sanitize_inv_temp_f32(sp.inv_temp);
    float scaled_m8 = msl_top8_margin_tg_top8(
        tg_top8_val, tg_top8_cnt, V, s_red, s_idx, tid, tg_size);
    float cap_m8 = scar_core_qw4_unscale_m8_2e_f32(scaled_m8, inv_t);
    float cap_gain_mult = 1.0f;

    if (ccnt >= 1u && ccnt <= SCAR_QW4_SAMP_MAX_CANDS) {
        uint n_pad = 1u;
        while (n_pad < ccnt) n_pad <<= 1;

        for (uint i = tid; i < n_pad; i += tg_size) {
            if (i < ccnt) {
                s_cidx[i] = d_cand_idx[i];
                s_cval[i] = d_cand_val[i];
            } else {
                s_cidx[i] = 0xFFFFFFFFu;
                s_cval[i] = -SCAR_FLT_MAX_F32;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Law-3 tg_size-agnostic parallel bitonic sort by ascending token ID (0-ULP Noble-8 QMC parity!) */
        for (uint k = 2u; k <= n_pad; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint i = tid; i < n_pad; i += tg_size) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0u);
                        uint id_i = s_cidx[i];
                        uint id_j = s_cidx[ixj];
                        if ((asc && id_i > id_j) || (!asc && id_i < id_j)) {
                            float vi = s_cval[i];
                            s_cidx[i]   = id_j;
                            s_cidx[ixj] = id_i;
                            s_cval[i]   = s_cval[ixj];
                            s_cval[ixj] = vi;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (sp.cap_gain > 0.0f) {
            cap_gain_mult = scar_core_qw4_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
            /* Wave 2J-1b: Pre-cap_gain exact 1-pass Tsallis-1.5 vacuum guard (prevents noise sharpening from masking 0xFFFFFFFFu abstention!). */
            if (cap_gain_mult != 1.0f && sp.vacuum_kappa > 0.0f && ccnt > 1u) {
                if (sp.vacuum_kappa > 1.0f) {
                    cap_gain_mult = 1.0f;
                } else {
                    float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(sp.vacuum_kappa);
                    float2 l_svac = float2(0.0f, 0.0f);
                    for (uint i = tid; i < ccnt; i += tg_size) {
                        l_svac = msl_dd_add(l_svac, float2(scar_core_tsallis15_vac_term_f32(s_cval[i], zmax, sqrt_k), 0.0f));
                    }
                    float2 sv_dd = msl_tg_reduce_sum_dd(l_svac, s_red, tid, tg_size);
                    if (scar_core_tsallis15_vac_allows_cap_gain_f32(sv_dd.x + sv_dd.y) == 0) cap_gain_mult = 1.0f;
                }
            }
            if (cap_gain_mult != 1.0f) {
                for (uint i = tid; i < ccnt; i += tg_size) {
                    s_cval[i] = msl_sanitize_f32((s_cval[i] - zmax) * cap_gain_mult);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (ccnt == 1u) {
            if (tid == 0u) s_cprobs[0] = 1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            (void)msl_tsallis15_tg(s_cval, s_cprobs, s_red, ccnt, tid, tg_size);
        }

        uint  l_supp = 0u;
        float l_maxp = 0.0f;
        for (uint i = tid; i < ccnt; i += tg_size) {
            float pr = s_cprobs[i];
            if (pr > 0.0f) {
                l_supp++;
                if (pr > l_maxp) l_maxp = pr;
            }
        }
        float max_p  = msl_tg_reduce_max(l_maxp, s_red, tid, tg_size);
        float supp_f = msl_tg_reduce_sum(float(l_supp), s_red, tid, tg_size);
        uint  supp   = uint(supp_f + 0.5f);

        if (supp == 0u || max_p < sp.vacuum_kappa) {
            if (tid == 0u) {
                out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                out_meta[1] = 1u;
                out_meta[2] = supp;
                out_meta[3] = as_type<uint>(max_p);
                out_meta[4] = as_type<uint>(cap_m8);
            }
            return;
        }

        uint chosen_k = msl_tg_tsallis15_select_qmc_generic(s_cprobs, 0u, ccnt, sp.u_qmc, s_red, s_idx, tid, tg_size);
        if (tid == 0u) {
            out_meta[0] = s_cidx[chosen_k];
            out_meta[1] = 0u;
            out_meta[2] = supp;
            out_meta[3] = as_type<uint>(max_p);
            out_meta[4] = as_type<uint>(cap_m8);
        }
        return;
    }

    /* Full-vocab exact fallback (e.g., flat logits where cand_cnt > 1024) */
    if (sp.cap_gain > 0.0f) {
        cap_gain_mult = scar_core_qw4_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
        if (cap_gain_mult != 1.0f && sp.vacuum_kappa > 0.0f) {
            if (sp.vacuum_kappa > 1.0f) {
                cap_gain_mult = 1.0f;
            } else {
                float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(sp.vacuum_kappa);
                float2 l_svac = float2(0.0f, 0.0f);
                for (uint i = tid; i < V; i += tg_size) {
                    l_svac = msl_dd_add(l_svac, float2(scar_core_tsallis15_vac_term_f32(logits_work[i], zmax, sqrt_k), 0.0f));
                }
                float2 sv_dd = msl_tg_reduce_sum_dd(l_svac, s_red, tid, tg_size);
                if (scar_core_tsallis15_vac_allows_cap_gain_f32(sv_dd.x + sv_dd.y) == 0) cap_gain_mult = 1.0f;
            }
        }
    }
    if (cap_gain_mult != 1.0f) {
        for (uint i = tid; i < V; i += tg_size) {
            probs_work[i] = msl_sanitize_f32((logits_work[i] - zmax) * cap_gain_mult);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_tsallis15_dev(probs_work, probs_work, s_red, 0.0f, V, tid, tg_size);
    } else {
        msl_tsallis15_dev(logits_work, probs_work, s_red, zmax, V, tid, tg_size);
    }

    uint  l_supp = 0u;
    float l_maxp = 0.0f;
    for (uint i = tid; i < V; i += tg_size) {
        float pr = probs_work[i];
        if (pr > 0.0f) {
            l_supp++;
            if (pr > l_maxp) l_maxp = pr;
        }
    }
    float max_p  = msl_tg_reduce_max(l_maxp, s_red, tid, tg_size);
    float supp_f = msl_tg_reduce_sum(float(l_supp), s_red, tid, tg_size);
    uint  supp   = uint(supp_f + 0.5f);

    if (supp == 0u || max_p < sp.vacuum_kappa) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u;
            out_meta[2] = supp;
            out_meta[3] = as_type<uint>(max_p);
            out_meta[4] = as_type<uint>(cap_m8);
        }
        return;
    }

    uint chosen = msl_tg_tsallis15_select_qmc_u32(probs_work, 0u, V, sp.u_qmc, s_red, s_idx, tid, tg_size);
    if (tid == 0u) {
        out_meta[0] = chosen;
        out_meta[1] = 0u;
        out_meta[2] = supp;
        out_meta[3] = as_type<uint>(max_p);
        out_meta[4] = as_type<uint>(cap_m8);
    }
}

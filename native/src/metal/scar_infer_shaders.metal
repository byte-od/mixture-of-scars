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
 *   7. 2x2 Schur Complement + Strang (r_tile=16) Symplectic Cayley-Woodbury + In-Generator top_k 2-bit MoS
 *   8. Tsallis-1.5 (Entmax-1.5 Zero-Softmax) SphericalCapSimplexHead + 0x00 Vacuum Abstention
 *
 * All kernels strictly obey Apple Silicon's <= 32 KiB (32768 B) threadgroup SRAM ceiling.
 * Zero PyTorch, Zero MPSGraph, Zero BNNS, Zero Autograd, Zero Gaussian, Zero Host Sync.
 */

#include <metal_stdlib>
using namespace metal;

/* ============================================================================
 * 0. Shared Dispatch Parameter Structs (16-byte aligned, C++20 <-> MSL ABI)
 * ============================================================================ */

struct ScarMslIndirectArgs {
    uint threadgroupsPerGrid[3];
};

struct ScarMslFrontendParams {
    uint  B;
    uint  T;
    uint  vocab_size;
    uint  d_form;
    uint  d_world;
    uint  f2_max_patch_bytes;
    float f2_coalesce_theta;
    float s1_g0_theta;
    float s2_surprise_theta;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct ScarMslGemmParams {
    uint  N_max;
    uint  O;
    uint  I;
    uint  r_s;
    float tau_base;
    float gamma_scar;
    uint  use_indirect;
    uint  tier_slot;      /* 0 = direct N_max, 1 = S12 count, 2 = S2 count, 3 = T_pulsos */
};

struct ScarMslBusParams {
    uint  B;
    uint  d_form;
    uint  d_world;
    uint  d_bus;
    uint  d_key;
    uint  num_subspaces;
    uint  wy_chunk_size;
    uint  ring_len;
    uint  biorth_slots;
    uint  biorth_buckets;
    uint  has_uscar;
    uint  uscar_num_buckets;
    uint  uscar_max_leaf_cap;
    uint  uscar_num_cartridges;
    uint  uscar_top_m;
    float s1_g0_theta;
    float s2_surprise_theta;
    uint  lean_mode;
    uint  enable_proper_time_phase;
    uint  has_behrens_scharf;
    uint  has_tri_compass;
    uint  qkv_rows;
    uint  pad1;
    uint  pad2;
};

struct ScarMslFlowPrepParams {
    uint  d_cond;
    uint  d_bus;
    uint  out_dim_padded;
    float tau_val;
    uint  tier_slot;      /* 1 = S12, 2 = S2 */
    uint  has_tau4;
    uint  pad0;
    uint  pad1;
};

struct ScarMslCayleyMosParams {
    uint  D;
    uint  d_pole;
    uint  d_partner;
    uint  d_bus;
    uint  base_rank;
    uint  base_active;
    uint  num_mos_experts;
    uint  mos_top_k;
    uint  mos_rank;
    float dt;
    uint  tier_slot;      /* 1 = S12, 2 = S2 */
    uint  has_mos;
};

struct ScarMslMixerParams {
    uint  d_target;
    uint  tier_slot;
    float dt_mix;
    uint  pad0;
};

struct ScarMslHeadParams {
    uint  B;
    uint  T;
    uint  vocab_size;
    uint  d_form;
    uint  d_world;
    uint  d_bus;
    float vacuum_kappa;
    uint  pad0;
};

struct ScarMslPoint3DParams {
    uint  d_world;
    uint  num_points;
    uint  p0;
    uint  cnt;
    float tau;
    float dt;
    uint  pad0;
    uint  pad1;
};

struct ScarMslUscarQueryParams {
    uint n_rows;
    uint d_world;
    uint d_bus;
    uint uscar_num_buckets;
    uint uscar_max_leaf_cap;
    uint uscar_num_cartridges;
    uint uscar_top_m;
    uint count_hits;
};

struct ScarMslGjCayleyParams {
    uint  n_rows;
    uint  D;
    uint  rb;
    uint  do_cayley;
    float dt;
    uint  pack_next_cond;
    uint  d_bus;
    uint  next_cond_padded;
};

struct ScarMslGhostJumpParams {
    uint  V;
    uint  df;
    uint  dw;
    uint  db;
    uint  dk;
    uint  num_subspaces;
    uint  ring_len;
    uint  biorth_slots;
    uint  prefix_len;
    uint  K_br;
    uint  H_st;
    uint  out_qkv;
    uint  step_idx;          /* 0xFFFFFFFFu = root seed (n_rows=1); 0..H_st-1 = branch step (n_rows=K_br) */
    uint  n_rows;            /* 1 for root seed, K_br for branch steps */
    uint  in_ff_padded;      /* Cycle-0 FLOW_F padded input cols (0 if num_cycles == 0) */
    uint  in_fw_padded;      /* Cycle-0 FLOW_W padded input cols (0 if num_cycles == 0) */
    float anti_loop_penalty;
    uint  lean_mode;
    uint  has_golden_u;
    uint  has_behrens_scharf;
    uint  has_tri_compass;
    uint  has_uscar;
    uint  has_value_pole;
    uint  has_h_prev;
    uint  has_h_origin;
    uint  enable_proper_time_phase;
    uint  num_cycles;
    uint  rep_tail_byte;     /* non-zero repeat tail byte when prefix_len>=2 && p[-1]==p[-2], else 0 */
};

struct ScarMslUScarBucketDir {
    uint   bucket_id;
    uint   leaf_count;
    uint   active_count;
    uint   pad0;
    ulong  centroid_e8_off;
    ulong  poles_block_off;
    ulong  dual_poles_off;
    ulong  cholesky_l_off;
    ulong  self_gain_off;
    ulong  reserved;
};

struct ScarMslUScarMeta {
    ulong  cartridge_hash;
    ulong  doc_hash;
    uint   bucket_id;
    ushort local_slot;
    ushort r_eff;
    uint   flags;
    float  horizon_kappa;
    ulong  pole_off;
    ulong  a_off;
    ulong  b_off;
    uint   slot_crc32;
    uint   pad1;
};

struct ScarMslSci2DGatherParams {
    uint rows;
    uint cols;
    uint blocks_per_row;
    uint codec_mode;
    uint scar_rank;
    uint subflags2d;
    uint num_blocks;
    uint num_queries;
    uint deq_offset;
    uint gamma_offset;
    uint ta_offset;
    uint tb_offset;
    uint codes_offset;
    uint scales_offset;
    uint zmask_offset;
    uint nzero_offset;
    uint spikes_offset;
    uint num_spikes;
    uint zmask_active_cnt;
    uint nzero_active_cnt;
    uint dir_words;
    uint nan_offset;
    uint nan_active_cnt;
    uint pad0;
};

struct ScarMslObliqueProjParams {
    uint dim;
    uint num_frames;
    uint eff_rank;
    uint pad0;
};

/* ============================================================================
 * 1. IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Primitives (FTZ-Immune!)
 * ============================================================================ */

inline uint msl_f32_to_bits(float x) { return as_type<uint>(x); }
inline float msl_bits_to_f32(uint u) { return as_type<float>(u); }

#define SCAR_M2E_FN          inline
#define SCAR_M2E_U32         uint
#define SCAR_M2E_U8          uchar
#define SCAR_M2E_THR_PTR(T)  thread T*
#define SCAR_M2E_F32_BITS    msl_f32_to_bits
#define SCAR_M2E_BITS_F32    msl_bits_to_f32
#define SCAR_M2E_SQRTF(x)    sqrt(x)
#define SCAR_M2E_FLT_MAX     3.402823466e+38f
#include "scar_math_2e_core.inc"
#undef SCAR_M2E_FLT_MAX
#undef SCAR_M2E_SQRTF
#undef SCAR_M2E_BITS_F32
#undef SCAR_M2E_F32_BITS
#undef SCAR_M2E_THR_PTR
#undef SCAR_M2E_U8
#undef SCAR_M2E_U32
#undef SCAR_M2E_FN

inline float msl_sanitize_f32(float x) { return scar_core_sanitize_f32(x); }
inline float msl_abs_f32(float x) { return scar_core_abs_f32(x); }
inline float msl_pow2_exact_f32(int e) { return scar_core_pow2_exact_f32(e); }
inline float msl_f16_to_f32(ushort h) { return float(as_type<half>(h)); }

/* Bit-exact IEEE-754 frexp immune to Apple Silicon GPU hardware FTZ on subnormals */
inline float msl_frexp_ieee_bits(uint bits, thread int& out_e) {
    uint mag = bits & 0x7FFFFFFFu;
    uint exp_u = (bits >> 23) & 0xFFu;
    if (mag == 0u || exp_u == 0xFFu) {
        out_e = 0;
        return 0.0f;
    }
    uint sign = bits & 0x80000000u;
    if (exp_u != 0u) {
        out_e = int(exp_u) - 126;
        return as_type<float>(sign | 0x3F000000u | (bits & 0x007FFFFFu));
    }
    /* Subnormal: mant in [1, 0x7FFFFF], clz(mant) in [9, 31] */
    uint mant = bits & 0x007FFFFFu;
    uint lz = clz(mant);
    uint shift = lz - 8u; /* shifts leading 1 into bit 23 */
    uint norm_m = (mant << shift) & 0x007FFFFFu;
    out_e = -117 - int(lz);
    return as_type<float>(sign | 0x3F000000u | norm_m);
}

/* Normalized (mantissa in ±[0.5, 1.0), base-2 exponent) adder immune to FTZ & overflow */
inline void msl_add_scaled_2e_f32(
    float a_m, int a_e,
    float b_m, int b_e,
    thread float& out_m, thread int& out_e
) {
    if (a_m == 0.0f) { out_m = b_m; out_e = b_e; return; }
    if (b_m == 0.0f) { out_m = a_m; out_e = a_e; return; }
    if (a_e < b_e) {
        float tm = a_m; a_m = b_m; b_m = tm;
        int te = a_e; a_e = b_e; b_e = te;
    }
    int diff = a_e - b_e;
    if (diff > 26) {
        out_m = a_m;
        out_e = a_e;
        return;
    }
    float sum_m = a_m + b_m * msl_pow2_exact_f32(-diff);
    if (sum_m == 0.0f) {
        out_m = 0.0f;
        out_e = 0;
        return;
    }
    int e_adj = 0;
    out_m = msl_frexp_ieee_bits(as_type<uint>(sum_m), e_adj);
    out_e = a_e + e_adj;
}

/* Overflow-safe & FTZ-immune unified-exponent bilateral Ruiz 2^E + FP16 unscaling */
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
    float m_prod = (m_eq * m_rm) * m_cm;
    int e_mp = 0;
    float m_norm = msl_frexp_ieee_bits(as_type<uint>(m_prod), e_mp);
    if (m_norm == 0.0f) return 0.0f;
    uint mb = as_type<uint>(m_norm);
    uint sign = mb & 0x80000000u;
    uint frac24 = 0x00800000u | (mb & 0x007FFFFFu);
    int E = e_eq + e_rm + e_cm + e_mp + re + ce;
    if (E > 128) {
        return as_type<float>(sign | 0x7F7FFFFFu);
    }
    if (E >= -125) {
        uint exp_u = uint(E + 126);
        return as_type<float>(sign | (exp_u << 23) | (frac24 & 0x007FFFFFu));
    }
    if (E >= -149) {
        uint shift = uint(-125 - E); /* in [1, 24] */
        uint q = frac24 >> shift;
        uint rem = frac24 & ((1u << shift) - 1u);
        uint half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            ++q;
        }
        return as_type<float>(sign | q);
    }
    return 0.0f;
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
    bool prescale = (s_buf[0] > 5.0e36f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = prescale ? (orig * 0.015625f) : orig;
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
        const float kMaxPre8 = 3.402823466e+38f * 0.125f; /* exact FLT_MAX * 2^{-3} = 0x1.fffffep+124f */
        s_buf[tid] = msl_sanitize_f32(clamp(s_buf[tid], -kMaxPre8, kMaxPre8) * 8.0f);
    } else {
        s_buf[tid] *= 0.125f;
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
    uint bit = blk & 63u;
    ulong dw = dir[w];
    if (((dw >> bit) & 1UL) == 0UL) return 0UL;
    ulong below = (bit == 0u) ? 0UL : ((1UL << bit) - 1UL);
    ulong slot = ulong(pref[w]) + ulong(popcount(dw & below));
    if (slot >= ulong(active_cnt)) return 0UL;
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

inline float msl_algebraic_sigmoid_f32(float x) {
    return scar_core_algebraic_sigmoid_f32(x);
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
    const float pi  = 3.14159265358979323846f;
    const float phi = 1.61803398874989484820f;
    out4[0] = cos(pi * tau_val);
    out4[1] = sin(pi * tau_val);
    out4[2] = cos(pi * phi * tau_val);
    out4[3] = sin(pi * phi * tau_val);
}

/* Single-source delimiter byte predicate from scar_math_2e_core.inc */
inline bool msl_is_delimiter_byte(uchar b) {
    return scar_core_is_delimiter_byte(b) != 0;
}

inline float msl_rademacher0(uint idx) {
    ulong x = (ulong(idx) * 0xD1B54A32D192ED03UL) + 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    x = x ^ (x >> 31);
    return ((x & 1UL) != 0UL) ? -1.0f : 1.0f;
}

/* Hardware 32-lane SIMD-group FWHT-64 */
inline void msl_fwht64_simd32(thread float& v0, thread float& v1, uint lane) {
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
        float mx = -3.402823466e+38f;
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

inline float msl_unit_row_2e_tg(
    threadgroup float* s_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(s_vec[i]);
        s_vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (uint i = tid; i < D; i += tg_size) s_vec[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return 0.0f;
    }
    float2 local_sq = float2(0.0f, 0.0f);
    for (uint i = tid; i < D; i += tg_size) {
        float xs = (s_vec[i] * s1) * s2;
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
    float nrm_s = max(s0 + ((s0 > 0.0f) ? (rem / (2.0f * s0)) : 0.0f), 1e-12f);
    float inv_nrm = 1.0f / nrm_s;
    for (uint i = tid; i < D; i += tg_size) {
        s_vec[i] = ((s_vec[i] * s1) * s2) * inv_nrm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return msl_sanitize_f32((nrm_s * inv_s1) * inv_s2);
}

inline float msl_safe_state_cos_serial(
    device const float* q_unit,
    device const float* k_vec,
    uint D
) {
    float amax = 0.0f;
    bool all_fin = true;
    for (uint c = 0u; c < D; ++c) {
        uint bits = msl_f32_to_bits(k_vec[c]);
        if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) all_fin = false;
        float av = msl_abs_f32(msl_sanitize_f32(k_vec[c]));
        if (av > amax) amax = av;
    }
    if (amax <= 0.0f) return 0.0f;
    if (all_fin && amax >= 1e-4f && amax <= 2.0f) {
        float dp = 0.0f, n2 = 0.0f;
        for (uint c = 0u; c < D; ++c) {
            float kv = k_vec[c];
            dp += q_unit[c] * kv;
            n2 += kv * kv;
        }
        if (n2 >= 0.25f) {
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
    return (n2 > 1e-24f) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
}

inline float msl_safe_state_dot_serial(
    device const float* q_unit,
    device const float* v_vec,
    uint D
) {
    float amax = 0.0f;
    bool all_fin = true;
    for (uint c = 0u; c < D; ++c) {
        uint bits = msl_f32_to_bits(v_vec[c]);
        if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) all_fin = false;
        float av = msl_abs_f32(msl_sanitize_f32(v_vec[c]));
        if (av > amax) amax = av;
    }
    if (amax <= 0.0f) return 0.0f;
    if (all_fin && amax <= 1e15f) {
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

inline float msl_safe_state_cos_tg(
    threadgroup const float* u_tg,
    uint u_mod,
    device const float* k_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float loc_max = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float av = msl_abs_f32(msl_sanitize_f32(k_vec[c]));
        if (av > loc_max) loc_max = av;
    }
    float amax = msl_tg_reduce_max(loc_max, s_red, tid, tg_size);
    if (amax <= 0.0f) return 0.0f;
    if (amax >= 1e-4f && amax <= 2.0f) {
        float loc_dp = 0.0f, loc_n2 = 0.0f;
        for (uint c = tid; c < D; c += tg_size) {
            float kv = msl_sanitize_f32(k_vec[c]);
            loc_dp += u_tg[c % u_mod] * kv;
            loc_n2 += kv * kv;
        }
        float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
        float n2 = msl_tg_reduce_sum(loc_n2, s_red, tid, tg_size);
        if (n2 >= 0.25f) {
            return msl_sanitize_f32(dp * rsqrt(n2));
        }
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float loc_dp = 0.0f, loc_n2 = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float kv = (msl_sanitize_f32(k_vec[c]) * s1) * s2;
        loc_dp += u_tg[c % u_mod] * kv;
        loc_n2 += kv * kv;
    }
    float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
    float n2 = msl_tg_reduce_sum(loc_n2, s_red, tid, tg_size);
    return (n2 > 1e-24f) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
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
            uint bits = msl_f32_to_bits(k_row[c]);
            if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) all_fin = false;
            float av = msl_abs_f32(msl_sanitize_f32(k_row[c]));
            if (av > amax) amax = av;
        }
        if (all_fin && amax <= 2.0f) {
            float n2 = 0.0f;
            for (uint c = 0u; c < Dk; ++c) n2 += k_row[c] * k_row[c];
            if (n2 >= 0.25f && n2 <= 4.0f) continue;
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
        float inv_n = (n2 > 1e-24f) ? rsqrt(n2) : 0.0f;
        for (uint c = 0u; c < Dk; ++c) {
            k_row[c] = ((msl_sanitize_f32(k_row[c]) * s1) * s2) * inv_n;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

inline void msl_zero_preserving_sat_tg(
    threadgroup float* s_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(s_vec[i]);
        s_vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    if (amax == 0.0f) {
        for (uint i = tid; i < D; i += tg_size) s_vec[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (amax > 1e15f) {
        msl_unit_row_2e_tg(s_vec, s_red, D, tid, tg_size);
        return;
    }
    float local_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = s_vec[i];
        local_sq += v * v;
    }
    float sum_sq = msl_tg_reduce_sum(local_sq, s_red, tid, tg_size);
    float scale = rsqrt(1.0f + sum_sq);
    for (uint i = tid; i < D; i += tg_size) s_vec[i] *= scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* Arbitrary-D (<= 4096+) FTZ-immune 2^E unit-row normalizer directly on device memory (zero 2048 SRAM cap) */
inline float msl_unit_row_2e_dev(
    device float*      d_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(d_vec[i]);
        d_vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (uint i = tid; i < D; i += tg_size) d_vec[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        return 0.0f;
    }
    float2 local_sq = float2(0.0f, 0.0f);
    for (uint i = tid; i < D; i += tg_size) {
        float xs = (d_vec[i] * s1) * s2;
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
    float nrm_s = max(s0 + ((s0 > 0.0f) ? (rem / (2.0f * s0)) : 0.0f), 1e-12f);
    float inv_nrm = 1.0f / nrm_s;
    for (uint i = tid; i < D; i += tg_size) {
        d_vec[i] = ((d_vec[i] * s1) * s2) * inv_nrm;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return msl_sanitize_f32((nrm_s * inv_s1) * inv_s2);
}

inline void msl_zero_preserving_sat_dev(
    device float*      d_vec,
    threadgroup float* s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float local_amax = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = msl_sanitize_f32(d_vec[i]);
        d_vec[i] = v;
        float av = msl_abs_f32(v);
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    if (amax == 0.0f) {
        for (uint i = tid; i < D; i += tg_size) d_vec[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        return;
    }
    if (amax > 1e15f) {
        msl_unit_row_2e_dev(d_vec, s_red, D, tid, tg_size);
        return;
    }
    float local_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = d_vec[i];
        local_sq += v * v;
    }
    float sum_sq = msl_tg_reduce_sum(local_sq, s_red, tid, tg_size);
    float scale = rsqrt(1.0f + sum_sq);
    for (uint i = tid; i < D; i += tg_size) d_vec[i] *= scale;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
        uint bits = msl_f32_to_bits(raw);
        if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) loc_bad = 1.0f;
        float av = msl_abs_f32(msl_sanitize_f32(raw));
        if (av > loc_amax) loc_amax = av;
    }
    float any_bad = msl_tg_reduce_max(loc_bad, s_red, tid, tg_size);
    float amax    = msl_tg_reduce_max(loc_amax, s_red, tid, tg_size);
    if (any_bad == 0.0f && amax <= 2.0f) {
        if (amax == 0.0f) return 0.0f;
        float loc_sq = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = d_vec[i];
            loc_sq += v * v;
        }
        float n2 = msl_tg_reduce_sum(loc_sq, s_red, tid, tg_size);
        if (n2 >= 0.25f && n2 <= 4.0f) {
            return n2;
        }
    }
    float nrm = msl_unit_row_2e_dev(d_vec, s_red, D, tid, tg_size);
    return (nrm > 0.0f) ? 1.0f : 0.0f;
}

inline float msl_safe_state_cos_dev(
    device const float* u_unit,
    device const float* k_vec,
    threadgroup float*  s_red,
    uint D,
    uint tid,
    uint tg_size
) {
    float loc_max = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float av = msl_abs_f32(msl_sanitize_f32(k_vec[c]));
        if (av > loc_max) loc_max = av;
    }
    float amax = msl_tg_reduce_max(loc_max, s_red, tid, tg_size);
    if (amax <= 0.0f) return 0.0f;
    if (amax >= 1e-4f && amax <= 2.0f) {
        float loc_dp = 0.0f, loc_n2 = 0.0f;
        for (uint c = tid; c < D; c += tg_size) {
            float kv = msl_sanitize_f32(k_vec[c]);
            loc_dp += u_unit[c] * kv;
            loc_n2 += kv * kv;
        }
        float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
        float n2 = msl_tg_reduce_sum(loc_n2, s_red, tid, tg_size);
        if (n2 >= 0.25f) {
            return msl_sanitize_f32(dp * rsqrt(n2));
        }
    }
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) return 0.0f;
    float loc_dp = 0.0f, loc_n2 = 0.0f;
    for (uint c = tid; c < D; c += tg_size) {
        float kv = (msl_sanitize_f32(k_vec[c]) * s1) * s2;
        loc_dp += u_unit[c] * kv;
        loc_n2 += kv * kv;
    }
    float dp = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
    float n2 = msl_tg_reduce_sum(loc_n2, s_red, tid, tg_size);
    return (n2 > 1e-24f) ? msl_sanitize_f32(dp * rsqrt(n2)) : 0.0f;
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
    float lo = -2.0f;
    float hi = -2.0f / sqrt(float(max(V, 1u)));
    for (int it = 0; it < 28; ++it) {
        float mid = 0.5f * (lo + hi);
        float psum = 0.0f;
        for (uint i = tid; i < V; i += tg_size) {
            float zi = max(msl_sanitize_f32(scores[i]) - zmax, -16.0f);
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
    float lsum = 0.0f;
    for (uint i = tid; i < V; i += tg_size) {
        float zi = max(msl_sanitize_f32(scores[i]) - zmax, -16.0f);
        float d = 0.5f * (zi - tau);
        float p = (d > 0.0f) ? (d * d) : 0.0f;
        probs[i] = p;
        lsum += p;
    }
    float p_tot = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    if (p_tot > 1e-20f) {
        float inv_p = 1.0f / p_tot;
        for (uint i = tid; i < V; i += tg_size) probs[i] *= inv_p;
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
        float zi = max(msl_sanitize_f32(scores[i]) - zmax, -16.0f);
        float d = 0.5f * (zi - tau);
        if (d > 0.0f) lsum += d * d;
    }
    float p_tot = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    if (p_tot > 1e-20f) {
        float zi_tok = max(msl_sanitize_f32(scores[tok_t]) - zmax, -16.0f);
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
    float lmax = -3.402823466e+38f;
    for (uint i = tid; i < V; i += tg_size) {
        float z = msl_sanitize_f32(s_scores[i]);
        if (z > lmax) lmax = z;
    }
    float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
    float tau = msl_tsallis15_probs_generic(s_scores, s_probs, s_red, zmax, V, tid, tg_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return clamp(zmax + tau, -3.402823466e+38f, 3.402823466e+38f);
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
    uint k_cap = min(8u, V);
    float loc_val[8];
    uint  loc_idx[8];
    for (uint j = 0u; j < 8u; ++j) {
        loc_val[j] = -3.402823466e+38f;
        loc_idx[j] = 0xFFFFFFFFu;
    }
    for (uint v = tid; v < V; v += tg_size) {
        float cv = msl_sanitize_f32(d_logits_row[v]);
        if (cv > loc_val[7] || (cv == loc_val[7] && v < loc_idx[7])) {
            uint pos = 7u;
            while (pos > 0u && (cv > loc_val[pos - 1u] || (cv == loc_val[pos - 1u] && v < loc_idx[pos - 1u]))) {
                loc_val[pos] = loc_val[pos - 1u];
                loc_idx[pos] = loc_idx[pos - 1u];
                --pos;
            }
            loc_val[pos] = cv;
            loc_idx[pos] = v;
        }
    }
    float m8 = 0.0f;
    if (V > 1u && k_cap > 0u) {
        uint cur = 0u;
        float top0 = 0.0f;
        float top_sum = 0.0f;
        uint lane = tid & 31u;
        uint simd_id = tid >> 5u;
        uint num_sg = (tg_size + 31u) >> 5u;
        for (uint j = 0u; j < k_cap; ++j) {
            float cand_v = (cur < 8u && loc_idx[cur] != 0xFFFFFFFFu) ? loc_val[cur] : -3.402823466e+38f;
            float best_v = msl_tg_reduce_max(cand_v, s_red, tid, tg_size);
            uint cand_i = (cur < 8u && loc_idx[cur] != 0xFFFFFFFFu && cand_v == best_v) ? loc_idx[cur] : 0xFFFFFFFFu;
            uint sg_min = simd_min(cand_i);
            if (lane == 0u) s_idx[simd_id] = sg_min;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                uint v_idx = (lane < num_sg) ? s_idx[lane] : 0xFFFFFFFFu;
                uint tot_min = simd_min(v_idx);
                if (lane == 0u) s_idx[0] = tot_min;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint win_idx = s_idx[0];
            if (cur < 8u && loc_idx[cur] == win_idx && win_idx != 0xFFFFFFFFu) {
                ++cur;
            }
            if (j == 0u) top0 = best_v;
            top_sum += best_v;
        }
        m8 = max(0.0f, top0 - (top_sum / float(k_cap)));
    }
    float ht = msl_sanitize_f32(head_temp);
    float cg = clamp(msl_sanitize_f32(cap_gain_raw), 0.0f, 4.0f);
    float adapt = cg / (1.0f + 6.0f * m8);
    float t_eff = msl_sanitize_f32(ht / (1.0f + adapt));

    float local_zmax = -3.402823466e+38f;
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
    uint sh = shift & 63u;
    return (c & ~63u) + ((c - sh) & 63u);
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
    uint rlen = min(recent_len[b], 64u);
    uint V  = p.vocab_size;
    uint Df = p.d_form;
    uint Dw = p.d_world;

    device const uchar* recent = recent_bytes + b * 64u;
    device const uchar* seq    = byte_ids + b * p.T;

    /* ~24 KiB SRAM total */
    threadgroup float s_hf[2048];
    threadgroup float s_hw[2048];
    threadgroup float s_mspan[2048];
    threadgroup float s_red[32];

    const int wave_lags[7] = {0, 1, 2, 3, 5, 8, 13};
    for (uint c = tid; c < Df; c += tg_size) s_hf[c] = 0.0f;
    for (uint c = tid; c < Dw; c += tg_size) { s_hw[c] = 0.0f; s_mspan[c] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 7; ++k) {
        int pos = ti - wave_lags[k];
        if (int(rlen) + pos >= 0) {
            float nw_k = msl_sanitize_f32(head_scalars[6 + k]);
            uint lk = uint(msl_causal_byte_at(recent, rlen, seq, pos)) % V;
            uint sh = uint(k * 7);
            for (uint c = tid; c < Df; c += tg_size) {
                s_hf[c] += nw_k * byte_form_poles[lk * Df + msl_rolled64_src(c, sh)];
            }
            for (uint c = tid; c < Dw; c += tg_size) {
                s_hw[c] += nw_k * byte_world_poles[lk * Dw + msl_rolled64_src(c, sh)];
            }
        }
    }

    uchar cur_b = seq[t];
    uint tok_t = uint(cur_b) % V;
    bool rep1 = (int(rlen) + (ti - 1) >= 0) && (msl_causal_byte_at(recent, rlen, seq, ti - 1) == cur_b);
    if (rep1) {
        for (uint c = tid; c < Df; c += tg_size) s_hf[c] += 0.42f * byte_form_poles[tok_t * Df + msl_rolled64_src(c, 5u)];
        for (uint c = tid; c < Dw; c += tg_size) s_hw[c] += 0.42f * byte_world_poles[tok_t * Dw + msl_rolled64_src(c, 5u)];
        bool rep2 = (int(rlen) + (ti - 2) >= 0) && (msl_causal_byte_at(recent, rlen, seq, ti - 2) == cur_b);
        if (rep2) {
            for (uint c = tid; c < Df; c += tg_size) s_hf[c] += 0.38f * byte_form_poles[tok_t * Df + msl_rolled64_src(c, 13u)];
            for (uint c = tid; c < Dw; c += tg_size) s_hw[c] += 0.38f * byte_world_poles[tok_t * Dw + msl_rolled64_src(c, 13u)];
            bool rep3 = (int(rlen) + (ti - 3) >= 0) && (msl_causal_byte_at(recent, rlen, seq, ti - 3) == cur_b);
            if (rep3) {
                for (uint c = tid; c < Df; c += tg_size) s_hf[c] += 0.34f * byte_form_poles[tok_t * Df + msl_rolled64_src(c, 21u)];
                for (uint c = tid; c < Dw; c += tg_size) s_hw[c] += 0.34f * byte_world_poles[tok_t * Dw + msl_rolled64_src(c, 21u)];
            }
        }
    }

    /* Delimiter-masked morpheme span (max_span = 12, decay = 0.88^s, shift = s*3, mix = 0.28) */
    float dec = 1.0f;
    for (int s = 0; s < 12; ++s) {
        int pos = ti - s;
        if (int(rlen) + pos < 0) break;
        uchar sb = msl_causal_byte_at(recent, rlen, seq, pos);
        if (s > 0 && msl_is_delimiter_byte(sb)) break;
        uint sk = uint(sb) % V;
        uint sh = uint(s * 3);
        for (uint c = tid; c < Dw; c += tg_size) {
            s_mspan[c] += dec * byte_world_poles[sk * Dw + msl_rolled64_src(c, sh)];
        }
        dec *= 0.88f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_unit_row_2e_tg(s_hf, s_red, Df, tid, tg_size);
    msl_unit_row_2e_tg(s_mspan, s_red, Dw, tid, tg_size);
    msl_unit_row_2e_tg(s_hw, s_red, Dw, tid, tg_size);

    for (uint c = tid; c < Dw; c += tg_size) {
        s_hw[c] += 0.28f * s_mspan[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_hw, s_red, Dw, tid, tg_size);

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
    uint rlen = min(recent_len[b], 64u);

    if ((t == 0u && rlen == 0u) || p.vocab_size == 0u) {
        if (tid == 0u) s_raw_out[tg_id] = 1.0f;
        return;
    }

    uint V  = p.vocab_size;
    uint Df = p.d_form;
    float r_temp = msl_sanitize_f32(head_scalars[5]);

    /* 16.125 KiB SRAM fast-path for V <= 2048; seamless device workspace fallback for V > 2048 */
    threadgroup float s_hf_prev[2048];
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
        const int wave_lags[7] = {0, 1, 2, 3, 5, 8, 13};
        device const uchar* recent = recent_bytes + b * 64u;
        for (uint c = tid; c < Df; c += tg_size) s_hf_prev[c] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 7; ++k) {
            int pos = -1 - wave_lags[k];
            if (int(rlen) + pos >= 0) {
                uint tok = uint(recent[int(rlen) + pos]) % V;
                float nw_k = msl_sanitize_f32(head_scalars[6 + k]);
                uint sh = uint(k * 7);
                for (uint c = tid; c < Df; c += tg_size) {
                    s_hf_prev[c] += nw_k * byte_form_poles[tok * Df + msl_rolled64_src(c, sh)];
                }
            }
        }
        uchar b_m1 = recent[rlen - 1u];
        uint tok_m1 = uint(b_m1) % V;
        if (rlen >= 2u && recent[rlen - 2u] == b_m1) {
            for (uint c = tid; c < Df; c += tg_size) s_hf_prev[c] += 0.42f * byte_form_poles[tok_m1 * Df + msl_rolled64_src(c, 5u)];
            if (rlen >= 3u && recent[rlen - 3u] == b_m1) {
                for (uint c = tid; c < Df; c += tg_size) s_hf_prev[c] += 0.38f * byte_form_poles[tok_m1 * Df + msl_rolled64_src(c, 13u)];
                if (rlen >= 4u && recent[rlen - 4u] == b_m1) {
                    for (uint c = tid; c < Df; c += tg_size) s_hf_prev[c] += 0.34f * byte_form_poles[tok_m1 * Df + msl_rolled64_src(c, 21u)];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_unit_row_2e_tg(s_hf_prev, s_red, Df, tid, tg_size);
    }

    uint tok_t = uint(byte_ids[tg_id]) % V;
    if (V <= 2048u) {
        float lmax = -3.402823466e+38f;
        for (uint v = tid; v < V; v += tg_size) {
            float dot_v = 0.0f;
            device const float* r_row = reflex_poles + v * Df;
            for (uint c = 0u; c < Df; ++c) {
                dot_v += s_hf_prev[c] * r_row[c];
            }
            float sc = msl_sanitize_f32(r_temp * dot_v);
            s_scores[v] = sc;
            if (sc > lmax) lmax = sc;
        }
        float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
        float p_tok = msl_tsallis15_prob_at_generic(s_scores, s_red, zmax, V, tok_t, tid, tg_size);
        if (tid == 0u) {
            s_raw_out[tg_id] = clamp(1.0f - p_tok, 0.0f, 1.0f);
        }
    } else {
        device float* dev_scores = reflex_scores_ws + ulong(tg_id) * ulong(V);
        float lmax = -3.402823466e+38f;
        for (uint v = tid; v < V; v += tg_size) {
            float dot_v = 0.0f;
            device const float* r_row = reflex_poles + ulong(v) * ulong(Df);
            for (uint c = 0u; c < Df; ++c) {
                dot_v += s_hf_prev[c] * r_row[c];
            }
            float sc = msl_sanitize_f32(r_temp * dot_v);
            dev_scores[v] = sc;
            if (sc > lmax) lmax = sc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float zmax = msl_tg_reduce_max(lmax, s_red, tid, tg_size);
        float p_tok = msl_tsallis15_prob_at_generic(dev_scores, s_red, zmax, V, tok_t, tid, tg_size);
        if (tid == 0u) {
            s_raw_out[tg_id] = clamp(1.0f - p_tok, 0.0f, 1.0f);
        }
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
    uint max_p = max(p.f2_max_patch_bytes, 1u);
    float theta = p.f2_coalesce_theta;
    uint prev_plen = f2_patch_len[b];
    float prev_s_raw = (prev_plen > 0u) ? clamp(msl_sanitize_f32(f2_prev_s_raw[b]), 0.0f, 1.0f) : 0.0f;
    uint patch_len = prev_plen;
    uint p_cnt = 0u;

    for (uint t = 0u; t < p.T; ++t) {
        uint idx = b * p.T + t;
        uchar bid = byte_ids[idx];
        float s_raw = clamp(msl_sanitize_f32(surprise_inout[idx]), 0.0f, 1.0f);
        float s_base = (bid <= 4u) ? max(s_raw, 0.82f) : s_raw;
        float s_fin  = (t > 0u || prev_plen > 0u) ? max(s_base, 0.80f * prev_s_raw) : s_base;
        prev_s_raw = s_raw;
        surprise_inout[idx] = s_fin;

        bool brk = (t == 0u) || (s_fin >= theta) || (bid <= 4u) || (patch_len >= max_p);
        if (brk) {
            is_break_out[idx] = 1u;
            patch_len = 1u;
            p_cnt += 1u;
        } else {
            is_break_out[idx] = 0u;
            patch_len += 1u;
        }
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
        float max_s = surprise[st_bt];
        for (uint j = st_bt + 1u; j < end_bt; ++j) {
            float sj = surprise[j];
            if (sj > max_s) max_s = sj;
        }
        pulse_surprise[pid] = max_s;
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

    threadgroup float s_hf[2048];
    threadgroup float s_hw[2048];
    threadgroup float s_red[32];
    threadgroup float s_proj8[8];

    /* Exact forward causal accumulation matching scar_engine_cpu.c */
    for (uint c = tid; c < Df; c += tg_size) {
        float acc = hf_raw[st_bt * Df + c];
        for (uint k = 1u; k < plen; ++k) {
            acc = 0.85f * acc + hf_raw[(st_bt + k) * Df + c];
        }
        s_hf[c] = acc;
    }
    for (uint c = tid; c < Dw; c += tg_size) {
        float acc = hw_raw[st_bt * Dw + c];
        for (uint k = 1u; k < plen; ++k) {
            acc = 0.85f * acc + hw_raw[(st_bt + k) * Dw + c];
        }
        s_hw[c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_unit_row_2e_tg(s_hf, s_red, Df, tid, tg_size);
    msl_unit_row_2e_tg(s_hw, s_red, Dw, tid, tg_size);

    /* Mandatory GoldenSlice language-nullspace projection (P_perp_lang = I - U_lang^T U_lang) */
    for (uint l = tid; l < 8u; l += tg_size) {
        float pr = 0.0f;
        device const float* ul = golden_u_lang + l * Dw;
        for (uint c = 0u; c < Dw; ++c) pr += s_hw[c] * ul[c];
        s_proj8[l] = pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < Dw; c += tg_size) {
        float lc = 0.0f;
        for (uint l = 0u; l < 8u; ++l) lc += s_proj8[l] * golden_u_lang[l * Dw + c];
        s_hw[c] -= lc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_hw, s_red, Dw, tid, tg_size);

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

kernel void k_e8_fwht64_ternary_gemm(
    constant ScarMslGemmParams& gp             [[buffer(0)]],
    device const float* x_in                   [[buffer(1)]],
    device const uchar* codes_u8               [[buffer(2)]],
    device const uchar* a_tern_2bit            [[buffer(3)]],
    device const uchar* b_tern_2bit            [[buffer(4)]],
    device const float* signs_in64             [[buffer(5)]], /* [64] 64-periodic signs */
    device const float* lut_e8_global          [[buffer(6)]], /* [256 * 8] */
    device const uint*  idx_map                [[buffer(7)]],
    device const uint*  d_tier_counts          [[buffer(8)]],
    device float*       y_out                  [[buffer(9)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]],
    uint tg_size                               [[threads_per_threadgroup]],
    uint simd_lane                             [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]]
) {
    uint n_active = (gp.tier_slot == 0u) ? gp.N_max :
                    ((gp.tier_slot == 3u) ? d_tier_counts[0] : d_tier_counts[gp.tier_slot]);
    if (tg_id >= n_active) return;

    uint row_idx = (gp.use_indirect != 0u) ? idx_map[tg_id] : tg_id;
    uint I = gp.I;
    uint O = gp.O;
    float tau_clean = msl_sanitize_f32(gp.tau_base);
    float gam_clean = msl_sanitize_f32(gp.gamma_scar);
    bool has_scar = (gp.r_s > 0u && msl_abs_f32(gam_clean) > 0.0f);

    threadgroup float s_lut[256 * 8]; /* 8 KiB */
    threadgroup float s_xrot[1024];   /* 4 KiB */
    threadgroup float s_ztern[256];   /* 1 KiB */
    threadgroup float s_red[32];      /* 128 B */

    for (uint i = tid; i < 2048u; i += tg_size) s_lut[i] = lut_e8_global[i];
    for (uint o = tid; o < O; o += tg_size) {
        y_out[row_idx * O + o] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!msl_op_is_active(tau_clean, gp.r_s, gam_clean)) {
        return;
    }

    device const float* x_row = x_in + row_idx * I;
    device float*       y_row = y_out + row_idx * O;

    float local_amax = 0.0f;
    for (uint c = tid; c < I; c += tg_size) {
        float ax = msl_abs_f32(msl_sanitize_f32(x_row[c]));
        if (ax > local_amax) local_amax = ax;
    }
    float row_amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    if (row_amax == 0.0f) {
        return;
    }

    float row_s1 = 1.0f, row_s2 = 1.0f, row_inv_s1 = 1.0f, row_inv_s2 = 1.0f;
    bool need_row_2e = (row_amax < 1e-30f || row_amax > 1e30f);
    if (need_row_2e) {
        int e_dum = 0, z_dum = 0;
        msl_pow2_scales_from_amax_2e(row_amax, row_s1, row_s2, row_inv_s1, row_inv_s2, e_dum, z_dum);
    }

    float scale_base = tau_clean / sqrt(float(max(I, 1u)));
    float scale_scar = has_scar ? (gam_clean / sqrt(float(max(I, 1u)) * float(max(gp.r_s, 1u)))) : 0.0f;
    uint total_e8_groups = I / 8u;
    uint total_a_bytes   = (I + 3u) >> 2u;
    uint b_packed_bytes  = (gp.r_s + 3u) >> 2u;
    uint num_simd_groups = max(tg_size / 32u, 1u);

    uint r_lim_outer = has_scar ? gp.r_s : 1u;
    for (uint r_base = 0u; r_base < r_lim_outer; r_base += 256u) {
        uint r_tile = has_scar ? min(256u, gp.r_s - r_base) : 0u;
        if (r_tile > 0u) {
            for (uint r = tid; r < r_tile; r += tg_size) s_ztern[r] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i_base = 0u; i_base < I; i_base += 1024u) {
            uint tile_I = min(1024u, I - i_base);
            uint tile_blks64 = tile_I / 64u;

            for (uint blk = simd_id; blk < tile_blks64; blk += num_simd_groups) {
                uint local_off = blk * 64u;
                uint c0 = local_off + 2u * simd_lane;
                uint c1 = c0 + 1u;
                float x0 = msl_sanitize_f32(x_row[i_base + c0]);
                float x1 = msl_sanitize_f32(x_row[i_base + c1]);
                if (need_row_2e) {
                    x0 = (x0 * row_s1) * row_s2;
                    x1 = (x1 * row_s1) * row_s2;
                }
                float v0 = x0 * signs_in64[2u * simd_lane];
                float v1 = x1 * signs_in64[2u * simd_lane + 1u];
                msl_fwht64_simd32(v0, v1, simd_lane);
                s_xrot[c0] = v0 * 0.125f;
                s_xrot[c1] = v1 * 0.125f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r_tile > 0u) {
                uint a_byte_off = i_base >> 2u;
                uint tile_a_bytes = (tile_I + 3u) >> 2u;
                for (uint r_loc = tid; r_loc < r_tile; r_loc += tg_size) {
                    device const uchar* a_row = a_tern_2bit + (r_base + r_loc) * total_a_bytes + a_byte_off;
                    float acc_a = 0.0f;
                    for (uint bi = 0u; bi < tile_a_bytes; ++bi) {
                        uchar pk = a_row[bi];
                        if (pk == 0u) continue;
                        uint cb = bi * 4u;
                        for (uint sub = 0u; sub < 4u; ++sub) {
                            uint c_idx = cb + sub;
                            if (c_idx >= tile_I) break;
                            uchar cd = (pk >> (sub * 2u)) & 3u;
                            if (cd == 1u) acc_a += s_xrot[c_idx];
                            else if (cd == 2u) acc_a -= s_xrot[c_idx];
                        }
                    }
                    s_ztern[r_loc] = msl_sanitize_f32(s_ztern[r_loc] + acc_a);
                }
            }

            if (r_base == 0u && tau_clean != 0.0f) {
                uint g_off = i_base / 8u;
                uint tile_groups = tile_I / 8u;
                for (uint o = tid; o < O; o += tg_size) {
                    device const uchar* w_codes = codes_u8 + o * total_e8_groups + g_off;
                    float dot_e8 = 0.0f;
                    for (uint g = 0u; g < tile_groups; ++g) {
                        uchar c_u8 = w_codes[g];
                        if (c_u8 == 0u) continue;
                        threadgroup const float* cell = s_lut + uint(c_u8) * 8u;
                        threadgroup const float* xr   = s_xrot + g * 8u;
                        dot_e8 += xr[0] * cell[0] + xr[1] * cell[1] + xr[2] * cell[2] + xr[3] * cell[3]
                                + xr[4] * cell[4] + xr[5] * cell[5] + xr[6] * cell[6] + xr[7] * cell[7];
                    }
                    y_row[o] = msl_sanitize_f32(y_row[o] + msl_sanitize_f32(scale_base * msl_sanitize_f32(dot_e8)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r_tile > 0u) {
            uint r_bytes_lim = (r_tile + 3u) >> 2u;
            uint b_byte_off  = r_base >> 2u;
            for (uint o = tid; o < O; o += tg_size) {
                device const uchar* b_row = b_tern_2bit + o * b_packed_bytes + b_byte_off;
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
                y_row[o] = msl_sanitize_f32(y_row[o] + msl_sanitize_f32(scale_scar * msl_sanitize_f32(dot_b)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (need_row_2e) {
        for (uint o = tid; o < O; o += tg_size) {
            y_row[o] = msl_sanitize_f32((msl_sanitize_f32(y_row[o]) * row_inv_s1) * row_inv_s2);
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
        : ((2u * Dk + Db + G + 63u) & ~63u);

    /* ~20.2 KiB SRAM total (supports d_model = 2048, d_key = 1024 within <= 24 KiB < 32 KiB limit) */
    threadgroup float s_q[1024];
    threadgroup float s_kclean[1024];
    threadgroup float s_kprev[1024];
    threadgroup float s_work[2048];
    threadgroup float s_proj8[16];
    threadgroup float s_red[32];

    device float* h_orig = h_origin_state + b * Dw;
    device float* h_prev = h_prev_state   + b * Dw;

    bool has_prev = (has_prev_key[b] != 0u);
    float kp_amax_loc = 0.0f;
    for (uint c = tid; c < Dk; c += tg_size) {
        float kv = msl_sanitize_f32(k_prev_state[b * Dk + c]);
        s_kprev[c] = kv;
        kp_amax_loc = max(kp_amax_loc, msl_abs_f32(kv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kp_amax = msl_tg_reduce_max(kp_amax_loc, s_red, tid, tg_size);
    if (has_prev && kp_amax > 2.0f) {
        msl_unit_row_2e_tg(s_kprev, s_red, Dk, tid, tg_size);
    }

    bool in_prompt = false;
    if (bp.lean_mode == 0u && bp.has_tri_compass != 0u) {
        float orig_amax_loc = 0.0f, prev_amax_loc = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            float vo = msl_sanitize_f32(h_orig[c]);
            float vp_prev = msl_sanitize_f32(h_prev[c]);
            h_orig[c] = vo;
            h_prev[c] = vp_prev;
            orig_amax_loc = max(orig_amax_loc, msl_abs_f32(vo));
            prev_amax_loc = max(prev_amax_loc, msl_abs_f32(vp_prev));
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float orig_amax = msl_tg_reduce_max(orig_amax_loc, s_red, tid, tg_size);
        float prev_amax = msl_tg_reduce_max(prev_amax_loc, s_red, tid, tg_size);
        if (orig_amax > 2.0f) {
            for (uint c = tid; c < Dw; c += tg_size) s_work[c] = h_orig[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
            for (uint c = tid; c < Dw; c += tg_size) h_orig[c] = s_work[c];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        if (prev_amax > 2.0f) {
            for (uint c = tid; c < Dw; c += tg_size) s_work[c] = h_prev[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
            for (uint c = tid; c < Dw; c += tg_size) h_prev[c] = s_work[c];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        float orig_sq = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            float vo = h_orig[c];
            orig_sq += vo * vo;
        }
        float orig_n2 = msl_tg_reduce_sum(orig_sq, s_red, tid, tg_size);
        in_prompt = (orig_n2 < 1e-8f);
    }
    float prop_t   = clamp(msl_sanitize_f32(proper_time[b]), -1e6f, 1e6f);

    for (uint p = p0; p < p1; ++p) {
        device const float* yrow = qkv_proj + p * out_qkv;
        device const float* hwp  = pulse_hw + p * Dw;

        /* 1. unit_2e + optional Behrens-Scharf clean on Q and K */
        for (uint c = tid; c < Dk; c += tg_size) {
            s_q[c]      = yrow[c];
            s_kclean[c] = yrow[Dk + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_unit_row_2e_tg(s_q, s_red, Dk, tid, tg_size);
        msl_unit_row_2e_tg(s_kclean, s_red, Dk, tid, tg_size);

        if (bp.lean_mode == 0u && bp.has_behrens_scharf != 0u) {
            for (uint j = tid; j < 8u; j += tg_size) {
                float dq = 0.0f, dk = 0.0f;
                device const float* ut = behrens_scharf + j * Dk;
                for (uint c = 0u; c < Dk; ++c) {
                    dq += ut[c] * s_q[c];
                    dk += ut[c] * s_kclean[c];
                }
                s_proj8[j]      = dq;
                s_proj8[8u + j] = dk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = tid; c < Dk; c += tg_size) {
                float jq = 0.0f, jk = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    float uj = behrens_scharf[(8u + j) * Dk + c];
                    jq += s_proj8[j]      * uj;
                    jk += s_proj8[8u + j] * uj;
                }
                s_q[c]      -= jq;
                s_kclean[c] -= jk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_q, s_red, Dk, tid, tg_size);
            msl_unit_row_2e_tg(s_kclean, s_red, Dk, tid, tg_size);
        }

        /* 1-hop causal key binding: kp = unit_2e(0.72 * k_clean + 0.28 * roll64(k_prev, 7)) */
        if (has_prev) {
            for (uint c = tid; c < Dk; c += tg_size) {
                s_work[c] = 0.72f * s_kclean[c] + 0.28f * s_kprev[msl_rolled64_src(c, 7u)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_work, s_red, Dk, tid, tg_size);
        } else {
            for (uint c = tid; c < Dk; c += tg_size) s_work[c] = s_kclean[c];
            has_prev = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint c = tid; c < Dk; c += tg_size) {
            s_kprev[c]            = s_kclean[c];
            q_all_out[p * Dk + c] = s_q[c];
            k_all_out[p * Dk + c] = s_work[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Zero-preserving saturation on V + beta = surp * (0.15 + 0.85 * sig) + ProperTime */
        for (uint d = tid; d < Db; d += tg_size) s_work[d] = yrow[2u * Dk + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_zero_preserving_sat_tg(s_work, s_red, Db, tid, tg_size);
        for (uint d = tid; d < Db; d += tg_size) v_all_out[p * Db + d] = s_work[d];

        float surp = pulse_surprise[p];
        for (uint g = tid; g < G; g += tg_size) {
            float sig = msl_algebraic_sigmoid_f32(yrow[2u * Dk + Db + g]);
            bet_all_out[p * G + g] = surp * (0.15f + 0.85f * sig);
        }
        prop_t = clamp(msl_sanitize_f32(prop_t + surp), -1e6f, 1e6f);

        if (bp.enable_proper_time_phase != 0u) {
            uint half_pairs = Df >> 1u;
            device float* hfp = pulse_hf_inout + p * Df;
            for (uint idx = tid; idx < half_pairs; idx += tg_size) {
                uint b64  = (idx >> 5u) << 6u;
                uint k    = idx & 31u;
                float inv_f = pow(1000.0f, (-2.0f * float(k)) / 64.0f);
                float ang   = prop_t * inv_f;
                float c_ang = cos(ang);
                float s_ang = sin(ang);
                float x0    = hfp[b64 + k];
                float x1    = hfp[b64 + 32u + k];
                hfp[b64 + k]       = x0 * c_ang - x1 * s_ang;
                hfp[b64 + 32u + k] = x0 * s_ang + x1 * c_ang;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* 3. Tri-Compass + GoldenSlice (skipped in Scar Lean mode) */
        if (bp.lean_mode == 0u && bp.has_tri_compass != 0u) {
            uchar pctrl = pulse_ctrl[p];
            if (pctrl == 0x02u) {
                for (uint c = tid; c < Dw; c += tg_size) h_orig[c] = hwp[c];
                in_prompt = true;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            } else if (in_prompt) {
                for (uint c = tid; c < Dw; c += tg_size) s_work[c] = h_orig[c] + hwp[c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
                for (uint c = tid; c < Dw; c += tg_size) h_orig[c] = s_work[c];
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (pctrl == 0x03u) in_prompt = false;
            }

            device float* t_row = tri_in_out + p * (3u * Dw);
            /* Compass 1: GoldenSlice P_perp_lang(hw_p) */
            for (uint l = tid; l < 8u; l += tg_size) {
                float pr = 0.0f;
                device const float* ul = golden_u_lang + l * Dw;
                for (uint c = 0u; c < Dw; ++c) pr += ul[c] * hwp[c];
                s_proj8[l] = pr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = tid; c < Dw; c += tg_size) {
                float lc = 0.0f;
                for (uint l = 0u; l < 8u; ++l) lc += s_proj8[l] * golden_u_lang[l * Dw + c];
                s_work[c] = hwp[c] - lc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
            for (uint c = tid; c < Dw; c += tg_size) t_row[c] = s_work[c];

            /* Compass 2: Delta-Origin unit_2e(hw_p - h_origin) with singular cancellation guard */
            for (uint c = tid; c < Dw; c += tg_size) s_work[c] = hwp[c] - h_orig[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float c2_nrm = msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
            for (uint c = tid; c < Dw; c += tg_size) t_row[Dw + c] = (c2_nrm >= 1e-4f) ? s_work[c] : 0.0f;

            /* Compass 3: Causal Velocity unit_2e(hw_p - h_prev) with singular cancellation guard */
            for (uint c = tid; c < Dw; c += tg_size) {
                s_work[c] = hwp[c] - h_prev[c];
                h_prev[c] = hwp[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float c3_nrm = msl_unit_row_2e_tg(s_work, s_red, Dw, tid, tg_size);
            for (uint c = tid; c < Dw; c += tg_size) t_row[2u * Dw + c] = (c3_nrm >= 1e-4f) ? s_work[c] : 0.0f;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    for (uint c = tid; c < Dk; c += tg_size) k_prev_state[b * Dk + c] = s_kprev[c];
    if (tid == 0u) {
        proper_time[b] = clamp(msl_sanitize_f32(prop_t), -1e6f, 1e6f);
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
    const float lam = 1e-3f;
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
                    (i == j) ? sqrt(max(msl_sanitize_f32(sum_l), 1e-12f)) : msl_sanitize_f32(sum_l / chol_buf[ulong(j) * ulong(m_tile) + ulong(j)]);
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
    threadgroup float*  s_rot,    /* [>= Dw] */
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

    ulong dir_off  = *(device const ulong*)(uscar_mmap_base + 40ul);
    ulong meta_off = *(device const ulong*)(uscar_mmap_base + 48ul);
    device const ScarMslUScarBucketDir* bdirs = (device const ScarMslUScarBucketDir*)(uscar_mmap_base + dir_off);
    device const ScarMslUScarMeta* metas      = (device const ScarMslUScarMeta*)(uscar_mmap_base + meta_off);

    uint num_simd_groups = max(tg_size / 32u, 1u);
    uint simd_lane = tid & 31u;
    uint simd_id   = tid >> 5u;
    for (uint blk = simd_id; blk < (Dw / 64u); blk += num_simd_groups) {
        uint base_c = blk * 64u;
        uint c0 = base_c + 2u * simd_lane;
        uint c1 = c0 + 1u;
        float rv0 = msl_sanitize_f32(hwp[c0]) * msl_rademacher0(c0 & 63u);
        float rv1 = msl_sanitize_f32(hwp[c1]) * msl_rademacher0(c1 & 63u);
        msl_fwht64_simd32(rv0, rv1, simd_lane);
        s_rot[c0] = rv0 * 0.125f;
        s_rot[c1] = rv1 * 0.125f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint top_m = clamp(uscar_top_m == 0u ? 1u : uscar_top_m, 1u, min(2u, uscar_num_buckets));
    if (tid == 0u) {
        uint tb0 = 0xFFFFFFFFu, tb1 = 0xFFFFFFFFu;
        float ts0 = -3.4e38f, ts1 = -3.4e38f;
        uint e8_grps = Dw / 8u;
        for (uint ub = 0u; ub < uscar_num_buckets; ++ub) {
            device const uchar* cent_e8 = uscar_mmap_base + bdirs[ub].centroid_e8_off;
            float dot_c = 0.0f;
            for (uint g = 0u; g < e8_grps; ++g) {
                uchar cd = cent_e8[g];
                if (cd == 0u) continue;
                device const float* cell = lut_e8_global + uint(cd) * 8u;
                for (uint k = 0u; k < 8u; ++k) dot_c += s_rot[g * 8u + k] * cell[k];
            }
            if (dot_c > ts0) { ts1 = ts0; tb1 = tb0; ts0 = dot_c; tb0 = ub; }
            else if (dot_c > ts1) { ts1 = dot_c; tb1 = ub; }
        }
        s_ctrl_u[0] = tb0;
        s_ctrl_u[1] = (top_m >= 2u) ? tb1 : 0xFFFFFFFFu;
        s_ctrl_u[2] = 0u; /* row_hit accumulator */
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
            if ((cm.flags & 0x80u) != 0u || cm.r_eff == 0u) continue;

            if (tid == 0u) {
                float raw_cos    = msl_safe_state_cos_serial(hwp, poles_blk + ulong(lf) * ulong(Dw), Dw);
                float dual_coord = msl_safe_state_dot_serial(hwp, dual_blk  + ulong(lf) * ulong(Dw), Dw);
                float cap_g = msl_c1_cap_resonance(raw_cos, cm.horizon_kappa);
                float clamped_dual = clamp(msl_sanitize_f32(dual_coord / sg), 0.0f, 1.5f);
                s_ctrl_f[0] = (cap_g > 0.0f) ? (cap_g * clamped_dual) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float gate_u = s_ctrl_f[0];
            if (gate_u > 0.0f) {
                uint r_eff = uint(cm.r_eff);
                device const float* a_mat = (device const float*)(uscar_mmap_base + cm.a_off);
                device const float* b_mat = (device const float*)(uscar_mmap_base + cm.b_off);
                for (uint r_base = 0u; r_base < r_eff; r_base += 256u) {
                    uint r_cnt = min(256u, r_eff - r_base);
                    for (uint rl_idx = tid; rl_idx < r_cnt; rl_idx += tg_size) {
                        uint r = r_base + rl_idx;
                        float pr = msl_safe_state_dot_serial(hwp, a_mat + ulong(r) * ulong(Dw), Dw);
                        s_alpha[rl_idx] = msl_sanitize_f32(gate_u * pr);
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

/* Kernel 4c: Exact Chunkwise WY + SlidingRing + Cached BiorthogonalDualWheel + USCARv2 + Saturation */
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
    uint tg_size                               [[threads_per_threadgroup]]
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

    float tier_w0 = msl_sanitize_f32(head_scalars[13]);
    float tier_w1 = msl_sanitize_f32(head_scalars[14]);
    float tier_w2 = msl_sanitize_f32(head_scalars[15]);

    /* ~25.16 KiB SRAM total (well within 32 KiB Apple Silicon limit) */
    threadgroup float s_wy[2048];
    threadgroup float s_scratch[4096];
    threadgroup float s_alpha[256];
    threadgroup float s_red[32];
    threadgroup uint  s_ctrl_u[4];
    threadgroup float s_ctrl_f[4];

    device float* r_keys = ring_keys  + b * rl * Dk;
    device float* r_vals = ring_vals  + b * rl * Db;
    device uchar* r_val  = ring_valid + b * rl;

    device float* b_keys  = biorth_keys          + b * bslots * Dk;
    device float* b_duals = biorth_dual_keys     + b * bslots * Dk;
    device float* b_vals  = biorth_vals          + b * bslots * Db;
    device float* b_wanc  = biorth_world_anchors + b * bslots * Dw;
    device float* b_sal   = biorth_salience      + b * bslots;
    device uchar* b_val   = biorth_valid         + b * bslots;

    for (uint p = p0; p < p1; ++p) {
        device const float* qp  = q_all  + p * Dk;
        device const float* kp  = k_all  + p * Dk;
        device const float* vp  = v_all  + p * Db;
        device const float* bet = bet_all + p * G;
        device const float* hwp = pulse_hw + p * Dw;
        float surp = pulse_surprise[p];

        /* 1. Exact Chunkwise WY Equivalent Update + Readout (y_c = W_g^{(c+1)} q_c, 16-ch cyclic map!) */
        for (uint gs = tid; gs < G * d_sub; gs += tg_size) {
            uint g = gs / d_sub;
            uint s = gs % d_sub;
            uint d_ch = ((Db % (16u * G)) == 0u)
                ? (((s >> 4u) * (16u * G)) + g * 16u + (s & 15u))
                : (g * d_sub + s);
            float b_val_g = bet[g];
            float gm = max(0.5f, 1.0f - 0.02f * b_val_g);

            device float* w_row = w_fast + ((b * G + g) * d_sub + s) * Dk;
            float wk = 0.0f;
            for (uint c = 0u; c < Dk; ++c) wk += msl_sanitize_f32(w_row[c]) * kp[c];
            float u_s = msl_sanitize_f32(b_val_g * (vp[d_ch] - gm * msl_sanitize_f32(wk)));
            float y_s = 0.0f;
            for (uint c = 0u; c < Dk; ++c) {
                float wn = msl_sanitize_f32(gm * msl_sanitize_f32(w_row[c]) + u_s * kp[c]);
                w_row[c] = wn;
                y_s += wn * qp[c];
            }
            s_wy[d_ch] = msl_sanitize_f32(tier_w0 * msl_sanitize_f32(y_s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. SlidingRing Spherical Cap Readout (kappa = 0.20, normalized by w_sum, unbounded rl!) */
        if (rl > 0u) {
            float local_wsum = 0.0f;
            if (rl <= 4096u) {
                for (uint r = tid; r < rl; r += tg_size) {
                    if (r_val[r] != 0u) {
                        float cs = msl_safe_state_cos_serial(qp, r_keys + r * Dk, Dk);
                        float cw = msl_c1_cap_resonance(cs, 0.20f);
                        s_scratch[r] = cw;
                        local_wsum += cw;
                    } else {
                        s_scratch[r] = 0.0f;
                    }
                }
                float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
                if (w_sum > 1e-6f && tier_w1 != 0.0f) {
                    float inv_w = 1.0f / w_sum;
                    for (uint d = tid; d < Db; d += tg_size) {
                        float acc_r = 0.0f;
                        for (uint r = 0u; r < rl; ++r) {
                            float cw = s_scratch[r];
                            if (cw > 0.0f) acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(r_vals[r * Db + d])));
                        }
                        s_wy[d] = msl_sanitize_f32(s_wy[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint r = tid; r < rl; r += tg_size) {
                    if (r_val[r] != 0u) {
                        float cs = msl_safe_state_cos_serial(qp, r_keys + r * Dk, Dk);
                        local_wsum += msl_c1_cap_resonance(cs, 0.20f);
                    }
                }
                float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
                if (w_sum > 1e-6f && tier_w1 != 0.0f) {
                    float inv_w = 1.0f / w_sum;
                    for (uint r_base = 0u; r_base < rl; r_base += 4096u) {
                        uint r_cnt = min(4096u, rl - r_base);
                        for (uint rl_idx = tid; rl_idx < r_cnt; rl_idx += tg_size) {
                            uint r = r_base + rl_idx;
                            if (r_val[r] != 0u) {
                                float cs = msl_safe_state_cos_serial(qp, r_keys + r * Dk, Dk);
                                s_scratch[rl_idx] = msl_c1_cap_resonance(cs, 0.20f);
                            } else {
                                s_scratch[rl_idx] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint d = tid; d < Db; d += tg_size) {
                            float acc_r = 0.0f;
                            for (uint rl_idx = 0u; rl_idx < r_cnt; ++rl_idx) {
                                float cw = s_scratch[rl_idx];
                                if (cw > 0.0f) acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(r_vals[(r_base + rl_idx) * Db + d])));
                            }
                            s_wy[d] = msl_sanitize_f32(s_wy[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        /* 3. Cached BiorthogonalDualWheel Readout (kappa = 0.15, unbounded bslots!) */
        if (bslots > 0u) {
            float local_max_bcos = -2.0f;
            if (bslots <= 4096u) {
                for (uint s = tid; s < bslots; s += tg_size) {
                    if (b_val[s] != 0u) {
                        float cs = msl_safe_state_cos_serial(qp, b_keys + s * Dk, Dk);
                        float dc = msl_safe_state_dot_serial(qp, b_duals + s * Dk, Dk);
                        if (cs > local_max_bcos) local_max_bcos = cs;
                        s_scratch[s] = clamp(dc, 0.0f, 1.5f);
                    } else {
                        s_scratch[s] = 0.0f;
                    }
                }
                float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
                float h_gate = min(1.0f, 2.0f * msl_c1_cap_resonance(max_bcos, 0.15f));
                if (h_gate > 0.0f && tier_w2 != 0.0f) {
                    for (uint d = tid; d < Db; d += tg_size) {
                        float acc_b = 0.0f;
                        for (uint s = 0u; s < bslots; ++s) {
                            float a_s = s_scratch[s] * h_gate;
                            if (a_s > 0.0f) acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(b_vals[s * Db + d])));
                        }
                        s_wy[d] = msl_sanitize_f32(s_wy[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint s = tid; s < bslots; s += tg_size) {
                    if (b_val[s] != 0u) {
                        float cs = msl_safe_state_cos_serial(qp, b_keys + s * Dk, Dk);
                        if (cs > local_max_bcos) local_max_bcos = cs;
                    }
                }
                float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
                float h_gate = min(1.0f, 2.0f * msl_c1_cap_resonance(max_bcos, 0.15f));
                if (h_gate > 0.0f && tier_w2 != 0.0f) {
                    for (uint s_base = 0u; s_base < bslots; s_base += 4096u) {
                        uint s_cnt = min(4096u, bslots - s_base);
                        for (uint sl_idx = tid; sl_idx < s_cnt; sl_idx += tg_size) {
                            uint s = s_base + sl_idx;
                            if (b_val[s] != 0u) {
                                float dc = msl_safe_state_dot_serial(qp, b_duals + s * Dk, Dk);
                                s_scratch[sl_idx] = clamp(dc, 0.0f, 1.5f);
                            } else {
                                s_scratch[sl_idx] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint d = tid; d < Db; d += tg_size) {
                            float acc_b = 0.0f;
                            for (uint sl_idx = 0u; sl_idx < s_cnt; ++sl_idx) {
                                float a_s = s_scratch[sl_idx] * h_gate;
                                if (a_s > 0.0f) acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(b_vals[(s_base + sl_idx) * Db + d])));
                            }
                            s_wy[d] = msl_sanitize_f32(s_wy[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        /* 4. Causal Updates to SlidingRing & Biorthogonal Shock Bank */
        if (rl > 0u && surp >= bp.s1_g0_theta) {
            if (tid == 0u) s_ctrl_u[0] = ring_head[b] % rl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint hd = s_ctrl_u[0];
            for (uint c = tid; c < Dk; c += tg_size) r_keys[hd * Dk + c] = kp[c];
            for (uint d = tid; d < Db; d += tg_size) r_vals[hd * Db + d] = vp[d];
            if (tid == 0u) {
                r_val[hd]    = 1u;
                ring_head[b] = (hd + 1u) % rl;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (bslots > 0u && slots_per_bkt > 0u && surp >= bp.s2_surprise_theta) {
            if (tid == 0u) {
                uint hbits = 0u;
                for (uint bit = 0u; bit < 8u && (bit * 8u) < Dk; ++bit) {
                    if (kp[bit * 8u] >= 0.0f) hbits |= (1u << bit);
                }
                uint bkt = hbits % bbuckets;
                uint s_base = bkt * slots_per_bkt;
                uint best_s = s_base;
                float min_sal = 3.4e38f;
                for (uint s = s_base; s < s_base + slots_per_bkt; ++s) {
                    if (b_val[s] == 0u) {
                        best_s = s;
                        min_sal = -1.0f;
                        break;
                    }
                    float sal_s = msl_sanitize_f32(b_sal[s]);
                    if (sal_s < min_sal) {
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
                for (uint c = tid; c < Dk; c += tg_size) b_keys[best_s * Dk + c] = kp[c];
                for (uint d = tid; d < Db; d += tg_size) b_vals[best_s * Db + d] = vp[d];
                for (uint w = tid; w < Dw; w += tg_size) b_wanc[best_s * Dw + w] = hwp[w];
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
                s_wy[d] = msl_sanitize_f32(s_wy[d] + 0.20f * msl_sanitize_f32(tri_out[p * Db + d]));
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
        for (uint d = tid; d < Db; d += tg_size) pulse_bus_out[p * Db + d] = s_wy[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Kernel 4d: Standalone Batched Zero-Copy .uscar v2 O(1) Query Kernel (Dw <= 4096, optional hit counter) */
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
    threadgroup float s_rot[4096];
    threadgroup float s_alpha[256];
    threadgroup uint  s_ctrl_u[4];
    threadgroup float s_ctrl_f[4];
    threadgroup float s_red[32];

    device const float* hwp = h_world       + ulong(row) * ulong(Dw);
    device float*       out = out_bus_delta + ulong(row) * ulong(Db);
    for (uint d = tid; d < Db; d += tg_size) out[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (Dw > 4096u) return;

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
 * 6. Kernel 5: Symplectic Cayley-Woodbury (r_tile = 16, 2x2 Schur Complement + Strang)
 *              + In-Generator top_k 2-Bit MoS Specialist Routing
 *    Exact Match to scar_engine_cpu.c:1350-1467 & scar_codec_simd.c:978-1155!
 * ============================================================================ */

inline float msl_solve_rxr_16(
    thread float M[16][16],
    thread float rhs[16],
    uint r,
    thread float x_out[16]
) {
    float min_piv = 1.0e30f;
    for (uint col = 0u; col < r; ++col) {
        uint piv = col;
        float max_v = msl_abs_f32(M[col][col]);
        for (uint row = col + 1u; row < r; ++row) {
            float av = msl_abs_f32(M[row][col]);
            if (av > max_v) { max_v = av; piv = row; }
        }
        if (max_v < min_piv) min_piv = max_v;
        if (max_v < 1e-12f) return 0.0f;
        if (piv != col) {
            for (uint j = col; j < r; ++j) { float t = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = t; }
            float tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr;
        }
        float inv_d = 1.0f / M[col][col];
        for (uint row = col + 1u; row < r; ++row) {
            float f = M[row][col] * inv_d;
            for (uint j = col; j < r; ++j) M[row][j] -= f * M[col][j];
            rhs[row] -= f * rhs[col];
        }
    }
    for (int i = int(r) - 1; i >= 0; --i) {
        float s = rhs[i];
        for (uint j = uint(i) + 1u; j < r; ++j) s -= M[i][j] * x_out[j];
        float diag = M[i][i];
        if (msl_abs_f32(diag) < 1e-12f) diag = 1e-12f;
        x_out[i] = s / diag;
    }
    return min_piv;
}

inline void msl_schur_solve_tile16(
    threadgroup const float* s_vtu, /* [256] */
    threadgroup const float* s_vtv, /* [256] */
    threadgroup const float* s_utu, /* [256] */
    threadgroup const float* s_b1,  /* [16] */
    threadgroup const float* s_b2,  /* [16] */
    uint r,
    float alpha,
    threadgroup float* s_z1,
    threadgroup float* s_z2,
    threadgroup float* s_lu32       /* [32 * 33] reuses idle s_cond_ab scratch! */
) {
    /* Solve A * [W_B | w1] = [B2 | b1] via Gauss-Jordan with partial pivoting */
    float A[16][16];
    float aug[16][17];
    uint nrhs = r + 1u;
    for (uint i = 0u; i < r; ++i) {
        for (uint j = 0u; j < r; ++j) {
            A[i][j]   = ((i == j) ? 1.0f : 0.0f) + alpha * s_vtu[i * 16u + j];
            aug[i][j] = -alpha * s_vtv[i * 16u + j];
        }
        aug[i][r] = s_b1[i];
    }
    float min_piv_a = 1.0e30f;
    for (uint col = 0u; col < r; ++col) {
        uint piv = col;
        float max_v = msl_abs_f32(A[col][col]);
        for (uint row = col + 1u; row < r; ++row) {
            float av = msl_abs_f32(A[row][col]);
            if (av > max_v) { max_v = av; piv = row; }
        }
        if (max_v < min_piv_a) min_piv_a = max_v;
        if (max_v < 1e-7f) break;
        if (piv != col) {
            for (uint c = col; c < r; ++c) { float t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t; }
            for (uint c = 0u; c < nrhs; ++c) { float t = aug[col][c]; aug[col][c] = aug[piv][c]; aug[piv][c] = t; }
        }
        float inv_p = 1.0f / A[col][col];
        A[col][col] = 1.0f;
        for (uint c = col + 1u; c < r; ++c) A[col][c] *= inv_p;
        for (uint c = 0u; c < nrhs; ++c) aug[col][c] *= inv_p;
        for (uint row = 0u; row < r; ++row) {
            if (row == col) continue;
            float f = A[row][col];
            if (f == 0.0f) continue;
            A[row][col] = 0.0f;
            for (uint c = col + 1u; c < r; ++c) A[row][c] -= f * A[col][c];
            for (uint c = 0u; c < nrhs; ++c) aug[row][c] -= f * aug[col][c];
        }
    }

    if (min_piv_a >= 1e-7f) {
        float S[16][16];
        float rhs2[16];
        for (uint i = 0u; i < r; ++i) {
            float c2_w1 = 0.0f;
            for (uint k = 0u; k < r; ++k) c2_w1 += (alpha * s_utu[i * 16u + k]) * aug[k][r];
            rhs2[i] = s_b2[i] - c2_w1;
            for (uint j = 0u; j < r; ++j) {
                float d2_ij = ((i == j) ? 1.0f : 0.0f) - alpha * s_vtu[j * 16u + i];
                float c2_wb = 0.0f;
                for (uint k = 0u; k < r; ++k) c2_wb += (alpha * s_utu[i * 16u + k]) * aug[k][j];
                S[i][j] = d2_ij - c2_wb;
            }
        }
        float z2[16];
        float min_piv_s = msl_solve_rxr_16(S, rhs2, r, z2);
        if (min_piv_s >= 1e-7f) {
            for (uint i = 0u; i < r; ++i) {
                float wb_z2 = 0.0f;
                for (uint j = 0u; j < r; ++j) wb_z2 += aug[i][j] * z2[j];
                s_z1[i] = aug[i][r] - wb_z2;
                s_z2[i] = z2[i];
            }
            return;
        }
    }

    /* Unconditionally nonsingular 2r x 2r partial-pivoting Gauss-Jordan fallback (det(I + alpha Omega) >= 1) */
    uint n2 = 2u * r;
    uint stride2 = n2 + 1u;
    for (uint i = 0u; i < r; ++i) {
        for (uint j = 0u; j < r; ++j) {
            s_lu32[i * stride2 + j]              = ((i == j) ? 1.0f : 0.0f) + alpha * s_vtu[i * 16u + j];
            s_lu32[i * stride2 + (r + j)]        = -alpha * s_vtv[i * 16u + j];
            s_lu32[(r + i) * stride2 + j]        =  alpha * s_utu[i * 16u + j];
            s_lu32[(r + i) * stride2 + (r + j)]  = ((i == j) ? 1.0f : 0.0f) - alpha * s_vtu[j * 16u + i];
        }
        s_lu32[i * stride2 + n2]       = s_b1[i];
        s_lu32[(r + i) * stride2 + n2] = s_b2[i];
    }
    for (uint col = 0u; col < n2; ++col) {
        uint piv = col;
        float max_v = msl_abs_f32(s_lu32[col * stride2 + col]);
        for (uint row = col + 1u; row < n2; ++row) {
            float av = msl_abs_f32(s_lu32[row * stride2 + col]);
            if (av > max_v) { max_v = av; piv = row; }
        }
        if (piv != col) {
            for (uint c = col; c <= n2; ++c) {
                float t = s_lu32[col * stride2 + c];
                s_lu32[col * stride2 + c] = s_lu32[piv * stride2 + c];
                s_lu32[piv * stride2 + c] = t;
            }
        }
        float diag = s_lu32[col * stride2 + col];
        if (msl_abs_f32(diag) < 1e-12f) diag = (diag >= 0.0f) ? 1e-12f : -1e-12f;
        float inv_p = 1.0f / diag;
        s_lu32[col * stride2 + col] = 1.0f;
        for (uint c = col + 1u; c <= n2; ++c) s_lu32[col * stride2 + c] *= inv_p;
        for (uint row = 0u; row < n2; ++row) {
            if (row == col) continue;
            float f = s_lu32[row * stride2 + col];
            if (f == 0.0f) continue;
            s_lu32[row * stride2 + col] = 0.0f;
            for (uint c = col + 1u; c <= n2; ++c) s_lu32[row * stride2 + c] -= f * s_lu32[col * stride2 + c];
        }
    }
    for (uint i = 0u; i < r; ++i) {
        s_z1[i] = s_lu32[i * stride2 + n2];
        s_z2[i] = s_lu32[(r + i) * stride2 + n2];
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

    float tau4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (fp.has_tau4 != 0u) msl_encode_tau4(fp.tau_val, tau4);

    device const float* hc = h_cond    + pid * fp.d_cond;
    device const float* hb = pulse_bus + pid * fp.d_bus;
    device float* dst      = cond_padded_out + pid * fp.out_dim_padded;

    for (uint c = tid; c < fp.out_dim_padded; c += tg_size) {
        if (c < fp.d_cond) dst[c] = hc[c];
        else if (c < fp.d_cond + fp.d_bus) dst[c] = hb[c - fp.d_cond];
        else if (fp.has_tau4 != 0u && c < fp.d_cond + fp.d_bus + 4u) dst[c] = tau4[c - fp.d_cond - fp.d_bus];
        else dst[c] = 0.0f;
    }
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
            float raw = msl_sanitize_f32(uv_base_row[r_idx * D + c]);
            return ((raw * s_u_s1[r_idx]) * s_u_s2[r_idx]) * s_u_scale[r_idx];
        } else {
            float raw = msl_sanitize_f32(uv_base_row[(base_rank + r_idx) * D + c]);
            return ((raw * s_v_s1[r_idx]) * s_v_s2[r_idx]) * s_v_scale[r_idx];
        }
    }
    uint m_slot = r_idx - r_cur;
    uint er_row = s_mos_row[m_slot];
    uint row_bytes = (D + 3u) >> 2u;
    if (!is_v) {
        return msl_unpack_ternary_elem(mos_u_2bit + er_row * row_bytes, c) * s_u_scale[r_idx];
    } else {
        return msl_unpack_ternary_elem(mos_b_2bit + er_row * row_bytes, c) * s_v_scale[r_idx];
    }
}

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
    uint tg_size                               [[threads_per_threadgroup]]
) {
    if (tg_id >= d_tier_counts[cp.tier_slot]) return;
    uint pid = idx_map[tg_id];
    uint D   = cp.D;
    uint rb  = cp.base_rank;
    uint r_cur = (cp.base_active != 0u) ? min(rb, 48u) : 0u;

    /* ~29.16 KiB SRAM total (<= 32 KiB Apple Silicon limit) */
    threadgroup float s_x[2048];
    threadgroup float s_cond_ab[4096];
    threadgroup float s_red[32];
    threadgroup float s_vtu[256];
    threadgroup float s_vtv[256];
    threadgroup float s_utu[256];
    threadgroup float s_b1[16];
    threadgroup float s_b2[16];
    threadgroup float s_z1[16];
    threadgroup float s_z2[16];
    threadgroup float s_u_s1[64], s_u_s2[64], s_u_scale[64];
    threadgroup float s_v_s1[64], s_v_s2[64], s_v_scale[64];
    threadgroup uint  s_mos_row[64];
    threadgroup int   s_best_e[4];
    threadgroup float s_best_g[4];
    threadgroup uint  s_r_mos_cnt;

    device float* x_global = h_state + pid * D;
    for (uint c = tid; c < D; c += tg_size) s_x[c] = msl_sanitize_f32(x_global[c]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 1. Compute exact 2^E unit-row normalization scales for base generator columns [0 .. r_cur-1] */
    device const float* uv_row = base_uv_gen + pid * (2u * D * rb);
    for (uint r = 0u; r < r_cur; ++r) {
        float u_amax = 0.0f, v_amax = 0.0f;
        for (uint c = tid; c < D; c += tg_size) {
            float au = msl_abs_f32(msl_sanitize_f32(uv_row[r * D + c]));
            float av = msl_abs_f32(msl_sanitize_f32(uv_row[(rb + r) * D + c]));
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
            float ux = (msl_sanitize_f32(uv_row[r * D + c]) * us1) * us2;
            float vx = (msl_sanitize_f32(uv_row[(rb + r) * D + c]) * vs1) * vs2;
            u_sq += ux * ux;
            v_sq += vx * vx;
        }
        float sum_u_sq = msl_tg_reduce_sum(u_sq, s_red, tid, tg_size);
        float sum_v_sq = msl_tg_reduce_sum(v_sq, s_red, tid, tg_size);
        if (tid == 0u) {
            s_u_s1[r] = us1; s_u_s2[r] = us2;
            s_u_scale[r] = (uz != 0) ? 0.0f : (1.0f / max(sqrt(sum_u_sq), 1e-12f));
            s_v_s1[r] = vs1; s_v_s2[r] = vs2;
            s_v_scale[r] = (vz != 0) ? 0.0f : (1.0f / max(sqrt(sum_v_sq), 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* 2. Route In-Generator top_k 2-bit MoS Specialists (scar_engine_cpu.c:681-764) */
    if (tid == 0u) s_r_mos_cnt = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cp.has_mos != 0u && cp.num_mos_experts > 0u && cp.mos_rank > 0u && cp.mos_top_k > 0u) {
        uint Dp  = cp.d_partner;
        uint Db  = cp.d_bus;
        uint Dab = Dp + Db;
        uint E   = cp.num_mos_experts;
        uint K   = min(min(cp.mos_top_k, 4u), E);

        device const float* hp = h_partner + pid * Dp;
        device const float* hb = pulse_bus + pid * Db;
        for (uint c = tid; c < Dp; c += tg_size) s_cond_ab[c]      = hp[c];
        for (uint c = tid; c < Db; c += tg_size) s_cond_ab[Dp + c] = hb[c];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            for (uint s = 0u; s < 4u; ++s) { s_best_e[s] = -1; s_best_g[s] = 0.0f; }
            for (uint e = 0u; e < E; ++e) {
                device const float* p_e = mos_poles + e * cp.d_pole;
                float cs = 0.0f;
                for (uint c = 0u; c < cp.d_pole; ++c) cs += s_cond_ab[c] * p_e[c];
                float gam_e = min(msl_sanitize_f32(mos_kg[E + e]), 64.0f);
                float gate = gam_e * msl_c1_cap_resonance(cs, mos_kg[e]);
                if (gate <= 0.0f) continue;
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

        float inv_sqrt_ab = 1.0f / sqrt(float(max(Dab, 1u)));
        uint a_row_bytes  = (Dab + 3u) >> 2u;
        uint u_row_bytes  = (D + 3u) >> 2u;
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

    /* 3. Lie-Trotter Tiling (r_tile_max = 16) + 2x2 Schur Complement (scar_codec_simd.c:1204-1206) */
    uint num_tiles = (r_tot + 15u) / 16u;
    float dt_tile  = cp.dt;
    float alpha    = 0.5f * dt_tile;

    for (uint t_idx = 0u; t_idx < num_tiles; ++t_idx) {
        uint r0 = t_idx * 16u;
        uint rt = min(16u, r_tot - r0);

        for (uint ij = tid; ij < rt * rt; ij += tg_size) {
            uint i = ij / rt;
            uint j = ij % rt;
            float vtu = 0.0f, vtv = 0.0f, utu = 0.0f;
            for (uint c = 0u; c < D; ++c) {
                float ui = msl_eval_uv_factor(false, r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float vi = msl_eval_uv_factor(true,  r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float uj = msl_eval_uv_factor(false, r0 + j, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float vj = msl_eval_uv_factor(true,  r0 + j, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                vtu += vi * uj;
                vtv += vi * vj;
                utu += ui * uj;
            }
            s_vtu[i * 16u + j] = vtu;
            s_vtv[i * 16u + j] = vtv;
            s_utu[i * 16u + j] = utu;
        }
        for (uint i = tid; i < rt; i += tg_size) {
            float vx = 0.0f, ux = 0.0f;
            for (uint c = 0u; c < D; ++c) {
                float ui = msl_eval_uv_factor(false, r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float vi = msl_eval_uv_factor(true,  r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                ux += ui * s_x[c];
                vx += vi * s_x[c];
            }
            s_b1[i] = vx;
            s_b2[i] = ux;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            msl_schur_solve_tile16(s_vtu, s_vtv, s_utu, s_b1, s_b2, rt, alpha, s_z1, s_z2, s_cond_ab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < D; c += tg_size) {
            float pz = 0.0f;
            for (uint i = 0u; i < rt; ++i) {
                float ui = msl_eval_uv_factor(false, r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                float vi = msl_eval_uv_factor(true,  r0 + i, c, D, r_cur, rb, cp.mos_rank, uv_row, mos_u_2bit, mos_b_2bit, s_u_s1, s_u_s2, s_u_scale, s_v_s1, s_v_s2, s_v_scale, s_mos_row);
                pz += ui * s_z1[i] - vi * s_z2[i];
            }
            s_x[c] -= dt_tile * pz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

    threadgroup float s_h[2048];
    threadgroup float s_u[2048];
    device float* h_row       = h_target + pid * D;
    device const float* v_row = mix_vel  + pid * D;

    uint num_blocks64    = D / 64u;
    uint num_simd_groups = max(tg_size / 32u, 1u);

    for (uint blk = simd_id; blk < num_blocks64; blk += num_simd_groups) {
        uint base = blk * 64u;
        uint c0 = base + 2u * simd_lane;
        uint c1 = c0 + 1u;

        /* 1. Forward FWHT-64 (normalized by 1/8) */
        float x0 = msl_sanitize_f32(h_row[c0]);
        float x1 = msl_sanitize_f32(h_row[c1]);
        msl_fwht64_simd32(x0, x1, simd_lane);
        x0 *= 0.125f;
        x1 *= 0.125f;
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
        float nrm_s = max(sqrt(sq), 1e-12f);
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
            float inv_det = 1.0f / max(a11 * a22 - a12 * a21, 1e-12f);
            float z1 = ( a22 * part_vx - a12 * part_ux) * inv_det;
            float z2 = (-a21 * part_vx + a11 * part_ux) * inv_det;
            x0 -= mp.dt_mix * (u0 * z1 - v0 * z2);
            x1 -= mp.dt_mix * (u1 * z1 - v1 * z2);
        }

        /* 3. Inverse FWHT-64 (normalized by 1/8) */
        msl_fwht64_simd32(x0, x1, simd_lane);
        h_row[c0] = x0 * 0.125f;
        h_row[c1] = x1 * 0.125f;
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
    uint old_len = min(recent_len[b], 64u);
    uchar tmp[64];
    if (p.T >= 64u) {
        uint start_t = p.T - 64u;
        for (uint i = 0u; i < 64u; ++i) tmp[i] = byte_ids[b * p.T + start_t + i];
        for (uint i = 0u; i < 64u; ++i) recent_bytes[b * 64u + i] = tmp[i];
        recent_len[b] = 64u;
    } else {
        uint new_len = min(old_len + p.T, 64u);
        uint keep_old = new_len - p.T;
        uint old_start = old_len - keep_old;
        for (uint i = 0u; i < keep_old; ++i) tmp[i] = recent_bytes[b * 64u + old_start + i];
        for (uint i = 0u; i < p.T; ++i) tmp[keep_old + i] = byte_ids[b * p.T + i];
        for (uint i = 0u; i < new_len; ++i) recent_bytes[b * 64u + i] = tmp[i];
        recent_len[b] = new_len;
    }
}

/* ============================================================================
 * 9. Kernel 8: Tsallis-1.5 SphericalCapSimplexHead + 0x00 Vacuum Abstention
 *    Exact Match to scar_engine_cpu.c:1516-1565!
 * ============================================================================ */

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
    uint tg_size                               [[threads_per_threadgroup]]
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

    threadgroup float s_hf[2048];
    threadgroup float s_red[32];
    threadgroup uint  s_idx[32];

    for (uint c = tid; c < Df; c += tg_size) {
        s_hf[c] = pulse_hf[pid * Df + c] + 0.25f * hf_raw[tg_id * Df + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_hf, s_red, Df, tid, tg_size);

    device const float* p_hw = pulse_hw  + pid * Dw;
    device const float* p_bs = pulse_bus + pid * Db;
    device float* row_logits = out_logits + ulong(tg_id) * ulong(V);
    device float* row_probs  = out_probs  + ulong(tg_id) * ulong(V);

    float mix_w0    = msl_sanitize_f32(head_scalars[0]);
    float mix_w1    = msl_sanitize_f32(head_scalars[1]);
    float mix_w2    = msl_sanitize_f32(head_scalars[2]);
    float head_temp = msl_sanitize_f32(head_scalars[3]);

    float local_max_sup = -2.0f;
    for (uint v = tid; v < V; v += tg_size) {
        float cf = 0.0f, cw = 0.0f, cb = 0.0f;
        device const float* af = out_form_anchors  + ulong(v) * ulong(Df);
        device const float* aw = out_world_anchors + ulong(v) * ulong(Dw);
        device const float* ab = out_bus_anchors   + ulong(v) * ulong(Db);
        for (uint c = 0u; c < Df; ++c) cf += s_hf[c] * af[c];
        for (uint c = 0u; c < Dw; ++c) cw += p_hw[c] * aw[c];
        for (uint c = 0u; c < Db; ++c) cb += p_bs[c] * ab[c];

        float mix_sum = msl_sanitize_f32(
            msl_sanitize_f32(mix_w0 * cf) +
            msl_sanitize_f32(mix_w1 * cw) +
            msl_sanitize_f32(mix_w2 * cb)
        );
        row_logits[v] = mix_sum;

        if (v > 0u) {
            float sup = 0.70f * cw + 0.30f * cb;
            if (sup > local_max_sup) local_max_sup = sup;
        }
    }
    float zmax = msl_apply_cap_gain_and_zmax_dev(
        row_logits, s_red, s_idx, head_temp, head_scalars[4], V, tid, tg_size
    );
    float max_world_support = msl_tg_reduce_max(local_max_sup, s_red, tid, tg_size);

    msl_tsallis15_dev(row_logits, row_probs, s_red, zmax, V, tid, tg_size);

    if (max_world_support < hp.vacuum_kappa) {
        if (tid == 0u) out_actions[tg_id] = 0u;
    } else {
        float best_p_loc = -1.0f;
        uint  best_v_loc = 0u;
        for (uint v = tid; v < V; v += tg_size) {
            float pv = row_probs[v];
            if (pv > best_p_loc || (pv == best_p_loc && v < best_v_loc)) {
                best_p_loc = pv;
                best_v_loc = v;
            }
        }
        float max_p = msl_tg_reduce_max(best_p_loc, s_red, tid, tg_size);
        uint cand_v = (best_p_loc == max_p) ? best_v_loc : 0xFFFFFFFFu;
        uint sg_v   = simd_min(cand_v);
        uint lane   = tid & 31u;
        uint simd_id = tid >> 5u;
        if (lane == 0u) s_idx[simd_id] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint n_simds = (tg_size + 31u) >> 5u;
            uint best_v = 0xFFFFFFFFu;
            for (uint s = 0u; s < n_simds; ++s) {
                if (s_idx[s] < best_v) best_v = s_idx[s];
            }
            if (best_v == 0xFFFFFFFFu) best_v = 0u;
            out_actions[tg_id] = (best_v == 0u)
                ? uchar(0u)
                : ((best_v <= 255u) ? uchar(best_v) : uchar(1u + ((best_v - 1u) % 255u)));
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
    threadgroup float s_zw[2048];
    threadgroup float s_scores[16];
    threadgroup float s_probs[16];
    threadgroup float s_red[32];

    for (uint c = tid; c < Dw; c += tg_size) {
        s_zw[c] = z_world_in[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    msl_unit_row_2e_tg(s_zw, s_red, Dw, tid, tg_size);

    for (uint c = tid; c < Dw; c += tg_size) {
        zw_u_out[c] = s_zw[c];
    }

    for (uint m = tid; m < 16u; m += tg_size) {
        device const float* pm = point3d_poles + m * Dw;
        float dot_m = 0.0f;
        for (uint c = 0u; c < Dw; ++c) {
            dot_m += s_zw[c] * pm[c];
        }
        s_scores[m] = 6.0f * dot_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    msl_tsallis15_tg(s_scores, s_probs, s_red, 16u, tid, tg_size);

    if (tid < 16u) {
        w_cap_out[tid] = s_probs[tid];
    }
    if (tid == 0u) {
        device const float* p_dirs3 = point3d_poles + 16u * Dw;
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        for (uint m = 0u; m < 16u; ++m) {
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
    const float two_pi = 6.283185307179586f;
    float inv_n = 1.0f / float(max(pp.num_points, 1u));
    for (uint k = tid; k < pp.cnt; k += tg_size) {
        uint g_idx = pp.p0 + k;
        float y = 1.0f - 2.0f * (float(g_idx) + 0.5f) * inv_n;
        float r = sqrt(max(0.0f, 1.0f - y * y));
        float th = two_pi * fmod(float(g_idx) * 0.61803398875f, 1.0f);
        xyz_out[k * 3u + 0u] = r * cos(th);
        xyz_out[k * 3u + 1u] = y;
        xyz_out[k * 3u + 2u] = r * sin(th);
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
    float px = clamp(msl_sanitize_f32(pt[0]), -1e6f, 1e6f);
    float py = clamp(msl_sanitize_f32(pt[1]), -1e6f, 1e6f);
    float pz = clamp(msl_sanitize_f32(pt[2]), -1e6f, 1e6f);

    for (uint f = tid; f < 15u; f += tg_size) {
        float freq = 1.57079632679f * float(f + 1u);
        float phase = msl_sanitize_f32(px * freq + py * (freq * 1.61803399f) + pz * (freq * 2.41421356f) + pp.tau * 3.14159265f);
        float pf0 = ((f % 3u) == 0u) ? px : (((f % 3u) == 1u) ? py : pz);
        float pf1 = (((f + 1u) % 3u) == 0u) ? px : ((((f + 1u) % 3u) == 1u) ? py : pz);
        s_emb[f * 4u + 0u] = cos(phase);
        s_emb[f * 4u + 1u] = sin(phase);
        s_emb[f * 4u + 2u] = cos(msl_sanitize_f32(freq * pf0));
        s_emb[f * 4u + 3u] = sin(msl_sanitize_f32(freq * pf1));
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
    device float* pt = xyz_inout + (pp.p0 + k) * 3u;
    device const float* vf = vel_out + k * 64u;
    device const float* p_dirs3 = point3d_poles + 16u * pp.d_world;

    float px = msl_sanitize_f32(pt[0]);
    float py = msl_sanitize_f32(pt[1]);
    float pz = msl_sanitize_f32(pt[2]);
    uint near_m = 0u;
    float best_dot = -3.402823466e+38f;
    for (uint m = 0u; m < 16u; ++m) {
        float d3 = px * p_dirs3[m * 3u + 0u] + py * p_dirs3[m * 3u + 1u] + pz * p_dirs3[m * 3u + 2u];
        float weighted = d3 + 0.5f * w_cap[m];
        if (weighted > best_dot) {
            best_dot = weighted;
            near_m = m;
        }
    }

    float vx_ot = 0.65f * (p_dirs3[near_m * 3u + 0u] - px) + 0.35f * (target_centroid[0] - px);
    float vy_ot = 0.65f * (p_dirs3[near_m * 3u + 1u] - py) + 0.35f * (target_centroid[1] - py);
    float vz_ot = 0.65f * (p_dirs3[near_m * 3u + 2u] - pz) + 0.35f * (target_centroid[2] - pz);

    const float inv21 = 1.0f / 21.0f;
    float vx_e8 = 0.0f, vy_e8 = 0.0f, vz_e8 = 0.0f;
    for (uint j = 0u; j < 21u; ++j) {
        vx_e8 += inv21 * msl_sanitize_f32(vf[j * 3u + 0u]);
        vy_e8 += inv21 * msl_sanitize_f32(vf[j * 3u + 1u]);
        vz_e8 += inv21 * msl_sanitize_f32(vf[j * 3u + 2u]);
    }
    vx_e8 = msl_sanitize_f32(vx_e8);
    vy_e8 = msl_sanitize_f32(vy_e8);
    vz_e8 = msl_sanitize_f32(vz_e8);

    pt[0] = msl_sanitize_f32(px + pp.dt * (0.75f * vx_ot + 0.25f * vx_e8));
    pt[1] = msl_sanitize_f32(py + pp.dt * (0.75f * vy_ot + 0.25f * vy_e8));
    pt[2] = msl_sanitize_f32(pz + pp.dt * (0.75f * vz_ot + 0.25f * vz_e8));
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

    threadgroup uint  s_ctx[64];
    threadgroup uint  s_clen;
    threadgroup float s_red[32];
    threadgroup float s_proj8[8];

    device uchar* ctx_row = d_ctx + ulong(row) * 64ul;
    if (tid == 0u) {
        if (is_root) {
            uint rlen = min(st_recent_len[0], 64u);
            uint plen = min(gp.prefix_len, 64u);
            uint tot  = rlen + plen;
            uint keep = min(tot, 64u);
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
            uint cl = min(d_clen[row], 64u);
            for (uint i = 0u; i < cl; ++i) s_ctx[i] = uint(ctx_row[i]);
            uint cb = d_cur_byte[row] & 0xFFu;
            if (cl < 64u) {
                s_ctx[cl++] = cb;
            } else {
                for (uint i = 0u; i < 63u; ++i) s_ctx[i] = s_ctx[i + 1u];
                s_ctx[63] = cb;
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
        const int wave_lags[7] = {0, 1, 2, 3, 5, 8, 13};
        int last_i = int(clen) - 1;
        uint cur_b = s_ctx[last_i] & 0xFFu;
        uint tok_t = cur_b % V;

        for (uint c = tid; c < Df; c += tg_size) hf_raw_row[c] = 0.0f;
        for (uint c = tid; c < Dw; c += tg_size) {
            hw_raw_row[c]  = 0.0f;
            hw_flow_row[c] = 0.0f; /* temporary m_span accumulator */
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (int k = 0; k < 7; ++k) {
            int idx = last_i - wave_lags[k];
            if (idx >= 0) {
                float nw_k = msl_sanitize_f32(head_scalars[6 + k]);
                uint lk = (s_ctx[idx] & 0xFFu) % V;
                uint sh = uint(k * 7);
                for (uint c = tid; c < Df; c += tg_size) {
                    hf_raw_row[c] += nw_k * byte_form_poles[ulong(lk) * ulong(Df) + ulong(msl_rolled64_src(c, sh))];
                }
                for (uint c = tid; c < Dw; c += tg_size) {
                    hw_raw_row[c] += nw_k * byte_world_poles[ulong(lk) * ulong(Dw) + ulong(msl_rolled64_src(c, sh))];
                }
            }
        }

        if (last_i >= 1 && (s_ctx[last_i - 1] & 0xFFu) == cur_b) {
            for (uint c = tid; c < Df; c += tg_size) hf_raw_row[c] += 0.42f * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, 5u))];
            for (uint c = tid; c < Dw; c += tg_size) hw_raw_row[c] += 0.42f * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, 5u))];
            if (last_i >= 2 && (s_ctx[last_i - 2] & 0xFFu) == cur_b) {
                for (uint c = tid; c < Df; c += tg_size) hf_raw_row[c] += 0.38f * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, 13u))];
                for (uint c = tid; c < Dw; c += tg_size) hw_raw_row[c] += 0.38f * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, 13u))];
                if (last_i >= 3 && (s_ctx[last_i - 3] & 0xFFu) == cur_b) {
                    for (uint c = tid; c < Df; c += tg_size) hf_raw_row[c] += 0.34f * byte_form_poles[ulong(tok_t) * ulong(Df) + ulong(msl_rolled64_src(c, 21u))];
                    for (uint c = tid; c < Dw; c += tg_size) hw_raw_row[c] += 0.34f * byte_world_poles[ulong(tok_t) * ulong(Dw) + ulong(msl_rolled64_src(c, 21u))];
                }
            }
        }

        /* Delimiter-masked morpheme span (max_span = 12, decay = 0.88^s, shift = s*3, mix = 0.28) */
        float dec = 1.0f;
        for (int s = 0; s < 12; ++s) {
            int idx = last_i - s;
            if (idx < 0) break;
            uchar sb = uchar(s_ctx[idx] & 0xFFu);
            if (s > 0 && msl_is_delimiter_byte(sb)) break;
            uint sk = uint(sb) % V;
            uint sh = uint(s * 3);
            for (uint c = tid; c < Dw; c += tg_size) {
                hw_flow_row[c] += dec * byte_world_poles[ulong(sk) * ulong(Dw) + ulong(msl_rolled64_src(c, sh))];
            }
            dec *= 0.88f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        msl_unit_row_2e_dev(hf_raw_row,  s_red, Df, tid, tg_size);
        msl_unit_row_2e_dev(hw_flow_row, s_red, Dw, tid, tg_size); /* m_span unit */
        msl_unit_row_2e_dev(hw_raw_row,  s_red, Dw, tid, tg_size); /* acc_w unit */

        for (uint c = tid; c < Dw; c += tg_size) {
            hw_raw_row[c] += 0.28f * hw_flow_row[c];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(hw_raw_row, s_red, Dw, tid, tg_size);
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
            if (orig_n2 < 1e-8f) {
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
        for (uint l = 0u; l < 8u; ++l) {
            device const float* ul = golden_u_lang + ulong(l) * ulong(Dw);
            float loc_dp = 0.0f;
            for (uint c = tid; c < Dw; c += tg_size) loc_dp += hw_flow_row[c] * ul[c];
            float pr = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
            if (tid == 0u) s_proj8[l] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < Dw; c += tg_size) {
            float lc = 0.0f;
            for (uint l = 0u; l < 8u; ++l) lc += s_proj8[l] * golden_u_lang[ulong(l) * ulong(Dw) + ulong(c)];
            hw_flow_row[c] -= lc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(hw_flow_row, s_red, Dw, tid, tg_size);
    }

    /* Pack x_qkv = [hf_flow | hw_flow] for existing BUS_QKV_E8 GEMM */
    device float* x_qkv_row = d_x_qkv + ulong(row) * ulong(Df + Dw);
    for (uint c = tid; c < Df; c += tg_size) x_qkv_row[c]      = hf_flow_row[c];
    for (uint c = tid; c < Dw; c += tg_size) x_qkv_row[Df + c] = hw_flow_row[c];

    /* Optional Tri-Compass input [P_perp_lang(hw), unit(hw - h_origin), unit(hw - virt_h_prev)] */
    if (gp.lean_mode == 0u && gp.has_tri_compass != 0u) {
        device float* t_row = d_tri_in + ulong(row) * ulong(3u * Dw);
        device float* vhprev_row = d_virt_hprev + ulong(row) * ulong(Dw);

        /* Compass 1: P_perp_lang(hw_flow) */
        for (uint l = 0u; l < 8u; ++l) {
            device const float* ul = golden_u_lang + ulong(l) * ulong(Dw);
            float loc_dp = 0.0f;
            for (uint c = tid; c < Dw; c += tg_size) loc_dp += ul[c] * hw_flow_row[c];
            float pr = msl_tg_reduce_sum(loc_dp, s_red, tid, tg_size);
            if (tid == 0u) s_proj8[l] = pr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < Dw; c += tg_size) {
            float lc = 0.0f;
            for (uint l = 0u; l < 8u; ++l) lc += s_proj8[l] * golden_u_lang[ulong(l) * ulong(Dw) + ulong(c)];
            t_row[c] = hw_flow_row[c] - lc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(t_row, s_red, Dw, tid, tg_size);

        /* Compass 2: Delta-Origin unit_2e(hw_flow - virt_h_origin) with singular guard */
        for (uint c = tid; c < Dw; c += tg_size) t_row[Dw + c] = hw_flow_row[c] - d_virt_horig[c];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float c2_nrm = msl_unit_row_2e_dev(t_row + Dw, s_red, Dw, tid, tg_size);
        if (c2_nrm < 1e-4f) {
            for (uint c = tid; c < Dw; c += tg_size) t_row[Dw + c] = 0.0f;
        }

        /* Compass 3: Causal Velocity unit_2e(hw_flow - virt_h_prev) + virtual update (zero state mutation!) */
        for (uint c = tid; c < Dw; c += tg_size) {
            t_row[2u * Dw + c] = hw_flow_row[c] - vhprev_row[c];
            vhprev_row[c]      = hw_flow_row[c];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float c3_nrm = msl_unit_row_2e_dev(t_row + 2u * Dw, s_red, Dw, tid, tg_size);
        if (c3_nrm < 1e-4f) {
            for (uint c = tid; c < Dw; c += tg_size) t_row[2u * Dw + c] = 0.0f;
        }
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
    uint tg_size                               [[threads_per_threadgroup]]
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
    uint nd_use  = min(n_delta, 34u);

    /* ~4.7 KiB SRAM total (works for df/dw/db/dk up to 4096+ and unbounded ring_len/biorth_slots!) */
    threadgroup float s_red[32];
    threadgroup float s_proj8[16];
    threadgroup float s_dk_dot_k[34];
    threadgroup float s_dk_dot_q[34];
    threadgroup float s_decay_j[34];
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
        for (uint j = 0u; j < 8u; ++j) {
            device const float* ut = behrens_scharf + ulong(j) * ulong(Dk);
            float lq = 0.0f, lk = 0.0f;
            for (uint c = tid; c < Dk; c += tg_size) {
                lq += ut[c] * q_row[c];
                lk += ut[c] * k_row[c];
            }
            float dq = msl_tg_reduce_sum(lq, s_red, tid, tg_size);
            float dk = msl_tg_reduce_sum(lk, s_red, tid, tg_size);
            if (tid == 0u) {
                s_proj8[j]      = dq;
                s_proj8[8u + j] = dk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < Dk; c += tg_size) {
            float jq = 0.0f, jk = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                float uj = behrens_scharf[ulong(8u + j) * ulong(Dk) + ulong(c)];
                jq += s_proj8[j]      * uj;
                jk += s_proj8[8u + j] * uj;
            }
            q_row[c] -= jq;
            k_row[c] -= jk;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        msl_unit_row_2e_dev(q_row, s_red, Dk, tid, tg_size);
        msl_unit_row_2e_dev(k_row, s_red, Dk, tid, tg_size);
    }

    /* 2. Canonical 1-hop causal key binding (0.72 * k_clean + 0.28 * roll64(virt_k_prev, 7)) -> out_dk */
    const uint has_kp = d_virt_has_kp[row];
    if (has_kp != 0u) {
        for (uint c = tid; c < Dk; c += tg_size) {
            out_dk[c] = 0.72f * k_row[c] + 0.28f * kprev_row[msl_rolled64_src(c, 7u)];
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
        float pt0    = clamp(msl_sanitize_f32(st_proper_time[0]), -1e6f, 1e6f);
        float prop_t = clamp(msl_sanitize_f32(pt0 + float(n_delta + 1u) * 0.50f), -1e6f, 1e6f);
        uint half_pairs = Df >> 1u;
        device float* hfp = d_hf_flow + ulong(row) * ulong(Df);
        for (uint idx = tid; idx < half_pairs; idx += tg_size) {
            uint b64 = (idx >> 5u) << 6u;
            uint k   = idx & 31u;
            float inv_f = pow(1000.0f, (-2.0f * float(k)) / 64.0f);
            float ang   = prop_t * inv_f;
            float c_ang = cos(ang);
            float s_ang = sin(ang);
            float x0 = hfp[b64 + k];
            float x1 = hfp[b64 + 32u + k];
            hfp[b64 + k]       = x0 * c_ang - x1 * s_ang;
            hfp[b64 + 32u + k] = x0 * s_ang + x1 * c_ang;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 4. Read-only W_fast + Virtual Rank-n_delta WY Overlay in true d_key space (scar_engine_cpu.c:2595-2636) */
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
    float k_dot_q = msl_sanitize_f32(msl_tg_reduce_sum(kq_loc, s_red, tid, tg_size));

    float tier_w0 = msl_sanitize_f32(head_scalars[13]);
    float tier_w1 = msl_sanitize_f32(head_scalars[14]);
    float tier_w2 = msl_sanitize_f32(head_scalars[15]);
    device const float* b_raw = yrow + 2u * Dk + Db;

    for (uint g = 0u; g < G; ++g) {
        float sig = msl_algebraic_sigmoid_f32(b_raw[g]);
        float bet = 0.50f * (0.15f + 0.85f * sig);
        float gm  = max(0.5f, 1.0f - 0.02f * bet);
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
        device const float* w_g = st_w_fast + ulong(g) * ulong(d_sub) * ulong(Dk);
        for (uint s = tid; s < d_sub; s += tg_size) {
            uint d_ch = ((Db % (16u * G)) == 0u)
                ? (((s >> 4u) * (16u * G)) + g * 16u + (s & 15u))
                : (g * d_sub + s);
            device const float* w_row = w_g + ulong(s) * ulong(Dk);
            float wk = msl_sanitize_f32(decay_w0 * msl_safe_state_dot_serial(out_dk, w_row, Dk));
            float wq = msl_sanitize_f32(decay_w0 * msl_safe_state_dot_serial(q_row,  w_row, Dk));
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
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 5. Read-Only SlidingRing in d_key space (kappa = 0.20, unbounded ring_len) */
    if (rl > 0u) {
        float local_wsum = 0.0f;
        if (rl <= 1024u) {
            for (uint r = tid; r < rl; r += tg_size) {
                if (st_ring_valid[r] != 0u) {
                    float cs = msl_safe_state_cos_serial(q_row, st_ring_keys + ulong(r) * ulong(Dk), Dk);
                    float cw = msl_c1_cap_resonance(cs, 0.20f);
                    s_scratch[r] = cw;
                    local_wsum += cw;
                } else {
                    s_scratch[r] = 0.0f;
                }
            }
            float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
            if (w_sum > 1e-6f && tier_w1 != 0.0f) {
                float inv_w = 1.0f / w_sum;
                for (uint d = tid; d < Db; d += tg_size) {
                    float acc_r = 0.0f;
                    for (uint r = 0u; r < rl; ++r) {
                        float cw = s_scratch[r];
                        if (cw > 0.0f) {
                            acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(st_ring_vals[ulong(r) * ulong(Db) + ulong(d)])));
                        }
                    }
                    bus_row[d] = msl_sanitize_f32(bus_row[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            for (uint r = tid; r < rl; r += tg_size) {
                if (st_ring_valid[r] != 0u) {
                    float cs = msl_safe_state_cos_serial(q_row, st_ring_keys + ulong(r) * ulong(Dk), Dk);
                    local_wsum += msl_c1_cap_resonance(cs, 0.20f);
                }
            }
            float w_sum = msl_tg_reduce_sum(local_wsum, s_red, tid, tg_size);
            if (w_sum > 1e-6f && tier_w1 != 0.0f) {
                float inv_w = 1.0f / w_sum;
                for (uint r_base = 0u; r_base < rl; r_base += 1024u) {
                    uint r_cnt = min(1024u, rl - r_base);
                    for (uint rl_idx = tid; rl_idx < r_cnt; rl_idx += tg_size) {
                        uint r = r_base + rl_idx;
                        if (st_ring_valid[r] != 0u) {
                            float cs = msl_safe_state_cos_serial(q_row, st_ring_keys + ulong(r) * ulong(Dk), Dk);
                            s_scratch[rl_idx] = msl_c1_cap_resonance(cs, 0.20f);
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
                                acc_r = msl_sanitize_f32(acc_r + msl_sanitize_f32(cw * msl_sanitize_f32(st_ring_vals[ulong(r_base + rl_idx) * ulong(Db) + ulong(d)])));
                            }
                        }
                        bus_row[d] = msl_sanitize_f32(bus_row[d] + msl_sanitize_f32(tier_w1 * msl_sanitize_f32(acc_r * inv_w)));
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }
        }
    }

    /* 6. Read-Only Cached BiorthogonalDualWheel in d_key space (kappa = 0.15, unbounded bslots) */
    if (bslots > 0u) {
        float local_max_bcos = -2.0f;
        if (bslots <= 1024u) {
            for (uint s = tid; s < bslots; s += tg_size) {
                if (st_biorth_valid[s] != 0u) {
                    float cs = msl_safe_state_cos_serial(q_row, st_biorth_keys      + ulong(s) * ulong(Dk), Dk);
                    float dc = msl_safe_state_dot_serial(q_row, st_biorth_dual_keys + ulong(s) * ulong(Dk), Dk);
                    if (cs > local_max_bcos) local_max_bcos = cs;
                    s_scratch[s] = clamp(dc, 0.0f, 1.5f);
                } else {
                    s_scratch[s] = 0.0f;
                }
            }
            float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
            float h_gate   = min(1.0f, 2.0f * msl_c1_cap_resonance(max_bcos, 0.15f));
            if (h_gate > 0.0f && tier_w2 != 0.0f) {
                for (uint d = tid; d < Db; d += tg_size) {
                    float acc_b = 0.0f;
                    for (uint s = 0u; s < bslots; ++s) {
                        float a_s = s_scratch[s] * h_gate;
                        if (a_s > 0.0f) {
                            acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(st_biorth_vals[ulong(s) * ulong(Db) + ulong(d)])));
                        }
                    }
                    bus_row[d] = msl_sanitize_f32(bus_row[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            for (uint s = tid; s < bslots; s += tg_size) {
                if (st_biorth_valid[s] != 0u) {
                    float cs = msl_safe_state_cos_serial(q_row, st_biorth_keys + ulong(s) * ulong(Dk), Dk);
                    if (cs > local_max_bcos) local_max_bcos = cs;
                }
            }
            float max_bcos = msl_tg_reduce_max(local_max_bcos, s_red, tid, tg_size);
            float h_gate   = min(1.0f, 2.0f * msl_c1_cap_resonance(max_bcos, 0.15f));
            if (h_gate > 0.0f && tier_w2 != 0.0f) {
                for (uint s_base = 0u; s_base < bslots; s_base += 1024u) {
                    uint s_cnt = min(1024u, bslots - s_base);
                    for (uint sl_idx = tid; sl_idx < s_cnt; sl_idx += tg_size) {
                        uint s = s_base + sl_idx;
                        if (st_biorth_valid[s] != 0u) {
                            float dc = msl_safe_state_dot_serial(q_row, st_biorth_dual_keys + ulong(s) * ulong(Dk), Dk);
                            s_scratch[sl_idx] = clamp(dc, 0.0f, 1.5f);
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
                                acc_b = msl_sanitize_f32(acc_b + msl_sanitize_f32(a_s * msl_sanitize_f32(st_biorth_vals[ulong(s_base + sl_idx) * ulong(Db) + ulong(d)])));
                            }
                        }
                        bus_row[d] = msl_sanitize_f32(bus_row[d] + msl_sanitize_f32(tier_w2 * msl_sanitize_f32(acc_b)));
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }
        }
    }

    /* 7. Combine Tri-Compass (0.20x) + USCARv2 + Zero-Preserving Saturation */
    if (gp.lean_mode == 0u && gp.has_tri_compass != 0u) {
        device const float* t_row = tri_out + ulong(row) * ulong(Db);
        for (uint d = tid; d < Db; d += tg_size) {
            bus_row[d] = msl_sanitize_f32(bus_row[d] + 0.20f * msl_sanitize_f32(t_row[d]));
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

    /* 8. Prepare Cycle-0 FLOW_F conditioning vector [hw_flow | bus_p | tau4(0.25f) | 0] if num_cycles > 0 */
    if (gp.num_cycles > 0u && gp.in_ff_padded > 0u) {
        float tau4[4];
        msl_encode_tau4(0.25f, tau4);
        device const float* hw_row = d_hw_flow  + ulong(row) * ulong(Dw);
        device float*       c_dst  = d_cond_out + ulong(row) * ulong(gp.in_ff_padded);
        for (uint c = tid; c < gp.in_ff_padded; c += tg_size) {
            if (c < Dw) c_dst[c] = hw_row[c];
            else if (c < Dw + Db) c_dst[c] = bus_row[c - Dw];
            else if (c < Dw + Db + 4u) c_dst[c] = tau4[c - Dw - Db];
            else c_dst[c] = 0.0f;
        }
    }
}

/* Stage 4: Batched Cycle-0 Symplectic Cayley-Woodbury Step (rb <= 8, D <= 4096, DRY msl_schur_solve_tile16)
 *          + optional packing of next conditioning vector [h_state | bus_p | tau4(0.25f) | 0] */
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
    uint rb = min(cp.rb, 8u);

    /* ~7.9 KiB SRAM total (zero 2048 s_x array; supports arbitrary D <= 4096+) */
    threadgroup float s_red[32];
    threadgroup float s_vtu[256];
    threadgroup float s_vtv[256];
    threadgroup float s_utu[256];
    threadgroup float s_b1[16];
    threadgroup float s_b2[16];
    threadgroup float s_z1[16];
    threadgroup float s_z2[16];
    threadgroup float s_u_s1[8], s_u_s2[8], s_u_scale[8];
    threadgroup float s_v_s1[8], s_v_s2[8], s_v_scale[8];
    threadgroup float s_lu32[32 * 33];

    device float* h_row = h_state + ulong(row) * ulong(D);

    if (cp.do_cayley != 0u && rb > 0u) {
        device const float* u_row = u_gen + ulong(row) * ulong(rb) * ulong(D);
        device const float* v_row = v_gen + ulong(row) * ulong(rb) * ulong(D);

        /* 1. Exact 2^E unit-row normalization scales for U[0..rb-1] and V[0..rb-1] */
        for (uint r = 0u; r < rb; ++r) {
            float u_amax = 0.0f, v_amax = 0.0f;
            for (uint c = tid; c < D; c += tg_size) {
                float au = msl_abs_f32(msl_sanitize_f32(u_row[ulong(r) * ulong(D) + ulong(c)]));
                float av = msl_abs_f32(msl_sanitize_f32(v_row[ulong(r) * ulong(D) + ulong(c)]));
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
                float ux = (msl_sanitize_f32(u_row[ulong(r) * ulong(D) + ulong(c)]) * us1) * us2;
                float vx = (msl_sanitize_f32(v_row[ulong(r) * ulong(D) + ulong(c)]) * vs1) * vs2;
                u_sq += ux * ux;
                v_sq += vx * vx;
            }
            float sum_u_sq = msl_tg_reduce_sum(u_sq, s_red, tid, tg_size);
            float sum_v_sq = msl_tg_reduce_sum(v_sq, s_red, tid, tg_size);
            if (tid == 0u) {
                s_u_s1[r] = us1; s_u_s2[r] = us2;
                s_u_scale[r] = (uz != 0) ? 0.0f : (1.0f / max(sqrt(sum_u_sq), 1e-12f));
                s_v_s1[r] = vs1; s_v_s2[r] = vs2;
                s_v_scale[r] = (vz != 0) ? 0.0f : (1.0f / max(sqrt(sum_v_sq), 1e-12f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2. Build r x r Gram blocks (rb <= 8 => rb*rb <= 64) + RHS b1 = V^T x, b2 = U^T x */
        for (uint ij = tid; ij < rb * rb; ij += tg_size) {
            uint i = ij / rb;
            uint j = ij % rb;
            float vtu = 0.0f, vtv = 0.0f, utu = 0.0f;
            float ui_s1 = s_u_s1[i], ui_s2 = s_u_s2[i], ui_sc = s_u_scale[i];
            float vi_s1 = s_v_s1[i], vi_s2 = s_v_s2[i], vi_sc = s_v_scale[i];
            float uj_s1 = s_u_s1[j], uj_s2 = s_u_s2[j], uj_sc = s_u_scale[j];
            float vj_s1 = s_v_s1[j], vj_s2 = s_v_s2[j], vj_sc = s_v_scale[j];
            device const float* ui_p = u_row + ulong(i) * ulong(D);
            device const float* vi_p = v_row + ulong(i) * ulong(D);
            device const float* uj_p = u_row + ulong(j) * ulong(D);
            device const float* vj_p = v_row + ulong(j) * ulong(D);
            for (uint c = 0u; c < D; ++c) {
                float ui = ((msl_sanitize_f32(ui_p[c]) * ui_s1) * ui_s2) * ui_sc;
                float vi = ((msl_sanitize_f32(vi_p[c]) * vi_s1) * vi_s2) * vi_sc;
                float uj = ((msl_sanitize_f32(uj_p[c]) * uj_s1) * uj_s2) * uj_sc;
                float vj = ((msl_sanitize_f32(vj_p[c]) * vj_s1) * vj_s2) * vj_sc;
                vtu += vi * uj;
                vtv += vi * vj;
                utu += ui * uj;
            }
            s_vtu[i * 16u + j] = vtu;
            s_vtv[i * 16u + j] = vtv;
            s_utu[i * 16u + j] = utu;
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
            msl_schur_solve_tile16(s_vtu, s_vtv, s_utu, s_b1, s_b2, rb, 0.5f * cp.dt, s_z1, s_z2, s_lu32);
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
        float tau4[4];
        msl_encode_tau4(0.25f, tau4);
        uint Db = cp.d_bus;
        device const float* b_row = bus_p    + ulong(row) * ulong(Db);
        device float*       c_dst = cond_out + ulong(row) * ulong(cp.next_cond_padded);
        for (uint c = tid; c < cp.next_cond_padded; c += tg_size) {
            if (c < D) c_dst[c] = h_row[c];
            else if (c < D + Db) c_dst[c] = b_row[c - D];
            else if (c < D + Db + 4u) c_dst[c] = tau4[c - D - Db];
            else c_dst[c] = 0.0f;
        }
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
    threadgroup uint  s_prev_win[8];
    threadgroup uint  s_win_len;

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
            float temp_denom = max(msl_abs_f32(msl_sanitize_f32(head_scalars[3])), 1.0f);
            s_trans_conf = msl_sanitize_f32(
                msl_sanitize_f32(prev_p[tok_v]) +
                0.05f * (msl_sanitize_f32(prev_l[tok_v]) / temp_denom)
            );
            d_bbytes[ulong(row) * ulong(gp.H_st) + ulong(gp.step_idx)] = uchar(cb);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    /* 1. hf_byte = unit_2e(hf_flow + 0.25 * hf_raw) */
    for (uint c = tid; c < Df; c += tg_size) {
        hf_byte_row[c] = msl_sanitize_f32(msl_sanitize_f32(hf_byte_row[c]) + 0.25f * msl_sanitize_f32(hf_raw_row[c]));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    msl_unit_row_2e_dev(hf_byte_row, s_red, Df, tid, tg_size);

    /* 2. SphericalCapSimplexHead logits + cap_gain (m_8) + Tsallis-1.5 probabilities */
    float mix_w0 = msl_sanitize_f32(head_scalars[0]);
    float mix_w1 = msl_sanitize_f32(head_scalars[1]);
    float mix_w2 = msl_sanitize_f32(head_scalars[2]);
    float h_temp = msl_sanitize_f32(head_scalars[3]);
    for (uint v = tid; v < V; v += tg_size) {
        device const float* af = out_form_anchors  + ulong(v) * ulong(Df);
        device const float* aw = out_world_anchors + ulong(v) * ulong(Dw);
        device const float* ab = out_bus_anchors   + ulong(v) * ulong(Db);
        float cf = 0.0f, cw = 0.0f, cb_dot = 0.0f;
        for (uint c = 0u; c < Df; ++c) cf     += hf_byte_row[c] * af[c];
        for (uint c = 0u; c < Dw; ++c) cw     += hw_flow_row[c] * aw[c];
        for (uint c = 0u; c < Db; ++c) cb_dot += bus_row[c]     * ab[c];
        float mix_sum = msl_sanitize_f32(
            msl_sanitize_f32(mix_w0 * cf) +
            msl_sanitize_f32(mix_w1 * cw) +
            msl_sanitize_f32(mix_w2 * cb_dot)
        );
        l_row[v] = mix_sum;
    }
    float zmax = msl_apply_cap_gain_and_zmax_dev(
        l_row, s_red, s_idx, h_temp, head_scalars[4], V, tid, tg_size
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
                float best_sc = -3.402823466e+38f;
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
        for (uint c = tid; c < Dw; c += tg_size) {
            float av = msl_abs_f32(msl_sanitize_f32(st_h_prev[c]));
            if (av > hp_amax_loc) hp_amax_loc = av;
        }
        float hp_amax = msl_tg_reduce_max(hp_amax_loc, s_red, tid, tg_size);
        if (hp_amax > 0.0f) {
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
        val_align = msl_sanitize_f32(0.25f * msl_sanitize_f32(msl_tg_reduce_sum(lva, s_red, tid, tg_size)));
    }

    float pen_w = clamp(msl_sanitize_f32(gp.anti_loop_penalty), 0.0f, 1e6f);
    float loop_rep = (pen_w > 0.0f)
        ? msl_sanitize_f32(pen_w * msl_c1_cap_resonance(max_loop_cos, 0.35f))
        : 0.0f;

    if (tid == 0u) {
        float new_cum = msl_sanitize_f32(d_cum_score[row] + msl_sanitize_f32(s_trans_conf + val_align - loop_rep));
        d_cum_score[row] = new_cum;
        if (s + 1u == gp.H_st) {
            d_bscores[row] = msl_sanitize_f32(new_cum / float(max(gp.H_st, 1u)));
        }
        uint cl = min(d_clen[row], 64u);
        uint wlen = min(cl, 8u);
        s_win_len = wlen;
        device const uchar* ctx_row = d_ctx + ulong(row) * 64ul;
        for (uint lb = 0u; lb < wlen; ++lb) {
            s_prev_win[lb] = uint(ctx_row[cl - 1u - lb]) % V;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Select next speculative non-vacuum byte via parallel argmax with semantic repulsive cosine */
    if (s + 1u < gp.H_st) {
        uint v_lo = (V > 1u) ? 1u : 0u;
        float temp_denom   = max(msl_abs_f32(msl_sanitize_f32(head_scalars[3])), 1.0f);
        float eff_temp_pen = min(temp_denom, 1e6f);
        uint wlen = s_win_len;

        float best_sc_loc = -3.402823466e+38f;
        uint  best_v_loc  = 0xFFFFFFFFu;
        for (uint v = v_lo + tid; v < V; v += tg_size) {
            float sc_v = msl_sanitize_f32(l_row[v]);
            if (pen_w > 0.0f && wlen > 0u) {
                device const float* wp_v = byte_world_poles + ulong(v) * ulong(Dw);
                float rep_c = -1.0f;
                for (uint lb = 0u; lb < wlen; ++lb) {
                    device const float* wp_p = byte_world_poles + ulong(s_prev_win[lb]) * ulong(Dw);
                    float c_bv = 0.0f;
                    for (uint c = 0u; c < Dw; ++c) c_bv += wp_v[c] * wp_p[c];
                    if (c_bv > rep_c) rep_c = c_bv;
                }
                float cap_r = msl_c1_cap_resonance(rep_c, 0.50f);
                if (cap_r > 0.0f) {
                    sc_v = msl_sanitize_f32(sc_v - msl_sanitize_f32(pen_w * msl_sanitize_f32(eff_temp_pen * cap_r)));
                }
            }
            if (best_v_loc == 0xFFFFFFFFu || sc_v > best_sc_loc) {
                best_sc_loc = sc_v;
                best_v_loc  = v;
            }
        }

        float best_sc_all = msl_tg_reduce_max(best_sc_loc, s_red, tid, tg_size);
        uint cand_i = (best_v_loc != 0xFFFFFFFFu && best_sc_loc == best_sc_all) ? best_v_loc : 0xFFFFFFFFu;
        uint lane    = tid & 31u;
        uint simd_id = tid >> 5u;
        uint num_sg  = (tg_size + 31u) >> 5u;
        uint sg_min  = simd_min(cand_i);
        if (lane == 0u) s_idx[simd_id] = sg_min;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint vi = (lane < num_sg) ? s_idx[lane] : 0xFFFFFFFFu;
            uint tot_min = simd_min(vi);
            if (lane == 0u) {
                uint next_v = (tot_min < V) ? tot_min : v_lo;
                d_cur_byte[row] = uint(msl_vocab_token_to_nonvac_byte(next_v));
            }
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
    for (uint i = tid; i < 64u; i += tg_size) d_ctx[ulong(br) * 64ul + ulong(i)] = d_ctx[i];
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

    uint r = row_indices[tg_id];
    uint cb = col_blk_indices[tg_id];
    device float* out_b = out_blocks64 + ulong(tg_id) * 64UL;
    if (r >= P.rows || cb >= P.blocks_per_row) {
        out_b[tid] = 0.0f;
        return;
    }

    uint c0 = cb << 6;
    uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);

    if ((P.subflags2d & 0x0001u) != 0u) {
        device uint* out_u = (device uint*)out_b;
        if (tid < valid) {
            device const uint* raw_u = (device const uint*)(blob + P.codes_offset);
            out_u[tid] = raw_u[ulong(r) * ulong(P.cols) + ulong(c0 + tid)];
        } else {
            out_u[tid] = 0u;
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
    bool bs_is_pos = bs_finite && ((bs_raw & 0x80000000u) == 0u) && (bs_mag != 0u);
    ulong zm = ((P.subflags2d & 0x0008u) != 0u)
                   ? msl_popcnt_lookup(blob, P.zmask_offset, P.dir_words, P.zmask_active_cnt, blk)
                   : 0UL;
    ulong nzm = ((P.subflags2d & 0x0010u) != 0u)
                    ? msl_popcnt_lookup(blob, P.nzero_offset, P.dir_words, P.nzero_active_cnt, blk)
                    : 0UL;
    ulong nm = ((P.subflags2d & 0x0100u) != 0u)
                   ? msl_popcnt_lookup(blob, P.nan_offset, P.dir_words, P.nan_active_cnt, blk)
                   : 0UL;

    threadgroup float s_buf[64];
    threadgroup uint* s_u32 = (threadgroup uint*)s_buf;

    /* Gate G0 fast path ONLY for negative sentinel (-1.0f) or (bscale == 0.0f && scar_rank == 0) */
    if (bs_is_neg || (!bs_is_pos && P.scar_rank == 0u)) {
        uint g0_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                g0_bits = 0x7FC00000u;
            } else if (((nzm >> tid) & 1UL) != 0UL) {
                g0_bits = 0x80000000u;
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
            if (P.codec_mode == 1u) {
                uint oct = tid >> 3;
                uint lane = tid & 7u;
                uchar code = blob[P.codes_offset + ulong(blk) * 8UL + oct];
                cw = e8_lut[uint(code) * 8u + lane];
            } else {
                device const float* d4 = ((P.subflags2d & 0x0040u) != 0u)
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

        float lat_m = 0.0f;
        int lat_e = 0;
        if (bs_is_pos) {
            msl_fwht64_tg(s_buf, tid);
            float v = s_buf[tid] * signs64[tid];
            int e_v = 0, e_bs = 0;
            float m_v = msl_frexp_ieee_bits(as_type<uint>(v), e_v);
            float m_bs = msl_frexp_ieee_bits(bs_raw, e_bs);
            if (m_v != 0.0f && m_bs != 0.0f) {
                float p_lat = m_v * m_bs;
                int e_p = 0;
                lat_m = msl_frexp_ieee_bits(as_type<uint>(p_lat), e_p);
                lat_e = e_v + e_bs + e_p;
            }
        }

        uint out_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                out_bits = 0x7FC00000u;
            } else if (((zm >> tid) & 1UL) != 0UL) {
                out_bits = (((nzm >> tid) & 1UL) != 0UL) ? 0x80000000u : 0u;
            } else {
                float sc_m = 0.0f;
                int sc_e = 0;
                if (P.scar_rank > 0u) {
                    device const uint* gammas_u = (device const uint*)(blob + P.gamma_offset);
                    uint ta_rb = scar_core_ternary_row_bytes(P.cols);
                    uint tb_rb = scar_core_ternary_row_bytes(P.scar_rank);
                    device const uchar* tb_row = blob + P.tb_offset + ulong(r) * ulong(tb_rb);
                    uint c = c0 + tid;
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
                device const uchar* p_deq = blob + P.deq_offset;
                device const ushort* row_m = (device const ushort*)p_deq;
                device const short*  row_e = (device const short*)(p_deq + ulong(P.rows) * 2UL);
                device const ushort* col_m = (device const ushort*)(p_deq + ulong(P.rows) * 4UL);
                device const short*  col_e = (device const short*)(p_deq + ulong(P.rows) * 4UL + ulong(P.cols) * 2UL);
                uint c = c0 + tid;
                float eq_m = 0.0f;
                int eq_e = 0;
                msl_add_scaled_2e_f32(sc_m, sc_e, lat_m, lat_e, eq_m, eq_e);
                float out_v = msl_unscale_bilateral_2e_f32(eq_m, row_m[r], int(row_e[r]) + eq_e, col_m[c], int(col_e[c]));
                out_bits = as_type<uint>(out_v);
            }
        }
        s_u32[tid] = out_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((P.subflags2d & 0x0020u) != 0u && P.num_spikes > 0u && tid < valid) {
        device const uint* row_offs = (device const uint*)(blob + P.spikes_offset);
        ulong offs_aligned = ((ulong(P.rows) + 1UL) * 4UL + 63UL) & ~63UL;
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
    ((device uint*)out_b)[tid] = (tid < valid) ? s_u32[tid] : 0u;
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
    uint D = P.dim;
    uint T = P.num_frames;
    uint R = P.eff_rank;
    if (R == 0u) {
        for (uint d = tid; d < D; d += tg_size) {
            ulong idx = ulong(d) * ulong(T) + ulong(t);
            out_dt[idx] = msl_sanitize_f32(in_dt[idx]);
        }
        return;
    }
    if (R > 256u) return;

    threadgroup float s_coeff_hi[256];
    threadgroup float s_coeff_lo[256];
    threadgroup float s_red[64];

    /* Per-frame 2^E Sterbenz-Dekker equilibration (0-ULP power-of-2; immune to 1e-42 .. +-FLT_MAX) */
    float local_amax = 0.0f;
    for (uint d = tid; d < D; d += tg_size) {
        float av = msl_abs_f32(msl_sanitize_f32(in_dt[ulong(d) * ulong(T) + ulong(t)]));
        if (av > local_amax) local_amax = av;
    }
    float amax = msl_tg_reduce_max(local_amax, s_red, tid, tg_size);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_2e(amax, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (uint d = tid; d < D; d += tg_size) {
            out_dt[ulong(d) * ulong(T) + ulong(t)] = 0.0f;
        }
        return;
    }

    /* Pass 1: finish ALL s_coeff[0..R-1] = <U_tilde_j[:, r], in_s[:, t]> BEFORE writing out_dt (in-place safe!) */
    for (uint r = 0u; r < R; ++r) {
        float2 acc = float2(0.0f, 0.0f);
        for (uint k = tid; k < D; k += tg_size) {
            float xk = (msl_sanitize_f32(in_dt[ulong(k) * ulong(T) + ulong(t)]) * s1) * s2;
            float ut = msl_sanitize_f32(u_tilde_j[ulong(k) * ulong(R) + ulong(r)]);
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
    for (uint d = tid; d < D; d += tg_size) {
        ulong idx = ulong(d) * ulong(T) + ulong(t);
        float xs = (msl_sanitize_f32(in_dt[idx]) * s1) * s2;
        float2 sub = float2(0.0f, 0.0f);
        ulong u_base = ulong(d) * ulong(R);
        for (uint r = 0u; r < R; ++r) {
            float uj = msl_sanitize_f32(u_j[u_base + ulong(r)]);
            float2 p_hi = msl_two_prod(uj, s_coeff_hi[r]);
            float  p_lo = msl_sanitize_f32(uj * s_coeff_lo[r]);
            sub = msl_dd_add(sub, msl_dd_add(p_hi, float2(p_lo, 0.0f)));
        }
        float2 diff = msl_dd_add(float2(xs, 0.0f), float2(-sub.x, -sub.y));
        float res_s = msl_sanitize_f32(diff.x + diff.y);
        out_dt[idx] = msl_sanitize_f32((res_s * inv_s1) * inv_s2);
    }
}

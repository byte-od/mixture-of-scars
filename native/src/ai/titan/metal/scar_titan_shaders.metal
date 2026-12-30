/*
 * native/src/metal/scar_titan_shaders.metal
 *
 * Sovereign MoS + SCache O(1) Titan Apple Metal Zero-Copy Kernels (Paper 2a):
 *   ByteShockFrontEnd, F2 CSR, E8/FWHT-64 Ternary GEMM, SCache O(1) Chunkwise WY,
 *   .uscar v2 O(1) Query, Cayley-Woodbury + MoS, Tsallis-1.5 Head, PointScarFlow 3D,
 *   and VirtualGhostJumpDelta.
 * Compiled independently to scar_titan.metallib with -fno-fast-math.
 */

#define SCAR_MSL_NEED_INFER_COMMON 1
#include "scar_metal_common.metal.inc"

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
using ScarMslGjCayleyParams    = ScarGpuGjCayleyParams;
using ScarMslGhostJumpParams   = ScarGpuGhostJumpParams;
inline uchar msl_vocab_token_to_nonvac_byte(uint v) {
    return scar_core_vocab_token_to_nonvac_byte(v);
}
inline int msl_op_is_active(float tau_base, uint rank_scar, float gamma_scar) {
    return scar_core_op_is_active(tau_base, rank_scar, gamma_scar);
}
inline void msl_encode_tau4(float tau_val, thread float out4[4]) {
    scar_core_encode_tau4(tau_val, out4);
}
/* Single-source delimiter byte predicate from scar_math_2e_core.inc */
inline bool msl_is_delimiter_byte(uchar b) {
    return scar_core_is_delimiter_byte(b) != 0;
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
                            dot_lane = fma(m0, msl_fma_dot4(rx1, float4(s_lut_h4[l0 + 1u]), msl_fma_dot4(rx0, float4(s_lut_h4[l0 + 0u]), 0.0f)),
                                       fma(m1, msl_fma_dot4(rx3, float4(s_lut_h4[l1 + 1u]), msl_fma_dot4(rx2, float4(s_lut_h4[l1 + 0u]), 0.0f)),
                                       fma(m2, msl_fma_dot4(rx5, float4(s_lut_h4[l2 + 1u]), msl_fma_dot4(rx4, float4(s_lut_h4[l2 + 0u]), 0.0f)),
                                       fma(m3, msl_fma_dot4(rx7, float4(s_lut_h4[l3 + 1u]), msl_fma_dot4(rx6, float4(s_lut_h4[l3 + 0u]), 0.0f)),
                                           dot_lane))));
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

    /* ~25.54 KiB SRAM total (well within 32 KiB Apple Silicon limit) */
    threadgroup float s_wy[SCAR_METAL_MAX_MODEL_DIM];
    threadgroup float s_scratch[SCAR_USCAR_SROT_CAP];
    threadgroup float s_alpha[256];
    threadgroup float s_red[32];
    threadgroup uint  s_ctrl_u[SCAR_USCAR_CTRL_WORDS];
    threadgroup uint  s_bkt_u[SCAR_MSL_USCAR_BKT_WORDS];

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
                bp.uscar_byte_len,
                s_wy, s_scratch, s_alpha, s_ctrl_u, s_bkt_u, s_red, tid, tg_size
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


/*
 * native/src/metal/scar_qw4_shaders.metal
 *
 * Route-1 PoC (Qwen4-35B-SCache, Paper 2b) Apple Metal Zero-Copy Kernels:
 *   Extended Block-GEMV/GEMM (E8/E8H/Twisted/INT4 + SGM), MoE Top-K, DeltaNet,
 *   Transplanted SCache MH O(1) + .uscar v2 Query, Engram/PLE, and Tsallis-1.5 QMC.
 * Compiled independently to scar_qw4.metallib with -fno-fast-math.
 */

#define SCAR_MSL_NEED_INFER_COMMON 1
#include "scar_metal_common.metal.inc"
#include "scar_qw4_gpu_abi.inc"
#include "scar_qw4_math.inc"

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
/* Wave 2M-3: Parallel Stage-1 per-TG Top-8 SRAM merge (<= 512 values, 0 DRAM vocab scan, 0.0-ULP parity with C99). */
inline float msl_top8_margin_tg_top8(
    device const float* tg_top8_val,
    device const uint*  tg_top8_cnt,
    uint                vocab_size,
    threadgroup float*  s_red,
    threadgroup uint*   s_idx,
    uint                tid,
    uint                tg_size,
    thread float*       out_top8_opt = nullptr
) {
    const uint k_cap = min(SCAR_CAP_MARGIN_TOP_K, vocab_size);
    if (k_cap <= 1u) {
        if (out_top8_opt != nullptr) {
            for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) out_top8_opt[j] = -SCAR_FLT_MAX_F32;
        }
        return 0.0f;
    }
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
    return msl_top8_extract_margin_f32(loc_val, loc_cnt, k_cap, s_red, s_idx, tid, tg_size, out_top8_opt);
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

/* Wave M3/M5 DRY: Single-source 16-lane half-warp butterfly reductions (descending 8,4,2,1 order, 0.0-ULP bit-exact
 * across msl_qw4_dn_recur_batch_reg, msl_qw4_wfast_hw16_row_dot_f32, msl_qw4_block_gemm_i4_sgm_impl, and hw16 B=1 Block-GEMV). */
inline float msl_qw4_hw16_sum_f32(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline uint msl_qw4_hw16_or_u32(uint v) {
    v |= simd_shuffle_xor(v, 8u);
    v |= simd_shuffle_xor(v, 4u);
    v |= simd_shuffle_xor(v, 2u);
    v |= simd_shuffle_xor(v, 1u);
    return v;
}

inline uint msl_qw4_block_scale_bits(
    device const uchar* blob,
    ScarGpuBlockGemvParams gp,
    uint blk
) {
    uint sidx = scar_core_sci2d_scale_idx(blk, gp.subflags2d);
    if ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) {
        ushort sh = *(reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset) + ulong(sidx) * 2UL));
        return as_type<uint>(msl_f16_to_f32_finite(sh));
    }
    return *(reinterpret_cast<device const uint*>(blob + ulong(gp.scales_offset) + ulong(sidx) * 4UL));
}

/* Wave B2: Single-source FWHT power-of-two normalization factor shared by msl_qw4_fwht_pow2_tg & k_qw4_gemv_prep_tiles. */
inline float msl_qw4_fwht_inv_sqrt(uint n) {
    return scar_core_fwht_inv_sqrt_f32(n);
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

/* Wave M2 DRY: Single-source RMSNorm 2^E weighted output epilogue shared by 1-read rx[8] & streaming paths. */
inline float msl_qw4_rms_apply_weight(
    float sv,
    float inv_rms_s,
    device const float* w_opt,
    bool has_w,
    bool add_one_w,
    uint c
) {
    float v = sv * inv_rms_s;
    if (has_w) {
        float ws = msl_sanitize_f32(w_opt[c]);
        v *= add_one_w ? msl_sanitize_f32(1.0f + ws) : ws;
    }
    return msl_sanitize_f32(v);
}

/* Wave M4 DRY: Single-source 2^E RMSNorm rx[8] register-resident finish epilogue (0 DRAM re-reads,
 * zero ad-hoc eps via scar_core_sat_inv_rms_2e_f32, explicit +0.0f zero-norm store, Law-3 uniform barrier).
 * Shared by msl_qw4_rms_norm_2e_generic<true>, HC4_CONTRACT_RMS_2E (mode 14) & RES_ADD_HC_RMS_2E (mode 15). */
template <typename OutPtr>
inline void msl_qw4_rms_norm_2e_rx8_finish(
    thread float rx[8],
    uint local_amax_u,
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
    if (dim == 0u) return;
    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
    if (amax_u == 0u) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint c = tid + k * tg_size;
            if (c < dim) out_y[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        return;
    }
    int e_max = 0;
    (void)msl_frexp_ieee_bits(amax_u, e_max);
    float lsum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint c = tid + k * tg_size;
        if (c < dim) {
            float sv = msl_ldexp_2e_ftz_safe(rx[k], -e_max);
            rx[k] = sv;
            lsum += sv * sv;
        }
    }
    float sum2 = msl_tg_reduce_sum(lsum, s_red, tid, tg_size);
    float inv_rms_s = scar_core_sat_inv_rms_2e_f32(sum2 / float(dim), e_max);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint c = tid + k * tg_size;
        if (c < dim) {
            out_y[c] = msl_qw4_rms_apply_weight(rx[k], inv_rms_s, w_opt, has_w, add_one_w, c);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
    /* Wave M2/M4: Statically-unrolled 1-read GPR cache for device RMSNorm when dim <= 8 * tg_size
     * (covers dim <= 2048 at tg_size = 256, 0 DRAM re-reads in Pass 2/3, 0 extra GPRs when !IsDevice). */
    if (IsDevice && dim <= 8u * tg_size) {
        float rx[8];
        uint local_amax_u = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint c = tid + k * tg_size;
            float xv = (c < dim) ? msl_sanitize_f32(x_in[c]) : 0.0f;
            rx[k] = xv;
            uint ax_u = as_type<uint>(xv) & 0x7FFFFFFFu;
            if (ax_u > local_amax_u) local_amax_u = ax_u;
        }
        msl_qw4_rms_norm_2e_rx8_finish(
            rx, local_amax_u, w_opt, has_w, add_one_w, dim,
            out_y, s_red, s_ured, tid, tg_size);
        return;
    }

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
    float inv_rms_s = scar_core_sat_inv_rms_2e_f32(sum2 / float(dim), e_max);
    for (uint c = tid; c < dim; c += tg_size) {
        float sv = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(x_in[c]), -e_max);
        out_y[c] = msl_qw4_rms_apply_weight(sv, inv_rms_s, w_opt, has_w, add_one_w, c);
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
        inv_nrm = scar_core_sat_inv_rms_2e_f32(sum_sq, e_max);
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
    return SatL2 ? 1u : scar_core_knorm_pack_u32(nrm_s, e_max);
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

/* Wave 2J-1a / S1-R8 DRY: 32-lane SIMDgroup 2^E unit-norm (0 TG barriers inside, zero Pass-1 store, zero dst readback!). */
template <typename SrcPtr, typename DstPtr>
inline void msl_qw4_simd32_unit_row_2e(SrcPtr src, DstPtr dst, uint dim, uint lane) {
    uint local_amax_u = 0u;
    for (uint c = lane; c < dim; c += 32u) {
        float sv = msl_sanitize_f32(src[c]);
        uint ax_u = as_type<uint>(sv) & 0x7FFFFFFFu;
        if (ax_u > local_amax_u) local_amax_u = ax_u;
    }
    uint amax_u = simd_max(local_amax_u);
    if (amax_u == 0u) {
        for (uint c = lane; c < dim; c += 32u) dst[c] = 0.0f;
        return;
    }
    int e_max = 0;
    (void)msl_frexp_ieee_bits(amax_u, e_max);
    float2 sg = float2(0.0f, 0.0f);
    for (uint c = lane; c < dim; c += 32u) {
        float xs = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(src[c]), -e_max);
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
        dst[c] = msl_sanitize_f32(msl_ldexp_2e_ftz_safe(msl_sanitize_f32(src[c]), -e_max) * inv_n);
    }
}

template <typename VecPtr>
inline void msl_qw4_simd32_unit_row_2e(VecPtr vec, uint dim, uint lane) {
    msl_qw4_simd32_unit_row_2e(vec, vec, dim, lane);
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
            s0 += kc * scar_core_walsh_sign0_f32(c);
            if (kb > 2u)  s1 += kc * scar_core_walsh_sign1_f32(c);
            if (kb > 4u)  s2 += kc * scar_core_walsh_sign2_f32(c);
            if (kb > 8u)  s3 += kc * scar_core_walsh_sign3_f32(c);
            if (kb > 16u) s4 += kc * scar_core_walsh_sign4_f32(c);
            if (kb > 32u) s5 += kc * scar_core_walsh_sign5_f32(c);
            if (kb > 64u) s6 += kc * scar_core_walsh_sign6_f32(c);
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
    return (qv != 0) ? (float(qv) * msl_f16_to_f32_finite(sc_h)) : 0.0f;
}

inline void msl_qw4_scar_add_term_2e(
    float         bv,
    float         zd,
    int           ze,
    thread float& acc_m,
    thread int&   acc_e
) {
    if (bv == 0.0f || zd == 0.0f || ze <= SCAR_QW4_EMPTY_EXP_FLOOR) return;
    scar_core_fma_2e_bits_exp(
        as_type<uint>(msl_sanitize_f32(bv)),
        as_type<uint>(msl_sanitize_f32(zd)),
        ze, &acc_m, &acc_e);
}

/* Wave 2J-4 / U2C-1 / M1 DRY: Single-source 2 KiB 0.0-ULP on-chip SRAM lattice LUT union shared by
 * k_qw4_block_gemv, k_qw4_block_gemv_jrace4, k_qw4_block_gemm, and k_qw4_block_gemm_i4_sgm. */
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

/* Single-source pure algebraic Construction-A E8H octad unpack from 16-bit orbit pack + RM(1,3) sign nibble
 * (shared by msl_qw4_e8h_sram_octad_f32 & msl_qw4_e8h_octad_dot_f32; caller verifies pk != 0xFFFFu). */
inline void msl_qw4_e8h_pack_octad_f32(
    uint           pk,
    uint           h4,
    thread float4& out_lv0,
    thread float4& out_lv1
) {
    uint hm = scar_core_e8h_hamming84_mask(h4);
    uint4 d0 = (uint4(pk) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    uint4 d1 = (uint4(pk) >> uint4(8u, 10u, 12u, 14u)) & 3u;
    uint4 h0 = (uint4(hm) >> uint4(0u, 1u, 2u, 3u)) & 1u;
    uint4 h1 = (uint4(hm) >> uint4(4u, 5u, 6u, 7u)) & 1u;
    out_lv0 = as_type<float4>(as_type<uint4>(float4(d0) + 0.5f) | (((d0 ^ h0) & 1u) << 31u));
    out_lv1 = as_type<float4>(as_type<uint4>(float4(d1) + 0.5f) | (((d1 ^ h1) & 1u) << 31u));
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
    float4 a, b;
    msl_qw4_e8h_pack_octad_f32(pk, h4, a, b);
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
    if (oi == 0u || oi >= SCAR_E8H10_LUT_LEN) return acc;
    uint pk = uint(s_lut.e8h_u16[oi]);
    if (pk == 0xFFFFu) return acc;
    float4 a, b;
    msl_qw4_e8h_pack_octad_f32(pk, h4, a, b);
    return msl_fma_dot4(b, x1, msl_fma_dot4(a, x0, acc));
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
                    float prod = msl_sanitize_f32(tb_v * (float(aq) * msl_f16_to_f32_finite(a_sc_h)));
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
                float sv = msl_f16_to_f32_finite(vh);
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
            ? scar_core_unscale_bilateral_2e_f32(
                eq_m, uint(rm_h), uint(cm_h), long(re2) + long(eq_e) + long(ce2))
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
    float v = msl_f16_to_f32_finite(raw_f16[ulong(row) * ulong(D) + ulong(c)]);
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
        if (is_sub.x) v.x = msl_f16_to_f32_finite(bits.x);
        if (is_sub.y) v.y = msl_f16_to_f32_finite(bits.y);
        if (is_sub.z) v.z = msl_f16_to_f32_finite(bits.z);
        if (is_sub.w) v.w = msl_f16_to_f32_finite(bits.w);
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

/* Signed 4-bit INT4_BLK64 16-element dot product (word-streamed 4-GPR unpack + 4-wide vector FMA;
 * bit-exact identical to k_qw4_block_gemm INT4_BLK64 loop for Gate 27m-2!). */
inline float msl_qw4_int4_dot16_u2(uint2 w2, float4 x0, float4 x1, float4 x2, float4 x3) {
    int w0 = int(w2.x);
    float4 p = float4(extract_bits(w0,  0, 4), extract_bits(w0,  4, 4),
                      extract_bits(w0,  8, 4), extract_bits(w0, 12, 4)) * x0;
    p = fma(float4(extract_bits(w0, 16, 4), extract_bits(w0, 20, 4),
                   extract_bits(w0, 24, 4), extract_bits(w0, 28, 4)), x1, p);
    int w1 = int(w2.y);
    p = fma(float4(extract_bits(w1,  0, 4), extract_bits(w1,  4, 4),
                   extract_bits(w1,  8, 4), extract_bits(w1, 12, 4)), x2, p);
    p = fma(float4(extract_bits(w1, 16, 4), extract_bits(w1, 20, 4),
                   extract_bits(w1, 24, 4), extract_bits(w1, 28, 4)), x3, p);
    return (p.x + p.y) + (p.z + p.w);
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
                    sum = msl_ldexp_2e_ftz_safe(sm * am, scar_core_sat_i64_to_i32(long(row_max_e) + long(se) + long(ae)));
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

/* Wave B2/B3/D2: Scalar predicate uses canonical scar_core_f32_is_fast_normal (scar_math_2e_core.inc);
 * vector float4 fast-normal predicate shared by dot_2e, raw_f16 & SCache W_fast kernels. */
inline bool msl_qw4_f32x4_is_fast_normal(float4 xv4) {
    uint4 ax = as_type<uint4>(xv4) & uint4(0x7FFFFFFFu);
    bool4 bad = (ax != uint4(0u)) &&
                ((ax < uint4(SCAR_FAST_NORM_ABS_LO_BITS)) ||
                 (ax > uint4(SCAR_FAST_NORM_ABS_HI_BITS)));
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
        uint bu = as_type<uint>(msl_f16_to_f32_finite(b_u16[c]));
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
            uint bu = as_type<uint>(msl_f16_to_f32_finite(b_u16[c]));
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
 * Law-7 AGX-FTZ-immune via msl_f16_to_f32_finite; Law-8 16B/8B alignment guarded on float4/ushort4 fast path. */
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

/* Indirect slot + multi-pool resolver shared by standalone Block-GEMV (mode=0) & MoE (mode=1/2/3/5),
 * using zero-copy references for standalone_gp & moe_slots[eidx] so LLVM SROA dead-eliminates unused fields. */
inline device const uchar* msl_qw4_resolve_gemv_slot(
    constant ScarGpuBlockGemvParams&   standalone_gp,
    device const uchar*                blob_base0,
    device const uchar*                blob_base1,
    device const uchar*                blob_base2,
    device const uchar*                blob_base3,
    device const ScarGpuMoeExpertSlot* moe_slots,
    device const uint*                 topk_ids,
    uint                               ep_mode, /* 0=standalone, 1/5=moe_gate_up, 2=moe_down, 3/else=direct_slot(ep_aux0) */
    uint                               ep_aux0,
    uint                               slot_y,
    thread ScarGpuBlockGemvParams&     out_gp
) {
    if (ep_mode == 0u) {
        out_gp = standalone_gp;
        return blob_base0;
    }
    uint eidx = (ep_mode == 1u || ep_mode == 5u) ? (topk_ids[slot_y] * 2u + 0u)
              : ((ep_mode == 2u)                 ? (topk_ids[slot_y] * 2u + 1u)
                                                 : scar_core_qw4_prep_aux0_slot(ep_aux0));
    device const ScarGpuMoeExpertSlot& sl = moe_slots[eidx];
    out_gp = sl.gemv;
    uint pidx = sl.pool_idx & 3u;
    device const uchar* base = (pidx == 1u) ? blob_base1
                             : ((pidx == 2u) ? blob_base2
                             : ((pidx == 3u) ? blob_base3 : blob_base0));
    return base + ulong(sl.blob_rel_offset);
}

/* Wave M4 DRY: Single-source pre-loaded-value 2^E column prescaler shared by msl_qw4_prep_tile_elem_2e
 * & k_qw4_hc_raw_act_prep_fused (exact Sterbenz-Dekker 2^E equilibration). */
inline void msl_qw4_prep_tile_elem_val_2e(
    device const uchar* blob,
    ulong cm_off,
    ulong ce_off,
    uint c,
    float xv,
    thread float& out_xm,
    thread int&   out_xe,
    thread int&   io_local_te
) {
    float cm_q = msl_f16_to_f32_finite(msl_qw4_ld_u16(blob, cm_off + ulong(c) * 2UL));
    int   ce2  = int(msl_qw4_ld_i16(blob, ce_off + ulong(c) * 2UL));
    uint  xv_u = as_type<uint>(xv);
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

/* Single-source per-column 2^E prescaling helper shared by k_qw4_gemv_prep_tiles & k_qw4_gemv_prep_tiles_blk64.
 * When fuse_c1_gate is true, computes C^1 gated product c1_x_logistic(xr[c]) * xr[cols + c] on the fly (0-ULP exact). */
inline void msl_qw4_prep_tile_elem_2e(
    device const uchar* blob,
    ulong cm_off,
    ulong ce_off,
    device const float* xr,
    uint c,
    uint cols,
    thread float& out_xm,
    thread int&   out_xe,
    thread int&   io_local_te,
    bool fuse_c1_gate = false
) {
    out_xm = 0.0f;
    out_xe = SCAR_QW4_EMPTY_EXP_SENTINEL;
    if (c < cols) {
        float xv = msl_sanitize_f32(xr[ulong(c)]);
        if (fuse_c1_gate) {
            float uv = msl_sanitize_f32(xr[ulong(cols) + ulong(c)]);
            xv = msl_sanitize_f32(scar_core_c1_x_logistic_f32(xv) * uv);
        }
        msl_qw4_prep_tile_elem_val_2e(blob, cm_off, ce_off, c, xv, out_xm, out_xe, io_local_te);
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
    uint direct_eidx = ch.slot_idx * 2u + ((ep.mode == 2u) ? 1u : 0u);
    return msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, assign_dst, 3u, direct_eidx, 0u, out_gp);
}

/* Stage 2F-2: Single-source exact 2^E COL_SPIKE_FP16 term accumulator shared by k_qw4_block_gemm & k_qw4_block_gemm_i4_sgm. */
inline void msl_qw4_col_spike_term_2e(
    float               v_finite,
    device const float* x_col_m,
    device const int*   x_col_e,
    ulong               s_t,
    uint                cid,
    thread float&       acc_m,
    thread int&         acc_e
) {
    float xm = x_col_m[s_t + ulong(cid)];
    int   xe = x_col_e[s_t + ulong(cid)];
    if (v_finite == 0.0f || xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) return;
    scar_core_fma_2e_bits_exp(
        as_type<uint>(msl_sanitize_f32(v_finite)),
        as_type<uint>(msl_sanitize_f32(xm)),
        xe, &acc_m, &acc_e);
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
        uint wu = as_type<uint>(msl_f16_to_f32_finite(w_row[c]));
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

/* Wave 2I-1/2I-2 DRY: Scalar Law-7 FP16/sub-half helpers (hoisted above SCAR_MSL_ENABLE_SGM so non-SGM AOT builds cleanly). */
inline half msl_qw4_f16_bits_to_half_finite(ushort sh) {
    ushort mag = sh & ushort(0x7FFFu);
    return (mag == ushort(0u) || mag >= ushort(0x7C00u)) ? half(0.0h) : as_type<half>(sh);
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

/* Wave B1 / M3: Exact slow-path 2^E block accumulation helper (FTZ-immune & int32-overflow-safe via scar_core_fma_2e_bits_exp). */
inline void msl_qw4_block_accum_2e(
    float p,
    uint  bs_u,
    int   te,
    thread float& lane_m,
    thread int&   lane_e
) {
    scar_core_fma_2e_bits_exp(as_type<uint>(msl_sanitize_f32(p)), bs_u, te, &lane_m, &lane_e);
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
                msl_add_scaled_2e_f32(lane_m, lane_e, fm, scar_core_sat_add_i32(t_max_e, fe), lane_m, lane_e);
            }
        }
    }
}

/* Single-source Law-7 FTZ/overflow-immune hybrid normal-range fast-path / exact 2^E fallback accumulator for
 * ternary/INT4_SCAR & COL_SPIKE_FP16 terms in k_qw4_block_gemv.
 * Proof: 64-bit de = long(t_max_e) - long(e_term) in [0, 64] & |v_term * z_m| in [2^-24, 2^80]
 *   => |term| in [2^-88, 2^80], ULP >= 2^-111 > 2^-126 (AGX FTZ-free & overflow-free);
 *   all outliers (e_term > t_max_e, subnormal FP16, FLT_MAX, etc.) delegate untouched (vu, zu) to scar_core_fma_2e_bits_exp! */
inline void msl_qw4_extra_accum_hybrid(
    float         v_term,
    float         z_m,
    int           e_term,
    bool          fast_ok,
    int           t_max_e,
    thread float& fast_acc,
    thread float& lane_m,
    thread int&   lane_e
) {
    uint vu = as_type<uint>(v_term);
    uint zu = as_type<uint>(z_m);
    if (!msl_qw4_bits_is_nonzero_finite(vu) || !msl_qw4_bits_is_nonzero_finite(zu)) return;
    long de = long(t_max_e) - long(e_term);
    if (fast_ok && e_term > SCAR_QW4_EMPTY_EXP_FLOOR &&
        de >= 0L && de <= long(SCAR_QW4_FAST_TILE_E_SPAN)) {
        float p = v_term * z_m;
        uint p_abs_u = as_type<uint>(p) & 0x7FFFFFFFu;
        if (p_abs_u >= SCAR_QW4_FAST_PDOT_MIN_BITS && p_abs_u <= SCAR_QW4_FAST_PDOT_MAX_BITS) {
            fast_acc += p * msl_pow2_exact_f32(-int(de));
            return;
        }
    }
    scar_core_fma_2e_bits_exp(vu, zu, e_term, &lane_m, &lane_e);
}

/* Wave B1: Single-source row/token finalizer shared by k_qw4_block_gemv, k_qw4_block_gemm & SGM Step C. */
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
        long de = long(lane_e) - long(row_max_e);
        float row_val = (lane_m != 0.0f && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR && de >= -60L)
            ? msl_ldexp_2e_ftz_safe(lane_m, int(de)) : 0.0f;
        row_sum = simd_sum(msl_sanitize_f32(row_val));
    }
    if (lane == 0u && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR && row_sum != 0.0f) {
        return msl_unscale_row_2e_f32(row_sum, rm_h, re2, row_max_e);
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
            fast_acc = msl_fma_dot4(w4, xv4, fast_acc);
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
                msl_add_scaled_2e_f32(row_m, row_e, cm, scar_core_sat_add_i32(e_chunk, ce), row_m, row_e);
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
    float d = msl_fma_dot4(float4(s_lut.e8_2x[loff + 1u]), x1,
                           msl_fma_dot4(float4(s_lut.e8_2x[loff + 0u]), x0, 0.0f));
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
        msl_qw4_col_spike_term_2e(msl_f16_to_f32_finite(vh), x_col_m, x_col_e, s_t, cid, acc_m, acc_e);
    }
}

/* Wave M1/M3/M4 DRY: Single-source zero-TG indirect Law-7 repair reset & arm helpers shared by
 * k_qw4_gemv_prep_tiles{,_blk64}, k_qw4_hc_raw_act_prep_fused and the 6 zero-cold-bloat fast B=1 GEMV PSOs
 * (i4/i4_scar/i4_scar_b4/i4_wide/e8h/jrace4). */
inline void msl_qw4_repair_ind_reset(
    device atomic_uint* repair_ind,
    uint2               tg_pos,
    uint                tid
) {
    if (tg_pos.x == 0u && tg_pos.y == 0u && tid == 0u) {
        atomic_store_explicit(repair_ind + 0u, 0u, memory_order_relaxed);
        atomic_store_explicit(repair_ind + 1u, 0u, memory_order_relaxed);
        atomic_store_explicit(repair_ind + 2u, 0u, memory_order_relaxed);
    }
}

inline void msl_qw4_repair_ind_arm(
    device atomic_uint* repair_ind,
    uint                rows,
    uint                gy
) {
    uint rep_gy = max(gy, 1u);
    uint rep_gx = scar_core_qw4_row_tgs_u32(rows, scar_core_qw4_block_gemv_rows_per_tg(rows, rep_gy));
    atomic_fetch_max_explicit(repair_ind + 0u, max(rep_gx, 1u), memory_order_relaxed);
    atomic_fetch_max_explicit(repair_ind + 1u, rep_gy, memory_order_relaxed);
    atomic_store_explicit(repair_ind + 2u, 1u, memory_order_relaxed);
}

/* Wave U2 DRY: Zero-TG indirect Law-7 repair armer sized for k_qw4_block_gemm (SCAR_QW4_GEMM_ROWS_PER_TG = 4u). */
inline void msl_qw4_repair_ind_arm_gemm(
    device atomic_uint* repair_ind,
    uint                rows,
    uint                gy
) {
    uint rep_gy = max(gy, 1u);
    uint rep_gx = scar_core_qw4_row_tgs_u32(rows, SCAR_QW4_GEMM_ROWS_PER_TG);
    atomic_fetch_max_explicit(repair_ind + 0u, max(rep_gx, 1u), memory_order_relaxed);
    atomic_fetch_max_explicit(repair_ind + 1u, rep_gy, memory_order_relaxed);
    atomic_store_explicit(repair_ind + 2u, 1u, memory_order_relaxed);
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
    device atomic_uint*                repair_ind    [[buffer(17)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    msl_qw4_repair_ind_reset(repair_ind, tg_pos, tid);
    uint tg_size = tg_size2.x;
    uint slot_y = tg_pos.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemv_slot(
        standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
        moe_slots, topk_ids, ep.mode, ep.aux0, slot_y, gp);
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
    bool fuse_c1 = (scar_core_qw4_prep_aux0_c1_gate_mul(ep.aux0) != 0);
    float r_xm[4];
    int   r_xe[4];

    int local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
    uint ridx = 0u;
    for (uint i = tid; i < tile_w; i += tg_size) {
        uint c = c0 + i;
        float xm = 0.0f;
        int   xe = SCAR_QW4_EMPTY_EXP_SENTINEL;
        msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c, gp.cols, xm, xe, local_te, fuse_c1);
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
    device atomic_uint*                repair_ind    [[buffer(17)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    msl_qw4_repair_ind_reset(repair_ind, tg_pos, tid);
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
        moe_slots, topk_ids, ep.mode, ep.aux0, slot_y, gp);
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

    bool fuse_c1 = (scar_core_qw4_prep_aux0_c1_gate_mul(ep.aux0) != 0);
    float xm0 = 0.0f, xm1 = 0.0f;
    int   xe0 = SCAR_QW4_EMPTY_EXP_SENTINEL, xe1 = SCAR_QW4_EMPTY_EXP_SENTINEL;
    int   local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
    msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c_a, gp.cols, xm0, xe0, local_te, fuse_c1);
    msl_qw4_prep_tile_elem_2e(blob, cm_off, ce_off, xr, c_b, gp.cols, xm1, xe1, local_te, fuse_c1);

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

/* Wave M4 DRY: Single-source exact 2^E per-rank TA scar projection loop (both 2-bit ternary & INT4_SCAR)
 * shared by k_qw4_gemv_prep_scar (device x_col_m/e) & k_qw4_hc_raw_act_prep_fused (threadgroup s_xm/s_xe). */
template <typename PtrM, typename PtrE>
inline void msl_qw4_prep_scar_rank_dot_2e(
    device const uchar* blob,
    thread const ScarGpuBlockGemvParams& gp,
    PtrM xm_base,
    PtrE xe_base,
    uint k,
    uint lane_tid,
    uint stride,
    thread float& out_lane_m,
    thread int&   out_lane_e
) {
    bool use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u);
    float lane_m = 0.0f;
    int   lane_e = 0;

    if (!use_i4_scar) {
        uint ta_stride = scar_core_ternary_row_bytes(gp.cols);
        ulong ta_row = ulong(gp.ta_offset) + ulong(k) * ulong(ta_stride);
        for (uint c = lane_tid; c < gp.cols; c += stride) {
            float xm = xm_base[c];
            int   xe = xe_base[c];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            float tv = scar_core_unpack_ternary_elem(blob[ta_row + ulong(c >> 2)], c & 3u);
            if (tv != 0.0f) {
                msl_add_scaled_2e_f32(lane_m, lane_e, tv * xm, xe, lane_m, lane_e);
            }
        }
    } else {
        ulong ta_sc_off = scar_core_int4_blk64_scales_off(gp.scar_rank, gp.cols);
        for (uint c = lane_tid; c < gp.cols; c += stride) {
            float xm = xm_base[c];
            int   xe = xe_base[c];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            uint cb = c >> 6;
            uint sub = c & 63u;
            ulong blk_id = ulong(k) * ulong(gp.blocks_per_row) + ulong(cb);
            ushort sc_h = msl_qw4_ld_u16(blob, ulong(gp.ta_offset) + ta_sc_off + blk_id * 2UL);
            if (sc_h == 0u) continue;
            uchar pk = blob[ulong(gp.ta_offset) + blk_id * 32UL + ulong(sub >> 1)];
            int qv = scar_core_int4_unpack_nibble_i32((sub & 1u) != 0u ? uint(pk >> 4) : uint(pk & 0x0Fu));
            if (qv != 0) {
                float sc = msl_f16_to_f32_finite(sc_h);
                int pe = 0;
                float pm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(float(qv) * sc * xm)), pe);
                if (pm != 0.0f) {
                    msl_add_scaled_2e_f32(lane_m, lane_e, pm, scar_core_sat_add_i32(xe, pe), lane_m, lane_e);
                }
            }
        }
    }
    out_lane_m = lane_m;
    out_lane_e = lane_e;
}

/* Wave M4 DRY: Single-source gamma-hoisted [0.5, 1.0) scar z_out/e_out normalizer. */
inline void msl_qw4_prep_scar_finalize_z_2e(
    float dot,
    int   rk_e,
    uint  gk_u,
    thread float& out_z,
    thread int&   out_e
) {
    out_z = 0.0f;
    out_e = 0;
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
            out_z = prod;
            out_e = scar_core_sat_i64_to_i32(long(rk_e) + long(de) + long(ge) + long(pe));
        }
    }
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
        moe_slots, topk_ids, ep.mode, ep.aux0, slot_y, gp);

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
    float lane_m = 0.0f;
    int   lane_e = 0;
    msl_qw4_prep_scar_rank_dot_2e(blob, gp, x_col_m + s_off, x_col_e + s_off, k, tid, tg_size, lane_m, lane_e);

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
    float lval = (lane_m != 0.0f && rk_e > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(lane_m, scar_core_sat_i64_to_i32(long(lane_e) - long(rk_e))) : 0.0f;
    float dot = msl_tg_reduce_sum(lval, s_red, tid, tg_size);
    if (tid == 0u) {
        ulong z_idx = ulong(slot_y) * 64UL + ulong(k);
        float z_out = 0.0f;
        int   e_out = 0;
        msl_qw4_prep_scar_finalize_z_2e(dot, rk_e, gk_u, z_out, e_out);
        out_z_scar[z_idx] = z_out;
        out_z_e[z_idx]    = e_out;
    }
}

/* Kernel QW4-2b2 (Wave M4): 1-TG Fused RAW_ACT + prep_tiles_blk64 + prep_scar for B=1 standalone HC_UP
 * (INT4_BLK64 non-FWHT_WIDE, cols <= 256, 4 SGs x 32 = 128 threads, 2 KiB SRAM, 1 TG barrier; replaces 3 dispatches + 2 GPU barriers!). */
kernel void k_qw4_hc_raw_act_prep_fused(
    constant ScarGpuBlockGemvParams& gp         [[buffer(0)]],
    device const uchar*              blob       [[buffer(1)]],
    device const float*              x_in       [[buffer(4)]],
    device float*                    out_x_col_m [[buffer(6)]],
    device int*                      out_x_col_e [[buffer(7)]],
    device float*                    out_x_rot   [[buffer(8)]],
    device int*                      out_tile_e  [[buffer(9)]],
    constant ScarGpuQw4ElemParams&   ep          [[buffer(10)]], /* aux0=use_alpha, aux1=act_mode, alpha=scale */
    device float*                    out_z_scar  [[buffer(11)]],
    device int*                      out_z_e     [[buffer(12)]],
    device atomic_uint*              repair_ind  [[buffer(17)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint  simd_w   [[threads_per_simdgroup]]
) {
    msl_qw4_repair_ind_reset(repair_ind, tg_pos, tid);
    uint tg_size = tg_size2.x;
    uint n_sg    = tg_size >> 5;
    uint sg_id   = tid >> 5;
    uint lane    = tid & 31u;
    uint n_tiles    = gp.blocks_per_row;
    if (scar_core_qw4_can_fuse_hc_raw_act_prep(gp.cols, n_tiles, gp.codec_mode, gp.subflags2d) == 0 ||
        n_sg == 0u || (tg_size & 31u) != 0u || simd_w != 32u) {
        return;
    }

    threadgroup float s_xm[SCAR_QW4_HC_FUSED_PREP_MAX_COLS]; /* 1024 B */
    threadgroup int   s_xe[SCAR_QW4_HC_FUSED_PREP_MAX_COLS]; /* 1024 B (total = 2 KiB SRAM) */

    ulong cm_off = ulong(gp.deq_offset) + ulong(gp.rows) * 4UL;
    ulong ce_off = cm_off + ulong(gp.cols) * 2UL;
    bool write_col = (gp.scar_rank > 0u || gp.num_col_spikes > 0u);

    /* Phase 1: 1 SIMDgroup per 64-col tile (fused RAW_ACT + 2^E col equilibration + out_x_rot + out_tile_e) */
    for (uint tile_idx = sg_id; tile_idx < n_tiles; tile_idx += n_sg) {
        uint c0  = tile_idx * 64u;
        uint c_a = c0 + lane;
        uint c_b = c0 + lane + 32u;

        float xm0 = 0.0f, xm1 = 0.0f;
        int   xe0 = SCAR_QW4_EMPTY_EXP_SENTINEL, xe1 = SCAR_QW4_EMPTY_EXP_SENTINEL;
        int   local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
        if (c_a < gp.cols) {
            float xv0 = msl_qw4_raw_f16_epilogue(msl_sanitize_f32(x_in[c_a]), 0, ep.aux0, ep.alpha, ep.aux1);
            msl_qw4_prep_tile_elem_val_2e(blob, cm_off, ce_off, c_a, xv0, xm0, xe0, local_te);
        }
        if (c_b < gp.cols) {
            float xv1 = msl_qw4_raw_f16_epilogue(msl_sanitize_f32(x_in[c_b]), 0, ep.aux0, ep.alpha, ep.aux1);
            msl_qw4_prep_tile_elem_val_2e(blob, cm_off, ce_off, c_b, xv1, xm1, xe1, local_te);
        }
        s_xm[c_a] = xm0;
        s_xe[c_a] = xe0;
        s_xm[c_b] = xm1;
        s_xe[c_b] = xe1;
        if (write_col) {
            out_x_col_m[c_a] = xm0;
            out_x_col_e[c_a] = xe0;
            out_x_col_m[c_b] = xm1;
            out_x_col_e[c_b] = xe1;
        }
        int m = simd_max(local_te);
        if (lane == 0u) out_tile_e[tile_idx] = m;
        int te = (m == SCAR_QW4_EMPTY_EXP_SENTINEL) ? 0 : m;
        out_x_rot[c_a] = (xm0 != 0.0f && xe0 > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm0, xe0 - te) : 0.0f;
        out_x_rot[c_b] = (xm1 != 0.0f && xe1 > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(xm1, xe1 - te) : 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Phase 2: 1 SIMDgroup per scar rank over SRAM s_xm/s_xe (0 barriers, supports r = 0..64, ternary & INT4_SCAR) */
    ScarGpuBlockGemvParams gp_val = gp;
    for (uint k = sg_id; k < gp_val.scar_rank; k += n_sg) {
        uint gk_u = msl_qw4_ld_u32(blob, ulong(gp_val.gamma_offset) + ulong(k) * 4UL);
        if (!msl_qw4_bits_is_nonzero_finite(gk_u)) {
            if (lane == 0u) {
                out_z_scar[k] = 0.0f;
                out_z_e[k]    = 0;
            }
            continue;
        }
        float lane_m = 0.0f;
        int   lane_e = 0;
        msl_qw4_prep_scar_rank_dot_2e(blob, gp_val, s_xm, s_xe, k, lane, 32u, lane_m, lane_e);
        int l_key = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
        int rk_e  = simd_max(l_key);
        float lval = (lane_m != 0.0f && rk_e > SCAR_QW4_EMPTY_EXP_FLOOR) ? msl_ldexp_2e_ftz_safe(lane_m, scar_core_sat_i64_to_i32(long(lane_e) - long(rk_e))) : 0.0f;
        float dot  = simd_sum(lval);
        if (lane == 0u) {
            float z_out = 0.0f;
            int   e_out = 0;
            msl_qw4_prep_scar_finalize_z_2e(dot, rk_e, gk_u, z_out, e_out);
            out_z_scar[k] = z_out;
            out_z_e[k]    = e_out;
        }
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
        moe_slots, topk_ids, ep.mode, ep.aux0, slot_y, gp);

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
                s_tb_sc[tid] = (sc_h != 0u) ? msl_f16_to_f32_finite(sc_h) : 0.0f;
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
                                msl_qw4_extra_accum_hybrid(tb_v, zd, ze, fast_ok, t_max_e, fast_acc[sub], lane_m[sub], lane_e[sub]);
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
                            : msl_f16_to_f32_finite(msl_qw4_ld_u16(blob, ulong(gp.tb_offset) + tb_sc_off + blk_id * 2UL));
                        if (sc_f == 0.0f) continue;
                        float zd = (k < sr_cache) ? s_z_scar[k] : z_scar[ulong(slot_y) * 64UL + ulong(k)];
                        if (zd == 0.0f) continue;
                        int ze = (k < sr_cache) ? s_z_e[k] : z_e_buf[ulong(slot_y) * 64UL + ulong(k)];
                        uchar pk0 = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong((r0 & 63u) >> 1)];
                        uint nib0 = ((r0 & 1u) != 0u) ? uint(pk0 >> 4) : uint(pk0 & 0x0Fu);
                        int qv0 = scar_core_int4_unpack_nibble_i32(nib0);
                        if (qv0 != 0) {
                            msl_qw4_extra_accum_hybrid(float(qv0) * sc_f, zd, ze, fast_ok, t_max_e, fast_acc[0], lane_m[0], lane_e[0]);
                        }
                        if (has_r1) {
                            int qv1 = scar_core_int4_unpack_nibble_i32(uint(pk0 >> 4));
                            if (qv1 != 0) {
                                msl_qw4_extra_accum_hybrid(float(qv1) * sc_f, zd, ze, fast_ok, t_max_e, fast_acc[1], lane_m[1], lane_e[1]);
                            }
                        }
                        if (has_r2) {
                            uchar pk2 = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong(((r0 + 2u) & 63u) >> 1)];
                            int qv2 = scar_core_int4_unpack_nibble_i32(uint(pk2 & 0x0Fu));
                            if (qv2 != 0) {
                                msl_qw4_extra_accum_hybrid(float(qv2) * sc_f, zd, ze, fast_ok, t_max_e, fast_acc[2], lane_m[2], lane_e[2]);
                            }
                            if (has_r3) {
                                int qv3 = scar_core_int4_unpack_nibble_i32(uint(pk2 >> 4));
                                if (qv3 != 0) {
                                    msl_qw4_extra_accum_hybrid(float(qv3) * sc_f, zd, ze, fast_ok, t_max_e, fast_acc[3], lane_m[3], lane_e[3]);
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
                                msl_qw4_extra_accum_hybrid(msl_f16_to_f32_finite(vh), xm, xe, fast_ok, t_max_e,
                                                           fast_acc[sub], lane_m[sub], lane_e[sub]);
                            }
                        }
                    }
                }
            }

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    bool f_only = fast_ok && (simd_max((lane_m[sub] != 0.0f) ? 1u : 0u) == 0u);
                    if (!f_only && fast_ok) {
                        msl_qw4_merge_fast_acc_2e(fast_acc[sub], t_max_e, lane, lane_m[sub], lane_e[sub]);
                    }
                    uint   r    = r0 + sub;
                    ushort rm_h = (lane == 0u) ? msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL) : ushort(0u);
                    int    re2  = (lane == 0u) ? int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL)) : 0;
                    float  y_v  = msl_qw4_block_finalize_row_2e(
                        fast_acc[sub], t_max_e, f_only, lane_m[sub], lane_e[sub], rm_h, re2, lane);
                    if (lane == 0u) {
                        yr[r] = y_v;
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

/* Single-source post-product Law-7 FTZ/overflow-free range bounds [2^-101, 2^+97] for zero-TG fast-path GEMV:
 * any non-zero term inside [2^-101, 2^+97] has ULP >= 2^-124 > 2^-126 (100% AGX-FTZ-free even under 24-bit Sterbenz
 * cancellation, and << 2^128 overflow-free; row_sum * rm_f32 >= 2^-125 > 2^-126), while any outlier arms repair_ind! */
constant uint SCAR_MSL_QW4_FAST_TERM_MIN_BITS   = 0x0D000000u; /* 2^-101 */
constant uint SCAR_MSL_QW4_FAST_TERM_MAX_BITS   = 0x70000000u; /* 2^+97  */
constant uint SCAR_MSL_QW4_FAST_CANCEL_MIN_BITS = 0x1E800000u; /* 2^-66  cancellation/FTZ guard floor */

inline void msl_qw4_fast_term_accum_or_repair(
    float         term,
    thread float& fast_acc,
    thread uint&  need_repair
) {
    uint t_abs = as_type<uint>(term) & 0x7FFFFFFFu;
    if (t_abs >= SCAR_MSL_QW4_FAST_TERM_MIN_BITS && t_abs <= SCAR_MSL_QW4_FAST_TERM_MAX_BITS) {
        fast_acc += term;
    } else {
        need_repair = 1u;
    }
}

/* Wave M4: Single-source 0.0-ULP bit-exact uint2 (char4x2) 8 KiB L1D-resident E8H octad dot +
 * pure 32-bit algebraic 3-op RM(1,3) sign XOR via scar_core_e8h_hamming84_mask (0 B constant table, 0 B SRAM). */
inline float msl_qw4_e8h_u2_octad_dot_f32(
    uint2  o_raw,
    uint   h4,
    float4 x0,
    float4 x1
) {
    uint   hm = scar_core_e8h_hamming84_mask(h4);
    uint4  s0 = (uint4(hm) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
    uint4  s1 = (uint4(hm) << uint4(27u, 26u, 25u, 24u)) & uint4(0x80000000u);
    float4 p  = fma(float4(as_type<char4>(o_raw.x)),
                    as_type<float4>(as_type<uint4>(x0) ^ s0),
                    float4(as_type<char4>(o_raw.y)) *
                    as_type<float4>(as_type<uint4>(x1) ^ s1));
    return (p.x + p.y) + (p.z + p.w);
}

/* Wave U2 DRY: Single-source 0.0-ULP bit-exact uint2 (char4x2) 8 KiB L1D-resident E8H octad -> float4x2 unpacker
 * using 3-op RM(1,3) sign XOR (zero half4 round-trip for multi-token small-B grouped MoE!). */
inline void msl_qw4_e8h_u2_unpack_f4(
    uint2          o_raw,
    uint           h4,
    thread float4& f0,
    thread float4& f1
) {
    uint  hm = scar_core_e8h_hamming84_mask(h4);
    uint4 s0 = (uint4(hm) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
    uint4 s1 = (uint4(hm) << uint4(27u, 26u, 25u, 24u)) & uint4(0x80000000u);
    f0 = as_type<float4>(as_type<uint4>(float4(as_type<char4>(o_raw.x))) ^ s0);
    f1 = as_type<float4>(as_type<uint4>(float4(as_type<char4>(o_raw.y))) ^ s1);
}

/* Wave M5-B DRY: Single-source 0.0-ULP bit-exact uint2 (char4x2) 8 KiB L1D-resident E8H octad -> half4x2 unpacker
 * using 3-op RM(1,3) sign XOR + half_sc (= 0.5 * sc, exact exp-1 under bexp >= 3 -> zero subnormal/double-rounding). */
inline void msl_qw4_e8h_u2_unpack_h4(
    uint2         o_raw,
    uint          h4,
    half          half_sc,
    thread half4& w0,
    thread half4& w1
) {
    uint  hm = scar_core_e8h_hamming84_mask(h4);
    uint4 s0 = (uint4(hm) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
    uint4 s1 = (uint4(hm) << uint4(27u, 26u, 25u, 24u)) & uint4(0x80000000u);
    half4 q0 = half4(as_type<char4>(o_raw.x)) * half_sc;
    half4 q1 = half4(as_type<char4>(o_raw.y)) * half_sc;
    w0 = as_type<half4>(as_type<ushort4>(q0) ^ ushort4(s0 >> 16u));
    w1 = as_type<half4>(as_type<ushort4>(q1) ^ ushort4(s1 >> 16u));
}

/* Wave M2/M3 DRY: Single-source normal-range INT4_SCAR TB + COL_SPIKE_FP16 + row-store-or-repair helpers
 * shared by msl_qw4_block_gemv_hw16_impl<2u/3u> (16-lane half-warp) and k_qw4_block_gemv_jrace4.
 * Scalar-field signatures keep the 64B ScarGpuBlockGemvParams dead before the hot loop (zero AGX register spills!). */
inline void msl_qw4_fast_int4_scar_tb_accum(
    device const uchar*     blob,
    uint                    rows,
    uint                    scar_rank,
    uint                    tb_offset,
    device const float*     z_scar,
    device const int*       z_e_buf,
    uint                    slot_y,
    uint                    r0,
    uint                    r_rem,
    int                     t_max_e,
    uint                    h_lane,
    thread float            fast_acc[4],
    thread uint&            seen_nz_mask,
    thread uint&            need_repair
) {
    if (scar_rank == 0u || r_rem == 0u) return;
    ulong tb_bpr    = (ulong(rows) + 63UL) >> 6;
    ulong tb_sc_off = scar_core_int4_blk64_scales_off(scar_rank, rows);
    bool  sc_al2    = (((ulong(blob) + ulong(tb_offset) + tb_sc_off) & 1UL) == 0UL);
    uint  rblk      = r0 >> 6;
    bool  has_r1    = (r_rem > 1u);
    bool  has_r2    = (r_rem > 2u);
    bool  has_r3    = (r_rem > 3u);
    for (uint k = h_lane; k < scar_rank; k += 16u) {
        ulong blk_id  = ulong(k) * tb_bpr + ulong(rblk);
        ulong sc_byte = ulong(tb_offset) + tb_sc_off + blk_id * 2UL;
        ushort sc_h   = sc_al2 ? *(reinterpret_cast<device const ushort*>(blob + sc_byte)) : msl_qw4_ld_u16(blob, sc_byte);
        ushort sc_mag = sc_h & ushort(SCAR_FP16_ABS_MASK);
        if (sc_mag == ushort(0u) || sc_mag >= ushort(SCAR_FP16_EXP_MASK)) continue;
        ulong z_idx = ulong(slot_y) * 64UL + ulong(k);
        float zd    = z_scar[z_idx];
        uint  zu    = as_type<uint>(zd);
        if (!msl_qw4_bits_is_nonzero_finite(zu)) continue;
        int  ze  = z_e_buf[z_idx];
        long d_e = long(ze) - long(t_max_e);
        if (ze <= SCAR_QW4_EMPTY_EXP_FLOOR || d_e < -long(SCAR_QW4_FAST_TILE_E_SPAN) || d_e > 32L) {
            need_repair = 1u;
            continue;
        }
        float sc_f  = msl_f16_to_f32_finite(sc_h);
        float z_scl = msl_pow2_exact_f32(int(d_e));
        uchar pk0   = blob[ulong(tb_offset) + blk_id * 32UL + ulong((r0 & 63u) >> 1)];
        int qv0 = scar_core_int4_unpack_nibble_i32(((r0 & 1u) != 0u) ? uint(pk0 >> 4) : uint(pk0 & 0x0Fu));
        if (qv0 != 0) { seen_nz_mask |= 1u; msl_qw4_fast_term_accum_or_repair(((float(qv0) * sc_f) * zd) * z_scl, fast_acc[0], need_repair); }
        if (has_r1) {
            int qv1 = scar_core_int4_unpack_nibble_i32(uint(pk0 >> 4));
            if (qv1 != 0) { seen_nz_mask |= 2u; msl_qw4_fast_term_accum_or_repair(((float(qv1) * sc_f) * zd) * z_scl, fast_acc[1], need_repair); }
        }
        if (has_r2) {
            uchar pk2 = blob[ulong(tb_offset) + blk_id * 32UL + ulong(((r0 + 2u) & 63u) >> 1)];
            int qv2 = scar_core_int4_unpack_nibble_i32(uint(pk2 & 0x0Fu));
            if (qv2 != 0) { seen_nz_mask |= 4u; msl_qw4_fast_term_accum_or_repair(((float(qv2) * sc_f) * zd) * z_scl, fast_acc[2], need_repair); }
            if (has_r3) {
                int qv3 = scar_core_int4_unpack_nibble_i32(uint(pk2 >> 4));
                if (qv3 != 0) { seen_nz_mask |= 8u; msl_qw4_fast_term_accum_or_repair(((float(qv3) * sc_f) * zd) * z_scl, fast_acc[3], need_repair); }
            }
        }
    }
}

inline void msl_qw4_fast_col_spikes_accum(
    device const uchar*     blob,
    uint                    rows,
    uint                    cols,
    uint                    num_col_spikes,
    uint                    spikes_offset,
    device const float*     x_col_m,
    device const int*       x_col_e,
    ulong                   s_off,
    uint                    r0,
    uint                    r_rem,
    int                     t_max_e,
    uint                    h_lane,
    thread float            fast_acc[4],
    thread uint&            seen_nz_mask,
    thread uint&            need_repair
) {
    if (num_col_spikes == 0u || r_rem == 0u) return;
    ulong sp_off   = ulong(spikes_offset);
    ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(num_col_spikes);
    bool  sp_al4   = (((ulong(blob) + sp_off) & 3UL) == 0UL);
    bool  v_al2    = (((ulong(blob) + vals_off) & 1UL) == 0UL);
    bool  v_al8    = (r_rem == 4u) && (((ulong(blob) + vals_off + ulong(r0) * 2UL) & 7UL) == 0UL) && ((rows & 3u) == 0u);
    for (uint k = h_lane; k < num_col_spikes; k += 16u) {
        ulong cid_byte = sp_off + ulong(k) * 4UL;
        uint cid = sp_al4 ? *(reinterpret_cast<device const uint*>(blob + cid_byte)) : msl_qw4_ld_u32(blob, cid_byte);
        if (cid >= cols) continue;
        float xm = x_col_m[s_off + ulong(cid)];
        uint  xu = as_type<uint>(xm);
        int   xe = x_col_e[s_off + ulong(cid)];
        if (!msl_qw4_bits_is_nonzero_finite(xu) || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
        long d_e = long(xe) - long(t_max_e);
        if (d_e < -long(SCAR_QW4_FAST_TILE_E_SPAN) || d_e > 32L) {
            need_repair = 1u;
            continue;
        }
        float x_scl = msl_pow2_exact_f32(int(d_e));
        ulong col_base = vals_off + ulong(k) * ulong(rows) * 2UL;
        if (v_al8) {
            ushort4 vh4 = *(reinterpret_cast<device const ushort4*>(blob + col_base + ulong(r0) * 2UL));
            ushort  vh_a[4] = { vh4.x, vh4.y, vh4.z, vh4.w };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                ushort vh = vh_a[sub];
                ushort vm = vh & ushort(SCAR_FP16_ABS_MASK);
                if (vm != ushort(0u) && vm < ushort(SCAR_FP16_EXP_MASK)) {
                    seen_nz_mask |= (1u << sub);
                    msl_qw4_fast_term_accum_or_repair((msl_f16_to_f32_finite(vh) * xm) * x_scl, fast_acc[sub], need_repair);
                }
            }
        } else {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    ulong vb = col_base + ulong(r0 + sub) * 2UL;
                    ushort vh = v_al2 ? *(reinterpret_cast<device const ushort*>(blob + vb)) : msl_qw4_ld_u16(blob, vb);
                    ushort vm = vh & ushort(SCAR_FP16_ABS_MASK);
                    if (vm != ushort(0u) && vm < ushort(SCAR_FP16_EXP_MASK)) {
                        seen_nz_mask |= (1u << sub);
                        msl_qw4_fast_term_accum_or_repair((msl_f16_to_f32_finite(vh) * xm) * x_scl, fast_acc[sub], need_repair);
                    }
                }
            }
        }
    }
}

/* Wave M3: Lightweight normal-range epilogue store + mathematically airtight FTZ/cancellation/range guard.
 * Under tile_e span <= 64 and normal FP16 block scales [2^-14, 2^+16), any FTZ-flushed subnormal contribution
 * totals < 2^-94 (< 2^-28 relative = 0.03125 ULP whenever |row_sum| >= 2^-66). Any outlier (|row_sum| < 2^-66
 * w/ had_nz, Inf/NaN, |tot_e| > 100, or output outside normal-range) arms repair_ind for universal exact 2^E! */
inline void msl_qw4_fast_store_row_or_repair(
    float                 row_sum,
    bool                  had_nz,
    device const ushort*  rm_u16,
    device const short*   re_i16,
    device float*         yr,
    uint                  r,
    int                   t_max_e,
    thread uint&          need_repair
) {
    uint rs_a = as_type<uint>(row_sum) & 0x7FFFFFFFu;
    if (rs_a >= 0x7F800000u || (had_nz && rs_a < SCAR_MSL_QW4_FAST_CANCEL_MIN_BITS)) {
        need_repair = 1u;
        return;
    }
    if (rs_a == 0u) {
        yr[r] = 0.0f;
        return;
    }
    ushort rm_h   = rm_u16[r];
    ushort rm_mag = rm_h & ushort(SCAR_FP16_ABS_MASK);
    if (rm_mag == ushort(0u) || rm_mag >= ushort(SCAR_FP16_EXP_MASK)) {
        yr[r] = 0.0f;
        return;
    }
    int  re2   = int(re_i16[r]);
    long tot_e = long(re2) + long(t_max_e);
    if (tot_e >= -100L && tot_e <= 100L && rs_a <= SCAR_MSL_QW4_FAST_TERM_MAX_BITS) {
        float y_v = (row_sum * msl_f16_to_f32_finite(rm_h)) * msl_pow2_exact_f32(int(tot_e));
        uint ya = as_type<uint>(y_v) & 0x7FFFFFFFu;
        if (ya >= SCAR_MSL_QW4_FAST_TERM_MIN_BITS && ya <= SCAR_MSL_QW4_FAST_TERM_MAX_BITS) {
            yr[r] = y_v;
            return;
        }
    }
    need_repair = 1u;
}

/* Wave M3/U2 DRY: Single-source 32-bit addressing + optional single-shot grid coverage + Law-8 alignment check. */
inline bool msl_qw4_fast_gemv_grid_fits_u32(
    uint  rows,
    uint  bpr,
    ulong c_stride,
    uint  num_tgs_x,
    uint  rptg,
    ulong codes_addr,
    ulong codes_align_mask,
    ulong scales_addr,
    ulong deq_addr,
    ulong shells_addr,
    ulong x_rot_addr,
    bool  dim_must_align4,
    uint  ep_dim,
    bool  require_single_shot = true
) {
    if (ulong(rows) * ulong(bpr) * c_stride >= 0xFFFFFFFFUL ||
        ulong(rows) >= 0x0FFFFFFFUL || ulong(bpr) >= 0x00FFFFFFUL ||
        (require_single_shot && ulong(num_tgs_x) * ulong(rptg) < ulong(rows))) {
        return false;
    }
    if ((codes_addr & codes_align_mask) != 0UL ||
        ((scales_addr | deq_addr | shells_addr) & 1UL) != 0UL ||
        (x_rot_addr & 15UL) != 0UL ||
        (dim_must_align4 && (ep_dim & 3u) != 0u)) {
        return false;
    }
    return true;
}

/* Wave M3/M4 DRY: Unified 0-B-SRAM 16-lane half-warp B=1 INT4 Block-GEMV driver (8 half-warps x {1,2,4} rows/hw = {8,16,32} rows/TG).
 * Single-shot (zero outer grid-stride loop; arms repair_ind if grid_x*rptg < rows for universal k_qw4_block_gemv),
 * zero inlined cold 2^E code, deferred rm/re/yr materialization after cb0, and prologue-verified 32-bit offsets.
 *   HwKind 0=INT4 pure (sub4 uint2 8B loads), 2=INT4 + INT4_SCAR + COL_SPIKE, 3=StandaloneOnly INT4/INT4_SCAR (maxTG=1024). */
template <uint HwKind>
inline void msl_qw4_block_gemv_hw16_impl(
    constant ScarGpuBlockGemvParams&   standalone_gp,
    device const uchar*                blob_base,
    device const ScarGpuMoeExpertSlot* moe_slots,
    device const uint*                 topk_ids,
    device const float*                x_col_m,
    device const int*                  x_col_e,
    device const float*                x_rot,
    device const int*                  tile_e,
    device const float*                z_scar,
    device const int*                  z_e_buf,
    device float*                      out_y,
    constant ScarGpuQw4ElemParams&     ep,
    device const uchar*                blob_base1,
    device const uchar*                blob_base2,
    device const uchar*                blob_base3,
    device atomic_uint*                repair_ind,
    uint2 tg_pos,
    uint2 num_tgs,
    uint  tid
) {
    constexpr bool StandaloneOnly = (HwKind == 3u);
    uint slot_y = StandaloneOnly ? 0u : tg_pos.y;
    uint rows = 0u, bpr = 0u, subflags2d = 0u, tile_shift = 0u, deq_off = 0u;
    uint cols_s = 0u, scar_rank_s = 0u, tb_off_s = 0u, num_sp_s = 0u, sp_off_s = 0u;
    uint s_off_u = 0u, t_off_u = 0u;
    int  t_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    bool fast_ok = false;
    device const uchar*  blob_hot   = nullptr;
    device const ushort* scales_u16 = nullptr;
    device const uchar*  codes_base = nullptr;

    uint sg_id  = tid >> 5u;
    uint lane   = tid & 31u;
    uint hw_sub = lane >> 4u;
    uint h_lane = lane & 15u;
    uint repair_gy = StandaloneOnly ? 1u : max(num_tgs.y, 1u);

    {
        if (!StandaloneOnly && ep.mode > 3u) {
            if (lane == 0u) {
                msl_qw4_repair_ind_arm(repair_ind, max(ep.aux1, 1u), max(num_tgs.y, 1u));
            }
            return;
        }
        ScarGpuBlockGemvParams gp;
        uint eff_mode = StandaloneOnly ? 0u : ep.mode;
        blob_hot = msl_qw4_resolve_gemv_slot(
            standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
            moe_slots, topk_ids, eff_mode, ep.aux0, slot_y, gp);
        rows        = gp.rows;
        cols_s      = gp.cols;
        bpr         = gp.blocks_per_row;
        subflags2d  = gp.subflags2d;
        scar_rank_s = gp.scar_rank;
        num_sp_s    = gp.num_col_spikes;
        deq_off     = gp.deq_offset;
        tb_off_s    = gp.tb_offset;
        sp_off_s    = gp.spikes_offset;

        /* TG-uniform codec filter (slot_y = tg_pos.y -> Law-3 uniform early return for mixed MoE waves).
         * Only mixed MoE (ep.mode 1/2) slots handled by a sibling fast PSO early-return; all other mismatches fail closed! */
        bool is_mixed_moe = (!StandaloneOnly && (eff_mode == 1u || eff_mode == 2u));
        bool sibling_fast = is_mixed_moe &&
                            (scar_core_qw4_is_fast_gemv_slot(gp.codec_mode, subflags2d, scar_rank_s, num_sp_s) != 0);
        bool supported_fast = true;
        if (HwKind == 0u) {
            if (gp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || scar_rank_s != 0u || num_sp_s != 0u) {
                if (sibling_fast) return;
                supported_fast = false;
            }
        } else if (HwKind == 2u) {
            if (gp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || (scar_rank_s == 0u && num_sp_s == 0u)) {
                if (sibling_fast) return;
                supported_fast = false;
            }
        } else {
            if (ep.mode != 0u || num_tgs.y > 1u || gp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
                supported_fast = false;
            }
        }
        if (!supported_fast) {
            if (lane == 0u) {
                uint rep_r  = (rows > 0u) ? rows : max(ep.aux1, 1u);
                uint rep_gy = max(num_tgs.y, 1u);
                msl_qw4_repair_ind_arm(repair_ind, rep_r, rep_gy);
            }
            return;
        }
        if (rows == 0u) return;

        uint tile_w        = scar_core_qw4_gemv_tile_w(subflags2d, gp.fwht_width);
        uint blks_per_tile = max(tile_w >> 6, 1u);
        tile_shift         = ctz(blks_per_tile);
        bool fp16_scales   = ((subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
        uint n_tiles       = (bpr > 0u) ? ((bpr + blks_per_tile - 1u) >> tile_shift) : 0u;
        ulong t_off_64     = StandaloneOnly ? 0UL : (ulong(slot_y) * ulong(ep.group_dim));
        ulong s_off_64     = StandaloneOnly ? 0UL : (ulong(slot_y) * ulong(ep.dim));
        s_off_u            = uint(s_off_64);
        t_off_u            = uint(t_off_64);
        fast_ok            = (bpr > 0u) &&
                             msl_qw4_scan_tile_e_span(tile_e, t_off_64, n_tiles, lane, fp16_scales, t_max_e);
        if (HwKind == 2u || HwKind == 3u) {
            if (scar_rank_s != 0u && (subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) == 0u) fast_ok = false;
        }
        scales_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(gp.scales_offset));
        codes_base = blob_hot + ulong(gp.codes_offset);
        uint rptg_chk = scar_core_qw4_block_gemv_hw16_rows_per_tg(rows, repair_gy);
        if (!msl_qw4_fast_gemv_grid_fits_u32(
                rows, bpr, 32UL, num_tgs.x, rptg_chk,
                ulong(codes_base), 7UL, ulong(scales_u16), ulong(blob_hot + ulong(deq_off)),
                0UL, ulong(x_rot), !StandaloneOnly, ep.dim) ||
            s_off_64 >= 0x7FFFFFFFUL || t_off_64 >= 0x7FFFFFFFUL) {
            fast_ok = false;
        }
    }

    if (!fast_ok) {
        if (lane == 0u) {
            msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
        }
        return;
    }

    static_assert(SCAR_QW4_GEMV_HW16_MAX_ROWS_PER_TG == 32u,
                  "msl_qw4_block_gemv_hw16_impl requires 8 half-warps x {1,2,4} rows/hw dividing 64");
    const uint  rps_hw = scar_core_qw4_block_gemv_hw16_rows_per_hw(rows, repair_gy);
    const ulong r0_64  = ulong(tg_pos.x) * ulong(rps_hw << 3u) + ulong(sg_id * (rps_hw << 1u)) + ulong(hw_sub * rps_hw);
    if (r0_64 >= ulong(rows)) return;
    const uint r0    = uint(r0_64);
    const uint r_rem = min(rps_hw, rows - r0);

    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + ulong(s_off_u));
    const uint sc_sh = scar_core_sci2d_scale_shift(subflags2d);
    uint need_repair  = 0u;
    uint seen_nz_mask = 0u;
    float fast_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* Unified sub4 uint2 INT4 loop (HwKind 0/2/3: 16 x-regs instead of 32 -> maxTG=832/768/1024, 0 dead lanes on bpr=4!). */
    uint cb_off = h_lane >> 2u;
    uint sub4   = h_lane & 3u;
    for (uint cb0 = 0u; cb0 < bpr; cb0 += 4u) {
        uint cb = cb0 + cb_off;
        if (cb >= bpr) continue;
        int te = tile_e[t_off_u + (cb >> tile_shift)];
        if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
        float t_scale = msl_pow2_exact_f32(te - t_max_e);
        uint xb4 = cb * 16u + sub4 * 4u;
        float4 x0 = x_rot4[xb4 + 0u];
        float4 x1 = x_rot4[xb4 + 1u];
        float4 x2 = x_rot4[xb4 + 2u];
        float4 x3 = x_rot4[xb4 + 3u];
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            if (sub < r_rem) {
                uint blk = (r0 + sub) * bpr + cb;
                ushort sh = scales_u16[blk >> sc_sh];
                if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                    uint2 w2 = *(reinterpret_cast<device const uint2*>(codes_base + blk * 32u + sub4 * 8u));
                    if ((w2.x | w2.y) != 0u) {
                        float pd = msl_qw4_int4_dot16_u2(w2, x0, x1, x2, x3);
                        fast_acc[sub] = fma(pd, float(as_type<half>(sh)) * t_scale, fast_acc[sub]);
                        seen_nz_mask |= (1u << sub);
                    }
                } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                    need_repair = 1u;
                }
            }
        }
    }

    if (HwKind == 2u || HwKind == 3u) {
        msl_qw4_fast_int4_scar_tb_accum(blob_hot, rows, scar_rank_s, tb_off_s, z_scar, z_e_buf, slot_y,
                                        r0, r_rem, t_max_e, h_lane, fast_acc, seen_nz_mask, need_repair);
        msl_qw4_fast_col_spikes_accum(blob_hot, rows, cols_s, num_sp_s, sp_off_s, x_col_m, x_col_e, ulong(s_off_u),
                                      r0, r_rem, t_max_e, h_lane, fast_acc, seen_nz_mask, need_repair);
    }

    /* Defer rm/re/yr pointer materialization until AFTER cb0 (zero outer loop -> 0 live spills across hot loop!).
     * Reduce raw fast_acc[sub] (no pre-sanitize!) so any lane NaN or canceling +-Inf deterministically triggers repair! */
    device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(deq_off));
    device const short*  re_i16 = reinterpret_cast<device const short*>(blob_hot + ulong(deq_off) + ulong(rows) * 2UL);
    device float* yr = (!StandaloneOnly && (ep.mode == 1u || ep.mode == 2u))
        ? (out_y + ulong(slot_y) * ulong(ep.aux1)) : out_y;
    uint hw_nz = msl_qw4_hw16_or_u32(seen_nz_mask);
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        float row_sum = msl_qw4_hw16_sum_f32(fast_acc[sub]);
        if (h_lane == 0u && sub < r_rem) {
            msl_qw4_fast_store_row_or_repair(
                row_sum, ((hw_nz >> sub) & 1u) != 0u, rm_u16, re_i16, yr, r0 + sub, t_max_e, need_repair);
        }
    }

    if (need_repair != 0u) {
        msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
    }
}

/* Kernel QW4-2c1 (Wave M3): Zero-SRAM 16-lane half-warp B=1 pure INT4_BLK64 GEMV (uint2 8B loads, zero-cold-bloat). */
kernel void k_qw4_block_gemv_i4(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device atomic_uint*                repair_ind    [[buffer(17)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    msl_qw4_block_gemv_hw16_impl<0u>(
        standalone_gp, blob_base, moe_slots, topk_ids, nullptr, nullptr, x_rot, tile_e,
        nullptr, nullptr, out_y, ep, blob_base1, blob_base2, blob_base3, repair_ind, tg_pos, num_tgs, tid);
}

/* Kernel QW4-2c1b (Wave M3): Zero-SRAM 16-lane half-warp B=1 INT4_BLK64 + INT4_SCAR + COL_SPIKE_FP16 GEMV (zero-cold-bloat). */
kernel void k_qw4_block_gemv_i4_scar(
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
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device atomic_uint*                repair_ind    [[buffer(17)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    msl_qw4_block_gemv_hw16_impl<2u>(
        standalone_gp, blob_base, moe_slots, topk_ids, x_col_m, x_col_e, x_rot, tile_e,
        z_scar, z_e_buf, out_y, ep, blob_base1, blob_base2, blob_base3, repair_ind, tg_pos, num_tgs, tid);
}

/* Kernel QW4-2c1c (Wave M3): Standalone 0-B-SRAM 16-lane half-warp B=1 INT4 (+INT4_SCAR+COL_SPIKE) GEMV (HwKind=3u, maxTG=1024). */
kernel void k_qw4_block_gemv_i4_scar_b4(
    constant ScarGpuBlockGemvParams& gp         [[buffer(0)]],
    device const uchar*              blob       [[buffer(1)]],
    device const float*              x_col_m    [[buffer(4)]],
    device const int*                x_col_e    [[buffer(5)]],
    device const float*              x_rot      [[buffer(6)]],
    device const int*                tile_e     [[buffer(7)]],
    device const float*              z_scar     [[buffer(8)]],
    device const int*                z_e_buf    [[buffer(9)]],
    device float*                    out_y      [[buffer(12)]],
    constant ScarGpuQw4ElemParams&   ep         [[buffer(13)]],
    device atomic_uint*              repair_ind [[buffer(17)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    msl_qw4_block_gemv_hw16_impl<3u>(
        gp, blob, nullptr, nullptr, x_col_m, x_col_e, x_rot, tile_e,
        z_scar, z_e_buf, out_y, ep, nullptr, nullptr, nullptr, repair_ind, tg_pos, num_tgs, tid);
}

/* Kernel QW4-2c1d (Wave M4): Wide-col short-row standalone pure INT4 B=1 GEMV (64 lanes/row = 2 SGs/row, 2 rows/TG,
 * 128 threads/TG, 32 B SRAM, maxTG=1024 -> saturates M2 GPU on hc_down [256x8192] & qsa_k/v [512x2048] at 60+ GB/s!).
 * Law-3 TG-uniform early exits before threadgroup_barrier; Law-7 indirect repair_ind guard; Law-8 alignment check. */
kernel void k_qw4_block_gemv_i4_wide(
    constant ScarGpuBlockGemvParams& gp         [[buffer(0)]],
    device const uchar*              blob       [[buffer(1)]],
    device const float*              x_rot      [[buffer(6)]],
    device const int*                tile_e     [[buffer(7)]],
    device float*                    out_y      [[buffer(12)]],
    constant ScarGpuQw4ElemParams&   ep         [[buffer(13)]],
    device atomic_uint*              repair_ind [[buffer(17)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint rows = gp.rows;
    uint bpr  = gp.blocks_per_row;
    if (ep.mode != 0u || num_tgs.y > 1u ||
        scar_core_qw4_use_i4_wide_gemv(rows, bpr, gp.codec_mode, gp.subflags2d, gp.scar_rank, gp.num_col_spikes) == 0) {
        if (lane == 0u) {
            msl_qw4_repair_ind_arm(repair_ind, (rows > 0u) ? rows : max(ep.aux1, 1u), max(num_tgs.y, 1u));
        }
        return;
    }
    uint tile_w        = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift    = ctz(blks_per_tile);
    uint n_tiles       = (bpr + blks_per_tile - 1u) >> tile_shift;
    int  t_max_e       = SCAR_QW4_EMPTY_EXP_SENTINEL;
    bool fast_ok       = msl_qw4_scan_tile_e_span(tile_e, 0UL, n_tiles, lane, true, t_max_e);
    device const ushort* scales_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset));
    device const uchar*  codes_base = blob + ulong(gp.codes_offset);
    if (!msl_qw4_fast_gemv_grid_fits_u32(
            rows, bpr, 32UL, num_tgs.x, SCAR_QW4_GEMV_I4_WIDE_ROWS_PER_TG,
            ulong(codes_base), 7UL, ulong(scales_u16), ulong(blob + ulong(gp.deq_offset)),
            0UL, ulong(x_rot), false, ep.dim)) {
        fast_ok = false;
    }
    if (!fast_ok) {
        if (lane == 0u) {
            msl_qw4_repair_ind_arm(repair_ind, rows, 1u);
        }
        return;
    }
    const uint r0_tg = tg_pos.x * SCAR_QW4_GEMV_I4_WIDE_ROWS_PER_TG;
    if (r0_tg >= rows) return; /* TG-uniform exit before threadgroup_barrier (Law 3!) */

    const uint row_sub = tid >> 6u; /* 0 or 1 */
    const uint r       = r0_tg + row_sub;
    const uint r_lane  = tid & 63u;
    const uint cb_off  = r_lane >> 2u; /* 0..15 blocks/iter */
    const uint sub4    = r_lane & 3u;
    const uint sc_sh   = scar_core_sci2d_scale_shift(gp.subflags2d);
    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot);

    float fast_acc    = 0.0f;
    uint  seen_nz     = 0u;
    uint  need_repair = 0u;
    if (r < rows) {
        for (uint cb0 = 0u; cb0 < bpr; cb0 += 16u) {
            uint cb = cb0 + cb_off;
            if (cb >= bpr) continue;
            int te = tile_e[cb >> tile_shift];
            if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            float t_scale = msl_pow2_exact_f32(te - t_max_e);
            uint blk = r * bpr + cb;
            ushort sh = scales_u16[blk >> sc_sh];
            if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                uint2 w2 = *(reinterpret_cast<device const uint2*>(codes_base + blk * 32u + sub4 * 8u));
                if ((w2.x | w2.y) != 0u) {
                    uint xb4 = cb * 16u + sub4 * 4u;
                    float pd = msl_qw4_int4_dot16_u2(w2, x_rot4[xb4 + 0u], x_rot4[xb4 + 1u], x_rot4[xb4 + 2u], x_rot4[xb4 + 3u]);
                    fast_acc = fma(pd, float(as_type<half>(sh)) * t_scale, fast_acc);
                    seen_nz = 1u;
                }
            } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                need_repair = 1u;
            }
        }
    }

    threadgroup float s_red[4];
    threadgroup uint  s_nz[4];
    float sg_sum = simd_sum(fast_acc);
    uint  sg_nz  = simd_or(seen_nz);
    if (lane == 0u) {
        uint sg = tid >> 5u;
        s_red[sg] = sg_sum;
        s_nz[sg]  = sg_nz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_lane == 0u && r < rows) {
        device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.deq_offset));
        device const short*  re_i16 = reinterpret_cast<device const short*>(blob + ulong(gp.deq_offset) + ulong(rows) * 2UL);
        float row_sum = s_red[row_sub * 2u] + s_red[row_sub * 2u + 1u];
        bool  had_nz  = ((s_nz[row_sub * 2u] | s_nz[row_sub * 2u + 1u]) != 0u);
        msl_qw4_fast_store_row_or_repair(row_sum, had_nz, rm_u16, re_i16, out_y, r, t_max_e, need_repair);
    }
    if (need_repair != 0u) {
        msl_qw4_repair_ind_arm(repair_ind, rows, 1u);
    }
}

/* Kernel QW4-2c2 (Wave M3/M4): Zero-SRAM (0 B) 16-lane half-warp B=1 E8H_12B / E8H_14B_PURE GEMV.
 * Standalone lean kernel (zero INT4/scar/spike regs) running 8-lane/blk64 over 8 KiB device uint2 L1D LUT +
 * algebraic 3-op RM(1,3) + hoisted sc_sh + TG-uniform is_m9 (0 TG barriers, maxTG>=832, Law-3/7/8 airtight!). */
kernel void k_qw4_block_gemv_e8h(
    constant ScarGpuBlockGemvParams&   standalone_gp  [[buffer(0)]],
    device const uchar*                blob_base      [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots      [[buffer(2)]],
    device const uint*                 topk_ids       [[buffer(3)]],
    device const float*                x_rot          [[buffer(6)]],
    device const int*                  tile_e         [[buffer(7)]],
    device float*                      out_y          [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep             [[buffer(13)]],
    device const uchar*                blob_base1     [[buffer(14)]],
    device const uchar*                blob_base2     [[buffer(15)]],
    device const uchar*                blob_base3     [[buffer(16)]],
    device atomic_uint*                repair_ind     [[buffer(17)]],
    device const uchar*                e8h_packed_raw [[buffer(19)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    const uint slot_y    = tg_pos.y;
    const uint sg_id     = tid >> 5u;
    const uint lane      = tid & 31u;
    const uint hw_sub    = lane >> 4u;
    const uint h_lane    = lane & 15u;
    const uint repair_gy = max(num_tgs.y, 1u);

    uint rows = 0u, bpr = 0u, subflags2d = 0u, tile_shift = 0u, deq_off = 0u;
    uint s_off_u = 0u, t_off_u = 0u;
    int  t_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    bool fast_ok = false;
    bool is_m9   = false;
    device const uchar*  blob_hot   = nullptr;
    device const ushort* scales_u16 = nullptr;
    device const uchar*  codes_base = nullptr;
    device const ushort* shells_u16 = nullptr;
    device const uint2*  orb_u2_lut = nullptr;

    {
        if (ep.mode > 3u) {
            if (lane == 0u) msl_qw4_repair_ind_arm(repair_ind, max(ep.aux1, 1u), repair_gy);
            return;
        }
        ScarGpuBlockGemvParams gp;
        blob_hot = msl_qw4_resolve_gemv_slot(
            standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
            moe_slots, topk_ids, ep.mode, ep.aux0, slot_y, gp);
        rows       = gp.rows;
        bpr        = gp.blocks_per_row;
        subflags2d = gp.subflags2d;
        deq_off    = gp.deq_offset;
        bool is_mixed_moe = (ep.mode == 1u || ep.mode == 2u);
        bool sibling_fast = is_mixed_moe &&
                            (scar_core_qw4_is_fast_gemv_slot(gp.codec_mode, subflags2d, gp.scar_rank, gp.num_col_spikes) != 0);
        if (gp.codec_mode != SCAR_SCI2D_CODEC_E8H_12B && gp.codec_mode != SCAR_SCI2D_CODEC_E8H_14B_PURE) {
            if (!sibling_fast && lane == 0u) {
                msl_qw4_repair_ind_arm(repair_ind, (rows > 0u) ? rows : max(ep.aux1, 1u), repair_gy);
            }
            return;
        }
        if (gp.scar_rank != 0u || gp.num_col_spikes != 0u) {
            if (lane == 0u) msl_qw4_repair_ind_arm(repair_ind, (rows > 0u) ? rows : max(ep.aux1, 1u), repair_gy);
            return;
        }
        if (rows == 0u) return;

        uint tile_w        = scar_core_qw4_gemv_tile_w(subflags2d, gp.fwht_width);
        uint blks_per_tile = max(tile_w >> 6, 1u);
        tile_shift         = ctz(blks_per_tile);
        bool fp16_scales   = ((subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
        uint n_tiles       = (bpr > 0u) ? ((bpr + blks_per_tile - 1u) >> tile_shift) : 0u;
        ulong t_off_64     = ulong(slot_y) * ulong(ep.group_dim);
        ulong s_off_64     = ulong(slot_y) * ulong(ep.dim);
        s_off_u            = uint(s_off_64);
        t_off_u            = uint(t_off_64);
        fast_ok            = (bpr > 0u) &&
                             msl_qw4_scan_tile_e_span(tile_e, t_off_64, n_tiles, lane, fp16_scales, t_max_e);
        is_m9      = (gp.codec_mode == SCAR_SCI2D_CODEC_E8H_14B_PURE);
        scales_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(gp.scales_offset));
        codes_base = blob_hot + ulong(gp.codes_offset);
        shells_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(gp.shells_offset));
        orb_u2_lut = reinterpret_cast<device const uint2*>(e8h_packed_raw + SCAR_E8H_PACKED_C4_BYTE_OFF)
                   + (is_m9 ? 0u : SCAR_E8H10_LUT_LEN);
        uint rptg_chk = scar_core_qw4_block_gemv_hw16_rows_per_tg(rows, repair_gy);
        if (!msl_qw4_fast_gemv_grid_fits_u32(
                rows, bpr, 12UL, num_tgs.x, rptg_chk,
                ulong(codes_base), 1UL, ulong(scales_u16), ulong(blob_hot + ulong(deq_off)),
                is_m9 ? ulong(shells_u16) : 0UL, ulong(x_rot), true, ep.dim) ||
            s_off_64 >= 0x7FFFFFFFUL || t_off_64 >= 0x7FFFFFFFUL) {
            fast_ok = false;
        }
    }

    if (!fast_ok) {
        if (lane == 0u) msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
        return;
    }

    static_assert(SCAR_QW4_GEMV_HW16_MAX_ROWS_PER_TG == 32u,
                  "k_qw4_block_gemv_e8h requires 8 half-warps x {1,2,4} rows/hw dividing 64");
    const uint  rps_hw = scar_core_qw4_block_gemv_hw16_rows_per_hw(rows, repair_gy);
    const ulong r0_64  = ulong(tg_pos.x) * ulong(rps_hw << 3u) + ulong(sg_id * (rps_hw << 1u)) + ulong(hw_sub * rps_hw);
    if (r0_64 >= ulong(rows)) return;
    const uint r0    = uint(r0_64);
    const uint r_rem = min(rps_hw, rows - r0);

    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + ulong(s_off_u));
    const uint cb_off = h_lane >> 3u;
    const uint oct    = h_lane & 7u;
    const uint sc_sh  = scar_core_sci2d_scale_shift(subflags2d);

    float fast_acc[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint  seen_nz_mask = 0u;
    uint  need_repair  = 0u;

    for (uint cb0 = 0u; cb0 < bpr; cb0 += 2u) {
        uint cb = cb0 + cb_off;
        if (cb >= bpr) continue;
        int te = tile_e[t_off_u + (cb >> tile_shift)];
        if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
        float t_scale = msl_pow2_exact_f32(te - t_max_e - 1);
        uint xb4 = cb * 16u + oct * 2u;
        float4 x0 = x_rot4[xb4 + 0u];
        float4 x1 = x_rot4[xb4 + 1u];
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            if (sub < r_rem) {
                uint blk = (r0 + sub) * bpr + cb;
                ushort sh = scales_u16[blk >> sc_sh];
                if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                    device const uchar* cp = codes_base + blk * 12u;
                    uint oi = is_m9
                        ? scar_core_e8h10_unpack_oi(uint(cp[oct]), uint(shells_u16[blk]), oct)
                        : uint(cp[oct]);
                    uint h4 = scar_core_e8h_unpack_h4(uint(cp[8u + (oct >> 1u)]), oct);
                    float pd = msl_qw4_e8h_u2_octad_dot_f32(orb_u2_lut[oi], h4, x0, x1);
                    fast_acc[sub] = fma(pd, float(as_type<half>(sh)) * t_scale, fast_acc[sub]);
                    seen_nz_mask |= ((oi != 0u) ? (1u << sub) : 0u);
                } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                    need_repair = 1u;
                }
            }
        }
    }

    device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(deq_off));
    device const short*  re_i16 = reinterpret_cast<device const short*>(blob_hot + ulong(deq_off) + ulong(rows) * 2UL);
    device float* yr = (ep.mode == 1u || ep.mode == 2u) ? (out_y + ulong(slot_y) * ulong(ep.aux1)) : out_y;
    uint hw_nz = msl_qw4_hw16_or_u32(seen_nz_mask);
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        float row_sum = msl_qw4_hw16_sum_f32(fast_acc[sub]);
        if (h_lane == 0u && sub < r_rem) {
            msl_qw4_fast_store_row_or_repair(
                row_sum, ((hw_nz >> sub) & 1u) != 0u, rm_u16, re_i16, yr, r0 + sub, t_max_e, need_repair);
        }
    }

    if (need_repair != 0u) {
        msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
    }
}

/* Kernel QW4-2c3 (Wave M3): 2 KiB TG-SRAM B=1 JOINT_RACE4_E8 GEMV (pure FMA + zero-cold-bloat indirect Law-7 repair). */
kernel void k_qw4_block_gemv_jrace4(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const uint*                 topk_ids      [[buffer(3)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device const float4*               e8_lut4       [[buffer(10)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device atomic_uint*                repair_ind    [[buffer(17)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    uint slot_y = tg_pos.y;
    uint rows = 0u, bpr = 0u, subflags2d = 0u, tile_shift = 0u, deq_off = 0u;
    ulong s_off = ulong(slot_y) * ulong(ep.dim);
    ulong t_off = ulong(slot_y) * ulong(ep.group_dim);
    int  t_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    bool fast_ok = false;
    device const uchar*  blob_hot   = nullptr;
    device const ushort* scales_u16 = nullptr;
    device const uchar*  codes_base = nullptr;
    device const ushort* shells_u16 = nullptr;

    uint sg_id  = tid >> 5u;
    uint lane   = tid & 31u;
    uint group4 = lane >> 2u;
    uint sub4   = lane & 3u;
    uint repair_gy = max(num_tgs.y, 1u);

    {
        if (ep.mode > 3u) {
            if (lane == 0u) {
                msl_qw4_repair_ind_arm(repair_ind, max(ep.aux1, 1u), repair_gy);
            }
            return;
        }
        ScarGpuBlockGemvParams gp;
        uint eff_mode = ep.mode;
        blob_hot = msl_qw4_resolve_gemv_slot(
            standalone_gp, blob_base, blob_base1, blob_base2, blob_base3,
            moe_slots, topk_ids, eff_mode, ep.aux0, slot_y, gp);
        rows = gp.rows;
        if (gp.codec_mode != SCAR_SCI2D_CODEC_JOINT_RACE4_E8) {
            bool sibling_fast = (eff_mode == 1u || eff_mode == 2u) &&
                                (scar_core_qw4_is_fast_gemv_slot(gp.codec_mode, gp.subflags2d, gp.scar_rank, gp.num_col_spikes) != 0);
            if (!sibling_fast && lane == 0u) {
                uint rep_r = (rows > 0u) ? rows : max(ep.aux1, 1u);
                msl_qw4_repair_ind_arm(repair_ind, rep_r, repair_gy);
            }
            return;
        }
        if (rows == 0u) return;
        bpr        = gp.blocks_per_row;
        subflags2d = gp.subflags2d;
        deq_off    = gp.deq_offset;
        uint tile_w = scar_core_qw4_gemv_tile_w(subflags2d, gp.fwht_width);
        uint blks_per_tile = max(tile_w >> 6, 1u);
        tile_shift = ctz(blks_per_tile);
        bool fp16_scales = ((subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
        uint n_tiles     = (bpr > 0u) ? ((bpr + blks_per_tile - 1u) >> tile_shift) : 0u;
        fast_ok          = (gp.scar_rank == 0u) && (gp.num_col_spikes == 0u) && (bpr > 0u) &&
                           msl_qw4_scan_tile_e_span(tile_e, t_off, n_tiles, lane, fp16_scales, t_max_e);
        scales_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(gp.scales_offset));
        codes_base = blob_hot + ulong(gp.codes_offset);
        shells_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(gp.shells_offset));
        uint rptg_chk = scar_core_qw4_block_gemv_rows_per_tg(rows, repair_gy);
        if (!msl_qw4_fast_gemv_grid_fits_u32(
                rows, bpr, 16UL, num_tgs.x, rptg_chk,
                ulong(codes_base), 1UL, ulong(scales_u16), ulong(blob_hot + ulong(deq_off)),
                ulong(shells_u16), ulong(x_rot), true, ep.dim)) {
            fast_ok = false;
        }
    }

    if (!fast_ok) {
        if (lane == 0u) {
            msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
        }
        return;
    }

    /* Law-3 TG-uniform 2 KiB SRAM LUT init AFTER TG-uniform !fast_ok return (single-shot: zero outer loop!). */
    threadgroup Qw4LatLutSmem s_lut;
    msl_qw4_init_lat_lut_smem(SCAR_SCI2D_CODEC_JOINT_RACE4_E8, e8_lut4, nullptr, nullptr, s_lut, tid, 128u);

    static_assert(SCAR_QW4_GEMV_MAX_ROWS_PER_TG == 16u, "k_qw4_block_gemv_jrace4 max rows/TG == 16 dividing 64");
    const uint  rps   = scar_core_qw4_block_gemv_rows_per_sg(rows, repair_gy);
    const ulong r0_64 = ulong(tg_pos.x) * ulong(rps << 2u) + ulong(sg_id * rps);
    if (r0_64 >= ulong(rows)) return;
    const uint r0    = uint(r0_64);
    const uint r_rem = min(rps, rows - r0);

    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + s_off);
    ulong twist_pstride_f4      = (ulong(num_tgs.y) * ulong(ep.dim)) >> 2;
    const uint sc_sh = scar_core_sci2d_scale_shift(subflags2d);
    uint need_repair  = 0u;
    uint seen_nz_mask = 0u;
    float fast_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint cb0 = 0u; cb0 < bpr; cb0 += 8u) {
        uint cb = cb0 + group4;
        if (cb >= bpr) continue;
        int te = tile_e[t_off + ulong(cb >> tile_shift)];
        if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
        float t_scale = msl_pow2_exact_f32(te - t_max_e - 1);
        device const float4* xblk4 = x_rot4 + ulong(cb) * 16UL;
        uint g0 = sub4 * 2u;
        for (uint sub = 0u; sub < r_rem; ++sub) {
            uint blk = (r0 + sub) * bpr + cb;
            ushort sh = scales_u16[blk >> sc_sh];
            if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                device const uchar* cp = codes_base + ulong(blk) * 16UL;
                ushort p1 = *(reinterpret_cast<device const ushort*>(cp + ulong(sub4) * 2UL));
                ushort p2 = *(reinterpret_cast<device const ushort*>(cp + 8UL + ulong(sub4) * 2UL));
                if ((p1 | p2) != 0u) {
                    ushort rot16 = shells_u16[blk];
                    float pd = 0.0f;
                    for (uint og = 0u; og < 2u; ++og) {
                        uint  g  = g0 + og;
                        uint  g2 = g * 2u;
                        uint  m2 = scar_core_e8_ms_unpack_octad(uint(rot16), g);
                        uchar c1 = uchar((p1 >> (og * 8u)) & 0xFFu);
                        uchar c2 = uchar((p2 >> (og * 8u)) & 0xFFu);
                        if (c1 != 0u) {
                            device const float4* xt1 = xblk4 + ulong(m2) * twist_pstride_f4 + ulong(g2);
                            uint l1 = uint(c1) * 2u;
                            float4 p1v = fma(float4(s_lut.e8_2x[l1 + 0u]), xt1[0],
                                             float4(s_lut.e8_2x[l1 + 1u]) * xt1[1]);
                            pd += (p1v.x + p1v.y) + (p1v.z + p1v.w);
                        }
                        if (c2 != 0u) {
                            device const float4* xt2 = xblk4 + ulong(m2 + 1u) * twist_pstride_f4 + ulong(g2);
                            uint l2 = uint(c2) * 2u;
                            float4 p2v = fma(float4(s_lut.e8_2x[l2 + 0u]), xt2[0],
                                             float4(s_lut.e8_2x[l2 + 1u]) * xt2[1]);
                            pd = fma((p2v.x + p2v.y) + (p2v.z + p2v.w), SCAR_TWISTED_E8_RHO1_F32, pd);
                        }
                    }
                    fast_acc[sub] = fma(pd, float(as_type<half>(sh)) * t_scale, fast_acc[sub]);
                    seen_nz_mask |= (1u << sub);
                }
            } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                need_repair = 1u;
            }
        }
    }
    device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob_hot + ulong(deq_off));
    device const short*  re_i16 = reinterpret_cast<device const short*>(blob_hot + ulong(deq_off) + ulong(rows) * 2UL);
    device float* yr = (ep.mode == 1u || ep.mode == 2u) ? (out_y + ulong(slot_y) * ulong(ep.aux1)) : out_y;
    uint sg_nz = simd_or(seen_nz_mask);
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        if (sub < r_rem) {
            float row_sum = simd_sum(fast_acc[sub]);
            if (lane == 0u) {
                msl_qw4_fast_store_row_or_repair(
                    row_sum, ((sg_nz >> sub) & 1u) != 0u, rm_u16, re_i16, yr, r0 + sub, t_max_e, need_repair);
            }
        }
    }

    if (need_repair != 0u) {
        msl_qw4_repair_ind_arm(repair_ind, rows, repair_gy);
    }
}

/* Wave U2 DRY: TG-uniform per-token tile_e span scan into 32 B TG-SRAM s_tmax[8] (0 GPRs for t_max_e!).
 * Shared by i4_small_b, e8h_small_b, and jrace4_small_b (all callers pre-verified FP16_SCALES). Strict Law-7
 * per-token exponent isolation (empty all-zero tokens stay fast via tmax <= SCAR_QW4_EMPTY_EXP_FLOOR). */
inline bool msl_qw4_small_b_scan_tmax_tg(
    device const int*   tile_e,
    ulong               base_t_off,
    ulong               tile_stride,
    uint                n_tiles,
    uint                t_cnt,
    uint                sg_id,
    uint                lane,
    threadgroup int*    s_tmax,
    threadgroup uint*   s_sg_ok
) {
    uint loc_ok = 1u;
    for (uint t = sg_id; t < t_cnt; t += 4u) {
        int tmax = SCAR_QW4_EMPTY_EXP_SENTINEL;
        bool span_ok = msl_qw4_scan_tile_e_span(
            tile_e, base_t_off + ulong(t) * tile_stride, n_tiles, lane, true, tmax);
        bool tok_ok = (span_ok || tmax <= SCAR_QW4_EMPTY_EXP_FLOOR);
        if (lane == 0u) {
            s_tmax[t] = tmax;
            if (!tok_ok) loc_ok = 0u;
        }
    }
    if (lane == 0u) s_sg_ok[sg_id] = loc_ok;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (s_sg_ok[0] & s_sg_ok[1] & s_sg_ok[2] & s_sg_ok[3]) != 0u;
}

/* Wave U2 DRY: Cooperative 128-thread TG-uniform pre-scaled 64-col tile loader into s_x[NumPlanes][TCap][64].
 * Shared by i4_small_b (NumPlanes=1), e8h_small_b (NumPlanes=1), and jrace4_small_b (NumPlanes=5).
 * Captures te_load once (0 redundant DRAM loads) and skips dead writes for inactive tokens (guarded by active_mask). */
template <uint TCap, uint NumPlanes = 1u>
inline uint msl_qw4_small_b_load_sx_tile_tg(
    device const float4*   x_rot4,
    device const int*      tile_e,
    threadgroup const int* s_tmax,
    threadgroup float4*    s_x4, /* [NumPlanes * TCap * 16] == [NumPlanes][TCap][64] floats */
    uint                   cb,
    uint                   ti,
    uint                   t_cnt,
    int                    exp_bias,
    ulong                  scr_stride_f4,
    ulong                  base_t_off,
    ulong                  tile_stride,
    uint                   tid,
    ulong                  plane_stride_f4 = 0UL
) {
    /* 128 threads = 8 groups of 16 float4-lanes (16 float4 == 64 floats == 1 blk64 per token!). */
    const uint t_load = tid >> 4u; /* 0..7 */
    const uint f4_idx = tid & 15u; /* 0..15 */
    uint active_mask  = 0u;
    int  te_load      = SCAR_QW4_EMPTY_EXP_SENTINEL;
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) {
        if (t < t_cnt) {
            int te = tile_e[base_t_off + ulong(t) * tile_stride + ulong(ti)];
            if (te > SCAR_QW4_EMPTY_EXP_FLOOR) active_mask |= (1u << t);
            if (t == t_load) te_load = te;
        }
    }
    if (t_load < t_cnt && ((active_mask >> t_load) & 1u) != 0u) {
        float ts    = msl_pow2_exact_f32(te_load - s_tmax[t_load] + exp_bias);
        ulong xbase = ulong(t_load) * scr_stride_f4 + ulong(cb) * 16UL + ulong(f4_idx);
        #pragma unroll
        for (uint pl = 0u; pl < NumPlanes; ++pl) {
            s_x4[(pl * TCap + t_load) * 16u + f4_idx] = x_rot4[xbase + ulong(pl) * plane_stride_f4] * ts;
        }
    }
    return active_mask;
}

/* Wave U2 DRY: 4-lane quad reductions (2 shuffles, 0 SRAM) for 32-row/TG INT4 small-B kernels. */
inline float msl_qw4_q4_sum_f32(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    return v;
}
inline uint msl_qw4_q4_or_u32(uint v) {
    v |= simd_shuffle_xor(v, 1u);
    v |= simd_shuffle_xor(v, 2u);
    return v;
}

/* Wave U2 DRY: 8-lane octad reductions (3 shuffles, 0 SRAM) for 16-row/TG E8H & JOINT_RACE4_E8 small-B kernels. */
inline float msl_qw4_o8_sum_f32(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    return v;
}
inline uint msl_qw4_o8_or_u32(uint v) {
    v |= simd_shuffle_xor(v, 1u);
    v |= simd_shuffle_xor(v, 2u);
    v |= simd_shuffle_xor(v, 4u);
    return v;
}

/* Wave U2 (Pillar U2-A): Cooperative 32-row/TG (4 lanes/row) 2 KiB s_x-broadcast INT4_BLK64 (+INT4_SCAR/COL_SPIKE)
 * small-B (2 <= B <= 9, ep.mode == 0) GEMM inner driver. Cuts L2 x_rot reads 32x, hoists tile_e & pow2 once per TG
 * per cb, and unrolls TCap in {4u, 8u} (0 AGX stack spills, 0% dead lanes!). */
template <bool HasScarOrSp, uint TCap>
inline void msl_qw4_small_b_i4_tg_tile(
    constant ScarGpuBlockGemvParams& gp,
    device const uchar*              blob,
    device const ushort*             scales_u16,
    device const uchar*              codes_base,
    device const float*              x_col_m,
    device const int*                x_col_e,
    device const float4*             x_rot4,
    device const int*                tile_e,
    device const float*              z_scar,
    device const int*                z_e_buf,
    device const ushort*             rm_u16,
    device const short*              re_i16,
    device float*                    out_y,
    uint                             r0_tg,
    uint                             sc_sh,
    uint                             tile_shift,
    uint                             tid,
    uint                             start_a,
    uint                             t_cnt,
    ulong                            base_s_off,
    ulong                            scr_stride,
    ulong                            base_t_off,
    ulong                            tile_stride,
    ulong                            y_stride,
    threadgroup const int*           s_tmax,
    threadgroup float4*              s_x4,
    thread uint&                     need_repair
) {
    const uint  r             = r0_tg + (tid >> 2u); /* 32 rows/TG */
    const uint  sub4          = tid & 3u;            /* 4 lanes/row = 16 cols/lane */
    const bool  r_in          = (r < gp.rows);
    const uint  bpr           = gp.blocks_per_row;
    const ulong scr_stride_f4 = scr_stride >> 2;
    const ulong row_blk0      = ulong(r) * ulong(bpr);

    float acc[TCap];
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) acc[t] = 0.0f;
    uint seen_nz_mask = 0u;

    for (uint cb = 0u; cb < bpr; ++cb) {
        uint active_mask = msl_qw4_small_b_load_sx_tile_tg<TCap>(
            x_rot4, tile_e, s_tmax, s_x4, cb, cb >> tile_shift, t_cnt, 0,
            scr_stride_f4, base_t_off, tile_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_in && active_mask != 0u) {
            ulong blk = row_blk0 + ulong(cb);
            ushort sh = scales_u16[blk >> sc_sh];
            if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                uint2 w2 = *(reinterpret_cast<device const uint2*>(codes_base + blk * 32UL + ulong(sub4) * 8UL));
                if ((w2.x | w2.y) != 0u) {
                    float4 f0, f1, f2, f3;
                    msl_qw4_int4_unpack16_u2(w2, f0, f1, f2, f3);
                    float sc_f = float(as_type<half>(sh));
                    uint  sx_o = sub4 * 4u;
                    #pragma unroll
                    for (uint t = 0u; t < TCap; ++t) {
                        if (((active_mask >> t) & 1u) != 0u) {
                            threadgroup const float4* xt4 = s_x4 + t * 16u + sx_o;
                            float4 p4 = fma(f3, xt4[3], fma(f2, xt4[2], fma(f1, xt4[1], f0 * xt4[0])));
                            float pd  = (p4.x + p4.y) + (p4.z + p4.w);
                            acc[t] = fma(pd, sc_f, acc[t]);
                            seen_nz_mask |= (1u << t);
                        }
                    }
                }
            } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                need_repair = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); /* Law-3 WAR before next cb overwrites s_x4 */
    }

    if (HasScarOrSp && r_in) {
        if (gp.scar_rank > 0u) {
            for (uint k = sub4; k < gp.scar_rank; k += 4u) {
                float bv = msl_qw4_scar_tb_val_f32(blob, &gp, true, r, k);
                if (bv != 0.0f) {
                    #pragma unroll
                    for (uint t = 0u; t < TCap; ++t) {
                        if (t < t_cnt && s_tmax[t] > SCAR_QW4_EMPTY_EXP_FLOOR) {
                            ulong z_idx = ulong(start_a + t) * 64UL + ulong(k);
                            float zd = z_scar[z_idx];
                            if (zd != 0.0f) {
                                int  ze = z_e_buf[z_idx];
                                long de = long(ze) - long(s_tmax[t]);
                                if (ze > SCAR_QW4_EMPTY_EXP_FLOOR && de >= -120L && de <= 120L) {
                                    msl_qw4_fast_term_accum_or_repair((bv * zd) * msl_pow2_exact_f32(int(de)), acc[t], need_repair);
                                    seen_nz_mask |= (1u << t);
                                } else {
                                    need_repair = 1u;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (gp.num_col_spikes > 0u) {
            ulong sp_off   = ulong(gp.spikes_offset);
            ulong vals_off = sp_off + scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
            for (uint si = sub4; si < gp.num_col_spikes; si += 4u) {
                uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(si) * 4UL);
                if (cid >= gp.cols) continue;
                ushort vh = msl_qw4_ld_u16(blob, vals_off + (ulong(si) * ulong(gp.rows) + ulong(r)) * 2UL);
                float val = msl_f16_to_f32_finite(vh);
                if (val != 0.0f) {
                    #pragma unroll
                    for (uint t = 0u; t < TCap; ++t) {
                        if (t < t_cnt && s_tmax[t] > SCAR_QW4_EMPTY_EXP_FLOOR) {
                            ulong x_idx = base_s_off + ulong(t) * scr_stride + ulong(cid);
                            float xm = x_col_m[x_idx];
                            if (xm != 0.0f) {
                                int  xe = x_col_e[x_idx];
                                long de = long(xe) - long(s_tmax[t]);
                                if (xe > SCAR_QW4_EMPTY_EXP_FLOOR && de >= -120L && de <= 120L) {
                                    msl_qw4_fast_term_accum_or_repair((val * xm) * msl_pow2_exact_f32(int(de)), acc[t], need_repair);
                                    seen_nz_mask |= (1u << t);
                                } else {
                                    need_repair = 1u;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    uint q4_nz = msl_qw4_q4_or_u32(seen_nz_mask);
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) {
        if (t < t_cnt) { /* TG-uniform guard: skips unused quad shuffles for t >= t_cnt */
            float row_sum = msl_qw4_q4_sum_f32(acc[t]);
            if (sub4 == 0u && r_in) {
                msl_qw4_fast_store_row_or_repair(
                    row_sum, ((q4_nz >> t) & 1u) != 0u, rm_u16, re_i16, out_y + ulong(start_a + t) * y_stride, r, s_tmax[t], need_repair);
            }
        }
    }
}

/* Wave U2 (Pillar U2-A): Cooperative 32-row/TG 2 KiB s_x-broadcast INT4_BLK64 (+INT4_SCAR/COL_SPIKE) small-B GEMM. */
template <bool HasScarOrSp>
inline void msl_qw4_block_gemm_i4_small_b_impl(
    constant ScarGpuBlockGemvParams&   gp,
    device const uchar*                blob,
    device const float*                x_col_m,
    device const int*                  x_col_e,
    device const float*                x_rot,
    device const int*                  tile_e,
    device const float*                z_scar,
    device const int*                  z_e_buf,
    device float*                      out_y,
    constant ScarGpuQw4ElemParams&     ep,
    device atomic_uint*                repair_ind,
    threadgroup int*                   s_tmax,
    threadgroup uint*                  s_sg_ok,
    threadgroup float4*                s_x4,
    uint2                              tg_pos,
    uint2                              num_tgs,
    uint                               tid
) {
    static_assert(SCAR_QW4_SMALL_B_I4_ROWS_PER_TG == 32u, "i4_small_b requires 128 threads / 4 lanes == 32 rows/TG");
    uint sg_id = tid >> 5u;
    uint lane  = tid & 31u;
    uint B     = ep.aux0;
    uint start_a = tg_pos.y * SCAR_QW4_GEMM_TM;
    if (start_a >= B || gp.rows == 0u) return;
    uint t_cnt = min(SCAR_QW4_GEMM_TM, B - start_a);
    uint rep_gy = max(num_tgs.y, 1u);

    bool codec_ok = (ep.mode == 0u) &&
                    (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) &&
                    ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) &&
                    (gp.blocks_per_row > 0u) &&
                    (HasScarOrSp
                        ? (gp.scar_rank <= 64u &&
                           (gp.scar_rank == 0u || ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u)))
                        : (gp.scar_rank == 0u && gp.num_col_spikes == 0u));
    device const ushort* scales_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset));
    device const uchar*  codes_base = blob + ulong(gp.codes_offset);
    if (!codec_ok || !msl_qw4_fast_gemv_grid_fits_u32(
            gp.rows, gp.blocks_per_row, 32UL, num_tgs.x, SCAR_QW4_SMALL_B_I4_ROWS_PER_TG,
            ulong(codes_base), 7UL, ulong(scales_u16), ulong(blob + ulong(gp.deq_offset)),
            0UL, ulong(x_rot), true, ep.dim, false)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    const uint r0_init = tg_pos.x * SCAR_QW4_SMALL_B_I4_ROWS_PER_TG;
    if (r0_init >= gp.rows) return; /* TG-uniform exit before barrier (Law 3) */

    uint tile_w        = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift    = ctz(blks_per_tile);
    uint n_tiles       = (gp.blocks_per_row + blks_per_tile - 1u) >> tile_shift;
    ulong scr_stride   = ulong(ep.dim);
    ulong tile_stride  = ulong(ep.group_dim);
    ulong base_s_off   = ulong(start_a) * scr_stride;
    ulong base_t_off   = ulong(start_a) * tile_stride;

    if (!msl_qw4_small_b_scan_tmax_tg(tile_e, base_t_off, tile_stride, n_tiles, t_cnt, sg_id, lane, s_tmax, s_sg_ok)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    const uint sc_sh    = scar_core_sci2d_scale_shift(gp.subflags2d);
    const ulong y_stride = ulong((ep.aux1 > 0u) ? ep.aux1 : gp.rows);
    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + base_s_off);
    device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.deq_offset));
    device const short*  re_i16 = reinterpret_cast<device const short*>(blob + ulong(gp.deq_offset) + ulong(gp.rows) * 2UL);

    uint need_repair = 0u;
    for (uint r0_tg = r0_init; r0_tg < gp.rows; r0_tg += num_tgs.x * SCAR_QW4_SMALL_B_I4_ROWS_PER_TG) {
        if (t_cnt <= 4u) {
            msl_qw4_small_b_i4_tg_tile<HasScarOrSp, 4u>(
                gp, blob, scales_u16, codes_base, x_col_m, x_col_e, x_rot4, tile_e, z_scar, z_e_buf,
                rm_u16, re_i16, out_y, r0_tg, sc_sh, tile_shift, tid,
                start_a, t_cnt, base_s_off, scr_stride, base_t_off, tile_stride,
                y_stride, s_tmax, s_x4, need_repair);
        } else {
            msl_qw4_small_b_i4_tg_tile<HasScarOrSp, 8u>(
                gp, blob, scales_u16, codes_base, x_col_m, x_col_e, x_rot4, tile_e, z_scar, z_e_buf,
                rm_u16, re_i16, out_y, r0_tg, sc_sh, tile_shift, tid,
                start_a, t_cnt, base_s_off, scr_stride, base_t_off, tile_stride,
                y_stride, s_tmax, s_x4, need_repair);
        }
    }
    if (simd_or(need_repair) != 0u && lane == 0u) {
        msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
    }
}

/* Kernel QW4-2d1 (Wave U2-A): Small-B (2 <= B <= 9) cooperative 32-row/TG pure INT4_BLK64 (r=0, sp=0) GEMM (2 KiB s_x). */
kernel void k_qw4_block_gemm_i4_small_b(
    constant ScarGpuBlockGemvParams&   gp         [[buffer(0)]],
    device const uchar*                blob       [[buffer(1)]],
    device const float*                x_rot      [[buffer(6)]],
    device const int*                  tile_e     [[buffer(7)]],
    device float*                      out_y      [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep         [[buffer(13)]],
    device atomic_uint*                repair_ind [[buffer(20)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    threadgroup int    s_tmax[SCAR_QW4_GEMM_TM];
    threadgroup uint   s_sg_ok[4];
    threadgroup float4 s_x4[SCAR_QW4_GEMM_TM * 16u]; /* 2,048 B */
    msl_qw4_block_gemm_i4_small_b_impl<false>(
        gp, blob, nullptr, nullptr, x_rot, tile_e, nullptr, nullptr,
        out_y, ep, repair_ind, s_tmax, s_sg_ok, s_x4, tg_pos, num_tgs, tid);
}

/* Kernel QW4-2d2 (Wave U2-A): Small-B (2 <= B <= 9) cooperative 32-row/TG INT4_BLK64 + INT4_SCAR + COL_SPIKE_FP16 GEMM. */
kernel void k_qw4_block_gemm_i4_scar_small_b(
    constant ScarGpuBlockGemvParams&   gp         [[buffer(0)]],
    device const uchar*                blob       [[buffer(1)]],
    device const float*                x_col_m    [[buffer(4)]],
    device const int*                  x_col_e    [[buffer(5)]],
    device const float*                x_rot      [[buffer(6)]],
    device const int*                  tile_e     [[buffer(7)]],
    device const float*                z_scar     [[buffer(8)]],
    device const int*                  z_e_buf    [[buffer(9)]],
    device float*                      out_y      [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep         [[buffer(13)]],
    device atomic_uint*                repair_ind [[buffer(20)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    threadgroup int    s_tmax[SCAR_QW4_GEMM_TM];
    threadgroup uint   s_sg_ok[4];
    threadgroup float4 s_x4[SCAR_QW4_GEMM_TM * 16u]; /* 2,048 B */
    msl_qw4_block_gemm_i4_small_b_impl<true>(
        gp, blob, x_col_m, x_col_e, x_rot, tile_e, z_scar, z_e_buf,
        out_y, ep, repair_ind, s_tmax, s_sg_ok, s_x4, tg_pos, num_tgs, tid);
}

/* Wave U2 (Pillar U2-C): Cooperative 16-row/TG (8 lanes/row = 1 octad/lane) 2 KiB s_x-broadcast E8H_12B/14B_PURE
 * grouped-MoE inner driver (16x fewer L2 x_rot reads, direct FP32 RM(1,3) unpack, 0% dead lanes on any bpr!). */
template <uint TCap>
inline void msl_qw4_small_b_e8h_tg_tile(
    device const ushort*   scales_u16,
    device const uchar*    codes_base,
    device const ushort*   shells_u16,
    device const uint2*    orb_u2_lut,
    device const float4*   x_rot4,
    device const int*      tile_e,
    device const ushort*   rm_u16,
    device const short*    re_i16,
    device float*          out_y,
    device const uint*     assign_dst,
    uint                   r0_tg,
    uint                   rows,
    uint                   bpr,
    uint                   sc_sh,
    uint                   tile_shift,
    bool                   is_m9,
    uint                   tid,
    uint                   start_a,
    uint                   t_cnt,
    ulong                  scr_stride_f4,
    ulong                  base_t_off,
    ulong                  tile_stride,
    ulong                  y_stride,
    uint                   ep_mode,
    threadgroup const int* s_tmax,
    threadgroup float4*    s_x4,
    thread uint&           need_repair
) {
    const uint r    = r0_tg + (tid >> 3u); /* 16 rows/TG! */
    const uint oct  = tid & 7u;            /* 8 lanes/row = 1 octad/lane! */
    const bool r_in = (r < rows);
    const ulong row_blk0 = ulong(r) * ulong(bpr);

    float acc[TCap];
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) acc[t] = 0.0f;
    uint seen_nz_mask = 0u;

    for (uint cb = 0u; cb < bpr; ++cb) {
        uint active_mask = msl_qw4_small_b_load_sx_tile_tg<TCap>(
            x_rot4, tile_e, s_tmax, s_x4, cb, cb >> tile_shift, t_cnt, -1,
            scr_stride_f4, base_t_off, tile_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_in && active_mask != 0u) {
            ulong blk = row_blk0 + ulong(cb);
            ushort sh = scales_u16[blk >> sc_sh];
            if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                device const uchar* cp = codes_base + blk * 12UL;
                uint oi = is_m9
                    ? scar_core_e8h10_unpack_oi(uint(cp[oct]), uint(shells_u16[blk]), oct)
                    : uint(cp[oct]);
                if (oi != 0u) {
                    uint h4 = scar_core_e8h_unpack_h4(uint(cp[8u + (oct >> 1u)]), oct);
                    float4 f0, f1;
                    msl_qw4_e8h_u2_unpack_f4(orb_u2_lut[oi], h4, f0, f1);
                    float sc_f = float(as_type<half>(sh));
                    uint  sx_o = oct * 2u;
                    #pragma unroll
                    for (uint t = 0u; t < TCap; ++t) {
                        if (((active_mask >> t) & 1u) != 0u) {
                            threadgroup const float4* xt4 = s_x4 + t * 16u + sx_o;
                            float4 p = fma(f0, xt4[0], f1 * xt4[1]);
                            float pd = (p.x + p.y) + (p.z + p.w);
                            acc[t] = fma(pd, sc_f, acc[t]);
                            seen_nz_mask |= (1u << t);
                        }
                    }
                }
            } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                need_repair = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); /* Law-3 WAR before next cb overwrites s_x4 */
    }

    uint o8_nz = msl_qw4_o8_or_u32(seen_nz_mask);
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) {
        if (t < t_cnt) { /* TG-uniform guard: skips unused octad shuffles for t >= t_cnt */
            float row_sum = msl_qw4_o8_sum_f32(acc[t]);
            if (oct == 0u && r_in) {
                ulong dst_row = (ep_mode == 2u) ? ulong(assign_dst[start_a + t]) : ulong(start_a + t);
                msl_qw4_fast_store_row_or_repair(
                    row_sum, ((o8_nz >> t) & 1u) != 0u, rm_u16, re_i16, out_y + dst_row * y_stride, r, s_tmax[t], need_repair);
            }
        }
    }
}

/* Kernel QW4-2d3 (Wave U2-C): Deduplicated grouped-MoE small-B (1 <= t_cnt <= 8) cooperative 16-row/TG E8H GEMM
 * (2 KiB s_x + 8 KiB L1D uint2 LUT, 8 lanes/row = 1 octad/lane, 16x less L2 x_rot traffic, zero-TG repair). */
kernel void k_qw4_block_gemm_e8h_small_b(
    constant ScarGpuBlockGemvParams&   standalone_gp  [[buffer(0)]],
    device const uchar*                blob_base0     [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots      [[buffer(2)]],
    device const ScarGpuMoeGemmChunk*  chunks         [[buffer(3)]],
    device const float*                x_rot          [[buffer(6)]],
    device const int*                  tile_e         [[buffer(7)]],
    device float*                      out_y          [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep             [[buffer(13)]],
    device const uchar*                blob_base1     [[buffer(14)]],
    device const uchar*                blob_base2     [[buffer(15)]],
    device const uchar*                blob_base3     [[buffer(16)]],
    device const uint*                 assign_dst     [[buffer(17)]],
    device const uint*                 moe_meta       [[buffer(18)]],
    device const uchar*                e8h_packed_raw [[buffer(19)]],
    device atomic_uint*                repair_ind     [[buffer(20)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    static_assert(SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG == 16u, "e8h_small_b requires 128 threads / 8 lanes == 16 rows/TG");
    uint start_a = 0u, t_cnt = 0u;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemm_chunk(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, chunks, assign_dst, moe_meta, ep, tg_pos.y, SCAR_QW4_GEMM_TM,
        start_a, t_cnt, gp);
    if (t_cnt == 0u || gp.rows == 0u) return;

    uint sg_id  = tid >> 5u;
    uint lane   = tid & 31u;
    uint rep_gy = (ep.num_groups != 0u) ? max(moe_meta[1], 1u) : max(num_tgs.y, 1u);
    bool fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
    if (gp.codec_mode != SCAR_SCI2D_CODEC_E8H_12B && gp.codec_mode != SCAR_SCI2D_CODEC_E8H_14B_PURE) {
        bool peer_jrace4 = (ep.mode == 1u || ep.mode == 2u) &&
                           (ep.num_groups != 0u) && (ep.beta != 0.0f) &&
                           (gp.codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) &&
                           fp16_scales && (gp.scar_rank == 0u) && (gp.num_col_spikes == 0u);
        if (!peer_jrace4 && lane == 0u) {
            msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        }
        return;
    }

    const uint r0_init = tg_pos.x * SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG;
    if (r0_init >= gp.rows) return; /* TG-uniform exit before barrier (Law 3) */

    bool is_m9 = (gp.codec_mode == SCAR_SCI2D_CODEC_E8H_14B_PURE);
    device const ushort* scales_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset));
    device const uchar*  codes_base = blob + ulong(gp.codes_offset);
    device const ushort* shells_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset));
    if (!fp16_scales || gp.scar_rank != 0u || gp.num_col_spikes != 0u || gp.blocks_per_row == 0u ||
        !msl_qw4_fast_gemv_grid_fits_u32(
            gp.rows, gp.blocks_per_row, 12UL, num_tgs.x, SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG,
            ulong(codes_base), 1UL, ulong(scales_u16), ulong(blob + ulong(gp.deq_offset)),
            is_m9 ? ulong(shells_u16) : 0UL, ulong(x_rot), true, ep.dim, false)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    uint tile_w        = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift    = ctz(blks_per_tile);
    uint n_tiles       = (gp.blocks_per_row + blks_per_tile - 1u) >> tile_shift;
    ulong scr_stride   = ulong(ep.dim);
    ulong tile_stride  = ulong(ep.group_dim);
    ulong base_s_off   = ulong(start_a) * scr_stride;
    ulong base_t_off   = ulong(start_a) * tile_stride;

    threadgroup int    s_tmax[SCAR_QW4_GEMM_TM];
    threadgroup uint   s_sg_ok[4];
    threadgroup float4 s_x4[SCAR_QW4_GEMM_TM * 16u]; /* 2,048 B */
    if (!msl_qw4_small_b_scan_tmax_tg(tile_e, base_t_off, tile_stride, n_tiles, t_cnt, sg_id, lane, s_tmax, s_sg_ok)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    const uint sc_sh     = scar_core_sci2d_scale_shift(gp.subflags2d);
    const ulong y_stride = ulong((ep.aux1 > 0u) ? ep.aux1 : gp.rows);
    device const uint2*  orb_u2_lut = reinterpret_cast<device const uint2*>(e8h_packed_raw + SCAR_E8H_PACKED_C4_BYTE_OFF)
                                    + (is_m9 ? 0u : SCAR_E8H10_LUT_LEN);
    device const float4* x_rot4 = reinterpret_cast<device const float4*>(x_rot + base_s_off);
    device const ushort* rm_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.deq_offset));
    device const short*  re_i16 = reinterpret_cast<device const short*>(blob + ulong(gp.deq_offset) + ulong(gp.rows) * 2UL);

    uint need_repair = 0u;
    for (uint r0_tg = r0_init; r0_tg < gp.rows; r0_tg += num_tgs.x * SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG) {
        if (t_cnt <= 4u) {
            msl_qw4_small_b_e8h_tg_tile<4u>(
                scales_u16, codes_base, shells_u16, orb_u2_lut, x_rot4, tile_e, rm_u16, re_i16, out_y, assign_dst,
                r0_tg, gp.rows, gp.blocks_per_row, sc_sh, tile_shift, is_m9, tid, start_a, t_cnt,
                scr_stride >> 2, base_t_off, tile_stride, y_stride, ep.mode, s_tmax, s_x4, need_repair);
        } else {
            msl_qw4_small_b_e8h_tg_tile<8u>(
                scales_u16, codes_base, shells_u16, orb_u2_lut, x_rot4, tile_e, rm_u16, re_i16, out_y, assign_dst,
                r0_tg, gp.rows, gp.blocks_per_row, sc_sh, tile_shift, is_m9, tid, start_a, t_cnt,
                scr_stride >> 2, base_t_off, tile_stride, y_stride, ep.mode, s_tmax, s_x4, need_repair);
        }
    }
    if (simd_or(need_repair) != 0u && lane == 0u) {
        msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
    }
}

/* Wave U2 (Pillar U2-C): Cooperative 16-row/TG (8 lanes/row = 1 octad/lane) 5-plane 10 KiB s_x-broadcast
 * JOINT_RACE4_E8 grouped-MoE inner driver (reuses msl_qw4_small_b_load_sx_tile_tg<TCap, 5>, zero og loop!). */
template <uint TCap>
inline void msl_qw4_small_b_jrace4_tg_tile(
    device const ushort*             scales_u16,
    device const uchar*              codes_base,
    device const ushort*             shells_u16,
    threadgroup const Qw4LatLutSmem& s_lut,
    device const float4*             x_rot4,
    device const int*                tile_e,
    device const ushort*             rm_u16,
    device const short*              re_i16,
    device float*                    out_y,
    device const uint*               assign_dst,
    uint                             r0_tg,
    uint                             rows,
    uint                             bpr,
    uint                             sc_sh,
    uint                             tile_shift,
    uint                             tid,
    uint                             start_a,
    uint                             t_cnt,
    ulong                            scr_stride_f4,
    ulong                            twist_pstride_f4,
    ulong                            base_t_off,
    ulong                            tile_stride,
    ulong                            y_stride,
    uint                             ep_mode,
    threadgroup const int*           s_tmax,
    threadgroup float4*              s_x5_4, /* [5 * TCap * 16] = up to 10,240 B */
    thread uint&                     need_repair
) {
    const uint r    = r0_tg + (tid >> 3u); /* 16 rows/TG! */
    const uint g    = tid & 7u;            /* 8 lanes/row = 1 octad/lane! */
    const bool r_in = (r < rows);
    const ulong row_blk0 = ulong(r) * ulong(bpr);

    float acc[TCap];
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) acc[t] = 0.0f;
    uint seen_nz_mask = 0u;

    for (uint cb = 0u; cb < bpr; ++cb) {
        uint active_mask = msl_qw4_small_b_load_sx_tile_tg<TCap, SCAR_TWISTED_E8_XROT_TOTAL_PLANES>(
            x_rot4, tile_e, s_tmax, s_x5_4, cb, cb >> tile_shift, t_cnt, -1,
            scr_stride_f4, base_t_off, tile_stride, tid, twist_pstride_f4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_in && active_mask != 0u) {
            ulong blk = row_blk0 + ulong(cb);
            ushort sh = scales_u16[blk >> sc_sh];
            if (sh >= ushort(SCAR_FP16_NORM_MIN_BITS) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                device const uchar* cp = codes_base + blk * 16UL;
                uchar c1 = cp[g];
                uchar c2 = cp[8u + g];
                if ((c1 | c2) != 0u) {
                    uint  m2   = scar_core_e8_ms_unpack_octad(uint(shells_u16[blk]), g);
                    float sc_f = float(as_type<half>(sh));
                    float4 w1a = (c1 != 0u) ? float4(s_lut.e8_2x[uint(c1) * 2u + 0u]) : float4(0.0f);
                    float4 w1b = (c1 != 0u) ? float4(s_lut.e8_2x[uint(c1) * 2u + 1u]) : float4(0.0f);
                    float4 w2a = (c2 != 0u) ? (float4(s_lut.e8_2x[uint(c2) * 2u + 0u]) * SCAR_TWISTED_E8_RHO1_F32) : float4(0.0f);
                    float4 w2b = (c2 != 0u) ? (float4(s_lut.e8_2x[uint(c2) * 2u + 1u]) * SCAR_TWISTED_E8_RHO1_F32) : float4(0.0f);
                    uint  sx_o = g * 2u;
                    uint  p1_b = m2 * TCap;
                    uint  p2_b = (m2 + 1u) * TCap;
                    #pragma unroll
                    for (uint t = 0u; t < TCap; ++t) {
                        if (((active_mask >> t) & 1u) != 0u) {
                            float pd = 0.0f;
                            if (c1 != 0u) {
                                threadgroup const float4* xt1 = s_x5_4 + (p1_b + t) * 16u + sx_o;
                                float4 p1v = fma(w1a, xt1[0], w1b * xt1[1]);
                                pd += (p1v.x + p1v.y) + (p1v.z + p1v.w);
                            }
                            if (c2 != 0u) {
                                threadgroup const float4* xt2 = s_x5_4 + (p2_b + t) * 16u + sx_o;
                                float4 p2v = fma(w2a, xt2[0], w2b * xt2[1]);
                                pd += (p2v.x + p2v.y) + (p2v.z + p2v.w);
                            }
                            acc[t] = fma(pd, sc_f, acc[t]);
                            seen_nz_mask |= (1u << t);
                        }
                    }
                }
            } else if (sh != ushort(0u) && sh < ushort(SCAR_FP16_EXP_MASK)) {
                need_repair = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); /* Law-3 WAR before next cb overwrites s_x5_4 */
    }

    uint o8_nz = msl_qw4_o8_or_u32(seen_nz_mask);
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) {
        if (t < t_cnt) { /* TG-uniform guard: skips unused octad shuffles for t >= t_cnt */
            float row_sum = msl_qw4_o8_sum_f32(acc[t]);
            if (g == 0u && r_in) {
                ulong dst_row = (ep_mode == 2u) ? ulong(assign_dst[start_a + t]) : ulong(start_a + t);
                msl_qw4_fast_store_row_or_repair(
                    row_sum, ((o8_nz >> t) & 1u) != 0u, rm_u16, re_i16, out_y + dst_row * y_stride, r, s_tmax[t], need_repair);
            }
        }
    }
}

/* Kernel QW4-2d4 (Wave U2-C): Deduplicated grouped-MoE small-B (1 <= t_cnt <= 8) cooperative 16-row/TG JOINT_RACE4_E8 GEMM
 * (10 KiB 5-plane s_x + 2 KiB Qw4LatLutSmem <= 12.3 KiB, 8 lanes/row = 1 octad/lane, twist_cap = max(moe_meta[0], 1u)). */
kernel void k_qw4_block_gemm_jrace4_small_b(
    constant ScarGpuBlockGemvParams&   standalone_gp [[buffer(0)]],
    device const uchar*                blob_base0    [[buffer(1)]],
    device const ScarGpuMoeExpertSlot* moe_slots     [[buffer(2)]],
    device const ScarGpuMoeGemmChunk*  chunks        [[buffer(3)]],
    device const float*                x_rot         [[buffer(6)]],
    device const int*                  tile_e        [[buffer(7)]],
    device const float4*               e8_lut4       [[buffer(10)]],
    device float*                      out_y         [[buffer(12)]],
    constant ScarGpuQw4ElemParams&     ep            [[buffer(13)]],
    device const uchar*                blob_base1    [[buffer(14)]],
    device const uchar*                blob_base2    [[buffer(15)]],
    device const uchar*                blob_base3    [[buffer(16)]],
    device const uint*                 assign_dst    [[buffer(17)]],
    device const uint*                 moe_meta      [[buffer(18)]],
    device atomic_uint*                repair_ind    [[buffer(20)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]]
) {
    static_assert(SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG == 16u, "jrace4_small_b requires 128 threads / 8 lanes == 16 rows/TG");
    uint start_a = 0u, t_cnt = 0u;
    ScarGpuBlockGemvParams gp;
    device const uchar* blob = msl_qw4_resolve_gemm_chunk(
        standalone_gp, blob_base0, blob_base1, blob_base2, blob_base3,
        moe_slots, chunks, assign_dst, moe_meta, ep, tg_pos.y, SCAR_QW4_GEMM_TM,
        start_a, t_cnt, gp);
    if (t_cnt == 0u || gp.rows == 0u) return;

    uint sg_id  = tid >> 5u;
    uint lane   = tid & 31u;
    uint rep_gy = (ep.num_groups != 0u) ? max(moe_meta[1], 1u) : max(num_tgs.y, 1u);
    bool fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u);
    if (gp.codec_mode != SCAR_SCI2D_CODEC_JOINT_RACE4_E8) {
        bool peer_e8h = (ep.mode == 1u || ep.mode == 2u) &&
                        (gp.codec_mode == SCAR_SCI2D_CODEC_E8H_12B || gp.codec_mode == SCAR_SCI2D_CODEC_E8H_14B_PURE) &&
                        fp16_scales && (gp.scar_rank == 0u) && (gp.num_col_spikes == 0u);
        if (!peer_e8h && lane == 0u) {
            msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        }
        return;
    }

    const uint r0_init = tg_pos.x * SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG;
    if (r0_init >= gp.rows) return; /* TG-uniform exit before barriers (Law 3) */

    device const ushort* scales_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.scales_offset));
    device const uchar*  codes_base = blob + ulong(gp.codes_offset);
    device const ushort* shells_u16 = reinterpret_cast<device const ushort*>(blob + ulong(gp.shells_offset));
    bool twist_ok = (ep.beta != 0.0f) &&
                    ((ep.mode == 1u || ep.mode == 2u) && ep.num_groups != 0u && moe_meta[0] >= start_a + t_cnt);
    if (!twist_ok || !fp16_scales || gp.scar_rank != 0u || gp.num_col_spikes != 0u || gp.blocks_per_row == 0u ||
        !msl_qw4_fast_gemv_grid_fits_u32(
            gp.rows, gp.blocks_per_row, 16UL, num_tgs.x, SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG,
            ulong(codes_base), 1UL, ulong(scales_u16), ulong(blob + ulong(gp.deq_offset)),
            ulong(shells_u16), ulong(x_rot), true, ep.dim, false)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    uint tile_w        = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint blks_per_tile = max(tile_w >> 6, 1u);
    uint tile_shift    = ctz(blks_per_tile);
    uint n_tiles       = (gp.blocks_per_row + blks_per_tile - 1u) >> tile_shift;
    ulong scr_stride   = ulong(ep.dim);
    ulong tile_stride  = ulong(ep.group_dim);
    ulong base_s_off   = ulong(start_a) * scr_stride;
    ulong base_t_off   = ulong(start_a) * tile_stride;

    threadgroup int    s_tmax[SCAR_QW4_GEMM_TM];
    threadgroup uint   s_sg_ok[4];
    threadgroup float4 s_x5_4[SCAR_TWISTED_E8_XROT_TOTAL_PLANES * SCAR_QW4_GEMM_TM * 16u]; /* 10,240 B */
    if (!msl_qw4_small_b_scan_tmax_tg(tile_e, base_t_off, tile_stride, n_tiles, t_cnt, sg_id, lane, s_tmax, s_sg_ok)) {
        if (lane == 0u) msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
        return;
    }

    /* Law-3 TG-uniform 2 KiB SRAM LUT init strictly AFTER all TG-uniform early exits! */
    threadgroup Qw4LatLutSmem s_lut;
    msl_qw4_init_lat_lut_smem(SCAR_SCI2D_CODEC_JOINT_RACE4_E8, e8_lut4, nullptr, nullptr, s_lut, tid, 128u);

    const uint sc_sh             = scar_core_sci2d_scale_shift(gp.subflags2d);
    const ulong y_stride         = ulong((ep.aux1 > 0u) ? ep.aux1 : gp.rows);
    const ulong twist_pstride_f4 = (ulong(max(moe_meta[0], 1u)) * scr_stride) >> 2;
    device const float4* x_rot4  = reinterpret_cast<device const float4*>(x_rot + base_s_off);
    device const ushort* rm_u16  = reinterpret_cast<device const ushort*>(blob + ulong(gp.deq_offset));
    device const short*  re_i16  = reinterpret_cast<device const short*>(blob + ulong(gp.deq_offset) + ulong(gp.rows) * 2UL);

    uint need_repair = 0u;
    for (uint r0_tg = r0_init; r0_tg < gp.rows; r0_tg += num_tgs.x * SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG) {
        if (t_cnt <= 4u) {
            msl_qw4_small_b_jrace4_tg_tile<4u>(
                scales_u16, codes_base, shells_u16, s_lut, x_rot4, tile_e, rm_u16, re_i16, out_y, assign_dst,
                r0_tg, gp.rows, gp.blocks_per_row, sc_sh, tile_shift, tid, start_a, t_cnt,
                scr_stride >> 2, twist_pstride_f4, base_t_off, tile_stride, y_stride, ep.mode, s_tmax, s_x5_4, need_repair);
        } else {
            msl_qw4_small_b_jrace4_tg_tile<8u>(
                scales_u16, codes_base, shells_u16, s_lut, x_rot4, tile_e, rm_u16, re_i16, out_y, assign_dst,
                r0_tg, gp.rows, gp.blocks_per_row, sc_sh, tile_shift, tid, start_a, t_cnt,
                scr_stride >> 2, twist_pstride_f4, base_t_off, tile_stride, y_stride, ep.mode, s_tmax, s_x5_4, need_repair);
        }
    }
    if (simd_or(need_repair) != 0u && lane == 0u) {
        msl_qw4_repair_ind_arm_gemm(repair_ind, gp.rows, rep_gy);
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
                        float4 p4 = fma(q3, xr4[3], fma(q2, xr4[2], fma(q1, xr4[1], q0 * xr4[0])));
                        float pd = (p4.x + p4.y) + (p4.z + p4.w);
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
                    msl_qw4_scar_add_term_2e(bv, z_scar[z_idx], z_e_buf[z_idx], lane_m[t], lane_e[t]);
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
                float v = msl_f16_to_f32_finite(vh);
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
/* Wave M5-E DRY: Single-source Law-7 exact 2^E scar+spike SGM epilogue cell fallback
 * shared by both cooperative (k_tot<=16, !done_ok) and unhoisted (k_tot>16) paths.
 * Returns true and writes out_y_val if the cell passes post-scar Holder bounds; false delegates cell to Step C. */
inline bool msl_qw4_sgm_epilogue_scar_2e_cell(
    device const uchar*           blob,
    thread const ScarGpuBlockGemvParams& gp,
    bool                          use_i4_scar,
    ulong                         sp_off,
    ulong                         vals_off,
    device const float*           x_col_m,
    device const int*             x_col_e,
    device const float*           z_scar,
    device const int*             z_e_buf,
    ulong                         base_s_off,
    ulong                         scr_stride,
    uint                          start_a,
    uint                          t_l,
    uint                          r,
    float                         raw_v,
    int                           tmax,
    float                         row_mw,
    float                         row_wsub,
    float                         tok_sub,
    bool                          has_wsub,
    ushort                        rm_h,
    int                           re2,
    thread float&                 out_y_val
) {
    float acc_m = 0.0f;
    int   acc_e = 0;
    if (tmax > SCAR_QW4_EMPTY_EXP_FLOOR && raw_v != 0.0f) {
        uint ru = as_type<uint>(msl_sanitize_f32(raw_v));
        if ((ru & 0x7FFFFFFFu) != 0u) {
            int fe = 0;
            acc_m = msl_frexp_ieee_bits(ru, fe);
            acc_e = scar_core_sat_add_i32(tmax, fe);
        }
    }
    if (gp.scar_rank > 0u) {
        ulong z_base = ulong(start_a + t_l) * 64UL;
        for (uint k = 0u; k < gp.scar_rank; ++k) {
            float bv = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, r, k);
            if (bv == 0.0f) continue;
            float zd = z_scar[z_base + ulong(k)];
            if (zd != 0.0f) {
                msl_qw4_scar_add_term_2e(bv, zd, z_e_buf[z_base + ulong(k)], acc_m, acc_e);
            }
        }
    }
    if (gp.num_col_spikes > 0u) {
        ulong s_t = base_s_off + ulong(t_l) * scr_stride;
        msl_qw4_col_spikes_accum_row_2e(
            blob, sp_off, vals_off, gp.num_col_spikes, gp.rows, gp.cols, r, 0u, 1u,
            x_col_m, x_col_e, s_t, acc_m, acc_e);
    }
    if (row_mw > 0.0f && tmax > SCAR_QW4_EMPTY_EXP_FLOOR) {
        float post_raw = (acc_m != 0.0f)
            ? msl_ldexp_2e_ftz_safe(acc_m, scar_core_sat_add_i32(acc_e, -tmax))
            : 0.0f;
        if (scar_core_qw4_sgm_post_scar_fail_f32(raw_v, post_raw, row_mw, tok_sub) != 0 ||
            (has_wsub && scar_core_qw4_sgm_holder_fail_f32(post_raw, SCAR_QW4_SGM_MAX_XROT_ABS_F32, row_wsub) != 0)) {
            return false;
        }
    }
    out_y_val = (acc_m != 0.0f) ? msl_unscale_row_2e_f32(acc_m, rm_h, re2, acc_e) : 0.0f;
    return true;
}

/* Kernel QW4-2e (Stage 2F-2 / Wave 2J-4 / Wave U2B / Wave U2C-1 / Wave M5-E): Unified Apple7+ simdgroup_matrix<half,8,8>
 * SRAM-Tiled SC2DSCAR v2 Prefill GEMM template (<false> = lean r=0,sp=0 base eliminating scar/spike GPR & I-cache bloat;
 * <true> = full cooperative 64x-reuse scar+spike epilogue + unhoisted fallback for r>0||sp>0).
 * Supports ALL codecs 0..9 (D4_VQ4, GOSSET_E8 [+E8-MS], INT4_BLK64, Twisted-E8 [3..6], E8H [7..9]), FWHT_WIDE,
 * COL_SPIKE_FP16, SCALE_TILE512, AND low-rank scar (2-bit & INT4_SCAR, r <= 64).
 * 64 rows/TG x up to 64 tokens/TG (4 SGs x 32x32 when t_cnt>32, 4x1 16x32 half-skip when t_cnt<=32),
 * <= 21,840 B SRAM (3 TG/core on M2), OUT_STRIDE=68 (0-byte bank-conflict padding), MTLMathModeSafe.
 * Strict Law-7 guarantees: per-token tile_e span<=8, positive-normal FP16 block scale [2^-14..2^12) (INT4) / [2^-12..2^12) (lattice),
 * pre- & post-(scar+spike) per-cell Holder guard (X + rotated-W s_row_wsub) + bijective 0x7FC00000u cold-cell handoff to Step C (0 WAW race!).
 * Buffer slots match k_qw4_block_gemm identically (0..19).
 * Grid = (min((rows+63)/64, 32768), num_chunks, 1), tg_size = 128. */
constexpr constant uint SCAR_MSL_SGM_W_STRIDE   = 72u; /* 64 + 8: 16B-aligned simdgroup_load stride, bank-conflict-free */
constexpr constant uint SCAR_MSL_SGM_OUT_STRIDE = 68u; /* 64 + 4: 16B-aligned simdgroup_store stride, 0-byte padding (17408B <= 18432B) */
union alignas(16) Qw4SgmI4Smem {
    struct {
        half W[SCAR_QW4_SGM_ROWS_PER_TG][SCAR_MSL_SGM_W_STRIDE];
        half X[SCAR_QW4_SGM_TM][SCAR_MSL_SGM_W_STRIDE];
    } wx;
    struct {
        float  out[SCAR_QW4_SGM_ROWS_PER_TG][SCAR_MSL_SGM_OUT_STRIDE]; /* 17,408 B */
        float4 z_sp4[16][4];                                           /*  1,024 B: 16 tokens x 16 pre-scaled scar+spike (0 B extra!) */
    } epi; /* 18,432 B == sizeof(wx) -> 0 B net SRAM growth! */
};
template <bool HasScarOrSp>
struct alignas(16) Qw4SgmTgMem {
    Qw4SgmI4Smem  s_mem;
    Qw4LatLutSmem s_lut;
    int   s_tmax[SCAR_QW4_SGM_TM];
    float s_row_max_w[SCAR_QW4_SGM_ROWS_PER_TG];
    float s_row_wsub[SCAR_QW4_SGM_ROWS_PER_TG];
    float s_tok_sub_abs[SCAR_QW4_SGM_TM];
    uint  s_sp_cid[HasScarOrSp ? 16 : 1];
    uint  s_ep_tok_bad[HasScarOrSp ? 16 : 1];
    uint  s_sg_mask_lo[4];
    uint  s_sg_mask_hi[4];
    uint  s_bad_w[4];
};
static_assert(SCAR_QW4_SGM_ROWS_PER_TG == 64u && SCAR_QW4_SGM_TM == 64u, "k_qw4_block_gemm_i4_sgm requires 64x64 tile");
static_assert(sizeof(Qw4SgmTgMem<true>) <= 21840u,
              "k_qw4_block_gemm_i4_sgm SRAM must stay <= 21840 B (3 TGs/core on M2)");

template <bool HasScarOrSp>
inline void msl_qw4_block_gemm_i4_sgm_impl(
    constant ScarGpuBlockGemvParams&   standalone_gp,
    device const uchar*                blob_base0,
    device const ScarGpuMoeExpertSlot* moe_slots,
    device const ScarGpuMoeGemmChunk*  chunks,
    device const float*                x_col_m,
    device const int*                  x_col_e,
    device const float*                x_rot,
    device const int*                  tile_e,
    device const float*                z_scar,
    device const int*                  z_e_buf,
    device const float*                e8_lut,
    device const float*                d4_lut,
    device float*                      out_y,
    constant ScarGpuQw4ElemParams&     ep,
    device const uchar*                blob_base1,
    device const uchar*                blob_base2,
    device const uchar*                blob_base3,
    device const uint*                 assign_dst,
    device const uint*                 moe_meta,
    device const uint4*                e8h10_lut4,
    threadgroup Qw4SgmTgMem<HasScarOrSp>& tg,
    uint2 tg_pos,
    uint2 num_tgs,
    uint  tid,
    uint2 tg_size2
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

    constexpr uint W_STRIDE   = SCAR_MSL_SGM_W_STRIDE;
    constexpr uint OUT_STRIDE = SCAR_MSL_SGM_OUT_STRIDE;
    threadgroup Qw4SgmI4Smem&  s_mem         = tg.s_mem;
    threadgroup Qw4LatLutSmem& s_lut         = tg.s_lut;
    threadgroup int*           s_tmax        = tg.s_tmax;
    threadgroup float*         s_row_max_w   = tg.s_row_max_w;
    threadgroup float*         s_row_wsub    = tg.s_row_wsub;
    threadgroup float*         s_tok_sub_abs = tg.s_tok_sub_abs;
    threadgroup uint*          s_sp_cid      = tg.s_sp_cid;
    threadgroup uint*          s_ep_tok_bad  = tg.s_ep_tok_bad;
    threadgroup uint*          s_sg_mask_lo  = tg.s_sg_mask_lo;
    threadgroup uint*          s_sg_mask_hi  = tg.s_sg_mask_hi;
    threadgroup uint*          s_bad_w       = tg.s_bad_w;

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
    uint sc_sh      = scar_core_sci2d_scale_shift(gp.subflags2d);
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
                            uint sidx = blk >> sc_sh;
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
                                        if (!has_wsub) {
                                            /* Wave M5-B: 0.0-ULP L1D-resident uint2 (char4x2) E8H unpack + 3-op RM(1,3) sign XOR
                                             * (pointer scoped inside E8H branch -> zero live GPR pressure on INT4/E8/D4/Twisted!). */
                                            device const uint2* orb_u2_lut = reinterpret_cast<device const uint2*>(
                                                reinterpret_cast<device const uchar*>(e8h10_lut4) + SCAR_E8H_PACKED_C4_BYTE_OFF)
                                                + (is_10b ? 0u : SCAR_E8H10_LUT_LEN);
                                            half half_sc = as_type<half>(ushort(sh - 0x0400u));
                                            #pragma unroll
                                            for (uint og = 0u; og < 2u; ++og) {
                                                uint g   = sub4 * 2u + og;
                                                uint lo8 = (uint(orb2) >> (og * 8u)) & 0xFFu;
                                                uint oi  = is_10b ? scar_core_e8h10_unpack_oi(lo8, uint(aux16), g) : lo8;
                                                if (oi == 0u || oi > max_oi) {
                                                    w4[og * 2u + 0u] = half4(0.0h);
                                                    w4[og * 2u + 1u] = half4(0.0h);
                                                } else {
                                                    uint h4 = scar_core_e8h_unpack_h4(uint(hp), og);
                                                    half4 u0, u1;
                                                    msl_qw4_e8h_u2_unpack_h4(orb_u2_lut[oi], h4, half_sc, u0, u1);
                                                    w4[og * 2u + 0u] = u0;
                                                    w4[og * 2u + 1u] = u1;
                                                }
                                            }
                                        } else {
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
                                                    uint rm = scar_core_e8_ms_unpack_octad(uint(aux16), g);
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
                        msl_qw4_sgm_store<4u, 4u, 4u, 4u>(acc, &s_mem.epi.out[0][0], sg_r, sg_t, OUT_STRIDE);
                    } else {
                        msl_qw4_sgm_store<2u, 4u, 4u, 4u>(acc, &s_mem.epi.out[0][0], sg_r, sg_t, OUT_STRIDE);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        /* Wave M5-E: Cooperative 64x-reuse pre-scaled scar+spike epilogue (r+sp <= 16 packed into 1,024 B dead tail of
         * SgmI4Smem.epi.z_sp4[16][4] in 16-token tiles -> 64x fewer global loads & exponent scalings, 4x float4 dot per cell,
         * Law-7 2-tier fallback [local exact 2^E vs Step C QNAN], and observer-gauge invariant post-scar Holder gate!). */
        uint tg_any_cold = 0u;
        if (!all_cold) {
            ulong k_tot64        = HasScarOrSp ? (ulong(gp.scar_rank) + ulong(gp.num_col_spikes)) : 0UL;
            bool has_scar_or_sp  = HasScarOrSp && (k_tot64 > 0UL);
            bool use_coop_ep     = HasScarOrSp && has_scar_or_sp && (k_tot64 <= 16UL);
            uint k_tot           = use_coop_ep ? uint(k_tot64) : 0u;
            uint loc_any_cold    = 0u;
            uint r_l             = tid & 63u;
            uint r               = row0 + r_l;
            float  row_mw        = (r_l < r_cnt) ? s_row_max_w[r_l] : 0.0f;
            float  row_wsub      = (r_l < r_cnt && has_wsub) ? s_row_wsub[r_l] : 0.0f;
            ushort rm_h          = (r_l < r_cnt) ? msl_qw4_ld_u16(blob, deq + ulong(r) * 2UL) : ushort(0u);
            int    re2           = (r_l < r_cnt) ? int(msl_qw4_ld_i16(blob, deq + ulong(gp.rows) * 2UL + ulong(r) * 2UL)) : 0;

            if (HasScarOrSp && use_coop_ep) {
                /* Step E1: TG-uniform load of INT4_SCAR scales (temporarily in z_sp4[0]) & spike cids (1 barrier). */
                threadgroup float* tb_sc_tmp = reinterpret_cast<threadgroup float*>(&s_mem.epi.z_sp4[0][0]);
                if (gp.scar_rank > 0u && use_i4_scar && tid < gp.scar_rank) {
                    ulong tb_bpr    = (ulong(gp.rows) + 63UL) >> 6;
                    ulong tb_sc_off = scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);
                    ulong blk_id    = ulong(tid) * tb_bpr + ulong(row0 >> 6);
                    ushort sc_h     = msl_qw4_ld_u16(blob, ulong(gp.tb_offset) + tb_sc_off + blk_id * 2UL);
                    tb_sc_tmp[tid]  = msl_f16_to_f32_finite(sc_h);
                }
                if (gp.num_col_spikes > 0u && tid < gp.num_col_spikes) {
                    uint cid = msl_qw4_ld_u32(blob, sp_off + ulong(tid) * 4UL);
                    s_sp_cid[tid] = (cid < gp.cols) ? cid : 0xFFFFFFFFu;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* Step E2: Per-row hoist of packed FP32 scar+spike row weights directly into float4 w_ep0..w_ep3
                 * (0 local arrays -> 0 AGX stack spills; exact for all FP16 subnormals & INT4_SCAR!). */
                float4 w_ep0 = float4(0.0f), w_ep1 = float4(0.0f), w_ep2 = float4(0.0f), w_ep3 = float4(0.0f);
                if (r_l < r_cnt) {
                    ulong tb_bpr = (ulong(gp.rows) + 63UL) >> 6;
                    uint  rblk   = r >> 6;
                    uint  rsub   = r & 63u;
                    uint  tb_u32 = 0u;
                    if (gp.scar_rank > 0u && !use_i4_scar) {
                        uint tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                        ulong tb_row = ulong(gp.tb_offset) + ulong(r) * ulong(tb_stride);
                        for (uint bi = 0u; bi < tb_stride; ++bi) {
                            tb_u32 |= (uint(blob[tb_row + ulong(bi)]) << (bi * 8u));
                        }
                    }
                    auto load_ep_w = [&](uint idx) -> float {
                        if (idx < gp.scar_rank) {
                            if (!use_i4_scar) {
                                return scar_core_unpack_ternary_elem(uchar(tb_u32 >> ((idx >> 2u) * 8u)), idx & 3u);
                            }
                            float sc_f = tb_sc_tmp[idx];
                            if (sc_f == 0.0f) return 0.0f;
                            ulong blk_id = ulong(idx) * tb_bpr + ulong(rblk);
                            uchar pk     = blob[ulong(gp.tb_offset) + blk_id * 32UL + ulong(rsub >> 1)];
                            int qv = scar_core_int4_unpack_nibble_i32(((rsub & 1u) != 0u) ? uint(pk >> 4) : uint(pk & 0x0Fu));
                            return float(qv) * sc_f;
                        }
                        if (idx < k_tot) {
                            uint si = idx - gp.scar_rank;
                            if (s_sp_cid[si] == 0xFFFFFFFFu) return 0.0f;
                            ushort vh = msl_qw4_ld_u16(blob, vals_off + (ulong(si) * ulong(gp.rows) + ulong(r)) * 2UL);
                            return msl_f16_to_f32_finite(vh);
                        }
                        return 0.0f;
                    };
                    w_ep0 = float4(load_ep_w(0u),  load_ep_w(1u),  load_ep_w(2u),  load_ep_w(3u));
                    w_ep1 = float4(load_ep_w(4u),  load_ep_w(5u),  load_ep_w(6u),  load_ep_w(7u));
                    if (k_tot > 8u) {
                        w_ep2 = float4(load_ep_w(8u),  load_ep_w(9u),  load_ep_w(10u), load_ep_w(11u));
                        w_ep3 = float4(load_ep_w(12u), load_ep_w(13u), load_ep_w(14u), load_ep_w(15u));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup); /* WAR before z_sp4[0] reuse */

                /* Step E3: TG-uniform 16-token cooperative preload + exact-max vector epilogue (64x reuse across rows!). */
                threadgroup float* z_sp_f = reinterpret_cast<threadgroup float*>(&s_mem.epi.z_sp4[0][0]);
                uint h_lane = tid & 15u;
                for (uint t0 = 0u; t0 < t_cnt; t0 += 16u) {
                    uint dt_cnt = min(16u, t_cnt - t0);
                    /* 16 threads (1 half-warp) per token dt -> 2 passes of 8 tokens for 128 threads */
                    for (uint pass = 0u; pass < 2u; ++pass) {
                        uint dt = pass * 8u + (tid >> 4u);
                        uint t_l = t0 + dt;
                        float val = 0.0f;
                        uint  bad = 0u;
                        if (dt < dt_cnt) {
                            bool tok_cold = (t_l < 32u) ? (((base_cold_lo >> t_l) & 1u) != 0u)
                                                        : (((base_cold_hi >> (t_l - 32u)) & 1u) != 0u);
                            int tmax = s_tmax[t_l];
                            if (tok_cold || tmax <= SCAR_QW4_EMPTY_EXP_FLOOR) {
                                bad = 1u;
                            } else if (h_lane < k_tot) {
                                float vm = 0.0f;
                                int   ve = SCAR_QW4_EMPTY_EXP_SENTINEL;
                                bool  has_src = false;
                                if (h_lane < gp.scar_rank) {
                                    ulong z_idx = ulong(start_a + t_l) * 64UL + ulong(h_lane);
                                    vm = z_scar[z_idx];
                                    ve = z_e_buf[z_idx];
                                    has_src = true;
                                } else {
                                    uint cid = s_sp_cid[h_lane - gp.scar_rank];
                                    if (cid != 0xFFFFFFFFu) {
                                        ulong x_idx = base_s_off + ulong(t_l) * scr_stride + ulong(cid);
                                        vm = x_col_m[x_idx];
                                        ve = x_col_e[x_idx];
                                        has_src = true;
                                    }
                                }
                                if (has_src) {
                                    uint vu = as_type<uint>(vm) & 0x7FFFFFFFu;
                                    if (scar_core_f32_is_fast_normal(vm) == 0) {
                                        bad = 1u;
                                    } else if (vu != 0u) {
                                        long d_e = long(ve) - long(tmax);
                                        if (ve <= SCAR_QW4_EMPTY_EXP_FLOOR || d_e < -40L || d_e > 40L) {
                                            bad = 1u;
                                        } else {
                                            val = vm * msl_pow2_exact_f32(int(d_e));
                                            if (scar_core_f32_is_fast_normal(val) == 0) bad = 1u;
                                        }
                                    }
                                }
                            }
                            z_sp_f[dt * 16u + h_lane] = val;
                        }
                        uint any_bad = msl_qw4_hw16_or_u32(bad);
                        if (h_lane == 0u && dt < dt_cnt) {
                            s_ep_tok_bad[dt] = any_bad;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (r_l < r_cnt) {
                        for (uint dt = (tid >> 6); dt < dt_cnt; dt += 2u) {
                            uint t_l = t0 + dt;
                            bool tok_cold = (t_l < 32u) ? (((base_cold_lo >> t_l) & 1u) != 0u)
                                                        : (((base_cold_hi >> (t_l - 32u)) & 1u) != 0u);
                            if (tok_cold) {
                                s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                                loc_any_cold = 1u;
                                continue;
                            }
                            float raw_v   = s_mem.epi.out[r_l][t_l];
                            float tok_sub = s_tok_sub_abs[t_l];
                            if (!scar_core_isfinite_f32(raw_v)) {
                                s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                                loc_any_cold = 1u;
                                continue;
                            }
                            int   tmax    = s_tmax[t_l];
                            float y_val   = 0.0f;
                            bool  done_ok = false;
                            if (s_ep_tok_bad[dt] == 0u) {
                                uint ru_abs = as_type<uint>(raw_v) & 0x7FFFFFFFu;
                                bool raw_ok = (ru_abs == 0u) ||
                                              (ru_abs >= SCAR_MSL_QW4_FAST_TERM_MIN_BITS && ru_abs <= SCAR_MSL_QW4_FAST_TERM_MAX_BITS);
                                if (raw_ok) {
                                    float4 p0 = w_ep0 * s_mem.epi.z_sp4[dt][0];
                                    float4 p1 = w_ep1 * s_mem.epi.z_sp4[dt][1];
                                    float4 a_max = max(abs(p0), abs(p1));
                                    float  ep_sum = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
                                    if (k_tot > 8u) {
                                        float4 p2 = w_ep2 * s_mem.epi.z_sp4[dt][2];
                                        float4 p3 = w_ep3 * s_mem.epi.z_sp4[dt][3];
                                        a_max = max(a_max, max(abs(p2), abs(p3)));
                                        ep_sum += ((p2.x + p2.y) + (p2.z + p2.w)) + ((p3.x + p3.y) + (p3.z + p3.w));
                                    }
                                    float sum_raw = raw_v + ep_sum;
                                    float max_b   = max(msl_abs_f32(raw_v), max(max(a_max.x, a_max.y), max(a_max.z, a_max.w)));
                                    uint  sum_abs = as_type<uint>(sum_raw) & 0x7FFFFFFFu;
                                    bool  sum_ok  = scar_core_isfinite_f32(sum_raw) &&
                                                    (max_b == 0.0f ||
                                                     (sum_abs >= SCAR_MSL_QW4_FAST_CANCEL_MIN_BITS &&
                                                      msl_abs_f32(sum_raw) >= SCAR_QW4_SGM_POST_SCAR_CANCEL_RATIO_F32 * max_b));
                                    if (sum_ok) {
                                        if (row_mw > 0.0f &&
                                            (scar_core_qw4_sgm_post_scar_fail_f32(raw_v, sum_raw, row_mw, tok_sub) != 0 ||
                                             (has_wsub && scar_core_qw4_sgm_holder_fail_f32(sum_raw, SCAR_QW4_SGM_MAX_XROT_ABS_F32, row_wsub) != 0))) {
                                            s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                                            loc_any_cold = 1u;
                                            continue;
                                        }
                                        if (sum_raw != 0.0f) {
                                            y_val = msl_unscale_row_2e_f32(sum_raw, rm_h, re2, tmax);
                                        }
                                        done_ok = true;
                                    }
                                }
                            }
                            if (!done_ok) {
                                if (!msl_qw4_sgm_epilogue_scar_2e_cell(
                                        blob, gp, use_i4_scar, sp_off, vals_off,
                                        x_col_m, x_col_e, z_scar, z_e_buf, base_s_off, scr_stride,
                                        start_a, t_l, r, raw_v, tmax, row_mw, row_wsub, tok_sub, has_wsub,
                                        rm_h, re2, y_val)) {
                                    s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                                    loc_any_cold = 1u;
                                    continue;
                                }
                            }
                            ulong dst_row = (ep.mode == 2u) ? ulong(assign_dst[start_a + t_l]) : ulong(start_a + t_l);
                            out_y[dst_row * y_stride + ulong(r)] = y_val;
                        }
                    }
                    if (t0 + 16u < t_cnt) {
                        threadgroup_barrier(mem_flags::mem_threadgroup); /* WAR before next 16-token preload */
                    }
                }
            } else if (r_l < r_cnt) {
                /* Pure base (k_tot == 0) OR large unhoisted scar/spike (k_tot > 16) */
                for (uint t_l = (tid >> 6); t_l < t_cnt; t_l += 2u) {
                    bool tok_cold = (t_l < 32u) ? (((base_cold_lo >> t_l) & 1u) != 0u)
                                                : (((base_cold_hi >> (t_l - 32u)) & 1u) != 0u);
                    if (tok_cold) {
                        s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                        loc_any_cold = 1u;
                        continue;
                    }
                    float raw_v   = s_mem.epi.out[r_l][t_l];
                    float tok_sub = s_tok_sub_abs[t_l];
                    int   tmax    = s_tmax[t_l];
                    float y_val   = 0.0f;
                    if (!has_scar_or_sp) {
                        if (scar_core_qw4_sgm_holder_fail_f32(raw_v, row_mw, tok_sub) != 0 ||
                            (has_wsub && scar_core_qw4_sgm_holder_fail_f32(raw_v, SCAR_QW4_SGM_MAX_XROT_ABS_F32, row_wsub) != 0)) {
                            s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                            loc_any_cold = 1u;
                            continue;
                        }
                        if (tmax > SCAR_QW4_EMPTY_EXP_FLOOR && raw_v != 0.0f) {
                            y_val = msl_unscale_row_2e_f32(raw_v, rm_h, re2, tmax);
                        }
                    } else if (HasScarOrSp) {
                        if (!scar_core_isfinite_f32(raw_v) ||
                            !msl_qw4_sgm_epilogue_scar_2e_cell(
                                blob, gp, use_i4_scar, sp_off, vals_off,
                                x_col_m, x_col_e, z_scar, z_e_buf, base_s_off, scr_stride,
                                start_a, t_l, r, raw_v, tmax, row_mw, row_wsub, tok_sub, has_wsub,
                                rm_h, re2, y_val)) {
                            s_mem.epi.out[r_l][t_l] = as_type<float>(SCAR_IEEE_F32_QNAN_BITS);
                            loc_any_cold = 1u;
                            continue;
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
                    bool f0 = (lane < t_cnt) && (as_type<uint>(s_mem.epi.out[r_l][lane]) == SCAR_IEEE_F32_QNAN_BITS);
                    m_lo = simd_or(f0 ? (1u << lane) : 0u);
                    m_hi = 0u;
                    if (has_hi_t) {
                        uint t1 = 32u + lane;
                        bool f1 = (t1 < t_cnt) && (as_type<uint>(s_mem.epi.out[r_l][t1]) == SCAR_IEEE_F32_QNAN_BITS);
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
                        if (HasScarOrSp && gp.scar_rank > 0u) {
                            ulong z_base = ulong(start_a + t) * 64UL;
                            for (uint k = lane; k < gp.scar_rank; k += 32u) {
                                float zd = z_scar[z_base + ulong(k)];
                                if (zd == 0.0f) continue;
                                float bv = msl_qw4_scar_tb_val_f32(blob, &gp, use_i4_scar, r, k);
                                msl_qw4_scar_add_term_2e(bv, zd, z_e_buf[z_base + ulong(k)], lane_m, lane_e);
                            }
                        }
                        if (HasScarOrSp && gp.num_col_spikes > 0u) {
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
    threadgroup Qw4SgmTgMem<true> tg;
    msl_qw4_block_gemm_i4_sgm_impl<true>(
        standalone_gp, blob_base0, moe_slots, chunks, x_col_m, x_col_e, x_rot, tile_e,
        z_scar, z_e_buf, e8_lut, d4_lut, out_y, ep, blob_base1, blob_base2, blob_base3,
        assign_dst, moe_meta, e8h10_lut4, tg, tg_pos, num_tgs, tid, tg_size2);
}

kernel void k_qw4_block_gemm_i4_sgm_base(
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
    threadgroup Qw4SgmTgMem<false> tg;
    msl_qw4_block_gemm_i4_sgm_impl<false>(
        standalone_gp, blob_base0, moe_slots, chunks, x_col_m, x_col_e, x_rot, tile_e,
        z_scar, z_e_buf, e8_lut, d4_lut, out_y, ep, blob_base1, blob_base2, blob_base3,
        assign_dst, moe_meta, e8h10_lut4, tg, tg_pos, num_tgs, tid, tg_size2);
}
#endif

/* Single-source TG-uniform normal-range check on x_in[0..cols-1] shared by k_qw4_raw_f16_gemv & k_qw4_raw_f16_gemv_1tg_row. */
inline bool msl_qw4_raw_f16_x_all_normal_tg(
    device const float4* x_in4,
    uint                 cols,
    threadgroup uint*    s_x_ok,
    uint                 tid,
    uint                 tg_size
) {
    uint sg_id = tid >> 5;
    uint lane  = tid & 31u;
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
    return (all_ok != 0u);
}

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
    bool x_all_normal = use_vec4 && msl_qw4_raw_f16_x_all_normal_tg(x_in4, cols, s_x_ok, tid, tg_size);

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
            float4 fa0 = float4(0.0f), fa1 = float4(0.0f), fa2 = float4(0.0f), fa3 = float4(0.0f);
            for (uint c4 = lane; c4 < n4; c4 += 32u) {
                float4 xv4 = x_in4[c4];
                fa0 = fma(msl_qw4_f16x4_to_f32x4_finite(wr4_0[c4]), xv4, fa0);
                if (has_1) fa1 = fma(msl_qw4_f16x4_to_f32x4_finite(wr4_1[c4]), xv4, fa1);
                if (has_2) fa2 = fma(msl_qw4_f16x4_to_f32x4_finite(wr4_2[c4]), xv4, fa2);
                if (has_3) fa3 = fma(msl_qw4_f16x4_to_f32x4_finite(wr4_3[c4]), xv4, fa3);
            }
            float accs[4] = {
                (fa0.x + fa0.y) + (fa0.z + fa0.w),
                (fa1.x + fa1.y) + (fa1.z + fa1.w),
                (fa2.x + fa2.y) + (fa2.z + fa2.w),
                (fa3.x + fa3.y) + (fa3.z + fa3.w)
            };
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

/* Kernel QW4-3a (Wave M1 / Wave U2-B): 1-TG/(row, token) (256 threads = 8 SGs/row) Raw FP16 GEMV/Small-B GEMM
 * for L2-resident wide-col short-row mats (80x HC_INJECT [4x8192], 40x moe_shared_gate [1x2048]).
 * Grid = (rows, B, 1) preserves 100% backward-compatible B=1 ABI (ep.num_groups == 0u) and per-token Law-7 isolation! */
kernel void k_qw4_raw_f16_gemv_1tg_row(
    device const ushort*           w_f16 [[buffer(0)]],
    device const float*            x_in  [[buffer(1)]],
    device float*                  out_y [[buffer(2)]],
    constant ScarGpuQw4ElemParams& ep    [[buffer(3)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 num_tgs  [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    uint rows = ep.dim;
    uint cols = ep.group_dim;
    const bool is_b1_legacy = (ep.num_groups == 0u);
    const uint B            = is_b1_legacy ? 1u : ep.num_groups;
    if (ep.mode == SCAR_QW4_RAW_ACT_HC4_CONTRACT || tg_pos.x >= rows || tg_pos.y >= B) return;
    uint tg_size   = tg_size2.x;
    uint sg_id     = tid >> 5;
    uint lane      = tid & 31u;
    uint n_sg      = msl_num_simdgroups(tg_size);
    uint use_alpha = ep.aux0 & 1u;
    bool use_vec4  = (is_b1_legacy ? (ep.aux1 != 0u) : ((ep.aux0 & 2u) != 0u)) && ((cols & 3u) == 0u);
    ulong y_stride = ulong((is_b1_legacy || ep.aux1 == 0u) ? rows : ep.aux1);
    device const float*  x_tok  = x_in + ulong(tg_pos.y) * ulong(cols);
    device const float4* x_in4  = reinterpret_cast<device const float4*>(x_tok);
    device float*        y_tok  = out_y + ulong(tg_pos.y) * y_stride;

    threadgroup uint  s_x_ok[32];
    threadgroup float s_sg[32];
    bool x_all_normal = use_vec4 && msl_qw4_raw_f16_x_all_normal_tg(x_in4, cols, s_x_ok, tid, tg_size);

    for (ulong r = ulong(tg_pos.x); r < ulong(rows); r += ulong(num_tgs.x)) {
        if (x_all_normal) {
            device const ushort4* wr4 = reinterpret_cast<device const ushort4*>(w_f16 + r * ulong(cols));
            uint n4 = cols >> 2;
            float4 acc4 = float4(0.0f);
            for (uint c4 = tid; c4 < n4; c4 += tg_size) {
                acc4 = fma(msl_qw4_f16x4_to_f32x4_finite(wr4[c4]), x_in4[c4], acc4);
            }
            float acc  = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            float sg_s = simd_sum(msl_sanitize_f32(acc));
            if (lane == 0u) s_sg[sg_id] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float v = (lane < n_sg) ? s_sg[lane] : 0.0f;
                float sum_s = 0.0f;
                int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
                msl_qw4_raw_f16_vec4_finalize(v, 0.0f, 0, lane, sum_s, row_max_e);
                if (lane == 0u) {
                    y_tok[r] = msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, ep.alpha, ep.mode);
                }
            }
            if (r + ulong(num_tgs.x) < ulong(rows)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (sg_id == 0u) {
            float y_val = msl_qw4_raw_f16_row_exact_2e(
                w_f16 + r * ulong(cols), x_tok, cols, use_alpha, ep.alpha, ep.mode, lane);
            if (lane == 0u) {
                y_tok[r] = y_val;
            }
        }
    }
}

/* Wave U2-B DRY: Zero-spill compile-time unrolled float4 fast_acc4 loop for k_qw4_raw_f16_gemm (0.0-ULP == k_qw4_raw_f16_gemv!). */
template <uint TCap>
inline void msl_qw4_raw_f16_gemm_vec4_fast(
    device const ushort4* wr4,
    device const float*   x_in,
    device float*         out_y,
    uint                  r,
    uint                  cols,
    uint                  b0,
    uint                  t_cnt,
    uint                  lane,
    ulong                 y_stride,
    bool                  use_alpha,
    float                 alpha,
    uint                  ep_mode
) {
    uint n4 = cols >> 2;
    float4 fast_acc4[TCap];
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) fast_acc4[t] = float4(0.0f);
    for (uint c4 = lane; c4 < n4; c4 += 32u) {
        float4 w4 = msl_qw4_f16x4_to_f32x4_finite(wr4[c4]);
        #pragma unroll
        for (uint t = 0u; t < TCap; ++t) {
            if (t < t_cnt) {
                device const float4* xt4 = reinterpret_cast<device const float4*>(x_in + ulong(b0 + t) * ulong(cols));
                fast_acc4[t] = fma(w4, xt4[c4], fast_acc4[t]);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TCap; ++t) {
        if (t < t_cnt) {
            float fa = (fast_acc4[t].x + fast_acc4[t].y) + (fast_acc4[t].z + fast_acc4[t].w);
            float sum_s = 0.0f;
            int   row_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
            msl_qw4_raw_f16_vec4_finalize(fa, 0.0f, 0, lane, sum_s, row_max_e);
            if (lane == 0u) {
                out_y[ulong(b0 + t) * y_stride + ulong(r)] =
                    msl_qw4_raw_f16_epilogue(sum_s, row_max_e, use_alpha, alpha, ep_mode);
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
                if (t_cnt <= 4u) {
                    msl_qw4_raw_f16_gemm_vec4_fast<4u>(wr4, x_in, out_y, r, cols, b0, t_cnt, lane, y_stride, use_alpha, ep.alpha, ep.mode);
                } else {
                    msl_qw4_raw_f16_gemm_vec4_fast<SCAR_QW4_RAW_GEMM_TM>(wr4, x_in, out_y, r, cols, b0, t_cnt, lane, y_stride, use_alpha, ep.alpha, ep.mode);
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
                            if (in_bounds) fast_acc[t] = msl_fma_dot4(w4, xv4, fast_acc[t]);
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
                    s_row_max_w[wr]   = msl_f16_to_f32_finite(ushort(loc_wmax_u));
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

/* Wave M2: Exact IEEE-754 total-order uint key for finite sanitized FP32 (-0.0f == +0.0f; empty sentinel 0u < key(-FLT_MAX)). */
inline uint msl_qw4_f32_total_order_key(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return scar_core_f32_bits_to_total_order(u);
}

/* Kernel QW4-4 (Wave M2): GPU-Only SIMD32 MoE Top-K Routing with Sovereign Tsallis-1.5 Sparse Weights.
 * Grid = (B, 1, 1), tg_size = 32 (0 B SRAM, 0 barriers, AGX-DAZ-immune IEEE-754 total-order tie-break). */
kernel void k_qw4_moe_route_tsallis15(
    constant ScarGpuMoeRouteParams& mp   [[buffer(0)]],
    device const float*             scores [[buffer(1)]],       /* [B * num_experts] */
    device uint*                    out_topk_ids [[buffer(2)]], /* [B * 8] */
    device float*                   out_topk_w   [[buffer(3)]], /* [B * 8] */
    uint batch_b [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_w  [[threads_per_simdgroup]]
) {
    uint E = mp.num_experts;
    uint K = min(mp.top_k, min(E, SCAR_MOE_MAX_TOPK));
    device const float* sc_b = scores + ulong(batch_b) * ulong(E);
    device uint*  ids_b = out_topk_ids + ulong(batch_b) * ulong(SCAR_MOE_MAX_TOPK);
    device float* w_b   = out_topk_w   + ulong(batch_b) * ulong(SCAR_MOE_MAX_TOPK);
    if (K == 0u) {
        if (tid == 0u) {
            for (uint k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
                ids_b[k] = 0u;
                w_b[k]   = 0.0f;
            }
        }
        return;
    }

    uint  top_ids[SCAR_MOE_MAX_TOPK];
    float top_vals[SCAR_MOE_MAX_TOPK];
    if (tid == 0u) {
        for (uint k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
            top_ids[k]  = 0xFFFFFFFFu;
            top_vals[k] = 0.0f;
        }
    }

    if (tg_size >= 32u && simd_w == 32u && E <= 256u) {
        if (tid >= 32u) return;
        uint lane = tid;
        uint lkey[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint e = lane + j * 32u;
            lkey[j] = (e < E) ? msl_qw4_f32_total_order_key(msl_sanitize_f32(sc_b[e])) : 0u;
        }
        uint used_mask = 0u;
        for (uint k = 0u; k < K; ++k) {
            uint bk = 0u;
            uint be = 0xFFFFFFFFu;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if ((used_mask & (1u << j)) == 0u && lkey[j] > bk) {
                    bk = lkey[j];
                    be = lane + j * 32u;
                }
            }
            uint best_key = simd_max(bk);
            uint cand_e   = (be != 0xFFFFFFFFu && bk == best_key) ? be : 0xFFFFFFFFu;
            uint win_e    = simd_min(cand_e);
            if (win_e < E && lane == (win_e & 31u)) {
                used_mask |= (1u << (win_e >> 5u));
            }
            if (lane == 0u) {
                top_ids[k]  = win_e;
                top_vals[k] = as_type<float>(scar_core_total_order_to_f32_bits(best_key));
            }
        }
    } else if (tid == 0u) {
        uint top_keys[SCAR_MOE_MAX_TOPK];
        for (uint k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) top_keys[k] = 0u;
        for (uint e = 0u; e < E; ++e) {
            float sc = msl_sanitize_f32(sc_b[e]);
            uint  kv = msl_qw4_f32_total_order_key(sc);
            if (top_ids[K - 1u] != 0xFFFFFFFFu && kv <= top_keys[K - 1u]) continue;
            for (uint k = 0u; k < K; ++k) {
                if (top_ids[k] == 0xFFFFFFFFu || kv > top_keys[k]) {
                    for (uint j = K - 1u; j > k; --j) {
                        top_keys[j] = top_keys[j - 1u];
                        top_vals[j] = top_vals[j - 1u];
                        top_ids[j]  = top_ids[j - 1u];
                    }
                    top_keys[k] = kv;
                    top_vals[k] = sc;
                    top_ids[k]  = e;
                    break;
                }
            }
        }
    }

    if (tid == 0u) {
        float inv_t_moe = scar_core_tsallis15_simplex_inv_temp_f32(K);
        float top_scaled[SCAR_MOE_MAX_TOPK];
        float top_w[SCAR_MOE_MAX_TOPK];
        for (uint k = 0u; k < K; ++k) {
            ids_b[k]      = (top_ids[k] == 0xFFFFFFFFu) ? 0u : top_ids[k];
            top_scaled[k] = msl_sanitize_f32(top_vals[k] * inv_t_moe);
            top_w[k]      = 0.0f;
        }
        scar_core_tsallis15_probs_small_f32(top_scaled, top_w, int(K));
        for (uint k = 0u; k < K; ++k) {
            w_b[k] = top_w[k];
        }
        for (uint k = K; k < SCAR_MOE_MAX_TOPK; ++k) {
            ids_b[k] = 0u;
            w_b[k]   = 0.0f;
        }
    }
}

/* Kernel QW4-4b (Wave C/B2/2F-3): 100% GPU-Side MoE Group Sort & Indirect Dispatch Builder.
 *   - E <= SCAR_QW4_MOE_COUNT_SORT_MAX_E (1024): O(B*K + E) deterministic counting sort (B <= 2048, A <= 16384).
 *   - E > 1024: Law-3 tg_size-agnostic 1024-element bitonic fallback (B <= 128, A <= 1024, E up to 4M).
 * Emits assign_{eid,tok,dst}, ScarGpuMoeGemmChunk[], moe_meta[2]={total_assign, num_chunks}, and
 * ScarGpuIndirectArgs[6] with all grid dims clamped >= 1u (zero {0,0,0} indirect dispatches!).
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
    device ScarGpuIndirectArgs* ind_args   [[buffer(8)]], /* [SCAR_QW4_MOE_IND_COUNT = 6] */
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

/* Wave M4 DRY: Single-source race-free B=1 DeltaNet Conv1d channel helper (shared by k_qw4_deltanet_conv &
 * k_qw4_deltanet_conv_recur_fused). Past lags k < ck-1 read strictly immutable conv_ring[slot != pos];
 * current tap lag==0 reads qkv_in directly (never reading back conv_ring[pos]); write_ring gates unique Q/K owner TG! */
inline float msl_qw4_deltanet_conv_b1_elem(
    device const float*  qkv_in,
    device const ushort* conv_w,
    device float*        conv_ring,
    uint ch,
    uint qkv_total,
    uint ck,
    uint pos,
    bool write_ring
) {
    float x_cur = msl_sanitize_f32(qkv_in[ulong(ch)]);
    ulong wbase = ulong(ch) * ulong(ck);
    float acc_m = 0.0f;
    int   acc_e = 0;
    for (uint k = 0u; k + 1u < ck; ++k) {
        uint lag  = ck - 1u - k;
        uint slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
        uint wu = as_type<uint>(msl_f16_to_f32_finite(conv_w[wbase + ulong(k)]));
        uint xu = as_type<uint>(msl_sanitize_f32(conv_ring[ulong(slot) * ulong(qkv_total) + ulong(ch)]));
        msl_qw4_fma_2e_bits(wu, xu, acc_m, acc_e);
    }
    {
        uint wu = as_type<uint>(msl_f16_to_f32_finite(conv_w[wbase + ulong(ck - 1u)]));
        msl_qw4_fma_2e_bits(wu, as_type<uint>(x_cur), acc_m, acc_e);
    }
    if (write_ring) {
        conv_ring[ulong(pos) * ulong(qkv_total) + ulong(ch)] = x_cur;
    }
    float acc = msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f);
    return scar_core_c1_x_logistic_f32(acc);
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
        qkv_out[gid] = msl_qw4_deltanet_conv_b1_elem(qkv_in, conv_w, conv_ring, gid, qkv_total, ck, pos, true);
        return;
    }

    if (ck == 4u) {
        float4 w4 = float4(
            msl_f16_to_f32_finite(conv_w[wbase + 0UL]),
            msl_f16_to_f32_finite(conv_w[wbase + 1UL]),
            msl_f16_to_f32_finite(conv_w[wbase + 2UL]),
            msl_f16_to_f32_finite(conv_w[wbase + 3UL])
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
        wu_reg[k]   = as_type<uint>(msl_f16_to_f32_finite(conv_w[wbase + ulong(k)]));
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

/* Wave M2: Componentwise Law-7 float4 sanitizer (NaN -> 0.0f, +-Inf -> +-FLT_MAX; never propagates NaN like clamp). */
inline float4 msl_qw4_sanitize_f32x4(float4 v) {
    return float4(msl_sanitize_f32(v.x), msl_sanitize_f32(v.y),
                  msl_sanitize_f32(v.z), msl_sanitize_f32(v.w));
}

/* Wave M2/M4 DRY: Single-source Register-Resident Coalesced float4 DeltaNet Strictly O(1) Matrix Recurrence
 * (3,968 B <= 4 KiB SRAM -> 8/8 TGs/core, Law-8 packed_float4, zero exp). When FusedConv=true, performs
 * race-free Conv1d + C^1 gate in-register, staging convolved V directly into s_y[256] (0 B extra SRAM!). */
struct MslQw4DnB1Sram {
    float  s_q[SCAR_QW4_DN_B1_MAX_HEAD_DIM]; /* 1024 B */
    float  s_k[SCAR_QW4_DN_B1_MAX_HEAD_DIM]; /* 1024 B */
    float  s_y[SCAR_QW4_DN_B1_MAX_HEAD_DIM]; /* 1024 B (also stages convolved V when FusedConv=true: 0 B extra SRAM!) */
    float  s_red[32];    /*  128 B */
    uint   s_ured[32];   /*  128 B */
    float4 s_red4[4][8]; /*  512 B (4 SGs x 8 col-quads) */
    float4 s_del4[8];    /*  128 B (total = 3,968 B <= 4 KiB -> 8/8 TGs/core!) */
};

template <bool FusedConv>
inline void msl_qw4_deltanet_recur_b1_impl(
    constant ScarGpuDeltaNetStepParams& dp,
    device const float*  qkv_buf,
    device const float*  z_raw,
    device const float*  a_raw,
    device const float*  b_raw,
    device const float*  a_log,
    device const float*  dt_bias,
    device const float*  norm_w,
    device float*        state_s,
    device float*        out_y,
    device const ushort* conv_w_opt,
    device float*        conv_ring_opt,
    threadgroup MslQw4DnB1Sram& sm,
    uint vh,
    uint tid,
    uint tg_size,
    uint simd_w
) {
    uint kd = dp.k_head_dim;
    uint vd = dp.v_head_dim;
    if (vh >= dp.num_v_heads || kd == 0u || kd > SCAR_QW4_DN_B1_MAX_HEAD_DIM ||
        vd == 0u || vd > SCAR_QW4_DN_B1_MAX_HEAD_DIM) return;
    if (FusedConv) {
        if (scar_core_qw4_can_fuse_dn_conv_recur(dp.num_k_heads, dp.num_v_heads, kd, vd, dp.conv_kernel) == 0) return;
    }
    uint group_v = max(dp.num_v_heads / max(dp.num_k_heads, 1u), 1u);
    uint kh = vh / group_v;
    uint q_dim = dp.num_k_heads * kd;

    threadgroup float* s_q    = sm.s_q;
    threadgroup float* s_k    = sm.s_k;
    threadgroup float* s_y    = sm.s_y;
    threadgroup float* s_red  = sm.s_red;
    threadgroup uint*  s_ured = sm.s_ured;

    if (FusedConv) {
        uint ck = min(max(dp.conv_kernel, 1u), SCAR_QW4_DN_B1_MAX_CONV_K);
        uint pos = dp.conv_pos % ck;
        uint qkv_total = 2u * q_dim + dp.num_v_heads * vd;
        bool is_kh_owner = (vh == kh * group_v);
        for (uint i = tid; i < kd; i += tg_size) {
            uint ch_q = kh * kd + i;
            uint ch_k = q_dim + ch_q;
            s_q[i] = msl_qw4_deltanet_conv_b1_elem(qkv_buf, conv_w_opt, conv_ring_opt, ch_q, qkv_total, ck, pos, is_kh_owner);
            s_k[i] = msl_qw4_deltanet_conv_b1_elem(qkv_buf, conv_w_opt, conv_ring_opt, ch_k, qkv_total, ck, pos, is_kh_owner);
        }
        for (uint j = tid; j < vd; j += tg_size) {
            uint ch_v = 2u * q_dim + vh * vd + j;
            s_y[j] = msl_qw4_deltanet_conv_b1_elem(qkv_buf, conv_w_opt, conv_ring_opt, ch_v, qkv_total, ck, pos, true);
        }
    } else {
        for (uint i = tid; i < kd; i += tg_size) {
            s_q[i] = msl_sanitize_f32(qkv_buf[ulong(kh) * ulong(kd) + ulong(i)]);
            s_k[i] = msl_sanitize_f32(qkv_buf[ulong(q_dim) + ulong(kh) * ulong(kd) + ulong(i)]);
        }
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

    device const float* v_head = qkv_buf + ulong(2u * q_dim) + ulong(vh) * ulong(vd);
    device float* S = state_s + ulong(vh) * ulong(kd) * ulong(vd);

    if (kd <= 128u && (vd & 3u) == 0u && tg_size == 128u && simd_w == 32u) {
        /* 100% coalesced 128B/row packed_float4 (4B-aligned, Law-8 airtight) register-resident recurrence (0 B s_S!). */
        device packed_float4* S4 = reinterpret_cast<device packed_float4*>(S);
        uint vd4    = vd >> 2u;
        uint sg_id  = tid >> 5u;
        uint lane   = tid & 31u;
        uint ig     = tid >> 3u;   /* 0..15 row groups */
        uint j4     = tid & 7u;    /* 0..7 coalesced float4 col quads (32 cols/tile) */
        uint sub_ig = lane >> 3u;  /* 0..3 row groups inside SIMDgroup */

        for (uint jt0 = 0u; jt0 < vd4; jt0 += 8u) {
            uint jc4    = jt0 + j4;
            bool col_ok = (jc4 < vd4);
            float4 r_S[8];
            float4 pred_p = float4(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint i = ig + r * 16u;
                if (col_ok && i < kd) {
                    float4 s0 = msl_qw4_sanitize_f32x4(float4(S4[ulong(i) * ulong(vd4) + ulong(jc4)]));
                    float4 sv = msl_qw4_sanitize_f32x4(s0 * alpha);
                    r_S[r] = sv;
                    pred_p = fma(sv, float4(s_k[i]), pred_p);
                } else {
                    r_S[r] = float4(0.0f);
                }
            }
            /* Law-3 uniform in-SIMDgroup collapse across sub_ig=0..3 preserving j4 */
            pred_p += simd_shuffle_xor(pred_p, 8u);
            pred_p += simd_shuffle_xor(pred_p, 16u);
            if (sub_ig == 0u) sm.s_red4[sg_id][j4] = pred_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ig == 0u && col_ok) {
                float4 pred = (sm.s_red4[0][j4] + sm.s_red4[1][j4]) + (sm.s_red4[2][j4] + sm.s_red4[3][j4]);
                uint jb = jc4 * 4u;
                float4 v4 = FusedConv
                    ? float4(s_y[jb + 0u], s_y[jb + 1u], s_y[jb + 2u], s_y[jb + 3u])
                    : msl_qw4_sanitize_f32x4(float4(reinterpret_cast<device const packed_float4*>(v_head)[jc4]));
                sm.s_del4[j4] = (beta > 0.0f)
                    ? msl_qw4_sanitize_f32x4(beta * (v4 - msl_qw4_sanitize_f32x4(pred)))
                    : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 d4 = col_ok ? sm.s_del4[j4] : float4(0.0f);
            float4 y_p = float4(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint i = ig + r * 16u;
                if (col_ok && i < kd) {
                    float4 sv = msl_qw4_sanitize_f32x4(fma(float4(s_k[i]), d4, r_S[r]));
                    S4[ulong(i) * ulong(vd4) + ulong(jc4)] = packed_float4(sv);
                    y_p = fma(sv, float4(s_q[i]), y_p);
                }
            }
            y_p += simd_shuffle_xor(y_p, 8u);
            y_p += simd_shuffle_xor(y_p, 16u);
            if (sub_ig == 0u) sm.s_red4[sg_id][j4] = y_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ig == 0u && col_ok) {
                float4 y4 = msl_qw4_sanitize_f32x4((sm.s_red4[0][j4] + sm.s_red4[1][j4]) + (sm.s_red4[2][j4] + sm.s_red4[3][j4]));
                uint jb = jc4 * 4u;
                s_y[jb + 0u] = y4.x;
                s_y[jb + 1u] = y4.y;
                s_y[jb + 2u] = y4.z;
                s_y[jb + 3u] = y4.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        /* Fallback (2R + 1W, 0 B s_S) for kd in (128, 256], odd vd % 4 != 0, or tg_size != 128. */
        for (uint j = tid; j < vd; j += tg_size) {
            float v_j = FusedConv ? s_y[j] : msl_sanitize_f32(v_head[j]);
            float pred = 0.0f;
            for (uint i = 0u; i < kd; ++i) {
                float sv = msl_sanitize_f32(msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)]) * alpha);
                pred += sv * s_k[i];
            }
            float delta = (beta > 0.0f)
                ? msl_sanitize_f32(beta * (v_j - msl_sanitize_f32(pred)))
                : 0.0f;
            float yv = 0.0f;
            for (uint i = 0u; i < kd; ++i) {
                float sv = msl_sanitize_f32(msl_sanitize_f32(msl_sanitize_f32(S[ulong(i) * ulong(vd) + ulong(j)]) * alpha) + s_k[i] * delta);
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

/* Kernel QW4-5b (Wave M2): Register-Resident Coalesced float4 DeltaNet Strictly O(1) Matrix Recurrence + 2^E RMS Norm + C^1 Gate. */
kernel void k_qw4_deltanet_recur(
    constant ScarGpuDeltaNetStepParams& dp [[buffer(0)]],
    device const float* qkv_conv [[buffer(1)]],
    device const float* z_raw    [[buffer(2)]],
    device const float* a_raw    [[buffer(3)]],
    device const float* b_raw    [[buffer(4)]],
    device const float* a_log    [[buffer(5)]],
    device const float* dt_bias  [[buffer(6)]],
    device const float* norm_w   [[buffer(7)]],
    device float*       state_s  [[buffer(8)]],
    device float*       out_y    [[buffer(9)]],
    uint vh      [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_w  [[threads_per_simdgroup]]
) {
    threadgroup MslQw4DnB1Sram sm;
    msl_qw4_deltanet_recur_b1_impl<false>(
        dp, qkv_conv, z_raw, a_raw, b_raw, a_log, dt_bias, norm_w, state_s, out_y,
        nullptr, nullptr, sm, vh, tid, tg_size, simd_w);
}

/* Kernel QW4-5b2 (Wave M4): Fused B=1 DeltaNet Conv1d + Register-Resident Matrix Recurrence (0 B extra SRAM = 3,968 B, race-free).
 * Caller MUST pass out_y disjoint from qkv_in (e.g. qkv_in=d_work_a, out_y=d_work_e) so sibling TGs never race! */
kernel void k_qw4_deltanet_conv_recur_fused(
    constant ScarGpuDeltaNetStepParams& dp [[buffer(0)]],
    device const float*  qkv_in    [[buffer(1)]],
    device const float*  z_raw     [[buffer(2)]],
    device const float*  a_raw     [[buffer(3)]],
    device const float*  b_raw     [[buffer(4)]],
    device const float*  a_log     [[buffer(5)]],
    device const float*  dt_bias   [[buffer(6)]],
    device const float*  norm_w    [[buffer(7)]],
    device float*        state_s   [[buffer(8)]],
    device float*        out_y     [[buffer(9)]],
    device const ushort* conv_w    [[buffer(10)]],
    device float*        conv_ring [[buffer(11)]],
    uint vh      [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_w  [[threads_per_simdgroup]]
) {
    threadgroup MslQw4DnB1Sram sm;
    msl_qw4_deltanet_recur_b1_impl<true>(
        dp, qkv_in, z_raw, a_raw, b_raw, a_log, dt_bias, norm_w, state_s, out_y,
        conv_w, conv_ring, sm, vh, tid, tg_size, simd_w);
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
        pred_p = msl_qw4_hw16_sum_f32(pred_p);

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
        y_p = msl_qw4_hw16_sum_f32(y_p);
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
 * for Local-16 Pair-Cos, Row-Cos, Verify & Drain. Caller passes fast_scale = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex). */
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
    float fm = msl_f16_to_f32_finite(buf_h[idx]);
    if (fm == 0.0f) return 0.0f;
    return (fast_scale != 0.0f) ? (fm * fast_scale) : msl_ldexp_2e_ftz_safe(fm, ex);
}

/* Wave L1 (L-C) R3 DRY: Single-load Law-7 fail-closed FP32/2^E-FP16 Biorth element loader
 * (halves global memory loads vs separate is_nonfin+load AND catches post-ldexp FP16 decode overflow to Inf!). */
inline bool msl_qw4_biorth_try_load_f32(
    device const float*  buf_f,
    device const ushort* buf_h,
    uint                 m,
    uint                 c,
    uint                 hd,
    bool                 is_bfp16,
    int                  ex,
    float                fast_scale,
    thread float&        out_val
) {
    ulong idx = ulong(m) * ulong(hd) + ulong(c);
    if (!is_bfp16) {
        float v = buf_f[idx];
        if (!scar_core_isfinite_f32(v)) { out_val = 0.0f; return false; }
        out_val = v;
        return true;
    }
    ushort r16 = buf_h[idx];
    if ((r16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK) { out_val = 0.0f; return false; }
    float fm = msl_f16_to_f32_finite(r16);
    if (fm == 0.0f) { out_val = 0.0f; return true; }
    float v = (fast_scale != 0.0f) ? (fm * fast_scale) : msl_ldexp_2e_ftz_safe(fm, ex);
    if (!scar_core_isfinite_f32(v)) { out_val = 0.0f; return false; }
    out_val = v;
    return true;
}

/* Wave L1 (L-C): Single-thread 48-bit DD + exact 2^E unit cosine between two stored Biorth slots on [gram_c0..hd).
 * Returns false on ANY raw NaN/Inf or decode overflow in either slot (fail-closed Law-7). */
inline bool msl_qw4_biorth_pair_cos_thread(
    device const float*  bk_h,
    device const ushort* bk_u16,
    bool                 is_bfp16,
    device const uint*   bke_h,
    uint                 ia,
    uint                 ib,
    uint                 gram_c0,
    uint                 hd,
    thread float&        out_cos
) {
    const uint c0   = (gram_c0 < hd) ? gram_c0 : 0u;
    const int  ex_a = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[ia]) : 0;
    const int  ex_b = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[ib]) : 0;
    const float fs_a = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_a);
    const float fs_b = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_b);
    uint   am_a = 0u, am_b = 0u;
    float2 dot_dd = float2(0.0f, 0.0f);
    float2 sa_dd  = float2(0.0f, 0.0f);
    float2 sb_dd  = float2(0.0f, 0.0f);
    for (uint c = c0; c < hd; ++c) {
        float va = 0.0f, vb = 0.0f;
        if (!msl_qw4_biorth_try_load_f32(bk_h, bk_u16, ia, c, hd, is_bfp16, ex_a, fs_a, va) ||
            !msl_qw4_biorth_try_load_f32(bk_h, bk_u16, ib, c, hd, is_bfp16, ex_b, fs_b, vb)) {
            out_cos = 0.0f;
            return false;
        }
        uint ua = as_type<uint>(va) & 0x7FFFFFFFu;
        uint ub = as_type<uint>(vb) & 0x7FFFFFFFu;
        if (ua > am_a) am_a = ua;
        if (ub > am_b) am_b = ub;
        dot_dd = msl_dd_add(dot_dd, msl_two_prod(va, vb));
        sa_dd  = msl_dd_add(sa_dd,  msl_two_prod(va, va));
        sb_dd  = msl_dd_add(sb_dd,  msl_two_prod(vb, vb));
    }
    if (am_a == 0u || am_b == 0u) {
        out_cos = 0.0f;
        return true;
    }
    bool fast_ok = (am_a >= SCAR_BIORTH_DD_ABS_MIN_BITS && am_a <= SCAR_BIORTH_DD_ABS_MAX_BITS &&
                    am_b >= SCAR_BIORTH_DD_ABS_MIN_BITS && am_b <= SCAR_BIORTH_DD_ABS_MAX_BITS);
    if (!fast_ok) {
        int ea = scar_core_f32_amax_exp_from_bits(am_a);
        int eb = scar_core_f32_amax_exp_from_bits(am_b);
        dot_dd = float2(0.0f, 0.0f);
        sa_dd  = float2(0.0f, 0.0f);
        sb_dd  = float2(0.0f, 0.0f);
        for (uint c = c0; c < hd; ++c) {
            float va = msl_ldexp_2e_ftz_safe(msl_qw4_biorth_load_f32(bk_h, bk_u16, ia, c, hd, is_bfp16, ex_a, fs_a), -ea);
            float vb = msl_ldexp_2e_ftz_safe(msl_qw4_biorth_load_f32(bk_h, bk_u16, ib, c, hd, is_bfp16, ex_b, fs_b), -eb);
            dot_dd = msl_dd_add(dot_dd, msl_two_prod(va, vb));
            sa_dd  = msl_dd_add(sa_dd,  msl_two_prod(va, va));
            sb_dd  = msl_dd_add(sb_dd,  msl_two_prod(vb, vb));
        }
    }
    float s2a = sa_dd.x + sa_dd.y;
    float s2b = sb_dd.x + sb_dd.y;
    if (!(s2a > 0.0f) || !(s2b > 0.0f) || !scar_core_isfinite_f32(s2a) || !scar_core_isfinite_f32(s2b)) {
        out_cos = 0.0f;
        return true;
    }
    float cs = ((dot_dd.x + dot_dd.y) / sqrt(s2a)) / sqrt(s2b);
    if (!scar_core_isfinite_f32(cs)) cs = 0.0f;
    else if (cs >  1.0f) cs =  1.0f;
    else if (cs < -1.0f) cs = -1.0f;
    out_cos = cs;
    return true;
}

/* Wave L1 (L-C) R3: Cooperative TG local k x k (k <= 16) Gram build + in-place Cholesky solve/inv_diag in 1 KiB s_L16
 * (reuses dead s_wp_g[16..31] for yw16 & s_wp_g[32..47] for d16, out_rp in tid==0 register, 18 params, Law-3 uniform!). */
inline void msl_qw4_biorth_local_solve_tg(
    device const float*      bk_h,
    device const ushort*     bk_u16,
    bool                     is_bfp16,
    device const uint*       bke_h,
    threadgroup const uint*  s_ids,
    threadgroup const float* s_gv,
    uint                     ke,
    uint                     gram_c0,
    uint                     hd,
    float                    lam,
    bool                     want_tighten,
    threadgroup float*       s_L16,
    threadgroup float*       s_wp_g,
    threadgroup uint*        s_ured,
    threadgroup uint&        s_ok,
    thread float&            out_rp,
    uint                     tid,
    uint                     tg_size
) {
    if (ke == 0u) {
        if (tid == 0u) { s_ok = 1u; out_rp = 1.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (ke > SCAR_BIORTH_LOCAL_K_MAX) {
        if (tid == 0u) { s_ok = 0u; out_rp = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint local_bad = 0u;
    uint kk = ke * ke;
    for (uint p = tid; p < kk; p += tg_size) {
        uint i = p / ke;
        uint j = p - i * ke;
        if (j <= i) {
            float v = 0.0f;
            if (i == j) {
                v = 1.0f + lam;
            } else if (!msl_qw4_biorth_pair_cos_thread(bk_h, bk_u16, is_bfp16, bke_h, s_ids[i], s_ids[j], gram_c0, hd, v)) {
                local_bad = 1u;
                v = 0.0f;
            }
            s_L16[i * SCAR_BIORTH_LOCAL_K_MAX + j] = v;
        }
    }
    uint any_bad = msl_tg_reduce_max_uint(local_bad, s_ured, tid, tg_size);
    if (tid == 0u) {
        if (any_bad != 0u) {
            s_ok   = 0u;
            out_rp = 0.0f;
        } else {
            threadgroup float* yw16 = s_wp_g + SCAR_BIORTH_LOCAL_K_MAX;
            threadgroup float* d16  = s_wp_g + 2u * SCAR_BIORTH_LOCAL_K_MAX;
            float proj_sq = 0.0f;
            int ok = scar_core_biorth_local_chol_factor_f32(s_L16, ke);
            if (ok != 0) {
                ok = scar_core_biorth_local_chol_solve_f32(s_L16, s_gv, yw16, ke, want_tighten ? 1 : 0, &proj_sq);
            }
            if (ok != 0 && want_tighten) {
                ok = scar_core_biorth_local_chol_inv_diag_f32(s_L16, d16, ke);
            }
            s_ok   = (ok != 0) ? 1u : 0u;
            out_rp = (ok != 0) ? (1.0f - scar_core_clamp_unit_f32(proj_sq)) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

/* Wave M5-F DRY: Single-source coalesced 16-lane half-warp float4 W_fast row dot product
 * shared by msl_qw4_scache_apply_wfast_gist (6c / 6c_chunk) and k_qw4_scache_mh_update (6a).
 * Requires 16B-aligned w_row & x_sub and (sub_d & 3u) == 0u; Law-3 uniform across all 16 lanes of each half-warp. */
template <typename XPtr>
inline void msl_qw4_wfast_hw16_row_dot_f32(
    device const float* w_row,
    XPtr                x_sub,
    uint                n4,
    uint                h_lane,
    bool                c_valid,
    thread float&       out_acc_f,
    thread bool&        out_fast_ok
) {
    float acc_f = 0.0f;
    uint  bad_l = 0u;
    if (c_valid) {
        device const float4* w4p = reinterpret_cast<device const float4*>(w_row);
        for (uint j4 = h_lane; j4 < n4; j4 += 16u) {
            float4 wv = w4p[j4];
            float4 xv = msl_load_aligned_f32x4(x_sub, j4);
            if (!msl_qw4_f32x4_is_fast_normal(wv) || !msl_qw4_f32x4_is_fast_normal(xv)) {
                bad_l = 1u;
            } else {
                acc_f += dot(wv, xv);
            }
        }
    }
    out_acc_f   = msl_qw4_hw16_sum_f32(acc_f);
    out_fast_ok = (msl_qw4_hw16_or_u32(bad_l) == 0u);
}

/* Wave M5-F DRY: Single-source TG-uniform unit-row normalization of k_phase0 into SRAM (s_ku) or device (ku_kv). */
template <bool IsDevice, typename DstPtr>
inline void msl_qw4_scache_unit_k_blocks(
    device const float* k_phase0,
    DstPtr              dst,
    uint                h_kv_sub,
    uint                sub_d,
    uint                kv_dim,
    bool                sg_ok,
    threadgroup float*  s_red,
    threadgroup uint*   s_ured,
    uint                tid,
    uint                tg_size
) {
    constexpr mem_flags mf = IsDevice ? (mem_flags::mem_device | mem_flags::mem_threadgroup) : mem_flags::mem_threadgroup;
    if (sg_ok) {
        uint sg_id = tid >> 5u;
        uint lane  = tid & 31u;
        uint n_sg  = tg_size >> 5u;
        for (uint b = sg_id; b < h_kv_sub; b += n_sg) {
            msl_qw4_simd32_unit_row_2e(k_phase0 + ulong(b) * ulong(sub_d),
                                       dst + ulong(b) * ulong(sub_d), sub_d, lane);
        }
        threadgroup_barrier(mf);
    } else {
        for (uint c = tid; c < kv_dim; c += tg_size) {
            dst[c] = k_phase0[c];
        }
        threadgroup_barrier(mf);
        for (uint b = 0u; b < h_kv_sub; ++b) {
            (void)msl_qw4_unit_row_2e_generic<IsDevice>(dst + ulong(b) * ulong(sub_d), sub_d, s_red, s_ured, tid, tg_size);
        }
    }
}

/* Wave 1A-2 DRY: Exact Law-7 2^E W_fast innovation step sv = lr * (vo - p) and rank-1 AXPY updates
 * shared verbatim by k_qw4_scache_mh_update (6a) and k_qw4_scache_wfast_chunk_rows (6a-2). */
inline float msl_qw4_wfast_sv_2e_f32(float vo_c, float p_s) {
    if (scar_core_f32_is_fast_normal(vo_c) != 0 && scar_core_f32_is_fast_normal(p_s) != 0) {
        return msl_sanitize_f32(SCAR_QW4_WFAST_LR_F32 * (vo_c - p_s));
    }
    float sm = 0.0f;
    int   se = 0;
    msl_qw4_fma_2e_bits(as_type<uint>(SCAR_QW4_WFAST_LR_F32),  as_type<uint>(vo_c), sm, se);
    msl_qw4_fma_2e_bits(as_type<uint>(-SCAR_QW4_WFAST_LR_F32), as_type<uint>(p_s),  sm, se);
    return (sm != 0.0f) ? msl_ldexp_2e_ftz_safe(sm, se) : 0.0f;
}

inline float4 msl_qw4_wfast_axpy_f32x4(float4 wf4, float4 ku4, float alpha_u, float sv_v) {
    if (msl_qw4_f32x4_is_fast_normal(wf4) && msl_qw4_f32x4_is_fast_normal(ku4) &&
        scar_core_f32_is_fast_normal(sv_v) != 0) {
        return msl_qw4_sanitize_f32x4(alpha_u * wf4 + sv_v * ku4);
    }
    float wf_a[4] = { wf4.x, wf4.y, wf4.z, wf4.w };
    float ku_a[4] = { ku4.x, ku4.y, ku4.z, ku4.w };
    float wo_a[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        float wm = 0.0f;
        int   we = 0;
        float wf_s = msl_sanitize_f32(wf_a[k]);
        msl_qw4_fma_2e_bits(as_type<uint>(alpha_u), as_type<uint>(wf_s),    wm, we);
        msl_qw4_fma_2e_bits(as_type<uint>(sv_v),    as_type<uint>(ku_a[k]), wm, we);
        wo_a[k] = (wm != 0.0f) ? msl_ldexp_2e_ftz_safe(wm, we) : 0.0f;
    }
    return float4(wo_a[0], wo_a[1], wo_a[2], wo_a[3]);
}

inline float msl_qw4_wfast_axpy_f32(float wf_v, float ku_v, float alpha_u, float sv_v) {
    float wf_s = msl_sanitize_f32(wf_v);
    if (msl_qw4_f32x4_is_fast_normal(float4(wf_s, sv_v, ku_v, 0.0f))) {
        return msl_sanitize_f32(alpha_u * wf_s + sv_v * ku_v);
    }
    float wm = 0.0f;
    int   we = 0;
    msl_qw4_fma_2e_bits(as_type<uint>(alpha_u), as_type<uint>(wf_s), wm, we);
    msl_qw4_fma_2e_bits(as_type<uint>(sv_v),    as_type<uint>(ku_v), wm, we);
    return (wm != 0.0f) ? msl_ldexp_2e_ftz_safe(wm, we) : 0.0f;
}

/* Wave 1A-2 DRY: Per-KV-head + global 2^E W_fast surprise reduction (fused 3-sum in s_red[0..29]),
 * shared verbatim by monolithic k_qw4_scache_mh_update (6a) and deferred k_qw4_scache_wfast_chunk_surp (6a-3). */
template <bool DirectV>
inline float msl_qw4_scache_compute_surp_tg(
    device const float*      pred_v,
    device const float*      vo_direct,
    bool                     cache_v_sram,
    threadgroup const float* s_ku,
    device const float*      ring_v,
    ulong                    ev_row,
    uint                     hd,
    uint                     rl,
    uint                     gslot,
    bool                     is_fp16,
    device const uint*       ring_attn_q15,
    uint                     kvexp_off,
    uint                     n_kv,
    uint                     kv_dim,
    uint                     amax_u,
    device float*            surp_stash,
    threadgroup float*       s_red,
    threadgroup uint*        s_ured,
    uint                     tid,
    uint                     tg_size
) {
    float surp = 0.0f;
    if (amax_u > 0u) {
        int e_sc = 0;
        (void)msl_frexp_ieee_bits(amax_u, e_sc);
        float err2_tot = 0.0f, vn2_tot = 0.0f, pn2_tot = 0.0f;
        uint n_sg_s = msl_num_simdgroups(tg_size);
        uint sg_s   = tid >> 5u;
        uint ln_s   = tid & 31u;
        for (uint hkv = 0u; hkv < n_kv; ++hkv) {
            uint h_lo = hkv * hd;
            uint h_hi = min(h_lo + hd, kv_dim);
            uint local_ah = 0u;
            for (uint c = h_lo + tid; c < h_hi; c += tg_size) {
                float vo_c = DirectV
                    ? vo_direct[c]
                    : (cache_v_sram ? s_ku[kv_dim + c]
                                    : msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off));
                uint vu = as_type<uint>(vo_c) & 0x7FFFFFFFu;
                uint pu = as_type<uint>(msl_sanitize_f32(pred_v[c])) & 0x7FFFFFFFu;
                if (vu > local_ah) local_ah = vu;
                if (pu > local_ah) local_ah = pu;
            }
            uint amax_h = msl_tg_reduce_max_uint(local_ah, s_ured, tid, tg_size);
            if (amax_h > 0u) {
                int e_h = 0;
                (void)msl_frexp_ieee_bits(amax_h, e_h);
                float err2_hl = 0.0f, vn2_hl = 0.0f, pn2_hl = 0.0f;
                for (uint c = h_lo + tid; c < h_hi; c += tg_size) {
                    float vo_c = DirectV
                        ? vo_direct[c]
                        : (cache_v_sram ? s_ku[kv_dim + c]
                                        : msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off));
                    float vs = msl_ldexp_2e_ftz_safe(vo_c, -e_h);
                    float ps = msl_ldexp_2e_ftz_safe(msl_sanitize_f32(pred_v[c]), -e_h);
                    float ev_s = vs - ps;
                    err2_hl += ev_s * ev_s;
                    vn2_hl  += vs * vs;
                    pn2_hl  += ps * ps;
                }
                float err2_h = 0.0f, vn2_h = 0.0f, pn2_h = 0.0f;
                if (n_sg_s <= 10u) {
                    /* Fused 3-sum 0.0-ULP TG reduction in s_red[0..29] (2 barriers vs 9!). */
                    float se2 = simd_sum(err2_hl);
                    float svn = simd_sum(vn2_hl);
                    float spn = simd_sum(pn2_hl);
                    if (ln_s == 0u) {
                        s_red[sg_s]        = se2;
                        s_red[10u + sg_s]  = svn;
                        s_red[20u + sg_s]  = spn;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint s = 0u; s < n_sg_s; ++s) {
                        err2_h += s_red[s];
                        vn2_h  += s_red[10u + s];
                        pn2_h  += s_red[20u + s];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    err2_h = msl_tg_reduce_sum(err2_hl, s_red, tid, tg_size);
                    vn2_h  = msl_tg_reduce_sum(vn2_hl,  s_red, tid, tg_size);
                    pn2_h  = msl_tg_reduce_sum(pn2_hl,  s_red, tid, tg_size);
                }
                float sh = scar_core_qw4_wfast_surp_2e_f32(err2_h, vn2_h, pn2_h);
                if (tid == 0u) surp_stash[hkv] = sh;
                int d2e = 2 * (e_h - e_sc);
                err2_tot += msl_ldexp_2e_ftz_safe(err2_h, d2e);
                vn2_tot  += msl_ldexp_2e_ftz_safe(vn2_h,  d2e);
                pn2_tot  += msl_ldexp_2e_ftz_safe(pn2_h,  d2e);
            } else {
                if (tid == 0u) surp_stash[hkv] = 0.0f;
            }
        }
        surp = scar_core_qw4_wfast_surp_2e_f32(err2_tot, vn2_tot, pn2_tot);
    } else {
        for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
            surp_stash[hkv] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return surp;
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
    device float*       d_work_sc       [[buffer(10)]], /* [D + 3*kv_in_dim + 2*n_kv + chunk_stash] */
    device uint*        d_sc_meta       [[buffer(11)]], /* [8 + 2*n_kv*kb + ...] */
    device float*       sink_k          [[buffer(12)]], /* [max(sink_len,1) * kv_in_dim] */
    device float*       sink_v          [[buffer(13)]], /* [max(sink_len,1) * kv_in_dim] */
    device uint*        d_sc_dirty_log  [[buffer(14)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
    device uint*        d_intra_q15     [[buffer(15)]], /* Wave 2M-2 dedicated [n_kv * SCAR_QW4_SC_PRE_BLK] intra-chunk Q15 (or dummy) */
    device float*       d_uscar_q       [[buffer(16)]], /* Wave S1 (B1) per-KV-head + V_rem .uscar v2 query buffer [(n_q+1)*D] (or dummy) */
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
    uint t_cnt     = chunk_en ? min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK) : 1u;

    device float* qu_D          = d_work_sc + 0UL;
    device float* k_phase0      = qu_D      + ulong(D);
    device float* ku_kv         = k_phase0  + ulong(kv_dim); /* reused to stash verbatim k_old_rot after W_fast */
    device float* pred          = ku_kv        + ulong(kv_dim); /* reused to stash sanitized v_old after W_fast */
    device float* s_attn_stash  = pred         + ulong(kv_dim); /* [n_kv] precomputed finite s_attn for Kernel 6b */
    device float* surp_stash    = s_attn_stash + ulong(n_kv);   /* [n_kv] per-KV-head WY surprise surp_h for Kernel 6b */

    alignas(16) threadgroup float s_ku[SCAR_QW4_MAX_HEAD_DIM];
    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    threadgroup ulong s_el_attn[32];
    threadgroup uint  s_el_birth[32];
    threadgroup uint  s_el_slot[32];
    threadgroup uint  s_vslot;

    const bool sg_ok         = (tg_size >= 32u) && ((tg_size & 31u) == 0u);
    const bool cache_ku_sram = (kv_dim > 0u) && (kv_dim <= (uint)SCAR_QW4_MAX_HEAD_DIM) &&
                               (ulong(h_kv_sub) * ulong(sub_d) == ulong(kv_dim));
    const bool cache_v_sram  = cache_ku_sram && (ulong(kv_dim) * 2UL <= ulong(SCAR_QW4_MAX_HEAD_DIM)) &&
                               (ulong(n_kv) * ulong(hd) <= ulong(kv_dim));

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
    uint rot_dim   = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    float so2_base = sp.so2_base_freq;
    uint nb        = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint kb        = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint wb_req    = (nb >= 2u) ? scar_core_qw4_bank_cfg_write_bank(sp.bank_cfg) : 0u;
    if (wb_req >= nb) wb_req = 0u;
    bool is_fp16   = (scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags) != 0);
    bool has_tag   = (scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags) != 0);
    bool is_el     = (scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags) != 0);
    int  has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el ? 1 : 0);
    uint birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint tag_off   = scar_core_qw4_ring_aux_tag_off(n_kv, rl, has_birth);
    uint kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag ? 1 : 0);

    ulong chunk_base = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv)) : 0UL;
    ulong rec_stride = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv)) : 0UL;
    bool  defer_wfast = chunk_en &&
                        (scar_core_qw4_bank_ctrl_defer_wfast(sp.bank_ctrl_flags) != 0) &&
                        (scar_core_qw4_can_defer_chunk_wfast(t_cnt, kv_dim, h_kv_sub, sub_d, n_kv, hd) != 0) &&
                        ((ulong(w_fast) & 15UL) == 0UL) &&
                        ((ulong(d_work_sc) & 15UL) == 0UL);
    ulong wf_ku_base = defer_wfast ? ulong(scar_core_qw4_work_sc_wfast_ku_off(D, kv_dim, n_kv)) : 0UL;
    ulong wf_fl_base = defer_wfast ? ulong(scar_core_qw4_work_sc_wfast_flags_off(D, kv_dim, n_kv)) : 0UL;
    uint  wf_kv_str  = defer_wfast ? scar_core_qw4_wfast_kv_stride(kv_dim) : 0u;
    device uint* wfast_flags = defer_wfast ? reinterpret_cast<device uint*>(d_work_sc + wf_fl_base) : nullptr;

    /* Wave S1 (B2): Full-head uniform isotropic W_fast decay (alpha = decay(1/8192); -512 B SRAM, -1 barrier!). */
    const float alpha_u = scar_core_qw4_wfast_alpha_uniform_f32();

    uint any_biorth_evict = 0u;
    uint last_evict_step  = 0u;
    uint last_wb          = wb_req;
    float last_surp       = 0.0f;
    uint evicted          = d_sc_meta[4];
    uint sink_cnt         = min(d_sc_meta[2], sink_len);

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
        uint bsp_off = 0u;
        if (nb >= 2u) {
            bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, wb);
            bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, wb);
            b_off   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
            b_cap   = max(d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF], 1u);
            b_pol   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
            rpos    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
            rval    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
            b_wc    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF];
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
            uint el_n_sg = msl_num_simdgroups(tg_size);
            uint el_sg   = tid >> 5u;
            uint el_lane = tid & 31u;
            uint n_r     = min(el_n_sg, 32u);
            uint tail_len = scar_core_qw4_elastic_tail_len(b_cap);
            uint tail_birth_floor = 0u;
            if (tail_len == 0u || nb <= 1u) {
                tail_birth_floor = scar_core_qw4_elastic_single_bank_floor(cur_step, tail_len);
            } else {
                /* Wave M5-F / Wave 1A-2 exact self-certifying O(1) monotonic elastic floor theorem:
                 * persisted per-(layer,bank) in unused bank_spec word +3 (0 B RAM, 0 ABI). For ANY hint h,
                 * #{s: b_s > h} == tail_len && min{b_s > h} <= cur_step proves min_gt == binary_search 0-bit exact! */
                bool floor_ok = false;
                uint hint_floor = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_EL_FLOOR_OFF];
                if (hint_floor > 0u) {
                    uint l_cnt_gt = 0u;
                    uint l_min_gt = 0xFFFFFFFFu;
                    for (uint s = tid; s < b_cap; s += tg_size) {
                        uint rb = ring_attn_q15[ulong(birth_off) + ulong(b_off + s)];
                        if (rb > hint_floor) {
                            l_cnt_gt++;
                            if (rb < l_min_gt) l_min_gt = rb;
                        }
                    }
                    uint sg_sum = simd_sum(l_cnt_gt);
                    uint sg_min = simd_min(l_min_gt);
                    if (el_lane == 0u && el_sg < 32u) {
                        s_ured[el_sg]     = sg_sum;
                        s_el_birth[el_sg] = sg_min;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cnt_gt = 0u;
                    uint min_gt = 0xFFFFFFFFu;
                    for (uint k = 0u; k < n_r; ++k) {
                        cnt_gt += s_ured[k];
                        if (s_el_birth[k] < min_gt) min_gt = s_el_birth[k];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (cnt_gt == tail_len && min_gt <= cur_step) {
                        tail_birth_floor = min_gt;
                        floor_ok = true;
                    }
                }
                if (!floor_ok) {
                    uint l_min_b = 0xFFFFFFFFu;
                    uint l_max_b = 0u;
                    for (uint s = tid; s < b_cap; s += tg_size) {
                        uint rb = ring_attn_q15[ulong(birth_off) + ulong(b_off + s)];
                        if (rb < l_min_b) l_min_b = rb;
                        if (rb > l_max_b) l_max_b = rb;
                    }
                    uint sg_min = simd_min(l_min_b);
                    uint sg_max = simd_max(l_max_b);
                    if (el_lane == 0u && el_sg < 32u) {
                        s_ured[el_sg]     = sg_min;
                        s_el_birth[el_sg] = sg_max;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint min_b = 0xFFFFFFFFu;
                    uint max_b = 0u;
                    for (uint k = 0u; k < n_r; ++k) {
                        if (s_ured[k] < min_b)     min_b = s_ured[k];
                        if (s_el_birth[k] > max_b) max_b = s_el_birth[k];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint hi = min(max_b, cur_step);
                    uint lo = (tail_len <= b_cap) ? min(min_b, hi) : 0u;
                    if (tail_len < b_cap) {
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
                    }
                    tail_birth_floor = lo;
                }
                if (tid == 0u) d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_EL_FLOOR_OFF] = tail_birth_floor;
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
                for (uint t = 0u; t < n_r; ++t) {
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
                    if (cache_v_sram) {
                        s_ku[kv_dim + c] = msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (rot_dim >= 2u) {
                    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                        msl_qw4_so2_rotate_head_generic(k_phase0 + ulong(hkv) * ulong(hd), rot_dim, evict_step, 1, so2_base, tid, tg_size);
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }

                if (defer_wfast) {
                    /* Wave 1A-2 (6a-1): Stage phase-0 unit keys to 16B-aligned tail in d_work_sc;
                     * defer W_fast matvec/rank-1 update to Multi-TG 6a-2 and surprise/SEMA to 6a-3! */
                    device float* ku_dst = d_work_sc + wf_ku_base + ulong(sb) * ulong(wf_kv_str);
                    msl_qw4_scache_unit_k_blocks<true>(k_phase0, ku_dst, h_kv_sub, sub_d, kv_dim, sg_ok, s_red, s_ured, tid, tg_size);
                    if (tid == 0u) wfast_flags[sb] = 1u;
                } else {
                    if (cache_ku_sram) {
                        msl_qw4_scache_unit_k_blocks<false>(k_phase0, s_ku,  h_kv_sub, sub_d, kv_dim, sg_ok, s_red, s_ured, tid, tg_size);
                    } else {
                        msl_qw4_scache_unit_k_blocks<true>( k_phase0, ku_kv, h_kv_sub, sub_d, kv_dim, sg_ok, s_red, s_ured, tid, tg_size);
                    }

                    /* Wave M5-F: Coalesced 16-lane half-warp float4 W_fast dot (0-duplication single path across all sub_d). */
                    const bool wfast_vec4_ok = sg_ok && ((sub_d & 3u) == 0u) &&
                                               ((ulong(w_fast) & 15UL) == 0UL) &&
                                               (cache_ku_sram || ((ulong(ku_kv) & 15UL) == 0UL));
                    uint local_amax_u = 0u;
                    threadgroup float* s_ku_p = s_ku;
                    auto record_wfast_pred = [&](uint c, ulong w_off, uint k_off, float acc_f, bool fast_ok) {
                        float p_c = 0.0f;
                        uint  ax  = as_type<uint>(acc_f) & 0x7FFFFFFFu;
                        bool  p_fast_ok = fast_ok && (ax == 0u || (ax >= 0x01000000u && ax < 0x7F000000u));
                        if (p_fast_ok) {
                            p_c = msl_sanitize_f32(alpha_u * acc_f);
                        } else {
                            float dm = 0.0f, dummy_f = 0.0f;
                            int   de = 0;
                            bool  dummy_ok = false;
                            if (cache_ku_sram) {
                                msl_qw4_wfast_dot_2e(w_fast + w_off, s_ku_p + k_off, sub_d, dm, de, dummy_ok, dummy_f);
                            } else {
                                msl_qw4_wfast_dot_2e(w_fast + w_off, ku_kv + ulong(k_off), sub_d, dm, de, dummy_ok, dummy_f);
                            }
                            if (dm != 0.0f) {
                                int ae = 0;
                                float am = msl_frexp_ieee_bits(as_type<uint>(alpha_u), ae);
                                p_c = msl_ldexp_2e_ftz_safe(dm * am, scar_core_sat_add_i32(de, ae));
                            }
                        }
                        pred[c] = p_c;
                        float vo_c = cache_v_sram
                            ? s_ku_p[kv_dim + c]
                            : msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                        uint vu = as_type<uint>(vo_c) & 0x7FFFFFFFu;
                        uint pu = as_type<uint>(p_c) & 0x7FFFFFFFu;
                        if (vu > local_amax_u) local_amax_u = vu;
                        if (pu > local_amax_u) local_amax_u = pu;
                    };
                    if (wfast_vec4_ok) {
                        uint h_id    = tid >> 4u;
                        uint h_lane  = tid & 15u;
                        uint n_hw    = tg_size >> 4u;
                        uint n4      = sub_d >> 2u;
                        uint kv_even = (kv_dim + 1u) & ~1u;
                        for (uint c = h_id; c < kv_even; c += n_hw) {
                            bool  c_valid = (c < kv_dim);
                            uint  b       = c_valid ? (c / sub_d) : 0u;
                            uint  i       = c_valid ? (c - b * sub_d) : 0u;
                            ulong w_off   = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
                            uint  k_off   = b * sub_d;
                            float acc_f   = 0.0f;
                            bool  fast_ok = false;
                            if (cache_ku_sram) {
                                msl_qw4_wfast_hw16_row_dot_f32(w_fast + w_off, s_ku + k_off, n4, h_lane, c_valid, acc_f, fast_ok);
                            } else {
                                msl_qw4_wfast_hw16_row_dot_f32(w_fast + w_off, ku_kv + ulong(k_off), n4, h_lane, c_valid, acc_f, fast_ok);
                            }
                            if (c_valid && h_lane == 0u) {
                                record_wfast_pred(c, w_off, k_off, acc_f, fast_ok);
                            }
                        }
                    } else {
                        for (uint c = tid; c < kv_dim; c += tg_size) {
                            uint b = c / sub_d;
                            uint i = c - b * sub_d;
                            ulong w_off = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
                            record_wfast_pred(c, w_off, b * sub_d, 0.0f, false);
                        }
                    }
                    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                    surp = msl_qw4_scache_compute_surp_tg<false>(
                        pred, nullptr, cache_v_sram, s_ku, ring_v, ev_row, hd, rl, gslot, is_fp16,
                        ring_attn_q15, kvexp_off, n_kv, kv_dim, amax_u, surp_stash, s_red, s_ured, tid, tg_size);

                    for (uint c = tid; c < kv_dim; c += tg_size) {
                        float vo_c = cache_v_sram
                            ? s_ku[kv_dim + c]
                            : msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                        pred[c] = msl_qw4_wfast_sv_2e_f32(vo_c, msl_sanitize_f32(pred[c]));
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                    /* Wave S1/M5-F/1A-2: Vectorized float4 (when sub_d%4==0 & 16B-aligned) or scalar W_fast update */
                    if (wfast_vec4_ok) {
                        uint n4_row   = sub_d >> 2u;
                        uint blk_n4   = sub_d * n4_row;
                        bool n4_pow2  = ((n4_row & (n4_row - 1u)) == 0u);
                        uint n4_sh    = n4_pow2 ? ctz(n4_row) : 0u;
                        uint n4_mask  = n4_row - 1u;
                        for (uint b = 0u; b < h_kv_sub; ++b) {
                            uint  base   = b * sub_d;
                            ulong wf_off = ulong(b) * ulong(sub_d) * ulong(sub_d);
                            device float4* w4_blk = reinterpret_cast<device float4*>(w_fast + wf_off);
                            for (uint rem4 = tid; rem4 < blk_n4; rem4 += tg_size) {
                                uint i  = n4_pow2 ? (rem4 >> n4_sh) : (rem4 / n4_row);
                                uint j4 = n4_pow2 ? (rem4 & n4_mask) : (rem4 - i * n4_row);
                                float4 wf4 = w4_blk[rem4];
                                float  sv_v = pred[ulong(base + i)];
                                float4 ku4 = cache_ku_sram
                                    ? msl_load_aligned_f32x4(s_ku + base, j4)
                                    : msl_load_aligned_f32x4(ku_kv + ulong(base), j4);
                                w4_blk[rem4] = msl_qw4_wfast_axpy_f32x4(wf4, ku4, alpha_u, sv_v);
                            }
                        }
                    } else {
                        uint blk_elems_u32 = sub_d * sub_d;
                        bool sub_pow2 = ((sub_d & (sub_d - 1u)) == 0u);
                        uint sub_sh   = sub_pow2 ? ctz(sub_d) : 0u;
                        uint sub_mask = sub_d - 1u;
                        for (uint b = 0u; b < h_kv_sub; ++b) {
                            uint  base   = b * sub_d;
                            ulong wf_off = ulong(b) * ulong(blk_elems_u32);
                            for (uint rem = tid; rem < blk_elems_u32; rem += tg_size) {
                                uint i = sub_pow2 ? (rem >> sub_sh) : (rem / sub_d);
                                uint j = sub_pow2 ? (rem & sub_mask) : (rem - i * sub_d);
                                ulong idx  = wf_off + ulong(rem);
                                float ku_v = cache_ku_sram ? s_ku[base + j] : ku_kv[ulong(base + j)];
                                w_fast[idx] = msl_qw4_wfast_axpy_f32(w_fast[idx], ku_v, alpha_u, pred[ulong(base + i)]);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }

                if (!chunk_en) {
                    /* Single-token handoff: stash verbatim (k_old_rot, v_old, s_attn[hkv]) in FP32 BEFORE Step 3 overwrites ring! */
                    for (uint c = tid; c < kv_dim; c += tg_size) {
                        ku_kv[c] = msl_qw4_ring_load_f32(ring_k, ev_row, c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                        pred[c]  = cache_v_sram
                            ? s_ku[kv_dim + c]
                            : msl_qw4_ring_load_f32(ring_v, ev_row, c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                    }
                    device const uint* birth_ptr = (has_birth != 0) ? (ring_attn_q15 + ulong(birth_off)) : nullptr;
                    for (uint hkv = tid; hkv < n_kv; hkv += tg_size) {
                        device const uint* attn_h = ring_attn_q15 + ulong(hkv) * ulong(rl);
                        uint max_nb = scar_core_qw4_ring_nb_max_q15_u32(attn_h, birth_ptr, b_off, b_cap, vslot, evict_step);
                        s_attn_stash[hkv] = scar_core_qw4_attn_sat_sal_f32(
                            scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb), gqa_rep);
                    }
                } else {
                    /* Wave 2H-2/M5-F Chunked handoff: copy cached v_old -> rec_v BEFORE per-head loop reuses s_ku[0..hd-1]! */
                    ulong rbase = chunk_base + ulong(sb) * rec_stride;
                    device float* rec_ku    = d_work_sc + rbase;
                    device float* rec_v     = rec_ku    + ulong(kv_dim);
                    device uint*  rec_knorm = reinterpret_cast<device uint*>(rec_v + ulong(kv_dim));
                    device float* rec_seff  = reinterpret_cast<device float*>(rec_knorm + ulong(n_kv));
                    device uint*  rec_meta  = reinterpret_cast<device uint*>(rec_seff  + ulong(n_kv));
                    device uint*  rec_estep = rec_meta  + ulong(n_kv);
                    if (cache_v_sram) {
                        for (uint c = tid; c < kv_dim; c += tg_size) {
                            rec_v[ulong(c)] = s_ku[kv_dim + c];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                        uint h_lo = hkv * hd;
                        for (uint c = tid; c < hd; c += tg_size) {
                            s_ku[c] = msl_qw4_ring_load_f32(ring_k, ev_row, h_lo + c, hd, rl, gslot, is_fp16, false, ring_attn_q15, kvexp_off);
                            if (!cache_v_sram) {
                                rec_v[ulong(h_lo + c)] = msl_qw4_ring_load_f32(ring_v, ev_row, h_lo + c, hd, rl, gslot, is_fp16, true, ring_attn_q15, kvexp_off);
                            }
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
                            float sa = 0.0f;
                            uint  bk = 0u;
                            if (kn_u32 != 0u) {
                                device const uint* attn_h    = ring_attn_q15 + ulong(hkv) * ulong(rl);
                                device const uint* birth_ptr = (has_birth != 0) ? (ring_attn_q15 + ulong(birth_off)) : nullptr;
                                uint max_nb = scar_core_qw4_ring_nb_max_q15_u32(attn_h, birth_ptr, b_off, b_cap, vslot, evict_step);
                                sa = scar_core_qw4_attn_sat_sal_f32(
                                    scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb), gqa_rep);
                                bk = bk_routed;
                            }
                            rec_knorm[hkv] = kn_u32;
                            rec_meta[hkv]  = (kn_u32 != 0u) ? scar_core_qw4_chunk_meta_pack_u32(bk) : 0u;
                            if (defer_wfast) {
                                /* Stage sa in rec_seff[hkv]; 6a-3 combines with surp_h and updates SEMA chronologically. */
                                rec_seff[hkv] = sa;
                            } else {
                                uint meta0 = scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb);
                                float prev_e = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                                if (prev_e < 0.0f) prev_e = 0.0f;
                                float s_base = (kn_u32 != 0u)
                                    ? scar_core_qw4_biorth_base_sal_f32(sa, msl_sanitize_f32(surp_stash[hkv]))
                                    : 0.0f;
                                float s_eff = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_e);
                                d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(s_eff);
                                rec_seff[hkv] = s_eff;
                            }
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
            if (defer_wfast && tid == 0u) wfast_flags[sb] = 0u;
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
            if (chunk_en) {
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
    }

    if (tid == 0u) {
        d_sc_meta[2] = sink_cnt;
        d_sc_meta[SCAR_QW4_SC_META_INNOV_IDX]        = as_type<uint>(last_surp);
        d_sc_meta[4]                                 = evicted;
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = any_biorth_evict;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_STEP_IDX]   = last_evict_step;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_BANK_IDX]   = last_wb;
    }

    /* 4. Wave S1 (B1 + R4): Prepare .uscar v2 per-KV-head + V_rem query rows in d_uscar_q & unified qu_D in d_work_sc[0..D-1]. */
    if (!chunk_en && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_QUERY) != 0u && D > 0u) {
        int  per_kv  = scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, D);
        uint rem_dim = scar_core_qw4_uscar_rem_dim(n_kv, hd, D);
        bool q_geom_ok = (per_kv != 0 && (n_q % n_kv) == 0u && ulong(n_q) * ulong(hd) <= ulong(o_in));
        if (q_geom_ok) {
            if (tg_size >= 32u && (tg_size & 31u) == 0u) {
                uint sg_id = tid >> 5u;
                uint lane  = tid & 31u;
                uint n_sg  = tg_size >> 5u;
                for (uint hq = sg_id; hq < n_q; hq += n_sg) {
                    uint hkv = hq / gqa_rep;
                    ulong s0 = ulong(hkv) * ulong(hd);
                    ulong s1 = s0 + ulong(hd);
                    device float* qdst = d_uscar_q + ulong(hq) * ulong(D);
                    if (hkv < n_kv && s1 <= ulong(D)) {
                        device const float* qsrc = q_raw + ulong(hq) * ulong(hd);
                        for (uint c = lane; c < D; c += 32u) {
                            if (ulong(c) < s0 || ulong(c) >= s1) qdst[c] = 0.0f;
                        }
                        msl_qw4_simd32_unit_row_2e(qsrc, qdst + s0, hd, lane);
                    } else {
                        for (uint c = lane; c < D; c += 32u) qdst[c] = 0.0f;
                    }
                }
            } else {
                for (uint hq = 0u; hq < n_q; ++hq) {
                    uint hkv = hq / gqa_rep;
                    ulong s0 = ulong(hkv) * ulong(hd);
                    ulong s1 = s0 + ulong(hd);
                    device float* qdst = d_uscar_q + ulong(hq) * ulong(D);
                    if (hkv < n_kv && s1 <= ulong(D)) {
                        device const float* qsrc = q_raw + ulong(hq) * ulong(hd);
                        for (uint c = tid; c < D; c += tg_size) {
                            qdst[c] = (ulong(c) >= s0 && ulong(c) < s1) ? msl_sanitize_f32(qsrc[ulong(c) - s0]) : 0.0f;
                        }
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        (void)msl_qw4_unit_row_2e_generic<true>(qdst + s0, hd, s_red, s_ured, tid, tg_size);
                    } else {
                        for (uint c = tid; c < D; c += tg_size) qdst[c] = 0.0f;
                    }
                }
            }
        }
        uint q_fold = scar_core_qw4_uscar_q_fold(o_in, D);
        for (uint c = tid; c < D; c += tg_size) {
            qu_D[c] = scar_core_qw4_uscar_fold_coord_2e_f32(q_raw, c, D, o_in, n_kv, hd, q_fold);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (per_kv != 0 && rem_dim > 0u) {
            ulong k_out = ulong(n_kv) * ulong(hd);
            (void)msl_qw4_unit_row_2e_generic<true>(qu_D + k_out, rem_dim, s_red, s_ured, tid, tg_size);
        } else {
            (void)msl_qw4_unit_row_2e_generic<true>(qu_D, D, s_red, s_ured, tid, tg_size);
        }
        if (q_geom_ok && rem_dim > 0u) {
            device float* qrem = d_uscar_q + ulong(n_q) * ulong(D);
            for (uint c = tid; c < D; c += tg_size) {
                qrem[c] = qu_D[c];
            }
        }
    }
}

/* Kernel QW4-6a-2: Wave 1A-2 Multi-TG Register-Resident Row-Sharded Chunk W_fast Update (0.0-ULP bit-exact!).
 * Grid = (h_kv_sub, (sub_d + 7) / 8, 1), tg_size = 128 (8 x 16-lane half-warps = 8 rows/TG, 0 B TG SRAM, 0 TG barriers!).
 * Loads each row W_b[i, 0..sub_d-1] ONCE into float4 w[4], runs exact 16-lane hw16 FP32 tree across sb=0..t_cnt-1
 * (matching msl_qw4_wfast_hw16_row_dot_f32 bit-for-bit, with live-register spill Law-7 2^E fallback), and stores ONCE. */
kernel void k_qw4_scache_wfast_chunk_rows(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device float*       w_fast          [[buffer(1)]],
    device float*       d_work_sc       [[buffer(2)]],
    device const uint*  d_sc_meta       [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    if (scar_core_qw4_sc_pre_ctrl_chunk(sp.bank_ctrl_flags) == 0 ||
        scar_core_qw4_bank_ctrl_defer_wfast(sp.bank_ctrl_flags) == 0 ||
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] == 0u) {
        return;
    }
    uint D        = sp.d_model;
    uint kv_dim   = sp.kv_in_dim;
    uint hd       = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_kv     = max(sp.n_kv_heads, 1u);
    uint sub_d    = max(sp.sub_d, 1u);
    uint h_kv_sub = max(sp.h_kv_sub, 1u);
    uint t_cnt    = min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK);
    if (scar_core_qw4_can_defer_chunk_wfast(t_cnt, kv_dim, h_kv_sub, sub_d, n_kv, hd) == 0 ||
        ((ulong(w_fast) & 15UL) != 0UL) ||
        ((ulong(d_work_sc) & 15UL) != 0UL)) {
        return;
    }

    uint b       = tg_pos.x;
    uint h_id    = tid >> 4u;
    uint h_lane  = tid & 15u;
    uint sg_row0 = tg_pos.y * (uint)SCAR_QW4_WFAST_ROWS_PER_TG + ((tid >> 5u) << 1u);
    if (b >= h_kv_sub || sg_row0 >= sub_d) return;

    /* sub_d % 4 == 0 (enforced by can_defer_chunk_wfast) and sg_row0 is even => i = sg_row0 + (0|1) < sub_d always! */
    uint i         = tg_pos.y * (uint)SCAR_QW4_WFAST_ROWS_PER_TG + h_id;
    uint c         = b * sub_d + i;
    uint n4        = sub_d >> 2u; /* 1..64 */

    ulong chunk_base = ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv));
    ulong rec_stride = ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv));
    ulong wf_ku_base = ulong(scar_core_qw4_work_sc_wfast_ku_off(D, kv_dim, n_kv));
    ulong wf_pr_base = ulong(scar_core_qw4_work_sc_wfast_pred_off(D, kv_dim, n_kv));
    ulong wf_fl_base = ulong(scar_core_qw4_work_sc_wfast_flags_off(D, kv_dim, n_kv));
    uint  wf_kv_str  = scar_core_qw4_wfast_kv_stride(kv_dim);
    device const uint* wfast_flags = reinterpret_cast<device const uint*>(d_work_sc + wf_fl_base);

    ulong w_off = ulong(b) * ulong(sub_d) * ulong(sub_d) + ulong(i) * ulong(sub_d);
    device float*  w_row  = w_fast + w_off;
    device float4* w4_row = reinterpret_cast<device float4*>(w_row);

    float4 w_reg[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint j4 = h_lane + (k << 4u);
        w_reg[k] = (j4 < n4) ? w4_row[j4] : float4(0.0f);
    }

    const float alpha_u = scar_core_qw4_wfast_alpha_uniform_f32();
    const ushort hw_root = ushort(tid & 16u);

    for (uint sb = 0u; sb < t_cnt; ++sb) {
        if (wfast_flags[sb] == 0u) continue;

        device const float*  ku_b  = d_work_sc + wf_ku_base + ulong(sb) * ulong(wf_kv_str) + ulong(b * sub_d);
        device const float4* ku4_b = reinterpret_cast<device const float4*>(ku_b);

        float4 k_reg[4];
        float  acc_f = 0.0f;
        uint   bad_l = 0u;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint j4 = h_lane + (k << 4u);
            if (j4 < n4) {
                float4 kv = ku4_b[j4];
                k_reg[k] = kv;
                if (!msl_qw4_f32x4_is_fast_normal(w_reg[k]) || !msl_qw4_f32x4_is_fast_normal(kv)) {
                    bad_l = 1u;
                } else {
                    acc_f += dot(w_reg[k], kv);
                }
            } else {
                k_reg[k] = float4(0.0f);
            }
        }
        acc_f = msl_qw4_hw16_sum_f32(acc_f);
        bool fast_ok = (msl_qw4_hw16_or_u32(bad_l) == 0u);
        uint ax = as_type<uint>(acc_f) & 0x7FFFFFFFu;
        bool p_fast_ok = fast_ok && (ax == 0u || (ax >= 0x01000000u && ax < 0x7F000000u));
        bool need_2e   = !p_fast_ok;

        float p_c = 0.0f;
        if (p_fast_ok) {
            p_c = msl_sanitize_f32(alpha_u * acc_f);
        }
        /* Law-3 SIMDgroup-uniform cold Law-7 2^E fallback: spill live registers to exclusive w_row first! */
        if (simd_any(need_2e)) {
            if (need_2e) {
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint j4 = h_lane + (k << 4u);
                    if (j4 < n4) w4_row[j4] = w_reg[k];
                }
            }
            simdgroup_barrier(mem_flags::mem_device);
            if (need_2e && h_lane == 0u) {
                float dm = 0.0f, dummy_f = 0.0f;
                int   de = 0;
                bool  dummy_ok = false;
                msl_qw4_wfast_dot_2e(w_row, ku_b, sub_d, dm, de, dummy_ok, dummy_f);
                if (dm != 0.0f) {
                    int ae = 0;
                    float am = msl_frexp_ieee_bits(as_type<uint>(alpha_u), ae);
                    p_c = msl_ldexp_2e_ftz_safe(dm * am, scar_core_sat_add_i32(de, ae));
                }
            }
            simdgroup_barrier(mem_flags::mem_device);
        }

        float sv_v = 0.0f;
        if (h_lane == 0u) {
            d_work_sc[wf_pr_base + ulong(sb) * ulong(wf_kv_str) + ulong(c)] = p_c;
            device const float* rec_v = d_work_sc + chunk_base + ulong(sb) * rec_stride + ulong(kv_dim);
            sv_v = msl_qw4_wfast_sv_2e_f32(rec_v[ulong(c)], msl_sanitize_f32(p_c));
        }
        sv_v = simd_shuffle(sv_v, hw_root);

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint j4 = h_lane + (k << 4u);
            if (j4 < n4) {
                w_reg[k] = msl_qw4_wfast_axpy_f32x4(w_reg[k], k_reg[k], alpha_u, sv_v);
            }
        }
    }

    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint j4 = h_lane + (k << 4u);
        if (j4 < n4) w4_row[j4] = w_reg[k];
    }
}

/* Kernel QW4-6a-3: Wave 1A-2 Deferred Chunk W_fast Surprise & Chronological SEMA Finalizer (0.0-ULP bit-exact!).
 * Grid = (1, 1, 1), tg_size = 256 (0 W_fast DRAM reads; reuses msl_qw4_scache_compute_surp_tg verbatim!). */
kernel void k_qw4_scache_wfast_chunk_surp(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device float*       d_work_sc       [[buffer(1)]],
    device uint*        d_sc_meta       [[buffer(2)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (scar_core_qw4_sc_pre_ctrl_chunk(sp.bank_ctrl_flags) == 0 ||
        scar_core_qw4_bank_ctrl_defer_wfast(sp.bank_ctrl_flags) == 0 ||
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] == 0u) {
        return;
    }
    uint D        = sp.d_model;
    uint kv_dim   = sp.kv_in_dim;
    uint hd       = min(max(sp.head_dim, 1u), (uint)SCAR_QW4_MAX_HEAD_DIM);
    uint n_kv     = max(sp.n_kv_heads, 1u);
    uint sub_d    = max(sp.sub_d, 1u);
    uint h_kv_sub = max(sp.h_kv_sub, 1u);
    uint kb       = min(max(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), (uint)SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint t_cnt    = min(max(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), 1u), (uint)SCAR_QW4_SC_PRE_BLK);
    if (scar_core_qw4_can_defer_chunk_wfast(t_cnt, kv_dim, h_kv_sub, sub_d, n_kv, hd) == 0 ||
        ((ulong(d_work_sc) & 15UL) != 0UL)) {
        return;
    }

    device float* surp_stash = d_work_sc + ulong(D) + 3UL * ulong(kv_dim) + ulong(n_kv);
    ulong chunk_base = ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv));
    ulong rec_stride = ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv));
    ulong wf_pr_base = ulong(scar_core_qw4_work_sc_wfast_pred_off(D, kv_dim, n_kv));
    ulong wf_fl_base = ulong(scar_core_qw4_work_sc_wfast_flags_off(D, kv_dim, n_kv));
    uint  wf_kv_str  = scar_core_qw4_wfast_kv_stride(kv_dim);
    device const uint* wfast_flags = reinterpret_cast<device const uint*>(d_work_sc + wf_fl_base);

    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    float last_surp = 0.0f;

    for (uint sb = 0u; sb < t_cnt; ++sb) {
        if (wfast_flags[sb] == 0u) {
            last_surp = 0.0f;
            continue;
        }
        ulong rbase = chunk_base + ulong(sb) * rec_stride;
        device const float* rec_v     = d_work_sc + rbase + ulong(kv_dim);
        device const uint*  rec_knorm = reinterpret_cast<device const uint*>(d_work_sc + rbase + 2UL * ulong(kv_dim));
        device float*       rec_seff  = d_work_sc + rbase + 2UL * ulong(kv_dim) + ulong(n_kv);
        device const float* pred_sb   = d_work_sc + wf_pr_base + ulong(sb) * ulong(wf_kv_str);

        uint local_amax_u = 0u;
        for (uint c = tid; c < kv_dim; c += tg_size) {
            uint vu = as_type<uint>(rec_v[c]) & 0x7FFFFFFFu;
            uint pu = as_type<uint>(pred_sb[c]) & 0x7FFFFFFFu;
            if (vu > local_amax_u) local_amax_u = vu;
            if (pu > local_amax_u) local_amax_u = pu;
        }
        uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);

        float surp = msl_qw4_scache_compute_surp_tg<true>(
            pred_sb, rec_v, false, nullptr, nullptr, 0UL, hd, 1u, 0u, false,
            nullptr, 0u, n_kv, kv_dim, amax_u, surp_stash, s_red, s_ured, tid, tg_size);

        if (tid == 0u) {
            for (uint hkv = 0u; hkv < n_kv; ++hkv) {
                uint  meta0  = scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb);
                float prev_e = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                if (prev_e < 0.0f) prev_e = 0.0f;
                uint  kn_u32 = rec_knorm[hkv];
                float sa     = rec_seff[hkv];
                float s_base = (kn_u32 != 0u)
                    ? scar_core_qw4_biorth_base_sal_f32(sa, msl_sanitize_f32(surp_stash[hkv]))
                    : 0.0f;
                float s_eff = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_e);
                d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(s_eff);
                rec_seff[hkv] = s_eff;
            }
        }
        last_surp = surp;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        d_sc_meta[SCAR_QW4_SC_META_INNOV_IDX] = as_type<uint>(last_surp);
    }
}

/* Wave L1 (L-C) DRY: Compact 24-byte per-SIMDgroup scan summary POD (packs 6 arrays into 1 -> 192 B total). */
struct Qw4BiorthWarpScan {
    uint  k;
    uint  dup_slot;
    float dup_cos;
    uint  sup_slot;
    float sup_cos;
    uint  poison;
};

/* Wave L1 (L-C) R3 DRY: Shared 48-bit DD + exact 2^E per-row cosine helper (UseSimd={true,false},
 * QFromSlot=false reads threadgroup s_ku, QFromSlot=true reads stored vslot) shared by local_scan & verify_scan!
 * Returns false on ANY raw NaN/Inf or decode overflow in row m (Law-7 fail-closed, single global load per elem). */
template <bool UseSimd, bool QFromSlot>
inline bool msl_qw4_biorth_row_cos_dd(
    device const float*      bk_h,
    device const ushort*     bk_u16,
    bool                     is_bfp16,
    device const uint*       bke_h,
    uint                     m,
    threadgroup const float* s_ku,
    uint                     vslot,
    int                      ex_v,
    float                    fs_v,
    uint                     hd,
    uint                     gram_c0,
    int                      q_e,
    float                    q_inv,
    threadgroup float*       s_red,
    threadgroup uint*        s_ured,
    uint                     tid,
    uint                     tg_size,
    thread float&            out_cos,
    thread float&            out_mn2
) {
    const uint c_off  = UseSimd ? (tid & 31u) : tid;
    const uint c_step = UseSimd ? 32u : tg_size;
    const bool q_fast = (q_inv > 0.0f && q_e == 0);
    const int  ex_m   = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]) : 0;
    const float fs_m  = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_m);
    uint   l_am   = 0u;
    float2 dot_dd = float2(0.0f, 0.0f);
    float2 s2_dd  = float2(0.0f, 0.0f);
    for (uint c = gram_c0 + c_off; c < hd; c += c_step) {
        float km_c = 0.0f;
        if (!msl_qw4_biorth_try_load_f32(bk_h, bk_u16, m, c, hd, is_bfp16, ex_m, fs_m, km_c)) {
            l_am = 0xFFFFFFFFu; /* >= 0x7F800000u strictly above every finite IEEE-754 abs-bit pattern! */
            continue;
        }
        uint ua = as_type<uint>(km_c) & 0x7FFFFFFFu;
        if (ua > l_am) l_am = ua;
        if (q_fast) {
            float q_c = QFromSlot ? msl_qw4_biorth_load_f32(bk_h, bk_u16, vslot, c, hd, is_bfp16, ex_v, fs_v) : s_ku[c];
            dot_dd = msl_dd_add(dot_dd, msl_two_prod(q_c, km_c));
            s2_dd  = msl_dd_add(s2_dd,  msl_two_prod(km_c, km_c));
        }
    }
    uint km_amax_u = UseSimd ? simd_max(l_am) : msl_tg_reduce_max_uint(l_am, s_ured, tid, tg_size);
    out_cos = 0.0f;
    out_mn2 = 0.0f;
    if (km_amax_u >= 0x7F800000u) return false;
    if (q_inv > 0.0f && km_amax_u > 0u) {
        bool row_fast = (q_fast &&
                         km_amax_u >= SCAR_BIORTH_DD_ABS_MIN_BITS &&
                         km_amax_u <= SCAR_BIORTH_DD_ABS_MAX_BITS);
        int km_e = 0;
        if (!row_fast) {
            km_e   = scar_core_f32_amax_exp_from_bits(km_amax_u);
            dot_dd = float2(0.0f, 0.0f);
            s2_dd  = float2(0.0f, 0.0f);
            for (uint c = gram_c0 + c_off; c < hd; c += c_step) {
                float q_raw = QFromSlot ? msl_qw4_biorth_load_f32(bk_h, bk_u16, vslot, c, hd, is_bfp16, ex_v, fs_v) : s_ku[c];
                float km_c  = msl_qw4_biorth_load_f32(bk_h, bk_u16, m, c, hd, is_bfp16, ex_m, fs_m);
                float va = (q_e == 0) ? q_raw : msl_ldexp_2e_ftz_safe(q_raw, -q_e);
                float vb = msl_ldexp_2e_ftz_safe(km_c, -km_e);
                dot_dd = msl_dd_add(dot_dd, msl_two_prod(va, vb));
                s2_dd  = msl_dd_add(s2_dd,  msl_two_prod(vb, vb));
            }
        }
        if (UseSimd) {
            for (ushort off = 16u; off > 0u; off >>= 1) {
                dot_dd = msl_dd_add(dot_dd, float2(simd_shuffle_xor(dot_dd.x, off), simd_shuffle_xor(dot_dd.y, off)));
                s2_dd  = msl_dd_add(s2_dd,  float2(simd_shuffle_xor(s2_dd.x,  off), simd_shuffle_xor(s2_dd.y,  off)));
            }
        } else {
            dot_dd = msl_tg_reduce_sum_dd(dot_dd, s_red, tid, tg_size);
            s2_dd  = msl_tg_reduce_sum_dd(s2_dd,  s_red, tid, tg_size);
        }
        float s2 = s2_dd.x + s2_dd.y;
        if (s2 > 0.0f && scar_core_isfinite_f32(s2)) {
            out_mn2 = row_fast ? s2 : msl_ldexp_2e_ftz_safe(s2, scar_core_sat_add_i32(km_e, km_e));
            float gc = (dot_dd.x + dot_dd.y) * (q_inv / sqrt(s2));
            if (!scar_core_isfinite_f32(gc)) gc = 0.0f;
            else if (gc >  1.0f) gc =  1.0f;
            else if (gc < -1.0f) gc = -1.0f;
            out_cos = gc;
        }
    }
    return true;
}

/* Wave L1 (L-C) DRY: Unified SIMD32 / TG-fallback streaming Dedup + Supersede + Top-16 active-set scan
 * over ALL m in [0..bc) (zero s_g[b_sub] SRAM cap, zero Top-16 antipodal shadowing, raw NaN/Inf fail-closed, Law-3 uniform!). */
template <bool UseSimd>
inline void msl_qw4_biorth_local_scan(
    device const float*           bk_h,
    device const ushort*          bk_u16,
    device const float*           bv_h,
    device const ushort*          bv_u16,
    device const float*           v_old_h,
    bool                          is_bfp16,
    device const uint*            bke_h,
    device const float*           bsal_h,
    device const uint*            bb_h,
    threadgroup const float*      s_ku,
    threadgroup uint*             s_wp_idx,
    threadgroup float*            s_wp_g,
    threadgroup Qw4BiorthWarpScan* s_wp,
    threadgroup float*            s_red,
    threadgroup uint*             s_ured,
    uint                          bc,
    uint                          hd,
    uint                          gram_c0,
    bool                          sup_cand_ok,
    uint                          evict_step_sb,
    float                         s_eff,
    float                         sal_decay,
    int                           ku_e,
    float                         ku_inv,
    float                         ku_nope_n2,
    uint                          tid,
    uint                          tg_size
) {
    const uint m_start = UseSimd ? (tid >> 5u) : 0u;
    const uint m_step  = UseSimd ? (tg_size >> 5u) : 1u;
    const uint wp_id   = UseSimd ? (tid >> 5u) : 0u;
    const bool is_root = UseSimd ? ((tid & 31u) == 0u) : (tid == 0u);

    uint  wp_k        = 0u;
    uint  wp_dup_slot = 0xFFFFFFFFu;
    float wp_dup_cos  = SCAR_SCACHE_COS_INIT_F32;
    uint  wp_sup_slot = 0xFFFFFFFFu;
    float wp_sup_cos  = SCAR_SCACHE_COS_INIT_F32;
    uint  wp_poison   = 0u;
    threadgroup uint*  my_idx = s_wp_idx + wp_id * SCAR_BIORTH_LOCAL_K_MAX;
    threadgroup float* my_g   = s_wp_g   + wp_id * SCAR_BIORTH_LOCAL_K_MAX;

    for (uint m = m_start; m < bc; m += m_step) {
        float g_cos = 0.0f, mn2 = 0.0f;
        bool row_ok = msl_qw4_biorth_row_cos_dd<UseSimd, false>(
            bk_h, bk_u16, is_bfp16, bke_h, m, s_ku, 0u, 0, 0.0f, hd, gram_c0,
            ku_e, ku_inv, s_red, s_ured, tid, tg_size, g_cos, mn2);
        if (is_root) {
            if (!row_ok) {
                wp_poison = 1u;
            } else {
                scar_core_biorth_local_topk_insert(my_idx, my_g, &wp_k, m, g_cos);
                bool energy_ok = (ku_nope_n2 >= SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32 &&
                                  mn2 >= SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32);
                bool dedup_energy_ok = (gram_c0 > 0u) ? (energy_ok && g_cos >= SCAR_QW4_BIORTH_MUT_NOPE_COS_F32) : true;
                bool want_dedup = (dedup_energy_ok && g_cos >= SCAR_QW4_BIORTH_DEDUP_COS_F32 &&
                                   (g_cos > wp_dup_cos || (g_cos == wp_dup_cos && m < wp_dup_slot)));
                bool want_sup   = (sup_cand_ok && energy_ok && g_cos >= SCAR_QW4_BIORTH_MUT_NOPE_COS_F32 &&
                                   (g_cos > wp_sup_cos || (g_cos == wp_sup_cos && m < wp_sup_slot)) &&
                                   scar_core_qw4_biorth_supersede_eligible_ex_f32(
                                       evict_step_sb, bb_h[m], s_eff, bsal_h[m], sal_decay) != 0);
                if (want_dedup || want_sup) {
                    float cv = is_bfp16
                        ? scar_core_vec_cos_2e_f32_f16(v_old_h, bv_u16 + ulong(m) * ulong(hd), hd)
                        : scar_core_vec_cos_2e_f32(v_old_h, bv_h + ulong(m) * ulong(hd), hd);
                    if (want_dedup && cv >= SCAR_QW4_BIORTH_DEDUP_VCOS_F32) {
                        wp_dup_cos  = g_cos;
                        wp_dup_slot = m;
                    }
                    if (want_sup && cv < SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32) {
                        wp_sup_cos  = g_cos;
                        wp_sup_slot = m;
                    }
                }
            }
        }
    }
    if (is_root) {
        s_wp[wp_id].k        = wp_k;
        s_wp[wp_id].dup_slot = wp_dup_slot;
        s_wp[wp_id].dup_cos  = wp_dup_cos;
        s_wp[wp_id].sup_slot = wp_sup_slot;
        s_wp[wp_id].sup_cos  = wp_sup_cos;
        s_wp[wp_id].poison   = wp_poison;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* Wave L1 (L-C) R3: 32x-parallel coalesced Lazy Eviction Verify scan + in-place w=1..n_wp-1 merge into s_wp_idx[0..15] / s_wp_g[0..15]
 * Returns TG-uniform status register (0u=ok, 1u=zero-NoPE, 2u=poison) — zero WAR race, zero barrier divergence, 0 s_sub_idx/s_sub_g! */
template <bool UseSimd>
inline uint msl_qw4_biorth_verify_scan(
    device const float*           bk_h,
    device const ushort*          bk_u16,
    bool                          is_bfp16,
    device const uint*            bke_h,
    uint                          vslot,
    uint                          b_sub,
    uint                          hd,
    uint                          gram_c0,
    threadgroup uint*             s_wp_idx,
    threadgroup float*            s_wp_g,
    threadgroup Qw4BiorthWarpScan* s_wp,
    threadgroup float*            s_red,
    threadgroup uint*             s_ured,
    threadgroup uint&             s_sub_k,
    uint                          tid,
    uint                          tg_size
) {
    const int   ex_v = is_bfp16 ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[vslot]) : 0;
    const float fs_v = msl_qw4_fp16_fast_scale_f32(is_bfp16, ex_v);
    uint   v_am = 0u;
    float2 v_s2 = float2(0.0f, 0.0f);
    for (uint c = gram_c0 + tid; c < hd; c += tg_size) {
        float kv = 0.0f;
        if (!msl_qw4_biorth_try_load_f32(bk_h, bk_u16, vslot, c, hd, is_bfp16, ex_v, fs_v, kv)) {
            v_am = 0xFFFFFFFFu; continue;
        }
        uint ua = as_type<uint>(kv) & 0x7FFFFFFFu;
        if (ua > v_am) v_am = ua;
        v_s2 = msl_dd_add(v_s2, msl_two_prod(kv, kv));
    }
    uint v_amax_u = msl_tg_reduce_max_uint(v_am, s_ured, tid, tg_size);
    if (v_amax_u >= 0x7F800000u) return 2u; /* 100% TG-uniform register return (single reduction, -3 barriers!) */

    int   v_e   = 0;
    float v_inv = 0.0f;
    if (v_amax_u > 0u) {
        if (v_amax_u < SCAR_BIORTH_DD_ABS_MIN_BITS || v_amax_u > SCAR_BIORTH_DD_ABS_MAX_BITS) {
            v_e  = scar_core_f32_amax_exp_from_bits(v_amax_u);
            v_s2 = float2(0.0f, 0.0f);
            for (uint c = gram_c0 + tid; c < hd; c += tg_size) {
                float kv = msl_qw4_biorth_load_f32(bk_h, bk_u16, vslot, c, hd, is_bfp16, ex_v, fs_v);
                float vs = msl_ldexp_2e_ftz_safe(kv, -v_e);
                v_s2 = msl_dd_add(v_s2, msl_two_prod(vs, vs));
            }
        }
        float2 s2_dd = msl_tg_reduce_sum_dd(v_s2, s_red, tid, tg_size);
        float s2 = s2_dd.x + s2_dd.y;
        if (s2 > 0.0f && scar_core_isfinite_f32(s2)) v_inv = 1.0f / sqrt(s2);
    }
    if (!(v_inv > 0.0f)) return 1u; /* 100% TG-uniform zero-NoPE return! */

    const uint m_start = UseSimd ? (tid >> 5u) : 0u;
    const uint m_step  = UseSimd ? (tg_size >> 5u) : 1u;
    const uint wp_id   = UseSimd ? (tid >> 5u) : 0u;
    const uint n_wp    = UseSimd ? (tg_size >> 5u) : 1u;
    const bool is_root = UseSimd ? ((tid & 31u) == 0u) : (tid == 0u);
    uint wp_k = 0u, wp_pois = 0u;
    threadgroup uint*  my_idx = s_wp_idx + wp_id * SCAR_BIORTH_LOCAL_K_MAX;
    threadgroup float* my_g   = s_wp_g   + wp_id * SCAR_BIORTH_LOCAL_K_MAX;

    for (uint m = m_start; m < b_sub; m += m_step) {
        if (m == vslot) continue;
        float c_mv = 0.0f, mn2_unused = 0.0f;
        bool row_ok = msl_qw4_biorth_row_cos_dd<UseSimd, true>(
            bk_h, bk_u16, is_bfp16, bke_h, m, nullptr, vslot, ex_v, fs_v, hd, gram_c0,
            v_e, v_inv, s_red, s_ured, tid, tg_size, c_mv, mn2_unused);
        if (is_root) {
            if (!row_ok) wp_pois = 1u;
            else scar_core_biorth_local_topk_insert(my_idx, my_g, &wp_k, m, c_mv);
        }
    }
    if (is_root) {
        s_wp[wp_id].k      = wp_k;
        s_wp[wp_id].poison = wp_pois;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Merge warps 1..n_wp-1 directly into warp 0's already-sorted Top-16 in s_wp_idx[0..15] / s_wp_g[0..15] */
    if (tid == 0u) {
        uint sub_k = s_wp[0].k;
        uint vpois = s_wp[0].poison;
        for (uint w = 1u; w < n_wp; ++w) {
            if (s_wp[w].poison != 0u) vpois = 1u;
            uint kw = s_wp[w].k;
            for (uint i = 0u; i < kw; ++i) {
                scar_core_biorth_local_topk_insert(
                    s_wp_idx, s_wp_g, &sub_k,
                    s_wp_idx[w * SCAR_BIORTH_LOCAL_K_MAX + i],
                    s_wp_g  [w * SCAR_BIORTH_LOCAL_K_MAX + i]);
            }
        }
        s_sub_k        = sub_k;
        s_wp[0].poison = vpois; /* Disjoint from local_solve_tg (s_ured) -> zero extra WAR barrier! */
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (s_wp[0].poison != 0u) ? 2u : 0u;
}

/* Kernel QW4-6b: Wave L1 (L-C) R3 Multi-TG Parallel Local-16 Subspace Behrens-Scharf BiorthogonalDualWheel Update
 * (Single-token Grid=(n_kv, 1, 1) OR Chunked bucket-parallel Grid=(n_kv, kb, 1), tg_size <= 256,
 *  6.61 KiB TG SRAM <= 8 KiB with ZERO b_sub SRAM cap, 13 buffers, ZERO G^{-1} VRAM, 0 duplicate Gram/Cholesky!). */
kernel void k_qw4_scache_mh_biorth_update(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device float*       d_work_sc       [[buffer(1)]],  /* [D + 3*kv_in_dim + 2*n_kv + chunk_stash] */
    device uint*        d_sc_meta       [[buffer(2)]],  /* [8 + 2*n_kv*kb + ...] */
    device float*       biorth_k        [[buffer(3)]],  /* [n_kv * bmax * hd] unit SO(2)-rotated (FP32 or FP16) */
    device float*       biorth_v        [[buffer(4)]],  /* [n_kv * bmax * hd] (FP32 or FP16) */
    device uint*        biorth_knorm    [[buffer(5)]],  /* [n_kv * bmax] knorm (+ [n_kv * bmax] co-located bkvexp when BIORTH_FP16) */
    device float*       biorth_sal      [[buffer(6)]],  /* [n_kv * bmax] */
    device uint*        biorth_birth    [[buffer(7)]],  /* [n_kv * bmax] */
    device float*       biorth_u_loo    [[buffer(8)]],  /* [n_kv * bmax] */
    device uint*        biorth_attn_q15 [[buffer(9)]],  /* [n_kv * bmax] */
    device float*       d_drain_buf     [[buffer(10)]], /* anchor-only [n_kv * CAP * (2*hd + 2)] (d_dummy otherwise) */
    device atomic_uint* d_drain_meta    [[buffer(11)]], /* anchor-only [n_kv] lock-free atomic CAS counts (d_dummy otherwise) */
    device atomic_uint* d_sc_dirty_log  [[buffer(12)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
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
    uint rot_dim  = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    const bool use_simd = (tg_size >= 32u && tg_size <= 256u && (tg_size & 31u) == 0u);
    const uint n_wp     = use_simd ? (tg_size >> 5u) : 1u;

    device float* k_phase0     = d_work_sc    + ulong(D);
    device float* k_old_rot    = k_phase0     + ulong(kv_dim);
    device float* v_old_stash  = k_old_rot    + ulong(kv_dim);
    device float* s_attn_stash = v_old_stash  + ulong(kv_dim);
    device float* surp_stash   = s_attn_stash + ulong(n_kv);
    ulong chunk_base           = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv)) : 0UL;
    ulong rec_stride           = chunk_en ? ulong(scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv)) : 0UL;
    device uint* bke_all       = is_bfp16 ? (biorth_knorm + ulong(scar_core_qw4_biorth_bkvexp_off(n_kv, b_tot))) : nullptr;

    /* 6.61 KiB TG SRAM (<= 8 KiB, covers hd <= 1024 & ARBITRARY b_sub <= 512+, 4 TG/core on Apple AGX!) */
    threadgroup float s_ku[SCAR_QW4_MAX_HEAD_DIM];                                /* 4096 B: unit SO(2)-rotated evicted key */
    threadgroup float s_L16[SCAR_BIORTH_LOCAL_K_MAX * SCAR_BIORTH_LOCAL_K_MAX];   /* 1024 B: local 16x16 Cholesky L */
    threadgroup uint  s_wp_idx[8u * SCAR_BIORTH_LOCAL_K_MAX];                     /*  512 B: per-SG Top-16 / verify merged [0..15] */
    threadgroup float s_wp_g[8u * SCAR_BIORTH_LOCAL_K_MAX];                       /*  512 B: per-SG cos / [16..31]=yw16 / [32..47]=d16 */
    threadgroup Qw4BiorthWarpScan s_wp[8];                                        /*  192 B: per-SIMDgroup scan summaries */
    threadgroup uint  s_tk_idx[SCAR_BIORTH_LOCAL_K_MAX];                          /*   64 B: candidate Top-16 (compacted in-place) */
    threadgroup float s_tk_g[SCAR_BIORTH_LOCAL_K_MAX];                            /*   64 B: candidate Top-16 cosines */
    threadgroup float s_red[32];
    threadgroup uint  s_ured[32];
    const bool nope_en = (scar_core_qw4_biorth_nope_enabled(hd, rot_dim) != 0);
    threadgroup uint  s_bk;
    threadgroup uint  s_slot;
    threadgroup uint  s_do_write;
    threadgroup uint  s_solve_ok;
    threadgroup uint  s_need_adm_solve;
    threadgroup uint  s_need_post_solve;
    threadgroup uint  s_drain_slot;
    threadgroup uint  s_evict_birth;
    threadgroup float s_s_eff;
    threadgroup uint  s_ver_done;
    threadgroup uint  s_tk_k;
    threadgroup uint  s_sub_k;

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
        float s_eff     = 0.0f;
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
            } else if (tid == 0u) {
                s_bk = 0u;
            }
            /* Hoist causal salience EMA BEFORE Pass 3 so Dedup + Supersede + Top-16 run in ONE streaming scan! */
            if (tid == 0u) {
                float surp     = msl_sanitize_f32(surp_stash[hkv]);
                float s_attn   = msl_sanitize_f32(s_attn_stash[hkv]);
                float s_base   = scar_core_qw4_biorth_base_sal_f32(s_attn, surp);
                float prev_ema = msl_sanitize_f32(as_type<float>(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
                if (prev_ema < 0.0f) prev_ema = 0.0f;
                float se = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_ema);
                d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = as_type<uint>(se);
                s_s_eff = se;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bk    = s_bk;
            s_eff = s_s_eff;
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
            if (knorm_u32 == 0u) continue;
            s_eff         = msl_sanitize_f32(rec_seff[hkv]);
            evict_step_sb = rec_estep[0];
            v_old_h       = rec_v + ulong(hkv) * ulong(hd);
            for (uint c = tid; c < hd; c += tg_size) s_ku[c] = msl_sanitize_f32(rec_ku[ulong(hkv) * ulong(hd) + ulong(c)]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Wave 2H-2: Quantize-before-Gram under BIORTH_FP16 so Local-16 Gram matches stored FP16 keys exactly! */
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
                float  kd = msl_f16_to_f32_finite(kh);
                s_ku[c]   = (kd != 0.0f) ? msl_ldexp_2e_ftz_safe(kd, ke_new) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint meta_h = scar_core_qw4_sc_meta_kv_off(hkv, bk, kb);
        uint bc     = min(d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
        const ulong h_slot_base = ulong(hkv) * ulong(b_tot) + ulong(bk) * ulong(b_sub);
        const ulong h_vec_base  = h_slot_base * ulong(hd);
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

        const uint gram_c0  = scar_core_qw4_biorth_route_c_start(hd, rot_dim);
        const uint gram_dim = (gram_c0 < hd) ? (hd - gram_c0) : hd;

        /* 2. 1-pass normal [2^-24, 1e6] + exact 2^E fallback candidate Gram/NoPE energy BEFORE bc > 0 check */
        int   ku_e       = 0;
        float ku_inv     = 0.0f;
        float ku_nope_n2 = 0.0f;
        {
            uint   l_am = 0u;
            float2 s2_l = float2(0.0f, 0.0f);
            for (uint c = gram_c0 + tid; c < hd; c += tg_size) {
                float kv = s_ku[c];
                uint  ua = as_type<uint>(kv) & 0x7FFFFFFFu;
                if (ua > l_am) l_am = ua;
                s2_l = msl_dd_add(s2_l, msl_two_prod(kv, kv));
            }
            uint ku_amax_u = msl_tg_reduce_max_uint(l_am, s_ured, tid, tg_size);
            if (ku_amax_u > 0u) {
                if (ku_amax_u < SCAR_BIORTH_DD_ABS_MIN_BITS || ku_amax_u > SCAR_BIORTH_DD_ABS_MAX_BITS) {
                    ku_e = scar_core_f32_amax_exp_from_bits(ku_amax_u);
                    s2_l = float2(0.0f, 0.0f);
                    for (uint c = gram_c0 + tid; c < hd; c += tg_size) {
                        float vs = msl_ldexp_2e_ftz_safe(s_ku[c], -ku_e);
                        s2_l = msl_dd_add(s2_l, msl_two_prod(vs, vs));
                    }
                }
                float2 s2_dd = msl_tg_reduce_sum_dd(s2_l, s_red, tid, tg_size);
                float s2 = s2_dd.x + s2_dd.y;
                if (s2 > 0.0f && scar_core_isfinite_f32(s2)) {
                    ku_inv     = 1.0f / sqrt(s2);
                    ku_nope_n2 = (ku_e == 0) ? s2 : msl_ldexp_2e_ftz_safe(s2, scar_core_sat_add_i32(ku_e, ku_e));
                }
            }
        }
        const bool sup_cand_ok = (nope_en && s_eff >= sp.surp_thresh &&
                                  ku_nope_n2 >= SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32);

        /* tid==0-only control registers (0 B TG SRAM!) */
        uint  r_dup_slot    = 0xFFFFFFFFu;
        uint  r_sup_slot    = 0xFFFFFFFFu;
        float r_rp_adm      = 0.0f;
        float r_lam_adm     = 0.0f;
        bool  r_adm_L_valid = false;
        float r_evict_score = 0.0f;
        float r_cand_score  = 0.0f;
        float r_ver_age     = 1.0f;

        /* 3. Single-pass streaming Dedup + Supersede + Top-16 active set S -> gated Local-16 Gram solve (0 G^{-1}!) */
        if (bc > 0u) {
            if (use_simd) {
                msl_qw4_biorth_local_scan<true>(
                    bk_h, bk_u16, bv_h, bv_u16, v_old_h, is_bfp16, bke_h, bsal_h, bb_h, s_ku,
                    s_wp_idx, s_wp_g, s_wp, s_red, s_ured, bc, hd, gram_c0, sup_cand_ok,
                    evict_step_sb, s_eff, sp.sal_decay, ku_e, ku_inv, ku_nope_n2, tid, tg_size);
            } else {
                msl_qw4_biorth_local_scan<false>(
                    bk_h, bk_u16, bv_h, bv_u16, v_old_h, is_bfp16, bke_h, bsal_h, bb_h, s_ku,
                    s_wp_idx, s_wp_g, s_wp, s_red, s_ured, bc, hd, gram_c0, sup_cand_ok,
                    evict_step_sb, s_eff, sp.sal_decay, ku_e, ku_inv, ku_nope_n2, tid, tg_size);
            }
            if (tid == 0u) {
                uint tk_k = s_wp[0].k;
                for (uint i = 0u; i < tk_k; ++i) {
                    s_tk_idx[i] = s_wp_idx[i];
                    s_tk_g[i]   = s_wp_g[i];
                }
                uint  pois  = s_wp[0].poison;
                uint  dup_s = s_wp[0].dup_slot;
                float dup_c = s_wp[0].dup_cos;
                uint  sup_s = s_wp[0].sup_slot;
                float sup_c = s_wp[0].sup_cos;
                for (uint w = 1u; w < n_wp; ++w) {
                    if (s_wp[w].poison != 0u) pois = 1u;
                    if (s_wp[w].dup_slot != 0xFFFFFFFFu &&
                        (s_wp[w].dup_cos > dup_c || (s_wp[w].dup_cos == dup_c && s_wp[w].dup_slot < dup_s))) {
                        dup_c = s_wp[w].dup_cos; dup_s = s_wp[w].dup_slot;
                    }
                    if (s_wp[w].sup_slot != 0xFFFFFFFFu &&
                        (s_wp[w].sup_cos > sup_c || (s_wp[w].sup_cos == sup_c && s_wp[w].sup_slot < sup_s))) {
                        sup_c = s_wp[w].sup_cos; sup_s = s_wp[w].sup_slot;
                    }
                    uint kw = s_wp[w].k;
                    for (uint i = 0u; i < kw; ++i) {
                        scar_core_biorth_local_topk_insert(
                            s_tk_idx, s_tk_g, &tk_k,
                            s_wp_idx[w * SCAR_BIORTH_LOCAL_K_MAX + i],
                            s_wp_g  [w * SCAR_BIORTH_LOCAL_K_MAX + i]);
                    }
                }
                s_tk_k         = tk_k;
                s_wp[0].poison = pois;
                r_dup_slot     = dup_s;
                r_sup_slot     = sup_s;
                bool need_adm  = (pois == 0u && dup_s == 0xFFFFFFFFu && sup_s == 0xFFFFFFFFu &&
                                  ku_inv > 0.0f && tk_k > 0u &&
                                  scar_core_biorth_cand_score_f32(1.0f, s_eff) >= sp.surp_thresh);
                s_need_adm_solve = need_adm ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (s_wp[0].poison != 0u) {
                for (uint m = tid; m < bc; m += tg_size) uloo_h[m] = 0.0f;
                if (chunk_en && (sb + 1u) < t_cnt) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                continue; /* 100% TG-uniform poison early-exit! */
            } else if (s_need_adm_solve != 0u) {
                float lam_adm = scar_core_qw4_biorth_ridge_f32(bc, gram_dim);
                msl_qw4_biorth_local_solve_tg(
                    bk_h, bk_u16, is_bfp16, bke_h, s_tk_idx, s_tk_g, s_tk_k, gram_c0, hd, lam_adm,
                    false, s_L16, s_wp_g, s_ured, s_solve_ok, r_rp_adm, tid, tg_size);
                if (s_solve_ok == 0u) {
                    for (uint m = tid; m < bc; m += tg_size) uloo_h[m] = 0.0f;
                    if (chunk_en && (sb + 1u) < t_cnt) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    continue; /* 100% TG-uniform solve-fail poison early-exit! */
                } else if (tid == 0u) {
                    r_lam_adm     = lam_adm;
                    r_adm_L_valid = true;
                }
            } else if (tid == 0u) {
                r_rp_adm = (ku_inv > 0.0f) ? 1.0f : 0.0f;
            }
        } else if (tid == 0u) {
            s_tk_k   = 0u;
            r_rp_adm = (ku_inv > 0.0f) ? 1.0f : 0.0f;
        }

        /* 4. Admission, NoPE Supersede & Lazy-Verified Eviction (MAX_VERIFY = 2, exact 5-arg tie-safe branch-and-bound) */
        if (tid == 0u) {
            uint slot     = 0u;
            uint dw       = 0u;
            uint ver_done = 1u;
            if (r_dup_slot != 0xFFFFFFFFu) {
                if (s_eff > bsal_h[r_dup_slot]) { slot = r_dup_slot; dw = 1u; }
            } else if (r_sup_slot != 0xFFFFFFFFu) {
                slot = r_sup_slot; dw = 1u;
            } else {
                float r_perp_sq = r_rp_adm;
                r_cand_score = scar_core_biorth_cand_score_f32(r_perp_sq, s_eff);
                if (r_perp_sq > 0.0f && r_cand_score >= sp.surp_thresh) {
                    if (bc < b_sub) {
                        slot = bc; dw = 1u;
                    } else {
                        uint  worst = 0u;
                        float worst_score = 0.0f, worst_age = 1.0f, sec_score = SCAR_FLT_MAX_F32;
                        scar_core_qw4_biorth_find_victim(
                            uloo_h, bsal_h, bb_h, b_sub, cur_step, sp.sal_decay,
                            &worst, &worst_score, &worst_age, &sec_score);
                        if (r_cand_score > worst_score) {
                            slot          = worst;
                            r_evict_score = worst_score;
                            r_ver_age     = worst_age;
                            if (scar_core_biorth_local_verify_worth_it_f32(
                                    uloo_h[worst], bsal_h[worst], worst_age, r_cand_score, sec_score) != 0) {
                                ver_done = 0u;
                            } else {
                                dw = 1u;
                            }
                        }
                    }
                }
            }
            s_slot     = slot;
            s_do_write = dw;
            s_ver_done = ver_done;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 4b. Bounded 32x-Parallel Lazy Exact Eviction Verification (<= 2 iterations, TG-uniform v_status = 0 WAR race!) */
        for (uint ver_try = 0u; ver_try < SCAR_BIORTH_LOCAL_VERIFY_MAX; ++ver_try) {
            if (s_ver_done != 0u) break; /* 100% TG-uniform: zero barriers when verification is not needed! */
            r_adm_L_valid = false;
            uint vslot = s_slot;
            uint v_status = use_simd
                ? msl_qw4_biorth_verify_scan<true>(
                      bk_h, bk_u16, is_bfp16, bke_h, vslot, b_sub, hd, gram_c0,
                      s_wp_idx, s_wp_g, s_wp, s_red, s_ured, s_sub_k, tid, tg_size)
                : msl_qw4_biorth_verify_scan<false>(
                      bk_h, bk_u16, is_bfp16, bke_h, vslot, b_sub, hd, gram_c0,
                      s_wp_idx, s_wp_g, s_wp, s_red, s_ured, s_sub_k, tid, tg_size);
            float lam_ver = scar_core_qw4_biorth_ridge_f32(b_sub, gram_dim);
            float rp_ver  = 1.0f;
            if (v_status == 0u && s_sub_k > 0u) {
                msl_qw4_biorth_local_solve_tg(
                    bk_h, bk_u16, is_bfp16, bke_h, s_wp_idx, s_wp_g, s_sub_k, gram_c0, hd, lam_ver,
                    false, s_L16, s_wp_g, s_ured, s_solve_ok, rp_ver, tid, tg_size);
            }
            if (tid == 0u) {
                float fresh_u = 0.0f;
                if (v_status == 2u) {
                    fresh_u = 0.0f;
                } else if (v_status == 1u) {
                    fresh_u = scar_core_biorth_local_new_uloo_f32(0.0f, lam_ver);
                } else if (s_sub_k == 0u) {
                    fresh_u = scar_core_biorth_local_new_uloo_f32(1.0f, lam_ver);
                } else {
                    fresh_u = (s_solve_ok != 0u) ? scar_core_biorth_local_new_uloo_f32(rp_ver, lam_ver) : 0.0f;
                }
                uloo_h[vslot] = fresh_u;
                float fresh_sc = scar_core_biorth_slot_score_f32(fresh_u, bsal_h[vslot], r_ver_age);
                if (fresh_sc > r_evict_score) {
                    uint  worst = 0u;
                    float worst_score = 0.0f, worst_age = 1.0f, sec_score = SCAR_FLT_MAX_F32;
                    scar_core_qw4_biorth_find_victim(
                        uloo_h, bsal_h, bb_h, b_sub, cur_step, sp.sal_decay,
                        &worst, &worst_score, &worst_age, &sec_score);
                    if (!(r_cand_score > worst_score)) {
                        s_do_write = 0u;
                        s_ver_done = 1u;
                    } else if (worst == vslot) {
                        s_slot        = vslot;
                        r_evict_score = fresh_sc;
                        s_do_write    = 1u;
                        s_ver_done    = 1u;
                    } else {
                        s_slot        = worst;
                        r_evict_score = worst_score;
                        r_ver_age     = worst_age;
                        if (ver_try + 1u < SCAR_BIORTH_LOCAL_VERIFY_MAX &&
                            scar_core_biorth_local_verify_worth_it_f32(
                                uloo_h[worst], bsal_h[worst], worst_age, r_cand_score, sec_score) != 0) {
                            s_ver_done = 0u;
                        } else {
                            s_do_write = 1u;
                            s_ver_done = 1u;
                        }
                    }
                } else {
                    s_slot        = vslot;
                    r_evict_score = fresh_sc;
                    s_do_write    = 1u;
                    s_ver_done    = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        /* 5. Commit slot, lock-free CAS drain of displaced full slot, & Local-16 monotonic u_loo update (0 duplicate Cholesky!) */
        if (s_do_write != 0u) {
            uint slot = s_slot;
            uint M    = (slot == bc) ? (bc + 1u) : bc;
            float lam_new = scar_core_qw4_biorth_ridge_f32(M, gram_dim);
            if (tid == 0u) {
                uint drain_slot = 0xFFFFFFFFu;
                uint ev_birth   = 0u;
                bool is_full_evict = (r_dup_slot == 0xFFFFFFFFu && r_sup_slot == 0xFFFFFFFFu && bc >= b_sub);
                if (is_full_evict && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DRAIN) != 0u) {
                    uint dcnt = atomic_load_explicit(&d_drain_meta[hkv], memory_order_relaxed);
                    while (dcnt < SCAR_QW4_RRR_DRAIN_RING_CAP) {
                        if (atomic_compare_exchange_weak_explicit(
                                &d_drain_meta[hkv], &dcnt, dcnt + 1u,
                                memory_order_relaxed, memory_order_relaxed)) {
                            drain_slot = dcnt;
                            ev_birth   = bb_h[slot];
                            break;
                        }
                    }
                }
                s_drain_slot  = drain_slot;
                s_evict_birth = ev_birth;
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF] = M;
                bkn_h[slot]  = knorm_u32;
                bsal_h[slot] = s_eff;
                bb_h[slot]   = evict_step_sb;
                ba_h[slot]   = 0u;
                if (!chunk_en && scar_core_qw4_sc_pre_ctrl_en(sp.bank_ctrl_flags) != 0) {
                    uint m_phys = bk * b_sub + slot;
                    if (m_phys < b_tot) {
                        uint d_off = scar_core_qw4_sc_dirty_ring_words(rl) +
                                     hkv * scar_core_qw4_sc_dirty_biorth_words(b_tot) +
                                     (m_phys >> 5u);
                        atomic_fetch_or_explicit(&d_sc_dirty_log[d_off], (1u << (m_phys & 31u)), memory_order_relaxed);
                    }
                }
                uint ke = 0u;
                bool slot_in_tk = false;
                for (uint i = 0u; i < s_tk_k; ++i) {
                    if (s_tk_idx[i] == slot) { slot_in_tk = true; continue; }
                    s_tk_idx[ke] = s_tk_idx[i];
                    s_tk_g[ke]   = s_tk_g[i];
                    ke++;
                }
                s_sub_k = ke;
                r_adm_L_valid = (r_adm_L_valid && !slot_in_tk && lam_new == r_lam_adm);
                s_need_post_solve = (ku_inv > 0.0f && ke > 0u && !r_adm_L_valid) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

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
                    dst_rec[2UL * ulong(hd) + 1UL] = r_evict_score;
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

            /* S \ {slot} is strictly disjoint from slot -> zero barrier needed before optional local_solve_tg! */
            float rp_post = r_rp_adm;
            if (s_need_post_solve != 0u) {
                msl_qw4_biorth_local_solve_tg(
                    bk_h, bk_u16, is_bfp16, bke_h, s_tk_idx, s_tk_g, s_sub_k, gram_c0, hd, lam_new,
                    true, s_L16, s_wp_g, s_ured, s_solve_ok, rp_post, tid, tg_size);
            }
            if (tid == 0u) {
                uint ke = s_sub_k;
                if (!(ku_inv > 0.0f)) {
                    uloo_h[slot] = 0.0f;
                } else if (ke == 0u) {
                    uloo_h[slot] = scar_core_biorth_local_new_uloo_f32(1.0f, lam_new);
                } else {
                    threadgroup float* yw16 = s_wp_g + SCAR_BIORTH_LOCAL_K_MAX;
                    threadgroup float* d16  = s_wp_g + 2u * SCAR_BIORTH_LOCAL_K_MAX;
                    bool ok_upd = (s_need_post_solve != 0u)
                        ? (s_solve_ok != 0u)
                        : (scar_core_biorth_local_chol_backsolve_f32(s_L16, yw16, ke) != 0 &&
                           scar_core_biorth_local_chol_inv_diag_f32(s_L16, d16, ke) != 0);
                    if (ok_upd) {
                        uloo_h[slot] = scar_core_biorth_local_new_uloo_f32(rp_post, lam_new);
                        float alpha  = scar_core_clamp_unit_f32(rp_post) + lam_new;
                        for (uint i = 0u; i < ke; ++i) {
                            uint si = s_tk_idx[i];
                            uloo_h[si] = scar_core_biorth_local_tighten_uloo_f32(uloo_h[si], d16[i], yw16[i], alpha);
                        }
                    } else {
                        uloo_h[slot] = 0.0f;
                    }
                }
            }
            if (chunk_en && (sb + 1u) < t_cnt) {
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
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
    return (dm != 0.0f) ? msl_ldexp_2e_ftz_safe(dm * isd_m, scar_core_sat_i64_to_i32(long(max_ep) + long(k_exp) + long(de) + long(isd_e))) : 0.0f;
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
    scar_core_knorm_unpack_f32(knorm_u32, &km, &ke);
    int de = 0;
    float dm = msl_frexp_ieee_bits(as_type<uint>(msl_sanitize_f32(dot_s)), de);
    return (dm != 0.0f) ? msl_ldexp_2e_ftz_safe((dm * km) * isd_m, scar_core_sat_i64_to_i32(long(max_ep) + long(ke) + long(k_exp) + long(de) + long(isd_e))) : 0.0f;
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
                        uint   h_mag = uint(h_raw & ushort(SCAR_FP16_ABS_MASK));
                        s_k_cache[ki][d] = msl_qw4_f16_bits_to_half_finite(h_raw);
                        if (h_mag > 0u && h_mag < SCAR_FP16_EXP_MASK) {
                            if (h_mag > h_amax_l) h_amax_l = h_mag;
                            if (h_mag < SCAR_FP16_NORM_MIN_BITS) sub_l += msl_f16_to_f32_finite(ushort(h_mag));
                        }
                    }
                    uint  h_amax = simd_max(h_amax_l);
                    float k_sub  = simd_sum(sub_l);
                    if (lane == 0u) {
                        s_k_exp[ki]  = 0;
                        s_k_oob[ki]  = 0u;
                        s_k_sub[ki]  = k_sub;
                        s_k_amax[ki] = (h_amax > 0u) ? msl_f16_to_f32_finite(ushort(h_amax)) : 0.0f;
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
                                float ks    = msl_ldexp_2e_ftz_safe(raw, -ke);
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
                                float qs    = msl_ldexp_2e_ftz_safe(raw, -s_q_exp[qi]);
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
                                    uint h_mag = uint(h_raw & ushort(SCAR_FP16_ABS_MASK));
                                    kh_v = msl_qw4_f16_bits_to_half_finite(h_raw);
                                    if (q0 == 0u && h_mag > 0u && h_mag < SCAR_FP16_EXP_MASK) {
                                        h_mag_l = h_mag;
                                        if (h_mag < SCAR_FP16_NORM_MIN_BITS) err_k = msl_f16_to_f32_finite(ushort(h_mag));
                                    }
                                } else {
                                    float raw = is_bio
                                        ? msl_sanitize_f32(bk_h[ulong(ksrc) * ulong(hd) + ulong(d)])
                                        : msl_sanitize_f32(ring_k[ulong(ksrc) * ulong(kv_dim) + kv_hoff + ulong(d)]);
                                    uint raw_ax = as_type<uint>(raw) & 0x7FFFFFFFu;
                                    float ks    = msl_ldexp_2e_ftz_safe(raw, -s_k_exp[ki]);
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
                                        s_k_amax[ki] = max(s_k_amax[ki], msl_f16_to_f32_finite(ushort(r_am)));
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

    /* Law-3 / non-SGM fallback: exact 2^E cooperative SG dots across k_cnt x Q_M.
     * Wave 1A: For B=1 GQA decode (t_blk==1, gqa_rep>1, hd<=256, 4-aligned), load each key ONCE into
     * register-resident float4 rk4[2] (0 B TG SRAM, 0 extra barriers, exact c4=lane/lane+32 0.0-ULP layout
     * matching msl_qw4_simd32_dot_2e_tg_dev[_f16]), cutting 8x redundant ring/biorth key reads in agent-pro! */
    if (sg_id < n_sg) {
        const bool gqa_bcast_ok = (t_blk == 1u && gqa_rep > 1u && (hd & 3u) == 0u && hd <= 256u &&
                                   ((ulong(q_rot) & 15UL) == 0UL));
        const uint n4 = hd >> 2;
        for (uint ki = sg_id; ki < k_cnt; ki += n_sg) {
            bool is_bio = (s_k_is_bio[ki] != 0u);
            uint ksrc   = s_ksrc[ki];
            uint p_slot = s_pslot[ki];
            bool k_f16  = ((!is_bio && is_fp16) || (is_bio && is_bfp16));
            device const ushort* kh = k_f16
                ? (is_bio ? (bk_u16 + ulong(ksrc) * ulong(hd))
                          : (rk_u16 + ulong(ksrc) * ulong(kv_dim) + kv_hoff))
                : nullptr;
            device const float* kf = !k_f16
                ? (is_bio ? (bk_h + ulong(ksrc) * ulong(hd))
                          : (ring_k + ulong(ksrc) * ulong(kv_dim) + kv_hoff))
                : nullptr;
            bool k_fast = false;
            float4 rk4_0 = float4(0.0f);
            float4 rk4_1 = float4(0.0f);
            if (gqa_bcast_ok) {
                if (k_f16 && ((ulong(kh) & 7UL) == 0UL)) {
                    device const ushort4* b4 = reinterpret_cast<device const ushort4*>(kh);
                    uint ok = 1u;
                    if (lane < n4) {
                        ushort4 uh0 = b4[lane];
                        if (!msl_qw4_f16x4_is_fast_normal(uh0)) ok = 0u;
                        else rk4_0 = float4(as_type<half4>(uh0));
                    }
                    if (lane + 32u < n4) {
                        ushort4 uh1 = b4[lane + 32u];
                        if (!msl_qw4_f16x4_is_fast_normal(uh1)) ok = 0u;
                        else rk4_1 = float4(as_type<half4>(uh1));
                    }
                    k_fast = (simd_min(ok) != 0u);
                } else if (!k_f16 && ((ulong(kf) & 15UL) == 0UL)) {
                    device const float4* b4 = reinterpret_cast<device const float4*>(kf);
                    uint ok = 1u;
                    if (lane < n4) {
                        float4 v0 = b4[lane];
                        if (!msl_qw4_f32x4_is_fast_normal(v0)) ok = 0u;
                        else rk4_0 = v0;
                    }
                    if (lane + 32u < n4) {
                        float4 v1 = b4[lane + 32u];
                        if (!msl_qw4_f32x4_is_fast_normal(v1)) ok = 0u;
                        else rk4_1 = v1;
                    }
                    k_fast = (simd_min(ok) != 0u);
                }
            }
            for (uint q_lin = 0u; q_lin < Q_M; ++q_lin) {
                uint sb = q_lin / gqa_rep;
                uint hq = hkv * gqa_rep + (q_lin - sb * gqa_rep);
                device const float* qp = q_rot + (ulong(sb) * ulong(n_q) + ulong(hq)) * ulong(hd);
                float dot_s = 0.0f;
                int   max_ep = SCAR_QW4_EMPTY_EXP_SENTINEL;
                bool  done = false;
                if (k_fast) {
                    device const float4* a4 = reinterpret_cast<device const float4*>(qp);
                    float acc = 0.0f;
                    uint qok = 1u;
                    if (lane < n4) {
                        float4 va0 = a4[lane];
                        if (!msl_qw4_f32x4_is_fast_normal(va0)) qok = 0u;
                        else acc += dot(va0, rk4_0);
                    }
                    if (lane + 32u < n4) {
                        float4 va1 = a4[lane + 32u];
                        if (!msl_qw4_f32x4_is_fast_normal(va1)) qok = 0u;
                        else acc += dot(va1, rk4_1);
                    }
                    if (simd_min(qok) != 0u) {
                        float s = simd_sum(acc);
                        if (scar_core_isfinite_f32(s)) {
                            dot_s  = s;
                            max_ep = 0;
                            done   = true;
                        }
                    }
                }
                if (!done) {
                    if (k_f16) msl_qw4_simd32_dot_2e_tg_dev_f16(qp, kh, hd, lane, dot_s, max_ep);
                    else       msl_qw4_simd32_dot_2e_tg_dev(qp, kf, hd, lane, dot_s, max_ep);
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
        return msl_f16_to_f32_finite(rv_u16[ulong(gs) * ulong(kv_dim) + kv_hoff + ulong(c)]);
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
        return msl_f16_to_f32_finite(bv_u16[ulong(m_phys) * ulong(hd) + ulong(c)]);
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

/* Wave 2H-1/2H-2/2M-2/S2 DRY: Single-source non-local Q15 attention reinforcement update (ring, biorth & intra-chunk [0..sb-1]!).
 * When spec_q15_stash is true, d_intra_q15 ALREADY points to the pre-offset per-(sb-1, hkv) stash row inside d_spec_q15_stash
 * [rl | bmax | SCAR_QW4_SPEC_MAX_DRAFT], reading ring_attn_q15[birth_off + gs] strictly READ-ONLY (0 live SCache writes for sb >= 1). */
inline void msl_qw4_scache_add_q15_slot(
    uint j, float pr, uint q15_unit, uint rval_now, uint sink_cnt, uint bcnt, uint nb, uint kb, uint b_sub,
    bool bio_all_full, uint rl, uint hkv, uint bmax, int has_birth, uint birth_off, uint step_idx, uint cur_slot,
    uint ring_age_extra, uint sb_chunk, bool spec_q15_stash,
    threadgroup const uint* s_boff, threadgroup const uint* s_brval, threadgroup const uint* s_bpref,
    device atomic_uint* ring_attn_q15, device atomic_uint* biorth_attn_q15, device atomic_uint* d_intra_q15
) {
    uint qv = scar_core_qw4_prob_to_q15_u32(pr, q15_unit);
    if (qv == 0u) return;
    if (spec_q15_stash && d_intra_q15 == nullptr) return;
    if (j < rval_now) {
        uint gs = msl_qw4_map_ring_slot(j, nb, s_boff, s_brval);
        if (gs >= rl) return;
        uint ring_age = (has_birth != 0)
            ? scar_core_qw4_ring_birth_age_u32(step_idx, atomic_load_explicit(&ring_attn_q15[ulong(birth_off) + ulong(gs)], memory_order_relaxed))
            : (scar_core_qw4_ring_age_u32(cur_slot, gs, rl) + ring_age_extra);
        uint q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, ring_age);
        if (q_scaled > 0u) {
            if (spec_q15_stash) {
                msl_atomic_sat_add_q15_u32(&d_intra_q15[ulong(gs)], q_scaled);
            } else {
                msl_atomic_sat_add_q15_u32(&ring_attn_q15[ulong(hkv) * ulong(rl) + ulong(gs)], q_scaled);
            }
        }
    } else if (j >= rval_now + sink_cnt && j < rval_now + sink_cnt + bcnt) {
        uint m_phys = msl_qw4_map_biorth_slot_pref(j - (rval_now + sink_cnt), kb, b_sub, bio_all_full, s_bpref);
        if (m_phys >= bmax) return;
        if (spec_q15_stash) {
            msl_atomic_sat_add_q15_u32(&d_intra_q15[ulong(rl) + ulong(m_phys)], qv);
        } else {
            msl_atomic_sat_add_q15_u32(&biorth_attn_q15[ulong(hkv) * ulong(bmax) + ulong(m_phys)], qv);
        }
    } else if (d_intra_q15 != nullptr && j >= rval_now + sink_cnt + bcnt) {
        uint u     = j - (rval_now + sink_cnt + bcnt);
        uint u_cap = spec_q15_stash ? (uint)SCAR_QW4_SPEC_MAX_DRAFT : (uint)SCAR_QW4_SC_PRE_BLK;
        if (u < sb_chunk && u < u_cap) {
            uint q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, sb_chunk - u);
            if (q_scaled > 0u) {
                ulong dst_idx = spec_q15_stash
                    ? (ulong(rl) + ulong(bmax) + ulong(u))
                    : (ulong(hkv) * ulong(SCAR_QW4_SC_PRE_BLK) + ulong(u));
                msl_atomic_sat_add_q15_u32(&d_intra_q15[dst_idx], q_scaled);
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
    uint step_eff, uint cur_slot_eff, uint ring_age_extra, uint sb_chunk, bool spec_q15_stash,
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
                                            rl, hkv, bmax, has_birth, birth_off, step_eff, cur_slot_eff, ring_age_extra, sb_chunk, spec_q15_stash,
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
                                            rl, hkv, bmax, has_birth, birth_off, step_eff, cur_slot_eff, ring_age_extra, sb_chunk, spec_q15_stash,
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

/* Wave 2J-1b DRY: Single-source W_fast gist cell blend with Law-7 exact 2^E fallback
 * shared by fast-path and scalar fallback branches inside msl_qw4_scache_apply_wfast_gist (6c / 6c_chunk). */
inline void msl_qw4_scache_wfast_blend_cell(
    float                    acc_f,
    bool                     fast_dot_ok,
    float                    g_wf,
    float                    w_sp,
    uint                     wsp_u,
    float                    wf_m,
    int                      wf_e,
    device const float*      w_row,
    threadgroup const float* q_sub,
    uint                     sub_d,
    device float*            y_cell,
    bool                     have_2e = false,
    float                    pre_dm  = 0.0f,
    int                      pre_de  = 0
) {
    float y_cur = *y_cell;
    if (fast_dot_ok && scar_core_isfinite_f32(acc_f) &&
        msl_qw4_f32x4_is_fast_normal(float4(acc_f, g_wf, y_cur, w_sp))) {
        float y_out = w_sp * y_cur + g_wf * acc_f;
        if (scar_core_isfinite_f32(y_out)) {
            *y_cell = msl_sanitize_f32(y_out);
            return;
        }
    }
    float dm = pre_dm;
    int   de = pre_de;
    if (!have_2e) {
        float dummy_f = 0.0f;
        bool  dummy_ok = false;
        msl_qw4_wfast_dot_2e(w_row, q_sub, sub_d, dm, de, dummy_ok, dummy_f);
    }
    float ym = 0.0f;
    int   ye = 0;
    msl_qw4_fma_2e_bits(wsp_u, as_type<uint>(y_cur), ym, ye);
    if (dm != 0.0f) {
        msl_add_scaled_2e_f32(ym, ye, dm * wf_m, scar_core_sat_add_i32(de, wf_e), ym, ye);
    }
    *y_cell = (ym != 0.0f) ? msl_ldexp_2e_ftz_safe(ym, ye) : 0.0f;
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
    float w_sp  = 1.0f - g_wf;
    uint  wsp_u = as_type<uint>(w_sp);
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
            float acc_f   = 0.0f;
            bool  fast_ok = false;
            msl_qw4_wfast_hw16_row_dot_f32(
                w_fast + w_off, s_qtmp + q_off, n4, h_lane, c_valid, acc_f, fast_ok);
            if (h_lane == 0u && c_valid) {
                msl_qw4_scache_wfast_blend_cell(
                    acc_f, fast_ok, g_wf, w_sp, wsp_u, wf_m, wf_e,
                    w_fast + w_off, s_qtmp + q_off, sub_d, yh + ulong(c));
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
        msl_qw4_scache_wfast_blend_cell(
            acc_f, fast_ok, g_wf, w_sp, wsp_u, wf_m, wf_e,
            w_fast + w_off, s_qtmp + q_off, sub_d, yh + ulong(c), true, dm, de);
    }
}

/* Kernel QW4-6c: Wave 2H-1/2H-2 Multi-TG Streaming Joint Competitive Tsallis-1.5 Recall
 * (~5.61 KiB TG SRAM <= 8 KiB -> 4 TG/core on Apple AGX! Supports BIORTH_FP16, kb<=128, biorth<=8192 (n_tot<=10248) via
 *  zero-DRAM r_sc[17] + 2-pass exact active-set filter (z >= zmax - 2.0001f) + Law-3 uniform dense d_work fallback). */
kernel void k_qw4_scache_mh_recall(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device const float* q_raw           [[buffer(1)]],  /* [q_in_dim * (1 + has_q_gate)] */
    device const float* w_fast          [[buffer(2)]],  /* [h_kv_sub * sub_d * sub_d] */
    device const float* ring_k          [[buffer(3)]],  /* [ring_len * kv_in_dim] */
    device const float* ring_v          [[buffer(4)]],  /* [ring_len * kv_in_dim] */
    device const float* biorth_v        [[buffer(5)]],  /* [n_kv * biorth_slots * head_dim] (FP32 or FP16) */
    device const float* biorth_k        [[buffer(6)]],  /* [n_kv * biorth_slots * head_dim] unit SO(2)-rotated (FP32 or FP16) */
    device const uint*  d_sc_meta       [[buffer(7)]],  /* [8 + 2*n_kv*kb + ...] */
    device float*       y_sc            [[buffer(8)]],  /* [q_in_dim] */
    device const float* sink_k          [[buffer(9)]],  /* [max(sink_len,1) * kv_in_dim] */
    device const float* sink_v          [[buffer(10)]], /* [max(sink_len,1) * kv_in_dim] */
    device atomic_uint* ring_attn_q15   [[buffer(11)]], /* [n_kv * ring_len + aux] */
    device atomic_uint* biorth_attn_q15 [[buffer(12)]], /* [n_kv * biorth_slots] */
    device float*       d_sc_pre_scores [[buffer(13)]], /* Wave 2H-1 RW [(SC_PRE_BLK + 1) or 1] * n_q * (rl + bmax + sink_len) */
    device const uint*  d_sc_dirty_log  [[buffer(14)]], /* Wave 2G-1 dirty bitset [ring_words + n_kv*biorth_words] (or dummy) */
    device const uint*  biorth_knorm    [[buffer(15)]], /* Wave 2H-1/2H-2 [n_kv * bmax] knorm (+ co-located bkvexp if BIORTH_FP16) */
    device float*       d_uscar_disp    [[buffer(16)]], /* Wave L2 (L-A): optional [n_q] unconditioned dispersion gate g_u(hq) */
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
    uint rot_dim  = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    uint q15_unit = scar_core_qw4_q15_unit_u32(gqa_rep);

    /* ~5.61 KiB TG SRAM (<= 8 KiB -> 4 TG/core occupancy on Apple AGX; -136 B after Wave 2C Exp-6 retirement!) */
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
        if (tid == 0u && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DISP_GATE) != 0u) {
            d_uscar_disp[hq] = scar_core_qw4_uscar_disp_gate_f32(0.0f);
        }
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
                        (pre_sub_b < (uint)SCAR_QW4_SC_PRE_BLK);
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
                                        rl, hkv, bmax, has_birth, birth_off, sp.step_idx, cur_slot, 0u, 0u, false,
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
    } else if (tg_size == 256u) {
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
                sp.step_idx, cur_slot, 0u, 0u, false,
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
        /* Law-3 uniform dense d_work fallback (non-256 tg_size or active-set overflow) */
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
                                            rl, hkv, bmax, has_birth, birth_off, sp.step_idx, cur_slot, 0u, 0u, false,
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

    /* Wave L2 (L-A): Emit per-head unconditioned dispersion gate g_u(hq) into d_uscar_tmp tail (0 overhead when off) */
    if (tid == 0u && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DISP_GATE) != 0u) {
        d_uscar_disp[hq] = scar_core_qw4_uscar_disp_gate_f32(p_ns_32);
    }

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
    device const uint*  d_sc_meta       [[buffer(7)]],  /* [8 + 2*n_kv*kb + ...] */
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
    uint q15_unit      = scar_core_qw4_q15_unit_u32(gqa_rep);
    bool spec_stash_en = (scar_core_qw4_bank_ctrl_spec_q15_stash(sp.bank_ctrl_flags) != 0);
    uint q15_h_str     = spec_stash_en ? scar_core_qw4_spec_q15_head_stride(rl, bmax) : 0u;
    bool stash_row     = spec_stash_en && (d_intra_q15 != nullptr) && (sb > 0u) &&
                         (sb <= (uint)SCAR_QW4_SPEC_MAX_DRAFT) && (q15_h_str > 0u);
    if (spec_stash_en && sb > 0u && !stash_row) {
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
    device atomic_uint* q15_aux = spec_stash_en
        ? (stash_row ? (d_intra_q15 + (ulong(sb - 1u) * ulong(n_kv) + ulong(hkv)) * ulong(q15_h_str)) : nullptr)
        : d_intra_q15;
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
                step_sb, cur_slot_pre, 1u + sb, sb, stash_row,
                s_boff, s_brval, s_bpref, s_red, s_ured, s_cand_idx, s_cand_val, s_v_slow_mask,
                ring_v, rv_u16, ring_attn_q15, sink_v, bv_h, bv_u16, bke_h, biorth_attn_q15, q15_aux, v_chunk,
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
                                                        rl, hkv, bmax, has_birth, birth_off, step_sb, cur_slot_pre, 1u + sb, sb, stash_row,
                                                        s_boff, s_brval, s_bpref, ring_attn_q15, biorth_attn_q15, q15_aux);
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

    /* 4. Sink-excluded Tsallis-1.5 dispersion gated W_fast associative gist (reads untouched phase-0 q_raw!) */
    msl_qw4_scache_apply_wfast_gist(evicted, p_ns, p_ns_32, hd, sub_d, blk_per_h, hkv,
                                    q_raw + ulong(sb) * ulong(q_stride) + ulong(hq) * ulong(hd),
                                    w_fast, yh, s_qtmp, s_red, s_ured, tid, tg_size);
}

/* Kernel QW4-6q (Wave S2 B6.4): Commutative-monoid Q15 commit for accepted speculative drafts sb in [1..n_acc-1]
 * (0 B TG SRAM, 0 barriers, skipped entirely on n_acc == 1; folds d_spec_q15[0..n_acc-2] into ring_attn_q15,
 * biorth_attn_q15, and d_intra_q15[hkv * 64 + u] BEFORE serial 6a+6b runs -> 0-ULP parity with chunked prefill!). */
kernel void k_qw4_scache_spec_q15_commit(
    constant ScarGpuQw4ScacheParams& sp [[buffer(0)]],
    device const uint* d_spec_q15       [[buffer(1)]],
    device uint*       ring_attn_q15    [[buffer(2)]],
    device uint*       biorth_attn_q15  [[buffer(3)]],
    device uint*       d_intra_q15      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n_kv  = max(sp.n_kv_heads, 1u);
    uint rl    = min(max(sp.ring_len, 1u), (uint)SCAR_QW4_MAX_RING_LEN);
    uint bmax  = min(max(sp.biorth_slots, 1u), (uint)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint n_acc = min(scar_core_qw4_sc_pre_ctrl_sub_b(sp.bank_ctrl_flags), (uint)SCAR_QW4_SPEC_MAX_BATCH);
    uint h_str = scar_core_qw4_spec_q15_head_stride(rl, bmax);
    uint hkv   = gid.y;
    uint idx   = gid.x;
    if (n_acc <= 1u || h_str == 0u || hkv >= n_kv || idx >= h_str) return;

    uint  n_draft = n_acc - 1u;
    ulong sb_str  = ulong(n_kv) * ulong(h_str);
    ulong h_off   = ulong(hkv) * ulong(h_str) + ulong(idx);
    uint  acc     = 0u;
    for (uint s = 0u; s < n_draft; ++s) {
        acc = scar_core_qw4_q15_sat_add_u32(acc, d_spec_q15[ulong(s) * sb_str + h_off]);
    }
    if (idx < rl) {
        if (acc > 0u) {
            ulong off = ulong(hkv) * ulong(rl) + ulong(idx);
            ring_attn_q15[off] = scar_core_qw4_q15_sat_add_u32(ring_attn_q15[off], acc);
        }
    } else if (idx < rl + bmax) {
        if (acc > 0u) {
            ulong off = ulong(hkv) * ulong(bmax) + ulong(idx - rl);
            biorth_attn_q15[off] = scar_core_qw4_q15_sat_add_u32(biorth_attn_q15[off], acc);
        }
    } else {
        uint u = idx - (rl + bmax);
        d_intra_q15[ulong(hkv) * ulong(SCAR_QW4_SC_PRE_BLK) + ulong(u)] = (u < n_acc) ? acc : 0u;
    }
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
                    uint wu = as_type<uint>(msl_f16_to_f32_finite(conv_w[wb + ulong(k)]));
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
                uint wu = as_type<uint>(msl_f16_to_f32_finite(conv_w[wb + ulong(k)]));
                uint xu = as_type<uint>(msl_sanitize_f32(conv_ring[ulong(slot) * ulong(pr) + ulong(c)]));
                msl_qw4_fma_2e_bits(wu, xu, acc_m, acc_e);
            }
            float cv = scar_core_c1_x_logistic_f32(
                msl_sanitize_f32((acc_m != 0.0f) ? msl_ldexp_2e_ftz_safe(acc_m, acc_e) : 0.0f));
            h_state[c] = msl_sanitize_f32(msl_sanitize_f32(h_state[c]) + msl_sanitize_f32(gv_scratch[c]) + cv);
        }
    }
}

/* Kernel QW4-8: Unified Elementwise / Grouped 2^E RMS / C^1 Gate-Mul / Residual / MoE Accum / SCache Finish / HC Contract / QSA De-interleave / SO(2) Q-Prep / Raw Act / Fused HC4+RMS / Fused ResAdd+HC-RMS.
 * Supports both B == 1 (tg_pos.y == 0) and batched prefill B <= SCAR_QW4_PREFILL_MAX_BATCH (tg_pos.y == b) across all 16 modes (0..15)! */
kernel void k_qw4_elem_op(
    constant ScarGpuQw4ElemParams& ep [[buffer(0)]],
    device const float* buf_a   [[buffer(1)]],
    device const float* buf_b   [[buffer(2)]],
    device const float* buf_c   [[buffer(3)]],
    device float*       buf_out [[buffer(4)]],
    device float*       buf_d   [[buffer(5)]], /* shared_gate[B] (RO) in mode==3u; optional q_pre_f16 out in mode==10u (bit31); out_h_tmp in mode==15u */
    device const uint*  aux_meta [[buffer(6)]], /* mode==3u ((ep.aux1&2u)!=0u && b==0u): [0..K-1] router-order perm */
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
        /* Wave S1/L2 (B1 + L-A): SCache finish: buf_a=y_sc[B*o_in], buf_b=uscar_tmp[q_rows*D + n_q] (single-token b==0), buf_c=q_raw[B*2*o_in] (if aux1), buf_out=y_o_in[B*o_in].
         * ep.aux0 in SCAR_QW4_SCACHE_FINISH_USCAR_{NONE,LEGACY,PER_KV,PER_KV_REM}; ep.num_groups = pack(gqa_rep, hd) when PER_KV*. */
        uint b    = tg_pos.y;
        uint o_in = ep.dim;
        uint D    = max(ep.group_dim, 1u);
        uint idx  = tg_pos.x * tg_size + tid;
        if (idx < o_in) {
            ulong o_off = ulong(b) * ulong(o_in) + ulong(idx);
            float v = msl_sanitize_f32(buf_a[o_off]);
            if (ep.aux0 != SCAR_QW4_SCACHE_FINISH_USCAR_NONE && b == 0u) {
                float inj = scar_core_qw4_uscar_finish_inj_f32(buf_b, idx, o_in, D, ep.aux0, ep.num_groups);
                v = msl_sanitize_f32(v + inj);
            }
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
                    val = msl_ldexp_2e_ftz_safe(acc_m * im, scar_core_sat_add_i32(acc_e, ie));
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
        /* Wave D1/S1: Anchor-layer Online-RRR observation capture into buf_out[obs_idx * (2*D + 4)]:
         *   [0..D-1]   = qu_D (from buf_a = d_work_sc)
         *   [D..2*D-1] = V_rem / per-hkv / legacy folded y_sc (from buf_b = d_work_e + o_off, length o_in = ep.group_dim)
         *   [2*D]      = surp/innov (from aux_meta[SCAR_QW4_SC_META_INNOV_IDX])
         * ep.num_groups = scar_core_qw4_uscar_pack_geom_u32(n_kv, hd) (0u selects legacy fold). */
        uint D      = ep.dim;
        uint o_in   = ep.group_dim;
        uint q_fold = (ep.aux0 > 0u) ? ep.aux0 : scar_core_qw4_uscar_q_fold(o_in, D);
        uint obs_i  = ep.aux1;
        uint n_kv   = scar_core_qw4_uscar_unpack_hi_u32(ep.num_groups);
        uint hd     = scar_core_qw4_uscar_unpack_hd_u32(ep.num_groups);
        uint c      = tg_pos.x * tg_size + tid;
        if (c < D) {
            ulong dst_base = ulong(obs_i) * ulong(scar_core_qw4_uscar_cap_row_floats(D));
            buf_out[dst_base + ulong(c)] = msl_sanitize_f32(buf_a[ulong(c)]);
            buf_out[dst_base + ulong(D) + ulong(c)] =
                scar_core_qw4_uscar_fold_coord_2e_f32(buf_b, c, D, o_in, n_kv, hd, q_fold);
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
                                float qs    = msl_ldexp_2e_ftz_safe(raw, -qe);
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
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_HC4_CONTRACT_RMS_2E) {
        /* Wave M4: Fused hc=4 contraction + 2^E RMSNorm (buf_a=h_norm[B*4*D], buf_b=mix_raw[B*4*D], buf_c=norm_w[D], buf_out=y_norm[B*D]).
         * Grid=(1, B, 1), ep.dim=D, ep.aux0=has_w, ep.aux1=add_one_w (0 d_x_in DRAM traffic for D <= 8*tg_size!). */
        uint  b         = tg_pos.y;
        uint  D         = ep.dim;
        bool  has_w     = (ep.aux0 != 0u);
        bool  add_one_w = (ep.aux1 != 0u);
        ulong h_base    = ulong(b) * 4UL * ulong(D);
        device float* out_b = buf_out + ulong(b) * ulong(D);
        if (D <= 8u * tg_size) {
            float rx[8];
            uint local_amax_u = 0u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint c = tid + k * tg_size;
                float xv = 0.0f;
                if (c < D) {
                    ulong hc0 = h_base + ulong(c);
                    xv = scar_core_qw4_hc4_contract_2e_f32(
                        buf_a[hc0 + 0UL * ulong(D)], buf_a[hc0 + 1UL * ulong(D)],
                        buf_a[hc0 + 2UL * ulong(D)], buf_a[hc0 + 3UL * ulong(D)],
                        buf_b[hc0 + 0UL * ulong(D)], buf_b[hc0 + 1UL * ulong(D)],
                        buf_b[hc0 + 2UL * ulong(D)], buf_b[hc0 + 3UL * ulong(D)]);
                }
                rx[k] = xv;
                uint ax_u = as_type<uint>(xv) & 0x7FFFFFFFu;
                if (ax_u > local_amax_u) local_amax_u = ax_u;
            }
            msl_qw4_rms_norm_2e_rx8_finish(rx, local_amax_u, buf_c, has_w, add_one_w, D, out_b, s_red, s_ured, tid, tg_size);
        } else {
            for (uint c = tid; c < D; c += tg_size) {
                ulong hc0 = h_base + ulong(c);
                out_b[c] = scar_core_qw4_hc4_contract_2e_f32(
                    buf_a[hc0 + 0UL * ulong(D)], buf_a[hc0 + 1UL * ulong(D)],
                    buf_a[hc0 + 2UL * ulong(D)], buf_a[hc0 + 3UL * ulong(D)],
                    buf_b[hc0 + 0UL * ulong(D)], buf_b[hc0 + 1UL * ulong(D)],
                    buf_b[hc0 + 2UL * ulong(D)], buf_b[hc0 + 3UL * ulong(D)]);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            msl_qw4_rms_norm_2e_generic<true>(out_b, buf_c, has_w, add_one_w, D, out_b, s_red, s_ured, tid, tg_size);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E) {
        /* Wave M4: Fused residual add into h_state + next HC 2^E RMSNorm into d_h_tmp (buf_a=sub_out[B*D], buf_b=hc_inj[B*hc],
         * buf_c=hc_norm_w[hc*D], buf_out=h_state[B*hc*D] in-place, buf_d=out_h_tmp[B*hc*D]). Grid=(hc, B, 1). */
        uint  g         = tg_pos.x;
        uint  b         = tg_pos.y;
        uint  D         = ep.dim;
        uint  hc        = max(ep.num_groups, 1u);
        if (g >= hc) return;
        bool  has_inj   = (scar_core_qw4_res_hc_rms_has_inj(ep.aux0) != 0);
        bool  has_w     = (scar_core_qw4_res_hc_rms_has_w(ep.aux0) != 0);
        bool  add_one_w = (ep.aux1 != 0u);
        float iw        = has_inj ? msl_sanitize_f32(buf_b[ulong(b) * ulong(hc) + ulong(g)]) : 1.0f;
        device const float* sub_b = buf_a + ulong(b) * ulong(D);
        ulong h_off               = (ulong(b) * ulong(hc) + ulong(g)) * ulong(D);
        device float*       h_s   = buf_out + h_off;
        device float*       ht_s  = buf_d   + h_off;
        device const float* w_g   = buf_c   + ulong(g) * ulong(D);
        if (D <= 8u * tg_size) {
            float rx[8];
            uint local_amax_u = 0u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint c = tid + k * tg_size;
                float hv = 0.0f;
                if (c < D) {
                    float add = msl_sanitize_f32(sub_b[c]);
                    hv = msl_sanitize_f32(msl_sanitize_f32(h_s[c]) + iw * add);
                    h_s[c] = hv;
                }
                rx[k] = hv;
                uint ax_u = as_type<uint>(hv) & 0x7FFFFFFFu;
                if (ax_u > local_amax_u) local_amax_u = ax_u;
            }
            msl_qw4_rms_norm_2e_rx8_finish(rx, local_amax_u, w_g, has_w, add_one_w, D, ht_s, s_red, s_ured, tid, tg_size);
        } else {
            for (uint c = tid; c < D; c += tg_size) {
                float add = msl_sanitize_f32(sub_b[c]);
                h_s[c] = msl_sanitize_f32(msl_sanitize_f32(h_s[c]) + iw * add);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            msl_qw4_rms_norm_2e_generic<true>(h_s, w_g, has_w, add_one_w, D, ht_s, s_red, s_ured, tid, tg_size);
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

    const float inv_t = scar_core_sanitize_inv_temp_f32(sp.inv_temp);
    uint  local_fin  = 0u;
    float local_zmax = -SCAR_FLT_MAX_F32;
    float loc_top[SCAR_CAP_MARGIN_TOP_K];
    for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) loc_top[j] = -SCAR_FLT_MAX_F32;
    uint  loc_cnt = 0u;
    ulong stride = ulong(num_tgs) * ulong(tg_size);
    for (ulong i64 = ulong(tg_x) * ulong(tg_size) + ulong(tid); i64 < ulong(V); i64 += stride) {
        uint i = uint(i64);
        float lv = logits_in[i];
        if (scar_core_isfinite_f32(lv)) local_fin = 1u;
        float v_raw = msl_sanitize_f32(lv);
        /* Exp 5: Top-8 margin m_8 tracks raw pre-penalty, unscaled logits (0 repulsion distortion, 0 inv_t unscaling). */
        msl_top8_insert_f32(loc_top, loc_cnt, v_raw);
        float v = v_raw;
        if ((rlen > 0u || lnext < V) && ((s_bloom[(i >> 5) & 7u] & (1u << (i & 31u))) != 0u)) {
            int in_rec = 0;
            int in_cyc = 0;
            if (al_pen > 0.0f) {
                for (uint r = 0u; r < rlen; ++r) {
                    if (s_rec[r] == i) { in_rec = 1; break; }
                }
            }
            if (r_pen > 0.0f) {
                if (i == lnext) {
                    in_cyc = 1;
                } else {
                    for (uint k = 0u; k < cyc_p; ++k) {
                        if (s_cyc[k] == i) { in_cyc = 1; break; }
                    }
                }
            }
            float pen = scar_core_qw4_repulsion_pen_f32(in_rec, in_cyc, al_pen, r_pen);
            if (pen > 0.0f) {
                v = msl_sanitize_f32(v - pen);
            }
        }
        v = msl_sanitize_f32(v * inv_t);
        logits_work[i] = v;
        if (v > local_zmax) local_zmax = v;
    }

    uint  any_f = msl_tg_reduce_max_uint(local_fin, s_idx, tid, tg_size);
    float zmax  = msl_tg_reduce_max(local_zmax, s_red, tid, tg_size);
    uint cur = 0u;
    uint k_out = 0u;
    for (uint j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) {
        float cand_v = (cur < loc_cnt) ? loc_top[cur] : -SCAR_FLT_MAX_F32;
        float best_v = msl_tg_reduce_max(cand_v, s_red, tid, tg_size);
        uint  cand_t = (cur < loc_cnt && cand_v == best_v) ? tid : 0xFFFFFFFFu;
        uint  win_t  = msl_tg_reduce_min_uint(cand_t, s_idx, tid, tg_size);
        if (win_t == 0xFFFFFFFFu) break;
        if (tid == win_t) ++cur;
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
    /* Wave 2M-3 / Exp 5: Always-on exact pre-penalty raw-logit Top-8 margin m_8 via Stage-1 per-TG Top-8 SRAM merge (0 DRAM scan). */
    float top8_raw[SCAR_CAP_MARGIN_TOP_K];
    float cap_m8 = msl_top8_margin_tg_top8(
        tg_top8_val, tg_top8_cnt, V, s_red, s_idx, tid, tg_size, top8_raw);
    /* Wave 1A: Temperature-invariant raw T=1.0 Top-8 epistemic vacuum gate (TG-uniform, 0 B VRAM, 0 false positives). */
    if (scar_core_sanitize_inv_temp_f32(sp.inv_temp) > 1.0f && sp.vacuum_kappa > 0.0f) {
        float raw_vac_maxp = 0.0f;
        uint  raw_vac_supp = 0u;
        const uint k_top8 = min(SCAR_CAP_MARGIN_TOP_K, V);
        if (scar_core_tsallis15_raw_top8_vac_triggers_f32(top8_raw, k_top8, sp.vacuum_kappa,
                                                          &raw_vac_maxp, &raw_vac_supp) != 0) {
            if (tid == 0u) {
                out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                out_meta[1] = 1u;
                out_meta[2] = raw_vac_supp;
                out_meta[3] = as_type<uint>(raw_vac_maxp);
                out_meta[4] = as_type<uint>(cap_m8);
            }
            return;
        }
    }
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
            cap_gain_mult = scar_core_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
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
        cap_gain_mult = scar_core_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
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

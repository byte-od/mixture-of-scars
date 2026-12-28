/*
 * native/src/cuda/scar_qw4_cuda.cu
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign NVIDIA CUDA Inference Engine:
 *   - Full HBM-Resident Mode (~19.65 GiB total for Qwen4-35B INT4 T2 on 24/80/96 GB GPUs)
 *   - 100% Zero-Sync hot paths on a single non-blocking cudaStream_t (zero per-layer syncs)
 *   - Law-6 Pure .shared Pointer Discipline (0 mixed .shared/non-.shared LLVM IR on sm_80/89/120)
 *   - Exact Orthogonal-Adjoint Extended SC2DSCAR v2 Block-GEMV/GEMM (E8/E8-MS/D4/INT4-B64,
 *     FWHT-64/512/1024, COL_SPIKE_FP16, 2-bit & INT4_SCAR, RAW_FP16 Tier-2)
 *   - Strictly O(1) Persistent State (delta_bytes == 0):
 *       * 30x Gated DeltaNet (circular conv1d + C^1 rational decay/gate + 2^E L2, canonical [nv,kd,vd])
 *       * 10x Transplanted Sovereign SCache MH O(1) (W_fast + SlidingRing + Sinks +
 *         Hardware-FP64 BiorthogonalDualWheel Schur-Woodbury/Cholesky + .uscar v2 Zero-Sync query)
 *       * Layer-1 PLE/Engram (CPU O(1) mmap SCARENG1 -> 8 KiB pinned H2D)
 *       * Surgical < 1 ms GDPR 0x00 VRAM mirror erasure + Online RRR + Biorth drain ring
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC + anti-loop
 *   - Exact cross-backend SCARQW4S v1 state snapshots (CPU <-> Metal <-> CUDA, transactional)
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <cuda_runtime.h>
#include "scar_cuda_common.cuh"
#include "scar_qw4_internal.h"
#include "scar_operator_core.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif
#include <vector>

/* ============================================================================
 * 1. Law-6 Pure-Device Scalar & 2^E Helpers (Zero Mixed Addrspace, Zero std::min/max)
 * ============================================================================ */

SCAR_DEV uint32_t qw4_cu_min_u32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
SCAR_DEV uint32_t qw4_cu_max_u32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

SCAR_DEV uint32_t qw4_cu_ctz_u32(uint32_t x) {
    return (x != 0u) ? (uint32_t)(__ffs((int)x) - 1) : 32u;
}

SCAR_DEV uint16_t qw4_cu_ld_u16(const uint8_t* base, size_t off) {
    return (uint16_t)((uint32_t)base[off] | ((uint32_t)base[off + 1u] << 8));
}

SCAR_DEV int16_t qw4_cu_ld_i16(const uint8_t* base, size_t off) {
    return (int16_t)qw4_cu_ld_u16(base, off);
}

SCAR_DEV uint32_t qw4_cu_ld_u32(const uint8_t* base, size_t off) {
    return (uint32_t)base[off]
         | ((uint32_t)base[off + 1u] << 8)
         | ((uint32_t)base[off + 2u] << 16)
         | ((uint32_t)base[off + 3u] << 24);
}

SCAR_DEV uint64_t qw4_cu_ld_u64(const uint8_t* base, size_t off) {
    return (uint64_t)qw4_cu_ld_u32(base, off)
         | ((uint64_t)qw4_cu_ld_u32(base, off + 4u) << 32);
}

SCAR_DEV float qw4_cu_f16_to_f32_finite(uint16_t sh) {
    return scar_core_f16_bits_to_f32_finite((uint32_t)sh);
}

SCAR_DEV float qw4_cu_frexp_ieee_bits(uint32_t u, int* out_e) {
    return scar_core_frexp_ieee_bits(u, out_e);
}

SCAR_DEV float qw4_cu_ldexp_2e_safe(float x, int e) {
    return scar_core_ldexp_bits_f32(scar_dev_sanitize(x), e);
}

SCAR_DEV void qw4_cu_add_scaled_2e_f32(
    float am, int ae, float bm, int be, float* out_m, int* out_e
) {
    scar_core_add_scaled_2e_f32(am, ae, bm, be, out_m, out_e);
}

SCAR_DEV void qw4_cu_fma_2e_bits(uint32_t au, uint32_t bu, float* acc_m, int* acc_e) {
    scar_core_fma_2e_bits(au, bu, acc_m, acc_e);
}

SCAR_DEV float qw4_cu_ring_load_f32(
    const void* ring_buf,
    const uint32_t* ring_aux,
    uint32_t kv_exp_off,
    uint32_t rl,
    uint32_t gslot,
    uint32_t kv_dim,
    uint32_t hd,
    uint32_t c,
    int is_fp16,
    int is_v
) {
    size_t elem = (size_t)gslot * (size_t)kv_dim + (size_t)c;
    if (!is_fp16) {
        return scar_dev_sanitize(((const float*)ring_buf)[elem]);
    }
    uint32_t hkv = c / hd;
    uint32_t pk = ring_aux[(size_t)kv_exp_off + (size_t)hkv * (size_t)rl + (size_t)gslot];
    int e_store = is_v ? scar_core_qw4_ring_fp16_unpack_v_exp(pk)
                       : scar_core_qw4_ring_fp16_unpack_k_exp(pk);
    uint16_t h16 = ((const uint16_t*)ring_buf)[elem];
    return scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)h16, e_store);
}

SCAR_DEV float qw4_cu_unscale_bilateral_2e_f32(
    float eq_m, uint16_t rm_h, int total_e_rm, uint16_t cm_h, int ce2
) {
    float rm = qw4_cu_f16_to_f32_finite(rm_h);
    float cm = qw4_cu_f16_to_f32_finite(cm_h);
    if (eq_m == 0.0f || !(rm > 0.0f) || !(cm > 0.0f)) return 0.0f;
    int rme = 0, cme = 0;
    float rmm = qw4_cu_frexp_ieee_bits(__float_as_uint(rm), &rme);
    float cmm = qw4_cu_frexp_ieee_bits(__float_as_uint(cm), &cme);
    float prod = (eq_m * rmm) * cmm;
    return qw4_cu_ldexp_2e_safe(prod, total_e_rm + ce2 + rme + cme);
}

SCAR_DEV float qw4_cu_unscale_row_2e_f32(float val_m, int val_e, uint16_t rm_h, int re2) {
    float rm = qw4_cu_f16_to_f32_finite(rm_h);
    if (val_m == 0.0f || !(rm > 0.0f)) return 0.0f;
    int rme = 0;
    float rmm = qw4_cu_frexp_ieee_bits(__float_as_uint(rm), &rme);
    return qw4_cu_ldexp_2e_safe(val_m * rmm, val_e + re2 + rme);
}

SCAR_DEV uint32_t qw4_cu_block_scale_bits(const uint8_t* blob, ScarGpuBlockGemvParams gp, uint32_t blk) {
    uint32_t sidx = scar_core_sci2d_scale_idx(blk, gp.subflags2d);
    if ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) {
        uint16_t sh = qw4_cu_ld_u16(blob, (size_t)gp.scales_offset + (size_t)sidx * 2u);
        return __float_as_uint(qw4_cu_f16_to_f32_finite(sh));
    }
    return qw4_cu_ld_u32(blob, (size_t)gp.scales_offset + (size_t)sidx * 4u);
}

SCAR_DEV float qw4_cu_dot4(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

SCAR_DEV float qw4_cu_int4_dot16_u64(uint64_t w64, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint32_t w0 = (uint32_t)(w64 & 0xFFFFFFFFULL);
    uint32_t w1 = (uint32_t)(w64 >> 32);
    float s0 = (float)scar_core_int4_unpack_nibble_i32((w0 >>  0) & 0x0Fu) * x0.x
             + (float)scar_core_int4_unpack_nibble_i32((w0 >>  4) & 0x0Fu) * x0.y
             + (float)scar_core_int4_unpack_nibble_i32((w0 >>  8) & 0x0Fu) * x0.z
             + (float)scar_core_int4_unpack_nibble_i32((w0 >> 12) & 0x0Fu) * x0.w;
    float s1 = (float)scar_core_int4_unpack_nibble_i32((w0 >> 16) & 0x0Fu) * x1.x
             + (float)scar_core_int4_unpack_nibble_i32((w0 >> 20) & 0x0Fu) * x1.y
             + (float)scar_core_int4_unpack_nibble_i32((w0 >> 24) & 0x0Fu) * x1.z
             + (float)scar_core_int4_unpack_nibble_i32((w0 >> 28) & 0x0Fu) * x1.w;
    float s2 = (float)scar_core_int4_unpack_nibble_i32((w1 >>  0) & 0x0Fu) * x2.x
             + (float)scar_core_int4_unpack_nibble_i32((w1 >>  4) & 0x0Fu) * x2.y
             + (float)scar_core_int4_unpack_nibble_i32((w1 >>  8) & 0x0Fu) * x2.z
             + (float)scar_core_int4_unpack_nibble_i32((w1 >> 12) & 0x0Fu) * x2.w;
    float s3 = (float)scar_core_int4_unpack_nibble_i32((w1 >> 16) & 0x0Fu) * x3.x
             + (float)scar_core_int4_unpack_nibble_i32((w1 >> 20) & 0x0Fu) * x3.y
             + (float)scar_core_int4_unpack_nibble_i32((w1 >> 24) & 0x0Fu) * x3.z
             + (float)scar_core_int4_unpack_nibble_i32((w1 >> 28) & 0x0Fu) * x3.w;
    return (s0 + s1) + (s2 + s3);
}

SCAR_DEV void qw4_cu_int4_unpack16_u64(uint64_t w64, float4* q0, float4* q1, float4* q2, float4* q3) {
    uint32_t w0 = (uint32_t)(w64 & 0xFFFFFFFFULL);
    uint32_t w1 = (uint32_t)(w64 >> 32);
    q0->x = (float)scar_core_int4_unpack_nibble_i32((w0 >>  0) & 0x0Fu);
    q0->y = (float)scar_core_int4_unpack_nibble_i32((w0 >>  4) & 0x0Fu);
    q0->z = (float)scar_core_int4_unpack_nibble_i32((w0 >>  8) & 0x0Fu);
    q0->w = (float)scar_core_int4_unpack_nibble_i32((w0 >> 12) & 0x0Fu);
    q1->x = (float)scar_core_int4_unpack_nibble_i32((w0 >> 16) & 0x0Fu);
    q1->y = (float)scar_core_int4_unpack_nibble_i32((w0 >> 20) & 0x0Fu);
    q1->z = (float)scar_core_int4_unpack_nibble_i32((w0 >> 24) & 0x0Fu);
    q1->w = (float)scar_core_int4_unpack_nibble_i32((w0 >> 28) & 0x0Fu);
    q2->x = (float)scar_core_int4_unpack_nibble_i32((w1 >>  0) & 0x0Fu);
    q2->y = (float)scar_core_int4_unpack_nibble_i32((w1 >>  4) & 0x0Fu);
    q2->z = (float)scar_core_int4_unpack_nibble_i32((w1 >>  8) & 0x0Fu);
    q2->w = (float)scar_core_int4_unpack_nibble_i32((w1 >> 12) & 0x0Fu);
    q3->x = (float)scar_core_int4_unpack_nibble_i32((w1 >> 16) & 0x0Fu);
    q3->y = (float)scar_core_int4_unpack_nibble_i32((w1 >> 20) & 0x0Fu);
    q3->z = (float)scar_core_int4_unpack_nibble_i32((w1 >> 24) & 0x0Fu);
    q3->w = (float)scar_core_int4_unpack_nibble_i32((w1 >> 28) & 0x0Fu);
}

SCAR_DEV int qw4_cu_f32x4_is_fast_normal(float4 v) {
    return (scar_core_qw4_f32_is_fast_normal(v.x) &&
            scar_core_qw4_f32_is_fast_normal(v.y) &&
            scar_core_qw4_f32_is_fast_normal(v.z) &&
            scar_core_qw4_f32_is_fast_normal(v.w)) ? 1 : 0;
}

/* Law-6 Pure-Block Cooperative 2^E Reductions (Fixed 256 or 128 threads, ZERO generic SMEM pointers) */
SCAR_DEV void qw4_cu_rms_norm_2e_dev_256(
    const float* x, const float* w, int has_w, int add_one_w, uint32_t dim, float* out,
    uint32_t tid
) {
    const int warp = (int)(tid >> 5);
    const int lane = (int)(tid & 31u);
    uint32_t local_amax_u = 0u;
    for (uint32_t c = tid; c < dim; c += 256u) {
        uint32_t u = __float_as_uint(scar_dev_sanitize(x[c])) & 0x7FFFFFFFu;
        if (u > local_amax_u) local_amax_u = u;
    }
    uint32_t amax_u = scar_dev_coop256_reduce_max_u32(local_amax_u, warp, lane);
    if (amax_u == 0u) {
        for (uint32_t c = tid; c < dim; c += 256u) out[c] = 0.0f;
        __syncthreads();
        return;
    }
    int e_max = 0;
    (void)qw4_cu_frexp_ieee_bits(amax_u, &e_max);
    double lsum = 0.0;
    for (uint32_t c = tid; c < dim; c += 256u) {
        double xs = (double)qw4_cu_ldexp_2e_safe(x[c], -e_max);
        lsum += xs * xs;
    }
    double sum_sq = scar_dev_coop256_reduce_sum_f64(lsum, warp, lane);
    float mean_sq = (dim > 0u) ? (float)(sum_sq / (double)dim) : 0.0f;
    float inv_rms = scar_core_sat_inv_rms_2e_f32(mean_sq, e_max);
    for (uint32_t c = tid; c < dim; c += 256u) {
        float xs = qw4_cu_ldexp_2e_safe(x[c], -e_max);
        float wv = 1.0f;
        if (has_w) {
            float raw_w = scar_dev_sanitize(w[c]);
            wv = add_one_w ? (1.0f + raw_w) : raw_w;
        }
        out[c] = scar_dev_sanitize((xs * inv_rms) * wv);
    }
    __syncthreads();
}

/* Law-6 static address-space specialization: UseSmem=true instantiates pure .shared, UseSmem=false pure .global.
 * When RetKnorm=true, returns packed uint32_t 2^E knorm (0u if zero); otherwise returns 1u if nonzero, 0u if zero. */
template <uint32_t CTA_N, bool SatL2, bool UseSmem, bool RetKnorm = false>
SCAR_DEV uint32_t qw4_cu_unit_row_2e(float* vec, uint32_t dim, uint32_t tid) {
    static_assert(CTA_N == 128u || CTA_N == 256u, "qw4_cu_unit_row_2e requires CTA_N in {128, 256}");
    const int warp = (int)(tid >> 5);
    const int lane = (int)(tid & 31u);
    uint32_t local_amax_u = 0u;
    for (uint32_t c = tid; c < dim; c += CTA_N) {
        uint32_t u = __float_as_uint(scar_dev_sanitize(vec[c])) & 0x7FFFFFFFu;
        if (u > local_amax_u) local_amax_u = u;
    }
    uint32_t amax_u = 0u;
    if constexpr (CTA_N == 256u) amax_u = scar_dev_coop256_reduce_max_u32(local_amax_u, warp, lane);
    else                         amax_u = scar_dev_coop128_reduce_max_u32(local_amax_u, warp, lane);
    if (amax_u == 0u) {
        for (uint32_t c = tid; c < dim; c += CTA_N) vec[c] = 0.0f;
        __syncthreads();
        return 0u;
    }
    int e_max = 0;
    (void)qw4_cu_frexp_ieee_bits(amax_u, &e_max);
    double lsum = 0.0;
    for (uint32_t c = tid; c < dim; c += CTA_N) {
        double xs = (double)qw4_cu_ldexp_2e_safe(vec[c], -e_max);
        lsum += xs * xs;
    }
    double sum_sq = 0.0;
    if constexpr (CTA_N == 256u) sum_sq = scar_dev_coop256_reduce_sum_f64(lsum, warp, lane);
    else                         sum_sq = scar_dev_coop128_reduce_sum_f64(lsum, warp, lane);
    float inv_nrm = 0.0f;
    double nrm = 0.0;
    if constexpr (SatL2) {
        inv_nrm = scar_core_sat_inv_rms_2e_f32((float)sum_sq, e_max);
    } else {
        nrm = sqrt(fmax(sum_sq, 0.0));
        inv_nrm = (nrm > (double)SCAR_UNIT_NORM_EPS_F32) ? (float)(1.0 / nrm) : (1.0f / SCAR_UNIT_NORM_EPS_F32);
    }
    for (uint32_t c = tid; c < dim; c += CTA_N) {
        vec[c] = scar_dev_sanitize(qw4_cu_ldexp_2e_safe(vec[c], -e_max) * inv_nrm);
    }
    __syncthreads();
    if constexpr (RetKnorm) {
        static_assert(!SatL2, "qw4_cu_unit_row_2e: SatL2 is incompatible with RetKnorm");
        return scar_core_knorm_pack_u32((float)nrm, e_max);
    }
    return 1u;
}

template <uint32_t CTA_N, bool UseSmem>
SCAR_DEV void qw4_cu_so2_rotate_head(
    float* head_vec, uint32_t rot_dim, uint32_t step_u32, int neg_sign, float base_freq, uint32_t tid
) {
    if (rot_dim < 2u || step_u32 == 0u) return;
    uint32_t half_r = rot_dim >> 1;
    for (uint32_t k = tid; k < half_r; k += CTA_N) {
        float inv_f = scar_core_so2_inv_freq_base_f32(k, rot_dim, base_freq);
        float ang   = scar_core_so2_angle_u32_f32(step_u32, neg_sign, inv_f);
        float y0 = 0.0f, y1 = 0.0f;
        scar_core_so2_rotate_pair_f32(head_vec[k], head_vec[half_r + k], ang, &y0, &y1);
        head_vec[k]          = y0;
        head_vec[half_r + k] = y1;
    }
}

SCAR_DEV void qw4_cu_fwht_pow2_smem_256(float* s_buf, uint32_t n, uint32_t tid) {
    uint32_t half_n = n >> 1;
    #pragma unroll 1
    for (uint32_t h = 1u; h < n; h <<= 1) {
        uint32_t step = h << 1;
        for (uint32_t p = tid; p < half_n; p += 256u) {
            uint32_t blk = p / h;
            uint32_t off = p - blk * h;
            uint32_t i0 = blk * step + off;
            uint32_t i1 = i0 + h;
            float a = s_buf[i0];
            float b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_s = scar_core_fwht_inv_sqrt_f32(n);
    for (uint32_t i = tid; i < n; i += 256u) {
        s_buf[i] = scar_dev_sanitize(s_buf[i] * inv_s);
    }
    __syncthreads();
}

SCAR_DEV const uint8_t* qw4_cu_resolve_gemv_slot(
    ScarGpuBlockGemvParams standalone_gp,
    const uint8_t* blob_base,
    const ScarGpuMoeExpertSlot* moe_slots,
    const uint32_t* topk_ids,
    ScarGpuQw4ElemParams ep,
    uint32_t slot_y,
    ScarGpuBlockGemvParams* out_gp
) {
    if (ep.mode == 0u) {
        *out_gp = standalone_gp;
        return blob_base;
    }
    uint32_t idx = 0u;
    if (ep.mode == 1u) {
        uint32_t eid = topk_ids[slot_y];
        idx = eid * 2u + 0u;
    } else if (ep.mode == 2u) {
        uint32_t eid = topk_ids[slot_y];
        idx = eid * 2u + 1u;
    } else if (ep.mode == 3u) {
        idx = ep.aux0;
    } else {
        /* mode == 4u or 5u: grouped MoE assign_eid[slot_y] * 2 + ep.aux0 (0=gate_up, 1=down) */
        uint32_t eid = topk_ids[slot_y];
        idx = eid * 2u + ep.aux0;
    }
    ScarGpuMoeExpertSlot sl = moe_slots[idx];
    *out_gp = sl.gemv;
    return blob_base + (size_t)sl.blob_rel_offset;
}

SCAR_DEV int qw4_cu_scan_tile_e_span(
    const int32_t* tile_e, size_t t_off, uint32_t n_tiles, uint32_t lane, int fp16_scales, int* out_max_e
) {
    int l_max = SCAR_QW4_EMPTY_EXP_SENTINEL;
    int l_min = -SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint32_t ti = lane; ti < n_tiles; ti += 32u) {
        int tv = tile_e[t_off + (size_t)ti];
        if (tv > SCAR_QW4_EMPTY_EXP_FLOOR) {
            if (tv > l_max) l_max = tv;
            if (tv < l_min) l_min = tv;
        }
    }
    int t_max = l_max;
    int t_min = l_min;
    for (int off = 16; off > 0; off >>= 1) {
        int omx = __shfl_xor_sync(SCAR_FULL_WARP_MASK, t_max, off);
        int omn = __shfl_xor_sync(SCAR_FULL_WARP_MASK, t_min, off);
        if (omx > t_max) t_max = omx;
        if (omn < t_min) t_min = omn;
    }
    *out_max_e = t_max;
    if (!fp16_scales || t_max <= SCAR_QW4_EMPTY_EXP_FLOOR || t_min > t_max) return 0;
    return ((t_max - t_min) <= SCAR_QW4_FAST_TILE_E_SPAN) ? 1 : 0;
}

SCAR_DEV void qw4_cu_block_accum_hybrid(
    float pdot, uint32_t bs_u, int te, int fast_ok, float t_scale, uint32_t lane, uint32_t sub4,
    float* fast_acc, float* lane_m, int* lane_e
) {
    /* Exact 4-lane convergent group mask (required on sm_75..sm_120 ITS when sibling group4s diverge!) */
    const uint32_t g4_mask = 0xFu << (lane & 28u);
    float psum = pdot;
    psum += __shfl_xor_sync(g4_mask, psum, 1);
    psum += __shfl_xor_sync(g4_mask, psum, 2);
    if (sub4 != 0u) return;
    if (psum == 0.0f || !scar_core_isfinite_f32(psum)) return;
    uint32_t pu = __float_as_uint(psum) & 0x7FFFFFFFu;
    if (fast_ok &&
        bs_u >= SCAR_QW4_FAST_BS_MIN_BITS && bs_u <= SCAR_QW4_FAST_PDOT_MAX_BITS &&
        pu >= SCAR_QW4_FAST_PDOT_MIN_BITS && pu <= SCAR_QW4_FAST_PDOT_MAX_BITS) {
        float term = (psum * __uint_as_float(bs_u)) * t_scale;
        if (scar_core_isfinite_f32(term)) {
            float nxt = *fast_acc + term;
            if (scar_core_isfinite_f32(nxt)) {
                *fast_acc = nxt;
                return;
            }
        }
    }
    int pe = 0, bse = 0;
    float pm = qw4_cu_frexp_ieee_bits(__float_as_uint(psum), &pe);
    float bsm = qw4_cu_frexp_ieee_bits(bs_u, &bse);
    qw4_cu_add_scaled_2e_f32(*lane_m, *lane_e, pm * bsm, pe + bse + te, lane_m, lane_e);
}

SCAR_DEV void qw4_cu_merge_fast_acc_2e(
    float fast_acc, int t_max_e, uint32_t lane, float* lane_m, int* lane_e
) {
    float fsum = scar_warp_reduce_sum(fast_acc);
    if (lane == 0u && fsum != 0.0f && scar_core_isfinite_f32(fsum) && t_max_e > SCAR_QW4_EMPTY_EXP_FLOOR) {
        int fe = 0;
        float fm = qw4_cu_frexp_ieee_bits(__float_as_uint(fsum), &fe);
        qw4_cu_add_scaled_2e_f32(*lane_m, *lane_e, fm, fe + t_max_e, lane_m, lane_e);
    }
}

SCAR_DEV float qw4_cu_warp_finalize_row_2e(
    float lane_m, int lane_e, uint16_t rm_h, int re2, uint32_t lane
) {
    int l_key = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
    int row_max_e = scar_warp_reduce_max_i32(l_key);
    float scaled = (lane_m != 0.0f && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR)
        ? qw4_cu_ldexp_2e_safe(lane_m, lane_e - row_max_e) : 0.0f;
    float rsum = scar_warp_reduce_sum(scaled);
    if (lane == 0u && row_max_e > SCAR_QW4_EMPTY_EXP_FLOOR && rsum != 0.0f && scar_core_isfinite_f32(rsum)) {
        int se = 0;
        float sm = qw4_cu_frexp_ieee_bits(__float_as_uint(rsum), &se);
        return qw4_cu_unscale_row_2e_f32(sm, row_max_e + se, rm_h, re2);
    }
    return 0.0f;
}

/* ============================================================================
 * 2. Sovereign CUDA Kernels (21 Kernels, 100% Law-6 Pure .shared)
 * ============================================================================ */

/* Twisted-E8 compact register octad decoder from single canonical e8_lut4 (Law-6 pure local regs). */
SCAR_DEV void qw4_cu_e8_unpack_octad(const float4* e8_lut4, uint8_t code, float out8[8]) {
    uint32_t loff = (uint32_t)code * 2u;
    float4 a = e8_lut4[loff + 0u];
    float4 b = e8_lut4[loff + 1u];
    out8[0] = a.x; out8[1] = a.y; out8[2] = a.z; out8[3] = a.w;
    out8[4] = b.x; out8[5] = b.y; out8[6] = b.z; out8[7] = b.w;
}

SCAR_DEV void qw4_cu_twisted_decode_octad(
    const float4* e8_lut4,
    uint32_t codec_mode,
    uint8_t c1,
    uint8_t c2,
    uint8_t c3,
    uint32_t m2,
    float4* out_lv0,
    float4* out_lv1
) {
    float w8[8];
    if (c1 != 0u) {
        qw4_cu_e8_unpack_octad(e8_lut4, c1, w8);
        if (codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8 && m2 > 0u) {
            scar_core_twisted_e8_butterfly_inplace_f32(m2 - 1u, 0, w8);
        }
    } else {
        for (uint32_t k = 0u; k < 8u; ++k) w8[k] = 0.0f;
    }
    float u[8];
    if (c2 != 0u) {
        qw4_cu_e8_unpack_octad(e8_lut4, c2, u);
        scar_core_twisted_e8_add_plane_f32(m2, SCAR_TWISTED_E8_RHO1_F32, u, w8);
    }
    if (codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 && c3 != 0u) {
        qw4_cu_e8_unpack_octad(e8_lut4, c3, u);
        scar_core_twisted_e8_add_plane_f32(1u, SCAR_TWISTED_E8_RHO2_F32, u, w8);
    }
    out_lv0->x = w8[0]; out_lv0->y = w8[1]; out_lv0->z = w8[2]; out_lv0->w = w8[3];
    out_lv1->x = w8[4]; out_lv1->y = w8[5]; out_lv1->z = w8[6]; out_lv1->w = w8[7];
}

/* Law-6 pure .shared 2 KiB E8H / E8H-10b orbit table union (128 threads x uint4 coalesced load; 0 generic .shared ptrs). */
union alignas(16) Qw4CuE8hLutSmem {
    uint4    u4[128];
    uint16_t u16[SCAR_E8H10_LUT_LEN];
};
static_assert(sizeof(Qw4CuE8hLutSmem) == 2048u, "Qw4CuE8hLutSmem must be 2048 B");

SCAR_DEV void qw4_cu_e8h_octad_from_pack(
    uint32_t pk,
    uint32_t h4,
    uint32_t rot_m,
    float4* out_lv0,
    float4* out_lv1
) {
    float w8[8];
    scar_core_e8h10_decode_pack_octad_f32(pk, h4, w8);
    if ((pk & 0xFFFFu) != 0xFFFFu && rot_m > 0u) {
        scar_core_twisted_e8_butterfly_inplace_f32(rot_m - 1u, 0, w8);
    }
    out_lv0->x = w8[0]; out_lv0->y = w8[1]; out_lv0->z = w8[2]; out_lv0->w = w8[3];
    out_lv1->x = w8[4]; out_lv1->y = w8[5]; out_lv1->z = w8[6]; out_lv1->w = w8[7];
}

SCAR_DEV float qw4_cu_e8h_octad_dot(uint32_t pk, uint32_t h4, float4 x0, float4 x1) {
    float4 lv0, lv1;
    qw4_cu_e8h_octad_from_pack(pk, h4, 0u, &lv0, &lv1);
    return qw4_cu_dot4(lv0, x0) + qw4_cu_dot4(lv1, x1);
}

SCAR_DEV int qw4_cu_twisted_load_sub4_codes(
    const uint8_t* blob,
    const ScarGpuBlockGemvParams& gp,
    size_t coff,
    uint32_t blk,
    uint32_t sub4,
    uint16_t* out_p1,
    uint16_t* out_p2,
    uint16_t* out_p3,
    uint16_t* out_rot16
) {
    int is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
    uint16_t p1 = qw4_cu_ld_u16(blob, coff + (size_t)sub4 * 2u);
    uint16_t p2 = qw4_cu_ld_u16(blob, coff + 8u + (size_t)sub4 * 2u);
    uint16_t p3 = is_triple ? qw4_cu_ld_u16(blob, coff + 16u + (size_t)sub4 * 2u) : 0u;
    if ((p1 | p2 | p3) == 0u) return 0;
    *out_p1    = p1;
    *out_p2    = p2;
    *out_p3    = p3;
    *out_rot16 = scar_core_sci2d_twisted_rot_active(gp.codec_mode, (uint32_t)p1, (uint32_t)p2)
        ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
    return 1;
}

/* Kernel 1: O(1) SC2DSCAR v2 embed_tokens lookup replicated to h_state[B * hc_count * D]. */
struct Qw4BatchTokIds {
    uint32_t ids[SCAR_QW4_PREFILL_MAX_BATCH];
};

__global__ void k_qw4_embed_lookup(
    ScarGpuBlockGemvParams gp,
    const uint8_t* blob,
    const float* e8_lut,
    const float* d4_lut,
    const uint16_t* e8h10_lut,
    const float* signs64,
    float* h_state,
    ScarGpuQw4ElemParams ep,
    Qw4BatchTokIds batch_toks
) {
    uint32_t tg_x    = blockIdx.x;
    uint32_t batch_b = blockIdx.y;
    uint32_t tid     = threadIdx.x;
    if (ep.mode == 1u && batch_b >= SCAR_QW4_PREFILL_MAX_BATCH) return;
    uint32_t row     = (ep.mode == 1u) ? batch_toks.ids[batch_b] : ep.aux0;
    uint32_t hc_cnt  = qw4_cu_max_u32(ep.aux1, 1u);
    if (row >= gp.rows) return;
    int use_fwht_w  = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;
    int use_e8_ms   = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    int use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint32_t padded_cols = gp.blocks_per_row << 6;
    uint32_t n_tiles = padded_cols / tile_w;
    if (tg_x >= n_tiles) return;

    __shared__ float s_tile[1024];
    __shared__ int   s_bmax[16];
    uint32_t c0 = tg_x * tile_w;
    uint32_t cb0 = c0 >> 6;
    uint32_t n_blks_tile = tile_w >> 6;
    uint32_t c_stride = scar_core_sci2d_code_stride(gp.codec_mode);

    for (uint32_t b = tid; b < n_blks_tile; b += 256u) {
        uint32_t blk = row * gp.blocks_per_row + cb0 + b;
        uint32_t bs_u = qw4_cu_block_scale_bits(blob, gp, blk);
        int be = SCAR_QW4_EMPTY_EXP_SENTINEL;
        if (scar_core_f32_bits_is_pos_finite(bs_u)) {
            (void)qw4_cu_frexp_ieee_bits(bs_u, &be);
        }
        s_bmax[b] = be;
    }
    __syncthreads();
    int max_be = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint32_t b = 0u; b < n_blks_tile; ++b) {
        if (s_bmax[b] > max_be) max_be = s_bmax[b];
    }
    int tile_has_base = (max_be > SCAR_QW4_EMPTY_EXP_FLOOR) ? 1 : 0;
    if (!tile_has_base) max_be = 0;

    if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
        uint32_t n_octs = tile_w >> 3;
        int is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
        const float4* e8_lut4 = (const float4*)e8_lut;
        for (uint32_t oct = tid; oct < n_octs; oct += 256u) {
            uint32_t blk_loc = oct >> 3;
            uint32_t g       = oct & 7u;
            uint32_t blk     = row * gp.blocks_per_row + cb0 + blk_loc;
            uint32_t bs_u    = qw4_cu_block_scale_bits(blob, gp, blk);
            float4 lv0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float4 lv1 = {0.0f, 0.0f, 0.0f, 0.0f};
            if (scar_core_f32_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = qw4_cu_frexp_ieee_bits(bs_u, &be);
                float bs_scaled = qw4_cu_ldexp_2e_safe(bm, be - max_be);
                size_t coff = (size_t)gp.codes_offset + (size_t)blk * (size_t)c_stride;
                uint8_t c1 = blob[coff + (size_t)g];
                uint8_t c2 = blob[coff + 8u + (size_t)g];
                uint8_t c3 = is_triple ? blob[coff + 16u + (size_t)g] : 0u;
                if ((c1 | c2 | c3) != 0u) {
                    uint32_t m2 = 0u;
                    if (scar_core_sci2d_twisted_rot_active(gp.codec_mode, (uint32_t)c1, (uint32_t)c2)) {
                        uint16_t rot16 = qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u);
                        m2 = scar_core_e8_ms_unpack_octad((uint32_t)rot16, g);
                    }
                    qw4_cu_twisted_decode_octad(e8_lut4, gp.codec_mode, c1, c2, c3, m2, &lv0, &lv1);
                    lv0.x *= bs_scaled; lv0.y *= bs_scaled; lv0.z *= bs_scaled; lv0.w *= bs_scaled;
                    lv1.x *= bs_scaled; lv1.y *= bs_scaled; lv1.z *= bs_scaled; lv1.w *= bs_scaled;
                }
            }
            s_tile[oct * 8u + 0u] = lv0.x; s_tile[oct * 8u + 1u] = lv0.y;
            s_tile[oct * 8u + 2u] = lv0.z; s_tile[oct * 8u + 3u] = lv0.w;
            s_tile[oct * 8u + 4u] = lv1.x; s_tile[oct * 8u + 5u] = lv1.y;
            s_tile[oct * 8u + 6u] = lv1.z; s_tile[oct * 8u + 7u] = lv1.w;
        }
    } else if (scar_core_sci2d_is_e8h(gp.codec_mode) != 0 ||
               scar_core_sci2d_is_e8h10(gp.codec_mode) != 0) {
        uint32_t n_octs = tile_w >> 3;
        int is_10b   = scar_core_sci2d_is_e8h10(gp.codec_mode);
        int is_holo4 = (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
        uint32_t max_oi = is_10b ? SCAR_E8H10_MAX_ORBIT : 255u;
        for (uint32_t oct = tid; oct < n_octs; oct += 256u) {
            uint32_t blk_loc = oct >> 3;
            uint32_t g       = oct & 7u;
            uint32_t blk     = row * gp.blocks_per_row + cb0 + blk_loc;
            uint32_t bs_u    = qw4_cu_block_scale_bits(blob, gp, blk);
            float w8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (scar_core_f32_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = qw4_cu_frexp_ieee_bits(bs_u, &be);
                float bs_scaled = qw4_cu_ldexp_2e_safe(bm, be - max_be);
                size_t coff = (size_t)gp.codes_offset + (size_t)blk * 12u;
                uint32_t lo8   = (uint32_t)blob[coff + (size_t)g];
                uint16_t aux16 = (is_holo4 || is_10b)
                    ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
                uint32_t oi = is_10b ? scar_core_e8h10_unpack_oi(lo8, (uint32_t)aux16, g) : lo8;
                if (oi != 0u && oi <= max_oi) {
                    uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)blob[coff + 8u + (size_t)(g >> 1)], g);
                    if (is_10b) {
                        uint32_t pk = (e8h10_lut != nullptr) ? (uint32_t)e8h10_lut[oi] : 0xFFFFu;
                        scar_core_e8h10_decode_pack_octad_f32(pk, h4, w8);
                    } else {
                        uint32_t rm = is_holo4 ? scar_core_e8_ms_unpack_octad((uint32_t)aux16, g) : 0u;
                        scar_core_e8h_decode_octad_f32(oi, h4, rm, w8);
                    }
                    for (uint32_t k = 0u; k < 8u; ++k) w8[k] *= bs_scaled;
                }
            }
            for (uint32_t k = 0u; k < 8u; ++k) s_tile[oct * 8u + k] = w8[k];
        }
    } else {
        for (uint32_t i = tid; i < tile_w; i += 256u) {
            uint32_t blk_loc = i >> 6;
            uint32_t lane64  = i & 63u;
            uint32_t blk = row * gp.blocks_per_row + cb0 + blk_loc;
            uint32_t bs_u = qw4_cu_block_scale_bits(blob, gp, blk);
            float val = 0.0f;
            if (scar_core_f32_bits_is_pos_finite(bs_u)) {
                int be = 0;
                float bm = qw4_cu_frexp_ieee_bits(bs_u, &be);
                float bs_scaled = qw4_cu_ldexp_2e_safe(bm, be - max_be);
                size_t coff = (size_t)gp.codes_offset + (size_t)blk * (size_t)c_stride;
                if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                    uint8_t pk = blob[coff + (size_t)(lane64 >> 1)];
                    int32_t qv = scar_core_int4_unpack_nibble_i32((lane64 & 1u) != 0u ? (uint32_t)(pk >> 4) : (uint32_t)(pk & 0x0Fu));
                    val = (float)qv * bs_scaled;
                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                    uint8_t code = blob[coff + (size_t)(lane64 >> 3)];
                    if (code != 0u) {
                        float smul = 1.0f;
                        if (use_e8_ms) {
                            uint16_t sh16 = qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u);
                            smul = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, lane64 >> 3));
                        }
                        val = e8_lut[(uint32_t)code * 8u + (lane64 & 7u)] * smul * bs_scaled;
                    }
                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                    uint8_t code = blob[coff + (size_t)(lane64 >> 2)];
                    if (code != 0u) {
                        val = d4_lut[(uint32_t)code * 4u + (lane64 & 3u)] * bs_scaled;
                    }
                }
            }
            s_tile[i] = val;
        }
    }
    __syncthreads();

    if (use_fwht_w) {
        qw4_cu_fwht_pow2_smem_256(s_tile, tile_w, tid);
        for (uint32_t i = tid; i < tile_w; i += 256u) {
            s_tile[i] *= scar_core_rademacher0_sign(i);
        }
    } else if (gp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
        qw4_cu_fwht_pow2_smem_256(s_tile, 64u, tid);
        for (uint32_t i = tid; i < 64u; i += 256u) {
            s_tile[i] *= signs64[i];
        }
    }
    __syncthreads();

    size_t deq = (size_t)gp.deq_offset;
    uint16_t rm_h = qw4_cu_ld_u16(blob, deq + (size_t)row * 2u);
    int re2       = (int)qw4_cu_ld_i16(blob, deq + (size_t)gp.rows * 2u + (size_t)row * 2u);
    size_t cm_off = deq + (size_t)gp.rows * 4u;
    size_t ce_off = cm_off + (size_t)gp.cols * 2u;

    for (uint32_t i = tid; i < tile_w; i += 256u) {
        uint32_t c = c0 + i;
        if (c >= gp.cols) continue;
        float eq_m = 0.0f;
        int   eq_e = 0;
        if (tile_has_base) {
            uint32_t bu = __float_as_uint(scar_dev_sanitize(s_tile[i]));
            if ((bu & 0x7FFFFFFFu) != 0u) {
                int be_adj = 0;
                eq_m = qw4_cu_frexp_ieee_bits(bu, &be_adj);
                eq_e = max_be + be_adj;
            }
        }
        if (gp.scar_rank > 0u) {
            if (!use_i4_scar) {
                uint32_t ta_stride = scar_core_ternary_row_bytes(gp.cols);
                uint32_t tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                size_t tb_row = (size_t)gp.tb_offset + (size_t)row * (size_t)tb_stride;
                for (uint32_t k = 0u; k < gp.scar_rank; ++k) {
                    float tb_v = scar_core_unpack_ternary_elem(blob[tb_row + (size_t)(k >> 2)], k & 3u);
                    if (tb_v == 0.0f) continue;
                    size_t ta_row = (size_t)gp.ta_offset + (size_t)k * (size_t)ta_stride;
                    float ta_v = scar_core_unpack_ternary_elem(blob[ta_row + (size_t)(c >> 2)], c & 3u);
                    if (ta_v == 0.0f) continue;
                    uint32_t gk_u = qw4_cu_ld_u32(blob, (size_t)gp.gamma_offset + (size_t)k * 4u);
                    if (!scar_core_f32_bits_is_nonzero_finite(gk_u)) continue;
                    int ge = 0;
                    float gm = qw4_cu_frexp_ieee_bits(gk_u, &ge);
                    qw4_cu_add_scaled_2e_f32(eq_m, eq_e, gm * (tb_v * ta_v), ge, &eq_m, &eq_e);
                }
            } else {
                size_t tb_bpr = ((size_t)gp.rows + 63u) >> 6;
                size_t tb_sc_off = (size_t)scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);
                size_t ta_sc_off = (size_t)scar_core_int4_blk64_scales_off(gp.scar_rank, gp.cols);
                uint32_t rblk = row >> 6, rsub = row & 63u;
                uint32_t cblk = c >> 6, csub = c & 63u;
                for (uint32_t k = 0u; k < gp.scar_rank; ++k) {
                    size_t b_id = (size_t)k * tb_bpr + (size_t)rblk;
                    uint16_t b_sc_h = qw4_cu_ld_u16(blob, (size_t)gp.tb_offset + tb_sc_off + b_id * 2u);
                    if (b_sc_h == 0u) continue;
                    uint8_t bpk = blob[(size_t)gp.tb_offset + b_id * 32u + (size_t)(rsub >> 1)];
                    int32_t bq = scar_core_int4_unpack_nibble_i32((rsub & 1u) != 0u ? (uint32_t)(bpk >> 4) : (uint32_t)(bpk & 0x0Fu));
                    if (bq == 0) continue;
                    size_t a_id = (size_t)k * (size_t)gp.blocks_per_row + (size_t)cblk;
                    uint16_t a_sc_h = qw4_cu_ld_u16(blob, (size_t)gp.ta_offset + ta_sc_off + a_id * 2u);
                    if (a_sc_h == 0u) continue;
                    uint8_t apk = blob[(size_t)gp.ta_offset + a_id * 32u + (size_t)(csub >> 1)];
                    int32_t aq = scar_core_int4_unpack_nibble_i32((csub & 1u) != 0u ? (uint32_t)(apk >> 4) : (uint32_t)(apk & 0x0Fu));
                    if (aq == 0) continue;
                    uint32_t gk_u = qw4_cu_ld_u32(blob, (size_t)gp.gamma_offset + (size_t)k * 4u);
                    if (!scar_core_f32_bits_is_nonzero_finite(gk_u)) continue;
                    int ge = 0, pe = 0;
                    float gm = qw4_cu_frexp_ieee_bits(gk_u, &ge);
                    float prod = scar_dev_sanitize(
                        ((float)bq * qw4_cu_f16_to_f32_finite(b_sc_h)) *
                        ((float)aq * qw4_cu_f16_to_f32_finite(a_sc_h)));
                    float pm = qw4_cu_frexp_ieee_bits(__float_as_uint(prod), &pe);
                    if (pm != 0.0f) {
                        int me = 0;
                        float mm = qw4_cu_frexp_ieee_bits(__float_as_uint(gm * pm), &me);
                        qw4_cu_add_scaled_2e_f32(eq_m, eq_e, mm, ge + pe + me, &eq_m, &eq_e);
                    }
                }
            }
        }
        if (gp.num_col_spikes > 0u) {
            size_t sp_off = (size_t)gp.spikes_offset;
            size_t vals_off = sp_off + (size_t)scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
            uint32_t lo = 0u, hi = gp.num_col_spikes;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                uint32_t cid = qw4_cu_ld_u32(blob, sp_off + (size_t)mid * 4u);
                if (cid < c) lo = mid + 1u; else hi = mid;
            }
            if (lo < gp.num_col_spikes && qw4_cu_ld_u32(blob, sp_off + (size_t)lo * 4u) == c) {
                uint16_t vh = qw4_cu_ld_u16(blob, vals_off + ((size_t)lo * (size_t)gp.rows + (size_t)row) * 2u);
                float sv = qw4_cu_f16_to_f32_finite(vh);
                int se = 0;
                float sm = qw4_cu_frexp_ieee_bits(__float_as_uint(sv), &se);
                if (sm != 0.0f) {
                    qw4_cu_add_scaled_2e_f32(eq_m, eq_e, sm, se, &eq_m, &eq_e);
                }
            }
        }
        uint16_t cm_h = qw4_cu_ld_u16(blob, cm_off + (size_t)c * 2u);
        int ce2       = (int)qw4_cu_ld_i16(blob, ce_off + (size_t)c * 2u);
        float out_v = (eq_m != 0.0f)
            ? scar_dev_sanitize(qw4_cu_unscale_bilateral_2e_f32(eq_m, rm_h, re2 + eq_e, cm_h, ce2))
            : 0.0f;
        size_t h_base = (size_t)batch_b * (size_t)hc_cnt * (size_t)gp.cols;
        for (uint32_t s = 0u; s < hc_cnt; ++s) {
            h_state[h_base + (size_t)s * (size_t)gp.cols + (size_t)c] = out_v;
        }
    }
}

/* Kernel 1b: O(1) RAW_FP16 embed_tokens lookup replicated to h_state[B * hc_count * D] (Apex Backbone). */
__global__ void k_qw4_embed_lookup_raw_f16(
    const uint16_t* raw_f16,
    float* h_state,
    ScarGpuQw4ElemParams ep,
    Qw4BatchTokIds batch_toks
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t D = ep.dim;
    if (c >= D) return;
    if (ep.mode == 1u && b >= SCAR_QW4_PREFILL_MAX_BATCH) return;
    uint32_t row = (ep.mode == 1u) ? batch_toks.ids[b] : ep.aux0;
    if (row >= ep.num_groups) return;
    float v = qw4_cu_f16_to_f32_finite(raw_f16[(size_t)row * (size_t)D + (size_t)c]);
    uint32_t hc_cnt = qw4_cu_max_u32(ep.aux1, 1u);
    size_t h_base = (size_t)b * (size_t)hc_cnt * (size_t)D + (size_t)c;
    for (uint32_t s = 0u; s < hc_cnt; ++s) {
        h_state[h_base + (size_t)s * (size_t)D] = v;
    }
}

/* Kernel 2: Block-GEMV/GEMM Input Tile Prescaler + Adjoint FWHT-64/512/1024 + Twisted-E8 / HOLO4_E8H Q_m^T x (256 threads). */
__global__ void k_qw4_gemv_prep_tiles(
    ScarGpuBlockGemvParams standalone_gp,
    const uint8_t* blob_base,
    const ScarGpuMoeExpertSlot* moe_slots,
    const uint32_t* topk_ids,
    const float* x_in,
    const float* signs64,
    float* out_x_col_m,
    int32_t* out_x_col_e,
    float* out_x_rot,
    int32_t* out_tile_e,
    ScarGpuQw4ElemParams ep,
    const uint32_t* assign_tok,
    const uint32_t* moe_meta
) {
    uint32_t slot_y = blockIdx.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    const uint8_t* blob = qw4_cu_resolve_gemv_slot(
        standalone_gp, blob_base, moe_slots, topk_ids, ep, slot_y, &gp);
    int use_fwht_w = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;
    uint32_t extra_planes = scar_core_sci2d_twisted_extra_planes(gp.codec_mode);
    int emit_twist = (extra_planes > 0u && ep.beta != 0.0f) ? 1 : 0;
    uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint32_t padded_cols = gp.blocks_per_row << 6;
    uint32_t n_tiles = padded_cols / tile_w;
    if (blockIdx.x >= n_tiles) return;

    const float* xr = x_in;
    if (ep.mode == 5u) {
        xr = x_in + (size_t)assign_tok[slot_y] * (size_t)ep.aux1;
    } else if (ep.mode == 0u || ep.mode == 2u) {
        xr = x_in + (size_t)slot_y * (size_t)ep.aux1;
    }
    size_t s_off = (size_t)slot_y * (size_t)ep.dim;
    size_t t_off = (size_t)slot_y * (size_t)ep.group_dim;

    __shared__ float s_tile[1024];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t c0 = blockIdx.x * tile_w;
    size_t cm_off = (size_t)gp.deq_offset + (size_t)gp.rows * 4u;
    size_t ce_off = cm_off + (size_t)gp.cols * 2u;

    int need_col_out = (gp.scar_rank > 0u || gp.num_col_spikes > 0u) ? 1 : 0;
    float r_xm[4];
    int   r_xe[4];
    int local_te = SCAR_QW4_EMPTY_EXP_SENTINEL;
    uint32_t ridx = 0u;
    for (uint32_t i = tid; i < tile_w; i += 256u) {
        uint32_t c = c0 + i;
        float xm = 0.0f;
        int   xe = SCAR_QW4_EMPTY_EXP_SENTINEL;
        if (c < gp.cols) {
            uint16_t cm_h = qw4_cu_ld_u16(blob, cm_off + (size_t)c * 2u);
            int ce2 = (int)qw4_cu_ld_i16(blob, ce_off + (size_t)c * 2u);
            float cm = qw4_cu_f16_to_f32_finite(cm_h);
            float xv = scar_dev_sanitize(xr[c]);
            if (cm > 0.0f && xv != 0.0f) {
                int xfe = 0, cfe = 0;
                float xfm = qw4_cu_frexp_ieee_bits(__float_as_uint(xv), &xfe);
                float cfm = qw4_cu_frexp_ieee_bits(__float_as_uint(cm), &cfe);
                float pm = xfm * cfm;
                int pe = xfe + cfe + ce2;
                if (fabsf(pm) < 0.5f) { pm *= 2.0f; pe -= 1; }
                xm = pm;
                xe = pe;
                if (xe > local_te) local_te = xe;
            }
        }
        if (ridx < 4u) { r_xm[ridx] = xm; r_xe[ridx] = xe; }
        if (need_col_out) {
            out_x_col_m[s_off + (size_t)c] = xm;
            out_x_col_e[s_off + (size_t)c] = xe;
        }
        ridx++;
    }
    int m = scar_dev_coop256_reduce_max_i32(local_te, (int)warp, (int)lane);
    if (tid == 0u) {
        out_tile_e[t_off + (size_t)blockIdx.x] = m;
    }
    int te = (m == SCAR_QW4_EMPTY_EXP_SENTINEL) ? 0 : m;

    if (!use_fwht_w && gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        uint32_t widx = 0u;
        for (uint32_t i = tid; i < tile_w; i += 256u) {
            uint32_t c = c0 + i;
            float xm = r_xm[widx];
            int   xe = r_xe[widx];
            out_x_rot[s_off + (size_t)c] = (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR)
                ? qw4_cu_ldexp_2e_safe(xm, xe - te) : 0.0f;
            widx++;
        }
        return;
    }

    uint32_t fwht_n = use_fwht_w ? tile_w : 64u;
    uint32_t sidx = 0u;
    for (uint32_t i = tid; i < fwht_n; i += 256u) {
        float xm = r_xm[sidx];
        int   xe = r_xe[sidx];
        float sv = (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR)
            ? qw4_cu_ldexp_2e_safe(xm, xe - te) : 0.0f;
        float v = sv * (use_fwht_w ? scar_core_rademacher0_sign(i) : signs64[i]);
        for (int h = 1; h < 32; h <<= 1) {
            float peer = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v, h);
            v = (((int)lane & h) == 0) ? (v + peer) : (peer - v);
        }
        s_tile[i] = v;
        sidx++;
    }
    __syncthreads();

    uint32_t half_n = fwht_n >> 1;
    #pragma unroll 1
    for (uint32_t h = 32u; h < half_n; h <<= 1) {
        uint32_t step = h << 1;
        for (uint32_t p = tid; p < half_n; p += 256u) {
            uint32_t blk = p / h;
            uint32_t off = p - blk * h;
            uint32_t i0 = blk * step + off;
            uint32_t i1 = i0 + h;
            float a = s_tile[i0];
            float b = s_tile[i1];
            s_tile[i0] = a + b;
            s_tile[i1] = a - b;
        }
        __syncthreads();
    }

    float inv_sqrt = scar_core_fwht_inv_sqrt_f32(fwht_n);
    for (uint32_t p = tid; p < half_n; p += 256u) {
        float a = s_tile[p];
        float b = s_tile[p + half_n];
        float v0 = scar_dev_sanitize((a + b) * inv_sqrt);
        float v1 = scar_dev_sanitize((a - b) * inv_sqrt);
        out_x_rot[s_off + (size_t)(c0 + p)]          = v0;
        out_x_rot[s_off + (size_t)(c0 + p + half_n)] = v1;
        if (emit_twist) {
            s_tile[p]          = v0;
            s_tile[p + half_n] = v1;
        }
    }
    /* Law-3 CTA-uniform & Law-6 pure-register Twisted-E8 / HOLO4_E8H Q_m^T x emission (power-of-2 shift/mask + float4 stores, 0 udiv!). */
    if (emit_twist) {
        __syncthreads();
        uint32_t n_octs     = fwht_n >> 3;
        uint32_t oct_shift  = qw4_cu_ctz_u32(n_octs);
        uint32_t oct_mask   = n_octs - 1u;
        uint32_t total_work = n_octs * extra_planes;
        size_t twist_cap = (size_t)gridDim.y;
        size_t twist_base = twist_cap * (size_t)ep.dim;
        for (uint32_t idx = tid; idx < total_work; idx += 256u) {
            uint32_t pl  = idx >> oct_shift;
            uint32_t oct = idx & oct_mask;
            float v[8];
            for (uint32_t k = 0u; k < 8u; ++k) v[k] = s_tile[oct * 8u + k];
            scar_core_twisted_e8_butterfly_inplace_f32(pl, 1, v);
            size_t dst_off = twist_base + ((size_t)pl * twist_cap + (size_t)slot_y) * (size_t)ep.dim + (size_t)(c0 + oct * 8u);
            float4* dst4 = (float4*)(out_x_rot + dst_off);
            float4 a = { v[0], v[1], v[2], v[3] };
            float4 b = { v[4], v[5], v[6], v[7] };
            dst4[0] = a;
            dst4[1] = b;
        }
    }
}

/* Kernel 3: Gamma-Hoisted Low-Rank Scar Preparation z_scar[slot_y * 64 + k] (128 threads). */
__global__ void k_qw4_gemv_prep_scar(
    ScarGpuBlockGemvParams standalone_gp,
    const uint8_t* blob_base,
    const ScarGpuMoeExpertSlot* moe_slots,
    const uint32_t* topk_ids,
    const float* x_col_m,
    const int32_t* x_col_e,
    float* out_z_scar,
    int32_t* out_z_e,
    ScarGpuQw4ElemParams ep,
    const uint32_t* moe_meta
) {
    uint32_t slot_y = blockIdx.y;
    if (ep.num_groups != 0u && slot_y >= moe_meta[0]) return;
    ScarGpuBlockGemvParams gp;
    const uint8_t* blob = qw4_cu_resolve_gemv_slot(
        standalone_gp, blob_base, moe_slots, topk_ids, ep, slot_y, &gp);
    uint32_t k = blockIdx.x;
    if (k >= gp.scar_rank || k >= 64u) return;

    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    size_t s_off = (size_t)slot_y * (size_t)ep.dim;
    int use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;

    float lane_m = 0.0f;
    int   lane_e = 0;
    if (!use_i4_scar) {
        uint32_t ta_stride = scar_core_ternary_row_bytes(gp.cols);
        size_t ta_row = (size_t)gp.ta_offset + (size_t)k * (size_t)ta_stride;
        for (uint32_t c = tid; c < gp.cols; c += 128u) {
            float xm = x_col_m[s_off + (size_t)c];
            int   xe = x_col_e[s_off + (size_t)c];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            float tv = scar_core_unpack_ternary_elem(blob[ta_row + (size_t)(c >> 2)], c & 3u);
            if (tv != 0.0f) {
                qw4_cu_add_scaled_2e_f32(lane_m, lane_e, xm * tv, xe, &lane_m, &lane_e);
            }
        }
    } else {
        size_t ta_sc_off = (size_t)scar_core_int4_blk64_scales_off(gp.scar_rank, gp.cols);
        for (uint32_t c = tid; c < gp.cols; c += 128u) {
            float xm = x_col_m[s_off + (size_t)c];
            int   xe = x_col_e[s_off + (size_t)c];
            if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
            uint32_t cblk = c >> 6, csub = c & 63u;
            size_t a_id = (size_t)k * (size_t)gp.blocks_per_row + (size_t)cblk;
            uint16_t a_sc_h = qw4_cu_ld_u16(blob, (size_t)gp.ta_offset + ta_sc_off + a_id * 2u);
            if (a_sc_h == 0u) continue;
            uint8_t apk = blob[(size_t)gp.ta_offset + a_id * 32u + (size_t)(csub >> 1)];
            int32_t aq = scar_core_int4_unpack_nibble_i32((csub & 1u) != 0u ? (uint32_t)(apk >> 4) : (uint32_t)(apk & 0x0Fu));
            if (aq == 0) continue;
            float av = (float)aq * qw4_cu_f16_to_f32_finite(a_sc_h);
            int ae = 0;
            float am = qw4_cu_frexp_ieee_bits(__float_as_uint(av), &ae);
            if (am != 0.0f) {
                qw4_cu_add_scaled_2e_f32(lane_m, lane_e, xm * am, xe + ae, &lane_m, &lane_e);
            }
        }
    }

    int l_key = (lane_m != 0.0f) ? lane_e : SCAR_QW4_EMPTY_EXP_SENTINEL;
    int rk_e  = scar_dev_coop128_reduce_max_i32(l_key, warp, lane);
    float lval = (lane_m != 0.0f && rk_e > SCAR_QW4_EMPTY_EXP_FLOOR)
        ? qw4_cu_ldexp_2e_safe(lane_m, lane_e - rk_e) : 0.0f;
    float sum = scar_dev_coop128_reduce_sum_f32(lval, warp, lane);
    if (tid == 0u) {
        size_t z_idx = (size_t)slot_y * 64u + (size_t)k;
        float zm = 0.0f;
        int   ze = 0;
        if (rk_e > SCAR_QW4_EMPTY_EXP_FLOOR && sum != 0.0f && scar_core_isfinite_f32(sum)) {
            uint32_t gk_u = qw4_cu_ld_u32(blob, (size_t)gp.gamma_offset + (size_t)k * 4u);
            if (scar_core_f32_bits_is_nonzero_finite(gk_u)) {
                int se = 0, ge = 0;
                float sm = qw4_cu_frexp_ieee_bits(__float_as_uint(sum), &se);
                float gm = qw4_cu_frexp_ieee_bits(gk_u, &ge);
                int pe = 0;
                zm = qw4_cu_frexp_ieee_bits(__float_as_uint(sm * gm), &pe);
                ze = rk_e + se + ge + pe;
            }
        }
        out_z_scar[z_idx] = zm;
        out_z_e[z_idx]    = ze;
    }
}

/* Kernel 4 (Wave 2K-2.A): Adaptive {1, 2, 4}-Row/Warp ({4, 8, 16}-Row/CTA) Block-GEMV (128 threads, Law-6 pure .shared, Law-7 hybrid fast/2^E). */
__global__ void k_qw4_block_gemv(
    ScarGpuBlockGemvParams standalone_gp,
    const uint8_t* blob_base,
    const ScarGpuMoeExpertSlot* moe_slots,
    const uint32_t* topk_ids,
    const float* x_col_m,
    const int32_t* x_col_e,
    const float* x_rot,
    const int32_t* tile_e,
    const float* z_scar,
    const int32_t* z_e_buf,
    const float* e8_lut,
    const float* d4_lut,
    const uint16_t* e8h10_lut,
    float* out_y,
    ScarGpuQw4ElemParams ep
) {
    uint32_t slot_y = blockIdx.y;
    ScarGpuBlockGemvParams gp;
    const uint8_t* blob = qw4_cu_resolve_gemv_slot(
        standalone_gp, blob_base, moe_slots, topk_ids, ep, slot_y, &gp);

    size_t s_off = (size_t)slot_y * (size_t)ep.dim;
    size_t t_off = (size_t)slot_y * (size_t)ep.group_dim;
    float* yr = (ep.mode == 1u || ep.mode == 2u) ? (out_y + (size_t)slot_y * (size_t)ep.aux1) : out_y;

    uint32_t tid    = threadIdx.x;
    uint32_t sg_id  = tid >> 5;
    uint32_t lane   = tid & 31u;
    uint32_t group4 = lane >> 2;
    uint32_t sub4   = lane & 3u;
    uint32_t bpr    = gp.blocks_per_row;
    uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint32_t blks_per_tile = qw4_cu_max_u32(tile_w >> 6, 1u);
    uint32_t tile_shift    = qw4_cu_ctz_u32(blks_per_tile);
    uint32_t c_stride      = scar_core_sci2d_code_stride(gp.codec_mode);
    int use_e8_ms   = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    int is_twisted  = scar_core_sci2d_is_twisted_e8(gp.codec_mode);
    int is_e8h      = scar_core_sci2d_is_e8h(gp.codec_mode);
    int is_e8h10    = scar_core_sci2d_is_e8h10(gp.codec_mode);
    int is_holo4    = (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
    size_t twist_pstride_f4 = ((size_t)gridDim.y * (size_t)ep.dim) >> 2;
    int use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    int fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 1 : 0;
    uint32_t n_tiles = (bpr + blks_per_tile - 1u) >> tile_shift;
    int t_max_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    int fast_ok = qw4_cu_scan_tile_e_span(tile_e, t_off, n_tiles, lane, fp16_scales, &t_max_e);
    int has_extra = (gp.scar_rank > 0u || gp.num_col_spikes > 0u) ? 1 : 0;
    size_t deq = (size_t)gp.deq_offset;
    const float4* x_rot4  = (const float4*)(x_rot + s_off);
    const float4* e8_lut4 = (const float4*)e8_lut;
    const float4* d4_lut4 = (const float4*)d4_lut;

    __shared__ float           s_z_scar[64];
    __shared__ int             s_z_e[64];
    __shared__ float           s_tb_sc[64];
    __shared__ Qw4CuE8hLutSmem s_e8h_lut;
    uint32_t sr_cache = qw4_cu_min_u32(gp.scar_rank, 64u);
    if (sr_cache > 0u || is_e8h || is_e8h10) {
        if (tid < sr_cache) {
            size_t z_idx  = (size_t)slot_y * 64u + (size_t)tid;
            s_z_scar[tid] = z_scar[z_idx];
            s_z_e[tid]    = z_e_buf[z_idx];
        }
        if (is_e8h) {
            for (uint32_t oi = tid; oi < 256u; oi += 128u) {
                s_e8h_lut.u16[oi] = (uint16_t)scar_core_e8h_orbit_pack_u16(oi);
            }
        } else if (is_e8h10) {
            if (e8h10_lut != nullptr) {
                const uint4* lut4 = (const uint4*)e8h10_lut;
                s_e8h_lut.u4[tid] = lut4[tid];
            } else {
                s_e8h_lut.u4[tid] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            }
        }
        __syncthreads();
    }

    size_t tb_bpr    = ((size_t)gp.rows + 63u) >> 6;
    size_t tb_sc_off = (size_t)scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);
    const uint32_t rps  = scar_core_qw4_block_gemv_rows_per_sg(gp.rows, gridDim.y);
    const uint32_t rptg = rps << 2;

    #pragma unroll 1
    for (uint32_t tg_r0 = blockIdx.x * rptg;
         tg_r0 < gp.rows;
         tg_r0 += gridDim.x * rptg) {
        if (sr_cache > 0u && use_i4_scar) {
            uint32_t rblk_tg = tg_r0 >> 6;
            if (tid < sr_cache) {
                size_t blk_id = (size_t)tid * tb_bpr + (size_t)rblk_tg;
                uint16_t sc_h = qw4_cu_ld_u16(blob, (size_t)gp.tb_offset + tb_sc_off + blk_id * 2u);
                s_tb_sc[tid] = (sc_h != 0u) ? qw4_cu_f16_to_f32_finite(sc_h) : 0.0f;
            }
            __syncthreads();
        }

        uint32_t r0 = tg_r0 + sg_id * rps;
        if (r0 < gp.rows) {
            uint32_t r_rem = qw4_cu_min_u32(rps, gp.rows - r0);
            float fast_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float lane_m[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
            int   lane_e[4]   = { 0,    0,    0,    0    };

            for (uint32_t cb = group4; cb < bpr; cb += 8u) {
                uint32_t t_idx = cb >> tile_shift;
                int te = tile_e[t_off + (size_t)t_idx];
                if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;

                float t_scale = fast_ok ? scar_core_pow2_exact_f32(te - t_max_e) : 1.0f;
                const float4* xblk4 = x_rot4 + (size_t)cb * 16u;

                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    if (sub < r_rem) {
                        uint32_t blk  = (r0 + sub) * bpr + cb;
                        uint32_t bs_u = qw4_cu_block_scale_bits(blob, gp, blk);
                        if (scar_core_f32_bits_is_pos_finite(bs_u)) {
                            size_t coff = (size_t)gp.codes_offset + (size_t)blk * (size_t)c_stride;
                            float pdot = 0.0f;
                            if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                                uint32_t xb = sub4 * 4u;
                                uint64_t w64 = qw4_cu_ld_u64(blob, coff + (size_t)sub4 * 8u);
                                pdot = qw4_cu_int4_dot16_u64(w64, xblk4[xb + 0u], xblk4[xb + 1u], xblk4[xb + 2u], xblk4[xb + 3u]);
                            } else if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                                uint16_t c2 = qw4_cu_ld_u16(blob, coff + (size_t)sub4 * 2u);
                                if (c2 != 0u) {
                                    uint16_t sh16 = use_e8_ms ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
                                    uint8_t code0 = (uint8_t)(c2 & 0xFFu);
                                    if (code0 != 0u) {
                                        uint32_t g0 = sub4 * 2u;
                                        float smul0 = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, g0)) : 1.0f;
                                        uint32_t loff4 = (uint32_t)code0 * 2u;
                                        pdot += (qw4_cu_dot4(e8_lut4[loff4 + 0u], xblk4[g0 * 2u + 0u]) +
                                                 qw4_cu_dot4(e8_lut4[loff4 + 1u], xblk4[g0 * 2u + 1u])) * smul0;
                                    }
                                    uint8_t code1 = (uint8_t)(c2 >> 8u);
                                    if (code1 != 0u) {
                                        uint32_t g1 = sub4 * 2u + 1u;
                                        float smul1 = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, g1)) : 1.0f;
                                        uint32_t loff4 = (uint32_t)code1 * 2u;
                                        pdot += (qw4_cu_dot4(e8_lut4[loff4 + 0u], xblk4[g1 * 2u + 0u]) +
                                                 qw4_cu_dot4(e8_lut4[loff4 + 1u], xblk4[g1 * 2u + 1u])) * smul1;
                                    }
                                }
                            } else if (is_twisted) {
                                uint16_t p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
                                if (qw4_cu_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, &p1, &p2, &p3, &rot16)) {
                                    int is_joint  = (gp.codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? 1 : 0;
                                    int is_triple = (gp.codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
                                    for (uint32_t og = 0u; og < 2u; ++og) {
                                        uint32_t g  = sub4 * 2u + og;
                                        uint32_t g2 = g * 2u;
                                        uint8_t c1 = (uint8_t)((p1 >> (og * 8u)) & 0xFFu);
                                        uint8_t c2 = (uint8_t)((p2 >> (og * 8u)) & 0xFFu);
                                        uint32_t m2 = scar_core_e8_ms_unpack_octad((uint32_t)rot16, g);
                                        if (c1 != 0u) {
                                            uint32_t lo = (uint32_t)c1 * 2u;
                                            const float4* xt1 = is_joint
                                                ? (xblk4 + (size_t)m2 * twist_pstride_f4 + (size_t)g2)
                                                : (xblk4 + (size_t)g2);
                                            pdot += qw4_cu_dot4(e8_lut4[lo + 0u], xt1[0])
                                                  + qw4_cu_dot4(e8_lut4[lo + 1u], xt1[1]);
                                        }
                                        if (c2 != 0u) {
                                            uint32_t lo = (uint32_t)c2 * 2u;
                                            const float4* xt2 = xblk4 + (size_t)(m2 + 1u) * twist_pstride_f4 + (size_t)g2;
                                            pdot += SCAR_TWISTED_E8_RHO1_F32 * (
                                                qw4_cu_dot4(e8_lut4[lo + 0u], xt2[0])
                                              + qw4_cu_dot4(e8_lut4[lo + 1u], xt2[1]));
                                        }
                                        if (is_triple) {
                                            uint8_t c3 = (uint8_t)((p3 >> (og * 8u)) & 0xFFu);
                                            if (c3 != 0u) {
                                                uint32_t lo = (uint32_t)c3 * 2u;
                                                const float4* xt3 = xblk4 + (size_t)2u * twist_pstride_f4 + (size_t)g2;
                                                pdot += SCAR_TWISTED_E8_RHO2_F32 * (
                                                    qw4_cu_dot4(e8_lut4[lo + 0u], xt3[0])
                                                  + qw4_cu_dot4(e8_lut4[lo + 1u], xt3[1]));
                                            }
                                        }
                                    }
                                }
                            } else if (is_e8h || is_e8h10) {
                                uint16_t orb2  = qw4_cu_ld_u16(blob, coff + (size_t)sub4 * 2u);
                                uint16_t aux16 = (is_holo4 || is_e8h10)
                                    ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
                                uint32_t hi4 = is_e8h10 ? (((uint32_t)aux16 >> (sub4 * 4u)) & 0xFu) : 0u;
                                if (((uint32_t)orb2 | hi4) != 0u) {
                                    uint8_t  hp     = blob[coff + 8u + (size_t)sub4];
                                    uint32_t max_oi = is_e8h10 ? SCAR_E8H10_MAX_ORBIT : 255u;
                                    for (uint32_t og = 0u; og < 2u; ++og) {
                                        uint32_t g   = sub4 * 2u + og;
                                        uint32_t lo8 = ((uint32_t)orb2 >> (og * 8u)) & 0xFFu;
                                        uint32_t oi  = is_e8h10
                                            ? scar_core_e8h10_unpack_oi(lo8, (uint32_t)aux16, g) : lo8;
                                        if (oi == 0u || oi > max_oi) continue;
                                        uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)hp, og);
                                        uint32_t rm = is_holo4 ? scar_core_e8_ms_unpack_octad((uint32_t)aux16, g) : 0u;
                                        const float4* xt = xblk4 + (size_t)rm * twist_pstride_f4 + (size_t)(g * 2u);
                                        pdot += qw4_cu_e8h_octad_dot((uint32_t)s_e8h_lut.u16[oi], h4, xt[0], xt[1]);
                                    }
                                }
                            } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                                uint32_t c4 = qw4_cu_ld_u32(blob, coff + (size_t)sub4 * 4u);
                                if (c4 != 0u) {
                                    uint32_t g_base = sub4 * 4u;
                                    #pragma unroll
                                    for (uint32_t qg = 0u; qg < 4u; ++qg) {
                                        uint8_t code = (uint8_t)((c4 >> (qg * 8u)) & 0xFFu);
                                        if (code != 0u) {
                                            pdot += qw4_cu_dot4(d4_lut4[(uint32_t)code], xblk4[g_base + qg]);
                                        }
                                    }
                                }
                            }
                            qw4_cu_block_accum_hybrid(pdot, bs_u, te, fast_ok, t_scale, lane, sub4,
                                                      &fast_acc[sub], &lane_m[sub], &lane_e[sub]);
                        }
                    }
                }
            }

            uint32_t f_only_mask = 0u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    int f_only = fast_ok && !has_extra && (__any_sync(SCAR_FULL_WARP_MASK, lane_m[sub] != 0.0f) == 0);
                    if (f_only) f_only_mask |= (1u << sub);
                    else if (fast_ok) qw4_cu_merge_fast_acc_2e(fast_acc[sub], t_max_e, lane, &lane_m[sub], &lane_e[sub]);
                }
            }

            if (sr_cache > 0u) {
                if (!use_i4_scar) {
                    uint32_t tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                    for (uint32_t k = lane; k < sr_cache; k += 32u) {
                        float zm = s_z_scar[k];
                        if (zm == 0.0f) continue;
                        int ze = s_z_e[k];
                        #pragma unroll
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            if (sub < r_rem) {
                                size_t tb_row = (size_t)gp.tb_offset + (size_t)(r0 + sub) * (size_t)tb_stride;
                                float tv = scar_core_unpack_ternary_elem(blob[tb_row + (size_t)(k >> 2)], k & 3u);
                                if (tv != 0.0f) qw4_cu_add_scaled_2e_f32(lane_m[sub], lane_e[sub], zm * tv, ze, &lane_m[sub], &lane_e[sub]);
                            }
                        }
                    }
                } else {
                    uint32_t rblk = r0 >> 6;
                    int has_r1 = (r_rem > 1u) ? 1 : 0;
                    int has_r2 = (r_rem > 2u) ? 1 : 0;
                    int has_r3 = (r_rem > 3u) ? 1 : 0;
                    for (uint32_t k = lane; k < sr_cache; k += 32u) {
                        float zm = s_z_scar[k];
                        float sc = s_tb_sc[k];
                        if (zm == 0.0f || sc == 0.0f) continue;
                        int ze = s_z_e[k];
                        size_t blk_id = (size_t)k * tb_bpr + (size_t)rblk;
                        uint8_t pk0 = blob[(size_t)gp.tb_offset + blk_id * 32u + (size_t)((r0 & 63u) >> 1)];
                        uint32_t nib0 = ((r0 & 1u) != 0u) ? (uint32_t)(pk0 >> 4) : (uint32_t)(pk0 & 0x0Fu);
                        int32_t q0 = scar_core_int4_unpack_nibble_i32(nib0);
                        if (q0 != 0) {
                            int ae = 0;
                            float am = qw4_cu_frexp_ieee_bits(__float_as_uint((float)q0 * sc), &ae);
                            if (am != 0.0f) qw4_cu_add_scaled_2e_f32(lane_m[0], lane_e[0], zm * am, ze + ae, &lane_m[0], &lane_e[0]);
                        }
                        if (has_r1) {
                            int32_t q1 = scar_core_int4_unpack_nibble_i32((uint32_t)(pk0 >> 4));
                            if (q1 != 0) {
                                int ae = 0;
                                float am = qw4_cu_frexp_ieee_bits(__float_as_uint((float)q1 * sc), &ae);
                                if (am != 0.0f) qw4_cu_add_scaled_2e_f32(lane_m[1], lane_e[1], zm * am, ze + ae, &lane_m[1], &lane_e[1]);
                            }
                        }
                        if (has_r2) {
                            uint8_t pk2 = blob[(size_t)gp.tb_offset + blk_id * 32u + (size_t)(((r0 + 2u) & 63u) >> 1)];
                            int32_t q2 = scar_core_int4_unpack_nibble_i32((uint32_t)(pk2 & 0x0Fu));
                            if (q2 != 0) {
                                int ae = 0;
                                float am = qw4_cu_frexp_ieee_bits(__float_as_uint((float)q2 * sc), &ae);
                                if (am != 0.0f) qw4_cu_add_scaled_2e_f32(lane_m[2], lane_e[2], zm * am, ze + ae, &lane_m[2], &lane_e[2]);
                            }
                            if (has_r3) {
                                int32_t q3 = scar_core_int4_unpack_nibble_i32((uint32_t)(pk2 >> 4));
                                if (q3 != 0) {
                                    int ae = 0;
                                    float am = qw4_cu_frexp_ieee_bits(__float_as_uint((float)q3 * sc), &ae);
                                    if (am != 0.0f) qw4_cu_add_scaled_2e_f32(lane_m[3], lane_e[3], zm * am, ze + ae, &lane_m[3], &lane_e[3]);
                                }
                            }
                        }
                    }
                }
            }

            if (gp.num_col_spikes > 0u) {
                size_t sp_off = (size_t)gp.spikes_offset;
                size_t vals_off = sp_off + (size_t)scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
                for (uint32_t s = lane; s < gp.num_col_spikes; s += 32u) {
                    uint32_t cid = qw4_cu_ld_u32(blob, sp_off + (size_t)s * 4u);
                    if (cid >= gp.cols) continue;
                    float xm = x_col_m[s_off + (size_t)cid];
                    int   xe = x_col_e[s_off + (size_t)cid];
                    if (xm == 0.0f || xe <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                    size_t col_base = vals_off + (size_t)s * (size_t)gp.rows * 2u;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        if (sub < r_rem) {
                            float sv = qw4_cu_f16_to_f32_finite(qw4_cu_ld_u16(blob, col_base + (size_t)(r0 + sub) * 2u));
                            if (sv != 0.0f) {
                                int se = 0;
                                float sm = qw4_cu_frexp_ieee_bits(__float_as_uint(sv), &se);
                                qw4_cu_add_scaled_2e_f32(lane_m[sub], lane_e[sub], xm * sm, xe + se, &lane_m[sub], &lane_e[sub]);
                            }
                        }
                    }
                }
            }

            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                if (sub < r_rem) {
                    uint32_t r = r0 + sub;
                    uint16_t rm_h = (lane == 0u) ? qw4_cu_ld_u16(blob, deq + (size_t)r * 2u) : 0u;
                    int re2       = (lane == 0u) ? (int)qw4_cu_ld_i16(blob, deq + (size_t)gp.rows * 2u + (size_t)r * 2u) : 0;
                    if (((f_only_mask >> sub) & 1u) != 0u) {
                        float fsum = scar_warp_reduce_sum(fast_acc[sub]);
                        if (lane == 0u) {
                            int fe = 0;
                            float fm = (fsum != 0.0f && scar_core_isfinite_f32(fsum)) ? qw4_cu_frexp_ieee_bits(__float_as_uint(fsum), &fe) : 0.0f;
                            yr[r] = (fm != 0.0f) ? qw4_cu_unscale_row_2e_f32(fm, t_max_e + fe, rm_h, re2) : 0.0f;
                        }
                    } else {
                        float yv = qw4_cu_warp_finalize_row_2e(lane_m[sub], lane_e[sub], rm_h, re2, lane);
                        if (lane == 0u) yr[r] = yv;
                    }
                }
            }
        }
        /* CTA-uniform WAR barrier before next grid-stride iteration overwrites s_tb_sc */
        if (sr_cache > 0u && use_i4_scar) __syncthreads();
    }
}

/* Kernel 5: Weight-Reusing Block-GEMM (4 warps x 1 row x TM=8 tokens, 128 threads, 1 init barrier for E8H SMEM). */
__global__ void k_qw4_block_gemm(
    ScarGpuBlockGemvParams standalone_gp,
    const uint8_t* blob_base,
    const ScarGpuMoeExpertSlot* moe_slots,
    const ScarGpuMoeGemmChunk* chunks,
    const uint32_t* assign_dst,
    const uint32_t* moe_meta,
    const float* x_col_m,
    const int32_t* x_col_e,
    const float* x_rot,
    const int32_t* tile_e,
    const float* z_scar,
    const int32_t* z_e_buf,
    const float* e8_lut,
    const float* d4_lut,
    const uint16_t* e8h10_lut,
    float* out_y,
    ScarGpuQw4ElemParams ep
) {
    uint32_t start_a = 0u;
    uint32_t t_cnt   = 0u;
    ScarGpuBlockGemvParams gp;
    const uint8_t* blob = blob_base;

    if (ep.mode == 0u) {
        start_a = blockIdx.y * SCAR_QW4_GEMM_TM;
        if (start_a >= ep.aux0) return;
        t_cnt = qw4_cu_min_u32(SCAR_QW4_GEMM_TM, ep.aux0 - start_a);
        gp = standalone_gp;
    } else {
        if (ep.num_groups != 0u && blockIdx.y >= moe_meta[1]) return;
        ScarGpuMoeGemmChunk ch = chunks[blockIdx.y];
        start_a = ch.start_assign;
        t_cnt   = qw4_cu_min_u32(ch.t_cnt, SCAR_QW4_GEMM_TM);
        if (t_cnt == 0u) return;
        ScarGpuQw4ElemParams res_ep = {};
        res_ep.mode = 3u;
        res_ep.aux0 = ch.slot_idx * 2u + ((ep.mode == 2u) ? 1u : 0u);
        blob = qw4_cu_resolve_gemv_slot(standalone_gp, blob_base, moe_slots, assign_dst, res_ep, 0u, &gp);
    }

    uint32_t tid    = threadIdx.x;
    uint32_t sg_id  = tid >> 5;
    uint32_t lane   = tid & 31u;
    uint32_t group4 = lane >> 2;
    uint32_t sub4   = lane & 3u;
    uint32_t bpr    = gp.blocks_per_row;
    uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    uint32_t blks_per_tile = qw4_cu_max_u32(tile_w >> 6, 1u);
    uint32_t tile_shift    = qw4_cu_ctz_u32(blks_per_tile);
    uint32_t c_stride      = scar_core_sci2d_code_stride(gp.codec_mode);
    int use_e8_ms   = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    int use_i4_scar = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    int fp16_scales = ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 1 : 0;
    uint32_t n_tiles = (bpr + blks_per_tile - 1u) >> tile_shift;
    int has_extra    = (gp.scar_rank > 0u || gp.num_col_spikes > 0u) ? 1 : 0;
    size_t deq         = (size_t)gp.deq_offset;
    size_t scr_stride  = (size_t)ep.dim;
    size_t tile_stride = (size_t)ep.group_dim;
    size_t base_s_off  = (size_t)start_a * scr_stride;
    size_t base_t_off  = (size_t)start_a * tile_stride;
    size_t y_stride    = (size_t)((ep.aux1 > 0u) ? ep.aux1 : gp.rows);

    const float4* e8_lut4 = (const float4*)e8_lut;
    const float4* d4_lut4 = (const float4*)d4_lut;
    int is_e8h_gm   = scar_core_sci2d_is_e8h(gp.codec_mode);
    int is_e8h10_gm = scar_core_sci2d_is_e8h10(gp.codec_mode);
    int is_holo4_gm = (gp.codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
    __shared__ Qw4CuE8hLutSmem s_e8h_lut;
    if (is_e8h_gm || is_e8h10_gm) {
        if (is_e8h_gm) {
            for (uint32_t oi = tid; oi < 256u; oi += 128u) {
                s_e8h_lut.u16[oi] = (uint16_t)scar_core_e8h_orbit_pack_u16(oi);
            }
        } else if (e8h10_lut != nullptr) {
            const uint4* lut4 = (const uint4*)e8h10_lut;
            s_e8h_lut.u4[tid] = lut4[tid];
        } else {
            s_e8h_lut.u4[tid] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        }
        __syncthreads();
    }

    int t_max_e[SCAR_QW4_GEMM_TM];
    uint32_t fast_ok_mask = 0u;
    for (uint32_t t = 0u; t < SCAR_QW4_GEMM_TM; ++t) t_max_e[t] = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint32_t t = 0u; t < t_cnt; ++t) {
        if (qw4_cu_scan_tile_e_span(tile_e, base_t_off + (size_t)t * tile_stride, n_tiles, lane, fp16_scales, &t_max_e[t])) {
            fast_ok_mask |= (1u << t);
        }
    }

    size_t tb_bpr    = ((size_t)gp.rows + 63u) >> 6;
    size_t tb_sc_off = (size_t)scar_core_int4_blk64_scales_off(gp.scar_rank, gp.rows);

    for (uint32_t r = blockIdx.x * SCAR_QW4_GEMM_ROWS_PER_TG + sg_id;
         r < gp.rows;
         r += gridDim.x * SCAR_QW4_GEMM_ROWS_PER_TG) {
        uint16_t rm_h = qw4_cu_ld_u16(blob, deq + (size_t)r * 2u);
        int re2       = (int)qw4_cu_ld_i16(blob, deq + (size_t)gp.rows * 2u + (size_t)r * 2u);
        uint32_t row_blk0 = r * bpr;

        float fast_acc[SCAR_QW4_GEMM_TM];
        float lane_m[SCAR_QW4_GEMM_TM];
        int   lane_e[SCAR_QW4_GEMM_TM];
        for (uint32_t t = 0u; t < SCAR_QW4_GEMM_TM; ++t) {
            fast_acc[t] = 0.0f; lane_m[t] = 0.0f; lane_e[t] = 0;
        }

        for (uint32_t cb = group4; cb < bpr; cb += 8u) {
            uint32_t t_idx = cb >> tile_shift;
            uint32_t blk   = row_blk0 + cb;
            uint32_t bs_u  = qw4_cu_block_scale_bits(blob, gp, blk);
            if (!scar_core_f32_bits_is_pos_finite(bs_u)) continue;
            size_t coff = (size_t)gp.codes_offset + (size_t)blk * (size_t)c_stride;

            if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
                uint64_t w64 = qw4_cu_ld_u64(blob, coff + (size_t)sub4 * 8u);
                float4 q0, q1, q2, q3;
                qw4_cu_int4_unpack16_u64(w64, &q0, &q1, &q2, &q3);
                size_t xb4 = (size_t)cb * 16u + (size_t)sub4 * 4u;
                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    int te = tile_e[base_t_off + (size_t)t * tile_stride + (size_t)t_idx];
                    if (te <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                    const float4* xr4 = (const float4*)(x_rot + base_s_off + (size_t)t * scr_stride) + xb4;
                    float pd = (qw4_cu_dot4(q0, xr4[0]) + qw4_cu_dot4(q1, xr4[1]))
                             + (qw4_cu_dot4(q2, xr4[2]) + qw4_cu_dot4(q3, xr4[3]));
                    int f_ok = ((fast_ok_mask >> t) & 1u) ? 1 : 0;
                    float ts = f_ok ? scar_core_pow2_exact_f32(te - t_max_e[t]) : 1.0f;
                    qw4_cu_block_accum_hybrid(pd, bs_u, te, f_ok, ts, lane, sub4, &fast_acc[t], &lane_m[t], &lane_e[t]);
                }
            } else {
                int te_v[SCAR_QW4_GEMM_TM];
                int any_active = 0;
                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    int tv = tile_e[base_t_off + (size_t)t * tile_stride + (size_t)t_idx];
                    te_v[t] = tv;
                    if (tv > SCAR_QW4_EMPTY_EXP_FLOOR) any_active = 1;
                }
                if (!any_active) continue;
                float pdot[SCAR_QW4_GEMM_TM];
                for (uint32_t t = 0u; t < t_cnt; ++t) pdot[t] = 0.0f;

                if (gp.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                    uint16_t sh16 = use_e8_ms ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
                    for (uint32_t og = 0u; og < 2u; ++og) {
                        uint32_t g = sub4 * 2u + og;
                        uint8_t code = blob[coff + (size_t)g];
                        if (code == 0u) continue;
                        float smul = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, g)) : 1.0f;
                        uint32_t loff4 = (uint32_t)code * 2u;
                        float4 lv0 = e8_lut4[loff4 + 0u];
                        float4 lv1 = e8_lut4[loff4 + 1u];
                        size_t xb4 = (size_t)cb * 16u + (size_t)g * 2u;
                        for (uint32_t t = 0u; t < t_cnt; ++t) {
                            if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                            const float4* xr4 = (const float4*)(x_rot + base_s_off + (size_t)t * scr_stride) + xb4;
                            pdot[t] += (qw4_cu_dot4(lv0, xr4[0]) + qw4_cu_dot4(lv1, xr4[1])) * smul;
                        }
                    }
                } else if (scar_core_sci2d_is_twisted_e8(gp.codec_mode) != 0) {
                    uint16_t p1 = 0u, p2 = 0u, p3 = 0u, rot16 = 0u;
                    if (qw4_cu_twisted_load_sub4_codes(blob, gp, coff, blk, sub4, &p1, &p2, &p3, &rot16)) {
                        for (uint32_t og = 0u; og < 2u; ++og) {
                            uint8_t c1 = (uint8_t)((p1 >> (og * 8u)) & 0xFFu);
                            uint8_t c2 = (uint8_t)((p2 >> (og * 8u)) & 0xFFu);
                            uint8_t c3 = (uint8_t)((p3 >> (og * 8u)) & 0xFFu);
                            if ((c1 | c2 | c3) == 0u) continue;
                            uint32_t g  = sub4 * 2u + og;
                            uint32_t m2 = scar_core_e8_ms_unpack_octad((uint32_t)rot16, g);
                            float4 lv0, lv1;
                            qw4_cu_twisted_decode_octad(e8_lut4, gp.codec_mode, c1, c2, c3, m2, &lv0, &lv1);
                            size_t xb4 = (size_t)cb * 16u + (size_t)g * 2u;
                            for (uint32_t t = 0u; t < t_cnt; ++t) {
                                if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                const float4* xr4 = (const float4*)(x_rot + base_s_off + (size_t)t * scr_stride) + xb4;
                                pdot[t] += qw4_cu_dot4(lv0, xr4[0]) + qw4_cu_dot4(lv1, xr4[1]);
                            }
                        }
                    }
                } else if (is_e8h_gm || is_e8h10_gm) {
                    uint16_t orb2  = qw4_cu_ld_u16(blob, coff + (size_t)sub4 * 2u);
                    uint16_t aux16 = (is_holo4_gm || is_e8h10_gm)
                        ? qw4_cu_ld_u16(blob, (size_t)gp.shells_offset + (size_t)blk * 2u) : 0u;
                    uint32_t hi4 = is_e8h10_gm ? (((uint32_t)aux16 >> (sub4 * 4u)) & 0xFu) : 0u;
                    if (((uint32_t)orb2 | hi4) != 0u) {
                        uint8_t  hp     = blob[coff + 8u + (size_t)sub4];
                        uint32_t max_oi = is_e8h10_gm ? SCAR_E8H10_MAX_ORBIT : 255u;
                        for (uint32_t og = 0u; og < 2u; ++og) {
                            uint32_t g   = sub4 * 2u + og;
                            uint32_t lo8 = ((uint32_t)orb2 >> (og * 8u)) & 0xFFu;
                            uint32_t oi  = is_e8h10_gm
                                ? scar_core_e8h10_unpack_oi(lo8, (uint32_t)aux16, g) : lo8;
                            if (oi == 0u || oi > max_oi) continue;
                            uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)hp, og);
                            uint32_t rm = is_holo4_gm ? scar_core_e8_ms_unpack_octad((uint32_t)aux16, g) : 0u;
                            float4 lv0, lv1;
                            qw4_cu_e8h_octad_from_pack((uint32_t)s_e8h_lut.u16[oi], h4, rm, &lv0, &lv1);
                            size_t xb4 = (size_t)cb * 16u + (size_t)g * 2u;
                            for (uint32_t t = 0u; t < t_cnt; ++t) {
                                if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                                const float4* xr4 = (const float4*)(x_rot + base_s_off + (size_t)t * scr_stride) + xb4;
                                pdot[t] += qw4_cu_dot4(lv0, xr4[0]) + qw4_cu_dot4(lv1, xr4[1]);
                            }
                        }
                    }
                } else if (gp.codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
                    for (uint32_t qg = 0u; qg < 4u; ++qg) {
                        uint32_t g = sub4 * 4u + qg;
                        uint8_t code = blob[coff + (size_t)g];
                        if (code == 0u) continue;
                        float4 dv = d4_lut4[(uint32_t)code];
                        size_t xb4 = (size_t)cb * 16u + (size_t)g;
                        for (uint32_t t = 0u; t < t_cnt; ++t) {
                            if (te_v[t] <= SCAR_QW4_EMPTY_EXP_FLOOR) continue;
                            const float4* xr4 = (const float4*)(x_rot + base_s_off + (size_t)t * scr_stride) + xb4;
                            pdot[t] += qw4_cu_dot4(dv, xr4[0]);
                        }
                    }
                }
                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    int f_ok = ((fast_ok_mask >> t) & 1u) ? 1 : 0;
                    float ts = (f_ok && te_v[t] > SCAR_QW4_EMPTY_EXP_FLOOR) ? scar_core_pow2_exact_f32(te_v[t] - t_max_e[t]) : 1.0f;
                    qw4_cu_block_accum_hybrid(pdot[t], bs_u, te_v[t], f_ok, ts, lane, sub4, &fast_acc[t], &lane_m[t], &lane_e[t]);
                }
            }
        }

        uint32_t fast_only_mask = 0u;
        for (uint32_t t = 0u; t < t_cnt; ++t) {
            int f_ok = ((fast_ok_mask >> t) & 1u) ? 1 : 0;
            int f_only = f_ok && !has_extra && (__any_sync(SCAR_FULL_WARP_MASK, lane_m[t] != 0.0f) == 0);
            if (f_only) fast_only_mask |= (1u << t);
            else if (f_ok) qw4_cu_merge_fast_acc_2e(fast_acc[t], t_max_e[t], lane, &lane_m[t], &lane_e[t]);
        }

        if (gp.scar_rank > 0u) {
            uint32_t sr = qw4_cu_min_u32(gp.scar_rank, 64u);
            if (!use_i4_scar) {
                uint32_t tb_stride = scar_core_ternary_row_bytes(gp.scar_rank);
                size_t tb_row = (size_t)gp.tb_offset + (size_t)r * (size_t)tb_stride;
                for (uint32_t k = lane; k < sr; k += 32u) {
                    float tb_v = scar_core_unpack_ternary_elem(blob[tb_row + (size_t)(k >> 2)], k & 3u);
                    if (tb_v == 0.0f) continue;
                    for (uint32_t t = 0u; t < t_cnt; ++t) {
                        size_t z_idx = (size_t)(start_a + t) * 64u + (size_t)k;
                        float zm = z_scar[z_idx];
                        if (zm != 0.0f) {
                            qw4_cu_add_scaled_2e_f32(lane_m[t], lane_e[t], zm * tb_v, z_e_buf[z_idx], &lane_m[t], &lane_e[t]);
                        }
                    }
                }
            } else {
                uint32_t rblk = r >> 6, rsub = r & 63u;
                for (uint32_t k = lane; k < sr; k += 32u) {
                    size_t blk_id = (size_t)k * tb_bpr + (size_t)rblk;
                    uint16_t sc_h = qw4_cu_ld_u16(blob, (size_t)gp.tb_offset + tb_sc_off + blk_id * 2u);
                    if (sc_h == 0u) continue;
                    uint8_t pk = blob[(size_t)gp.tb_offset + blk_id * 32u + (size_t)(rsub >> 1)];
                    int32_t qv = scar_core_int4_unpack_nibble_i32((rsub & 1u) != 0u ? (uint32_t)(pk >> 4) : (uint32_t)(pk & 0x0Fu));
                    if (qv == 0) continue;
                    int ae = 0;
                    float am = qw4_cu_frexp_ieee_bits(__float_as_uint((float)qv * qw4_cu_f16_to_f32_finite(sc_h)), &ae);
                    if (am == 0.0f) continue;
                    for (uint32_t t = 0u; t < t_cnt; ++t) {
                        size_t z_idx = (size_t)(start_a + t) * 64u + (size_t)k;
                        float zm = z_scar[z_idx];
                        if (zm != 0.0f) {
                            qw4_cu_add_scaled_2e_f32(lane_m[t], lane_e[t], zm * am, z_e_buf[z_idx] + ae, &lane_m[t], &lane_e[t]);
                        }
                    }
                }
            }
        }

        if (gp.num_col_spikes > 0u) {
            size_t sp_off = (size_t)gp.spikes_offset;
            size_t vals_off = sp_off + (size_t)scar_core_col_spike_vals_rel_off(gp.num_col_spikes);
            for (uint32_t s = lane; s < gp.num_col_spikes; s += 32u) {
                uint32_t cid = qw4_cu_ld_u32(blob, sp_off + (size_t)s * 4u);
                if (cid >= gp.cols) continue;
                float sv = qw4_cu_f16_to_f32_finite(
                    qw4_cu_ld_u16(blob, vals_off + ((size_t)s * (size_t)gp.rows + (size_t)r) * 2u));
                if (sv == 0.0f) continue;
                int se = 0;
                float sm = qw4_cu_frexp_ieee_bits(__float_as_uint(sv), &se);
                for (uint32_t t = 0u; t < t_cnt; ++t) {
                    size_t c_idx = base_s_off + (size_t)t * scr_stride + (size_t)cid;
                    float xm = x_col_m[c_idx];
                    int   xe = x_col_e[c_idx];
                    if (xm != 0.0f && xe > SCAR_QW4_EMPTY_EXP_FLOOR) {
                        qw4_cu_add_scaled_2e_f32(lane_m[t], lane_e[t], xm * sm, xe + se, &lane_m[t], &lane_e[t]);
                    }
                }
            }
        }

        for (uint32_t t = 0u; t < t_cnt; ++t) {
            uint32_t dst_slot = (ep.mode == 2u) ? assign_dst[start_a + t] : (start_a + t);
            float yv = 0.0f;
            if (((fast_only_mask >> t) & 1u) != 0u) {
                float fsum = scar_warp_reduce_sum(fast_acc[t]);
                if (lane == 0u && fsum != 0.0f && scar_core_isfinite_f32(fsum)) {
                    int fe = 0;
                    float fm = qw4_cu_frexp_ieee_bits(__float_as_uint(fsum), &fe);
                    yv = qw4_cu_unscale_row_2e_f32(fm, t_max_e[t] + fe, rm_h, re2);
                }
            } else {
                yv = qw4_cu_warp_finalize_row_2e(lane_m[t], lane_e[t], rm_h, re2, lane);
            }
            if (lane == 0u) out_y[(size_t)dst_slot * y_stride + (size_t)r] = yv;
        }
    }
}

SCAR_DEV float qw4_cu_raw_f16_epilogue(float s_sum, int emax, uint32_t use_alpha, float alpha, uint32_t act_mode) {
    float val = 0.0f;
    uint32_t su = __float_as_uint(s_sum);
    if (emax > SCAR_QW4_EMPTY_EXP_FLOOR && scar_core_f32_bits_is_nonzero_finite(su)) {
        if (use_alpha != 0u) {
            int se = 0, ae = 0;
            float sm = qw4_cu_frexp_ieee_bits(su, &se);
            float am = qw4_cu_frexp_ieee_bits(__float_as_uint(scar_dev_sanitize(alpha)), &ae);
            val = (sm != 0.0f && am != 0.0f) ? qw4_cu_ldexp_2e_safe(sm * am, emax + se + ae) : 0.0f;
        } else {
            val = qw4_cu_ldexp_2e_safe(s_sum, emax);
        }
    }
    return scar_core_qw4_apply_raw_act_f32(val, act_mode);
}

/* Kernel 6 & 7: Raw FP16 GEMV & Batched GEMM (Tier-2 matrices, HC mixers, MoE routers; 128 threads). */
__global__ void k_qw4_raw_f16_gemv(
    const uint16_t* w_f16,
    const float* x,
    float* out_y,
    uint32_t rows,
    uint32_t cols,
    uint32_t act_mode,
    uint32_t use_alpha,
    float alpha
) {
    uint32_t tid   = threadIdx.x;
    uint32_t sg_id = tid >> 5;
    uint32_t lane  = tid & 31u;
    for (uint32_t tg_r0 = blockIdx.x * SCAR_QW4_GEMV_ROWS_PER_TG;
         tg_r0 < rows;
         tg_r0 += gridDim.x * SCAR_QW4_GEMV_ROWS_PER_TG) {
        uint32_t r0 = tg_r0 + sg_id * 2u;
        uint32_t r1 = r0 + 1u;
        if (r0 >= rows) continue;
        int has_r1 = (r1 < rows) ? 1 : 0;

        float lm0 = 0.0f, lm1 = 0.0f;
        int   le0 = 0,    le1 = 0;
        const uint16_t* wr0 = w_f16 + (size_t)r0 * (size_t)cols;
        const uint16_t* wr1 = has_r1 ? (w_f16 + (size_t)r1 * (size_t)cols) : wr0;

        for (uint32_t c = lane; c < cols; c += 32u) {
            uint32_t xu = __float_as_uint(scar_dev_sanitize(x[c]));
            if (scar_core_f32_bits_is_nonzero_finite(xu)) {
                uint32_t w0u = __float_as_uint(qw4_cu_f16_to_f32_finite(wr0[c]));
                qw4_cu_fma_2e_bits(w0u, xu, &lm0, &le0);
                if (has_r1) {
                    uint32_t w1u = __float_as_uint(qw4_cu_f16_to_f32_finite(wr1[c]));
                    qw4_cu_fma_2e_bits(w1u, xu, &lm1, &le1);
                }
            }
        }
        int k0 = (lm0 != 0.0f) ? le0 : SCAR_QW4_EMPTY_EXP_SENTINEL;
        int emax0 = scar_warp_reduce_max_i32(k0);
        float s0 = scar_warp_reduce_sum((lm0 != 0.0f && emax0 > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm0, le0 - emax0) : 0.0f);
        if (lane == 0u) out_y[r0] = qw4_cu_raw_f16_epilogue(s0, emax0, use_alpha, alpha, act_mode);
        if (has_r1) {
            int k1 = (lm1 != 0.0f) ? le1 : SCAR_QW4_EMPTY_EXP_SENTINEL;
            int emax1 = scar_warp_reduce_max_i32(k1);
            float s1 = scar_warp_reduce_sum((lm1 != 0.0f && emax1 > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm1, le1 - emax1) : 0.0f);
            if (lane == 0u) out_y[r1] = qw4_cu_raw_f16_epilogue(s1, emax1, use_alpha, alpha, act_mode);
        }
    }
}

__global__ void k_qw4_raw_f16_gemm(
    const uint16_t* w_f16,
    const float* x,
    float* out_y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch_size,
    uint32_t y_stride,
    uint32_t act_mode,
    uint32_t use_alpha,
    float alpha
) {
    uint32_t b0 = blockIdx.y * SCAR_QW4_GEMM_TM;
    if (b0 >= batch_size) return;
    uint32_t t_cnt = qw4_cu_min_u32(SCAR_QW4_GEMM_TM, batch_size - b0);
    uint32_t tid   = threadIdx.x;
    uint32_t sg_id = tid >> 5;
    uint32_t lane  = tid & 31u;
    size_t y_str = (size_t)((y_stride > 0u) ? y_stride : rows);
    for (uint32_t r = blockIdx.x * SCAR_QW4_GEMM_ROWS_PER_TG + sg_id;
         r < rows;
         r += gridDim.x * SCAR_QW4_GEMM_ROWS_PER_TG) {
        const uint16_t* wr = w_f16 + (size_t)r * (size_t)cols;
        float lm[SCAR_QW4_GEMM_TM];
        int   le[SCAR_QW4_GEMM_TM];
        for (uint32_t t = 0u; t < SCAR_QW4_GEMM_TM; ++t) { lm[t] = 0.0f; le[t] = 0; }

        for (uint32_t c = lane; c < cols; c += 32u) {
            uint32_t wu = __float_as_uint(qw4_cu_f16_to_f32_finite(wr[c]));
            if (!scar_core_f32_bits_is_nonzero_finite(wu)) continue;
            for (uint32_t t = 0u; t < t_cnt; ++t) {
                uint32_t xu = __float_as_uint(scar_dev_sanitize(x[(size_t)(b0 + t) * (size_t)cols + (size_t)c]));
                qw4_cu_fma_2e_bits(wu, xu, &lm[t], &le[t]);
            }
        }
        for (uint32_t t = 0u; t < t_cnt; ++t) {
            int kt = (lm[t] != 0.0f) ? le[t] : SCAR_QW4_EMPTY_EXP_SENTINEL;
            int emax = scar_warp_reduce_max_i32(kt);
            float st = scar_warp_reduce_sum((lm[t] != 0.0f && emax > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm[t], le[t] - emax) : 0.0f);
            if (lane == 0u) {
                out_y[(size_t)(b0 + t) * y_str + (size_t)r] = qw4_cu_raw_f16_epilogue(st, emax, use_alpha, alpha, act_mode);
            }
        }
    }
}

/* Kernel 8: Sovereign MoE Top-K Tsallis-1.5 Sparse Routing (Zero Softmax, 128 threads, Grid=(B,1,1)). */
__global__ void k_qw4_moe_route_tsallis15(
    ScarGpuMoeRouteParams rp,
    const float* logits,
    uint32_t* out_ids,
    float* out_w
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = rp.num_experts;
    uint32_t K = qw4_cu_min_u32(rp.top_k, SCAR_MOE_MAX_TOPK);
    if (E == 0u || K == 0u) return;

    const float* lb = logits + (size_t)b * (size_t)E;
    uint32_t* ob_id = out_ids + (size_t)b * (size_t)SCAR_MOE_MAX_TOPK;
    float*    ob_w  = out_w   + (size_t)b * (size_t)SCAR_MOE_MAX_TOPK;

    __shared__ float    s_topv[SCAR_MOE_MAX_TOPK];
    __shared__ uint32_t s_topi[SCAR_MOE_MAX_TOPK];
    __shared__ float    s_wmax[4];
    __shared__ uint32_t s_widx[4];

    if (tid < SCAR_MOE_MAX_TOPK) {
        s_topv[tid] = -SCAR_FLT_MAX_F32;
        s_topi[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    #pragma unroll 1
    for (uint32_t k = 0u; k < K; ++k) {
        float lv = -SCAR_FLT_MAX_F32;
        uint32_t li = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < E; e += 128u) {
            int taken = 0;
            for (uint32_t p = 0u; p < k; ++p) {
                if (s_topi[p] == e) { taken = 1; break; }
            }
            if (taken) continue;
            float v = lb[e];
            if (!scar_core_isfinite_f32(v)) continue;
            if (li == 0xFFFFFFFFu || v > lv || (v == lv && e < li)) {
                lv = v;
                li = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(SCAR_FULL_WARP_MASK, lv, off);
            uint32_t oi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, li, off);
            if (oi != 0xFFFFFFFFu && (li == 0xFFFFFFFFu || ov > lv || (ov == lv && oi < li))) {
                lv = ov; li = oi;
            }
        }
        if (lane == 0u) { s_wmax[warp] = lv; s_widx[warp] = li; }
        __syncthreads();
        if (tid == 0u) {
            float bv = -SCAR_FLT_MAX_F32;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t oi = s_widx[w];
                float ov = s_wmax[w];
                if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov; bi = oi;
                }
            }
            s_topv[k] = bv;
            s_topi[k] = bi;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float z_sel[SCAR_MOE_MAX_TOPK];
        float p_sel[SCAR_MOE_MAX_TOPK];
        uint32_t n_valid = 0u;
        float inv_t = scar_core_tsallis15_simplex_inv_temp_f32(K);
        for (uint32_t k = 0u; k < K; ++k) {
            if (s_topi[k] != 0xFFFFFFFFu && scar_core_isfinite_f32(s_topv[k])) {
                z_sel[n_valid++] = scar_dev_sanitize(s_topv[k] * inv_t);
            }
        }
        for (uint32_t k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) { ob_id[k] = 0u; ob_w[k] = 0.0f; }
        if (n_valid > 0u) {
            scar_core_tsallis15_probs_small_f32(z_sel, p_sel, (int)n_valid);
            uint32_t vi = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                if (s_topi[k] != 0xFFFFFFFFu && scar_core_isfinite_f32(s_topv[k])) {
                    ob_id[k] = s_topi[k];
                    ob_w[k]  = p_sel[vi++];
                }
            }
        }
    }
}

/* Kernel 9: Parallel 1024-Element Bitonic MoE Group Sort (256 threads, Grid=(1,1,1)). */
__global__ void k_qw4_moe_group_sort(
    ScarGpuMoeGroupSortParams gp,
    const uint32_t* topk_ids,
    const float* topk_w,
    uint32_t* assign_eid,
    uint32_t* assign_tok,
    uint32_t* assign_dst,
    ScarGpuMoeGemmChunk* out_chunks,
    uint32_t* moe_meta
) {
    __shared__ uint32_t s_keys[SCAR_QW4_MOE_MAX_ASSIGN];
    uint32_t tid = threadIdx.x;
    uint32_t B = qw4_cu_min_u32(gp.batch_size, SCAR_QW4_PREFILL_MAX_BATCH);
    uint32_t K = qw4_cu_min_u32(gp.top_k, SCAR_MOE_MAX_TOPK);
    uint32_t E = gp.num_experts;
    uint32_t n_pairs = B * K;
    const uint32_t max_valid_eid = (1u << (32u - SCAR_QW4_MOE_SORT_EID_SHIFT)) - 1u;

    for (uint32_t idx = tid; idx < SCAR_QW4_MOE_MAX_ASSIGN; idx += 256u) {
        uint32_t key = 0xFFFFFFFFu;
        if (idx < n_pairs) {
            uint32_t b = idx / K;
            uint32_t k = idx - b * K;
            uint32_t eid = topk_ids[b * SCAR_MOE_MAX_TOPK + k];
            float w = topk_w[b * SCAR_MOE_MAX_TOPK + k];
            if (eid < E && eid < max_valid_eid && scar_core_isfinite_f32(w) && w > 0.0f) {
                key = (eid << SCAR_QW4_MOE_SORT_EID_SHIFT) | (b << 3) | k;
            }
        }
        s_keys[idx] = key;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t k = 2u; k <= SCAR_QW4_MOE_MAX_ASSIGN; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = tid; i < SCAR_QW4_MOE_MAX_ASSIGN; i += 256u) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    int asc = ((i & k) == 0u) ? 1 : 0;
                    uint32_t ki = s_keys[i];
                    uint32_t kj = s_keys[ixj];
                    if ((asc && ki > kj) || (!asc && ki < kj)) {
                        s_keys[i] = kj;
                        s_keys[ixj] = ki;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t total_a = 0u, n_chunks = 0u, cur_eid = 0xFFFFFFFFu, run_start = 0u, run_cnt = 0u;
        for (uint32_t i = 0u; i < SCAR_QW4_MOE_MAX_ASSIGN; ++i) {
            uint32_t key = s_keys[i];
            if (key == 0xFFFFFFFFu) break;
            uint32_t eid = key >> SCAR_QW4_MOE_SORT_EID_SHIFT;
            uint32_t b   = (key >> 3) & (SCAR_QW4_PREFILL_MAX_BATCH - 1u);
            uint32_t k   = key & (SCAR_MOE_MAX_TOPK - 1u);
            assign_eid[total_a] = eid;
            assign_tok[total_a] = b;
            assign_dst[total_a] = b * K + k;
            if (eid == cur_eid && run_cnt < SCAR_QW4_GEMM_TM) {
                run_cnt++;
            } else {
                if (run_cnt > 0u) {
                    ScarGpuMoeGemmChunk ch = { cur_eid, run_start, run_cnt, 0u };
                    out_chunks[n_chunks++] = ch;
                }
                cur_eid = eid; run_start = total_a; run_cnt = 1u;
            }
            total_a++;
        }
        if (run_cnt > 0u) {
            ScarGpuMoeGemmChunk ch = { cur_eid, run_start, run_cnt, 0u };
            out_chunks[n_chunks++] = ch;
        }
        moe_meta[0] = total_a;
        moe_meta[1] = n_chunks;
    }
}

/* Kernel 10: DeltaNet Circular Depthwise Conv1d + C^1 Rational Gate (B == 1 & Batched B <= 128). */
__global__ void k_qw4_deltanet_conv(
    ScarGpuDeltaNetStepParams dp,
    const float* qkv_in,
    const uint16_t* conv_w,
    float* conv_ring,
    float* qkv_out
) {
    uint32_t qkv_total = 2u * dp.num_k_heads * dp.k_head_dim + dp.num_v_heads * dp.v_head_dim;
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= qkv_total) return;
    uint32_t ck = qw4_cu_min_u32(qw4_cu_max_u32(dp.conv_kernel, 1u), 16u);
    uint32_t B  = qw4_cu_max_u32(dp.batch_size, 1u);
    size_t wbase = (size_t)gid * (size_t)ck;

    if (B == 1u) {
        uint32_t pos = dp.conv_pos % ck;
        conv_ring[(size_t)pos * (size_t)qkv_total + (size_t)gid] = scar_dev_sanitize(qkv_in[gid]);
        float acc_m = 0.0f;
        int   acc_e = 0;
        for (uint32_t k = 0u; k < ck; ++k) {
            uint32_t lag  = ck - 1u - k;
            uint32_t slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
            uint32_t wu = __float_as_uint(qw4_cu_f16_to_f32_finite(conv_w[wbase + (size_t)k]));
            uint32_t xu = __float_as_uint(scar_dev_sanitize(conv_ring[(size_t)slot * (size_t)qkv_total + (size_t)gid]));
            qw4_cu_fma_2e_bits(wu, xu, &acc_m, &acc_e);
        }
        float acc = scar_dev_sanitize((acc_m != 0.0f) ? qw4_cu_ldexp_2e_safe(acc_m, acc_e) : 0.0f);
        qkv_out[gid] = scar_core_c1_x_logistic_f32(acc);
        return;
    }

    uint32_t wu_reg[16];
    float    ring_reg[16];
    for (uint32_t k = 0u; k < ck; ++k) {
        wu_reg[k]   = __float_as_uint(qw4_cu_f16_to_f32_finite(conv_w[wbase + (size_t)k]));
        ring_reg[k] = scar_dev_sanitize(conv_ring[(size_t)k * (size_t)qkv_total + (size_t)gid]);
    }
    uint32_t pos = dp.conv_pos % ck;
    for (uint32_t b = 0u; b < B; ++b) {
        size_t b_off = (size_t)b * (size_t)qkv_total + (size_t)gid;
        ring_reg[pos] = scar_dev_sanitize(qkv_in[b_off]);
        float acc_m = 0.0f;
        int   acc_e = 0;
        for (uint32_t k = 0u; k < ck; ++k) {
            uint32_t lag  = ck - 1u - k;
            uint32_t slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
            qw4_cu_fma_2e_bits(wu_reg[k], __float_as_uint(ring_reg[slot]), &acc_m, &acc_e);
        }
        float acc = scar_dev_sanitize((acc_m != 0.0f) ? qw4_cu_ldexp_2e_safe(acc_m, acc_e) : 0.0f);
        qkv_out[b_off] = scar_core_c1_x_logistic_f32(acc);
        pos = (pos + 1u) % ck;
    }
    for (uint32_t k = 0u; k < ck; ++k) {
        conv_ring[(size_t)k * (size_t)qkv_total + (size_t)gid] = ring_reg[k];
    }
}

/* Kernel 11 & 12: DeltaNet O(1) Recurrence (Single-Token & SRAM-Tiled Batched B <= 128, 128 threads, canonical [nv,kd,vd]). */
SCAR_DEV void qw4_cu_dn_norm_zgate_smem_128(
    float* s_y, const float* norm_w, const float* z_head, uint32_t has_norm, uint32_t has_z_gate,
    uint32_t vd, float* out_head, uint32_t tid
) {
    if (has_norm != 0u) {
        int warp = (int)(tid >> 5);
        int lane = (int)(tid & 31u);
        uint32_t local_amax_u = 0u;
        for (uint32_t j = tid; j < vd; j += 128u) {
            uint32_t u = __float_as_uint(scar_dev_sanitize(s_y[j])) & 0x7FFFFFFFu;
            if (u > local_amax_u) local_amax_u = u;
        }
        uint32_t amax_u = scar_dev_coop128_reduce_max_u32(local_amax_u, warp, lane);
        if (amax_u == 0u) {
            for (uint32_t j = tid; j < vd; j += 128u) s_y[j] = 0.0f;
            __syncthreads();
        } else {
            int e_max = 0;
            (void)qw4_cu_frexp_ieee_bits(amax_u, &e_max);
            double lsum = 0.0;
            for (uint32_t j = tid; j < vd; j += 128u) {
                double ys = (double)qw4_cu_ldexp_2e_safe(s_y[j], -e_max);
                lsum += ys * ys;
            }
            double sum_sq = scar_dev_coop128_reduce_sum_f64(lsum, warp, lane);
            float inv_rms = scar_core_sat_inv_rms_2e_f32((float)(sum_sq / (double)vd), e_max);
            for (uint32_t j = tid; j < vd; j += 128u) {
                float ys = qw4_cu_ldexp_2e_safe(s_y[j], -e_max) * inv_rms;
                float nw = scar_dev_sanitize(norm_w[j]); /* DeltaNet dn_norm uses direct w (NOT 1+w) */
                s_y[j] = scar_dev_sanitize(ys * nw);
            }
            __syncthreads();
        }
    }
    for (uint32_t j = tid; j < vd; j += 128u) {
        float yv = scar_dev_sanitize(s_y[j]);
        if (has_z_gate != 0u) {
            /* Official output_gate_type = "sigmoid" -> pure C^1 logistic gate */
            yv *= scar_core_c1_logistic_f32(scar_dev_sanitize(z_head[j]));
        }
        out_head[j] = scar_dev_sanitize(yv);
    }
    __syncthreads();
}

__global__ void k_qw4_deltanet_recur(
    ScarGpuDeltaNetStepParams dp,
    const float* qkv_conv,
    const float* z_raw,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state_s,
    float* out_y
) {
    uint32_t vh = blockIdx.x;
    if (vh >= dp.num_v_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t kd = dp.k_head_dim;
    uint32_t vd = dp.v_head_dim;
    uint32_t group_v = qw4_cu_max_u32(dp.num_v_heads / qw4_cu_max_u32(dp.num_k_heads, 1u), 1u);
    uint32_t kh = vh / group_v;
    uint32_t q_dim = dp.num_k_heads * kd;

    __shared__ float s_S[4096];
    __shared__ float s_tile_red[128];
    __shared__ float s_delta[32];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_y[256];

    for (uint32_t i = tid; i < kd; i += 128u) {
        s_q[i] = scar_dev_sanitize(qkv_conv[(size_t)kh * (size_t)kd + (size_t)i]);
        s_k[i] = scar_dev_sanitize(qkv_conv[(size_t)q_dim + (size_t)kh * (size_t)kd + (size_t)i]);
    }
    __syncthreads();
    (void)qw4_cu_unit_row_2e<128u, true, true>(s_q, kd, tid);
    (void)qw4_cu_unit_row_2e<128u, true, true>(s_k, kd, tid);
    float q_scale = rsqrtf((float)kd);
    for (uint32_t i = tid; i < kd; i += 128u) s_q[i] = scar_dev_sanitize(s_q[i] * q_scale);
    __syncthreads();

    float alpha = 0.0f, beta = 0.0f;
    scar_core_qw4_deltanet_gates_f32(a_log[vh], dt_bias[vh], a_raw[vh], b_raw[vh], &alpha, &beta);

    const float* v_head = qkv_conv + (size_t)(2u * q_dim) + (size_t)vh * (size_t)vd;
    float* S = state_s + (size_t)vh * (size_t)kd * (size_t)vd;
    uint32_t sg_id = tid >> 5;
    uint32_t lane  = tid & 31u;
    uint32_t j_tile_w = (kd <= 128u) ? 32u : 16u;

    #pragma unroll 1
    for (uint32_t j0 = 0u; j0 < vd; j0 += j_tile_w) {
        uint32_t j_cnt = qw4_cu_min_u32(j_tile_w, vd - j0);
        float pred_p = 0.0f;
        if (lane < j_cnt) {
            uint32_t j = j0 + lane;
            for (uint32_t i = sg_id; i < kd; i += 4u) {
                float sv = scar_dev_sanitize(S[(size_t)i * (size_t)vd + (size_t)j] * alpha);
                s_S[i * j_tile_w + lane] = sv;
                pred_p += sv * s_k[i];
            }
            s_tile_red[sg_id * 32u + lane] = pred_p;
        }
        __syncthreads();
        if (sg_id == 0u && lane < j_cnt) {
            float pred = (s_tile_red[0u * 32u + lane] + s_tile_red[1u * 32u + lane])
                       + (s_tile_red[2u * 32u + lane] + s_tile_red[3u * 32u + lane]);
            s_delta[lane] = (beta > 0.0f)
                ? scar_dev_sanitize(beta * (scar_dev_sanitize(v_head[j0 + lane]) - scar_dev_sanitize(pred)))
                : 0.0f;
        }
        __syncthreads();
        float d_j = (lane < j_cnt) ? s_delta[lane] : 0.0f;
        float y_p = 0.0f;
        if (lane < j_cnt) {
            uint32_t j = j0 + lane;
            for (uint32_t i = sg_id; i < kd; i += 4u) {
                float sv = scar_dev_sanitize(s_S[i * j_tile_w + lane] + s_k[i] * d_j);
                S[(size_t)i * (size_t)vd + (size_t)j] = sv;
                y_p += sv * s_q[i];
            }
            s_tile_red[sg_id * 32u + lane] = y_p;
        }
        __syncthreads();
        if (sg_id == 0u && lane < j_cnt) {
            float yv = (s_tile_red[0u * 32u + lane] + s_tile_red[1u * 32u + lane])
                     + (s_tile_red[2u * 32u + lane] + s_tile_red[3u * 32u + lane]);
            s_y[j0 + lane] = scar_dev_sanitize(yv);
        }
        __syncthreads();
    }

    qw4_cu_dn_norm_zgate_smem_128(
        s_y, norm_w, z_raw + (size_t)vh * (size_t)vd, dp.has_norm, dp.has_z_gate, vd, out_y + (size_t)vh * (size_t)vd, tid);
}

__global__ void k_qw4_deltanet_recur_batch(
    ScarGpuDeltaNetStepParams dp,
    const float* qkv_conv,
    const float* z_raw,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state_s,
    float* out_y
) {
    uint32_t vh = blockIdx.x;
    if (vh >= dp.num_v_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t B = qw4_cu_min_u32(qw4_cu_max_u32(dp.batch_size, 1u), SCAR_QW4_PREFILL_MAX_BATCH);
    uint32_t kd = dp.k_head_dim;
    uint32_t vd = dp.v_head_dim;
    uint32_t nv = dp.num_v_heads;
    uint32_t group_v = qw4_cu_max_u32(nv / qw4_cu_max_u32(dp.num_k_heads, 1u), 1u);
    uint32_t kh = vh / group_v;
    uint32_t q_dim = dp.num_k_heads * kd;
    uint32_t v_total = nv * vd;
    uint32_t qkv_total = 2u * q_dim + v_total;

    __shared__ float s_S[4096];
    __shared__ float s_tile_red[128];
    __shared__ float s_delta[32];
    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_y[256];
    __shared__ float s_alpha[SCAR_QW4_PREFILL_MAX_BATCH];
    __shared__ float s_beta[SCAR_QW4_PREFILL_MAX_BATCH];

    float al = a_log[vh];
    float dt = dt_bias[vh];
    for (uint32_t b = tid; b < B; b += 128u) {
        float a_b = 0.0f, bt_b = 0.0f;
        scar_core_qw4_deltanet_gates_f32(
            al, dt, a_raw[(size_t)b * (size_t)nv + (size_t)vh],
            b_raw[(size_t)b * (size_t)nv + (size_t)vh], &a_b, &bt_b);
        s_alpha[b] = a_b;
        s_beta[b]  = bt_b;
    }
    __syncthreads();

    float q_scale = rsqrtf((float)kd);
    float* S = state_s + (size_t)vh * (size_t)kd * (size_t)vd;
    uint32_t sg_id = tid >> 5;
    uint32_t lane  = tid & 31u;
    uint32_t j_tile_w = (kd <= 128u) ? 32u : 16u;

    #pragma unroll 1
    for (uint32_t j0 = 0u; j0 < vd; j0 += j_tile_w) {
        uint32_t j_cnt = qw4_cu_min_u32(j_tile_w, vd - j0);
        if (lane < j_cnt) {
            uint32_t j = j0 + lane;
            for (uint32_t i = sg_id; i < kd; i += 4u) {
                s_S[i * j_tile_w + lane] = scar_dev_sanitize(S[(size_t)i * (size_t)vd + (size_t)j]);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t b = 0u; b < B; ++b) {
            size_t b_qkv = (size_t)b * (size_t)qkv_total;
            for (uint32_t i = tid; i < kd; i += 128u) {
                s_q[i] = scar_dev_sanitize(qkv_conv[b_qkv + (size_t)kh * (size_t)kd + (size_t)i]);
                s_k[i] = scar_dev_sanitize(qkv_conv[b_qkv + (size_t)q_dim + (size_t)kh * (size_t)kd + (size_t)i]);
            }
            __syncthreads();
            (void)qw4_cu_unit_row_2e<128u, true, true>(s_q, kd, tid);
            (void)qw4_cu_unit_row_2e<128u, true, true>(s_k, kd, tid);
            for (uint32_t i = tid; i < kd; i += 128u) s_q[i] = scar_dev_sanitize(s_q[i] * q_scale);
            __syncthreads();

            float alpha_b = s_alpha[b];
            float beta_b  = s_beta[b];
            const float* v_head = qkv_conv + b_qkv + (size_t)(2u * q_dim) + (size_t)vh * (size_t)vd;
            float pred_p = 0.0f;
            if (lane < j_cnt) {
                for (uint32_t i = sg_id; i < kd; i += 4u) {
                    float sv = scar_dev_sanitize(s_S[i * j_tile_w + lane] * alpha_b);
                    s_S[i * j_tile_w + lane] = sv;
                    pred_p += sv * s_k[i];
                }
                s_tile_red[sg_id * 32u + lane] = pred_p;
            }
            __syncthreads();
            if (sg_id == 0u && lane < j_cnt) {
                float pred = (s_tile_red[0u * 32u + lane] + s_tile_red[1u * 32u + lane])
                           + (s_tile_red[2u * 32u + lane] + s_tile_red[3u * 32u + lane]);
                s_delta[lane] = (beta_b > 0.0f)
                    ? scar_dev_sanitize(beta_b * (scar_dev_sanitize(v_head[j0 + lane]) - scar_dev_sanitize(pred)))
                    : 0.0f;
            }
            __syncthreads();
            float d_j = (lane < j_cnt) ? s_delta[lane] : 0.0f;
            float y_p = 0.0f;
            if (lane < j_cnt) {
                for (uint32_t i = sg_id; i < kd; i += 4u) {
                    float sv = scar_dev_sanitize(s_S[i * j_tile_w + lane] + s_k[i] * d_j);
                    s_S[i * j_tile_w + lane] = sv;
                    y_p += sv * s_q[i];
                }
                s_tile_red[sg_id * 32u + lane] = y_p;
            }
            __syncthreads();
            if (sg_id == 0u && lane < j_cnt) {
                float yv = (s_tile_red[0u * 32u + lane] + s_tile_red[1u * 32u + lane])
                         + (s_tile_red[2u * 32u + lane] + s_tile_red[3u * 32u + lane]);
                out_y[(size_t)b * (size_t)v_total + (size_t)vh * (size_t)vd + (size_t)(j0 + lane)] = scar_dev_sanitize(yv);
            }
            __syncthreads();
        }

        if (lane < j_cnt) {
            uint32_t j = j0 + lane;
            for (uint32_t i = sg_id; i < kd; i += 4u) {
                S[(size_t)i * (size_t)vd + (size_t)j] = s_S[i * j_tile_w + lane];
            }
        }
        __syncthreads();
    }

    if (dp.has_norm != 0u || dp.has_z_gate != 0u) {
        #pragma unroll 1
        for (uint32_t b = 0u; b < B; ++b) {
            size_t o_off = (size_t)b * (size_t)v_total + (size_t)vh * (size_t)vd;
            for (uint32_t j = tid; j < vd; j += 128u) s_y[j] = out_y[o_off + (size_t)j];
            __syncthreads();
            qw4_cu_dn_norm_zgate_smem_128(s_y, norm_w, z_raw + o_off, dp.has_norm, dp.has_z_gate, vd, out_y + o_off, tid);
        }
    }
}

/* Wave 2D-0 DRY: Lock-free CAS-saturated atomic Q15 accumulation capped at SCAR_QW4_STATE_MAX_ATTN_Q15 (1u<<30). */
SCAR_DEV void qw4_cu_atomic_sat_add_q15(uint32_t* addr, uint32_t add) {
    if (add == 0u) return;
    uint32_t cur = *(const volatile uint32_t*)addr;
    while (cur < SCAR_QW4_STATE_MAX_ATTN_Q15) {
        uint32_t nxt = scar_core_qw4_q15_sat_add_u32(cur, add);
        uint32_t prev = atomicCAS(addr, cur, nxt);
        if (prev == cur) break;
        cur = prev;
    }
}

/* Kernel 13: Transplanted Sovereign SCache MH State Prep & Ring/W_fast Update (256 threads, Grid=(1,1,1)). */
__global__ void k_qw4_scache_mh_update(
    ScarGpuQw4ScacheParams sp,
    float* q_raw,
    float* k_raw,
    const float* v_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    float* w_fast,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    float* d_work_sc,
    uint32_t* d_sc_meta,
    float* sink_k,
    float* sink_v,
    float* hier_balls
) {
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);

    uint32_t D        = sp.d_model;
    uint32_t o_in     = sp.q_in_dim;
    uint32_t kv_dim   = sp.kv_in_dim;
    uint32_t hd       = qw4_cu_max_u32(sp.head_dim, 1u);
    uint32_t n_q      = qw4_cu_max_u32(sp.n_q_heads, 1u);
    uint32_t n_kv     = qw4_cu_max_u32(sp.n_kv_heads, 1u);
    uint32_t gqa_rep  = qw4_cu_max_u32(n_q / n_kv, 1u);
    uint32_t sub_d    = qw4_cu_max_u32(sp.sub_d, 1u);
    uint32_t h_kv_sub = qw4_cu_max_u32(sp.h_kv_sub, 1u);

    float* qu_D         = d_work_sc;
    float* k_phase0     = qu_D     + (size_t)D;
    float* ku_kv        = k_phase0 + (size_t)kv_dim;
    float* pred         = ku_kv        + (size_t)kv_dim;
    float* s_attn_stash = pred         + (size_t)kv_dim;
    float* surp_stash   = s_attn_stash + (size_t)n_kv;

    if (tid == 0u) d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = 0u;

    if (sp.q_norm_dim > 0u) {
        #pragma unroll 1
        for (uint32_t g = 0u; g < n_q; ++g) {
            qw4_cu_rms_norm_2e_dev_256(q_raw + (size_t)g * (size_t)hd, q_norm_w, 1, 1, hd,
                                       q_raw + (size_t)g * (size_t)hd, tid);
        }
    }
    if (sp.k_norm_dim > 0u) {
        #pragma unroll 1
        for (uint32_t g = 0u; g < n_kv; ++g) {
            qw4_cu_rms_norm_2e_dev_256(k_raw + (size_t)g * (size_t)hd, k_norm_w, 1, 1, hd,
                                       k_raw + (size_t)g * (size_t)hd, tid);
        }
    }

    uint32_t rl        = qw4_cu_min_u32(qw4_cu_max_u32(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    uint32_t sink_len  = qw4_cu_min_u32(sp.sink_len, qw4_cu_min_u32(SCAR_QW4_MAX_SINK_LEN, rl));
    uint32_t rot_dim   = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    float    so2_base  = sp.so2_base_freq;
    uint32_t nb        = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint32_t kb        = scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg);
    uint32_t wb        = (nb >= 2u) ? scar_core_qw4_bank_cfg_write_bank(sp.bank_cfg) : 0u;
    if (wb >= nb) wb = 0u;
    int      is_fp16   = (int)scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags);
    int      has_tag   = (int)scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags);
    int      is_el     = (int)scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags);
    int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    uint32_t birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint32_t tag_off   = scar_core_qw4_ring_aux_tag_off(n_kv, rl, has_birth);
    uint32_t kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag);
    __shared__ uint32_t s_vslot;
    uint32_t b_off = 0u, b_cap = rl, b_pol = SCAR_QW4_BANK_PROMOTE | (is_el ? SCAR_QW4_BANK_ELASTIC : 0u);
    uint32_t rpos  = d_sc_meta[0];
    uint32_t rval  = d_sc_meta[1];
    uint32_t b_wc  = 0u;
    uint32_t bst_off = 0u;
    if (nb >= 2u) {
        uint32_t bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, wb);
        bst_off          = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, wb);
        b_off            = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
        b_cap            = qw4_cu_max_u32(d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF], 1u);
        b_pol            = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
        rpos             = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
        rval             = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
        b_wc             = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF];
        if ((b_pol & SCAR_QW4_BANK_FREEZE_ONCE) != 0u && rval >= b_cap) {
            wb      = 0u;
            bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, 0u);
            bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, 0u);
            b_off   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
            b_cap   = qw4_cu_max_u32(d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF], 1u);
            b_pol   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
            rpos    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
            rval    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
            b_wc    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF];
        }
    }
    uint32_t sink_cnt  = qw4_cu_min_u32(d_sc_meta[2], sink_len);
    uint32_t evicted   = d_sc_meta[4];
    if (rpos >= b_cap) rpos = rpos % b_cap;
    if (rval > b_cap)  rval = b_cap;

    int evicting_now  = (rval >= b_cap) ? 1 : 0;
    int elastic_evict = scar_core_qw4_bank_should_elastic_evict(
        evicting_now, wb, b_pol, sink_cnt, sink_len);
    uint32_t vslot = rpos;
    if (elastic_evict) {
        if (tid == 0u) {
            uint32_t tail_len = scar_core_qw4_elastic_tail_len(b_cap);
            uint32_t tail_birth_floor = 0u;
            if (nb <= 1u) {
                tail_birth_floor = sp.step_idx - tail_len;
            } else {
                uint32_t lo = 0u, hi = sp.step_idx;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
                    uint32_t cnt = 0u;
                    for (uint32_t s = 0u; s < b_cap; ++s) {
                        if (ring_attn_q15[(size_t)birth_off + (size_t)(b_off + s)] >= mid) cnt++;
                    }
                    if (cnt >= tail_len) lo = mid;
                    else hi = mid - 1u;
                }
                tail_birth_floor = lo;
            }
            uint32_t best_s     = rpos;
            uint64_t best_attn  = UINT64_MAX;
            uint32_t best_birth = UINT32_MAX;
            for (uint32_t s = 0u; s < b_cap; ++s) {
                uint32_t rb = ring_attn_q15[(size_t)birth_off + (size_t)(b_off + s)];
                if (rb >= tail_birth_floor) continue;
                uint64_t asum = 0ULL;
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    asum += (uint64_t)ring_attn_q15[(size_t)hkv * (size_t)rl + (size_t)(b_off + s)];
                }
                if (asum < best_attn || (asum == best_attn && rb < best_birth)) {
                    best_attn  = asum;
                    best_birth = rb;
                    best_s     = s;
                }
            }
            s_vslot = best_s;
        }
        __syncthreads();
        vslot = s_vslot;
    }
    uint32_t gslot = b_off + vslot;
    uint32_t biorth_evict_flag = 0u;
    uint32_t evict_step_out = 0u;
    float surp = 0.0f;

    if (evicting_now) {
        if (wb == 0u && sink_cnt < sink_len) {
            size_t s_row = (size_t)sink_cnt * (size_t)kv_dim;
            for (uint32_t c = tid; c < kv_dim; c += 256u) {
                sink_k[s_row + (size_t)c] = qw4_cu_ring_load_f32(
                    ring_k, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 0);
                sink_v[s_row + (size_t)c] = qw4_cu_ring_load_f32(
                    ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
            }
            sink_cnt += 1u;
            __syncthreads();
        } else if ((b_pol & SCAR_QW4_BANK_PROMOTE) != 0u) {
            /* Read ring_birth strictly inside PROMOTE (followed by barriers before Step 3 writes ring_birth: zero WAR race!) */
            uint32_t evict_step = (has_birth != 0)
                ? ring_attn_q15[(size_t)birth_off + (size_t)gslot]
                : ((sp.step_idx >= rl) ? (sp.step_idx - rl) : 0u);
            for (uint32_t c = tid; c < kv_dim; c += 256u) {
                k_phase0[c] = qw4_cu_ring_load_f32(
                    ring_k, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 0);
            }
            __syncthreads();
            if (rot_dim >= 2u) {
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    qw4_cu_so2_rotate_head<256u, false>(k_phase0 + (size_t)hkv * (size_t)hd, rot_dim, evict_step, 1, so2_base, tid);
                }
                __syncthreads();
            }
            for (uint32_t c = tid; c < kv_dim; c += 256u) ku_kv[c] = k_phase0[c];
            __syncthreads();
            #pragma unroll 1
            for (uint32_t b = 0u; b < h_kv_sub; ++b) {
                (void)qw4_cu_unit_row_2e<256u, false, false>(ku_kv + (size_t)b * (size_t)sub_d, sub_d, tid);
            }

            uint32_t local_amax_u = 0u;
            for (uint32_t c = tid; c < kv_dim; c += 256u) {
                uint32_t b = c / sub_d;
                uint32_t i = c - b * sub_d;
                float alpha_b = scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
                size_t w_off = (size_t)b * (size_t)sub_d * (size_t)sub_d + (size_t)i * (size_t)sub_d;
                size_t k_off = (size_t)b * (size_t)sub_d;
                float dm = 0.0f;
                int   de = 0;
                for (uint32_t j = 0u; j < sub_d; ++j) {
                    qw4_cu_fma_2e_bits(__float_as_uint(scar_dev_sanitize(w_fast[w_off + (size_t)j])),
                                       __float_as_uint(ku_kv[k_off + (size_t)j]), &dm, &de);
                }
                float p_c = 0.0f;
                if (dm != 0.0f) {
                    int ae = 0;
                    float am = qw4_cu_frexp_ieee_bits(__float_as_uint(alpha_b), &ae);
                    p_c = qw4_cu_ldexp_2e_safe(dm * am, de + ae);
                }
                pred[c] = p_c;
                float v_old_c = qw4_cu_ring_load_f32(
                    ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
                uint32_t vu = __float_as_uint(v_old_c) & 0x7FFFFFFFu;
                uint32_t pu = __float_as_uint(p_c) & 0x7FFFFFFFu;
                if (vu > local_amax_u) local_amax_u = vu;
                if (pu > local_amax_u) local_amax_u = pu;
            }
            uint32_t amax_u = scar_dev_coop256_reduce_max_u32(local_amax_u, warp, lane);
            __syncthreads();

            if (amax_u > 0u) {
                int e_sc = 0;
                (void)qw4_cu_frexp_ieee_bits(amax_u, &e_sc);
                double err2_tot = 0.0, vn2_tot = 0.0;
                #pragma unroll 1
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    uint32_t h_lo = hkv * hd;
                    uint32_t h_hi = qw4_cu_min_u32(h_lo + hd, kv_dim);
                    uint32_t local_ah = 0u;
                    for (uint32_t c = h_lo + tid; c < h_hi; c += 256u) {
                        float v_old_c = qw4_cu_ring_load_f32(
                            ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
                        uint32_t vu = __float_as_uint(v_old_c) & 0x7FFFFFFFu;
                        uint32_t pu = __float_as_uint(scar_dev_sanitize(pred[c])) & 0x7FFFFFFFu;
                        if (vu > local_ah) local_ah = vu;
                        if (pu > local_ah) local_ah = pu;
                    }
                    uint32_t amax_h = scar_dev_coop256_reduce_max_u32(local_ah, warp, lane);
                    if (amax_h > 0u) {
                        int e_h = 0;
                        (void)qw4_cu_frexp_ieee_bits(amax_h, &e_h);
                        double err2_hl = 0.0, vn2_hl = 0.0;
                        for (uint32_t c = h_lo + tid; c < h_hi; c += 256u) {
                            float v_old_c = qw4_cu_ring_load_f32(
                                ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
                            double vs = (double)qw4_cu_ldexp_2e_safe(v_old_c, -e_h);
                            double ps = (double)qw4_cu_ldexp_2e_safe(scar_dev_sanitize(pred[c]), -e_h);
                            double ev_s = vs - ps;
                            err2_hl += ev_s * ev_s;
                            vn2_hl  += vs * vs;
                        }
                        double err2_h  = scar_dev_coop256_reduce_sum_f64(err2_hl, warp, lane);
                        double vn2_h   = scar_dev_coop256_reduce_sum_f64(vn2_hl,  warp, lane);
                        float  one_h   = qw4_cu_ldexp_2e_safe(1.0f, -e_h);
                        double denom_h = sqrt(fmax(vn2_h, 0.0)) + (double)one_h;
                        float  sh      = 0.0f;
                        if (scar_isfinite_f64(denom_h) && denom_h > 0.0) {
                            sh = scar_core_clamp_unit_f32((float)(sqrt(fmax(err2_h, 0.0)) / denom_h));
                        } else if (err2_h > 0.0) {
                            sh = 1.0f;
                        }
                        if (tid == 0u) surp_stash[hkv] = sh;
                        int d2e = 2 * (e_h - e_sc);
                        err2_tot += scar_scale_pow2_f64(err2_h, d2e);
                        vn2_tot  += scar_scale_pow2_f64(vn2_h,  d2e);
                    } else {
                        if (tid == 0u) surp_stash[hkv] = 0.0f;
                    }
                }
                float one_s = qw4_cu_ldexp_2e_safe(1.0f, -e_sc);
                double denom = sqrt(fmax(vn2_tot, 0.0)) + (double)one_s;
                if (scar_isfinite_f64(denom) && denom > 0.0) {
                    surp = scar_core_clamp_unit_f32((float)(sqrt(fmax(err2_tot, 0.0)) / denom));
                } else if (err2_tot > 0.0) {
                    surp = 1.0f;
                }
            } else {
                for (uint32_t hkv = tid; hkv < n_kv; hkv += 256u) {
                    surp_stash[hkv] = 0.0f;
                }
            }

            uint32_t qtr_pos_u = __float_as_uint(SCAR_QW4_WFAST_LR_F32);
            uint32_t qtr_neg_u = __float_as_uint(-SCAR_QW4_WFAST_LR_F32);
            for (uint32_t c = tid; c < kv_dim; c += 256u) {
                float v_old_c = qw4_cu_ring_load_f32(
                    ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
                float sm = 0.0f;
                int   se = 0;
                qw4_cu_fma_2e_bits(qtr_pos_u, __float_as_uint(v_old_c), &sm, &se);
                qw4_cu_fma_2e_bits(qtr_neg_u, __float_as_uint(scar_dev_sanitize(pred[c])), &sm, &se);
                pred[c] = (sm != 0.0f) ? qw4_cu_ldexp_2e_safe(sm, se) : 0.0f;
            }
            __syncthreads();

            size_t blk_elems = (size_t)sub_d * (size_t)sub_d;
            size_t total_wf  = (size_t)h_kv_sub * blk_elems;
            for (size_t idx = (size_t)tid; idx < total_wf; idx += 256u) {
                uint32_t b   = (uint32_t)(idx / blk_elems);
                uint32_t rem = (uint32_t)(idx - (size_t)b * blk_elems);
                uint32_t i   = rem / sub_d;
                uint32_t j   = rem - i * sub_d;
                size_t base  = (size_t)b * (size_t)sub_d;
                float alpha_b = scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
                float wf_v = scar_dev_sanitize(w_fast[idx]);
                float sv_v = pred[base + (size_t)i];
                float ku_v = ku_kv[base + (size_t)j];
                float4 chk = { wf_v, sv_v, ku_v, 0.0f };
                if (qw4_cu_f32x4_is_fast_normal(chk)) {
                    w_fast[idx] = scar_dev_sanitize(alpha_b * wf_v + sv_v * ku_v);
                } else {
                    float wm = 0.0f;
                    int   we = 0;
                    qw4_cu_fma_2e_bits(__float_as_uint(alpha_b), __float_as_uint(wf_v), &wm, &we);
                    qw4_cu_fma_2e_bits(__float_as_uint(sv_v),    __float_as_uint(ku_v), &wm, &we);
                    w_fast[idx] = (wm != 0.0f) ? qw4_cu_ldexp_2e_safe(wm, we) : 0.0f;
                }
            }
            __syncthreads();

            for (uint32_t c = tid; c < kv_dim; c += 256u) {
                ku_kv[c] = qw4_cu_ring_load_f32(
                    ring_k, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 0);
                pred[c]  = qw4_cu_ring_load_f32(
                    ring_v, ring_attn_q15, kvexp_off, rl, gslot, kv_dim, hd, c, is_fp16, 1);
            }
            const uint32_t* birth_ptr = (has_birth != 0) ? (ring_attn_q15 + (size_t)birth_off) : nullptr;
            for (uint32_t hkv = tid; hkv < n_kv; hkv += 256u) {
                const uint32_t* attn_h = ring_attn_q15 + (size_t)hkv * (size_t)rl;
                uint32_t max_nb = scar_core_qw4_ring_nb_max_q15_u32(attn_h, birth_ptr, b_off, b_cap, vslot, evict_step);
                s_attn_stash[hkv] = scar_core_qw4_attn_sat_sal_f32(
                    scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb), gqa_rep);
            }
            biorth_evict_flag = 1u;
            evict_step_out = evict_step;
            evicted = 1u;
            __syncthreads();
        }
    }

    size_t r_row = (size_t)gslot * (size_t)kv_dim;
    if (!is_fp16) {
        float* rk32 = (float*)ring_k;
        float* rv32 = (float*)ring_v;
        for (uint32_t c = tid; c < kv_dim; c += 256u) {
            rk32[r_row + (size_t)c] = scar_dev_sanitize(k_raw[c]);
            rv32[r_row + (size_t)c] = scar_dev_sanitize(v_raw[c]);
        }
        __syncthreads();
        if (rot_dim >= 2u) {
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                qw4_cu_so2_rotate_head<256u, false>(rk32 + r_row + (size_t)hkv * (size_t)hd, rot_dim, sp.step_idx, 0, so2_base, tid);
            }
            __syncthreads();
        }
    } else {
        /* Rotate k_raw in-place in FP32 (k_raw is dead after 6a; d_work_sc stays live for 6b!) */
        for (uint32_t c = tid; c < kv_dim; c += 256u) {
            k_raw[c] = scar_dev_sanitize(k_raw[c]);
        }
        __syncthreads();
        if (rot_dim >= 2u) {
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                qw4_cu_so2_rotate_head<256u, false>(k_raw + (size_t)hkv * (size_t)hd, rot_dim, sp.step_idx, 0, so2_base, tid);
            }
            __syncthreads();
        }
        uint16_t* rk16 = (uint16_t*)ring_k;
        uint16_t* rv16 = (uint16_t*)ring_v;
        #pragma unroll 1
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            size_t hbase = (size_t)hkv * (size_t)hd;
            uint32_t l_kamax = 0u, l_vamax = 0u;
            for (uint32_t d = tid; d < hd; d += 256u) {
                uint32_t ku = __float_as_uint(scar_dev_sanitize(k_raw[hbase + (size_t)d])) & 0x7FFFFFFFu;
                uint32_t vu = __float_as_uint(scar_dev_sanitize(v_raw[hbase + (size_t)d])) & 0x7FFFFFFFu;
                if (ku > l_kamax) l_kamax = ku;
                if (vu > l_vamax) l_vamax = vu;
            }
            uint32_t kamax = scar_dev_coop256_reduce_max_u32(l_kamax, warp, lane);
            uint32_t vamax = scar_dev_coop256_reduce_max_u32(l_vamax, warp, lane);
            int ke = scar_core_qw4_ring_fp16_exp_from_amax_u32(kamax);
            int ve = scar_core_qw4_ring_fp16_exp_from_amax_u32(vamax);
            for (uint32_t d = tid; d < hd; d += 256u) {
                rk16[r_row + hbase + (size_t)d] =
                    scar_core_qw4_ring_fp16_encode_elem_u16(k_raw[hbase + (size_t)d], ke);
                rv16[r_row + hbase + (size_t)d] =
                    scar_core_qw4_ring_fp16_encode_elem_u16(scar_dev_sanitize(v_raw[hbase + (size_t)d]), ve);
            }
            if (tid == 0u) {
                ring_attn_q15[(size_t)kvexp_off + (size_t)hkv * (size_t)rl + (size_t)gslot] =
                    scar_core_qw4_ring_fp16_pack_exp_u32(ke, ve);
            }
        }
        __syncthreads();
    }
    for (uint32_t hkv = tid; hkv < n_kv; hkv += 256u) {
        ring_attn_q15[(size_t)hkv * (size_t)rl + (size_t)gslot] = 0u;
    }
    if (has_birth != 0 && tid == 0u) {
        ring_attn_q15[(size_t)birth_off + (size_t)gslot] = sp.step_idx;
    }
    if (has_tag && tid == 0u) {
        ring_attn_q15[(size_t)tag_off + (size_t)gslot] =
            ((b_pol & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? sp.write_tag : 0u;
    }
    __syncthreads();
    uint32_t rpos_next = (rpos + 1u) % b_cap;
    uint32_t rval_now  = (rval < b_cap) ? (rval + 1u) : b_cap;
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
        d_sc_meta[2] = sink_cnt;
        d_sc_meta[SCAR_QW4_SC_META_INNOV_IDX]        = __float_as_uint(surp);
        d_sc_meta[4]                                 = evicted;
        d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = biorth_evict_flag;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_STEP_IDX]   = evict_step_out;
        d_sc_meta[SCAR_QW4_SC_META_EVICT_BANK_IDX]   = wb;
    }

    /* Stage 2D-4: MasterCtrlRing bounding-ball invalidation & pure-FP32 2^E cooperative sealing (Law-3 & Law-6 clean) */
    if (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE && hier_balls != nullptr) {
        uint32_t n_hblk = scar_core_qw4_hier_num_blocks(rl);
        uint32_t w_blk  = gslot >> SCAR_QW4_HIER_BLOCK_SHIFT;
        if (w_blk < n_hblk) {
            uint32_t h_stride = scar_core_qw4_hier_ball_stride(hd);
            for (uint32_t hkv = tid; hkv < n_kv; hkv += 256u) {
                hier_balls[((size_t)hkv * (size_t)n_hblk + (size_t)w_blk) * (size_t)h_stride + SCAR_QW4_HIER_BALL_VALID_OFF] = 0.0f;
            }
            uint32_t s_lo = w_blk << SCAR_QW4_HIER_BLOCK_SHIFT;
            uint32_t s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
            if (scar_core_qw4_hier_should_seal_block(gslot, elastic_evict, s_lo, s_hi, b_off, rval_now) != 0) {
                __syncthreads();
                #pragma unroll 1
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    float* ball = hier_balls + ((size_t)hkv * (size_t)n_hblk + (size_t)w_blk) * (size_t)h_stride;
                    float* cb   = ball + SCAR_QW4_HIER_BALL_META_FLOATS;
                    uint32_t bad_l = 0u;
                    if (is_fp16) {
                        for (uint32_t j = tid; j < SCAR_QW4_HIER_BLOCK_SIZE; j += 256u) {
                            uint32_t pk = ring_attn_q15[(size_t)kvexp_off + (size_t)hkv * (size_t)rl + (size_t)(s_lo + j)];
                            int ke = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
                            if (ke < -SCAR_QW4_HIER_FP16_EXP_LIMIT || ke > SCAR_QW4_HIER_FP16_EXP_LIMIT) bad_l = 1u;
                        }
                    }
                    uint32_t any_bad = scar_dev_coop256_reduce_max_u32(bad_l, warp, lane);
                    if (any_bad != 0u) continue;

                    uint32_t c_amax_l = 0u;
                    for (uint32_t c = tid; c < hd; c += 256u) {
                        float acc = 0.0f;
                        for (uint32_t j = 0u; j < SCAR_QW4_HIER_BLOCK_SIZE; ++j) {
                            uint32_t gs = s_lo + j;
                            float kv = qw4_cu_ring_load_f32(ring_k, ring_attn_q15, kvexp_off, rl, gs,
                                                            kv_dim, hd, hkv * hd + c, is_fp16, 0);
                            if (!scar_core_isfinite_f32(kv)) bad_l = 1u;
                            if (!is_fp16) {
                                uint32_t ku = __float_as_uint(kv) & 0x7FFFFFFFu;
                                if (ku != 0u && ku < SCAR_QW4_HIER_MIN_NORM_BITS_U32) bad_l = 1u;
                            }
                            if (scar_core_abs_f32(kv) >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                            acc += SCAR_QW4_HIER_INV_BLOCK_F32 * kv;
                        }
                        if (!scar_core_isfinite_f32(acc) || scar_core_abs_f32(acc) >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                        cb[c] = acc;
                        uint32_t au = __float_as_uint(acc) & 0x7FFFFFFFu;
                        if (au > c_amax_l) c_amax_l = au;
                    }
                    any_bad = scar_dev_coop256_reduce_max_u32(bad_l, warp, lane);
                    uint32_t c_amax_u = scar_dev_coop256_reduce_max_u32(c_amax_l, warp, lane);
                    __syncthreads();
                    if (any_bad != 0u) continue;

                    float c_norm = 0.0f;
                    if (c_amax_u > 0u) {
                        int ec = 0;
                        (void)qw4_cu_frexp_ieee_bits(c_amax_u, &ec);
                        float cn2_l = 0.0f;
                        for (uint32_t c = tid; c < hd; c += 256u) {
                            float v = qw4_cu_ldexp_2e_safe(cb[c], -ec);
                            cn2_l += v * v;
                        }
                        float cn2 = scar_dev_coop256_reduce_sum_f32(cn2_l, warp, lane);
                        if (cn2 > 0.0f) {
                            if (ec >= 126) bad_l = 1u;
                            else c_norm = qw4_cu_ldexp_2e_safe(sqrtf(cn2), ec);
                        }
                    }
                    if (!scar_core_isfinite_f32(c_norm) || c_norm >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;

                    float r_rot_l = 0.0f, r_nope_l = 0.0f;
                    for (uint32_t j = tid; j < SCAR_QW4_HIER_BLOCK_SIZE; j += 256u) {
                        uint32_t gs = s_lo + j;
                        uint32_t am_rot = 0u, am_nope = 0u;
                        for (uint32_t c = 0u; c < hd; ++c) {
                            float kv = qw4_cu_ring_load_f32(ring_k, ring_attn_q15, kvexp_off, rl, gs,
                                                            kv_dim, hd, hkv * hd + c, is_fp16, 0);
                            float hd_diff = 0.5f * kv - 0.5f * cb[c];
                            uint32_t du = __float_as_uint(hd_diff) & 0x7FFFFFFFu;
                            if (c < rot_dim) { if (du > am_rot)  am_rot  = du; }
                            else             { if (du > am_nope) am_nope = du; }
                        }
                        if (am_rot > 0u) {
                            int er = 0;
                            (void)qw4_cu_frexp_ieee_bits(am_rot, &er);
                            if (er >= 125) {
                                bad_l = 1u;
                            } else {
                                float s2 = 0.0f;
                                for (uint32_t c = 0u; c < rot_dim; ++c) {
                                    float kv = qw4_cu_ring_load_f32(ring_k, ring_attn_q15, kvexp_off, rl, gs,
                                                                    kv_dim, hd, hkv * hd + c, is_fp16, 0);
                                    float v = qw4_cu_ldexp_2e_safe(0.5f * kv - 0.5f * cb[c], -er);
                                    s2 += v * v;
                                }
                                float rn = (s2 > 0.0f) ? qw4_cu_ldexp_2e_safe(sqrtf(s2), er + 1) : 0.0f;
                                if (!scar_core_isfinite_f32(rn) || rn >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                                else if (rn > r_rot_l) r_rot_l = rn;
                            }
                        }
                        if (am_nope > 0u) {
                            int en = 0;
                            (void)qw4_cu_frexp_ieee_bits(am_nope, &en);
                            if (en >= 125) {
                                bad_l = 1u;
                            } else {
                                float s2 = 0.0f;
                                for (uint32_t c = rot_dim; c < hd; ++c) {
                                    float kv = qw4_cu_ring_load_f32(ring_k, ring_attn_q15, kvexp_off, rl, gs,
                                                                    kv_dim, hd, hkv * hd + c, is_fp16, 0);
                                    float v = qw4_cu_ldexp_2e_safe(0.5f * kv - 0.5f * cb[c], -en);
                                    s2 += v * v;
                                }
                                float rn = (s2 > 0.0f) ? qw4_cu_ldexp_2e_safe(sqrtf(s2), en + 1) : 0.0f;
                                if (!scar_core_isfinite_f32(rn) || rn >= SCAR_CS_SAT_CEIL_F32) bad_l = 1u;
                                else if (rn > r_nope_l) r_nope_l = rn;
                            }
                        }
                    }
                    any_bad = scar_dev_coop256_reduce_max_u32(bad_l, warp, lane);
                    float r_rot  = scar_dev_coop256_reduce_max_f32(r_rot_l,  warp, lane);
                    float r_nope = scar_dev_coop256_reduce_max_f32(r_nope_l, warp, lane);
                    if (any_bad == 0u && scar_core_isfinite_f32(r_rot) && scar_core_isfinite_f32(r_nope) &&
                        r_rot < SCAR_CS_SAT_CEIL_F32 && r_nope < SCAR_CS_SAT_CEIL_F32) {
                        if (tid == 0u) {
                            ball[SCAR_QW4_HIER_BALL_R_ROT_OFF]  = r_rot;
                            ball[SCAR_QW4_HIER_BALL_R_NOPE_OFF] = r_nope;
                            ball[SCAR_QW4_HIER_BALL_CNORM_OFF]  = c_norm;
                            ball[SCAR_QW4_HIER_BALL_VALID_OFF]  = 1.0f;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    if ((sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_QUERY) != 0u && D > 0u) {
        uint32_t q_fold = scar_core_qw4_uscar_q_fold(o_in, D);
        for (uint32_t c = tid; c < D; c += 256u) {
            qu_D[c] = scar_core_qw4_fold_mean_2e_f32(q_raw, c, D, o_in, q_fold);
        }
        __syncthreads();
        (void)qw4_cu_unit_row_2e<256u, false, false>(qu_D, D, tid);
    }
}

/* Kernel 14: Hardware-FP64 BiorthogonalDualWheel Schur-Woodbury + Cholesky Fail-Closed + Drain Ring
 * (Wave 2H-1 slim: zero bp_h / zero bkr_h; admission via exact g^T G^{-1} g; 256T, Grid=(n_kv,1,1)). */
SCAR_DEV void qw4_cu_biorth_fail_closed_256(
    float* uloo_h, uint32_t M,
    uint32_t* out_ginv_valid, uint32_t* out_ginv_writes, uint32_t tid
) {
    for (uint32_t m = tid; m < M; m += 256u) uloo_h[m] = 0.0f;
    __syncthreads();
    *out_ginv_valid  = 0u;
    *out_ginv_writes = 0u;
}

SCAR_DEV void qw4_cu_biorth_cholesky_rebuild_256(
    const void* bk_h,
    int is_bfp16,
    const uint32_t* bke_h,
    float* uloo_h,
    float* ginv_h,
    double* L_h,
    uint32_t M,
    uint32_t bmax,
    uint32_t hd,
    float lam_f32,
    uint32_t* out_ginv_valid,
    uint32_t* out_ginv_writes,
    uint32_t tid
) {
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    __shared__ uint32_t s_chol_ok;

    if (tid == 0u) s_chol_ok = 1u;
    __syncthreads();

    /* Build Gram + lambda*I in L_h (lower triangle) */
    size_t M2 = (size_t)M * (size_t)M;
    for (size_t idx = (size_t)tid; idx < M2; idx += 256u) L_h[idx] = 0.0;
    __syncthreads();

    #pragma unroll 1
    for (uint32_t i = 0u; i < M; ++i) {
        int ke_i = (is_bfp16 != 0) ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[i]) : 0;
        for (uint32_t j = (uint32_t)warp; j <= i; j += 8u) {
            int ke_j = (is_bfp16 != 0) ? scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[j]) : 0;
            double acc = 0.0;
            int bad = 0;
            if (is_bfp16 != 0) {
                const uint16_t* ki16 = ((const uint16_t*)bk_h) + (size_t)i * (size_t)hd;
                const uint16_t* kj16 = ((const uint16_t*)bk_h) + (size_t)j * (size_t)hd;
                for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                    float a = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)ki16[c], ke_i);
                    float b = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)kj16[c], ke_j);
                    if (!scar_core_isfinite_f32(a) || !scar_core_isfinite_f32(b)) bad = 1;
                    acc += (double)a * (double)b;
                }
            } else {
                const float* ki = ((const float*)bk_h) + (size_t)i * (size_t)hd;
                const float* kj = ((const float*)bk_h) + (size_t)j * (size_t)hd;
                for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                    float a = ki[c], b = kj[c];
                    if (!scar_core_isfinite_f32(a) || !scar_core_isfinite_f32(b)) bad = 1;
                    acc += (double)a * (double)b;
                }
            }
            acc = scar_warp_reduce_sum_f64(acc);
            if (__any_sync(SCAR_FULL_WARP_MASK, bad)) {
                if (lane == 0) atomicAnd(&s_chol_ok, 0u);
            } else if (lane == 0) {
                if (i == j) acc += (double)lam_f32;
                if (!scar_isfinite_f64(acc)) atomicAnd(&s_chol_ok, 0u);
                else L_h[(size_t)i * (size_t)M + (size_t)j] = acc;
            }
        }
    }
    __syncthreads();
    uint32_t chol_ok = s_chol_ok;
    __syncthreads();

    /* In-place FP64 Cholesky factorization G + lam*I = L * L^T (zero WAR races on s_chol_ok) */
    if (chol_ok != 0u) {
        #pragma unroll 1
        for (uint32_t j = 0u; j < M; ++j) {
            if (tid == 0u) {
                double sum = 0.0;
                for (uint32_t k = 0u; k < j; ++k) {
                    double ljk = L_h[(size_t)j * (size_t)M + (size_t)k];
                    sum += ljk * ljk;
                }
                double diag = L_h[(size_t)j * (size_t)M + (size_t)j] - sum;
                if (!scar_isfinite_f64(diag) || !(diag > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64)) {
                    s_chol_ok = 0u;
                } else {
                    L_h[(size_t)j * (size_t)M + (size_t)j] = sqrt(diag);
                }
            }
            __syncthreads();
            chol_ok = s_chol_ok;
            __syncthreads();
            if (chol_ok == 0u) break;
            double ljj = L_h[(size_t)j * (size_t)M + (size_t)j];
            for (uint32_t i = j + 1u + tid; i < M; i += 256u) {
                double sum = 0.0;
                for (uint32_t k = 0u; k < j; ++k) {
                    sum += L_h[(size_t)i * (size_t)M + (size_t)k] * L_h[(size_t)j * (size_t)M + (size_t)k];
                }
                double lij = (L_h[(size_t)i * (size_t)M + (size_t)j] - sum) / ljj;
                if (!scar_isfinite_f64(lij)) atomicAnd(&s_chol_ok, 0u);
                else L_h[(size_t)i * (size_t)M + (size_t)j] = lij;
            }
            __syncthreads();
            chol_ok = s_chol_ok;
            __syncthreads();
            if (chol_ok == 0u) break;
        }
    }

    /* Fail-closed fallback on non-SPD / NaN / overflow: u_loo = 0, ginv_valid = 0, ginv_writes = 0 */
    if (chol_ok == 0u) {
        qw4_cu_biorth_fail_closed_256(uloo_h, M, out_ginv_valid, out_ginv_writes, tid);
        return;
    }

    /* Parallel column-by-column TRSM: invert L * L^T -> ginv_h[M x bmax] across all 256 threads (zero s_tmp SMEM!) */
    uint32_t local_bad = 0u;
    #pragma unroll 1
    for (uint32_t col = tid; col < M; col += 256u) {
        double y0 = 1.0 / L_h[(size_t)col * (size_t)M + (size_t)col];
        if (!scar_isfinite_f64(y0) || !scar_core_isfinite_f32((float)y0)) {
            local_bad = 1u;
            break;
        }
        ginv_h[(size_t)col * (size_t)bmax + (size_t)col] = (float)y0;
        for (uint32_t i = col + 1u; i < M; ++i) {
            double sum = 0.0;
            for (uint32_t k = col; k < i; ++k) {
                sum += L_h[(size_t)i * (size_t)M + (size_t)k] * (double)ginv_h[(size_t)k * (size_t)bmax + (size_t)col];
            }
            double yv = -sum / L_h[(size_t)i * (size_t)M + (size_t)i];
            if (!scar_isfinite_f64(yv) || !scar_core_isfinite_f32((float)yv)) {
                local_bad = 1u;
                break;
            }
            ginv_h[(size_t)i * (size_t)bmax + (size_t)col] = (float)yv;
        }
        if (local_bad != 0u) break;
        for (int ii = (int)M - 1; ii >= 0; --ii) {
            uint32_t i = (uint32_t)ii;
            double sum = (i < col) ? 0.0 : (double)ginv_h[(size_t)i * (size_t)bmax + (size_t)col];
            for (uint32_t k = i + 1u; k < M; ++k) {
                sum -= L_h[(size_t)k * (size_t)M + (size_t)i] * (double)ginv_h[(size_t)k * (size_t)bmax + (size_t)col];
            }
            double val = sum / L_h[(size_t)i * (size_t)M + (size_t)i];
            if (!scar_isfinite_f64(val) || fabs(val) > (double)SCAR_FLT_MAX_F32) {
                local_bad = 1u;
                break;
            }
            float fv = (float)val;
            int env_ok = (i == col)
                ? scar_core_biorth_woodbury_diag_ok_f32(fv, lam_f32)
                : scar_core_biorth_woodbury_offdiag_ok_f32(fv, lam_f32);
            if (env_ok == 0) {
                local_bad = 1u;
                break;
            }
            ginv_h[(size_t)i * (size_t)bmax + (size_t)col] = fv;
        }
        if (local_bad != 0u) break;
    }
    uint32_t any_bad = scar_dev_coop256_reduce_max_u32(local_bad, warp, lane);
    if (any_bad != 0u) {
        qw4_cu_biorth_fail_closed_256(uloo_h, M, out_ginv_valid, out_ginv_writes, tid);
        return;
    }

    for (uint32_t m = tid; m < M; m += 256u) {
        uloo_h[m] = scar_core_loo_uniqueness_f32(ginv_h[(size_t)m * (size_t)bmax + (size_t)m]);
    }
    __syncthreads();
    *out_ginv_valid  = 1u;
    *out_ginv_writes = 0u;
}

__global__ void k_qw4_scache_mh_biorth_update(
    ScarGpuQw4ScacheParams sp,
    float* d_work_sc,
    double* d_work_sc_L,
    uint32_t* d_sc_meta,
    void* biorth_k,
    uint32_t* biorth_knorm,
    void* biorth_v,
    float* biorth_sal,
    uint32_t* biorth_birth,
    float* biorth_u_loo,
    uint32_t* biorth_attn_q15,
    float* biorth_ginv,
    float* d_drain_buf,
    uint32_t* d_drain_meta
) {
    if (d_sc_meta[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] == 0u) return;
    uint32_t hkv = blockIdx.x;
    uint32_t n_kv = qw4_cu_max_u32(sp.n_kv_heads, 1u);
    if (hkv >= n_kv) return;

    uint32_t tid     = threadIdx.x;
    int      warp    = (int)(tid >> 5);
    int      lane    = (int)(tid & 31u);
    uint32_t D       = sp.d_model;
    uint32_t kv_dim  = sp.kv_in_dim;
    uint32_t hd      = qw4_cu_min_u32(qw4_cu_max_u32(sp.head_dim, 1u), SCAR_QW4_MAX_HEAD_DIM);
    uint32_t n_q     = qw4_cu_max_u32(sp.n_q_heads, 1u);
    uint32_t gqa_rep = qw4_cu_max_u32(n_q / n_kv, 1u);
    uint32_t b_tot   = qw4_cu_min_u32(qw4_cu_max_u32(sp.biorth_slots, 1u), SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint32_t kb      = qw4_cu_min_u32(qw4_cu_max_u32(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint32_t b_sub   = qw4_cu_min_u32(qw4_cu_max_u32(b_tot / kb, 1u), SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    uint32_t rl      = qw4_cu_min_u32(qw4_cu_max_u32(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    int      is_bfp16 = scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags);

    float* k_rot_stash  = d_work_sc + (size_t)D + (size_t)kv_dim;
    float* v_old_stash  = k_rot_stash  + (size_t)kv_dim;
    float* s_attn_stash = v_old_stash  + (size_t)kv_dim;
    float* surp_stash   = s_attn_stash + (size_t)n_kv;
    double* L_h         = d_work_sc_L  + (size_t)hkv * (size_t)b_sub * (size_t)b_sub;

    __shared__ float    s_ku[SCAR_QW4_MAX_HEAD_DIM];
    __shared__ double   s_dk[SCAR_QW4_MAX_BIORTH_SLOTS];
    __shared__ double   s_w[SCAR_QW4_MAX_BIORTH_SLOTS];
    __shared__ double   s_r[SCAR_QW4_MAX_BIORTH_SLOTS];
    __shared__ uint32_t s_mut_mask[SCAR_QW4_BIORTH_BUCKET_MASK_WORDS]; /* Wave 2J-1b: 32 B NoPE semantic override bitmask */
    __shared__ uint32_t s_plan[10]; /* slot, new_cnt, dw, drain_slot, ev_birth, as_uint(ev_score), as_uint(s_eff), wb_ok, d_cnt, bk */

    /* 1. Flush non-local attention reinforcement across ALL kb buckets BEFORE early return */
    #pragma unroll 1
    for (uint32_t bk_i = 0u; bk_i < kb; ++bk_i) {
        uint32_t meta_i = scar_core_qw4_sc_meta_kv_off(hkv, bk_i, kb);
        uint32_t bc_i   = qw4_cu_min_u32(d_sc_meta[meta_i + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
        if (bc_i > 0u) {
            size_t base_i = (size_t)hkv * (size_t)b_tot + (size_t)bk_i * (size_t)b_sub;
            for (uint32_t m = tid; m < bc_i; m += 256u) {
                uint32_t aq = biorth_attn_q15[base_i + (size_t)m];
                if (aq > 0u) {
                    biorth_sal[base_i + (size_t)m] = scar_core_qw4_biorth_recall_boost_f32(
                        biorth_sal[base_i + (size_t)m], aq, gqa_rep);
                    biorth_attn_q15[base_i + (size_t)m] = 0u;
                }
            }
        }
    }
    __syncthreads();

    /* 2. Wave 2G-2/2H-1: Unit-normalize k_rot_stash in SMEM & capture bit-exact 32-bit 2^E knorm (zero bkr_h!) */
    uint32_t rot_dim = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    uint32_t meta0   = scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb);
    const float* kr_src = k_rot_stash + (size_t)hkv * (size_t)hd;
    const float* vr_src = v_old_stash + (size_t)hkv * (size_t)hd;
    for (uint32_t c = tid; c < hd; c += 256u) s_ku[c] = scar_dev_sanitize(kr_src[c]);
    __syncthreads();
    uint32_t knorm_pk = qw4_cu_unit_row_2e<256u, false, true, true>(s_ku, hd, tid);
    if (knorm_pk == 0u) {
        if (tid == 0u) {
            float prev_e = scar_dev_sanitize(__uint_as_float(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
            d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = __float_as_uint(scar_core_qw4_biorth_sal_ema_f32(0.0f, prev_e));
        }
        return;
    }

    /* 2b. Orthogonal H_8 Walsh-Rademacher bucket selection (kb <= 128, 0.0-ULP sequential order; zero barrier when kb == 1) */
    uint32_t bk = 0u;
    if (kb > 1u) {
        if (tid == 0u) {
            s_plan[9] = scar_core_qw4_biorth_route_bucket_ex_f32(
                s_ku, scar_core_qw4_biorth_route_c_start(hd, rot_dim), hd, kb);
        }
        __syncthreads();
        bk = s_plan[9];
    }
    uint32_t meta_h = scar_core_qw4_sc_meta_kv_off(hkv, bk, kb);
    uint32_t bc     = qw4_cu_min_u32(d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);

    size_t b_sbase = (size_t)hkv * (size_t)b_tot + (size_t)bk * (size_t)b_sub;
    size_t b_vbase = b_sbase * (size_t)hd;
    void*     bk_h   = (is_bfp16 != 0)
        ? (void*)(((uint16_t*)biorth_k) + b_vbase)
        : (void*)(((float*)biorth_k)    + b_vbase);
    uint32_t* bkn_h  = biorth_knorm + b_sbase;
    uint32_t* bke_h  = (is_bfp16 != 0)
        ? (biorth_knorm + (size_t)scar_core_qw4_biorth_bkvexp_off(n_kv, b_tot) + b_sbase)
        : nullptr;
    void*     bv_h   = (is_bfp16 != 0)
        ? (void*)(((uint16_t*)biorth_v) + b_vbase)
        : (void*)(((float*)biorth_v)    + b_vbase);
    float*    bsal_h = biorth_sal   + b_sbase;
    uint32_t* bb_h   = biorth_birth + b_sbase;
    float*    uloo_h = biorth_u_loo + b_sbase;
    uint32_t* ba_h   = biorth_attn_q15 + b_sbase;
    float*    ginv_h = biorth_ginv  + ((size_t)hkv * (size_t)kb + (size_t)bk) * (size_t)b_sub * (size_t)b_sub;

    /* 2b2. Wave 2H-2: Quantize-before-Gram under BIORTH_FP16 so s_dk, proj_sq & Woodbury match stored FP16 key */
    int ke_cand = 0;
    double kn2 = 1.0;
    if (is_bfp16 != 0) {
        uint32_t l_ak = 0u;
        for (uint32_t c = tid; c < hd; c += 256u) {
            uint32_t uk = __float_as_uint(s_ku[c]) & 0x7FFFFFFFu;
            if (uk > l_ak) l_ak = uk;
        }
        uint32_t ak = scar_dev_coop256_reduce_max_u32(l_ak, warp, lane);
        ke_cand = scar_core_qw4_ring_fp16_exp_from_amax_u32(ak);
        double l_kn2 = 0.0;
        for (uint32_t c = tid; c < hd; c += 256u) {
            uint32_t h16 = scar_core_qw4_ring_fp16_encode_elem_u16(s_ku[c], ke_cand);
            float qf = scar_core_qw4_ring_fp16_decode_elem_f32(h16, ke_cand);
            s_ku[c] = qf;
            l_kn2 += (double)qf * (double)qf;
        }
        kn2 = scar_dev_coop256_reduce_sum_f64(l_kn2, warp, lane);
        __syncthreads();
    }

    /* 2c. Lazy G^{-1} Cholesky rebuild before admission if invalid (persists GINV_VALID even if do_write == 0) */
    if (bc > 0u && d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] == 0u) {
        uint32_t out_gv = 0u, out_gw = 0u;
        qw4_cu_biorth_cholesky_rebuild_256(
            bk_h, is_bfp16, bke_h, uloo_h, ginv_h, L_h, bc, b_sub, hd,
            scar_core_qw4_biorth_ridge_f32(bc, hd), &out_gv, &out_gw, tid);
        if (tid == 0u) {
            d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = out_gv;
            d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = out_gw;
        }
        __syncthreads();
    }

    /* 3. Warp-parallel FP64 admission dot products s_dk[m] = <s_ku, bk_h[m]> + fused NoPE semantic override mask (0 extra reads!) */
    const bool nope_en = (scar_core_qw4_biorth_nope_enabled(hd, rot_dim) != 0);
    float ku_nope_n2 = 0.0f;
    if (bc > 0u) {
        if (nope_en) {
            if (tid < SCAR_QW4_BIORTH_BUCKET_MASK_WORDS) s_mut_mask[tid] = 0u;
            float ln2 = 0.0f;
            for (uint32_t c = rot_dim + tid; c < hd; c += 256u) {
                float kv = s_ku[c];
                ln2 += kv * kv;
            }
            /* scar_dev_coop256_reduce_sum_f32 executes __syncthreads() before returning, synchronizing s_mut_mask zeroing for free! */
            ku_nope_n2 = scar_dev_coop256_reduce_sum_f32(ln2, warp, lane);
        }
        for (uint32_t m = (uint32_t)warp; m < bc; m += 8u) {
            double lk = 0.0;
            float l_ndot = 0.0f, l_mn2 = 0.0f;
            if (is_bfp16 != 0) {
                const uint16_t* km16 = ((const uint16_t*)bk_h) + (size_t)m * (size_t)hd;
                int ke_m = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]);
                for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                    float km_c = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)km16[c], ke_m);
                    float ku_c = s_ku[c];
                    lk += (double)ku_c * (double)km_c;
                    if (nope_en && c >= rot_dim) {
                        l_ndot += ku_c * km_c;
                        l_mn2  += km_c * km_c;
                    }
                }
            } else {
                const float* km = ((const float*)bk_h) + (size_t)m * (size_t)hd;
                for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                    float km_c = km[c];
                    float ku_c = s_ku[c];
                    lk += (double)ku_c * (double)km_c;
                    if (nope_en && c >= rot_dim) {
                        l_ndot += ku_c * km_c;
                        l_mn2  += km_c * km_c;
                    }
                }
            }
            lk = scar_warp_reduce_sum_f64(lk);
            if (nope_en) {
                l_ndot = scar_warp_reduce_sum(l_ndot);
                l_mn2  = scar_warp_reduce_sum(l_mn2);
            }
            if (lane == 0) {
                s_dk[m] = lk;
                if (nope_en && scar_core_qw4_biorth_nope_cos_hit(l_ndot, ku_nope_n2, l_mn2) != 0) {
                    atomicOr(&s_mut_mask[m >> 5u], 1u << (m & 31u));
                }
            }
        }
        __syncthreads();
    }

    const uint32_t nb_b = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    const int      hb_b = scar_core_qw4_ring_aux_has_birth(nb_b, scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags));
    const uint32_t evict_step_b = (hb_b != 0) ? d_sc_meta[SCAR_QW4_SC_META_EVICT_STEP_IDX] : ((sp.step_idx >= rl) ? (sp.step_idx - rl) : 0u);

    /* 4. Exact algebraic g^T G_\lambda^{-1} g novelty (with SPD poison guard) & canonical 0..bc-1 dedup/eviction */
    if (tid == 0u) {
        uint32_t dup_slot = 0xFFFFFFFFu;
        double best_cos = (double)SCAR_SCACHE_COS_INIT_F32;
        double proj_sq  = 0.0;
        uint32_t gv_adm = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF];
        float lam_adm   = (bc > 0u) ? scar_core_qw4_biorth_ridge_f32(bc, hd) : 1.0f;
        int ginv_ok     = (gv_adm != 0u && bc > 0u) ? 1 : 0;
        if (ginv_ok) {
            double p_acc = 0.0;
            for (uint32_t i = 0u; i < bc && ginv_ok; ++i) {
                const float* gr = ginv_h + (size_t)i * (size_t)b_sub;
                double row_acc = 0.0;
                for (uint32_t j = 0u; j < bc; ++j) {
                    float gij = gr[j];
                    int elem_ok = (i == j)
                        ? scar_core_biorth_woodbury_diag_ok_f32(gij, lam_adm)
                        : scar_core_biorth_woodbury_offdiag_ok_f32(gij, lam_adm);
                    if (!elem_ok) { ginv_ok = 0; break; }
                    row_acc += (double)gij * s_dk[j];
                }
                p_acc += s_dk[i] * row_acc;
            }
            if (ginv_ok && scar_isfinite_f64(p_acc) &&
                scar_core_biorth_proj_sq_ok_f32((float)p_acc)) {
                proj_sq = p_acc;
            } else {
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] = 0u;
                ginv_ok = 0;
            }
        }
        float g2_max = 0.0f;
        for (uint32_t m = 0u; m < bc; ++m) {
            double dk = s_dk[m];
            if (!ginv_ok) {
                float g2_m = scar_qw4_biorth_fallback_g2_f64(dk);
                if (g2_m > g2_max) g2_max = g2_m;
            }
            if (dk >= (double)SCAR_QW4_BIORTH_DEDUP_COS_F32 && dk > best_cos) {
                float cv = (is_bfp16 != 0)
                    ? scar_core_vec_cos_2e_f32_f16(vr_src, ((const uint16_t*)bv_h) + (size_t)m * (size_t)hd, hd)
                    : scar_core_vec_cos_2e_f32(vr_src, ((const float*)bv_h) + (size_t)m * (size_t)hd, hd);
                if (cv >= SCAR_QW4_BIORTH_DEDUP_VCOS_F32) {
                    best_cos = dk;
                    dup_slot = m;
                }
            }
        }
        if (!ginv_ok && bc > 0u) proj_sq = (double)g2_max;
        float r_perp_sq = scar_isfinite_f64(proj_sq)
            ? (1.0f - scar_core_clamp_unit_f32((float)proj_sq))
            : 0.0f;

        float surp     = scar_dev_sanitize(surp_stash[hkv]);
        float s_attn   = scar_dev_sanitize(s_attn_stash[hkv]);
        float s_base   = scar_core_qw4_biorth_base_sal_f32(s_attn, surp);
        float prev_ema = scar_dev_sanitize(__uint_as_float(d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF]));
        if (prev_ema < 0.0f) prev_ema = 0.0f;
        float s_eff = scar_core_qw4_biorth_sal_ema_f32(s_base, prev_ema);
        d_sc_meta[meta0 + SCAR_QW4_SC_META_KV_SEMA_OFF] = __float_as_uint(s_eff);

        uint32_t slot = 0u, new_cnt = bc, dw = 0u, drain_slot = 0xFFFFFFFFu, ev_birth = 0u;
        float ev_score = 0.0f;
        if (dup_slot != 0xFFFFFFFFu) {
            if (s_eff > bsal_h[dup_slot]) { slot = dup_slot; dw = 1u; }
        } else {
            float cand_score = scar_core_biorth_cand_score_f32(r_perp_sq, s_eff);
            if (r_perp_sq > 0.0f && cand_score >= sp.surp_thresh) {
                /* Wave 2J-1b / 2M-2: Precision-guarded Top-1 NoPE temporal override (0.975f, 0.50x, 0 extra SMEM!) */
                uint32_t best_sup_slot = 0xFFFFFFFFu;
                float    best_sup_cos  = 0.0f;
                if (nope_en && bc > 0u) {
                    for (uint32_t w = 0u; w < SCAR_QW4_BIORTH_BUCKET_MASK_WORDS; ++w) {
                        uint32_t wm = s_mut_mask[w];
                        while (wm != 0u) {
                            uint32_t bbit = (uint32_t)__ffs((int)wm) - 1u;
                            wm &= (wm - 1u);
                            uint32_t m = (w << 5u) + bbit;
                            if (m < bc && scar_core_qw4_biorth_supersede_eligible_f32(evict_step_b, bb_h[m], s_eff, bsal_h[m]) != 0) {
                                float cv = (is_bfp16 != 0)
                                    ? scar_core_vec_cos_2e_f32_f16(vr_src, ((const uint16_t*)bv_h) + (size_t)m * (size_t)hd, hd)
                                    : scar_core_vec_cos_2e_f32(vr_src, ((const float*)bv_h) + (size_t)m * (size_t)hd, hd);
                                if (cv < SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32) {
                                    float ndot = 0.0f, mn2 = 0.0f;
                                    if (is_bfp16 != 0) {
                                        const uint16_t* km16 = ((const uint16_t*)bk_h) + (size_t)m * (size_t)hd;
                                        int ke_m = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]);
                                        for (uint32_t c = rot_dim; c < hd; ++c) {
                                            float km_c = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)km16[c], ke_m);
                                            ndot += s_ku[c] * km_c;
                                            mn2  += km_c * km_c;
                                        }
                                    } else {
                                        const float* km = ((const float*)bk_h) + (size_t)m * (size_t)hd;
                                        for (uint32_t c = rot_dim; c < hd; ++c) {
                                            float km_c = km[c];
                                            ndot += s_ku[c] * km_c;
                                            mn2  += km_c * km_c;
                                        }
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
                    slot = bc; new_cnt = bc + 1u; dw = 1u;
                } else {
                    uint32_t worst = 0u;
                    float worst_score = SCAR_FLT_MAX_F32;
                    uint32_t cur_step = sp.step_idx;
                    for (uint32_t m = 0u; m < bc; ++m) {
                        float age_f = scar_core_qw4_biorth_age_factor_f32(cur_step, bb_h[m], sp.sal_decay);
                        float bsm = (m == best_sup_slot)
                            ? scar_core_qw4_biorth_supersede_sal_f32(bsal_h[m]) : bsal_h[m];
                        float sc_m  = scar_core_biorth_slot_score_f32(uloo_h[m], bsm, age_f);
                        if (sc_m < worst_score) { worst_score = sc_m; worst = m; }
                    }
                    if (cand_score > worst_score) {
                        slot = worst; dw = 1u;
                        drain_slot = (worst == best_sup_slot) ? 0xFFFFFFFFu : worst;
                        ev_birth   = bb_h[worst];
                        ev_score   = worst_score;
                    }
                }
                if (dw != 0u && best_sup_slot < bc && best_sup_slot != slot) {
                    bsal_h[best_sup_slot] = scar_core_qw4_biorth_supersede_sal_f32(bsal_h[best_sup_slot]);
                }
            }
        }
        s_plan[0] = slot;
        s_plan[1] = new_cnt;
        s_plan[2] = dw;
        s_plan[3] = drain_slot;
        s_plan[4] = ev_birth;
        s_plan[5] = __float_as_uint(ev_score);
        s_plan[6] = __float_as_uint(s_eff);
        s_plan[7] = 1u; /* dedicated wb_ok health flag */
        /* Broadcast d_drain_meta[hkv] via dedicated s_plan[8] BEFORE barrier to prevent global WAR race! */
        s_plan[8] = (drain_slot != 0xFFFFFFFFu && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DRAIN) != 0u)
            ? d_drain_meta[hkv] : SCAR_QW4_RRR_DRAIN_RING_CAP;
    }
    __syncthreads();

    if (s_plan[2] == 0u) return;

    uint32_t slot       = s_plan[0];
    uint32_t new_cnt    = s_plan[1];
    uint32_t drain_slot = s_plan[3];
    float    s_eff      = __uint_as_float(s_plan[6]);

    /* 5. WAR-safe Zero-Sync drain of displaced pole (inverse-SO(2) unrotated -> phase-0 for .uscar v2!) BEFORE overwriting bk_h/bv_h */
    if (drain_slot != 0xFFFFFFFFu && (sp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DRAIN) != 0u) {
        uint32_t d_cnt = s_plan[8];
        if (d_cnt < SCAR_QW4_RRR_DRAIN_RING_CAP) {
            uint32_t rec_f = scar_core_qw4_rrr_drain_rec_floats(hd);
            float* dst_rec = d_drain_buf
                + ((size_t)hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)d_cnt) * (size_t)rec_f;
            if (is_bfp16 != 0) {
                uint32_t pk_d = bke_h[drain_slot];
                int ke_d = scar_core_qw4_ring_fp16_unpack_k_exp(pk_d);
                int ve_d = scar_core_qw4_ring_fp16_unpack_v_exp(pk_d);
                const uint16_t* ev_k16 = ((const uint16_t*)bk_h) + (size_t)drain_slot * (size_t)hd;
                const uint16_t* ev_v16 = ((const uint16_t*)bv_h) + (size_t)drain_slot * (size_t)hd;
                for (uint32_t c = tid; c < hd; c += 256u) {
                    dst_rec[c]      = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)ev_k16[c], ke_d);
                    dst_rec[hd + c] = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)ev_v16[c], ve_d);
                }
            } else {
                const float* ev_k = ((const float*)bk_h) + (size_t)drain_slot * (size_t)hd;
                const float* ev_v = ((const float*)bv_h) + (size_t)drain_slot * (size_t)hd;
                for (uint32_t c = tid; c < hd; c += 256u) {
                    dst_rec[c]      = ev_k[c];
                    dst_rec[hd + c] = ev_v[c];
                }
            }
            if (rot_dim >= 2u) {
                __syncthreads();
                qw4_cu_so2_rotate_head<256u, false>(dst_rec, rot_dim, s_plan[4], 1, sp.so2_base_freq, tid);
            }
            if (tid == 0u) {
                dst_rec[2u * hd + 0u] = (float)s_plan[4];
                dst_rec[2u * hd + 1u] = __uint_as_float(s_plan[5]);
                d_drain_meta[hkv]     = d_cnt + 1u;
            }
        }
        __syncthreads(); /* Mandatory WAR barrier before overwriting bk_h/bv_h! */
    }

    /* 6. Write new/replaced unit key, packed knorm, value, salience, birth */
    if (is_bfp16 != 0) {
        uint32_t l_av = 0u;
        for (uint32_t c = tid; c < hd; c += 256u) {
            uint32_t uv = __float_as_uint(scar_dev_sanitize(vr_src[c])) & 0x7FFFFFFFu;
            if (uv > l_av) l_av = uv;
        }
        uint32_t av = scar_dev_coop256_reduce_max_u32(l_av, warp, lane);
        int ve_cand = scar_core_qw4_ring_fp16_exp_from_amax_u32(av);
        uint16_t* bkd = ((uint16_t*)bk_h) + (size_t)slot * (size_t)hd;
        uint16_t* bvd = ((uint16_t*)bv_h) + (size_t)slot * (size_t)hd;
        for (uint32_t c = tid; c < hd; c += 256u) {
            bkd[c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(s_ku[c], ke_cand);
            bvd[c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(vr_src[c], ve_cand);
        }
        if (tid == 0u) bke_h[slot] = scar_core_qw4_ring_fp16_pack_exp_u32(ke_cand, ve_cand);
    } else {
        for (uint32_t c = tid; c < hd; c += 256u) {
            ((float*)bk_h)[(size_t)slot * (size_t)hd + (size_t)c] = s_ku[c];
            ((float*)bv_h)[(size_t)slot * (size_t)hd + (size_t)c] = vr_src[c];
        }
    }
    if (tid == 0u) {
        bkn_h[slot]  = knorm_pk;
        bsal_h[slot] = s_eff;
        bb_h[slot]   = evict_step_b;
        ba_h[slot]   = 0u;
        d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_BCNT_OFF] = new_cnt;
    }
    __syncthreads();

    /* 7. Incremental Hardware-FP64 Schur-Woodbury G^{-1} (or Cholesky Refresh; zero dual poles!) */
    float lam_new = scar_core_qw4_biorth_ridge_f32(new_cnt, hd);

    if (new_cnt == 1u) {
        double g00 = kn2 + (double)lam_new;
        float inv00 = (float)(1.0 / g00);
        if (tid == 0u) {
            ginv_h[0] = inv00;
            uloo_h[0] = scar_core_loo_uniqueness_f32(inv00);
            d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = 1u;
            d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = 0u;
        }
        return;
    }

    uint32_t ginv_valid  = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF];
    uint32_t ginv_writes = d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF];
    float lam_old = scar_core_qw4_biorth_ridge_f32(bc, hd);

    int can_woodbury = (ginv_valid != 0u &&
                        ginv_writes < SCAR_QW4_BIORTH_WOODBURY_REFRESH_PERIOD &&
                        lam_old == lam_new &&
                        bc >= 1u) ? 1 : 0;

    if (can_woodbury) {
        int wb_ok = 1;
        if (new_cnt == bc + 1u) {
            /* Schur complement border append of slot == bc */
            for (uint32_t i = tid; i < bc; i += 256u) {
                double acc = 0.0;
                const float* gr = ginv_h + (size_t)i * (size_t)b_sub;
                for (uint32_t j = 0u; j < bc; ++j) {
                    float gj = gr[j];
                    if (!scar_core_isfinite_f32(gj)) atomicAnd(&s_plan[7], 0u);
                    acc += (double)gj * s_dk[j];
                }
                if (!scar_isfinite_f64(acc)) atomicAnd(&s_plan[7], 0u);
                s_w[i] = acc;
            }
            __syncthreads();
            double q_dot_l = 0.0;
            for (uint32_t i = tid; i < bc; i += 256u) q_dot_l += s_dk[i] * s_w[i];
            double q_dot = scar_dev_coop256_reduce_sum_f64(q_dot_l, warp, lane);
            double s_schur = (kn2 + (double)lam_new) - q_dot;
            uint32_t pre_ok = s_plan[7];
            __syncthreads(); /* WAR barrier: all warps read s_plan[7] before any warp mutates it! */
            if (pre_ok == 0u || !scar_isfinite_f64(s_schur) ||
                !scar_core_biorth_woodbury_alpha_ok_f32((float)s_schur, lam_new, (float)kn2 + lam_new)) {
                wb_ok = 0;
            } else {
                double inv_s = 1.0 / s_schur;
                if (!scar_isfinite_f64(inv_s) || !scar_core_isfinite_f32((float)inv_s) ||
                    !scar_core_biorth_woodbury_diag_ok_f32((float)inv_s, lam_new)) {
                    wb_ok = 0;
                } else {
                    for (uint32_t i = tid; i < bc; i += 256u) {
                        double val = -inv_s * s_w[i];
                        if (!scar_core_isfinite_f32((float)val) ||
                            !scar_core_biorth_woodbury_offdiag_ok_f32((float)val, lam_new)) {
                            atomicAnd(&s_plan[7], 0u);
                        }
                        s_r[i] = val;
                    }
                    __syncthreads();
                    /* Validate health before mutating ginv_h */
                    for (size_t idx = (size_t)tid; idx < (size_t)bc * (size_t)bc; idx += 256u) {
                        uint32_t i = (uint32_t)(idx / (size_t)bc);
                        uint32_t j = (uint32_t)(idx - (size_t)i * (size_t)bc);
                        double nv = (double)ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] + inv_s * s_w[i] * s_w[j];
                        if (!scar_isfinite_f64(nv) || !scar_core_isfinite_f32((float)nv)) {
                            atomicAnd(&s_plan[7], 0u);
                        } else if (i == j) {
                            if (!scar_core_biorth_woodbury_diag_ok_f32((float)nv, lam_new)) atomicAnd(&s_plan[7], 0u);
                        } else {
                            if (!scar_core_biorth_woodbury_offdiag_ok_f32((float)nv, lam_new)) atomicAnd(&s_plan[7], 0u);
                        }
                    }
                    __syncthreads();
                    if (s_plan[7] == 0u) {
                        wb_ok = 0;
                    } else {
                        for (size_t idx = (size_t)tid; idx < (size_t)bc * (size_t)bc; idx += 256u) {
                            uint32_t i = (uint32_t)(idx / (size_t)bc);
                            uint32_t j = (uint32_t)(idx - (size_t)i * (size_t)bc);
                            double nv = (double)ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] + inv_s * s_w[i] * s_w[j];
                            ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] = (float)nv;
                        }
                        for (uint32_t i = tid; i < bc; i += 256u) {
                            float rv = (float)s_r[i];
                            ginv_h[(size_t)i * (size_t)b_sub + (size_t)bc] = rv;
                            ginv_h[(size_t)bc * (size_t)b_sub + (size_t)i] = rv;
                        }
                        if (tid == 0u) ginv_h[(size_t)bc * (size_t)b_sub + (size_t)bc] = (float)inv_s;
                        __syncthreads();
                    }
                }
            }
        } else {
            /* In-place rank-2 symmetric replacement of row/col `slot` via 2 sequential rank-1 Sherman-Morrison steps */
            float g_ss_f32 = ginv_h[(size_t)slot * (size_t)b_sub + (size_t)slot];
            double g_ss = (double)g_ss_f32;
            if (!scar_isfinite_f64(g_ss) || !scar_core_biorth_woodbury_diag_ok_f32(g_ss_f32, lam_new)) {
                wb_ok = 0;
            } else {
                for (uint32_t i = tid; i < bc; i += 256u) {
                    double gi = (double)ginv_h[(size_t)i * (size_t)b_sub + (size_t)slot];
                    if (!scar_isfinite_f64(gi)) atomicAnd(&s_plan[7], 0u);
                    s_w[i] = gi;
                }
                __syncthreads();
                double inv_gss = 1.0 / g_ss;
                for (uint32_t i = tid; i < bc; i += 256u) {
                    if (i == slot) { s_r[i] = 0.0; continue; }
                    double acc = 0.0;
                    const float* gr = ginv_h + (size_t)i * (size_t)b_sub;
                    double wi = s_w[i];
                    for (uint32_t j = 0u; j < bc; ++j) {
                        if (j == slot) continue;
                        double g_sub = (double)gr[j] - (wi * s_w[j]) * inv_gss;
                        acc += g_sub * s_dk[j];
                    }
                    if (!scar_isfinite_f64(acc)) atomicAnd(&s_plan[7], 0u);
                    s_r[i] = acc;
                }
                __syncthreads();
                double q_dot_l = 0.0;
                for (uint32_t i = tid; i < bc; i += 256u) {
                    if (i != slot) q_dot_l += s_dk[i] * s_r[i];
                }
                double q_dot = scar_dev_coop256_reduce_sum_f64(q_dot_l, warp, lane);
                double s_schur = (kn2 + (double)lam_new) - q_dot;
                uint32_t pre_ok = s_plan[7];
                __syncthreads(); /* WAR barrier: all warps read s_plan[7] before any warp mutates it! */
                if (pre_ok == 0u || !scar_isfinite_f64(s_schur) ||
                    !scar_core_biorth_woodbury_alpha_ok_f32((float)s_schur, lam_new, (float)kn2 + lam_new)) {
                    wb_ok = 0;
                } else {
                    double inv_s = 1.0 / s_schur;
                    if (!scar_isfinite_f64(inv_s) || !scar_core_isfinite_f32((float)inv_s)) {
                        wb_ok = 0;
                    } else {
                        for (size_t idx = (size_t)tid; idx < (size_t)bc * (size_t)bc; idx += 256u) {
                            uint32_t i = (uint32_t)(idx / (size_t)bc);
                            uint32_t j = (uint32_t)(idx - (size_t)i * (size_t)bc);
                            double nv = 0.0;
                            if (i == slot && j == slot) nv = inv_s;
                            else if (i == slot)         nv = -inv_s * s_r[j];
                            else if (j == slot)         nv = -inv_s * s_r[i];
                            else nv = ((double)ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] - (s_w[i] * s_w[j]) * inv_gss)
                                    + inv_s * s_r[i] * s_r[j];
                            if (!scar_isfinite_f64(nv) || !scar_core_isfinite_f32((float)nv)) {
                                atomicAnd(&s_plan[7], 0u);
                            } else if (i == j) {
                                if (!scar_core_biorth_woodbury_diag_ok_f32((float)nv, lam_new)) atomicAnd(&s_plan[7], 0u);
                            } else {
                                if (!scar_core_biorth_woodbury_offdiag_ok_f32((float)nv, lam_new)) atomicAnd(&s_plan[7], 0u);
                            }
                        }
                        __syncthreads();
                        if (s_plan[7] == 0u) {
                            wb_ok = 0;
                        } else {
                            for (size_t idx = (size_t)tid; idx < (size_t)bc * (size_t)bc; idx += 256u) {
                                uint32_t i = (uint32_t)(idx / (size_t)bc);
                                uint32_t j = (uint32_t)(idx - (size_t)i * (size_t)bc);
                                double nv = 0.0;
                                if (i == slot && j == slot) nv = inv_s;
                                else if (i == slot)         nv = -inv_s * s_r[j];
                                else if (j == slot)         nv = -inv_s * s_r[i];
                                else nv = ((double)ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] - (s_w[i] * s_w[j]) * inv_gss)
                                        + inv_s * s_r[i] * s_r[j];
                                ginv_h[(size_t)i * (size_t)b_sub + (size_t)j] = (float)nv;
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }

        if (wb_ok) {
            for (uint32_t m = tid; m < new_cnt; m += 256u) {
                uloo_h[m] = scar_core_loo_uniqueness_f32(ginv_h[(size_t)m * (size_t)b_sub + (size_t)m]);
            }
            if (tid == 0u) {
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = 1u;
                d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = ginv_writes + 1u;
            }
            return;
        }
    }

    uint32_t out_gv = 0u, out_gw = 0u;
    qw4_cu_biorth_cholesky_rebuild_256(
        bk_h, is_bfp16, bke_h, uloo_h, ginv_h, L_h, new_cnt, b_sub, hd, lam_new, &out_gv, &out_gw, tid);
    if (tid == 0u) {
        d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_VALID_OFF]  = out_gv;
        d_sc_meta[meta_h + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = out_gw;
    }
}

SCAR_DEV uint32_t qw4_cu_map_ring_slot(
    uint32_t idx,
    uint32_t nb,
    const uint32_t (&s_boff)[SCAR_QW4_MAX_RING_BANKS],
    const uint32_t (&s_brval)[SCAR_QW4_MAX_RING_BANKS]
) {
    if (nb <= 1u) return idx;
    uint32_t rem = idx;
    for (uint32_t b = 0u; b < nb; ++b) {
        uint32_t rv = s_brval[b];
        if (rem < rv) return s_boff[b] + rem;
        rem -= rv;
    }
    return idx;
}

SCAR_DEV uint32_t qw4_cu_map_biorth_slot_pref(
    uint32_t m_lin,
    uint32_t bcnt,
    uint32_t kb,
    uint32_t b_sub,
    const uint32_t (&s_bpref)[SCAR_QW4_MAX_BIORTH_BUCKETS + 1u]
) {
    uint32_t bk = 0u, m_loc = 0u;
    scar_core_qw4_map_biorth_slot_pref(
        m_lin, kb, b_sub, scar_core_qw4_biorth_all_full(bcnt, kb, b_sub),
        s_bpref, &bk, &m_loc);
    return bk * b_sub + m_loc;
}

/* Single-source warp ring-slot 2^E score helper (Law-6 pure .shared s_qtmp; shared by Stage 1 & Stage 2) */
SCAR_DEV float qw4_cu_ring_slot_score_warp(
    const float* s_qtmp,
    const void* ring_k,
    const uint32_t* ring_attn_q15,
    uint32_t gs,
    uint32_t hkv,
    uint32_t hd,
    uint32_t kv_dim,
    size_t kv_hoff,
    uint32_t rl,
    int is_fp16,
    uint32_t kvexp_off,
    float isd_m,
    int isd_e,
    int lane
) {
    float lm = 0.0f;
    int   le = 0;
    int   k_exp = 0;
    if (is_fp16) {
        const uint16_t* kptr16 = ((const uint16_t*)ring_k) + (size_t)gs * (size_t)kv_dim + kv_hoff;
        k_exp = scar_core_qw4_ring_fp16_unpack_k_exp(
            ring_attn_q15[(size_t)kvexp_off + (size_t)hkv * (size_t)rl + (size_t)gs]);
        for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
            qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]),
                               __float_as_uint(qw4_cu_f16_to_f32_finite(kptr16[c])), &lm, &le);
        }
    } else {
        const float* kptr = ((const float*)ring_k) + (size_t)gs * (size_t)kv_dim + kv_hoff;
        for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
            qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]), __float_as_uint(scar_dev_sanitize(kptr[c])), &lm, &le);
        }
    }
    int l_key = (lm != 0.0f) ? le : SCAR_QW4_EMPTY_EXP_SENTINEL;
    int max_ep = scar_warp_reduce_max_i32(l_key);
    float ls = (lm != 0.0f && max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm, le - max_ep) : 0.0f;
    float dot_s = scar_warp_reduce_sum(ls);
    if (lane == 0) {
        int de = 0;
        float dm = (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dot_s != 0.0f)
            ? qw4_cu_frexp_ieee_bits(__float_as_uint(scar_dev_sanitize(dot_s)), &de) : 0.0f;
        return (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dm != 0.0f)
            ? qw4_cu_ldexp_2e_safe(dm * isd_m, max_ep + k_exp + de + isd_e) : 0.0f;
    }
    return 0.0f;
}

/* Kernel 15: Joint Competitive Tsallis-1.5 SCache Recall [Active ScarRingBanks | Sinks | Biorth] +
 * ~4.73 KiB static SMEM (<= 48 KiB at N_joint=10248, Law-6 pure .shared/.global) + O(log2 kb) prefix-sum Biorth map + W_fast. */
__global__ void k_qw4_scache_mh_recall(
    ScarGpuQw4ScacheParams sp,
    const float* q_raw,
    const float* w_fast,
    const void* ring_k,
    const void* ring_v,
    const void* biorth_k,
    const uint32_t* biorth_knorm,
    const void* biorth_v,
    const uint32_t* d_sc_meta,
    float* y_sc,
    const float* sink_k,
    const float* sink_v,
    uint32_t* ring_attn_q15,
    uint32_t* biorth_attn_q15,
    const float* hier_balls,
    uint32_t* d_hit_buf,
    float* d_sc_recall_scores,
    uint16_t* d_sc_recall_nz
) {
    uint32_t hq = blockIdx.x;
    uint32_t n_q = qw4_cu_max_u32(sp.n_q_heads, 1u);
    if (hq >= n_q) return;

    uint32_t tid      = threadIdx.x;
    int      warp     = (int)(tid >> 5);
    int      lane     = (int)(tid & 31u);
    uint32_t kv_dim   = sp.kv_in_dim;
    uint32_t hd       = qw4_cu_min_u32(qw4_cu_max_u32(sp.head_dim, 1u), SCAR_QW4_MAX_HEAD_DIM);
    uint32_t n_kv     = qw4_cu_max_u32(sp.n_kv_heads, 1u);
    uint32_t gqa_rep  = qw4_cu_max_u32(n_q / n_kv, 1u);
    uint32_t sub_d    = qw4_cu_max_u32(sp.sub_d, 1u);
    uint32_t blk_per_h = qw4_cu_max_u32(hd / sub_d, 1u);
    uint32_t rl       = qw4_cu_min_u32(qw4_cu_max_u32(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    uint32_t bmax     = qw4_cu_min_u32(qw4_cu_max_u32(sp.biorth_slots, 1u), SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    uint32_t sink_len = qw4_cu_min_u32(sp.sink_len, qw4_cu_min_u32(SCAR_QW4_MAX_SINK_LEN, rl));
    uint32_t nb       = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint32_t kb       = qw4_cu_min_u32(qw4_cu_max_u32(scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg), 1u), SCAR_QW4_MAX_BIORTH_BUCKETS);
    uint32_t b_sub    = qw4_cu_min_u32(qw4_cu_max_u32(bmax / kb, 1u), SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS);
    uint32_t rmask    = scar_core_qw4_bank_cfg_read_mask(sp.bank_cfg);
    int      is_fp16  = (int)scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags);
    int      is_bfp16 = (int)scar_core_qw4_bank_ctrl_biorth_fp16(sp.bank_ctrl_flags);
    int      has_tag  = (int)scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags);
    int      is_el    = (int)scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags);
    int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    uint32_t birth_off = scar_core_qw4_ring_aux_birth_off(n_kv, rl);
    uint32_t kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, has_birth, has_tag);
    uint32_t sink_cnt = qw4_cu_min_u32(d_sc_meta[2], sink_len);
    uint32_t evicted  = d_sc_meta[4];
    uint32_t rot_dim  = scar_core_so2_eff_dim(sp.so2_phase_dim, hd);
    uint32_t q15_unit = scar_core_qw4_q15_unit_u32(gqa_rep);

    size_t    joint_stride = (size_t)rl + (size_t)sink_len + (size_t)bmax;
    float*    g_rscores    = d_sc_recall_scores + (size_t)hq * joint_stride;
    uint16_t* g_nz_idx     = d_sc_recall_nz     + (size_t)hq * joint_stride;

    __shared__ float    s_qtmp[SCAR_QW4_MAX_HEAD_DIM];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_boff[SCAR_QW4_MAX_RING_BANKS];
    __shared__ uint32_t s_brval[SCAR_QW4_MAX_RING_BANKS];
    __shared__ uint32_t s_bpref[SCAR_QW4_MAX_BIORTH_BUCKETS + 1u];
    __shared__ uint8_t  s_blk_elig[SCAR_QW4_HIER_MAX_BLOCKS];
    __shared__ uint8_t  s_blk_pruned[SCAR_QW4_HIER_MAX_BLOCKS];
    __shared__ uint32_t s_hier_meta[2];

    uint32_t hkv      = hq / gqa_rep;
    uint32_t rval_now = 0u;
    if (nb <= 1u) {
        rval_now = qw4_cu_min_u32(d_sc_meta[1], rl);
        if (tid == 0u) {
            s_boff[0]  = 0u;
            s_brval[0] = rval_now;
        }
    } else if (tid < nb) {
        uint32_t bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, tid);
        uint32_t bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, tid);
        uint32_t cap_b   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF];
        s_boff[tid]  = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
        s_brval[tid] = ((rmask & (1u << tid)) != 0u)
            ? qw4_cu_min_u32(d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF], cap_b)
            : 0u;
    }
    for (uint32_t k = tid; k < kb; k += 256u) {
        uint32_t mh_k = scar_core_qw4_sc_meta_kv_off(hkv, k, kb);
        s_bpref[k + 1u] = qw4_cu_min_u32(d_sc_meta[mh_k + SCAR_QW4_SC_META_KV_BCNT_OFF], b_sub);
    }
    __syncthreads();
    if (tid == 0u) {
        s_bpref[0] = 0u;
        for (uint32_t bk_i = 0u; bk_i < kb; ++bk_i) {
            s_bpref[bk_i + 1u] += s_bpref[bk_i];
        }
    }
    __syncthreads();
    if (nb >= 2u) {
        for (uint32_t b = 0u; b < nb; ++b) rval_now += s_brval[b];
        rval_now = qw4_cu_min_u32(rval_now, rl);
    }

    uint32_t bcnt  = qw4_cu_min_u32(s_bpref[kb], bmax);
    uint32_t n_tot = qw4_cu_min_u32(rval_now + sink_cnt + bcnt, SCAR_QW4_MAX_JOINT_SLOTS);

    const float* qh = q_raw + (size_t)hq * (size_t)hd;
    float*       yh = y_sc  + (size_t)hq * (size_t)hd;
    if (n_tot == 0u) {
        for (uint32_t c = tid; c < hd; c += 256u) yh[c] = 0.0f;
        return;
    }

    size_t kv_hoff = (size_t)hkv * (size_t)hd;
    size_t b_vbase = (size_t)hkv * (size_t)bmax * (size_t)hd;

    for (uint32_t c = tid; c < hd; c += 256u) {
        s_qtmp[c] = scar_dev_sanitize(qh[c]);
    }
    __syncthreads();
    if (rot_dim >= 2u) {
        qw4_cu_so2_rotate_head<256u, true>(s_qtmp, rot_dim, sp.step_idx, 0, sp.so2_base_freq, tid);
        __syncthreads();
    }

    uint32_t n_hblk = (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE && hier_balls != nullptr && n_tot > 1u)
        ? scar_core_qw4_hier_num_blocks(rl) : 0u;
    uint32_t h_stride = scar_core_qw4_hier_ball_stride(hd);
    uint32_t n_elig_blks = 0u;
    if (n_hblk > 0u) {
        if (tid == 0u) {
            uint32_t ne = 0u, top_e = 0u;
            for (uint32_t blk = 0u; blk < SCAR_QW4_HIER_MAX_BLOCKS; ++blk) {
                s_blk_elig[blk]   = 0u;
                s_blk_pruned[blk] = 0u;
            }
            const float* h_balls = hier_balls + (size_t)hkv * (size_t)n_hblk * (size_t)h_stride;
            for (uint32_t blk = 0u; blk < n_hblk; ++blk) {
                if (h_balls[(size_t)blk * (size_t)h_stride + SCAR_QW4_HIER_BALL_VALID_OFF] != 1.0f) continue;
                uint32_t s_lo = blk << SCAR_QW4_HIER_BLOCK_SHIFT;
                uint32_t s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
                int inside = 0;
                for (uint32_t b = 0u; b < nb; ++b) {
                    if (s_lo >= s_boff[b] && s_hi <= s_boff[b] + s_brval[b]) {
                        inside = 1;
                        break;
                    }
                }
                if (inside) {
                    s_blk_elig[blk] = 1u;
                    top_e = blk;
                    ne++;
                }
            }
            if (ne > 0u && ne * SCAR_QW4_HIER_BLOCK_SIZE == rval_now && sink_cnt == 0u && bcnt == 0u) {
                s_blk_elig[top_e] = 0u;
                ne--;
            }
            s_hier_meta[0] = ne;
            s_hier_meta[1] = 0u;
        }
        __syncthreads();
        n_elig_blks = s_hier_meta[0];
    }

    float ring_beta = (scar_core_isfinite_f32(sp.ring_beta) && sp.ring_beta > 0.0f)
        ? sp.ring_beta : SCAR_QW4_SCACHE_RING_BETA_F32;
    int isd_e = 0;
    float isd_m = qw4_cu_frexp_ieee_bits(__float_as_uint(ring_beta * rsqrtf((float)hd)), &isd_e);
    const uint32_t* bkn_h = biorth_knorm + (size_t)hkv * (size_t)bmax;
    const uint32_t* bke_h = (is_bfp16 != 0)
        ? (biorth_knorm + (size_t)scar_core_qw4_biorth_bkvexp_off(n_kv, bmax) + (size_t)hkv * (size_t)bmax)
        : nullptr;

    for (uint32_t idx = (uint32_t)warp; idx < n_tot; idx += 8u) {
        if (idx < rval_now) {
            uint32_t gs = qw4_cu_map_ring_slot(idx, nb, s_boff, s_brval);
            uint32_t blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
            if (n_elig_blks > 0u && blk < n_hblk && s_blk_elig[blk] != 0u) {
                if (lane == 0) g_rscores[idx] = -SCAR_FLT_MAX_F32;
                continue;
            }
            float sc_v = qw4_cu_ring_slot_score_warp(
                s_qtmp, ring_k, ring_attn_q15, gs, hkv, hd, kv_dim, kv_hoff, rl, is_fp16, kvexp_off, isd_m, isd_e, lane);
            if (lane == 0) g_rscores[idx] = sc_v;
        } else {
            float km = 1.0f;
            int   ke = 0;
            float lm = 0.0f;
            int   le = 0;
            if (idx < rval_now + sink_cnt) {
                const float* kptr = sink_k + (size_t)(idx - rval_now) * (size_t)kv_dim + kv_hoff;
                for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                    qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]), __float_as_uint(scar_dev_sanitize(kptr[c])), &lm, &le);
                }
            } else {
                uint32_t m_phys = qw4_cu_map_biorth_slot_pref(idx - rval_now - sink_cnt, bcnt, kb, b_sub, s_bpref);
                scar_core_knorm_unpack_f32(bkn_h[m_phys], &km, &ke);
                if (km > 0.0f) {
                    if (is_bfp16 != 0) {
                        ke += scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m_phys]);
                        const uint16_t* kptr16 = ((const uint16_t*)biorth_k) + b_vbase + (size_t)m_phys * (size_t)hd;
                        for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                            qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]),
                                               __float_as_uint(qw4_cu_f16_to_f32_finite(kptr16[c])), &lm, &le);
                        }
                    } else {
                        const float* kptr = ((const float*)biorth_k) + b_vbase + (size_t)m_phys * (size_t)hd;
                        for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                            qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]), __float_as_uint(scar_dev_sanitize(kptr[c])), &lm, &le);
                        }
                    }
                }
            }
            int l_key = (lm != 0.0f) ? le : SCAR_QW4_EMPTY_EXP_SENTINEL;
            int max_ep = scar_warp_reduce_max_i32(l_key);
            float ls = (lm != 0.0f && max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm, le - max_ep) : 0.0f;
            float dot_s = scar_warp_reduce_sum(ls);
            if (lane == 0) {
                int de = 0;
                float dm = (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dot_s != 0.0f && km > 0.0f)
                    ? qw4_cu_frexp_ieee_bits(__float_as_uint(scar_dev_sanitize(dot_s)), &de) : 0.0f;
                g_rscores[idx] = (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dm != 0.0f)
                    ? qw4_cu_ldexp_2e_safe((dm * isd_m) * km, max_ep + de + isd_e + ke) : 0.0f;
            }
        }
    }
    __syncthreads();

    /* In-place Tsallis-1.5 with single Law-6 #pragma unroll 1 2-pass Stage-1/Stage-2 pruning loop */
    if (n_tot == 1u) {
        if (tid == 0u) g_rscores[0] = 1.0f;
        __syncthreads();
    } else {
        float  zmax      = -SCAR_FLT_MAX_F32;
        double tau_star  = 0.0, p_sum_tot = 0.0, inv_tie = 0.0;
        bool   use_tie   = false;
        int    n_passes  = (n_elig_blks > 0u) ? 2 : 1;
        #pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass) {
            float lmax = -SCAR_FLT_MAX_F32;
            for (uint32_t j = tid; j < n_tot; j += 256u) {
                float v = g_rscores[j];
                if (v > lmax) lmax = v;
            }
            zmax = scar_dev_coop256_reduce_max_f32(lmax, warp, lane);
            int skip_bisect_s1 = (pass == 0 && n_elig_blks > 0u &&
                                  !(scar_core_isfinite_f32(zmax) && zmax > -SCAR_CS_SAT_CEIL_F32)) ? 1 : 0;
            if (!skip_bisect_s1) {
                scar_dev_coop_tsallis15_bisect_fn_f64<256>(
                    n_tot, (int)tid, warp, lane,
                    [&](uint32_t idx) -> double { return (double)g_rscores[idx] - (double)zmax; },
                    &tau_star, &p_sum_tot, nullptr, &use_tie, &inv_tie);
            }
            if (pass == 0 && n_elig_blks > 0u) {
                uint32_t n_pruned = 0u;
                if (!skip_bisect_s1) {
                    float tau_sub = scar_clamp_f64_to_f32((double)zmax + tau_star);
                    uint32_t l_qr_u = 0u, l_qn_u = 0u;
                    for (uint32_t c = tid; c < hd; c += 256u) {
                        uint32_t qu = __float_as_uint(s_qtmp[c]) & 0x7FFFFFFFu;
                        if (c < rot_dim) { if (qu > l_qr_u) l_qr_u = qu; }
                        else             { if (qu > l_qn_u) l_qn_u = qu; }
                    }
                    uint32_t qr_u = scar_dev_coop256_reduce_max_u32(l_qr_u, warp, lane);
                    uint32_t qn_u = scar_dev_coop256_reduce_max_u32(l_qn_u, warp, lane);
                    float q_rot_n = 0.0f, q_nope_n = 0.0f;
                    if (qr_u > 0u) {
                        int er = 0; (void)qw4_cu_frexp_ieee_bits(qr_u, &er);
                        float s2 = 0.0f;
                        for (uint32_t c = tid; c < rot_dim; c += 256u) {
                            float v = qw4_cu_ldexp_2e_safe(s_qtmp[c], -er);
                            s2 += v * v;
                        }
                        float tot = scar_dev_coop256_reduce_sum_f32(s2, warp, lane);
                        q_rot_n = (tot > 0.0f && er < 126) ? qw4_cu_ldexp_2e_safe(sqrtf(tot), er) : ((tot > 0.0f) ? 1.0e38f : 0.0f);
                    }
                    if (qn_u > 0u) {
                        int en = 0; (void)qw4_cu_frexp_ieee_bits(qn_u, &en);
                        float s2 = 0.0f;
                        for (uint32_t c = rot_dim + tid; c < hd; c += 256u) {
                            float v = qw4_cu_ldexp_2e_safe(s_qtmp[c], -en);
                            s2 += v * v;
                        }
                        float tot = scar_dev_coop256_reduce_sum_f32(s2, warp, lane);
                        q_nope_n = (tot > 0.0f && en < 126) ? qw4_cu_ldexp_2e_safe(sqrtf(tot), en) : ((tot > 0.0f) ? 1.0e38f : 0.0f);
                    }
                    if (scar_core_isfinite_f32(tau_sub) && q_rot_n < SCAR_CS_SAT_CEIL_F32 && q_nope_n < SCAR_CS_SAT_CEIL_F32) {
                        float rscale_f = ring_beta * rsqrtf((float)hd);
                        const float* h_balls = hier_balls + (size_t)hkv * (size_t)n_hblk * (size_t)h_stride;
                        for (uint32_t blk = (uint32_t)warp; blk < n_hblk; blk += 8u) {
                            if (s_blk_elig[blk] == 0u) continue;
                            const float* ball = h_balls + (size_t)blk * (size_t)h_stride;
                            const float* cb   = ball + SCAR_QW4_HIER_BALL_META_FLOATS;
                            float lm = 0.0f; int le = 0;
                            for (uint32_t c = (uint32_t)lane; c < hd; c += 32u) {
                                qw4_cu_fma_2e_bits(__float_as_uint(s_qtmp[c]), __float_as_uint(cb[c]), &lm, &le);
                            }
                            int l_key = (lm != 0.0f) ? le : SCAR_QW4_EMPTY_EXP_SENTINEL;
                            int max_ep = scar_warp_reduce_max_i32(l_key);
                            float ls = (lm != 0.0f && max_ep > SCAR_QW4_EMPTY_EXP_FLOOR) ? qw4_cu_ldexp_2e_safe(lm, le - max_ep) : 0.0f;
                            float dot_s = scar_warp_reduce_sum(ls);
                            if (lane == 0) {
                                float dot_f = 0.0f;
                                if (max_ep > SCAR_QW4_EMPTY_EXP_FLOOR && dot_s != 0.0f) {
                                    dot_f = (max_ep > 120) ? 1.0e38f : qw4_cu_ldexp_2e_safe(scar_dev_sanitize(dot_s), max_ep);
                                }
                                float ub = scar_core_cs_ball_upper_bound_f32(
                                    dot_f, q_nope_n, ball[SCAR_QW4_HIER_BALL_R_NOPE_OFF],
                                    q_rot_n, ball[SCAR_QW4_HIER_BALL_R_ROT_OFF],
                                    ball[SCAR_QW4_HIER_BALL_CNORM_OFF], rscale_f);
                                if (scar_core_tsallis15_can_prune_f32(ub, tau_sub) != 0) s_blk_pruned[blk] = 1u;
                            }
                        }
                        __syncthreads();
                        if (tid == 0u) {
                            uint32_t np = 0u;
                            for (uint32_t blk = 0u; blk < n_hblk; ++blk) np += (uint32_t)s_blk_pruned[blk];
                            s_hier_meta[1] = np;
                            if (np > 0u && d_hit_buf != nullptr) {
                                atomicAdd(&d_hit_buf[SCAR_QW4_HIT_BUF_PRUNED_OFF], np);
                            }
                        }
                        __syncthreads();
                        n_pruned = s_hier_meta[1];
                    }
                }
                if (n_pruned == n_elig_blks) {
                    break; /* All eligible blocks pruned: Pass-0 (zmax, tau_star, p_sum_tot) is 0.0-ULP exact! */
                }
                for (uint32_t idx = (uint32_t)warp; idx < rval_now; idx += 8u) {
                    uint32_t gs = qw4_cu_map_ring_slot(idx, nb, s_boff, s_brval);
                    uint32_t blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
                    if (blk >= n_hblk || s_blk_elig[blk] == 0u || s_blk_pruned[blk] != 0u) continue;
                    float sc_v = qw4_cu_ring_slot_score_warp(
                        s_qtmp, ring_k, ring_attn_q15, gs, hkv, hd, kv_dim, kv_hoff, rl, is_fp16, kvexp_off, isd_m, isd_e, lane);
                    if (lane == 0) g_rscores[idx] = sc_v;
                }
                __syncthreads();
            }
        }
        if (use_tie) {
            for (uint32_t j = tid; j < n_tot; j += 256u) {
                double zi = (double)g_rscores[j] - (double)zmax;
                g_rscores[j] = (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) ? (float)inv_tie : 0.0f;
            }
        } else {
            double inv_p = 1.0 / p_sum_tot;
            for (uint32_t j = tid; j < n_tot; j += 256u) {
                double u = 0.5 * (((double)g_rscores[j] - (double)zmax) - tau_star);
                g_rscores[j] = (u > 0.0) ? (float)((u * u) * inv_p) : 0.0f;
            }
        }
        __syncthreads();
    }

    /* Contiguous-window 256T parallel ascending compaction of sparse Tsallis-1.5 support + sink-excluded dispersion (Law-3/6 uniform!) */
    float l_pns   = 0.0f;
    float l_pns32 = 0.0f;
    uint32_t tg_off = 0u;
    #pragma unroll 1
    for (uint32_t base = 0u; base < n_tot; base += 256u) {
        uint32_t idx = base + tid;
        float pr = (idx < n_tot) ? g_rscores[idx] : 0.0f;
        if (idx < n_tot && pr > 0.0f && (idx < rval_now || idx >= rval_now + sink_cnt)) {
            l_pns   += pr;
            l_pns32 += pr * sqrtf(pr);
        }
        int active = (idx < n_tot && pr > 0.0f) ? 1 : 0;
        uint32_t mask = __ballot_sync(SCAR_FULL_WARP_MASK, active);
        uint32_t w_ex = (uint32_t)__popc(mask & ((1u << (uint32_t)lane) - 1u));
        if (lane == 0) s_warp_off[warp] = (uint32_t)__popc(mask);
        __syncthreads();
        uint32_t w_base = 0u;
        for (int w = 0; w < warp; ++w) w_base += s_warp_off[w];
        uint32_t win_tot = w_base;
        for (int w = warp; w < 8; ++w) win_tot += s_warp_off[w];
        if (active) {
            g_nz_idx[tg_off + w_base + w_ex] = (uint16_t)idx;
        }
        tg_off += win_tot;
        __syncthreads();
    }
    float p_ns    = scar_dev_coop256_reduce_sum_f32(l_pns,   warp, lane);
    float p_ns_32 = scar_dev_coop256_reduce_sum_f32(l_pns32, warp, lane);
    uint32_t nz_cnt = tg_off;

    uint32_t rpos_next = d_sc_meta[0];
    if (rpos_next >= rl) rpos_next = rpos_next % rl;
    uint32_t cur_slot = (rpos_next == 0u) ? (rl - 1u) : (rpos_next - 1u);
    for (uint32_t k = tid; k < nz_cnt; k += 256u) {
        uint32_t j = (uint32_t)g_nz_idx[k];
        uint32_t qv = scar_core_qw4_prob_to_q15_u32(g_rscores[j], q15_unit);
        if (qv > 0u) {
            if (j < rval_now) {
                uint32_t gs = qw4_cu_map_ring_slot(j, nb, s_boff, s_brval);
                uint32_t ring_age = (has_birth != 0)
                    ? scar_core_qw4_ring_birth_age_u32(sp.step_idx, ring_attn_q15[(size_t)birth_off + (size_t)gs])
                    : scar_core_qw4_ring_age_u32(cur_slot, gs, rl);
                uint32_t q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, ring_age);
                if (q_scaled > 0u) {
                    qw4_cu_atomic_sat_add_q15(&ring_attn_q15[(size_t)hkv * (size_t)rl + (size_t)gs], q_scaled);
                }
            } else if (j >= rval_now + sink_cnt) {
                uint32_t m_phys = qw4_cu_map_biorth_slot_pref(j - (rval_now + sink_cnt), bcnt, kb, b_sub, s_bpref);
                qw4_cu_atomic_sat_add_q15(&biorth_attn_q15[(size_t)hkv * (size_t)bmax + (size_t)m_phys], qv);
            }
        }
    }

    for (uint32_t c = tid; c < hd; c += 256u) {
        float ym = 0.0f;
        int   ye = 0;
        for (uint32_t k = 0u; k < nz_cnt; ++k) {
            uint32_t j = (uint32_t)g_nz_idx[k];
            float pr = g_rscores[j];
            float vv;
            int   v_exp = 0;
            if (j < rval_now) {
                uint32_t gs = qw4_cu_map_ring_slot(j, nb, s_boff, s_brval);
                if (is_fp16) {
                    vv = qw4_cu_f16_to_f32_finite(
                        ((const uint16_t*)ring_v)[(size_t)gs * (size_t)kv_dim + kv_hoff + (size_t)c]);
                    v_exp = scar_core_qw4_ring_fp16_unpack_v_exp(
                        ring_attn_q15[(size_t)kvexp_off + (size_t)hkv * (size_t)rl + (size_t)gs]);
                } else {
                    vv = ((const float*)ring_v)[(size_t)gs * (size_t)kv_dim + kv_hoff + (size_t)c];
                }
            } else if (j < rval_now + sink_cnt) {
                vv = sink_v[(size_t)(j - rval_now) * (size_t)kv_dim + kv_hoff + (size_t)c];
            } else {
                uint32_t m_phys = qw4_cu_map_biorth_slot_pref(j - rval_now - sink_cnt, bcnt, kb, b_sub, s_bpref);
                if (is_bfp16 != 0) {
                    vv = qw4_cu_f16_to_f32_finite(
                        ((const uint16_t*)biorth_v)[b_vbase + (size_t)m_phys * (size_t)hd + (size_t)c]);
                    v_exp = scar_core_qw4_ring_fp16_unpack_v_exp(bke_h[m_phys]);
                } else {
                    vv = ((const float*)biorth_v)[b_vbase + (size_t)m_phys * (size_t)hd + (size_t)c];
                }
            }
            scar_core_fma_2e_bits_exp(__float_as_uint(pr), __float_as_uint(vv), v_exp, &ym, &ye);
        }
        yh[c] = (ym != 0.0f) ? qw4_cu_ldexp_2e_safe(ym, ye) : 0.0f;
    }
    __syncthreads();

    if (evicted != 0u) {
        float g_wf = scar_core_qw4_wfast_disp_gate_f32(p_ns, p_ns_32);
        if (g_wf > 0.0f) {
            uint32_t one_u = __float_as_uint(1.0f);
            int wf_e = 0;
            float wf_m = qw4_cu_frexp_ieee_bits(__float_as_uint(g_wf), &wf_e);
            for (uint32_t c = tid; c < hd; c += 256u) s_qtmp[c] = scar_dev_sanitize(qh[c]);
            __syncthreads();
            #pragma unroll 1
            for (uint32_t bi = 0u; bi < blk_per_h; ++bi) {
                (void)qw4_cu_unit_row_2e<256u, false, true>(s_qtmp + (size_t)bi * (size_t)sub_d, sub_d, tid);
            }
            for (uint32_t c = tid; c < hd; c += 256u) {
                uint32_t bi = c / sub_d;
                uint32_t i  = c - bi * sub_d;
                uint32_t b  = hkv * blk_per_h + bi;
                size_t w_off = (size_t)b * (size_t)sub_d * (size_t)sub_d + (size_t)i * (size_t)sub_d;
                uint32_t q_off = bi * sub_d;
                float dm = 0.0f;
                int   de = 0;
                for (uint32_t j = 0u; j < sub_d; ++j) {
                    qw4_cu_fma_2e_bits(__float_as_uint(scar_dev_sanitize(w_fast[w_off + (size_t)j])),
                                       __float_as_uint(s_qtmp[q_off + j]), &dm, &de);
                }
                float ym = 0.0f;
                int   ye = 0;
                qw4_cu_fma_2e_bits(one_u, __float_as_uint(yh[c]), &ym, &ye);
                if (dm != 0.0f) qw4_cu_add_scaled_2e_f32(ym, ye, dm * wf_m, de + wf_e, &ym, &ye);
                yh[c] = (ym != 0.0f) ? qw4_cu_ldexp_2e_safe(ym, ye) : 0.0f;
            }
        }
    }
}

SCAR_DEV void qw4_cu_zero_ring_slots(
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t slot_start,
    uint32_t slot_count,
    uint32_t kv_dim,
    uint32_t rl,
    uint32_t n_aux_rows,
    int is_fp16,
    uint32_t tid
) {
    size_t kv_base  = (size_t)slot_start * (size_t)kv_dim;
    size_t kv_count = (size_t)slot_count * (size_t)kv_dim;
    if (is_fp16) {
        uint16_t* rk16 = (uint16_t*)ring_k;
        uint16_t* rv16 = (uint16_t*)ring_v;
        for (size_t i = (size_t)tid; i < kv_count; i += 256u) {
            rk16[kv_base + i] = 0u;
            rv16[kv_base + i] = 0u;
        }
    } else {
        float* rk32 = (float*)ring_k;
        float* rv32 = (float*)ring_v;
        for (size_t i = (size_t)tid; i < kv_count; i += 256u) {
            rk32[kv_base + i] = 0.0f;
            rv32[kv_base + i] = 0.0f;
        }
    }
    for (uint32_t r = 0u; r < n_aux_rows; ++r) {
        size_t ra_base = (size_t)r * (size_t)rl + (size_t)slot_start;
        for (uint32_t j = tid; j < slot_count; j += 256u) {
            ring_attn_q15[ra_base + (size_t)j] = 0u;
        }
    }
}

SCAR_DEV void qw4_cu_hier_invalidate_bank_dev(
    float* hier_balls,
    uint32_t n_kv,
    uint32_t rl,
    uint32_t hd,
    uint32_t b_off,
    uint32_t b_cap,
    uint32_t tid
) {
    uint32_t n_hblk = scar_core_qw4_hier_num_blocks(rl);
    if (hier_balls == nullptr || n_kv == 0u || n_hblk == 0u || hd == 0u || b_cap == 0u) return;
    uint32_t h_stride = scar_core_qw4_hier_ball_stride(hd);
    uint32_t blk_lo = b_off >> SCAR_QW4_HIER_BLOCK_SHIFT;
    uint32_t blk_hi = (b_off + b_cap - 1u) >> SCAR_QW4_HIER_BLOCK_SHIFT;
    if (blk_hi >= n_hblk) blk_hi = n_hblk - 1u;
    if (blk_lo > blk_hi) return;
    uint32_t n_span = blk_hi - blk_lo + 1u;
    uint32_t total  = n_kv * n_span;
    for (uint32_t i = tid; i < total; i += 256u) {
        uint32_t hkv = i / n_span;
        uint32_t blk = blk_lo + (i - hkv * n_span);
        hier_balls[((size_t)hkv * (size_t)n_hblk + (size_t)blk) * (size_t)h_stride + SCAR_QW4_HIER_BALL_VALID_OFF] = 0.0f;
    }
}

/* Kernel 15b: Wave 2D-0/2D-2 O(1) ScarRingBank Selective Clear (0 B SMEM, Grid=(1,1,1), 256 threads). */
__global__ void k_qw4_scache_bank_clear(
    ScarGpuQw4ScacheParams sp,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* d_sc_meta,
    float* hier_balls
) {
    uint32_t bank_mask = scar_core_qw4_bank_ctrl_clear_mask(sp.bank_ctrl_flags);
    if (bank_mask == 0u) return;
    int      is_fp16   = (int)scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags);
    int      has_tag   = (int)scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags);
    int      is_el     = (int)scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags);
    uint32_t tid       = threadIdx.x;
    uint32_t kv_dim    = sp.kv_in_dim;
    uint32_t hd        = qw4_cu_max_u32(sp.head_dim, 1u);
    uint32_t n_kv      = qw4_cu_max_u32(sp.n_kv_heads, 1u);
    uint32_t rl        = qw4_cu_min_u32(qw4_cu_max_u32(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    uint32_t nb        = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint32_t kb        = scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg);
    int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);

    uint32_t n_aux_rows = scar_core_qw4_ring_aux_rows(n_kv, has_birth, has_tag, is_fp16);
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((bank_mask & (1u << b)) == 0u) continue;
        uint32_t b_off = 0u, b_cap = rl;
        if (nb >= 2u) {
            uint32_t bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, b);
            b_off = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
            b_cap = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF];
        }
        qw4_cu_zero_ring_slots(ring_k, ring_v, ring_attn_q15, b_off, b_cap, kv_dim, rl, n_aux_rows, is_fp16, tid);
        if (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE) {
            qw4_cu_hier_invalidate_bank_dev(hier_balls, n_kv, rl, hd, b_off, b_cap, tid);
        }
        if (tid == 0u) {
            if (nb >= 2u) {
                uint32_t bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, b);
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF]  = 0u;
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF]  = 0u;
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF]    = 0u;
                d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_FLAGS_OFF] = 0u;
            }
            if (b == 0u) {
                d_sc_meta[0] = 0u;
                d_sc_meta[1] = 0u;
            }
        }
    }
}

/* Kernel 15c: Wave 2D-2 Zero-Sync O(1)-Scratch 3-Reversal Hole-Free Tag Supersede Compaction
 * (Grid=(1,1,1), 256 threads, 4 B pure .shared s_kept, Law-3 & Law-6 clean). */
__global__ void k_qw4_scache_bank_compact_tag(
    ScarGpuQw4ScacheParams sp,
    void* ring_k,
    void* ring_v,
    uint32_t* ring_attn_q15,
    uint32_t* d_sc_meta,
    float* hier_balls
) {
    uint32_t nb         = scar_core_qw4_bank_cfg_num_banks(sp.bank_cfg);
    uint32_t kb         = scar_core_qw4_bank_cfg_biorth_buckets(sp.bank_cfg);
    uint32_t wb         = scar_core_qw4_bank_cfg_write_bank(sp.bank_cfg);
    int      is_fp16    = (int)scar_core_qw4_bank_ctrl_ring_fp16(sp.bank_ctrl_flags);
    int      has_tag    = (int)scar_core_qw4_bank_ctrl_has_tag(sp.bank_ctrl_flags);
    int      is_el      = (int)scar_core_qw4_bank_ctrl_elastic(sp.bank_ctrl_flags);
    int      has_birth  = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    uint32_t target_tag = sp.write_tag;
    if (nb < 2u || wb >= nb || !has_tag || target_tag == 0u) return;

    uint32_t tid    = threadIdx.x;
    uint32_t kv_dim = sp.kv_in_dim;
    uint32_t hd     = qw4_cu_max_u32(sp.head_dim, 1u);
    uint32_t n_kv   = qw4_cu_max_u32(sp.n_kv_heads, 1u);
    uint32_t rl     = qw4_cu_min_u32(qw4_cu_max_u32(sp.ring_len, 1u), SCAR_QW4_MAX_RING_LEN);
    uint32_t bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, kb, nb, wb);
    uint32_t bst_off = scar_core_qw4_sc_meta_bank_state_off(n_kv, kb, wb);
    uint32_t b_off   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_OFFSET_OFF];
    uint32_t b_cap   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_CAP_OFF];
    uint32_t b_pol   = d_sc_meta[bsp_off + SCAR_QW4_SC_META_BSPEC_POL_OFF];
    uint32_t rpos    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF];
    uint32_t rval    = d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
    if ((b_pol & SCAR_QW4_BANK_SUPERSEDE) == 0u || b_cap == 0u || rval == 0u) return;
    if (rpos >= b_cap) rpos %= b_cap;
    if (rval > b_cap)  rval = b_cap;

    uint32_t tag_off    = scar_core_qw4_ring_aux_tag_off(n_kv, rl, has_birth);
    uint32_t n_aux_rows = scar_core_qw4_ring_aux_rows(n_kv, has_birth, has_tag, is_fp16);

    __shared__ uint32_t s_kept;
    if (tid == 0u) {
        uint32_t kcnt = 0u;
        for (uint32_t j = 0u; j < rval; ++j) {
            if (ring_attn_q15[(size_t)tag_off + (size_t)(b_off + j)] != target_tag) kcnt++;
        }
        s_kept = kcnt;
    }
    __syncthreads();
    uint32_t kept = s_kept;
    if (kept == rval) return;

    if (kept == 0u) {
        qw4_cu_zero_ring_slots(ring_k, ring_v, ring_attn_q15, b_off, b_cap, kv_dim, rl, n_aux_rows, is_fp16, tid);
        if (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE) {
            qw4_cu_hier_invalidate_bank_dev(hier_balls, n_kv, rl, hd, b_off, b_cap, tid);
        }
        if (tid == 0u) {
            d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF]  = 0u;
            d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF]  = 0u;
            d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF]    = 0u;
            d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_FLAGS_OFF] = 0u;
        }
        return;
    }

    /* Phase 1: Zero-scratch 3-reversal linearization when wrapped (rval == b_cap && rpos > 0) */
    if (rval == b_cap && rpos > 0u) {
        const uint32_t rev_lo[3] = { 0u,        rpos,       0u        };
        const uint32_t rev_hi[3] = { rpos - 1u, b_cap - 1u, b_cap - 1u };
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 3u; ++pass) {
            uint32_t lo = rev_lo[pass];
            uint32_t hi = rev_hi[pass];
            uint32_t span = (hi > lo) ? ((hi - lo + 1u) >> 1) : 0u;
            for (uint32_t p = 0u; p < span; ++p) {
                uint32_t sa = b_off + lo + p;
                uint32_t sb = b_off + hi - p;
                size_t ba = (size_t)sa * (size_t)kv_dim;
                size_t bb = (size_t)sb * (size_t)kv_dim;
                if (is_fp16) {
                    uint16_t* rk16 = (uint16_t*)ring_k;
                    uint16_t* rv16 = (uint16_t*)ring_v;
                    for (uint32_t c = tid; c < kv_dim; c += 256u) {
                        uint16_t tk = rk16[ba + (size_t)c];
                        rk16[ba + (size_t)c] = rk16[bb + (size_t)c];
                        rk16[bb + (size_t)c] = tk;
                        uint16_t tv = rv16[ba + (size_t)c];
                        rv16[ba + (size_t)c] = rv16[bb + (size_t)c];
                        rv16[bb + (size_t)c] = tv;
                    }
                } else {
                    float* rk32 = (float*)ring_k;
                    float* rv32 = (float*)ring_v;
                    for (uint32_t c = tid; c < kv_dim; c += 256u) {
                        float tk = rk32[ba + (size_t)c];
                        rk32[ba + (size_t)c] = rk32[bb + (size_t)c];
                        rk32[bb + (size_t)c] = tk;
                        float tv = rv32[ba + (size_t)c];
                        rv32[ba + (size_t)c] = rv32[bb + (size_t)c];
                        rv32[bb + (size_t)c] = tv;
                    }
                }
                for (uint32_t r = tid; r < n_aux_rows; r += 256u) {
                    size_t ra = (size_t)r * (size_t)rl;
                    uint32_t ta = ring_attn_q15[ra + (size_t)sa];
                    ring_attn_q15[ra + (size_t)sa] = ring_attn_q15[ra + (size_t)sb];
                    ring_attn_q15[ra + (size_t)sb] = ta;
                }
            }
            __syncthreads();
        }
    }

    /* Phase 2: Forward hole-free compaction s = 0 .. rval-1 (unconditional CTA barrier per iteration
     * prevents both intra-Phase-2 and Phase-2->Phase-3 WAR hazards and guarantees Law-3 uniformity). */
    uint32_t dst = 0u;
    #pragma unroll 1
    for (uint32_t s = 0u; s < rval; ++s) {
        uint32_t gs      = b_off + s;
        uint32_t cur_tag = ring_attn_q15[(size_t)tag_off + (size_t)gs];
        if (cur_tag != target_tag) {
            if (dst != s) {
                uint32_t gd = b_off + dst;
                size_t bd = (size_t)gd * (size_t)kv_dim;
                size_t bs = (size_t)gs * (size_t)kv_dim;
                if (is_fp16) {
                    uint16_t* rk16 = (uint16_t*)ring_k;
                    uint16_t* rv16 = (uint16_t*)ring_v;
                    for (uint32_t c = tid; c < kv_dim; c += 256u) {
                        rk16[bd + (size_t)c] = rk16[bs + (size_t)c];
                        rv16[bd + (size_t)c] = rv16[bs + (size_t)c];
                    }
                } else {
                    float* rk32 = (float*)ring_k;
                    float* rv32 = (float*)ring_v;
                    for (uint32_t c = tid; c < kv_dim; c += 256u) {
                        rk32[bd + (size_t)c] = rk32[bs + (size_t)c];
                        rv32[bd + (size_t)c] = rv32[bs + (size_t)c];
                    }
                }
                for (uint32_t r = tid; r < n_aux_rows; r += 256u) {
                    size_t ra = (size_t)r * (size_t)rl;
                    ring_attn_q15[ra + (size_t)gd] = ring_attn_q15[ra + (size_t)gs];
                }
            }
            dst++;
        }
        __syncthreads();
    }

    /* Phase 3: Zero freed tail [kept .. rval-1] (kept < rval <= b_cap guaranteed) & invalidate Stage 2D-4 balls */
    qw4_cu_zero_ring_slots(ring_k, ring_v, ring_attn_q15, b_off + kept, rval - kept, kv_dim, rl, n_aux_rows, is_fp16, tid);
    if (sp.hier_block_sz == SCAR_QW4_HIER_BLOCK_SIZE) {
        qw4_cu_hier_invalidate_bank_dev(hier_balls, n_kv, rl, hd, b_off, b_cap, tid);
    }
    if (tid == 0u) {
        d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RPOS_OFF]  = kept;
        d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF]  = kept;
        d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_WC_OFF]    = kept;
        d_sc_meta[bst_off + SCAR_QW4_SC_META_BANK_FLAGS_OFF] = 0u;
    }
}

/* Kernel 16: Self-Contained Sovereign O(1) .uscar v2 Query on Device Mirror (256 threads, Grid=(1,1,1)). */
__global__ void k_qw4_uscar_v2_query_o1(
    ScarGpuUscarQueryParams qp,
    const float* hwp,
    const uint8_t* uscar_base,
    const float* e8_lut,
    float* out_bus,
    uint32_t* out_hits
) {
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    uint32_t Dw = qp.d_world;
    uint32_t Db = qp.d_bus;
    for (uint32_t d = tid; d < Db; d += 256u) out_bus[d] = 0.0f;
    if (qp.uscar_num_cartridges == 0u || qp.uscar_num_buckets == 0u || Dw == 0u || Db == 0u) return;

    float loc_amax = 0.0f;
    for (uint32_t c = tid; c < Dw; c += 256u) {
        float av = fabsf(scar_dev_sanitize(hwp[c]));
        if (av > loc_amax) loc_amax = av;
    }
    float hw_amax = scar_dev_coop256_reduce_amax_f32(loc_amax, warp, lane);
    if (hw_amax <= 0.0f) return;

    size_t dir_off  = (size_t)qw4_cu_ld_u64(uscar_base, SCAR_USCAR_HDR_DIR_OFFSET_BYTE);
    size_t meta_off = (size_t)qw4_cu_ld_u64(uscar_base, SCAR_USCAR_HDR_META_OFFSET_BYTE);
    const ScarGpuUScarBucketDir* bdirs = (const ScarGpuUScarBucketDir*)(uscar_base + dir_off);
    const ScarGpuUScarMeta*      metas = (const ScarGpuUScarMeta*)(uscar_base + meta_off);

    __shared__ float    s_rot[SCAR_USCAR_SROT_CAP]; /* 16 KiB */
    __shared__ float    s_alpha[256];
    __shared__ float    s_ts[16];
    __shared__ uint32_t s_tb[16];
    __shared__ uint32_t s_ctrl[4];

    if (Dw <= SCAR_USCAR_SROT_CAP) {
        if ((Dw & 63u) == 0u) {
            for (uint32_t blk = (uint32_t)warp; blk < (Dw >> 6); blk += 8u) {
                uint32_t base_c = blk << 6;
                uint32_t i0 = 2u * (uint32_t)lane;
                uint32_t i1 = i0 + 1u;
                float v0 = scar_dev_sanitize(hwp[base_c + i0]);
                float v1 = scar_dev_sanitize(hwp[base_c + i1]);
                float s0 = scar_core_rademacher0_sign(i0);
                float s1 = scar_core_rademacher0_sign(i1);
                scar_dev_warp32_fwht64_signed_prescaled_f32(v0, v1, s0, s1, lane, 0);
                s_rot[base_c + i0] = v0;
                s_rot[base_c + i1] = v1;
            }
        } else {
            for (uint32_t c = tid; c < Dw; c += 256u) s_rot[c] = scar_dev_sanitize(hwp[c]);
        }
    }
    __syncthreads();

    uint32_t top_m = qw4_cu_min_u32(qw4_cu_max_u32(qp.uscar_top_m, 1u), qw4_cu_min_u32(SCAR_USCAR_TOP_M_MAX, qp.uscar_num_buckets));
    uint32_t e8_grps = Dw >> 3;
    uint32_t my_tb0 = 0xFFFFFFFFu, my_tb1 = 0xFFFFFFFFu;
    float    my_ts0 = -SCAR_FLT_MAX_F32, my_ts1 = -SCAR_FLT_MAX_F32;

    for (uint32_t ub = (uint32_t)warp; ub < qp.uscar_num_buckets; ub += 8u) {
        const uint8_t* cent_e8 = uscar_base + (size_t)bdirs[ub].centroid_e8_off;
        float lane_dot = 0.0f;
        if (Dw <= SCAR_USCAR_SROT_CAP) {
            for (uint32_t g = (uint32_t)lane; g < e8_grps; g += 32u) {
                uint8_t cd = cent_e8[g];
                if (cd == 0u) continue;
                const float* cell = e8_lut + (size_t)cd * 8u;
                const float* rp   = s_rot + (size_t)g * 8u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) acc += rp[k] * cell[k];
                lane_dot += acc;
            }
        } else if ((Dw & 63u) == 0u) {
            uint32_t woff = (uint32_t)warp * 64u;
            for (uint32_t blk = 0u; blk < (Dw >> 6); ++blk) {
                uint32_t base_c = blk << 6;
                uint32_t i0 = 2u * (uint32_t)lane;
                uint32_t i1 = i0 + 1u;
                float v0 = scar_dev_sanitize(hwp[base_c + i0]);
                float v1 = scar_dev_sanitize(hwp[base_c + i1]);
                scar_dev_warp32_fwht64_signed_prescaled_f32(
                    v0, v1, scar_core_rademacher0_sign(i0), scar_core_rademacher0_sign(i1), lane, 0);
                s_rot[woff + i0] = v0;
                s_rot[woff + i1] = v1;
                __syncwarp();
                if (lane < 8) {
                    uint32_t g = blk * 8u + (uint32_t)lane;
                    uint8_t cd = cent_e8[g];
                    if (cd != 0u) {
                        const float* cell = e8_lut + (size_t)cd * 8u;
                        const float* rp   = s_rot + woff + (uint32_t)lane * 8u;
                        float acc = 0.0f;
                        for (uint32_t k = 0u; k < 8u; ++k) acc += rp[k] * cell[k];
                        lane_dot += acc;
                    }
                }
                __syncwarp();
            }
        } else {
            for (uint32_t g = (uint32_t)lane; g < e8_grps; g += 32u) {
                uint8_t cd = cent_e8[g];
                if (cd == 0u) continue;
                const float* cell = e8_lut + (size_t)cd * 8u;
                const float* rp   = hwp + (size_t)g * 8u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) acc += scar_dev_sanitize(rp[k]) * cell[k];
                lane_dot += acc;
            }
        }
        float dot_c = scar_warp_reduce_sum(lane_dot);
        if (lane == 0) {
            if (dot_c > my_ts0) { my_ts1 = my_ts0; my_tb1 = my_tb0; my_ts0 = dot_c; my_tb0 = ub; }
            else if (dot_c > my_ts1) { my_ts1 = dot_c; my_tb1 = ub; }
        }
    }
    if (lane == 0) {
        s_ts[2 * warp + 0] = my_ts0; s_ts[2 * warp + 1] = my_ts1;
        s_tb[2 * warp + 0] = my_tb0; s_tb[2 * warp + 1] = my_tb1;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t tb0 = 0xFFFFFFFFu, tb1 = 0xFFFFFFFFu;
        float ts0 = -SCAR_FLT_MAX_F32, ts1 = -SCAR_FLT_MAX_F32;
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            uint32_t cb = s_tb[ci];
            if (cb == 0xFFFFFFFFu) continue;
            float cs = s_ts[ci];
            if (cs > ts0 || (cs == ts0 && cb < tb0)) { ts1 = ts0; tb1 = tb0; ts0 = cs; tb0 = cb; }
            else if (cs > ts1 || (cs == ts1 && cb < tb1)) { ts1 = cs; tb1 = cb; }
        }
        s_ctrl[0] = tb0;
        s_ctrl[1] = (top_m >= 2u) ? tb1 : 0xFFFFFFFFu;
        s_ctrl[2] = 0u;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t mi = 0u; mi < top_m; ++mi) {
        uint32_t ub = s_ctrl[mi];
        if (ub == 0xFFFFFFFFu) continue;
        ScarGpuUScarBucketDir bd = bdirs[ub];
        if (bd.active_count == 0u || bd.leaf_count == 0u) continue;
        const float*    poles_blk = (const float*)(uscar_base + (size_t)bd.poles_block_off);
        const float*    dual_blk  = (const float*)(uscar_base + (size_t)bd.dual_poles_off);
        const float*    sgain_blk = (const float*)(uscar_base + (size_t)bd.self_gain_off);
        const uint32_t* slot_ids  = (const uint32_t*)(sgain_blk + (size_t)qp.uscar_max_leaf_cap);
        uint32_t l_cnt = qw4_cu_min_u32(bd.leaf_count, qp.uscar_max_leaf_cap);

        #pragma unroll 1
        for (uint32_t lf = 0u; lf < l_cnt; ++lf) {
            float sg = scar_dev_sanitize(sgain_blk[lf]);
            if (sg <= 0.0f) continue;
            uint32_t cid = slot_ids[lf];
            if (cid >= qp.uscar_num_cartridges) continue;
            ScarGpuUScarMeta cm = metas[cid];
            if ((cm.flags & USCAR_FLAG_WIPED_0X00) != 0u || cm.r_eff == 0u) continue;

            const float* pl = poles_blk + (size_t)lf * (size_t)Dw;
            double l_dp = 0.0, l_nh = 0.0, l_np = 0.0;
            for (uint32_t c = tid; c < Dw; c += 256u) {
                double hv = (double)scar_dev_sanitize(hwp[c]);
                double pv = (double)scar_dev_sanitize(pl[c]);
                l_dp += hv * pv; l_nh += hv * hv; l_np += pv * pv;
            }
            double dp_s = scar_dev_coop256_reduce_sum_f64(l_dp, warp, lane);
            double nh_s = scar_dev_coop256_reduce_sum_f64(l_nh, warp, lane);
            double np_s = scar_dev_coop256_reduce_sum_f64(l_np, warp, lane);
            float raw_cos = (nh_s > 0.0 && np_s > 0.0) ? (float)(dp_s / (sqrt(nh_s) * sqrt(np_s))) : 0.0f;
            float cap_g   = scar_core_c1_cap_resonance(raw_cos, cm.horizon_kappa);
            float gate_u  = 0.0f;
            if (cap_g > 0.0f) {
                const float* dl = dual_blk + (size_t)lf * (size_t)Dw;
                double l_du = 0.0;
                for (uint32_t c = tid; c < Dw; c += 256u) {
                    l_du += (double)scar_dev_sanitize(hwp[c]) * (double)scar_dev_sanitize(dl[c]);
                }
                double dual_coord = scar_dev_coop256_reduce_sum_f64(l_du, warp, lane);
                float clamped_dual = scar_core_biorth_clamp_dual_f32((float)(dual_coord / (double)sg));
                gate_u = cap_g * clamped_dual;
            }
            if (gate_u > 0.0f) {
                uint32_t r_eff = (uint32_t)cm.r_eff;
                const float* a_mat = (const float*)(uscar_base + (size_t)cm.a_off);
                const float* b_mat = (const float*)(uscar_base + (size_t)cm.b_off);
                #pragma unroll 1
                for (uint32_t r_base = 0u; r_base < r_eff; r_base += 256u) {
                    uint32_t r_cnt = qw4_cu_min_u32(256u, r_eff - r_base);
                    for (uint32_t rl_idx = (uint32_t)warp; rl_idx < r_cnt; rl_idx += 8u) {
                        uint32_t r = r_base + rl_idx;
                        const float* a_row = a_mat + (size_t)r * (size_t)Dw;
                        double l_adp = 0.0;
                        for (uint32_t c = (uint32_t)lane; c < Dw; c += 32u) {
                            l_adp += (double)scar_dev_sanitize(hwp[c]) * (double)scar_dev_sanitize(a_row[c]);
                        }
                        double adp = scar_warp_reduce_sum_f64(l_adp);
                        if (lane == 0) s_alpha[rl_idx] = scar_dev_sanitize(gate_u * (float)adp);
                    }
                    __syncthreads();
                    float local_nz = 0.0f;
                    for (uint32_t d = tid; d < Db; d += 256u) {
                        float inj = 0.0f;
                        for (uint32_t rl_idx = 0u; rl_idx < r_cnt; ++rl_idx) {
                            float sa = s_alpha[rl_idx];
                            if (sa != 0.0f) {
                                inj = scar_dev_sanitize(inj + scar_dev_sanitize(
                                    scar_dev_sanitize(b_mat[(size_t)d * (size_t)r_eff + (size_t)(r_base + rl_idx)]) * sa));
                            }
                        }
                        if (inj != 0.0f) {
                            local_nz = 1.0f;
                            out_bus[d] = scar_dev_sanitize(out_bus[d] + inj);
                        }
                    }
                    float any_nz = scar_dev_coop256_reduce_max_f32(local_nz, warp, lane);
                    if (tid == 0u && any_nz > 0.0f) s_ctrl[2] = 1u;
                    __syncthreads();
                }
            }
        }
    }
    if (tid == 0u && qp.count_hits != 0u && s_ctrl[2] != 0u && out_hits != nullptr) {
        atomicAdd(out_hits, 1u);
    }
}

/* Kernel 17: Layer-1 PLE/Engram Fuse (256 threads, Grid=(1,1,1)). */
__global__ void k_qw4_engram_fuse(
    ScarGpuEngramFuseParams fp,
    float* k_ple,
    const float* v_ple,
    const float* norm_key,
    const uint16_t* conv_w,
    float* conv_ring,
    float* h_state,
    const float* norm_query,
    const float* norm_conv,
    float* gv_scratch
) {
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    uint32_t D  = fp.d_model;
    uint32_t pr = fp.e_dim;
    uint32_t n_streams = (fp.hc_count > 0u && (size_t)pr == (size_t)fp.hc_count * (size_t)D) ? fp.hc_count : 1u;

    if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY) != 0u) {
        #pragma unroll 1
        for (uint32_t s = 0u; s < n_streams; ++s) {
            size_t off = (size_t)s * (size_t)D;
            qw4_cu_rms_norm_2e_dev_256(k_ple + off, norm_key + off, 1, 1, D, k_ple + off, tid);
        }
    }

    int isd_e = 0;
    float isd_m = qw4_cu_frexp_ieee_bits(__float_as_uint(rsqrtf((float)D)), &isd_e);
    int has_nq = ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY) != 0u) ? 1 : 0;
    #pragma unroll 1
    for (uint32_t s = 0u; s < n_streams; ++s) {
        size_t off = (size_t)s * (size_t)D;
        const float* hs = h_state + off;
        const float* ks = k_ple + off;
        float* gvs      = gv_scratch + off;
        if (has_nq) {
            qw4_cu_rms_norm_2e_dev_256(hs, norm_query + off, 1, 1, D, gvs, tid);
        }
        float lm = 0.0f;
        int   le = 0;
        for (uint32_t c = tid; c < D; c += 256u) {
            uint32_t qu = __float_as_uint(scar_dev_sanitize(has_nq ? gvs[c] : hs[c]));
            uint32_t ku = __float_as_uint(scar_dev_sanitize(ks[c]));
            qw4_cu_fma_2e_bits(qu, ku, &lm, &le);
        }
        int le_key = (lm != 0.0f) ? le : SCAR_QW4_EMPTY_EXP_SENTINEL;
        int max_e  = scar_dev_coop256_reduce_max_i32(le_key, warp, lane);
        float ls = (max_e > SCAR_QW4_EMPTY_EXP_FLOOR && lm != 0.0f) ? qw4_cu_ldexp_2e_safe(lm, le - max_e) : 0.0f;
        float dot_s = scar_dev_coop256_reduce_sum_f32(ls, warp, lane);
        int de = 0;
        float dm = (max_e > SCAR_QW4_EMPTY_EXP_FLOOR && dot_s != 0.0f) ? qw4_cu_frexp_ieee_bits(__float_as_uint(dot_s), &de) : 0.0f;
        float raw_g = (max_e > SCAR_QW4_EMPTY_EXP_FLOOR && dm != 0.0f)
            ? qw4_cu_ldexp_2e_safe(dm * isd_m, max_e + de + isd_e) : 0.0f;
        float gate = scar_core_c1_logistic_f32(scar_core_signed_sqrt_f32(scar_dev_sanitize(raw_g)));
        for (uint32_t c = tid; c < D; c += 256u) {
            gvs[c] = scar_dev_sanitize(gate * scar_dev_sanitize(v_ple[c]));
        }
        __syncthreads();
    }

    uint32_t ck       = fp.conv_kernel;
    uint32_t dil      = qw4_cu_max_u32(fp.conv_dilation, 1u);
    uint32_t ple_rlen = ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_CONV) != 0u && ck > 0u)
        ? scar_core_ple_conv_ring_len(ck, dil) : 0u;
    if (ple_rlen > 0u) {
        if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV) != 0u) {
            #pragma unroll 1
            for (uint32_t s = 0u; s < n_streams; ++s) {
                size_t off = (size_t)s * (size_t)D;
                qw4_cu_rms_norm_2e_dev_256(gv_scratch + off, norm_conv + off, 1, 1, D, k_ple + off, tid);
            }
        } else {
            for (uint32_t c = tid; c < pr; c += 256u) k_ple[c] = gv_scratch[c];
            __syncthreads();
        }
        uint32_t pos = fp.conv_pos % ple_rlen;
        for (uint32_t c = tid; c < pr; c += 256u) {
            conv_ring[(size_t)pos * (size_t)pr + (size_t)c] = scar_dev_sanitize(k_ple[c]);
        }
        __syncthreads();
        for (uint32_t c = tid; c < pr; c += 256u) {
            float acc_m = 0.0f;
            int   acc_e = 0;
            size_t wb = (size_t)c * (size_t)ck;
            for (uint32_t k = 0u; k < ck; ++k) {
                uint32_t lag  = (ck - 1u - k) * dil;
                uint32_t slot = (pos >= lag) ? (pos - lag) : (pos + (ple_rlen - lag));
                uint32_t wu = __float_as_uint(qw4_cu_f16_to_f32_finite(conv_w[wb + (size_t)k]));
                uint32_t xu = __float_as_uint(scar_dev_sanitize(conv_ring[(size_t)slot * (size_t)pr + (size_t)c]));
                qw4_cu_fma_2e_bits(wu, xu, &acc_m, &acc_e);
            }
            float cv = scar_core_c1_x_logistic_f32(
                scar_dev_sanitize((acc_m != 0.0f) ? qw4_cu_ldexp_2e_safe(acc_m, acc_e) : 0.0f));
            h_state[c] = scar_dev_sanitize(scar_dev_sanitize(h_state[c]) + scar_dev_sanitize(gv_scratch[c]) + cv);
        }
    } else {
        for (uint32_t c = tid; c < pr; c += 256u) {
            h_state[c] = scar_dev_sanitize(scar_dev_sanitize(h_state[c]) + scar_dev_sanitize(gv_scratch[c]));
        }
    }
}

/* Kernel 18: Unified Elementwise Kernel (Modes 0..8, 11, 13; 256 threads). */
__global__ void k_qw4_elem_op(
    ScarGpuQw4ElemParams ep,
    const float* buf_a,
    const float* buf_b,
    const float* buf_c,
    float* buf_out,
    float* buf_d,
    const uint32_t* aux_meta
) {
    uint32_t tid = threadIdx.x;
    if (ep.mode == SCAR_QW4_ELEM_MODE_RMS_2E) {
        uint32_t g  = blockIdx.x;
        uint32_t b  = blockIdx.y;
        uint32_t ng = qw4_cu_max_u32(ep.num_groups, 1u);
        uint32_t rstride = scar_core_qw4_rms_aux0_row_stride(ep.aux0);
        size_t tok_stride = (rstride != 0u) ? (size_t)rstride : ((size_t)ng * (size_t)ep.dim);
        size_t x_off = (size_t)b * tok_stride + (size_t)g * (size_t)ep.dim;
        size_t w_off = (ep.group_dim != 0u) ? ((size_t)g * (size_t)ep.dim) : 0u;
        int has_w    = scar_core_qw4_rms_aux0_has_w(ep.aux0);
        int skip_rms = scar_core_qw4_rms_aux0_skip_rms(ep.aux0);
        int apply_z  = scar_core_qw4_rms_aux0_apply_z_gate(ep.aux0);
        if (!skip_rms) {
            qw4_cu_rms_norm_2e_dev_256(buf_a + x_off, buf_b + w_off, has_w,
                                       ep.aux1 != 0u ? 1 : 0, ep.dim, buf_out + x_off, tid);
        }
        if (apply_z) {
            for (uint32_t c = tid; c < ep.dim; c += 256u) {
                float yv = skip_rms ? scar_dev_sanitize(buf_a[x_off + (size_t)c]) : buf_out[x_off + (size_t)c];
                float zv = scar_dev_sanitize(buf_c[x_off + (size_t)c]);
                buf_out[x_off + (size_t)c] = scar_dev_sanitize(yv * scar_core_c1_logistic_f32(zv));
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_C1_GATE_MUL) {
        uint32_t slot_y = blockIdx.y;
        if (ep.num_groups != 0u && slot_y >= aux_meta[0]) return;
        uint32_t inter = ep.dim;
        uint32_t i = blockIdx.x * 256u + tid;
        if (i < inter) {
            const float* gu = buf_a + (size_t)slot_y * (2u * (size_t)inter);
            float* act      = buf_out + (size_t)slot_y * (size_t)inter;
            float g = scar_dev_sanitize(gu[i]);
            float u = scar_dev_sanitize(gu[(size_t)inter + (size_t)i]);
            act[i] = scar_dev_sanitize(scar_core_c1_x_logistic_f32(g) * u);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_RES_ADD) {
        uint32_t b  = blockIdx.y;
        uint32_t D  = ep.dim;
        uint32_t hc = qw4_cu_max_u32(ep.num_groups, 1u);
        uint32_t c  = blockIdx.x * 256u + tid;
        if (c < D) {
            float add = scar_dev_sanitize(buf_a[(size_t)b * (size_t)D + (size_t)c]);
            size_t h_base = (size_t)b * (size_t)hc * (size_t)D;
            size_t i_base = (size_t)b * (size_t)hc;
            for (uint32_t s = 0u; s < hc; ++s) {
                float iw = (ep.aux0 != 0u) ? scar_dev_sanitize(buf_b[i_base + (size_t)s]) : 1.0f;
                size_t idx = h_base + (size_t)s * (size_t)D + (size_t)c;
                buf_out[idx] = scar_dev_sanitize(buf_out[idx] + iw * add);
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_MOE_ACCUM) {
        uint32_t b = blockIdx.y;
        uint32_t D = ep.dim;
        uint32_t K = qw4_cu_min_u32(ep.num_groups, SCAR_MOE_MAX_TOPK);
        uint32_t k_stride = (ep.group_dim > 0u) ? ep.group_dim : K;
        uint32_t c = blockIdx.x * 256u + tid;
        if (c < D) {
            float acc = 0.0f;
            size_t a_base = (size_t)b * (size_t)k_stride * (size_t)D;
            size_t w_base = (size_t)b * (size_t)SCAR_MOE_MAX_TOPK;
            for (uint32_t k = 0u; k < K; ++k) {
                float w = buf_b[w_base + (size_t)k];
                if (scar_core_isfinite_f32(w) && w > 0.0f && k < k_stride) {
                    acc += w * scar_dev_sanitize(buf_a[a_base + (size_t)k * (size_t)D + (size_t)c]);
                }
            }
            if (ep.aux0 != 0u) {
                float sg = ((ep.aux1 & 1u) != 0u) ? scar_dev_sanitize(buf_d[b]) : 1.0f;
                acc += sg * scar_dev_sanitize(buf_c[(size_t)b * (size_t)D + (size_t)c]);
            }
            buf_out[(size_t)b * (size_t)D + (size_t)c] = scar_dev_sanitize(acc);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_HC_COLLAPSE) {
        uint32_t b  = blockIdx.y;
        uint32_t D  = ep.dim;
        uint32_t hc = qw4_cu_max_u32(ep.num_groups, 1u);
        float inv_hc = (hc == 4u) ? SCAR_QW4_HC4_MEAN_SCALE_F32 : (1.0f / (float)hc);
        uint32_t c = blockIdx.x * 256u + tid;
        if (c < D) {
            float acc = 0.0f;
            size_t a_base = (size_t)b * (size_t)hc * (size_t)D;
            for (uint32_t s = 0u; s < hc; ++s) {
                acc += scar_dev_sanitize(buf_a[a_base + (size_t)s * (size_t)D + (size_t)c]) * inv_hc;
            }
            buf_out[(size_t)b * (size_t)D + (size_t)c] = scar_dev_sanitize(acc);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_SCACHE_FINISH) {
        uint32_t b    = blockIdx.y;
        uint32_t o_in = ep.dim;
        uint32_t D    = qw4_cu_max_u32(ep.group_dim, 1u);
        uint32_t idx  = blockIdx.x * 256u + tid;
        if (idx < o_in) {
            uint32_t c = idx % D;
            size_t o_off = (size_t)b * (size_t)o_in + (size_t)idx;
            float v = scar_dev_sanitize(buf_a[o_off]);
            if (ep.aux0 != 0u) {
                v = scar_dev_sanitize(v + SCAR_QW4_USCAR_INJ_SCALE_F32 * scar_dev_sanitize(buf_b[(size_t)b * (size_t)D + (size_t)c]));
            }
            if (ep.aux1 != 0u) {
                size_t g_off = (size_t)b * (2u * (size_t)o_in) + (size_t)o_in + (size_t)idx;
                v = scar_dev_sanitize(v * scar_core_c1_logistic_f32(scar_dev_sanitize(buf_c[g_off])));
            }
            buf_out[o_off] = v;
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_HC_CONTRACT) {
        uint32_t b  = blockIdx.y;
        uint32_t D  = ep.dim;
        uint32_t hc = ep.num_groups;
        uint32_t c  = blockIdx.x * 256u + tid;
        if (c < D) {
            if (hc == 0u) {
                buf_out[(size_t)b * (size_t)D + (size_t)c] = 0.0f;
            } else if (hc == 4u) {
                size_t h_base = (size_t)b * 4u * (size_t)D + (size_t)c;
                buf_out[(size_t)b * (size_t)D + (size_t)c] = scar_core_qw4_hc4_contract_2e_f32(
                    buf_a[h_base + 0u * (size_t)D],
                    buf_a[h_base + 1u * (size_t)D],
                    buf_a[h_base + 2u * (size_t)D],
                    buf_a[h_base + 3u * (size_t)D],
                    buf_b[h_base + 0u * (size_t)D],
                    buf_b[h_base + 1u * (size_t)D],
                    buf_b[h_base + 2u * (size_t)D],
                    buf_b[h_base + 3u * (size_t)D]);
            } else {
                float acc_m = 0.0f;
                int   acc_e = 0;
                size_t h_base = (size_t)b * (size_t)hc * (size_t)D;
                for (uint32_t s = 0u; s < hc; ++s) {
                    size_t idx = h_base + (size_t)s * (size_t)D + (size_t)c;
                    uint32_t hu = __float_as_uint(scar_dev_sanitize(buf_a[idx]));
                    uint32_t gu = __float_as_uint(scar_core_c1_logistic_f32(scar_dev_sanitize(buf_b[idx])));
                    qw4_cu_fma_2e_bits(hu, gu, &acc_m, &acc_e);
                }
                float val = 0.0f;
                if (acc_m != 0.0f) {
                    int ie = 0;
                    float im = qw4_cu_frexp_ieee_bits(__float_as_uint(1.0f / (float)hc), &ie);
                    val = qw4_cu_ldexp_2e_safe(acc_m * im, acc_e + ie);
                }
                buf_out[(size_t)b * (size_t)D + (size_t)c] = scar_dev_sanitize(val);
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE) {
        uint32_t b    = blockIdx.y;
        uint32_t o_in = ep.dim;
        uint32_t hd   = qw4_cu_max_u32(ep.group_dim, 1u);
        uint32_t idx  = blockIdx.x * 256u + tid;
        if (idx < o_in) {
            uint32_t h_i = idx / hd;
            uint32_t d_i = idx - h_i * hd;
            size_t b_off    = (size_t)b * (2u * (size_t)o_in);
            size_t src_base = b_off + (size_t)h_i * (2u * (size_t)hd) + (size_t)d_i;
            buf_out[b_off + (size_t)idx]               = scar_dev_sanitize(buf_a[src_base]);
            buf_out[b_off + (size_t)o_in + (size_t)idx] = scar_dev_sanitize(buf_a[src_base + (size_t)hd]);
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS) {
        uint32_t D      = ep.dim;
        uint32_t o_in   = ep.group_dim;
        uint32_t q_fold = (ep.aux0 > 0u) ? ep.aux0 : scar_core_qw4_uscar_q_fold(o_in, D);
        uint32_t obs_i  = ep.aux1;
        uint32_t c      = blockIdx.x * 256u + tid;
        if (c < D) {
            size_t dst_base = (size_t)obs_i * (size_t)scar_core_qw4_uscar_cap_row_floats(D);
            buf_out[dst_base + (size_t)c]            = scar_dev_sanitize(buf_a[c]);
            buf_out[dst_base + (size_t)D + (size_t)c] = scar_core_qw4_fold_mean_2e_f32(buf_b, c, D, o_in, q_fold);
            if (c == 0u) {
                buf_out[dst_base + 2u * (size_t)D] = scar_dev_sanitize(__uint_as_float(aux_meta[SCAR_QW4_SC_META_INNOV_IDX]));
            }
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_CALIB_ACCUM) {
        uint32_t idx      = blockIdx.x * 256u + tid;
        uint32_t D        = ep.dim;
        uint32_t E        = ep.num_groups;
        uint32_t x_stride = qw4_cu_max_u32(ep.group_dim, D);
        uint32_t B_sub    = ep.aux0;
        uint32_t K        = qw4_cu_min_u32(ep.aux1, (uint32_t)SCAR_MOE_MAX_TOPK);
        if (idx < D && B_sub > 0u) {
            int32_t* gu_e = reinterpret_cast<int32_t*>(buf_out + (size_t)D);
            float acc_m = buf_out[idx];
            int   acc_e = (int)gu_e[idx];
            for (uint32_t b = 0u; b < B_sub; ++b) {
                uint32_t xu = __float_as_uint(scar_dev_sanitize(buf_a[(size_t)b * (size_t)x_stride + (size_t)idx]));
                qw4_cu_fma_2e_bits(xu, xu, &acc_m, &acc_e);
            }
            buf_out[idx] = acc_m;
            gu_e[idx]    = (int32_t)acc_e;
        }
        if (idx < E && B_sub > 0u && K > 0u) {
            int32_t* exp_e = reinterpret_cast<int32_t*>(buf_d + (size_t)E);
            float acc_m = buf_d[idx];
            int   acc_e = (int)exp_e[idx];
            for (uint32_t b = 0u; b < B_sub; ++b) {
                size_t tk_base = (size_t)b * (size_t)SCAR_MOE_MAX_TOPK;
                for (uint32_t k = 0u; k < K; ++k) {
                    if (aux_meta[tk_base + (size_t)k] == idx) {
                        float w = buf_b[tk_base + (size_t)k];
                        if (scar_core_isfinite_f32(w) && w > 0.0f) {
                            qw4_cu_fma_2e_bits(__float_as_uint(w), 0x3F800000u, &acc_m, &acc_e);
                        }
                    }
                }
            }
            buf_d[idx] = acc_m;
            exp_e[idx] = (int32_t)acc_e;
        }
    } else if (ep.mode == SCAR_QW4_ELEM_MODE_RAW_ACT) {
        /* Wave U2A.2: In-place 2^E alpha-scaled SCAR_QW4_RAW_ACT_* epilogue (reuses qw4_cu_raw_f16_epilogue; Grid=(ceil(dim/256), B, 1)). */
        uint32_t b = blockIdx.y;
        uint32_t i = blockIdx.x * 256u + tid;
        if (i < ep.dim) {
            size_t idx = (size_t)b * (size_t)ep.dim + (size_t)i;
            buf_out[idx] = qw4_cu_raw_f16_epilogue(scar_dev_sanitize(buf_a[idx]), 0, ep.aux0, ep.alpha, ep.aux1);
        }
    }
}

/* Kernel 19, 20, 21: Sovereign 3-Stage Tsallis-1.5 + 0xFFFFFFFFu Vacuum + Noble-8 QMC + Anti-Loop (256 threads). */
__global__ void k_qw4_tsallis15_stage1(
    ScarGpuQw4SampleParams sp,
    const float* logits_in,
    float* logits_work,
    const uint32_t* recent_tokens,
    uint32_t* tg_any_fin,
    float* tg_zmax,
    uint32_t* d_cand_cnt,
    float* tg_top8_val,
    uint32_t* tg_top8_cnt
) {
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    if (blockIdx.x == 0u && tid == 0u) d_cand_cnt[0] = 0u;

    __shared__ uint32_t s_rec[SCAR_QW4_RECENT_RING_CAP];
    __shared__ uint32_t s_cyc[SCAR_QW4_REACTIVE_MAX_PERIOD];
    __shared__ uint32_t s_bloom[8];

    uint32_t V = sp.vocab_size;
    float al_pen = scar_dev_sanitize(sp.anti_loop_pen);
    float r_pen  = scar_dev_sanitize(sp.reactive_pen);
    uint32_t rlen  = (al_pen > 0.0f || r_pen > 0.0f) ? qw4_cu_min_u32(sp.recent_len, SCAR_QW4_RECENT_RING_CAP) : 0u;
    uint32_t cyc_p = (r_pen > 0.0f) ? qw4_cu_min_u32(scar_core_qw4_samp_cycle_period(sp.cycle_meta),
                                                     qw4_cu_min_u32(rlen, SCAR_QW4_REACTIVE_MAX_PERIOD)) : 0u;
    uint32_t rpos  = scar_core_qw4_samp_cycle_rpos(sp.cycle_meta);
    uint32_t lnext = (r_pen > 0.0f) ? sp.loop_next_tok : SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    if (tid < 8u) s_bloom[tid] = 0u;
    if (tid < rlen) s_rec[tid] = recent_tokens[tid];
    __syncthreads();
    if (tid == 0u) {
        if (al_pen > 0.0f) {
            for (uint32_t r = 0u; r < rlen; ++r) {
                uint32_t rt = s_rec[r];
                s_bloom[(rt >> 5) & 7u] |= (1u << (rt & 31u));
            }
        }
        if (cyc_p > 0u) {
            for (uint32_t k = 0u; k < cyc_p; ++k) {
                uint32_t ct = s_rec[scar_core_qw4_recent_chron_idx(rlen, rpos, k)];
                s_cyc[k] = ct;
                s_bloom[(ct >> 5) & 7u] |= (1u << (ct & 31u));
            }
        }
        if (lnext < V) {
            s_bloom[(lnext >> 5) & 7u] |= (1u << (lnext & 31u));
        }
    }
    __syncthreads();

    const float inv_t = scar_core_sanitize_inv_temp_f32(sp.inv_temp);
    uint32_t local_fin  = 0u;
    float    local_zmax = -SCAR_FLT_MAX_F32;
    float    my_top[SCAR_CAP_MARGIN_TOP_K];
    for (uint32_t j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) my_top[j] = -SCAR_FLT_MAX_F32;
    int      my_cnt    = 0;
    size_t   stride    = (size_t)gridDim.x * 256u;
    for (size_t i64 = (size_t)blockIdx.x * 256u + (size_t)tid; i64 < (size_t)V; i64 += stride) {
        uint32_t i = (uint32_t)i64;
        float lv = logits_in[i];
        if (scar_core_isfinite_f32(lv)) local_fin = 1u;
        float v_raw = scar_dev_sanitize(lv);
        /* Exp 5: Top-8 margin m_8 tracks raw pre-penalty, unscaled logits (0 repulsion distortion, 0 inv_t unscaling). */
        scar_dev_top8_insert_f32(my_top, &my_cnt, v_raw);
        float v = v_raw;
        if ((rlen > 0u || lnext < V) && ((s_bloom[(i >> 5) & 7u] & (1u << (i & 31u))) != 0u)) {
            int in_rec = 0;
            int in_cyc = 0;
            if (al_pen > 0.0f) {
                for (uint32_t r = 0u; r < rlen; ++r) {
                    if (s_rec[r] == i) { in_rec = 1; break; }
                }
            }
            if (r_pen > 0.0f) {
                if (i == lnext) {
                    in_cyc = 1;
                } else {
                    for (uint32_t k = 0u; k < cyc_p; ++k) {
                        if (s_cyc[k] == i) { in_cyc = 1; break; }
                    }
                }
            }
            float pen = scar_core_qw4_repulsion_pen_f32(in_rec, in_cyc, al_pen, r_pen);
            if (pen > 0.0f) {
                v = scar_dev_sanitize(v - pen);
            }
        }
        v = scar_dev_sanitize(v * inv_t);
        logits_work[i] = v;
        if (v > local_zmax) local_zmax = v;
    }

    uint32_t any_f = scar_dev_coop256_reduce_max_u32(local_fin, warp, lane);
    float    zmax  = scar_dev_coop256_reduce_max_f32(local_zmax, warp, lane);
    const size_t tg_start = (size_t)blockIdx.x * 256u;
    uint32_t k_out = (tg_start < (size_t)V)
        ? qw4_cu_min_u32(SCAR_CAP_MARGIN_TOP_K, (uint32_t)((size_t)V - tg_start)) : 0u;
    int cur_ptr = 0;
    #pragma unroll 1
    for (uint32_t j = 0u; j < k_out; ++j) {
        float cand     = (cur_ptr < my_cnt) ? my_top[cur_ptr] : -SCAR_FLT_MAX_F32;
        int   cand_idx = (cur_ptr < my_cnt) ? (int)tid : INT_MAX;
        float gc = -SCAR_FLT_MAX_F32;
        int   go = INT_MAX;
        scar_dev_coop256_argmax_tiebreak_f32(cand, cand_idx, (int)tid, warp, lane, &gc, &go);
        if (go == INT_MAX) { k_out = j; break; }
        if ((int)tid == go) ++cur_ptr;
        if (tid == 0u) tg_top8_val[(size_t)blockIdx.x * (size_t)SCAR_CAP_MARGIN_TOP_K + (size_t)j] = gc;
    }
    if (tid == 0u) {
        tg_any_fin[blockIdx.x]  = any_f;
        tg_zmax[blockIdx.x]     = zmax;
        tg_top8_cnt[blockIdx.x] = k_out;
    }
}

__global__ void k_qw4_tsallis15_stage2(
    ScarGpuQw4SampleParams sp,
    const float* logits_work,
    const uint32_t* tg_any_fin,
    const float* tg_zmax,
    uint32_t* d_cand_cnt,
    uint32_t* d_cand_idx,
    float* d_cand_val
) {
    uint32_t V = sp.vocab_size;
    if (V <= 1u) return;
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);

    uint32_t l_fin = 0u;
    float    l_max = -SCAR_FLT_MAX_F32;
    for (uint32_t g = tid; g < gridDim.x; g += 256u) {
        if (tg_any_fin[g] != 0u) l_fin = 1u;
        float zm = tg_zmax[g];
        if (zm > l_max) l_max = zm;
    }
    uint32_t any_fin = scar_dev_coop256_reduce_max_u32(l_fin, warp, lane);
    float    zmax    = scar_dev_coop256_reduce_max_f32(l_max, warp, lane);
    if (any_fin == 0u) return;

    size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i64 = (size_t)blockIdx.x * 256u + (size_t)tid; i64 < (size_t)V; i64 += stride) {
        float z = logits_work[i64];
        if ((z - zmax) >= -SCAR_QW4_SAMP_FILTER_MARGIN_F32) {
            if (d_cand_cnt[0] <= SCAR_QW4_SAMP_MAX_CANDS) {
                uint32_t pos = atomicAdd(&d_cand_cnt[0], 1u);
                if (pos < SCAR_QW4_SAMP_MAX_CANDS) {
                    d_cand_idx[pos] = (uint32_t)i64;
                    d_cand_val[pos] = z;
                }
            }
        }
    }
}

/* Wave 2M-3 DRY: Parallel Stage-1 per-TG Top-8 SRAM merge delegating to canonical scar_dev_coop256_extract_top8_f64
 * (100% pure .shared Law-6 safe, <= 512 values, zero single-CTA DRAM vocab scan, exact FP64 Top-8 margin m_8). */
SCAR_DEV float qw4_cu_top8_margin_tg_top8(
    const float* tg_top8_val,
    const uint32_t* tg_top8_cnt,
    uint32_t vocab_size,
    uint32_t tid,
    int warp,
    int lane
) {
    const uint32_t k_cap = qw4_cu_min_u32(SCAR_CAP_MARGIN_TOP_K, vocab_size);
    if (k_cap <= 1u) return 0.0f;
    float my_top[SCAR_CAP_MARGIN_TOP_K];
    for (uint32_t j = 0u; j < SCAR_CAP_MARGIN_TOP_K; ++j) my_top[j] = -SCAR_FLT_MAX_F32;
    int my_cnt = 0;
    const uint32_t total_slots = SCAR_QW4_SAMP_NUM_TGS * SCAR_CAP_MARGIN_TOP_K;
    for (uint32_t flat = tid; flat < total_slots; flat += 256u) {
        uint32_t g   = flat / SCAR_CAP_MARGIN_TOP_K;
        uint32_t j   = flat % SCAR_CAP_MARGIN_TOP_K;
        uint32_t cnt = qw4_cu_min_u32(tg_top8_cnt[g], SCAR_CAP_MARGIN_TOP_K);
        if (j < cnt) {
            scar_dev_top8_insert_f32(my_top, &my_cnt, scar_dev_sanitize(tg_top8_val[flat]));
        }
    }
    double top1_d = 0.0, sum_d = 0.0;
    scar_dev_coop256_extract_top8_f64(my_top, my_cnt, k_cap, (int)tid, warp, lane, &top1_d, nullptr, &sum_d);
    double m8_d = top1_d - (sum_d / (double)k_cap);
    return (m8_d > 0.0 && scar_isfinite_f64(m8_d)) ? scar_dev_clamp_f64_to_f32(m8_d) : 0.0f;
}

__global__ void k_qw4_tsallis15_stage3(
    ScarGpuQw4SampleParams sp,
    const float* logits_work,
    float* probs_work,
    const uint32_t* tg_any_fin,
    const float* tg_zmax,
    const uint32_t* d_cand_cnt,
    const uint32_t* d_cand_idx,
    const float* d_cand_val,
    uint32_t* out_meta,
    const float* tg_top8_val,
    const uint32_t* tg_top8_cnt
) {
    uint32_t tid = threadIdx.x;
    int warp = (int)(tid >> 5);
    int lane = (int)(tid & 31u);
    uint32_t V = sp.vocab_size;
    if (V == 0u) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u; out_meta[2] = 0u; out_meta[3] = 0u; out_meta[4] = 0u;
        }
        return;
    }

    __shared__ uint32_t s_cidx[SCAR_QW4_SAMP_MAX_CANDS];
    __shared__ float    s_cval[SCAR_QW4_SAMP_MAX_CANDS];
    __shared__ float    s_cprobs[SCAR_QW4_SAMP_MAX_CANDS];

    uint32_t l_fin = 0u;
    float    l_max = -SCAR_FLT_MAX_F32;
    for (uint32_t g = tid; g < SCAR_QW4_SAMP_NUM_TGS; g += 256u) {
        if (tg_any_fin[g] != 0u) l_fin = 1u;
        float zm = tg_zmax[g];
        if (zm > l_max) l_max = zm;
    }
    uint32_t any_fin = scar_dev_coop256_reduce_max_u32(l_fin, warp, lane);
    float    zmax    = scar_dev_coop256_reduce_max_f32(l_max, warp, lane);
    if (any_fin == 0u) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u; out_meta[2] = 0u; out_meta[3] = 0u; out_meta[4] = 0u;
        }
        return;
    }
    if (V == 1u) {
        if (tid == 0u) {
            int is_vac = (1.0f < sp.vacuum_kappa) ? 1 : 0;
            out_meta[0] = is_vac ? SCAR_QW4_VACUUM_TOKEN_SENTINEL : 0u;
            out_meta[1] = (uint32_t)is_vac;
            out_meta[2] = 1u;
            out_meta[3] = __float_as_uint(1.0f);
            out_meta[4] = 0u;
        }
        return;
    }

    uint32_t ccnt  = d_cand_cnt[0];
    /* Wave 2M-3 / Exp 5: Always-on exact pre-penalty raw-logit Top-8 margin m_8 via Stage-1 per-TG Top-8 SRAM merge (0 DRAM scan). */
    float cap_m8 = qw4_cu_top8_margin_tg_top8(
        tg_top8_val, tg_top8_cnt, V, tid, warp, lane);
    float cap_gain_mult = 1.0f;

    if (ccnt >= 1u && ccnt <= SCAR_QW4_SAMP_MAX_CANDS) {
        uint32_t n_pad = 1u;
        while (n_pad < ccnt) n_pad <<= 1;
        for (uint32_t i = tid; i < n_pad; i += 256u) {
            if (i < ccnt) { s_cidx[i] = d_cand_idx[i]; s_cval[i] = d_cand_val[i]; }
            else          { s_cidx[i] = 0xFFFFFFFFu;   s_cval[i] = -SCAR_FLT_MAX_F32; }
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
            #pragma unroll 1
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid; i < n_pad; i += 256u) {
                    uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        int asc = ((i & k) == 0u) ? 1 : 0;
                        uint32_t id_i = s_cidx[i], id_j = s_cidx[ixj];
                        if ((asc && id_i > id_j) || (!asc && id_i < id_j)) {
                            float vi = s_cval[i];
                            s_cidx[i] = id_j; s_cidx[ixj] = id_i;
                            s_cval[i] = s_cval[ixj]; s_cval[ixj] = vi;
                        }
                    }
                }
                __syncthreads();
            }
        }

        double zmax_eff = (double)zmax;
        if (sp.cap_gain > 0.0f) {
            cap_gain_mult = scar_core_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
            /* Wave 2J-1b: Pre-cap_gain exact 1-pass Tsallis-1.5 vacuum guard (prevents noise sharpening from masking 0xFFFFFFFFu abstention!). */
            if (cap_gain_mult != 1.0f && sp.vacuum_kappa > 0.0f && ccnt > 1u) {
                if (sp.vacuum_kappa > 1.0f) {
                    cap_gain_mult = 1.0f;
                } else {
                    float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(sp.vacuum_kappa);
                    double l_svac = 0.0;
                    for (uint32_t i = tid; i < ccnt; i += 256u) {
                        l_svac += (double)scar_core_tsallis15_vac_term_f32(s_cval[i], zmax, sqrt_k);
                    }
                    double s_vac = scar_dev_coop256_reduce_sum_f64(l_svac, warp, lane);
                    if (scar_core_tsallis15_vac_allows_cap_gain_f32((float)s_vac) == 0) cap_gain_mult = 1.0f;
                }
            }
            if (cap_gain_mult != 1.0f) {
                for (uint32_t i = tid; i < ccnt; i += 256u) {
                    s_cval[i] = scar_dev_clamp_f64_to_f32(((double)s_cval[i] - (double)zmax) * (double)cap_gain_mult);
                }
                __syncthreads();
                zmax_eff = 0.0;
            }
        }

        if (ccnt == 1u) {
            if (tid == 0u) s_cprobs[0] = 1.0f;
            __syncthreads();
        } else {
            double tau_star = 0.0, p_sum_tot = 0.0, inv_tie = 0.0;
            bool use_tie = false;
            scar_dev_coop_tsallis15_bisect_fn_f64<256>(
                ccnt, (int)tid, warp, lane,
                [&](uint32_t idx) -> double { return (double)s_cval[idx] - zmax_eff; },
                &tau_star, &p_sum_tot, nullptr, &use_tie, &inv_tie);
            if (use_tie) {
                for (uint32_t i = tid; i < ccnt; i += 256u) {
                    double zi = (double)s_cval[i] - zmax_eff;
                    s_cprobs[i] = (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) ? (float)inv_tie : 0.0f;
                }
            } else {
                double inv_p = 1.0 / p_sum_tot;
                for (uint32_t i = tid; i < ccnt; i += 256u) {
                    double u = 0.5 * (((double)s_cval[i] - zmax_eff) - tau_star);
                    s_cprobs[i] = (u > 0.0) ? (float)((u * u) * inv_p) : 0.0f;
                }
            }
            __syncthreads();
        }

        uint32_t l_supp = 0u;
        float    l_maxp = 0.0f;
        for (uint32_t i = tid; i < ccnt; i += 256u) {
            float pr = s_cprobs[i];
            if (pr > 0.0f) { l_supp++; if (pr > l_maxp) l_maxp = pr; }
        }
        float max_p = scar_dev_coop256_reduce_max_f32(l_maxp, warp, lane);
        uint32_t supp = (uint32_t)(scar_dev_coop256_reduce_sum_f32((float)l_supp, warp, lane) + 0.5f);
        if (supp == 0u || max_p < sp.vacuum_kappa) {
            if (tid == 0u) {
                out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                out_meta[1] = 1u; out_meta[2] = supp; out_meta[3] = __float_as_uint(max_p); out_meta[4] = __float_as_uint(cap_m8);
            }
            return;
        }
        if (tid == 0u) {
            double u = (double)scar_core_clamp_qmc_u01_f32(sp.u_qmc);
            double cdf = 0.0;
            uint32_t chosen_k = ccnt - 1u;
            uint32_t last_nz = 0u;
            for (uint32_t i = 0u; i < ccnt; ++i) {
                float pr = s_cprobs[i];
                if (pr > 0.0f) {
                    last_nz = i;
                    cdf += (double)pr;
                    if (cdf >= u) { chosen_k = i; break; }
                }
            }
            if (cdf < u) chosen_k = last_nz;
            out_meta[0] = s_cidx[chosen_k];
            out_meta[1] = 0u; out_meta[2] = supp; out_meta[3] = __float_as_uint(max_p); out_meta[4] = __float_as_uint(cap_m8);
        }
        return;
    }

    /* Exact full-vocab Tsallis-1.5 fallback (cand_cnt == 0 || cand_cnt > 1024) */
    if (sp.cap_gain > 0.0f) {
        cap_gain_mult = scar_core_adaptive_inv_temp_f32(1.0f, sp.cap_gain, cap_m8);
        if (cap_gain_mult != 1.0f && sp.vacuum_kappa > 0.0f) {
            if (sp.vacuum_kappa > 1.0f) {
                cap_gain_mult = 1.0f;
            } else {
                float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(sp.vacuum_kappa);
                double l_svac = 0.0;
                for (uint32_t i = tid; i < V; i += 256u) {
                    l_svac += (double)scar_core_tsallis15_vac_term_f32(logits_work[i], zmax, sqrt_k);
                }
                double s_vac = scar_dev_coop256_reduce_sum_f64(l_svac, warp, lane);
                if (scar_core_tsallis15_vac_allows_cap_gain_f32((float)s_vac) == 0) cap_gain_mult = 1.0f;
            }
        }
    }
    const double gain_d = (double)cap_gain_mult;
    double tau_star = 0.0, p_sum_tot = 0.0, inv_tie = 0.0;
    bool use_tie = false;
    scar_dev_coop_tsallis15_bisect_fn_f64<256>(
        V, (int)tid, warp, lane,
        [&](uint32_t idx) -> double { return ((double)logits_work[idx] - (double)zmax) * gain_d; },
        &tau_star, &p_sum_tot, nullptr, &use_tie, &inv_tie);
    uint32_t l_supp = 0u;
    float    l_maxp = 0.0f;
    if (use_tie) {
        for (uint32_t i = tid; i < V; i += 256u) {
            double zi = ((double)logits_work[i] - (double)zmax) * gain_d;
            float pr = (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) ? (float)inv_tie : 0.0f;
            probs_work[i] = pr;
            if (pr > 0.0f) { l_supp++; if (pr > l_maxp) l_maxp = pr; }
        }
    } else {
        double inv_p = 1.0 / p_sum_tot;
        for (uint32_t i = tid; i < V; i += 256u) {
            double u = 0.5 * ((((double)logits_work[i] - (double)zmax) * gain_d) - tau_star);
            float pr = (u > 0.0) ? (float)((u * u) * inv_p) : 0.0f;
            probs_work[i] = pr;
            if (pr > 0.0f) { l_supp++; if (pr > l_maxp) l_maxp = pr; }
        }
    }
    __syncthreads();
    float max_p = scar_dev_coop256_reduce_max_f32(l_maxp, warp, lane);
    uint32_t supp = (uint32_t)(scar_dev_coop256_reduce_sum_f32((float)l_supp, warp, lane) + 0.5f);
    if (supp == 0u || max_p < sp.vacuum_kappa) {
        if (tid == 0u) {
            out_meta[0] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            out_meta[1] = 1u; out_meta[2] = supp; out_meta[3] = __float_as_uint(max_p); out_meta[4] = __float_as_uint(cap_m8);
        }
        return;
    }
    uint32_t chosen = scar_dev_coop_tsallis15_select_qmc_u32<256>(
        0u, V, sp.u_qmc, (int)tid, warp, lane,
        [&](uint32_t idx) -> double { return (double)probs_work[idx]; });
    if (tid == 0u) {
        out_meta[0] = chosen;
        out_meta[1] = 0u; out_meta[2] = supp; out_meta[3] = __float_as_uint(max_p); out_meta[4] = __float_as_uint(cap_m8);
    }
}


/* ============================================================================
 * 3. Host Runtime Structures & Single-Source Launch Helpers (Zero-Sync Hot Path)
 * ============================================================================ */

static_assert((1u << SCAR_QW4_MOE_SORT_EID_SHIFT) == SCAR_QW4_MOE_MAX_ASSIGN,
              "SCAR_QW4_MOE_SORT_EID_SHIFT must equal log2(SCAR_QW4_MOE_MAX_ASSIGN)");

struct Qw4CudaRawSlot {
    bool            present = false;
    const uint8_t*  d_ptr   = nullptr;
    uint32_t        rows    = 0u;
    uint32_t        cols    = 0u;
};

struct Qw4CudaMatSlot {
    bool                   present    = false;
    bool                   is_raw_f16 = false;
    const uint8_t*         d_ptr      = nullptr;
    ScarGpuBlockGemvParams gp         = {};
    uint32_t               rows       = 0u;
    uint32_t               cols       = 0u;

    Qw4CudaRawSlot as_raw_slot() const {
        Qw4CudaRawSlot r;
        r.present = present && is_raw_f16;
        r.d_ptr   = d_ptr;
        r.rows    = rows;
        r.cols    = cols;
        return r;
    }
};

struct Qw4CudaLayer {
    /* Layer norms (RAW_FP32) */
    Qw4CudaRawSlot input_norm;
    Qw4CudaRawSlot post_attn_norm;

    /* Hyper-Connections (4-stream Qwen4MoeTextGatedResidual; down/up accept RAW_FP16 or SC2D_BLOB) */
    bool           has_hc     = false;
    Qw4CudaRawSlot hc_attn_norm, hc_attn_inject;
    Qw4CudaMatSlot hc_attn_down, hc_attn_up;
    Qw4CudaRawSlot hc_mlp_norm,  hc_mlp_inject;
    Qw4CudaMatSlot hc_mlp_down,  hc_mlp_up;

    /* Inherited Gated DeltaNet */
    bool           has_deltanet   = false;
    uint32_t       dn_num_k_heads = 0u;
    uint32_t       dn_num_v_heads = 0u;
    uint32_t       dn_k_dim       = 0u;
    uint32_t       dn_v_dim       = 0u;
    uint32_t       dn_conv_k      = 0u;
    uint32_t       dn_qkv_total   = 0u;
    uint32_t       dn_conv_pos    = 0u;
    Qw4CudaMatSlot dn_in_qkv, dn_in_z, dn_in_a, dn_in_b, dn_out_proj;
    Qw4CudaRawSlot dn_conv1d, dn_a_log, dn_dt_bias, dn_norm;
    float*         d_dn_conv_ring = nullptr;
    float*         d_dn_state_s   = nullptr;
    size_t         dn_conv_bytes  = 0u;
    size_t         dn_state_bytes = 0u;

    /* Transplanted Sovereign Native GQA SCache MH O(1) */
    bool           has_scache   = false;
    uint32_t       qsa_o_in     = 0u;
    uint32_t       qsa_kv_out   = 0u;
    uint32_t       qsa_has_gate = 0u;
    uint32_t       qsa_hd       = 0u;
    uint32_t       qsa_n_q      = 0u;
    uint32_t       qsa_n_kv     = 0u;
    uint32_t       qsa_sub_d    = 0u;
    uint32_t       qsa_h_kv_sub = 0u;
    Qw4CudaMatSlot qsa_q, qsa_k, qsa_v, qsa_o;
    Qw4CudaRawSlot qsa_q_norm, qsa_k_norm;
    ScarQw4ScacheLayerSizes sc_sizes = {};
    float*         d_sc_w_fast          = nullptr;
    void*          d_sc_ring_k          = nullptr;
    void*          d_sc_ring_v          = nullptr;
    uint32_t*      d_sc_ring_attn_q15   = nullptr;
    float*         d_sc_sink_k          = nullptr;
    float*         d_sc_sink_v          = nullptr;
    void*          d_sc_biorth_k        = nullptr;
    uint32_t*      d_sc_biorth_knorm    = nullptr;
    void*          d_sc_biorth_v        = nullptr;
    float*         d_sc_biorth_sal      = nullptr;
    uint32_t*      d_sc_biorth_birth    = nullptr;
    float*         d_sc_biorth_u_loo    = nullptr;
    uint32_t*      d_sc_biorth_attn_q15 = nullptr;
    float*         d_sc_biorth_ginv     = nullptr;
    uint32_t*      d_sc_meta_buf        = nullptr;
    float*         d_sc_drain_buf       = nullptr;
    uint32_t*      d_sc_drain_meta      = nullptr;
    float*         d_sc_hier_balls      = nullptr;
    size_t         sc_drain_buf_bytes   = 0u;
    size_t         sc_drain_meta_bytes  = 0u;

    /* HBM-Resident MoE Top-K */
    bool                  has_moe          = false;
    bool                  moe_slab_present = false;
    uint32_t              moe_num_experts  = 0u;
    uint32_t              moe_inter        = 0u;
    uint32_t              moe_has_shared   = 0u;
    uint32_t              moe_sh_inter     = 0u;
    uint32_t              moe_max_tiles_gu  = 1u;
    uint32_t              moe_max_tiles_dn  = 1u;
    uint32_t              moe_max_padded_gu = 64u;
    uint32_t              moe_max_padded_dn = 64u;
    uint32_t              moe_max_scar_gu   = 0u;
    uint32_t              moe_max_scar_dn   = 0u;
    Qw4CudaRawSlot        moe_gate;
    Qw4CudaRawSlot        moe_shared_gate;
    const uint8_t*        d_moe_slab       = nullptr;
    ScarGpuMoeExpertSlot* d_moe_slots      = nullptr;
    Qw4CudaMatSlot        moe_sh_mats[3];

    /* Layer-1 PLE / Engram */
    bool           has_ple           = false;
    uint32_t       ple_conv_k        = 0u;
    uint32_t       ple_conv_dil      = 1u;
    uint32_t       ple_conv_ring_len = 0u;
    uint32_t       ple_conv_pos      = 0u;
    Qw4CudaMatSlot ple_key_proj, ple_value_proj;
    Qw4CudaRawSlot ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    float*         d_ple_conv_ring   = nullptr;
    size_t         ple_conv_bytes    = 0u;
};

struct ScarQw4CudaEngine {
    int                   device_id = 0;
    int                   cc_major  = 0;
    int                   cc_minor  = 0;
    cudaStream_t          stream    = nullptr;

    ScarQw4EngineConfig   cfg       = {};
    ScarQw4ModelInfo      info      = {};
    ScarQw4HeaderV1       qw4_hdr   = {};
    uint64_t              file_bytes         = 0ULL;
    uint64_t              vram_weights_bytes = 0ULL;
    uint64_t              state_bytes        = 0ULL;
    uint64_t              init_state_bytes   = 0ULL;
    uint64_t              vram_free_open     = 0ULL;
    uint64_t              vram_total_open    = 0ULL;

    /* Optional CPU-side containers */
    ScarEngramReader      eng_reader  = SCAR_ENGRAM_READER_INIT;
    bool                  has_engram  = false;
    bool                  any_ple     = false;

    ScarMmapView          bpe_mm      = SCAR_MMAP_VIEW_INIT;
    ScarBpeView           bpe_view    = {};
    bool                  has_bpe     = false;

    ScarMmapView          uscar_rw_mm = SCAR_MMAP_VIEW_INIT;
    UScarHeaderV2         uscar_hdr   = {};
    bool                  has_uscar   = false;
    uint8_t*              d_uscar_buf = nullptr;

    /* Single contiguous HBM-resident SCARQW41 weight image */
    uint8_t*              d_qw4_blob  = nullptr;

    /* Root weights */
    Qw4CudaMatSlot        embed_tokens;
    Qw4CudaRawSlot        final_norm;
    Qw4CudaRawSlot        final_hc_norm;
    Qw4CudaMatSlot        final_hc_down;
    Qw4CudaMatSlot        final_hc_up;
    bool                  has_final_hc     = false;
    Qw4CudaMatSlot        lm_head;

    std::vector<Qw4CudaLayer> layers;

    /* Canonical LUTs & dummy device buffer */
    float*                d_e8_lut    = nullptr;
    float*                d_d4_lut    = nullptr;
    uint16_t*             d_e8h10_lut = nullptr;
    float*                d_signs64   = nullptr;
    uint8_t*              d_dummy     = nullptr;

    /* Strictly O(1) persistent global recurrent state */
    float*                d_h_state       = nullptr;
    size_t                h_state_bytes   = 0u;
    uint32_t*             d_recent_tokens = nullptr;
    uint32_t              recent_pos      = 0u;
    uint32_t              recent_len      = 0u;
    uint32_t              ple_tok_hist[3] = {0u, 0u, 0u};
    uint64_t              step_idx        = 0ULL;
    uint32_t              bank_write_tags[SCAR_QW4_MAX_RING_BANKS] = {};
    bool                  state_poisoned  = false;
    bool                  uscar_poisoned  = false;

    /* Online RRR & Biorth drain anchor tracking */
    uint32_t              uscar_anchor_layer = UINT32_MAX;
    uint32_t              uscar_drain_rr_idx = 0u;
    float*                d_cap_qy           = nullptr;
    uint32_t              cap_max_obs        = 0u;
    uint32_t              cap_cur_obs        = 0u;
    uint32_t              cap_stride_tokens  = 1u;
    uint32_t              cap_step_counter   = 0u;

    /* Fixed pre-allocated batched scratch buffers (delta_bytes == 0!) */
    uint32_t              gemv_scratch_stride = 0u;
    uint32_t              gemv_tile_stride    = 0u;
    float*                d_batch_h_state   = nullptr;
    float*                d_x_col_m         = nullptr;
    int32_t*              d_x_col_e         = nullptr;
    float*                d_x_rot           = nullptr;
    int32_t*              d_tile_e          = nullptr;
    float*                d_z_scar          = nullptr;
    int32_t*              d_z_e             = nullptr;

    float*                d_x_in        = nullptr;
    float*                d_x_norm      = nullptr;
    float*                d_sub_out     = nullptr;
    float*                d_h_tmp       = nullptr;
    float*                d_hc_inj      = nullptr;
    float*                d_work_a      = nullptr;
    float*                d_work_b      = nullptr;
    float*                d_work_c      = nullptr;
    float*                d_work_d      = nullptr;
    float*                d_work_e      = nullptr;
    float*                d_work_sc          = nullptr;
    double*               d_work_sc_L        = nullptr; /* Separate 256B-aligned hardware-FP64 Cholesky buffer! */
    float*                d_sc_recall_scores = nullptr; /* Fixed O(1) [max_sc_n_q, sc_jstr] (Law-6 ~4.73 KiB SMEM) */
    uint16_t*             d_sc_recall_nz     = nullptr; /* Fixed O(1) [max_sc_n_q, sc_jstr] */
    float*                d_uscar_tmp   = nullptr;
    uint32_t*             d_uscar_hits  = nullptr; /* 8 u32 (32B): [0] last-step hits, [4] prefill non-last hits */
    float*                d_engram_cat  = nullptr;
    float*                d_cal_gu_me   = nullptr; /* Transient O(1) [L * 2 * D] (m, e) */
    float*                d_cal_exp_me  = nullptr; /* Transient O(1) [L * 2 * max(E, 1)] (m, e) */

    float*                d_moe_scores     = nullptr;
    uint32_t*             d_moe_topk_ids   = nullptr;
    float*                d_moe_topk_w     = nullptr;
    float*                d_moe_sh_gate    = nullptr;
    float*                d_moe_gu         = nullptr;
    float*                d_moe_act        = nullptr;
    float*                d_moe_exp_out    = nullptr;
    float*                d_moe_sh_out     = nullptr;
    ScarGpuMoeGemmChunk*  d_moe_chunks     = nullptr;
    uint32_t*             d_moe_assign_eid = nullptr;
    uint32_t*             d_moe_assign_tok = nullptr;
    uint32_t*             d_moe_assign_dst = nullptr;
    uint32_t*             d_moe_meta       = nullptr;

    float*                d_logits        = nullptr;
    float*                d_logits_work   = nullptr;
    float*                d_probs_work    = nullptr;
    uint32_t*             d_sample_meta   = nullptr;
    uint32_t*             d_samp_tg_fin   = nullptr;
    float*                d_samp_tg_zmax  = nullptr;
    float*                d_samp_tg_top8  = nullptr;
    uint32_t*             d_samp_tg_t8cnt = nullptr;
    uint32_t*             d_samp_cand_cnt = nullptr;
    uint32_t*             d_samp_cand_idx = nullptr;
    float*                d_samp_cand_val = nullptr;

    /* Pre-allocated pinned host staging buffers (ZERO stack-local cudaMemcpyAsync!) */
    uint32_t*             h_pin_recent        = nullptr;
    float*                h_pin_engram_cat[2] = { nullptr, nullptr };
    cudaEvent_t           engram_h2d_ev[2]    = { nullptr, nullptr };
    uint32_t*             h_pin_sample_meta   = nullptr;
    uint32_t*             h_pin_uscar_hits    = nullptr;
    uint32_t*             h_pin_sc_innov      = nullptr;
};

static inline uint32_t qw4_cu_host_min_u32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
static inline uint32_t qw4_cu_host_max_u32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

static inline cudaError_t qw4_cu_alloc_zero(void** out_ptr, size_t bytes, cudaStream_t stream) {
    if (out_ptr == nullptr || bytes == 0u) return cudaErrorInvalidValue;
    *out_ptr = nullptr;
    cudaError_t err = cudaMalloc(out_ptr, bytes);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(*out_ptr, 0, bytes, stream);
    if (err != cudaSuccess) {
        (void)cudaFree(*out_ptr);
        *out_ptr = nullptr;
    }
    return err;
}

static inline int qw4_cu_bind_raw(
    const uint8_t* host_base,
    const uint8_t* dev_base,
    size_t file_len,
    size_t off,
    size_t blen,
    uint32_t rows,
    uint32_t cols,
    uint32_t kind,
    Qw4CudaRawSlot* out_slot
) {
    if (out_slot == nullptr || out_slot->present || host_base == nullptr || dev_base == nullptr) return -1;
    if (off > file_len || blen > file_len - off) return -1;
    if (scar_qw4_validate_raw_tensor_bytes(host_base + off, blen, rows, cols, kind) != 0) return -1;
    out_slot->present = true;
    out_slot->d_ptr   = dev_base + off;
    out_slot->rows    = rows;
    out_slot->cols    = cols;
    return 0;
}

static inline int qw4_cu_bind_mat(
    const uint8_t* host_base,
    const uint8_t* dev_base,
    size_t file_len,
    size_t off,
    size_t blen,
    uint32_t td_rows,
    uint32_t td_cols,
    uint32_t expect_rows,
    uint32_t expect_cols,
    int verify_crc,
    Qw4CudaMatSlot* out_slot
) {
    if (out_slot == nullptr || out_slot->present || host_base == nullptr || dev_base == nullptr) return -1;
    if (td_rows == 0u || td_cols == 0u || off > file_len || blen > file_len - off) return -1;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(host_base + off, blen, verify_crc, &bv) != 0) return -1;
    if (bv.rows != td_rows || bv.cols != td_cols) return -1;
    if (expect_rows > 0u && bv.rows != expect_rows) return -1;
    if (expect_cols > 0u && bv.cols != expect_cols) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(&bv, &gp) != 0) return -1;
    if (gp.scar_rank > 64u) return -1;
    if (scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width) == 0u) return -1;
    out_slot->present    = true;
    out_slot->is_raw_f16 = false;
    out_slot->d_ptr      = dev_base + off;
    out_slot->gp         = gp;
    out_slot->rows       = bv.rows;
    out_slot->cols       = bv.cols;
    return 0;
}

static inline int qw4_cu_bind_mat_or_raw_f16(
    const uint8_t* host_base,
    const uint8_t* dev_base,
    size_t file_len,
    const ScarQw4TensorDescV1& td,
    uint32_t expect_rows,
    uint32_t expect_cols,
    int verify_crc,
    Qw4CudaMatSlot* out_slot
) {
    if (out_slot == nullptr || out_slot->present || td.rows == 0u || td.cols == 0u) return -1;
    if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB) {
        return qw4_cu_bind_mat(host_base, dev_base, file_len,
                               (size_t)td.byte_offset, (size_t)td.byte_len,
                               td.rows, td.cols, expect_rows, expect_cols, verify_crc, out_slot);
    }
    if (td.kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td.sub_id)) {
        if (expect_rows > 0u && td.rows != expect_rows) return -1;
        if (expect_cols > 0u && td.cols != expect_cols) return -1;
        Qw4CudaRawSlot raw;
        if (qw4_cu_bind_raw(host_base, dev_base, file_len,
                            (size_t)td.byte_offset, (size_t)td.byte_len,
                            td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &raw) != 0) {
            return -1;
        }
        out_slot->present    = true;
        out_slot->is_raw_f16 = true;
        out_slot->d_ptr      = raw.d_ptr;
        out_slot->rows       = raw.rows;
        out_slot->cols       = raw.cols;
        return 0;
    }
    return -1;
}

static void qw4_cu_launch_raw_f16_gemv(
    ScarQw4CudaEngine* eng,
    const Qw4CudaRawSlot& w,
    const float* d_x,
    float* d_y,
    uint32_t act_mode,
    uint32_t use_alpha,
    float alpha
) {
    uint32_t ctas = scar_core_qw4_row_tgs_u32(w.rows, SCAR_QW4_GEMV_ROWS_PER_TG);
    k_qw4_raw_f16_gemv<<<ctas, 128u, 0, eng->stream>>>(
        (const uint16_t*)w.d_ptr, d_x, d_y, w.rows, w.cols, act_mode, use_alpha, alpha);
}

static void qw4_cu_launch_raw_f16_gemm(
    ScarQw4CudaEngine* eng,
    const Qw4CudaRawSlot& w,
    const float* d_x,
    float* d_y,
    uint32_t batch_size,
    uint32_t y_stride,
    uint32_t act_mode,
    uint32_t use_alpha,
    float alpha
) {
    if (batch_size <= 1u) {
        qw4_cu_launch_raw_f16_gemv(eng, w, d_x, d_y, act_mode, use_alpha, alpha);
        return;
    }
    uint32_t row_ctas   = scar_core_qw4_row_tgs_u32(w.rows, SCAR_QW4_GEMM_ROWS_PER_TG);
    uint32_t num_chunks = (batch_size + SCAR_QW4_GEMM_TM - 1u) / SCAR_QW4_GEMM_TM;
    k_qw4_raw_f16_gemm<<<dim3(row_ctas, num_chunks, 1u), 128u, 0, eng->stream>>>(
        (const uint16_t*)w.d_ptr, d_x, d_y, w.rows, w.cols, batch_size, y_stride, act_mode, use_alpha, alpha);
}

static void qw4_cu_launch_block_gemv(
    ScarQw4CudaEngine* eng,
    const Qw4CudaMatSlot& mat,
    const float* d_x,
    float* d_y
) {
    if (mat.is_raw_f16) {
        qw4_cu_launch_raw_f16_gemv(eng, mat.as_raw_slot(), d_x, d_y, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f);
        return;
    }
    uint32_t n_tiles = scar_core_qw4_gemv_num_tiles(mat.gp.blocks_per_row, mat.gp.subflags2d, mat.gp.fwht_width);
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = eng->gemv_scratch_stride;
    ep.group_dim = eng->gemv_tile_stride;
    ep.mode      = 0u;
    ep.beta      = 1.0f;

    k_qw4_gemv_prep_tiles<<<dim3(n_tiles, 1u, 1u), 256u, 0, eng->stream>>>(
        mat.gp, mat.d_ptr, nullptr, nullptr, d_x, eng->d_signs64,
        eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep, nullptr, nullptr);
    if (mat.gp.scar_rank > 0u) {
        k_qw4_gemv_prep_scar<<<dim3(mat.gp.scar_rank, 1u, 1u), 128u, 0, eng->stream>>>(
            mat.gp, mat.d_ptr, nullptr, nullptr, eng->d_x_col_m, eng->d_x_col_e,
            eng->d_z_scar, eng->d_z_e, ep, nullptr);
    }
    uint32_t row_ctas = scar_core_qw4_row_tgs_u32(mat.rows, scar_core_qw4_block_gemv_rows_per_tg(mat.rows, 1u));
    k_qw4_block_gemv<<<dim3(row_ctas, 1u, 1u), 128u, 0, eng->stream>>>(
        mat.gp, mat.d_ptr, nullptr, nullptr,
        eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
        eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, d_y, ep);
}

static void qw4_cu_launch_embed_lookup(
    ScarQw4CudaEngine* eng,
    uint32_t mode,
    uint32_t single_token_id,
    const Qw4BatchTokIds& batch_toks,
    uint32_t batch_size,
    float* d_h_dst
) {
    ScarGpuQw4ElemParams ep = {};
    ep.mode       = mode;
    ep.aux0       = single_token_id;
    ep.aux1       = eng->info.hc_count;
    ep.dim        = eng->info.d_model;
    ep.num_groups = eng->info.vocab_size;
    if (eng->embed_tokens.is_raw_f16) {
        uint32_t gx = (eng->info.d_model + 255u) / 256u;
        k_qw4_embed_lookup_raw_f16<<<dim3(gx, batch_size, 1u), 256u, 0, eng->stream>>>(
            (const uint16_t*)eng->embed_tokens.d_ptr, d_h_dst, ep, batch_toks);
        return;
    }
    uint32_t n_tiles = scar_core_qw4_gemv_num_tiles(
        eng->embed_tokens.gp.blocks_per_row, eng->embed_tokens.gp.subflags2d, eng->embed_tokens.gp.fwht_width);
    k_qw4_embed_lookup<<<dim3(n_tiles, batch_size, 1u), 256u, 0, eng->stream>>>(
        eng->embed_tokens.gp, eng->embed_tokens.d_ptr, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut,
        eng->d_signs64, d_h_dst, ep, batch_toks);
}

static void qw4_cu_launch_block_gemm(
    ScarQw4CudaEngine* eng,
    const Qw4CudaMatSlot& mat,
    const float* d_x,
    float* d_y,
    uint32_t batch_size,
    uint32_t y_stride
) {
    if (batch_size <= 1u) {
        qw4_cu_launch_block_gemv(eng, mat, d_x, d_y);
        return;
    }
    if (mat.is_raw_f16) {
        qw4_cu_launch_raw_f16_gemm(eng, mat.as_raw_slot(), d_x, d_y, batch_size, y_stride, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f);
        return;
    }
    const uint32_t padded_cols = mat.gp.blocks_per_row << 6;
    const uint32_t n_tiles     = scar_core_qw4_gemv_num_tiles(mat.gp.blocks_per_row, mat.gp.subflags2d, mat.gp.fwht_width);
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = padded_cols;
    ep.group_dim  = n_tiles;
    ep.mode       = 0u;
    ep.aux0       = batch_size;
    ep.aux1       = mat.cols;
    ep.num_groups = 0u;

    k_qw4_gemv_prep_tiles<<<dim3(n_tiles, batch_size, 1u), 256u, 0, eng->stream>>>(
        mat.gp, mat.d_ptr, nullptr, nullptr, d_x, eng->d_signs64,
        eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep, nullptr, nullptr);
    if (mat.gp.scar_rank > 0u) {
        k_qw4_gemv_prep_scar<<<dim3(mat.gp.scar_rank, batch_size, 1u), 128u, 0, eng->stream>>>(
            mat.gp, mat.d_ptr, nullptr, nullptr, eng->d_x_col_m, eng->d_x_col_e,
            eng->d_z_scar, eng->d_z_e, ep, nullptr);
    }
    ep.aux1 = (y_stride > 0u) ? y_stride : mat.rows;
    uint32_t row_ctas   = scar_core_qw4_row_tgs_u32(mat.rows, SCAR_QW4_GEMM_ROWS_PER_TG);
    uint32_t num_chunks = (batch_size + SCAR_QW4_GEMM_TM - 1u) / SCAR_QW4_GEMM_TM;
    k_qw4_block_gemm<<<dim3(row_ctas, num_chunks, 1u), 128u, 0, eng->stream>>>(
        mat.gp, mat.d_ptr, nullptr, nullptr, nullptr, nullptr,
        eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
        eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, d_y, ep);
}

static void qw4_cu_launch_rms_2e(
    ScarQw4CudaEngine* eng,
    const float* d_x,
    const Qw4CudaRawSlot* w_opt,
    uint32_t num_groups,
    uint32_t group_dim,
    uint32_t per_group_w,
    uint32_t add_one_w,
    float* d_out,
    uint32_t batch_size = 1u
) {
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = group_dim;
    ep.num_groups = num_groups;
    ep.group_dim  = per_group_w;
    ep.mode       = SCAR_QW4_ELEM_MODE_RMS_2E;
    ep.aux0       = scar_core_qw4_pack_rms_aux0((w_opt != nullptr && w_opt->present) ? 1 : 0, 0, 0, 0u);
    ep.aux1       = add_one_w;
    const float* w_ptr = (ep.aux0 != 0u) ? (const float*)w_opt->d_ptr : (const float*)eng->d_dummy;
    k_qw4_elem_op<<<dim3(num_groups, batch_size, 1u), 256u, 0, eng->stream>>>(
        ep, d_x, w_ptr, nullptr, d_out, nullptr, nullptr);
}

static void qw4_cu_launch_hc_mix_input(
    ScarQw4CudaEngine* eng,
    const float* d_h,
    const Qw4CudaRawSlot& hc_norm,
    const Qw4CudaMatSlot& hc_down,
    const Qw4CudaMatSlot& hc_up,
    const Qw4CudaRawSlot* hc_inject_opt,
    float* d_out_mixed,
    float* d_out_inj_opt,
    uint32_t batch_size = 1u
) {
    const uint32_t D = eng->info.d_model;
    qw4_cu_launch_rms_2e(eng, d_h, &hc_norm, 4u, D, 1u, 1u, eng->d_h_tmp, batch_size);
    if (hc_down.is_raw_f16) {
        qw4_cu_launch_raw_f16_gemm(eng, hc_down.as_raw_slot(), eng->d_h_tmp, eng->d_work_a,
                                   batch_size, hc_down.rows, SCAR_QW4_RAW_ACT_C1_X_LOGISTIC, 1u, SCAR_QW4_HC4_MEAN_SCALE_F32);
    } else {
        qw4_cu_launch_block_gemm(eng, hc_down, eng->d_h_tmp, eng->d_work_a, batch_size, hc_down.rows);
        ScarGpuQw4ElemParams ep_act = {};
        ep_act.dim   = hc_down.rows;
        ep_act.mode  = SCAR_QW4_ELEM_MODE_RAW_ACT;
        ep_act.aux0  = 1u;
        ep_act.aux1  = SCAR_QW4_RAW_ACT_C1_X_LOGISTIC;
        ep_act.alpha = SCAR_QW4_HC4_MEAN_SCALE_F32;
        uint32_t act_ctas = (hc_down.rows + 255u) / 256u;
        k_qw4_elem_op<<<dim3(act_ctas, batch_size, 1u), 256u, 0, eng->stream>>>(
            ep_act, eng->d_work_a, nullptr, nullptr, eng->d_work_a, nullptr, nullptr);
    }
    qw4_cu_launch_block_gemm(eng, hc_up, eng->d_work_a, eng->d_work_c, batch_size, hc_up.rows);
    if (hc_inject_opt != nullptr && hc_inject_opt->present && d_out_inj_opt != nullptr) {
        qw4_cu_launch_raw_f16_gemm(eng, *hc_inject_opt, eng->d_h_tmp, d_out_inj_opt,
                                   batch_size, 4u, SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC, 1u, SCAR_QW4_HC4_MEAN_SCALE_F32);
    }
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = D;
    ep.num_groups = 4u;
    ep.mode       = SCAR_QW4_ELEM_MODE_HC_CONTRACT;
    uint32_t ctas = (D + 255u) / 256u;
    k_qw4_elem_op<<<dim3(ctas, batch_size, 1u), 256u, 0, eng->stream>>>(
        ep, eng->d_h_tmp, eng->d_work_c, nullptr, d_out_mixed, nullptr, nullptr);
}

static uint32_t qw4_cu_launch_moe_route(
    ScarQw4CudaEngine* eng,
    uint32_t layer_idx,
    const Qw4CudaLayer& ly,
    const float* d_norm_in,
    uint32_t batch_size
) {
    const uint32_t D = eng->info.d_model;
    qw4_cu_launch_raw_f16_gemm(eng, ly.moe_gate, d_norm_in, eng->d_moe_scores,
                               batch_size, ly.moe_num_experts, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f);
    uint32_t K = qw4_cu_host_min_u32(eng->info.moe_top_k, qw4_cu_host_min_u32(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
    if (K == 0u) K = 1u;
    ScarGpuMoeRouteParams mp = {};
    mp.d_model        = D;
    mp.moe_inter      = ly.moe_inter;
    mp.num_experts    = ly.moe_num_experts;
    mp.top_k          = K;
    mp.has_shared     = ly.moe_has_shared;
    mp.norm_topk_prob = 1u;
    k_qw4_moe_route_tsallis15<<<batch_size, 128u, 0, eng->stream>>>(
        mp, eng->d_moe_scores, eng->d_moe_topk_ids, eng->d_moe_topk_w);
    if (eng->d_cal_gu_me != nullptr && eng->d_cal_exp_me != nullptr && batch_size > 0u) {
        const uint32_t E = ly.moe_num_experts;
        const uint32_t max_de = qw4_cu_host_max_u32(D, E);
        const uint32_t x_stride = (batch_size > 1u && d_norm_in == eng->d_batch_h_state)
            ? (eng->info.hc_count * D) : D;
        ScarGpuQw4ElemParams cep = {};
        cep.dim        = D;
        cep.num_groups = E;
        cep.group_dim  = x_stride;
        cep.mode       = SCAR_QW4_ELEM_MODE_CALIB_ACCUM;
        cep.aux0       = batch_size;
        cep.aux1       = K;
        k_qw4_elem_op<<<(max_de + 255u) / 256u, 256u, 0, eng->stream>>>(
            cep, d_norm_in, eng->d_moe_topk_w, nullptr,
            eng->d_cal_gu_me + (size_t)layer_idx * 2u * (size_t)D,
            eng->d_cal_exp_me + (size_t)layer_idx * 2u * (size_t)qw4_cu_host_max_u32(E, 1u),
            eng->d_moe_topk_ids);
    }
    return K;
}

static void qw4_cu_launch_moe_shared(
    ScarQw4CudaEngine* eng,
    const Qw4CudaLayer& ly,
    const float* d_norm_in,
    uint32_t batch_size
) {
    if (ly.moe_has_shared == 0u) return;
    if (ly.moe_shared_gate.present) {
        qw4_cu_launch_raw_f16_gemm(eng, ly.moe_shared_gate, d_norm_in, eng->d_moe_sh_gate,
                                   batch_size, 1u, SCAR_QW4_RAW_ACT_C1_LOGISTIC, 0u, 1.0f);
    }
    const uint32_t gu_stride = 2u * ly.moe_sh_inter;
    qw4_cu_launch_block_gemm(eng, ly.moe_sh_mats[0], d_norm_in, eng->d_moe_gu, batch_size, gu_stride);
    qw4_cu_launch_block_gemm(eng, ly.moe_sh_mats[1], d_norm_in, eng->d_moe_gu + (size_t)ly.moe_sh_inter, batch_size, gu_stride);
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = ly.moe_sh_inter;
    ep.mode       = SCAR_QW4_ELEM_MODE_C1_GATE_MUL;
    ep.num_groups = 0u;
    k_qw4_elem_op<<<dim3((ly.moe_sh_inter + 255u) / 256u, batch_size, 1u), 256u, 0, eng->stream>>>(
        ep, eng->d_moe_gu, nullptr, nullptr, eng->d_moe_act, nullptr, nullptr);
    qw4_cu_launch_block_gemm(eng, ly.moe_sh_mats[2], eng->d_moe_act, eng->d_moe_sh_out, batch_size, eng->info.d_model);
}

static void qw4_cu_launch_scache_step(
    ScarQw4CudaEngine* eng,
    const Qw4CudaLayer& ly,
    uint64_t step_idx,
    uint32_t step_flags,
    bool is_anchor_layer,
    bool mute_uscar,
    float* d_q_ptr,
    float* d_k_ptr,
    const float* d_v_ptr,
    float* d_o_ptr,
    float* d_uscar_out_ptr,
    uint32_t uscar_count_hits,
    uint32_t* d_uscar_hit_ptr
) {
    const bool want_capture = is_anchor_layer && (eng->d_cap_qy != nullptr);
    const bool want_qu      = eng->has_uscar && is_anchor_layer && (!mute_uscar || want_capture);
    const bool want_drain   = eng->has_uscar && !mute_uscar && is_anchor_layer &&
                              (ly.d_sc_drain_buf != nullptr) && (ly.d_sc_drain_meta != nullptr);
    const uint32_t nb       = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    const uint32_t wb       = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
    const uint32_t has_u    = (want_qu ? SCAR_QW4_SC_USCAR_BIT_QUERY : 0u) |
                              (want_drain ? SCAR_QW4_SC_USCAR_BIT_DRAIN : 0u);

    ScarGpuQw4ScacheParams sp;
    scar_qw4_init_gpu_scache_params(
        &sp,
        eng->info.d_model, ly.qsa_h_kv_sub, ly.qsa_o_in, ly.qsa_kv_out,
        ly.qsa_sub_d, ly.qsa_hd, ly.qsa_n_q, ly.qsa_n_kv,
        ly.qsa_q_norm.present ? ly.qsa_hd : 0u,
        ly.qsa_k_norm.present ? ly.qsa_hd : 0u,
        has_u, &eng->cfg, step_idx, wb, eng->bank_write_tags, 0u,
        (ly.d_sc_hier_balls != nullptr) ? 1 : 0);

    const float* qn_ptr = (sp.q_norm_dim > 0u) ? (const float*)ly.qsa_q_norm.d_ptr : (const float*)eng->d_dummy;
    const float* kn_ptr = (sp.k_norm_dim > 0u) ? (const float*)ly.qsa_k_norm.d_ptr : (const float*)eng->d_dummy;
    float* sk_ptr = (ly.d_sc_sink_k != nullptr) ? ly.d_sc_sink_k : (float*)eng->d_dummy;
    float* sv_ptr = (ly.d_sc_sink_v != nullptr) ? ly.d_sc_sink_v : (float*)eng->d_dummy;
    float* hb_ptr = (ly.d_sc_hier_balls != nullptr) ? ly.d_sc_hier_balls : (float*)eng->d_dummy;

    k_qw4_scache_mh_update<<<1u, 256u, 0, eng->stream>>>(
        sp, d_q_ptr, d_k_ptr, d_v_ptr, qn_ptr, kn_ptr,
        ly.d_sc_w_fast, ly.d_sc_ring_k, ly.d_sc_ring_v, ly.d_sc_ring_attn_q15,
        eng->d_work_sc, ly.d_sc_meta_buf, sk_ptr, sv_ptr, hb_ptr);

    if (scar_qw4_should_dispatch_biorth(
            eng->cfg.ring_banks, nb, wb, eng->cfg.ring_len, eng->cfg.sink_len,
            eng->cfg.biorth_slots, step_idx) != 0) {
        k_qw4_scache_mh_biorth_update<<<qw4_cu_host_max_u32(ly.qsa_n_kv, 1u), 256u, 0, eng->stream>>>(
            sp, eng->d_work_sc, eng->d_work_sc_L, ly.d_sc_meta_buf,
            ly.d_sc_biorth_k, ly.d_sc_biorth_knorm, ly.d_sc_biorth_v,
            ly.d_sc_biorth_sal, ly.d_sc_biorth_birth, ly.d_sc_biorth_u_loo, ly.d_sc_biorth_attn_q15,
            ly.d_sc_biorth_ginv,
            want_drain ? ly.d_sc_drain_buf  : (float*)eng->d_dummy,
            want_drain ? ly.d_sc_drain_meta : (uint32_t*)eng->d_dummy);
    }

    k_qw4_scache_mh_recall<<<qw4_cu_host_max_u32(ly.qsa_n_q, 1u), 256u, 0, eng->stream>>>(
        sp, d_q_ptr, ly.d_sc_w_fast, ly.d_sc_ring_k, ly.d_sc_ring_v,
        ly.d_sc_biorth_k, ly.d_sc_biorth_knorm, ly.d_sc_biorth_v, ly.d_sc_meta_buf,
        d_o_ptr, sk_ptr, sv_ptr, ly.d_sc_ring_attn_q15, ly.d_sc_biorth_attn_q15,
        hb_ptr, d_uscar_hit_ptr, eng->d_sc_recall_scores, eng->d_sc_recall_nz);

    if (want_capture) {
        if ((eng->cap_step_counter % eng->cap_stride_tokens) == 0u && eng->cap_cur_obs < eng->cap_max_obs) {
            ScarGpuQw4ElemParams cep = {};
            cep.dim       = eng->info.d_model;
            cep.group_dim = ly.qsa_o_in;
            cep.mode      = SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS;
            cep.aux0      = scar_core_qw4_uscar_q_fold(ly.qsa_o_in, eng->info.d_model);
            cep.aux1      = eng->cap_cur_obs;
            k_qw4_elem_op<<<(eng->info.d_model + 255u) / 256u, 256u, 0, eng->stream>>>(
                cep, eng->d_work_sc, d_o_ptr, nullptr, eng->d_cap_qy, nullptr, ly.d_sc_meta_buf);
            eng->cap_cur_obs++;
        }
        eng->cap_step_counter++;
    }

    if (eng->has_uscar && is_anchor_layer && !mute_uscar) {
        ScarGpuUscarQueryParams up = {};
        up.n_rows               = 1u;
        up.d_world              = eng->uscar_hdr.d_world;
        up.d_bus                = eng->uscar_hdr.d_bus;
        up.uscar_num_buckets    = eng->uscar_hdr.num_buckets;
        up.uscar_max_leaf_cap   = eng->uscar_hdr.max_leaf_cap;
        up.uscar_num_cartridges = eng->uscar_hdr.num_cartridges;
        up.uscar_top_m          = (eng->uscar_hdr.top_m_buckets > 0u) ? eng->uscar_hdr.top_m_buckets : 1u;
        up.count_hits           = uscar_count_hits;
        k_qw4_uscar_v2_query_o1<<<1u, 256u, 0, eng->stream>>>(
            up, eng->d_work_sc, eng->d_uscar_buf, eng->d_e8_lut, d_uscar_out_ptr, d_uscar_hit_ptr);
    }
}

static void qw4_cu_launch_final_readout(
    ScarQw4CudaEngine* eng,
    const float* d_h_last,
    uint64_t readout_step_idx
) {
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;
    if (eng->has_final_hc) {
        float* fhc_dst = eng->final_norm.present ? eng->d_x_in : eng->d_x_norm;
        qw4_cu_launch_hc_mix_input(eng, d_h_last, eng->final_hc_norm, eng->final_hc_down,
                                   eng->final_hc_up, nullptr, fhc_dst, nullptr, 1u);
        if (eng->final_norm.present) {
            qw4_cu_launch_rms_2e(eng, eng->d_x_in, &eng->final_norm, 1u, D, 0u, 1u, eng->d_x_norm, 1u);
        }
        qw4_cu_launch_block_gemv(eng, eng->lm_head, eng->d_x_norm, eng->d_logits);
    } else {
        const float* final_in = d_h_last;
        if (eng->info.hc_count > 1u) {
            ScarGpuQw4ElemParams ep = {};
            ep.dim        = D;
            ep.num_groups = eng->info.hc_count;
            ep.mode       = SCAR_QW4_ELEM_MODE_HC_COLLAPSE;
            k_qw4_elem_op<<<(D + 255u) / 256u, 256u, 0, eng->stream>>>(
                ep, d_h_last, nullptr, nullptr, eng->d_x_in, nullptr, nullptr);
            final_in = eng->d_x_in;
        }
        const float* lm_in = final_in;
        if (eng->final_norm.present) {
            qw4_cu_launch_rms_2e(eng, final_in, &eng->final_norm, 1u, D, 0u, 1u, eng->d_x_norm, 1u);
            lm_in = eng->d_x_norm;
        }
        qw4_cu_launch_block_gemv(eng, eng->lm_head, lm_in, eng->d_logits);
    }

    ScarGpuQw4SampleParams sp;
    scar_qw4_init_gpu_sample_params(&sp, V, &eng->cfg, eng->recent_len, eng->recent_pos, eng->h_pin_recent, readout_step_idx);

    k_qw4_tsallis15_stage1<<<SCAR_QW4_SAMP_NUM_TGS, 256u, 0, eng->stream>>>(
        sp, eng->d_logits, eng->d_logits_work, eng->d_recent_tokens,
        eng->d_samp_tg_fin, eng->d_samp_tg_zmax, eng->d_samp_cand_cnt,
        eng->d_samp_tg_top8, eng->d_samp_tg_t8cnt);
    k_qw4_tsallis15_stage2<<<SCAR_QW4_SAMP_NUM_TGS, 256u, 0, eng->stream>>>(
        sp, eng->d_logits_work, eng->d_samp_tg_fin, eng->d_samp_tg_zmax,
        eng->d_samp_cand_cnt, eng->d_samp_cand_idx, eng->d_samp_cand_val);
    k_qw4_tsallis15_stage3<<<1u, 256u, 0, eng->stream>>>(
        sp, eng->d_logits_work, eng->d_probs_work, eng->d_samp_tg_fin, eng->d_samp_tg_zmax,
        eng->d_samp_cand_cnt, eng->d_samp_cand_idx, eng->d_samp_cand_val, eng->d_sample_meta,
        eng->d_samp_tg_top8, eng->d_samp_tg_t8cnt);
}

static cudaError_t qw4_cu_enqueue_telemetry_d2h(ScarQw4CudaEngine* eng, bool skip_readout) {
    cudaError_t err = cudaMemcpyAsync(eng->h_pin_uscar_hits, eng->d_uscar_hits, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, eng->stream);
    if (err != cudaSuccess) return err;
    if (!skip_readout) {
        err = cudaMemcpyAsync(eng->h_pin_sample_meta, eng->d_sample_meta,
                              (size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, eng->stream);
        if (err != cudaSuccess) return err;
    }
    uint32_t sc_idx = 0u;
    for (const Qw4CudaLayer& ly : eng->layers) {
        if (ly.has_scache && ly.d_sc_meta_buf != nullptr) {
            err = cudaMemcpyAsync(&eng->h_pin_sc_innov[sc_idx],
                                  ly.d_sc_meta_buf + SCAR_QW4_SC_META_INNOV_IDX,
                                  sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream);
            if (err != cudaSuccess) return err;
            sc_idx++;
        }
    }
    return cudaSuccess;
}

static void qw4_cu_populate_metrics_from_pinned(
    const ScarQw4CudaEngine* eng,
    bool skip_readout,
    uint64_t reported_step_idx,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == nullptr || out_metrics == nullptr) return;
    double innov_sum = 0.0;
    uint32_t innov_cnt = eng->info.scache_layers;
    for (uint32_t i = 0u; i < innov_cnt; ++i) {
        innov_sum += (double)scar_bits_to_f32(eng->h_pin_sc_innov[i]);
    }
    scar_qw4_populate_gpu_step_metrics(
        skip_readout ? 1 : 0, eng->h_pin_sample_meta, eng->h_pin_uscar_hits,
        innov_sum, innov_cnt, eng->state_bytes, eng->init_state_bytes,
        reported_step_idx, out_metrics);
}

static cudaError_t qw4_cu_upload_bank_specs_async(
    uint32_t* d_sc_meta_buf,
    uint32_t n_kv,
    uint32_t num_buckets,
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    cudaStream_t stream
) {
    if (num_banks < 2u) return cudaSuccess;
    uint32_t bsp_off = scar_core_qw4_sc_meta_bank_spec_off(n_kv, num_buckets, num_banks, 0u);
    return cudaMemcpyAsync(d_sc_meta_buf + bsp_off, banks,
                           (size_t)num_banks * sizeof(ScarQw4RingBankSpec),
                           cudaMemcpyHostToDevice, stream);
}

static cudaError_t qw4_cu_clear_drain_ring_async(ScarQw4CudaEngine* eng) {
    if (eng == nullptr || eng->uscar_anchor_layer >= eng->layers.size()) return cudaSuccess;
    Qw4CudaLayer& ly = eng->layers[(size_t)eng->uscar_anchor_layer];
    cudaError_t err = cudaSuccess;
    if (ly.d_sc_drain_buf != nullptr && ly.sc_drain_buf_bytes > 0u) {
        err = cudaMemsetAsync(ly.d_sc_drain_buf, 0, ly.sc_drain_buf_bytes, eng->stream);
        if (err != cudaSuccess) return err;
    }
    if (ly.d_sc_drain_meta != nullptr && ly.sc_drain_meta_bytes > 0u) {
        err = cudaMemsetAsync(ly.d_sc_drain_meta, 0, ly.sc_drain_meta_bytes, eng->stream);
    }
    return err;
}

static cudaError_t qw4_cu_memcpy_h2d_chunked_async(
    uint8_t* dst_dev, const uint8_t* src_host, size_t total_bytes, cudaStream_t stream
) {
    const size_t kChunk = 64u * 1024u * 1024u;
    for (size_t off = 0u; off < total_bytes; off += kChunk) {
        size_t clen = total_bytes - off;
        if (clen > kChunk) clen = kChunk;
        cudaError_t err = cudaMemcpyAsync(dst_dev + off, src_host + off, clen, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

static cudaError_t qw4_cu_sync_full_uscar_h2d(ScarQw4CudaEngine* eng) {
    if (eng == nullptr || !eng->has_uscar || eng->d_uscar_buf == nullptr ||
        eng->uscar_rw_mm.base_ptr == nullptr || eng->uscar_rw_mm.byte_len == 0u) {
        return cudaErrorInvalidValue;
    }
    const uint8_t* src = static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr);
    cudaError_t err = qw4_cu_memcpy_h2d_chunked_async(eng->d_uscar_buf, src, eng->uscar_rw_mm.byte_len, eng->stream);
    if (err != cudaSuccess) {
        (void)cudaStreamSynchronize(eng->stream);
        return err;
    }
    return cudaStreamSynchronize(eng->stream);
}

static void qw4_cu_poison_uscar_mirror(ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return;
    if (eng->d_uscar_buf != nullptr && eng->uscar_rw_mm.byte_len > 0u) {
        (void)cudaMemsetAsync(eng->d_uscar_buf, 0, eng->uscar_rw_mm.byte_len, eng->stream);
        (void)cudaStreamSynchronize(eng->stream);
    }
    eng->uscar_poisoned = true;
}

/* ============================================================================
 * 4. Transactional Cross-Backend SCARQW4S v1 Host Staging Helpers
 * ============================================================================ */

struct Qw4CudaStateStageLayer {
    uint32_t dn_conv_pos  = 0u;
    uint32_t ple_conv_pos = 0u;
    std::vector<float>    dn_conv_ring;
    std::vector<float>    dn_state_s;
    std::vector<float>    sc_w_fast;
    std::vector<float>    sc_ring_k;
    std::vector<float>    sc_ring_v;
    std::vector<uint16_t> sc_ring_k_f16;
    std::vector<uint16_t> sc_ring_v_f16;
    std::vector<uint32_t> sc_ring_attn_q15;
    std::vector<float>    sc_sink_k;
    std::vector<float>    sc_sink_v;
    std::vector<float>    sc_biorth_k;
    std::vector<uint16_t> sc_biorth_k_f16;
    std::vector<uint32_t> sc_biorth_knorm;
    std::vector<float>    sc_biorth_v;
    std::vector<uint16_t> sc_biorth_v_f16;
    std::vector<float>    sc_biorth_ginv; /* Wave 2H-1 async-safe H2D staging buffer for rebuilt G^{-1} */
    std::vector<float>    sc_biorth_sal;
    std::vector<uint32_t> sc_biorth_birth;
    std::vector<float>    sc_biorth_u_loo;
    std::vector<uint32_t> sc_biorth_attn_q15;
    std::vector<uint32_t> sc_meta_buf;
    std::vector<float>    sc_hier_balls; /* Stage 2D-4 async-safe H2D staging buffer for rebuilt balls */
    std::vector<float>    ple_conv_ring;
};

struct Qw4CudaStateStage {
    uint64_t step_idx        = 0ULL;
    uint32_t recent_len      = 0u;
    uint32_t recent_pos      = 0u;
    uint32_t recent_tokens[SCAR_QW4_RECENT_RING_CAP] = {};
    uint32_t ple_tok_hist[3] = {};
    std::vector<Qw4CudaStateStageLayer> layers;

    void zero_all() {
        memset(recent_tokens, 0, sizeof(recent_tokens));
        memset(ple_tok_hist, 0, sizeof(ple_tok_hist));
        for (Qw4CudaStateStageLayer& sl : layers) {
            auto zf = [](std::vector<float>& v) { if (!v.empty()) memset(v.data(), 0, v.size() * sizeof(float)); };
            auto z16 = [](std::vector<uint16_t>& v) { if (!v.empty()) memset(v.data(), 0, v.size() * sizeof(uint16_t)); };
            auto zu = [](std::vector<uint32_t>& v) { if (!v.empty()) memset(v.data(), 0, v.size() * sizeof(uint32_t)); };
            zf(sl.dn_conv_ring); zf(sl.dn_state_s); zf(sl.sc_w_fast);
            zf(sl.sc_ring_k); zf(sl.sc_ring_v); z16(sl.sc_ring_k_f16); z16(sl.sc_ring_v_f16); zu(sl.sc_ring_attn_q15);
            zf(sl.sc_sink_k); zf(sl.sc_sink_v);
            zf(sl.sc_biorth_k); z16(sl.sc_biorth_k_f16); zu(sl.sc_biorth_knorm);
            zf(sl.sc_biorth_v); z16(sl.sc_biorth_v_f16); zf(sl.sc_biorth_ginv);
            zf(sl.sc_biorth_sal); zu(sl.sc_biorth_birth); zf(sl.sc_biorth_u_loo);
            zu(sl.sc_biorth_attn_q15); zu(sl.sc_meta_buf); zf(sl.sc_hier_balls); zf(sl.ple_conv_ring);
        }
    }
};

static int qw4_cu_build_geom_bind(
    const ScarQw4CudaEngine* eng,
    ScarQw4StateEngineBind* out_eb,
    std::vector<ScarQw4StateLayerBind>* out_layers
) {
    if (eng == nullptr || out_eb == nullptr || out_layers == nullptr ||
        eng->info.num_layers == 0u || eng->layers.size() != (size_t)eng->info.num_layers) {
        return -1;
    }
    static float s_ple_sentinel = 0.0f; /* Non-NULL geometry marker for geom_hash / calc_total_bytes */
    out_layers->assign((size_t)eng->info.num_layers, ScarQw4StateLayerBind{});
    scar_qw4_state_bind_init_common(
        out_eb, &eng->info, &eng->cfg,
        eng->has_final_hc ? 1 : 0, eng->has_engram ? 1 : 0, eng->has_bpe ? 1 : 0,
        eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u,
        &eng->qw4_hdr,
        eng->has_engram ? &eng->eng_reader.view.hdr : nullptr,
        scar_qw4_cuda_uscar_fingerprint(eng),
        0, /* Canonical [nv, kd, vd] */
        nullptr, nullptr, nullptr, nullptr, nullptr, out_layers->data());

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        const Qw4CudaLayer& ly = eng->layers[(size_t)l];
        ScarQw4StateLayerBind& lb = (*out_layers)[(size_t)l];
        if (ly.has_deltanet) {
            lb.has_deltanet   = 1u;
            lb.dn_num_v_heads = ly.dn_num_v_heads;
            lb.dn_k_dim       = ly.dn_k_dim;
            lb.dn_v_dim       = ly.dn_v_dim;
            lb.dn_conv_k      = ly.dn_conv_k;
            lb.dn_qkv_total   = ly.dn_qkv_total;
        }
        if (ly.has_scache) {
            lb.has_scache      = 1u;
            lb.qsa_kv_out      = ly.qsa_kv_out;
            lb.qsa_n_kv        = ly.qsa_n_kv;
            lb.qsa_hd          = ly.qsa_hd;
            lb.qsa_sub_d       = ly.qsa_sub_d;
            lb.sc_meta_u32_len = ly.sc_sizes.meta_u32_len;
        }
        if (eng->has_engram && ly.d_ple_conv_ring != nullptr && ly.ple_conv_ring_len > 0u) {
            lb.has_ple_conv      = 1u;
            lb.ple_conv_ring_len = ly.ple_conv_ring_len;
            lb.ple_proj_rows     = ly.ple_key_proj.rows;
            lb.ple_conv_ring     = &s_ple_sentinel;
        }
    }
    return 0;
}

static int qw4_cu_alloc_stage_and_bind(
    const ScarQw4CudaEngine* eng,
    Qw4CudaStateStage* st,
    ScarQw4StateEngineBind* out_eb,
    std::vector<ScarQw4StateLayerBind>* out_layers
) {
    if (eng == nullptr || st == nullptr || out_eb == nullptr || out_layers == nullptr ||
        eng->info.num_layers == 0u || eng->layers.size() != (size_t)eng->info.num_layers) {
        return -1;
    }
    st->step_idx   = eng->step_idx;
    st->recent_len = eng->recent_len;
    st->recent_pos = eng->recent_pos;
    memcpy(st->ple_tok_hist, eng->ple_tok_hist, sizeof(st->ple_tok_hist));
    st->layers.resize((size_t)eng->info.num_layers);
    out_layers->assign((size_t)eng->info.num_layers, ScarQw4StateLayerBind{});

    scar_qw4_state_bind_init_common(
        out_eb, &eng->info, &eng->cfg,
        eng->has_final_hc ? 1 : 0, eng->has_engram ? 1 : 0, eng->has_bpe ? 1 : 0,
        eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u,
        &eng->qw4_hdr,
        eng->has_engram ? &eng->eng_reader.view.hdr : nullptr,
        scar_qw4_cuda_uscar_fingerprint(eng),
        0,
        &st->step_idx, &st->recent_len, &st->recent_pos,
        st->recent_tokens, st->ple_tok_hist, out_layers->data());

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        const Qw4CudaLayer& ly = eng->layers[(size_t)l];
        Qw4CudaStateStageLayer& sl = st->layers[(size_t)l];
        ScarQw4StateLayerBind& lb = (*out_layers)[(size_t)l];
        sl.dn_conv_pos  = ly.dn_conv_pos;
        sl.ple_conv_pos = ly.ple_conv_pos;
        if (ly.has_deltanet) {
            sl.dn_conv_ring.assign(ly.dn_conv_bytes / sizeof(float), 0.0f);
            sl.dn_state_s.assign(ly.dn_state_bytes / sizeof(float), 0.0f);
            lb.has_deltanet    = 1u;
            lb.dn_num_v_heads  = ly.dn_num_v_heads;
            lb.dn_k_dim        = ly.dn_k_dim;
            lb.dn_v_dim        = ly.dn_v_dim;
            lb.dn_conv_k       = ly.dn_conv_k;
            lb.dn_qkv_total    = ly.dn_qkv_total;
            lb.dn_conv_pos_ptr = &sl.dn_conv_pos;
            lb.dn_conv_ring    = sl.dn_conv_ring.data();
            lb.dn_state_s      = sl.dn_state_s.data();
        }
        if (ly.has_scache) {
            const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
            const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
            const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, eng->cfg.ring_elastic ? 1 : 0);
            sl.sc_w_fast.assign(ly.sc_sizes.w_fast_bytes / sizeof(float), 0.0f);
            if (eng->cfg.ring_fp16 != 0) {
                sl.sc_ring_k_f16.assign(ly.sc_sizes.ring_kv_bytes / sizeof(uint16_t), 0u);
                sl.sc_ring_v_f16.assign(ly.sc_sizes.ring_kv_bytes / sizeof(uint16_t), 0u);
            } else {
                sl.sc_ring_k.assign(ly.sc_sizes.ring_kv_bytes / sizeof(float), 0.0f);
                sl.sc_ring_v.assign(ly.sc_sizes.ring_kv_bytes / sizeof(float), 0.0f);
            }
            sl.sc_ring_attn_q15.assign(ly.sc_sizes.ring_aux_bytes / sizeof(uint32_t), 0u);
            if (ly.sc_sizes.sink_kv_bytes > 0u) {
                sl.sc_sink_k.assign(ly.sc_sizes.sink_kv_bytes / sizeof(float), 0.0f);
                sl.sc_sink_v.assign(ly.sc_sizes.sink_kv_bytes / sizeof(float), 0.0f);
            }
            if (eng->cfg.biorth_fp16 != 0) {
                sl.sc_biorth_k_f16.assign(ly.sc_sizes.biorth_kv_bytes / sizeof(uint16_t), 0u);
                sl.sc_biorth_v_f16.assign(ly.sc_sizes.biorth_kv_bytes / sizeof(uint16_t), 0u);
            } else {
                sl.sc_biorth_k.assign(ly.sc_sizes.biorth_kv_bytes / sizeof(float), 0.0f);
                sl.sc_biorth_v.assign(ly.sc_sizes.biorth_kv_bytes / sizeof(float), 0.0f);
            }
            sl.sc_biorth_knorm.assign(ly.sc_sizes.biorth_knorm_bytes / sizeof(uint32_t), 0u);
            sl.sc_biorth_ginv.assign(ly.sc_sizes.biorth_ginv_bytes / sizeof(float), 0.0f);
            sl.sc_biorth_sal.assign(ly.sc_sizes.biorth_scalar_bytes / sizeof(float), 0.0f);
            sl.sc_biorth_birth.assign(ly.sc_sizes.biorth_scalar_bytes / sizeof(uint32_t), 0u);
            sl.sc_biorth_u_loo.assign(ly.sc_sizes.biorth_scalar_bytes / sizeof(float), 0.0f);
            sl.sc_biorth_attn_q15.assign(ly.sc_sizes.biorth_scalar_bytes / sizeof(uint32_t), 0u);
            sl.sc_meta_buf.assign(ly.sc_sizes.meta_u32_len, 0u);
            if (ly.sc_sizes.hier_balls_bytes > 0u) {
                sl.sc_hier_balls.assign(ly.sc_sizes.hier_balls_bytes / sizeof(float), 0.0f);
            }

            lb.has_scache         = 1u;
            lb.qsa_kv_out         = ly.qsa_kv_out;
            lb.qsa_n_kv           = ly.qsa_n_kv;
            lb.qsa_hd             = ly.qsa_hd;
            lb.qsa_sub_d          = ly.qsa_sub_d;
            lb.sc_w_fast          = sl.sc_w_fast.data();
            lb.sc_ring_k          = (eng->cfg.ring_fp16 == 0) ? sl.sc_ring_k.data() : nullptr;
            lb.sc_ring_v          = (eng->cfg.ring_fp16 == 0) ? sl.sc_ring_v.data() : nullptr;
            lb.sc_ring_k_f16      = (eng->cfg.ring_fp16 != 0) ? sl.sc_ring_k_f16.data() : nullptr;
            lb.sc_ring_v_f16      = (eng->cfg.ring_fp16 != 0) ? sl.sc_ring_v_f16.data() : nullptr;
            lb.sc_ring_attn_q15   = sl.sc_ring_attn_q15.data();
            lb.sc_ring_birth      = (has_birth != 0)
                ? (sl.sc_ring_attn_q15.data() + scar_core_qw4_ring_aux_birth_off(ly.qsa_n_kv, eng->cfg.ring_len))
                : nullptr;
            lb.sc_ring_tag        = has_tag
                ? (sl.sc_ring_attn_q15.data() + scar_core_qw4_ring_aux_tag_off(ly.qsa_n_kv, eng->cfg.ring_len, has_birth))
                : nullptr;
            lb.sc_ring_kv_exp     = (eng->cfg.ring_fp16 != 0)
                ? (sl.sc_ring_attn_q15.data() + scar_core_qw4_ring_aux_kvexp_off(
                       ly.qsa_n_kv, eng->cfg.ring_len, has_birth, has_tag))
                : nullptr;
            lb.sc_sink_k          = sl.sc_sink_k.empty() ? nullptr : sl.sc_sink_k.data();
            lb.sc_sink_v          = sl.sc_sink_v.empty() ? nullptr : sl.sc_sink_v.data();
            lb.sc_biorth_k        = (eng->cfg.biorth_fp16 == 0) ? sl.sc_biorth_k.data() : nullptr;
            lb.sc_biorth_k_f16    = (eng->cfg.biorth_fp16 != 0) ? sl.sc_biorth_k_f16.data() : nullptr;
            lb.sc_biorth_knorm    = sl.sc_biorth_knorm.data();
            lb.sc_biorth_kv_exp   = (eng->cfg.biorth_fp16 != 0)
                ? (sl.sc_biorth_knorm.data() + scar_core_qw4_biorth_bkvexp_off(ly.qsa_n_kv, eng->cfg.biorth_slots))
                : nullptr;
            lb.sc_biorth_v        = (eng->cfg.biorth_fp16 == 0) ? sl.sc_biorth_v.data() : nullptr;
            lb.sc_biorth_v_f16    = (eng->cfg.biorth_fp16 != 0) ? sl.sc_biorth_v_f16.data() : nullptr;
            lb.sc_biorth_sal      = sl.sc_biorth_sal.data();
            lb.sc_biorth_birth    = sl.sc_biorth_birth.data();
            lb.sc_biorth_u_loo    = sl.sc_biorth_u_loo.data();
            lb.sc_biorth_attn_q15 = sl.sc_biorth_attn_q15.data();
            lb.sc_meta_buf        = sl.sc_meta_buf.data();
            lb.sc_meta_u32_len    = ly.sc_sizes.meta_u32_len;
        }
        if (eng->has_engram && ly.d_ple_conv_ring != nullptr && ly.ple_conv_ring_len > 0u) {
            sl.ple_conv_ring.assign(ly.ple_conv_bytes / sizeof(float), 0.0f);
            lb.has_ple_conv      = 1u;
            lb.ple_conv_ring_len = ly.ple_conv_ring_len;
            lb.ple_proj_rows     = ly.ple_key_proj.rows;
            lb.ple_conv_pos_ptr  = &sl.ple_conv_pos;
            lb.ple_conv_ring     = sl.ple_conv_ring.data();
        }
    }
    return 0;
}

static int qw4_cu_copy_state_d2h(const ScarQw4CudaEngine* eng, Qw4CudaStateStage* st) {
    cudaError_t err = cudaMemcpyAsync(st->recent_tokens, eng->d_recent_tokens,
                                      SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, eng->stream);
    if (err != cudaSuccess) goto d2h_fail;
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        const Qw4CudaLayer& ly = eng->layers[(size_t)l];
        Qw4CudaStateStageLayer& sl = st->layers[(size_t)l];
        if (ly.has_deltanet) {
            if (cudaMemcpyAsync(sl.dn_conv_ring.data(), ly.d_dn_conv_ring, ly.dn_conv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.dn_state_s.data(), ly.d_dn_state_s, ly.dn_state_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                goto d2h_fail;
            }
        }
        if (ly.has_scache) {
            const ScarQw4ScacheLayerSizes& sz = ly.sc_sizes;
            void* rk_host = (eng->cfg.ring_fp16   != 0) ? (void*)sl.sc_ring_k_f16.data()   : (void*)sl.sc_ring_k.data();
            void* rv_host = (eng->cfg.ring_fp16   != 0) ? (void*)sl.sc_ring_v_f16.data()   : (void*)sl.sc_ring_v.data();
            void* bk_host = (eng->cfg.biorth_fp16 != 0) ? (void*)sl.sc_biorth_k_f16.data() : (void*)sl.sc_biorth_k.data();
            void* bv_host = (eng->cfg.biorth_fp16 != 0) ? (void*)sl.sc_biorth_v_f16.data() : (void*)sl.sc_biorth_v.data();
            if (cudaMemcpyAsync(sl.sc_w_fast.data(), ly.d_sc_w_fast, sz.w_fast_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(rk_host, ly.d_sc_ring_k, sz.ring_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(rv_host, ly.d_sc_ring_v, sz.ring_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_ring_attn_q15.data(), ly.d_sc_ring_attn_q15, sz.ring_aux_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                (sz.sink_kv_bytes > 0u &&
                 (cudaMemcpyAsync(sl.sc_sink_k.data(), ly.d_sc_sink_k, sz.sink_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                  cudaMemcpyAsync(sl.sc_sink_v.data(), ly.d_sc_sink_v, sz.sink_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess)) ||
                cudaMemcpyAsync(bk_host, ly.d_sc_biorth_k, sz.biorth_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_biorth_knorm.data(), ly.d_sc_biorth_knorm, sz.biorth_knorm_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(bv_host, ly.d_sc_biorth_v, sz.biorth_kv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_biorth_sal.data(), ly.d_sc_biorth_sal, sz.biorth_scalar_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_biorth_birth.data(), ly.d_sc_biorth_birth, sz.biorth_scalar_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_biorth_u_loo.data(), ly.d_sc_biorth_u_loo, sz.biorth_scalar_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_biorth_attn_q15.data(), ly.d_sc_biorth_attn_q15, sz.biorth_scalar_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(sl.sc_meta_buf.data(), ly.d_sc_meta_buf, sz.meta_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                goto d2h_fail;
            }
        }
        if (eng->has_engram && ly.d_ple_conv_ring != nullptr && ly.ple_conv_bytes > 0u) {
            if (cudaMemcpyAsync(sl.ple_conv_ring.data(), ly.d_ple_conv_ring, ly.ple_conv_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                goto d2h_fail;
            }
        }
    }
    return (cudaStreamSynchronize(eng->stream) == cudaSuccess) ? 0 : -1;

d2h_fail:
    /* Drain already-enqueued async D2H DMAs BEFORE caller destroys/zeroes Qw4CudaStateStage host vectors! */
    (void)cudaStreamSynchronize(eng->stream);
    return -1;
}

static int qw4_cu_commit_stage_h2d(ScarQw4CudaEngine* eng, Qw4CudaStateStage& st) {
    if (eng->uscar_poisoned) {
        if (qw4_cu_sync_full_uscar_h2d(eng) != cudaSuccess) {
            return -1;
        }
        eng->uscar_poisoned = false;
    }
    /* Transactional GPU upload + post-load hygiene (zero d_h_state, sc_biorth_ginv, sc_drain_*, rebuild sc_hier_balls) */
    if (cudaMemcpyAsync(eng->d_recent_tokens, st.recent_tokens, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemsetAsync(eng->d_h_state, 0, eng->h_state_bytes, eng->stream) != cudaSuccess) {
        goto h2d_fail;
    }
    {
        const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
        const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
        const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
        const int is_fp16  = (eng->cfg.ring_fp16 != 0) ? 1 : 0;
        const int is_bfp16 = (eng->cfg.biorth_fp16 != 0) ? 1 : 0;
        const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, eng->cfg.ring_elastic ? 1 : 0);
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4CudaLayer& ly = eng->layers[(size_t)l];
            Qw4CudaStateStageLayer& sl = st.layers[(size_t)l];
            if (ly.has_deltanet) {
                if (cudaMemcpyAsync(ly.d_dn_conv_ring, sl.dn_conv_ring.data(), ly.dn_conv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_dn_state_s, sl.dn_state_s.data(), ly.dn_state_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                    goto h2d_fail;
                }
            }
            if (ly.has_scache) {
                const ScarQw4ScacheLayerSizes& sz = ly.sc_sizes;
                const void* rk_host = (is_fp16  != 0) ? (const void*)sl.sc_ring_k_f16.data()   : (const void*)sl.sc_ring_k.data();
                const void* rv_host = (is_fp16  != 0) ? (const void*)sl.sc_ring_v_f16.data()   : (const void*)sl.sc_ring_v.data();
                const void* bk_host = (is_bfp16 != 0) ? (const void*)sl.sc_biorth_k_f16.data() : (const void*)sl.sc_biorth_k.data();
                const void* bv_host = (is_bfp16 != 0) ? (const void*)sl.sc_biorth_v_f16.data() : (const void*)sl.sc_biorth_v.data();
                const uint32_t* bke_host = (is_bfp16 != 0)
                    ? (sl.sc_biorth_knorm.data() + scar_core_qw4_biorth_bkvexp_off(ly.qsa_n_kv, eng->cfg.biorth_slots))
                    : nullptr;
                if (sz.hier_balls_bytes > 0u && ly.d_sc_hier_balls != nullptr &&
                    sl.sc_hier_balls.size() == sz.hier_balls_bytes / sizeof(float)) {
                    memset(sl.sc_hier_balls.data(), 0, sz.hier_balls_bytes);
                    uint32_t brvals[SCAR_QW4_MAX_RING_BANKS];
                    scar_qw4_extract_bank_rvals(
                        nb, (nb >= 2u) ? (sl.sc_meta_buf.data() + scar_core_qw4_sc_meta_bank_state_off(ly.qsa_n_kv, kb, 0u)) : nullptr,
                        sl.sc_meta_buf[1], brvals);
                    const uint32_t* rkvexp = is_fp16
                        ? (sl.sc_ring_attn_q15.data() + scar_core_qw4_ring_aux_kvexp_off(ly.qsa_n_kv, eng->cfg.ring_len, has_birth, has_tag))
                        : nullptr;
                    const uint32_t rot_dim = scar_core_so2_eff_dim(eng->cfg.so2_phase_dim, ly.qsa_hd);
                    scar_qw4_hier_rebuild_all_host(
                        sl.sc_hier_balls.data(), ly.qsa_n_kv, eng->cfg.ring_len,
                        ly.qsa_hd, rot_dim, is_fp16, nb, eng->cfg.ring_banks, brvals,
                        rk_host, rkvexp, ly.qsa_kv_out);
                }
                if (sz.biorth_ginv_bytes > 0u && sl.sc_biorth_ginv.size() == sz.biorth_ginv_bytes / sizeof(float)) {
                    (void)scar_qw4_biorth_rebuild_ginv_all_host(
                        bk_host, is_bfp16, bke_host, ly.qsa_n_kv, eng->cfg.biorth_slots, kb, ly.qsa_hd,
                        nullptr, sl.sc_meta_buf.data(), sl.sc_biorth_ginv.data(), sl.sc_biorth_u_loo.data(), nullptr);
                }
                if (cudaMemcpyAsync(ly.d_sc_w_fast, sl.sc_w_fast.data(), sz.w_fast_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_ring_k, rk_host, sz.ring_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_ring_v, rv_host, sz.ring_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_ring_attn_q15, sl.sc_ring_attn_q15.data(), sz.ring_aux_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    (sz.sink_kv_bytes > 0u &&
                     (cudaMemcpyAsync(ly.d_sc_sink_k, sl.sc_sink_k.data(), sz.sink_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                      cudaMemcpyAsync(ly.d_sc_sink_v, sl.sc_sink_v.data(), sz.sink_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess)) ||
                    cudaMemcpyAsync(ly.d_sc_biorth_k, bk_host, sz.biorth_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_knorm, sl.sc_biorth_knorm.data(), sz.biorth_knorm_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_v, bv_host, sz.biorth_kv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_sal, sl.sc_biorth_sal.data(), sz.biorth_scalar_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_birth, sl.sc_biorth_birth.data(), sz.biorth_scalar_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_u_loo, sl.sc_biorth_u_loo.data(), sz.biorth_scalar_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_attn_q15, sl.sc_biorth_attn_q15.data(), sz.biorth_scalar_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_meta_buf, sl.sc_meta_buf.data(), sz.meta_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ly.d_sc_biorth_ginv, sl.sc_biorth_ginv.data(), sz.biorth_ginv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                    (sz.hier_balls_bytes > 0u && ly.d_sc_hier_balls != nullptr &&
                     cudaMemcpyAsync(ly.d_sc_hier_balls, sl.sc_hier_balls.data(), sz.hier_balls_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess)) {
                    goto h2d_fail;
                }
            }
            if (eng->has_engram && ly.d_ple_conv_ring != nullptr && ly.ple_conv_bytes > 0u) {
                if (cudaMemcpyAsync(ly.d_ple_conv_ring, sl.ple_conv_ring.data(), ly.ple_conv_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                    goto h2d_fail;
                }
            }
        }
    }
    if (qw4_cu_clear_drain_ring_async(eng) != cudaSuccess || cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        goto h2d_fail;
    }

    /* Commit host scalars ONLY after GPU sync succeeded */
    eng->step_idx   = st.step_idx;
    eng->recent_len = st.recent_len;
    eng->recent_pos = st.recent_pos;
    memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
    memcpy(eng->h_pin_recent, st.recent_tokens, sizeof(st.recent_tokens));
    memcpy(eng->ple_tok_hist, st.ple_tok_hist, sizeof(st.ple_tok_hist));
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        eng->layers[(size_t)l].dn_conv_pos  = st.layers[(size_t)l].dn_conv_pos;
        eng->layers[(size_t)l].ple_conv_pos = st.layers[(size_t)l].ple_conv_pos;
    }
    eng->state_poisoned = false;
    return 0;

h2d_fail:
    /* Drain already-enqueued async H2D DMAs BEFORE caller destroys/zeroes Qw4CudaStateStage host vectors! */
    (void)cudaStreamSynchronize(eng->stream);
    eng->state_poisoned = true;
    return -1;
}

/* ============================================================================
 * 5. Public C ABI Implementation (scar_qw4_cuda_*)
 * ============================================================================ */

extern "C" {

int scar_qw4_cuda_is_available(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (count > 0) ? 1 : 0;
}

int scar_qw4_cuda_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
) {
    if (view == nullptr || in_x == nullptr || out_y == nullptr || view->base_ptr == nullptr) return -1;
    if (!scar_qw4_cuda_is_available()) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(view, &gp) != 0) return -1;
    if (gp.scar_rank > 64u) return -1;
    if (scar_byte_ranges_overlap(in_x, (size_t)gp.cols * sizeof(float), out_y, (size_t)gp.rows * sizeof(float))) {
        return -1;
    }
    uint32_t padded_cols = gp.blocks_per_row << 6;
    uint32_t n_tiles = scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width);
    if (n_tiles == 0u) return -1;

    cudaStream_t st = nullptr;
    uint8_t* d_blob = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_e8 = nullptr;
    float* d_d4 = nullptr;
    float* d_s64 = nullptr;
    float* d_xcm = nullptr;
    int32_t* d_xce = nullptr;
    float* d_xrot = nullptr;
    int32_t* d_te = nullptr;
    float* d_zs = nullptr;
    int32_t* d_ze = nullptr;
    uint16_t* d_e8h10 = nullptr;
    int rc = -1;
    size_t xrot_bytes = 0u;

    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) goto bg_done;
    if (scar_checked_mul3_sz((size_t)(1u + scar_core_sci2d_twisted_extra_planes(gp.codec_mode)),
                             (size_t)padded_cols, sizeof(float), &xrot_bytes) != 0) goto bg_done;
    if (cudaMalloc((void**)&d_blob, view->byte_len) != cudaSuccess ||
        cudaMalloc((void**)&d_x, (size_t)gp.cols * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_y, (size_t)gp.rows * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_e8, 256u * 8u * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_d4, 256u * 4u * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_e8h10, SCAR_E8H10_LUT_LEN * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc((void**)&d_s64, 64u * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_xcm, (size_t)padded_cols * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_xce, (size_t)padded_cols * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**)&d_xrot, xrot_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_te, (size_t)n_tiles * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**)&d_zs, 64u * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_ze, 64u * sizeof(int32_t)) != cudaSuccess) {
        goto bg_done;
    }

    scar_ensure_global_luts();
    if (scar_cuda_upload_sci_luts_async(d_e8, d_d4, d_s64, st, d_e8h10) != cudaSuccess ||
        cudaMemcpyAsync(d_blob, view->base_ptr, view->byte_len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_x, in_x, (size_t)gp.cols * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        goto bg_done;
    }

    {
        ScarGpuQw4ElemParams ep = {};
        ep.dim       = padded_cols;
        ep.group_dim = n_tiles;
        ep.mode      = 0u;
        ep.beta      = 1.0f;
        k_qw4_gemv_prep_tiles<<<dim3(n_tiles, 1u, 1u), 256u, 0, st>>>(
            gp, d_blob, nullptr, nullptr, d_x, d_s64, d_xcm, d_xce, d_xrot, d_te, ep, nullptr, nullptr);
        if (gp.scar_rank > 0u) {
            k_qw4_gemv_prep_scar<<<dim3(gp.scar_rank, 1u, 1u), 128u, 0, st>>>(
                gp, d_blob, nullptr, nullptr, d_xcm, d_xce, d_zs, d_ze, ep, nullptr);
        }
        uint32_t row_ctas = scar_core_qw4_row_tgs_u32(gp.rows, scar_core_qw4_block_gemv_rows_per_tg(gp.rows, 1u));
        k_qw4_block_gemv<<<dim3(row_ctas, 1u, 1u), 128u, 0, st>>>(
            gp, d_blob, nullptr, nullptr, d_xcm, d_xce, d_xrot, d_te, d_zs, d_ze, d_e8, d_d4, d_e8h10, d_y, ep);
        if (cudaGetLastError() != cudaSuccess) goto bg_done;
        if (cudaMemcpyAsync(out_y, d_y, (size_t)gp.rows * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            goto bg_done;
        }
        if (cudaStreamSynchronize(st) == cudaSuccess) rc = 0;
    }

bg_done:
    if (rc != 0 && st != nullptr) (void)cudaStreamSynchronize(st);
    if (d_ze)    (void)cudaFree(d_ze);
    if (d_zs)    (void)cudaFree(d_zs);
    if (d_te)    (void)cudaFree(d_te);
    if (d_xrot)  (void)cudaFree(d_xrot);
    if (d_xce)   (void)cudaFree(d_xce);
    if (d_xcm)   (void)cudaFree(d_xcm);
    if (d_s64)   (void)cudaFree(d_s64);
    if (d_e8h10) (void)cudaFree(d_e8h10);
    if (d_d4)    (void)cudaFree(d_d4);
    if (d_e8)    (void)cudaFree(d_e8);
    if (d_y)    (void)cudaFree(d_y);
    if (d_x)    (void)cudaFree(d_x);
    if (d_blob) (void)cudaFree(d_blob);
    if (st)     (void)cudaStreamDestroy(st);
    return rc;
}

int scar_qw4_cuda_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4CudaEngine** out_eng
) {
    if (out_eng == nullptr) return -1;
    *out_eng = nullptr;
    if (qw4_path == nullptr || qw4_path[0] == '\0') return -1;
    if (!scar_qw4_cuda_is_available()) return -1;

    ScarQw4EngineConfig cfg;
    if (scar_qw4_validate_engine_config(cfg_opt, &cfg) != 0) return -1;

    ScarQw4CudaEngine* eng = new (std::nothrow) ScarQw4CudaEngine();
    if (eng == nullptr) return -1;
    eng->cfg = cfg;

    ScarMmapView qw4_mm = SCAR_MMAP_VIEW_INIT;
    ScarQw4View  qw4_view = {};
    bool qw4_mm_open = false;

    cudaDeviceProp dev_prop;
    memset(&dev_prop, 0, sizeof(dev_prop));
    if (cudaGetDevice(&eng->device_id) != cudaSuccess ||
        cudaGetDeviceProperties(&dev_prop, eng->device_id) != cudaSuccess ||
        cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) {
        goto fail;
    }
    eng->cc_major = dev_prop.major;
    eng->cc_minor = dev_prop.minor;
    (void)cudaDeviceSetLimit(cudaLimitStackSize, 16384u);
    (void)cudaGetLastError();

    /* 1. Open & validate SCARQW41 via host mmap, check VRAM headroom, upload in 64 MiB chunks, then close weight mmap! */
    if (scar_mmap_open(qw4_path, 0, &qw4_mm) != 0) goto fail;
    qw4_mm_open = true;
    if (scar_qw4_view_bind(static_cast<const uint8_t*>(qw4_mm.base_ptr),
                           qw4_mm.byte_len, cfg.verify_crc ? 1 : 0, &qw4_view) != 0) {
        goto fail;
    }
    eng->qw4_hdr    = qw4_view.hdr;
    eng->file_bytes = (uint64_t)qw4_mm.byte_len;
    {
        const ScarQw4HeaderV1* h = &eng->qw4_hdr;
        if (h->num_layers == 0u || h->d_model == 0u || (h->d_model & 63u) != 0u ||
            h->d_model > (UINT32_MAX / 4u) || h->vocab_size == 0u) {
            goto fail;
        }
        size_t vfree = 0u, vtotal = 0u;
        if (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess || vfree <= qw4_mm.byte_len) {
            goto fail;
        }
        if (cudaMalloc((void**)&eng->d_qw4_blob, qw4_mm.byte_len) != cudaSuccess) goto fail;
        eng->vram_weights_bytes = (uint64_t)qw4_mm.byte_len;

        const uint8_t* host_base = static_cast<const uint8_t*>(qw4_mm.base_ptr);
        if (qw4_cu_memcpy_h2d_chunked_async(eng->d_qw4_blob, host_base, qw4_mm.byte_len, eng->stream) != cudaSuccess) {
            goto fail;
        }

        scar_qw4_init_model_info_base(&eng->info, h, &cfg);

        /* 2. Optional CPU-only SCARENG1 (unified O(1) ScarEngramReader; zero-lock mmap on 80GB CUDA servers, saves 3.2 GiB VRAM!) */
        scar_engram_reader_init(&eng->eng_reader);
        if (engram_path_opt != nullptr && engram_path_opt[0] != '\0') {
            if (scar_engram_reader_open_ex(engram_path_opt, cfg.verify_crc ? 1 : 0,
                                           UINT64_MAX, 0u, &eng->eng_reader) != 0) {
                goto fail;
            }
            eng->has_engram      = true;
            eng->info.has_engram = 1u;
        }

        /* 3. Optional SCARBPE1 */
        if (bpe_path_opt != nullptr && bpe_path_opt[0] != '\0') {
            if (scar_mmap_open(bpe_path_opt, 0, &eng->bpe_mm) != 0) goto fail;
            if (scar_bpe_view_bind(static_cast<const uint8_t*>(eng->bpe_mm.base_ptr),
                                   eng->bpe_mm.byte_len, cfg.verify_crc ? 1 : 0, &eng->bpe_view) != 0) {
                goto fail;
            }
            if (eng->bpe_view.hdr.vocab_size != h->vocab_size) goto fail;
            eng->has_bpe = true;
        }

        /* 4. Optional .uscar v2: host MAP_SHARED + discrete HBM mirror */
        if (uscar_path_opt != nullptr && uscar_path_opt[0] != '\0') {
            if (scar_mmap_open(uscar_path_opt, 1, &eng->uscar_rw_mm) != 0) goto fail;
            if (eng->uscar_rw_mm.byte_len < sizeof(UScarHeaderV2)) goto fail;
            if (uscar_v2_verify_full_bytes(static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr),
                                           eng->uscar_rw_mm.byte_len) != 0) {
                goto fail;
            }
            memcpy(&eng->uscar_hdr, eng->uscar_rw_mm.base_ptr, sizeof(UScarHeaderV2));
            if (eng->uscar_hdr.d_world != h->d_model || eng->uscar_hdr.d_bus != h->d_model) goto fail;
            if (cudaMalloc((void**)&eng->d_uscar_buf, eng->uscar_rw_mm.byte_len) != cudaSuccess) goto fail;
            eng->has_uscar      = true;
            eng->info.has_uscar = 1u;
            if (qw4_cu_sync_full_uscar_h2d(eng) != cudaSuccess) goto fail;
        }

        /* 5. Upload canonical LUTs via shared scar_cuda_upload_sci_luts_async */
        scar_ensure_global_luts();
        if (cudaMalloc((void**)&eng->d_e8_lut,    256u * 8u * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_d4_lut,    256u * 4u * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_e8h10_lut, SCAR_E8H10_LUT_LEN * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_signs64,   64u * sizeof(float)) != cudaSuccess ||
            qw4_cu_alloc_zero((void**)&eng->d_dummy, 64u, eng->stream) != cudaSuccess ||
            scar_cuda_upload_sci_luts_async(eng->d_e8_lut, eng->d_d4_lut, eng->d_signs64, eng->stream, eng->d_e8h10_lut) != cudaSuccess) {
            goto fail;
        }

        /* 6. Bind all model descriptors with 64-bit HBM pointers & per-layer ScarGpuMoeExpertSlot[] tables */
        eng->layers.resize(h->num_layers);
        const int vc = cfg.verify_crc ? 1 : 0;
        uint32_t max_padded_cols     = (uint32_t)SCAR_ALIGN64_U64((uint64_t)h->d_model);
        uint32_t max_tiles_any       = max_padded_cols >> 6;
        uint32_t max_moe_padded_cols = max_padded_cols;
        uint32_t max_moe_tiles_any   = max_tiles_any;
        uint32_t max_work_dim        = h->d_model * 4u;
        uint32_t max_moe_inter       = 64u;
        uint32_t max_e_dim           = 64u;
        if (eng->has_engram) {
            uint64_t ed64 = (uint64_t)eng->eng_reader.view.hdr.num_heads * (uint64_t)eng->eng_reader.view.hdr.row_dim;
            if (ed64 == 0ULL || ed64 > (uint64_t)UINT32_MAX) goto fail;
            if ((uint32_t)ed64 > max_e_dim) max_e_dim = (uint32_t)ed64;
        }

        auto track_gemv_only = [&](const Qw4CudaMatSlot& m) {
            if (m.is_raw_f16) return;
            uint32_t pc = m.gp.blocks_per_row << 6;
            if (pc > max_padded_cols) max_padded_cols = pc;
            uint32_t nt = scar_core_qw4_gemv_num_tiles(m.gp.blocks_per_row, m.gp.subflags2d, m.gp.fwht_width);
            if (nt > max_tiles_any) max_tiles_any = nt;
        };
        auto track_mat = [&](const Qw4CudaMatSlot& m) {
            track_gemv_only(m);
            if (m.rows > max_work_dim) max_work_dim = m.rows;
            if (m.cols > max_work_dim) max_work_dim = m.cols;
        };

        for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&qw4_view, i, &td) != 0) goto fail;
            if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
            size_t off  = (size_t)td.byte_offset;
            size_t blen = (size_t)td.byte_len;

            if (td.layer_idx == 0xFFFFFFFFu) {
                if (td.sub_id == SCAR_QW4_SUB_EMBED_TOKENS) {
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, h->vocab_size, h->d_model, vc, &eng->embed_tokens) != 0) goto fail;
                    track_gemv_only(eng->embed_tokens);
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP32, &eng->final_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP32, &eng->final_hc_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_DOWN) {
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &eng->final_hc_down) != 0) goto fail;
                    track_mat(eng->final_hc_down);
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_UP) {
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &eng->final_hc_up) != 0) goto fail;
                    track_mat(eng->final_hc_up);
                } else if (td.sub_id == SCAR_QW4_SUB_LM_HEAD) {
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, h->vocab_size, h->d_model, vc, &eng->lm_head) != 0) goto fail;
                    track_gemv_only(eng->lm_head);
                } else {
                    goto fail;
                }
                continue;
            }
            if (td.layer_idx >= h->num_layers) goto fail;
            Qw4CudaLayer& ly = eng->layers[td.layer_idx];

            switch (td.sub_id) {
                case SCAR_QW4_SUB_INPUT_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.input_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_POST_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.post_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_IN_QKV:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_qkv) != 0) goto fail;
                    track_mat(ly.dn_in_qkv); break;
                case SCAR_QW4_SUB_DN_IN_Z:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_z) != 0) goto fail;
                    track_mat(ly.dn_in_z); break;
                case SCAR_QW4_SUB_DN_IN_A:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len, td, 0u, h->d_model, vc, &ly.dn_in_a) != 0) goto fail;
                    track_mat(ly.dn_in_a); break;
                case SCAR_QW4_SUB_DN_IN_B:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len, td, 0u, h->d_model, vc, &ly.dn_in_b) != 0) goto fail;
                    track_mat(ly.dn_in_b); break;
                case SCAR_QW4_SUB_DN_OUT_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, h->d_model, 0u, vc, &ly.dn_out_proj) != 0) goto fail;
                    track_mat(ly.dn_out_proj); break;
                case SCAR_QW4_SUB_DN_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &ly.dn_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_A_LOG:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.dn_a_log) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_DT_BIAS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.dn_dt_bias) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.dn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_Q_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, 0u, h->d_model, vc, &ly.qsa_q) != 0) goto fail;
                    track_mat(ly.qsa_q); break;
                case SCAR_QW4_SUB_QSA_K_PROJ:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len, td, 0u, h->d_model, vc, &ly.qsa_k) != 0) goto fail;
                    track_mat(ly.qsa_k); break;
                case SCAR_QW4_SUB_QSA_V_PROJ:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len, td, 0u, h->d_model, vc, &ly.qsa_v) != 0) goto fail;
                    track_mat(ly.qsa_v); break;
                case SCAR_QW4_SUB_QSA_O_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, h->d_model, 0u, vc, &ly.qsa_o) != 0) goto fail;
                    track_mat(ly.qsa_o); break;
                case SCAR_QW4_SUB_QSA_Q_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.qsa_q_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_K_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.qsa_k_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || td.cols != h->d_model ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &ly.moe_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SHARED_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        !((td.rows == 1u && td.cols == h->d_model) || (td.rows == h->d_model && td.cols == 1u)) ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        1u, h->d_model, SCAR_QW4_TKIND_RAW_FP16, &ly.moe_shared_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SLAB: {
                    if (td.kind != SCAR_QW4_TKIND_LAYER_MOE_SLAB || ly.moe_slab_present) goto fail;
                    if (off > qw4_mm.byte_len || blen > qw4_mm.byte_len - off) goto fail;
                    ScarMoeSlabHeaderV1 sh_hdr;
                    if (scar_qw4_validate_moe_slab(host_base + off, blen, &sh_hdr) != 0) goto fail;
                    uint32_t E  = sh_hdr.num_experts;
                    uint32_t sh = sh_hdr.has_shared ? 1u : 0u;
                    if (E == 0u || E != h->num_experts) goto fail;
                    ly.moe_slab_present = true;
                    ly.moe_num_experts  = E;
                    ly.moe_has_shared   = sh;
                    ly.d_moe_slab       = eng->d_qw4_blob + off;

                    std::vector<ScarGpuMoeExpertSlot> slots((size_t)E * 2u);
                    const uint8_t* slab_ptr = host_base + off;
                    const uint8_t* ep_tbl   = slab_ptr + sh_hdr.entries_offset;
                    for (uint32_t ei = 0u; ei < sh_hdr.num_entries; ++ei) {
                        ScarMoeExpertEntry ent;
                        memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                        if (ent.byte_len == 0u || (size_t)ent.rel_offset > blen ||
                            (size_t)ent.byte_len > blen - (size_t)ent.rel_offset) {
                            goto fail;
                        }
                        if (ent.proj_kind == 0u || ent.proj_kind == 1u) {
                            if (ent.expert_id >= E) goto fail;
                            size_t sidx = (size_t)ent.expert_id * 2u + (size_t)ent.proj_kind;
                            if (slots[sidx].gemv.rows != 0u) goto fail;
                            ScarGpuMoeExpertSlot sl = {};
                            if (scar_qw4_validate_and_build_routed_slot(
                                    slab_ptr + (size_t)ent.rel_offset, (size_t)ent.byte_len,
                                    ent.expert_id, ent.proj_kind, h->d_model, 0u, 0u, 0u, ent.rel_offset, vc,
                                    &ly.moe_inter, &sl) != 0) {
                                goto fail;
                            }
                            uint32_t pc = sl.gemv.blocks_per_row << 6;
                            uint32_t nt = scar_core_qw4_gemv_num_tiles(sl.gemv.blocks_per_row, sl.gemv.subflags2d, sl.gemv.fwht_width);
                            if (pc > max_padded_cols) max_padded_cols = pc;
                            if (nt > max_tiles_any)   max_tiles_any   = nt;
                            if (pc > max_moe_padded_cols) max_moe_padded_cols = pc;
                            if (nt > max_moe_tiles_any)   max_moe_tiles_any   = nt;
                            if (ent.proj_kind == 0u) {
                                if (nt > ly.moe_max_tiles_gu)  ly.moe_max_tiles_gu  = nt;
                                if (pc > ly.moe_max_padded_gu) ly.moe_max_padded_gu = pc;
                                if (sl.gemv.scar_rank > ly.moe_max_scar_gu) ly.moe_max_scar_gu = sl.gemv.scar_rank;
                            } else {
                                if (nt > ly.moe_max_tiles_dn)  ly.moe_max_tiles_dn  = nt;
                                if (pc > ly.moe_max_padded_dn) ly.moe_max_padded_dn = pc;
                                if (sl.gemv.scar_rank > ly.moe_max_scar_dn) ly.moe_max_scar_dn = sl.gemv.scar_rank;
                            }
                            slots[sidx] = sl;
                        } else if (sh && ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
                            if (ent.expert_id != E) goto fail;
                            uint32_t sk = ent.proj_kind - 2u;
                            if (ly.moe_sh_mats[sk].present) goto fail;
                            ScarBlockViewV6 sh_bv;
                            ScarGpuBlockGemvParams sh_gp;
                            if (scar_qw4_validate_shared_expert_blob(
                                    slab_ptr + (size_t)ent.rel_offset, (size_t)ent.byte_len,
                                    ent.proj_kind, h->d_model, vc, &ly.moe_sh_inter, &sh_bv, &sh_gp) != 0) {
                                goto fail;
                            }
                            ly.moe_sh_mats[sk].present    = true;
                            ly.moe_sh_mats[sk].is_raw_f16 = false;
                            ly.moe_sh_mats[sk].d_ptr      = ly.d_moe_slab + (size_t)ent.rel_offset;
                            ly.moe_sh_mats[sk].gp         = sh_gp;
                            ly.moe_sh_mats[sk].rows       = sh_bv.rows;
                            ly.moe_sh_mats[sk].cols       = sh_bv.cols;
                            track_gemv_only(ly.moe_sh_mats[sk]);
                        } else {
                            goto fail;
                        }
                    }
                    for (const ScarGpuMoeExpertSlot& sl_chk : slots) {
                        if (sl_chk.gemv.rows == 0u) goto fail;
                    }
                    if (ly.moe_inter == 0u) goto fail;
                    if (sh && (!ly.moe_sh_mats[0].present || !ly.moe_sh_mats[1].present || !ly.moe_sh_mats[2].present)) goto fail;
                    {
                        uint32_t d_al = (uint32_t)SCAR_ALIGN64_U64((uint64_t)h->d_model);
                        uint32_t i_al = (uint32_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter);
                        if (d_al > ly.moe_max_padded_gu) ly.moe_max_padded_gu = d_al;
                        if (i_al > ly.moe_max_padded_dn) ly.moe_max_padded_dn = i_al;
                    }
                    if (ly.moe_inter > max_moe_inter) max_moe_inter = ly.moe_inter;
                    if (ly.moe_sh_inter > max_moe_inter) max_moe_inter = ly.moe_sh_inter;
                    if (max_moe_inter > (UINT32_MAX / 2u)) goto fail;
                    size_t sl_bytes = slots.size() * sizeof(ScarGpuMoeExpertSlot);
                    if (cudaMalloc((void**)&ly.d_moe_slots, sl_bytes) != cudaSuccess ||
                        cudaMemcpyAsync(ly.d_moe_slots, slots.data(), sl_bytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                        cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                        goto fail;
                    }
                    eng->vram_weights_bytes += (uint64_t)sl_bytes;
                    break;
                }
                case SCAR_QW4_SUB_PLE_KEY_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, 0u, 0u, vc, &ly.ple_key_proj) != 0) goto fail;
                    track_mat(ly.ple_key_proj);
                    if (ly.ple_key_proj.cols > max_e_dim) max_e_dim = ly.ple_key_proj.cols;
                    break;
                case SCAR_QW4_SUB_PLE_VALUE_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_cu_bind_mat(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, h->d_model, 0u, vc, &ly.ple_value_proj) != 0) goto fail;
                    track_mat(ly.ple_value_proj); break;
                case SCAR_QW4_SUB_PLE_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &ly.ple_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_KEY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.ple_norm_key) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_QUERY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.ple_norm_query) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_CONV:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.ple_norm_conv) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_MULTIPLIERS:
                case SCAR_QW4_SUB_PLE_HEAD_OFFSETS:
                case SCAR_QW4_SUB_PLE_HEAD_VOCABS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_I64 || td.rows == 0u || td.cols != 1u ||
                        scar_qw4_validate_raw_tensor_bytes(host_base + off, blen, td.rows, 1u, SCAR_QW4_TKIND_RAW_I64) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.hc_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_DOWN:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &ly.hc_attn_down) != 0) goto fail;
                    track_mat(ly.hc_attn_down); break;
                case SCAR_QW4_SUB_HC_ATTN_UP:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &ly.hc_attn_up) != 0) goto fail;
                    track_mat(ly.hc_attn_up); break;
                case SCAR_QW4_SUB_HC_ATTN_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &ly.hc_attn_inject) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, 1u, SCAR_QW4_TKIND_RAW_FP32, &ly.hc_mlp_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_DOWN:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &ly.hc_mlp_down) != 0) goto fail;
                    track_mat(ly.hc_mlp_down); break;
                case SCAR_QW4_SUB_HC_MLP_UP:
                    if (qw4_cu_bind_mat_or_raw_f16(host_base, eng->d_qw4_blob, qw4_mm.byte_len,
                                                   td, 0u, 0u, vc, &ly.hc_mlp_up) != 0) goto fail;
                    track_mat(ly.hc_mlp_up); break;
                case SCAR_QW4_SUB_HC_MLP_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_cu_bind_raw(host_base, eng->d_qw4_blob, qw4_mm.byte_len, off, blen,
                                        td.rows, td.cols, SCAR_QW4_TKIND_RAW_FP16, &ly.hc_mlp_inject) != 0) goto fail;
                    break;
                default:
                    goto fail;
            }
        }

        if (!eng->embed_tokens.present) goto fail;
        if (!eng->lm_head.present) eng->lm_head = eng->embed_tokens;

        /* Ensure weight upload completed before closing host SCARQW41 mmap! */
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) goto fail;
        scar_mmap_close(&qw4_mm);
        qw4_mm_open = false;

        /* 7. Validate per-layer topology & allocate strictly O(1) GPU persistent state */
        uint64_t state_bytes = 0ULL;
        const uint32_t D = h->d_model;
        uint32_t max_sc_kv_out = D;
        uint32_t max_sc_n_kv   = 1u;

        for (uint32_t l = 0u; l < h->num_layers; ++l) {
            Qw4CudaLayer& ly = eng->layers[l];
            {
                int has_hc_i = 0;
                uint32_t r_hc = 0u;
                if (scar_qw4_validate_hc_layer_geom(
                        D, l,
                        ly.hc_attn_norm.present ? 1 : 0,   ly.hc_attn_norm.rows,
                        ly.hc_attn_down.present ? 1 : 0,   ly.hc_attn_down.rows,   ly.hc_attn_down.cols,
                        ly.hc_attn_up.present ? 1 : 0,     ly.hc_attn_up.rows,     ly.hc_attn_up.cols,
                        ly.hc_attn_inject.present ? 1 : 0, ly.hc_attn_inject.rows, ly.hc_attn_inject.cols,
                        ly.hc_mlp_norm.present ? 1 : 0,    ly.hc_mlp_norm.rows,
                        ly.hc_mlp_down.present ? 1 : 0,    ly.hc_mlp_down.rows,    ly.hc_mlp_down.cols,
                        ly.hc_mlp_up.present ? 1 : 0,      ly.hc_mlp_up.rows,      ly.hc_mlp_up.cols,
                        ly.hc_mlp_inject.present ? 1 : 0,  ly.hc_mlp_inject.rows,  ly.hc_mlp_inject.cols,
                        &eng->info.hc_count, &has_hc_i, &r_hc) != 0) {
                    goto fail;
                }
                if (has_hc_i != 0) {
                    ly.has_hc = true;
                    if (r_hc > max_work_dim) max_work_dim = r_hc;
                }
            }

            bool any_qsa = ly.qsa_q.present || ly.qsa_k.present || ly.qsa_v.present ||
                           ly.qsa_o.present || ly.qsa_q_norm.present || ly.qsa_k_norm.present;
            int has_dn_i = 0;
            uint32_t nk = 0u, kd = 0u, vd = 0u;
            if (scar_qw4_validate_dn_layer_geom(
                    any_qsa ? 1 : 0,
                    ly.dn_in_qkv.present ? 1 : 0,  ly.dn_in_qkv.rows,
                    ly.dn_in_z.present ? 1 : 0,    ly.dn_in_z.rows,
                    ly.dn_in_a.present ? 1 : 0,    ly.dn_in_a.rows,
                    ly.dn_in_b.present ? 1 : 0,    ly.dn_in_b.rows,
                    ly.dn_out_proj.present ? 1 : 0,ly.dn_out_proj.cols,
                    ly.dn_conv1d.present ? 1 : 0,  ly.dn_conv1d.rows, ly.dn_conv1d.cols,
                    ly.dn_a_log.present ? 1 : 0,   ly.dn_a_log.rows,
                    ly.dn_dt_bias.present ? 1 : 0, ly.dn_dt_bias.rows,
                    ly.dn_norm.present ? 1 : 0,    ly.dn_norm.rows,
                    &has_dn_i, &nk, &kd, &vd) != 0) {
                goto fail;
            }
            if (has_dn_i != 0) {
                const uint32_t nv      = ly.dn_a_log.rows;
                const uint32_t qkv_tot = ly.dn_in_qkv.rows;
                ly.has_deltanet   = true;
                ly.dn_num_k_heads = nk;
                ly.dn_num_v_heads = nv;
                ly.dn_k_dim       = kd;
                ly.dn_v_dim       = vd;
                ly.dn_conv_k      = ly.dn_conv1d.cols;
                ly.dn_qkv_total   = qkv_tot;

                size_t dn_s_elems = 0u;
                if (scar_checked_mul3_sz((size_t)ly.dn_conv_k, (size_t)qkv_tot, sizeof(float), &ly.dn_conv_bytes) != 0 ||
                    scar_checked_mul3_sz((size_t)nv, (size_t)kd, (size_t)vd, &dn_s_elems) != 0 ||
                    scar_checked_mul_sz(dn_s_elems, sizeof(float), &ly.dn_state_bytes) != 0) {
                    goto fail;
                }
                if (qw4_cu_alloc_zero((void**)&ly.d_dn_conv_ring, ly.dn_conv_bytes, eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_dn_state_s,   ly.dn_state_bytes, eng->stream) != cudaSuccess) {
                    goto fail;
                }
                state_bytes += (uint64_t)ly.dn_conv_bytes + (uint64_t)ly.dn_state_bytes;
                eng->info.deltanet_layers++;
            } else if (any_qsa) {
                if (!ly.qsa_q.present || !ly.qsa_k.present || !ly.qsa_v.present || !ly.qsa_o.present) goto fail;
                uint32_t o_in   = ly.qsa_o.cols;
                uint32_t q_out  = ly.qsa_q.rows;
                uint32_t kv_out = ly.qsa_k.rows;
                uint32_t qnd = ly.qsa_q_norm.present ? ly.qsa_q_norm.rows : 0u;
                uint32_t knd = ly.qsa_k_norm.present ? ly.qsa_k_norm.rows : 0u;
                uint32_t has_gate = 0u, hd = 0u, n_q = 0u, n_kv = 0u, sub_d = 0u, h_kv_sub = 0u;
                if (scar_qw4_validate_qsa_gqa_geom(D, q_out, kv_out, ly.qsa_v.rows, o_in, qnd, knd,
                                                   &has_gate, &hd, &n_q, &n_kv, &sub_d, &h_kv_sub) != 0) {
                    goto fail;
                }
                ly.has_scache   = true;
                ly.qsa_o_in     = o_in;
                ly.qsa_kv_out   = kv_out;
                ly.qsa_has_gate = has_gate;
                ly.qsa_hd       = hd;
                ly.qsa_n_q      = n_q;
                ly.qsa_n_kv     = n_kv;
                ly.qsa_sub_d    = sub_d;
                ly.qsa_h_kv_sub = h_kv_sub;

                if (scar_qw4_calc_scache_layer_sizes(kv_out, n_kv, sub_d, &cfg, 0u, &ly.sc_sizes) != 0) goto fail;
                const ScarQw4ScacheLayerSizes& sz = ly.sc_sizes;
                if (qw4_cu_alloc_zero((void**)&ly.d_sc_w_fast,          sz.w_fast_bytes,        eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_ring_k,          sz.ring_kv_bytes,       eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_ring_v,          sz.ring_kv_bytes,       eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_ring_attn_q15,   sz.ring_aux_bytes,      eng->stream) != cudaSuccess ||
                    (sz.sink_kv_bytes > 0u &&
                     (qw4_cu_alloc_zero((void**)&ly.d_sc_sink_k,        sz.sink_kv_bytes,       eng->stream) != cudaSuccess ||
                      qw4_cu_alloc_zero((void**)&ly.d_sc_sink_v,        sz.sink_kv_bytes,       eng->stream) != cudaSuccess)) ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_k,        sz.biorth_kv_bytes,     eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_knorm,    sz.biorth_knorm_bytes,  eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_v,        sz.biorth_kv_bytes,     eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_sal,      sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_birth,    sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_u_loo,    sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_attn_q15, sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_biorth_ginv,     sz.biorth_ginv_bytes,   eng->stream) != cudaSuccess ||
                    qw4_cu_alloc_zero((void**)&ly.d_sc_meta_buf,        sz.meta_bytes,          eng->stream) != cudaSuccess ||
                    (sz.hier_balls_bytes > 0u &&
                     qw4_cu_alloc_zero((void**)&ly.d_sc_hier_balls,     sz.hier_balls_bytes,    eng->stream) != cudaSuccess)) {
                    goto fail;
                }
                if (qw4_cu_upload_bank_specs_async(ly.d_sc_meta_buf, n_kv,
                                                   (cfg.biorth_buckets > 0u) ? cfg.biorth_buckets : 1u,
                                                   eng->cfg.ring_banks, cfg.num_ring_banks, eng->stream) != cudaSuccess) {
                    goto fail;
                }
                state_bytes += sz.total_layer_bytes;
                if (q_out  > max_work_dim)  max_work_dim  = q_out;
                if (o_in   > max_work_dim)  max_work_dim  = o_in;
                if (kv_out > max_work_dim)  max_work_dim  = kv_out;
                if (kv_out > max_sc_kv_out) max_sc_kv_out = kv_out;
                if (n_kv   > max_sc_n_kv)   max_sc_n_kv   = n_kv;
                eng->info.scache_layers++;
            }

            {
                int has_moe_i = 0;
                const int sh_ready = (ly.moe_sh_mats[0].present &&
                                      ly.moe_sh_mats[1].present &&
                                      ly.moe_sh_mats[2].present) ? 1 : 0;
                if (scar_qw4_validate_moe_layer_geom(
                        ly.moe_gate.present ? 1 : 0, ly.moe_gate.rows,
                        ly.moe_slab_present ? 1 : 0, ly.moe_num_experts, h->moe_top_k,
                        ly.moe_shared_gate.present ? 1 : 0, ly.moe_has_shared != 0u ? 1 : 0, sh_ready,
                        &has_moe_i) != 0) {
                    goto fail;
                }
                if (has_moe_i != 0) {
                    if (ly.d_moe_slab == nullptr || ly.d_moe_slots == nullptr) goto fail;
                    ly.has_moe = true;
                    eng->info.moe_layers++;
                }
            }

            {
                int has_ple_i = 0;
                uint32_t p_rows = 0u;
                if (scar_qw4_validate_ple_layer_geom(
                        D, eng->info.hc_count,
                        ly.ple_key_proj.present ? 1 : 0,   ly.ple_key_proj.rows,   ly.ple_key_proj.cols,
                        ly.ple_value_proj.present ? 1 : 0, ly.ple_value_proj.rows, ly.ple_value_proj.cols,
                        ly.ple_conv1d.present ? 1 : 0,     ly.ple_conv1d.rows,     ly.ple_conv1d.cols,
                        ly.ple_norm_key.present ? 1 : 0,   ly.ple_norm_key.rows,
                        ly.ple_norm_query.present ? 1 : 0, ly.ple_norm_query.rows,
                        ly.ple_norm_conv.present ? 1 : 0,  ly.ple_norm_conv.rows,
                        eng->has_engram ? 1 : 0,
                        eng->has_engram ? &eng->eng_reader.view.hdr : nullptr,
                        &has_ple_i, &p_rows, &ly.ple_conv_k, &ly.ple_conv_dil, &ly.ple_conv_ring_len) != 0) {
                    goto fail;
                }
                if (has_ple_i != 0) {
                    ly.has_ple   = true;
                    eng->any_ple = true;
                    if (ly.ple_conv_ring_len > 0u) {
                        if (scar_checked_mul3_sz((size_t)ly.ple_conv_ring_len, (size_t)p_rows, sizeof(float), &ly.ple_conv_bytes) != 0) goto fail;
                        if (qw4_cu_alloc_zero((void**)&ly.d_ple_conv_ring, ly.ple_conv_bytes, eng->stream) != cudaSuccess) goto fail;
                        state_bytes += (uint64_t)ly.ple_conv_bytes;
                    }
                }
            }
        }

        /* Anchor 3/4-depth SCache layer + fixed O(1) GPU Biorth drain ring */
        eng->uscar_anchor_layer = UINT32_MAX;
        if (eng->info.scache_layers > 0u) {
            const uint32_t anchor_ord = scar_core_qw4_uscar_anchor_sc_ord(eng->info.scache_layers);
            uint32_t cur_ord = 0u;
            for (uint32_t l = 0u; l < h->num_layers; ++l) {
                Qw4CudaLayer& ly = eng->layers[(size_t)l];
                if (!ly.has_scache) continue;
                if (cur_ord == anchor_ord) {
                    eng->uscar_anchor_layer = l;
                    if (eng->has_uscar) {
                        if (scar_qw4_calc_drain_ring_sizes(
                                ly.qsa_n_kv, ly.qsa_hd, 0u,
                                &ly.sc_drain_buf_bytes, &ly.sc_drain_meta_bytes) != 0) {
                            goto fail;
                        }
                        if (qw4_cu_alloc_zero((void**)&ly.d_sc_drain_buf,  ly.sc_drain_buf_bytes,  eng->stream) != cudaSuccess ||
                            qw4_cu_alloc_zero((void**)&ly.d_sc_drain_meta, ly.sc_drain_meta_bytes, eng->stream) != cudaSuccess) {
                            goto fail;
                        }
                        state_bytes += (uint64_t)ly.sc_drain_buf_bytes + (uint64_t)ly.sc_drain_meta_bytes;
                    }
                    break;
                }
                cur_ord++;
            }
        }

        /* Validate root hyper_connection_mixer (FINAL_HC) vs final_norm AFTER hc_count is finalized */
        {
            int has_fhc = 0;
            uint32_t r_fhc = 0u;
            if (scar_qw4_validate_final_hc(
                    D, eng->info.hc_count, eng->final_norm.present ? 1 : 0,
                    eng->final_hc_norm.present ? 1 : 0, eng->final_hc_norm.rows, eng->final_hc_norm.cols,
                    eng->final_hc_down.present ? 1 : 0, eng->final_hc_down.rows, eng->final_hc_down.cols,
                    eng->final_hc_up.present   ? 1 : 0, eng->final_hc_up.rows,   eng->final_hc_up.cols,
                    &has_fhc, &r_fhc) != 0) {
                goto fail;
            }
            eng->has_final_hc = (has_fhc != 0);
            if (eng->has_final_hc) {
                if (r_fhc > max_work_dim) max_work_dim = r_fhc;
                if (4u * D > max_work_dim) max_work_dim = 4u * D;
            }
        }

        /* 8. Allocate fixed GPU global O(1) state, batched scratch, separate double* d_work_sc_L & pinned host staging */
        uint32_t hc_tot = eng->info.hc_count * D;
        eng->h_state_bytes = (size_t)hc_tot * sizeof(float);
        if (qw4_cu_alloc_zero((void**)&eng->d_h_state, eng->h_state_bytes, eng->stream) != cudaSuccess ||
            qw4_cu_alloc_zero((void**)&eng->d_recent_tokens, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), eng->stream) != cudaSuccess) {
            goto fail;
        }
        state_bytes += (uint64_t)eng->h_state_bytes + (uint64_t)(SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
        eng->state_bytes      = state_bytes;
        eng->init_state_bytes = state_bytes;

        eng->gemv_scratch_stride = max_padded_cols;
        eng->gemv_tile_stride    = max_tiles_any;

        const uint32_t B_max = SCAR_QW4_PREFILL_MAX_BATCH;
        const uint32_t k_max = qw4_cu_host_min_u32(qw4_cu_host_max_u32(h->moe_top_k, 1u), (uint32_t)SCAR_MOE_MAX_TOPK);
        const uint32_t assign_max = B_max * k_max;
        const uint32_t E_cap = qw4_cu_host_max_u32(h->num_experts, 1u);

        size_t sz_x_dense = 0u, sz_x_moe = 0u, sz_t_dense = 0u, sz_t_moe = 0u;
        size_t sz_z = 0u, sz_bh = 0u, sz_d = 0u, sz_4d = 0u, sz_wk = 0u, sz_eng = 0u;
        size_t sz_msc = 0u, sz_mgu = 0u, sz_mact = 0u, sz_mout = 0u;
        size_t sc_work_bytes = 0u, sc_bmax_sq = 0u, sc_L_bytes = 0u;
        size_t sc_rec_sc_bytes = 0u, sc_rec_nz_bytes = 0u;
        uint32_t max_sc_n_q = 1u;
        bool has_any_scache = false;
        for (const Qw4CudaLayer& ly : eng->layers) {
            if (ly.has_scache) {
                has_any_scache = true;
                if (ly.qsa_n_q > max_sc_n_q) max_sc_n_q = ly.qsa_n_q;
            }
        }
        const uint32_t sc_kb     = (cfg.biorth_buckets > 0u) ? cfg.biorth_buckets : 1u;
        const uint32_t sc_bsub   = (cfg.biorth_slots > 0u) ? (cfg.biorth_slots / sc_kb) : 0u;
        const size_t   sc_jstr   = (size_t)cfg.ring_len + (size_t)cfg.sink_len + (size_t)cfg.biorth_slots;
        const size_t   sc_rec_nq = has_any_scache ? (size_t)max_sc_n_q : 0u;
        if (scar_checked_mul3_sz((size_t)B_max,      (size_t)max_padded_cols,      sizeof(float),   &sz_x_dense) != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, (size_t)max_moe_padded_cols,  sizeof(float),   &sz_x_moe)   != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)max_tiles_any,        sizeof(int32_t), &sz_t_dense) != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, (size_t)max_moe_tiles_any,    sizeof(int32_t), &sz_t_moe)   != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, 64u,                          sizeof(float),   &sz_z)       != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)hc_tot,               sizeof(float),   &sz_bh)      != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)D,                    sizeof(float),   &sz_d)       != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)(4u * D),             sizeof(float),   &sz_4d)      != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)max_work_dim,         sizeof(float),   &sz_wk)      != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)max_e_dim,            sizeof(float),   &sz_eng)     != 0 ||
            scar_checked_mul3_sz((size_t)B_max,      (size_t)E_cap,                sizeof(float),   &sz_msc)     != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, (size_t)(2u * max_moe_inter), sizeof(float),   &sz_mgu)     != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, (size_t)max_moe_inter,        sizeof(float),   &sz_mact)    != 0 ||
            scar_checked_mul3_sz((size_t)assign_max, (size_t)D,                    sizeof(float),   &sz_mout)    != 0 ||
            scar_qw4_calc_work_sc_bytes(D, max_sc_kv_out, max_sc_n_kv, sc_kb, sc_bsub, 0, 0, &sc_work_bytes) != 0 ||
            scar_checked_mul_sz((size_t)sc_bsub, (size_t)sc_bsub, &sc_bmax_sq) != 0 ||
            scar_checked_mul3_sz((size_t)max_sc_n_kv, sc_bmax_sq, sizeof(double), &sc_L_bytes) != 0 ||
            scar_checked_mul3_sz(sc_rec_nq, sc_jstr, sizeof(float), &sc_rec_sc_bytes) != 0 ||
            scar_checked_mul3_sz(sc_rec_nq, sc_jstr, sizeof(uint16_t), &sc_rec_nz_bytes) != 0) {
            goto fail;
        }
        static_assert(SCAR_TWISTED_E8_XROT_TOTAL_PLANES * SCAR_MOE_MAX_TOPK <= SCAR_QW4_PREFILL_MAX_BATCH,
                      "d_x_rot prefill capacity must cover 5 * SCAR_MOE_MAX_TOPK Twisted-E8 / HOLO4_E8H decode planes");
        const size_t sz_x_buf = (sz_x_dense > sz_x_moe) ? sz_x_dense : sz_x_moe;
        const size_t sz_t_buf = (sz_t_dense > sz_t_moe) ? sz_t_dense : sz_t_moe;

        if (cudaMalloc((void**)&eng->d_batch_h_state,   sz_bh) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_x_col_m,         sz_x_buf) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_x_col_e,         sz_x_buf) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_x_rot,           sz_x_buf) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_tile_e,          sz_t_buf) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_z_scar,          sz_z) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_z_e,             sz_z) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_x_in,            sz_d) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_x_norm,          sz_d) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_sub_out,         sz_d) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_h_tmp,           sz_4d) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_hc_inj,          (size_t)B_max * 4u * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_a,          sz_wk) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_b,          sz_wk) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_c,          sz_wk) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_d,          sz_wk) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_e,          sz_wk) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_sc,         sc_work_bytes) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_work_sc_L,       (sc_L_bytes > 0u) ? sc_L_bytes : sizeof(double)) != cudaSuccess ||
            (sc_rec_sc_bytes > 0u && cudaMalloc((void**)&eng->d_sc_recall_scores, sc_rec_sc_bytes) != cudaSuccess) ||
            (sc_rec_nz_bytes > 0u && cudaMalloc((void**)&eng->d_sc_recall_nz,     sc_rec_nz_bytes) != cudaSuccess) ||
            cudaMalloc((void**)&eng->d_uscar_tmp,       sz_d) != cudaSuccess ||
            qw4_cu_alloc_zero((void**)&eng->d_uscar_hits, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t), eng->stream) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_engram_cat,      sz_eng) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_scores,      sz_msc) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_topk_ids,    (size_t)B_max * (size_t)SCAR_MOE_MAX_TOPK * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_topk_w,      (size_t)B_max * (size_t)SCAR_MOE_MAX_TOPK * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_sh_gate,     (size_t)B_max * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_gu,          sz_mgu) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_act,         sz_mact) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_exp_out,     sz_mout) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_sh_out,      sz_d) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_chunks,      (size_t)SCAR_QW4_MOE_MAX_ASSIGN * sizeof(ScarGpuMoeGemmChunk)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_assign_eid,  (size_t)SCAR_QW4_MOE_MAX_ASSIGN * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_assign_tok,  (size_t)SCAR_QW4_MOE_MAX_ASSIGN * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_assign_dst,  (size_t)SCAR_QW4_MOE_MAX_ASSIGN * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_moe_meta,        2u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_logits,          (size_t)h->vocab_size * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_logits_work,     (size_t)h->vocab_size * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_probs_work,      (size_t)h->vocab_size * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_sample_meta,     (size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_tg_fin,     (size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_tg_zmax,    (size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_tg_top8,    (size_t)SCAR_QW4_SAMP_NUM_TGS * (size_t)SCAR_CAP_MARGIN_TOP_K * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_tg_t8cnt,   (size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_cand_cnt,   sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_cand_idx,   (size_t)SCAR_QW4_SAMP_MAX_CANDS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc((void**)&eng->d_samp_cand_val,   (size_t)SCAR_QW4_SAMP_MAX_CANDS * sizeof(float)) != cudaSuccess) {
            goto fail;
        }

        const size_t n_sc_pin = (eng->info.scache_layers > 0u) ? (size_t)eng->info.scache_layers : 1u;
        if (cudaHostAlloc((void**)&eng->h_pin_recent,        SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&eng->h_pin_engram_cat[0], sz_eng,                                      cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&eng->h_pin_engram_cat[1], sz_eng,                                      cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->engram_h2d_ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->engram_h2d_ev[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaHostAlloc((void**)&eng->h_pin_sample_meta,   (size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&eng->h_pin_uscar_hits,    SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t),    cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&eng->h_pin_sc_innov,      n_sc_pin * sizeof(uint32_t),                 cudaHostAllocDefault) != cudaSuccess) {
            goto fail;
        }
        memset(eng->h_pin_recent, 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
        memset(eng->h_pin_sample_meta, 0, (size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t));
        memset(eng->h_pin_uscar_hits, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t));
        memset(eng->h_pin_sc_innov, 0, n_sc_pin * sizeof(uint32_t));

        uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
            eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, h->vocab_size);
        eng->ple_tok_hist[0] = ple_pad_id;
        eng->ple_tok_hist[1] = ple_pad_id;
        eng->ple_tok_hist[2] = ple_pad_id;

        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) goto fail;
        size_t post_free = 0u, post_total = 0u;
        if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess) {
            eng->vram_free_open  = (uint64_t)post_free;
            eng->vram_total_open = (uint64_t)post_total;
        }
    }

    *out_eng = eng;
    return 0;

fail:
    /* Sync & destroy GPU stream BEFORE unmapping host weight file (prevents async H2D DMA use-after-unmap!) */
    scar_qw4_cuda_close(eng);
    if (qw4_mm_open) scar_mmap_close(&qw4_mm);
    return -1;
}

void scar_qw4_cuda_close(ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return;
    if (eng->stream != nullptr) {
        (void)cudaStreamSynchronize(eng->stream);
    }
    for (Qw4CudaLayer& ly : eng->layers) {
        if (ly.d_dn_conv_ring)       (void)cudaFree(ly.d_dn_conv_ring);
        if (ly.d_dn_state_s)         (void)cudaFree(ly.d_dn_state_s);
        if (ly.d_sc_w_fast)          (void)cudaFree(ly.d_sc_w_fast);
        if (ly.d_sc_ring_k)          (void)cudaFree(ly.d_sc_ring_k);
        if (ly.d_sc_ring_v)          (void)cudaFree(ly.d_sc_ring_v);
        if (ly.d_sc_ring_attn_q15)   (void)cudaFree(ly.d_sc_ring_attn_q15);
        if (ly.d_sc_sink_k)          (void)cudaFree(ly.d_sc_sink_k);
        if (ly.d_sc_sink_v)          (void)cudaFree(ly.d_sc_sink_v);
        if (ly.d_sc_biorth_k)        (void)cudaFree(ly.d_sc_biorth_k);
        if (ly.d_sc_biorth_knorm)    (void)cudaFree(ly.d_sc_biorth_knorm);
        if (ly.d_sc_biorth_v)        (void)cudaFree(ly.d_sc_biorth_v);
        if (ly.d_sc_biorth_sal)      (void)cudaFree(ly.d_sc_biorth_sal);
        if (ly.d_sc_biorth_birth)    (void)cudaFree(ly.d_sc_biorth_birth);
        if (ly.d_sc_biorth_u_loo)    (void)cudaFree(ly.d_sc_biorth_u_loo);
        if (ly.d_sc_biorth_attn_q15) (void)cudaFree(ly.d_sc_biorth_attn_q15);
        if (ly.d_sc_biorth_ginv)     (void)cudaFree(ly.d_sc_biorth_ginv);
        if (ly.d_sc_meta_buf)        (void)cudaFree(ly.d_sc_meta_buf);
        if (ly.d_sc_drain_buf)       (void)cudaFree(ly.d_sc_drain_buf);
        if (ly.d_sc_drain_meta)      (void)cudaFree(ly.d_sc_drain_meta);
        if (ly.d_sc_hier_balls)      (void)cudaFree(ly.d_sc_hier_balls);
        if (ly.d_moe_slots)          (void)cudaFree(ly.d_moe_slots);
        if (ly.d_ple_conv_ring)      (void)cudaFree(ly.d_ple_conv_ring);
    }
    eng->layers.clear();

    if (eng->d_qw4_blob)       (void)cudaFree(eng->d_qw4_blob);
    if (eng->d_uscar_buf)      (void)cudaFree(eng->d_uscar_buf);
    if (eng->d_e8_lut)         (void)cudaFree(eng->d_e8_lut);
    if (eng->d_d4_lut)         (void)cudaFree(eng->d_d4_lut);
    if (eng->d_e8h10_lut)      (void)cudaFree(eng->d_e8h10_lut);
    if (eng->d_signs64)        (void)cudaFree(eng->d_signs64);
    if (eng->d_dummy)          (void)cudaFree(eng->d_dummy);
    if (eng->d_h_state)        (void)cudaFree(eng->d_h_state);
    if (eng->d_recent_tokens)  (void)cudaFree(eng->d_recent_tokens);
    if (eng->d_batch_h_state)  (void)cudaFree(eng->d_batch_h_state);
    if (eng->d_x_col_m)        (void)cudaFree(eng->d_x_col_m);
    if (eng->d_x_col_e)        (void)cudaFree(eng->d_x_col_e);
    if (eng->d_x_rot)          (void)cudaFree(eng->d_x_rot);
    if (eng->d_tile_e)         (void)cudaFree(eng->d_tile_e);
    if (eng->d_z_scar)         (void)cudaFree(eng->d_z_scar);
    if (eng->d_z_e)            (void)cudaFree(eng->d_z_e);
    if (eng->d_x_in)           (void)cudaFree(eng->d_x_in);
    if (eng->d_x_norm)         (void)cudaFree(eng->d_x_norm);
    if (eng->d_sub_out)        (void)cudaFree(eng->d_sub_out);
    if (eng->d_h_tmp)          (void)cudaFree(eng->d_h_tmp);
    if (eng->d_hc_inj)         (void)cudaFree(eng->d_hc_inj);
    if (eng->d_work_a)         (void)cudaFree(eng->d_work_a);
    if (eng->d_work_b)         (void)cudaFree(eng->d_work_b);
    if (eng->d_work_c)         (void)cudaFree(eng->d_work_c);
    if (eng->d_work_d)         (void)cudaFree(eng->d_work_d);
    if (eng->d_work_e)         (void)cudaFree(eng->d_work_e);
    if (eng->d_work_sc)          (void)cudaFree(eng->d_work_sc);
    if (eng->d_work_sc_L)        (void)cudaFree(eng->d_work_sc_L);
    if (eng->d_sc_recall_scores) (void)cudaFree(eng->d_sc_recall_scores);
    if (eng->d_sc_recall_nz)     (void)cudaFree(eng->d_sc_recall_nz);
    if (eng->d_cal_gu_me)        (void)cudaFree(eng->d_cal_gu_me);
    if (eng->d_cal_exp_me)       (void)cudaFree(eng->d_cal_exp_me);
    if (eng->d_uscar_tmp)      (void)cudaFree(eng->d_uscar_tmp);
    if (eng->d_uscar_hits)     (void)cudaFree(eng->d_uscar_hits);
    if (eng->d_engram_cat)     (void)cudaFree(eng->d_engram_cat);
    if (eng->d_moe_scores)     (void)cudaFree(eng->d_moe_scores);
    if (eng->d_moe_topk_ids)   (void)cudaFree(eng->d_moe_topk_ids);
    if (eng->d_moe_topk_w)     (void)cudaFree(eng->d_moe_topk_w);
    if (eng->d_moe_sh_gate)    (void)cudaFree(eng->d_moe_sh_gate);
    if (eng->d_moe_gu)         (void)cudaFree(eng->d_moe_gu);
    if (eng->d_moe_act)        (void)cudaFree(eng->d_moe_act);
    if (eng->d_moe_exp_out)    (void)cudaFree(eng->d_moe_exp_out);
    if (eng->d_moe_sh_out)     (void)cudaFree(eng->d_moe_sh_out);
    if (eng->d_moe_chunks)     (void)cudaFree(eng->d_moe_chunks);
    if (eng->d_moe_assign_eid) (void)cudaFree(eng->d_moe_assign_eid);
    if (eng->d_moe_assign_tok) (void)cudaFree(eng->d_moe_assign_tok);
    if (eng->d_moe_assign_dst) (void)cudaFree(eng->d_moe_assign_dst);
    if (eng->d_moe_meta)       (void)cudaFree(eng->d_moe_meta);
    if (eng->d_logits)         (void)cudaFree(eng->d_logits);
    if (eng->d_logits_work)    (void)cudaFree(eng->d_logits_work);
    if (eng->d_probs_work)     (void)cudaFree(eng->d_probs_work);
    if (eng->d_sample_meta)    (void)cudaFree(eng->d_sample_meta);
    if (eng->d_samp_tg_fin)    (void)cudaFree(eng->d_samp_tg_fin);
    if (eng->d_samp_tg_zmax)   (void)cudaFree(eng->d_samp_tg_zmax);
    if (eng->d_samp_tg_top8)   (void)cudaFree(eng->d_samp_tg_top8);
    if (eng->d_samp_tg_t8cnt)  (void)cudaFree(eng->d_samp_tg_t8cnt);
    if (eng->d_samp_cand_cnt)  (void)cudaFree(eng->d_samp_cand_cnt);
    if (eng->d_samp_cand_idx)  (void)cudaFree(eng->d_samp_cand_idx);
    if (eng->d_samp_cand_val)  (void)cudaFree(eng->d_samp_cand_val);

    if (eng->engram_h2d_ev[0])    (void)cudaEventDestroy(eng->engram_h2d_ev[0]);
    if (eng->engram_h2d_ev[1])    (void)cudaEventDestroy(eng->engram_h2d_ev[1]);
    if (eng->h_pin_recent)        (void)cudaFreeHost(eng->h_pin_recent);
    if (eng->h_pin_engram_cat[0]) (void)cudaFreeHost(eng->h_pin_engram_cat[0]);
    if (eng->h_pin_engram_cat[1]) (void)cudaFreeHost(eng->h_pin_engram_cat[1]);
    if (eng->h_pin_sample_meta)   (void)cudaFreeHost(eng->h_pin_sample_meta);
    if (eng->h_pin_uscar_hits)    (void)cudaFreeHost(eng->h_pin_uscar_hits);
    if (eng->h_pin_sc_innov)      (void)cudaFreeHost(eng->h_pin_sc_innov);
    if (eng->stream)              (void)cudaStreamDestroy(eng->stream);

    scar_mmap_close(&eng->uscar_rw_mm);
    scar_mmap_close(&eng->bpe_mm);
    scar_engram_reader_close(&eng->eng_reader);
    delete eng;
}

int scar_qw4_cuda_reset_state(ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return -1;
    if (eng->uscar_poisoned) {
        if (qw4_cu_sync_full_uscar_h2d(eng) != cudaSuccess) {
            return -1;
        }
        eng->uscar_poisoned = false;
    }
    for (Qw4CudaLayer& ly : eng->layers) {
        if ((ly.d_dn_conv_ring && cudaMemsetAsync(ly.d_dn_conv_ring, 0, ly.dn_conv_bytes, eng->stream) != cudaSuccess) ||
            (ly.d_dn_state_s   && cudaMemsetAsync(ly.d_dn_state_s,   0, ly.dn_state_bytes, eng->stream) != cudaSuccess)) {
            eng->state_poisoned = true;
            return -1;
        }
        ly.dn_conv_pos = 0u;
        if (ly.has_scache) {
            const ScarQw4ScacheLayerSizes& sz = ly.sc_sizes;
            if (cudaMemsetAsync(ly.d_sc_w_fast,          0, sz.w_fast_bytes,        eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_ring_k,          0, sz.ring_kv_bytes,       eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_ring_v,          0, sz.ring_kv_bytes,       eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_ring_attn_q15,   0, sz.ring_aux_bytes,      eng->stream) != cudaSuccess ||
                (ly.d_sc_sink_k && cudaMemsetAsync(ly.d_sc_sink_k, 0, sz.sink_kv_bytes, eng->stream) != cudaSuccess) ||
                (ly.d_sc_sink_v && cudaMemsetAsync(ly.d_sc_sink_v, 0, sz.sink_kv_bytes, eng->stream) != cudaSuccess) ||
                cudaMemsetAsync(ly.d_sc_biorth_k,        0, sz.biorth_kv_bytes,     eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_knorm,    0, sz.biorth_knorm_bytes,  eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_v,        0, sz.biorth_kv_bytes,     eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_sal,      0, sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_birth,    0, sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_u_loo,    0, sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_attn_q15, 0, sz.biorth_scalar_bytes, eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_biorth_ginv,     0, sz.biorth_ginv_bytes,   eng->stream) != cudaSuccess ||
                cudaMemsetAsync(ly.d_sc_meta_buf,        0, sz.meta_bytes,          eng->stream) != cudaSuccess ||
                (ly.d_sc_hier_balls && cudaMemsetAsync(ly.d_sc_hier_balls, 0, sz.hier_balls_bytes, eng->stream) != cudaSuccess)) {
                eng->state_poisoned = true;
                return -1;
            }
            if (qw4_cu_upload_bank_specs_async(ly.d_sc_meta_buf, ly.qsa_n_kv,
                                               (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u,
                                               eng->cfg.ring_banks, eng->cfg.num_ring_banks, eng->stream) != cudaSuccess) {
                eng->state_poisoned = true;
                return -1;
            }
        }
        if (ly.d_ple_conv_ring && cudaMemsetAsync(ly.d_ple_conv_ring, 0, ly.ple_conv_bytes, eng->stream) != cudaSuccess) {
            eng->state_poisoned = true;
            return -1;
        }
        ly.ple_conv_pos = 0u;
    }
    if (qw4_cu_clear_drain_ring_async(eng) != cudaSuccess ||
        cudaMemsetAsync(eng->d_h_state, 0, eng->h_state_bytes, eng->stream) != cudaSuccess ||
        cudaMemsetAsync(eng->d_recent_tokens, 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), eng->stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        eng->state_poisoned = true;
        return -1;
    }
    memset(eng->h_pin_recent, 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
    eng->recent_pos = 0u;
    eng->recent_len = 0u;
    uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, eng->info.vocab_size);
    eng->ple_tok_hist[0] = ple_pad_id;
    eng->ple_tok_hist[1] = ple_pad_id;
    eng->ple_tok_hist[2] = ple_pad_id;
    eng->step_idx = 0ULL;
    memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
    eng->state_poisoned = false;
    return 0;
}

int scar_qw4_cuda_clear_recent_tokens(ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return -1;
    if (cudaMemsetAsync(eng->d_recent_tokens, 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), eng->stream) != cudaSuccess) {
        return -1;
    }
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        eng->state_poisoned = true;
        return -1;
    }
    memset(eng->h_pin_recent, 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
    eng->recent_pos = 0u;
    eng->recent_len = 0u;
    return 0;
}

int scar_qw4_cuda_bank_clear_mask(ScarQw4CudaEngine* eng, uint32_t bank_mask) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_clear_mask(bank_mask, nb) != 0) return -1;
    if (bank_mask == 0u) return 0;
    const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
    for (const Qw4CudaLayer& ly : eng->layers) {
        if (!ly.has_scache || ly.d_sc_ring_k == nullptr || ly.d_sc_meta_buf == nullptr) continue;
        ScarGpuQw4ScacheParams sp = {};
        sp.kv_in_dim       = ly.qsa_kv_out;
        sp.head_dim        = ly.qsa_hd;
        sp.ring_len        = eng->cfg.ring_len;
        sp.n_kv_heads      = ly.qsa_n_kv;
        sp.bank_cfg        = scar_core_qw4_pack_bank_cfg(nb, 0u, 0xFFu, kb);
        sp.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(eng->cfg.ring_fp16, has_tag, eng->cfg.ring_elastic, bank_mask);
        sp.hier_block_sz   = (eng->info.hier_prune != 0u && ly.d_sc_hier_balls != nullptr) ? SCAR_QW4_HIER_BLOCK_SIZE : 0u;
        k_qw4_scache_bank_clear<<<1u, 256u, 0, eng->stream>>>(
            sp, ly.d_sc_ring_k, ly.d_sc_ring_v, ly.d_sc_ring_attn_q15, ly.d_sc_meta_buf, ly.d_sc_hier_balls);
    }
    if (cudaGetLastError() != cudaSuccess) {
        eng->state_poisoned = true;
        return -1;
    }
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((bank_mask & (1u << b)) != 0u) eng->bank_write_tags[b] = 0u;
    }
    return 0;
}

int scar_qw4_cuda_bank_set_tag(
    ScarQw4CudaEngine* eng,
    uint32_t bank,
    uint32_t tag,
    int supersede_before
) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_set_tag(bank, tag, supersede_before, nb, eng->cfg.ring_banks) != 0) return -1;
    if (supersede_before != 0) {
        const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
        const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
        for (const Qw4CudaLayer& ly : eng->layers) {
            if (!ly.has_scache || ly.d_sc_ring_k == nullptr || ly.d_sc_meta_buf == nullptr) continue;
            ScarGpuQw4ScacheParams sp = {};
            sp.kv_in_dim       = ly.qsa_kv_out;
            sp.head_dim        = ly.qsa_hd;
            sp.ring_len        = eng->cfg.ring_len;
            sp.n_kv_heads      = ly.qsa_n_kv;
            sp.bank_cfg        = scar_core_qw4_pack_bank_cfg(nb, bank, 0xFFu, kb);
            sp.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(eng->cfg.ring_fp16, has_tag, eng->cfg.ring_elastic, 0u);
            sp.write_tag       = tag;
            sp.hier_block_sz   = (eng->info.hier_prune != 0u && ly.d_sc_hier_balls != nullptr) ? SCAR_QW4_HIER_BLOCK_SIZE : 0u;
            k_qw4_scache_bank_compact_tag<<<1u, 256u, 0, eng->stream>>>(
                sp, ly.d_sc_ring_k, ly.d_sc_ring_v, ly.d_sc_ring_attn_q15, ly.d_sc_meta_buf, ly.d_sc_hier_balls);
        }
        if (cudaGetLastError() != cudaSuccess) {
            eng->state_poisoned = true;
            return -1;
        }
    }
    eng->bank_write_tags[bank] = tag;
    return 0;
}

int scar_qw4_cuda_get_info(const ScarQw4CudaEngine* eng, ScarQw4ModelInfo* out_info) {
    if (eng == nullptr || out_info == nullptr) return -1;
    *out_info = eng->info;
    return 0;
}

uint64_t scar_qw4_cuda_state_bytes(const ScarQw4CudaEngine* eng) {
    return (eng != nullptr) ? eng->state_bytes : 0ULL;
}

int scar_qw4_cuda_get_stats(const ScarQw4CudaEngine* eng, ScarQw4CudaStats* out_stats) {
    if (eng == nullptr || out_stats == nullptr) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->device_id          = eng->device_id;
    out_stats->cc_major           = eng->cc_major;
    out_stats->cc_minor           = eng->cc_minor;
    out_stats->file_bytes         = eng->file_bytes;
    out_stats->vram_weights_bytes = eng->vram_weights_bytes;
    out_stats->vram_state_bytes   = eng->state_bytes;
    out_stats->vram_free_bytes    = eng->vram_free_open;
    out_stats->vram_total_bytes   = eng->vram_total_open;
    return 0;
}

const ScarBpeView* scar_qw4_cuda_get_bpe(const ScarQw4CudaEngine* eng) {
    return (eng != nullptr && eng->has_bpe) ? &eng->bpe_view : nullptr;
}

int scar_qw4_cuda_set_readout_params(
    ScarQw4CudaEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
) {
    if (eng == nullptr) return -1;
    if (scar_qw4_validate_readout_params(inv_temp, vacuum_kappa, anti_loop_pen) != 0) return -1;
    eng->cfg.inv_temp      = inv_temp;
    eng->cfg.vacuum_kappa  = vacuum_kappa;
    eng->cfg.anti_loop_pen = anti_loop_pen;
    return 0;
}

int scar_qw4_cuda_step_token_ex(
    ScarQw4CudaEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned || token_id >= eng->info.vocab_size ||
        eng->step_idx >= SCAR_QW4_STATE_MAX_STEP_IDX) {
        return -1;
    }
    if (scar_qw4_validate_step_flags_ex(step_flags, eng->cfg.num_ring_banks, out_logits_opt) != 0) return -1;

    const bool skip_readout = ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u);
    const bool mute_uscar   = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;

    uint32_t step_ple_hist[3], commit_ple_hist[3];
    scar_qw4_ple_step_hist(
        eng->ple_tok_hist, token_id,
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, V,
        step_ple_hist, commit_ple_hist);

    if (eng->has_engram && eng->any_ple) {
        if (scar_qw4_decode_engram_reader_step_f32(&eng->eng_reader, step_ple_hist, eng->h_pin_engram_cat[0]) != 0) {
            return -1;
        }
        size_t e_bytes = (size_t)eng->eng_reader.view.hdr.num_heads * (size_t)eng->eng_reader.view.hdr.row_dim * sizeof(float);
        if (cudaMemcpyAsync(eng->d_engram_cat, eng->h_pin_engram_cat[0], e_bytes,
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return -1;
        }
    }

    const uint32_t old_recent_pos = eng->recent_pos;
    const uint32_t old_recent_len = eng->recent_len;
    const uint32_t old_recent_val = eng->h_pin_recent[eng->recent_pos];
    eng->h_pin_recent[eng->recent_pos] = token_id;
    eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
    if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;

    bool rec_h2d_ok = (cudaMemcpyAsync(eng->d_recent_tokens, eng->h_pin_recent,
                                       SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) == cudaSuccess);
    if (!rec_h2d_ok ||
        cudaMemsetAsync(eng->d_uscar_hits, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t), eng->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(eng->stream);
        eng->h_pin_recent[old_recent_pos] = old_recent_val;
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        if (rec_h2d_ok) eng->state_poisoned = true;
        return -1;
    }

    /* 1. O(1) embed_tokens decode into d_h_state[hc_count * D] (RAW_FP16 or SC2D_BLOB) */
    {
        Qw4BatchTokIds dummy_toks = {};
        qw4_cu_launch_embed_lookup(eng, 0u, token_id, dummy_toks, 1u, eng->d_h_state);
    }

    /* 2. All layers on the SINGLE non-blocking stream (100% Zero-Sync!) */
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CudaLayer& ly = eng->layers[l];

        if (ly.has_ple) {
            qw4_cu_launch_block_gemv(eng, ly.ple_key_proj, eng->d_engram_cat, eng->d_work_b);
            qw4_cu_launch_block_gemv(eng, ly.ple_value_proj, eng->d_engram_cat, eng->d_work_c);
            ScarGpuEngramFuseParams fp = {};
            fp.d_model       = D;
            fp.hc_count      = eng->info.hc_count;
            fp.conv_kernel   = ly.ple_conv_k;
            fp.conv_pos      = ly.ple_conv_pos;
            fp.e_dim         = ly.ple_key_proj.rows;
            fp.batch_size    = 1u;
            fp.flags         = (ly.ple_conv_k > 0u ? SCAR_QW4_ENGRAM_FLAG_HAS_CONV : 0u) |
                               (ly.ple_norm_key.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY : 0u) |
                               (ly.ple_norm_query.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY : 0u) |
                               (ly.ple_norm_conv.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV : 0u);
            fp.conv_dilation = (ly.ple_conv_k > 0u && ly.ple_conv_dil > 0u) ? ly.ple_conv_dil : 1u;
            k_qw4_engram_fuse<<<1u, 256u, 0, eng->stream>>>(
                fp, eng->d_work_b, eng->d_work_c,
                ly.ple_norm_key.present   ? (const float*)ly.ple_norm_key.d_ptr   : (const float*)eng->d_dummy,
                (ly.ple_conv_k > 0u)      ? (const uint16_t*)ly.ple_conv1d.d_ptr  : (const uint16_t*)eng->d_dummy,
                (ly.ple_conv_k > 0u)      ? ly.d_ple_conv_ring                    : (float*)eng->d_dummy,
                eng->d_h_state,
                ly.ple_norm_query.present ? (const float*)ly.ple_norm_query.d_ptr : (const float*)eng->d_dummy,
                ly.ple_norm_conv.present  ? (const float*)ly.ple_norm_conv.d_ptr  : (const float*)eng->d_dummy,
                eng->d_work_a);
        }

        if (ly.has_deltanet || ly.has_scache) {
            const float* sub_in = eng->d_h_state;
            if (ly.has_hc) {
                qw4_cu_launch_hc_mix_input(eng, eng->d_h_state, ly.hc_attn_norm, ly.hc_attn_down,
                                           ly.hc_attn_up, &ly.hc_attn_inject, eng->d_x_in, eng->d_hc_inj, 1u);
                sub_in = eng->d_x_in;
            }
            const float* norm_in = sub_in;
            if (ly.input_norm.present) {
                qw4_cu_launch_rms_2e(eng, sub_in, &ly.input_norm, 1u, D, 0u, 1u, eng->d_x_norm, 1u);
                norm_in = eng->d_x_norm;
            }

            if (ly.has_deltanet) {
                qw4_cu_launch_block_gemv(eng, ly.dn_in_qkv, norm_in, eng->d_work_a);
                if (ly.dn_in_z.present) qw4_cu_launch_block_gemv(eng, ly.dn_in_z, norm_in, eng->d_work_b);
                qw4_cu_launch_block_gemv(eng, ly.dn_in_a, norm_in, eng->d_work_c);
                qw4_cu_launch_block_gemv(eng, ly.dn_in_b, norm_in, eng->d_work_d);

                ScarGpuDeltaNetStepParams dp = {};
                dp.d_model     = D;
                dp.num_k_heads = ly.dn_num_k_heads;
                dp.num_v_heads = ly.dn_num_v_heads;
                dp.k_head_dim  = ly.dn_k_dim;
                dp.v_head_dim  = ly.dn_v_dim;
                dp.conv_kernel = ly.dn_conv_k;
                dp.conv_pos    = ly.dn_conv_pos;
                dp.batch_size  = 1u;
                dp.has_norm    = ly.dn_norm.present ? 1u : 0u;
                dp.has_z_gate  = ly.dn_in_z.present ? 1u : 0u;

                k_qw4_deltanet_conv<<<(ly.dn_qkv_total + 127u) / 128u, 128u, 0, eng->stream>>>(
                    dp, eng->d_work_a, (const uint16_t*)ly.dn_conv1d.d_ptr, ly.d_dn_conv_ring, eng->d_work_e);
                k_qw4_deltanet_recur<<<ly.dn_num_v_heads, 128u, 0, eng->stream>>>(
                    dp, eng->d_work_e,
                    ly.dn_in_z.present ? eng->d_work_b : (const float*)eng->d_dummy,
                    eng->d_work_c, eng->d_work_d,
                    (const float*)ly.dn_a_log.d_ptr, (const float*)ly.dn_dt_bias.d_ptr,
                    ly.dn_norm.present ? (const float*)ly.dn_norm.d_ptr : (const float*)eng->d_dummy,
                    ly.d_dn_state_s, eng->d_work_a);
                qw4_cu_launch_block_gemv(eng, ly.dn_out_proj, eng->d_work_a, eng->d_sub_out);
            } else {
                if (ly.qsa_has_gate != 0u) {
                    qw4_cu_launch_block_gemv(eng, ly.qsa_q, norm_in, eng->d_work_e);
                    ScarGpuQw4ElemParams dep = {};
                    dep.dim       = ly.qsa_o_in;
                    dep.group_dim = ly.qsa_hd;
                    dep.mode      = SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE;
                    k_qw4_elem_op<<<(ly.qsa_o_in + 255u) / 256u, 256u, 0, eng->stream>>>(
                        dep, eng->d_work_e, nullptr, nullptr, eng->d_work_a, nullptr, nullptr);
                } else {
                    qw4_cu_launch_block_gemv(eng, ly.qsa_q, norm_in, eng->d_work_a);
                }
                qw4_cu_launch_block_gemv(eng, ly.qsa_k, norm_in, eng->d_work_b);
                qw4_cu_launch_block_gemv(eng, ly.qsa_v, norm_in, eng->d_work_c);

                const bool is_anc = (l == eng->uscar_anchor_layer);
                qw4_cu_launch_scache_step(eng, ly, eng->step_idx, step_flags, is_anc, mute_uscar,
                                          eng->d_work_a, eng->d_work_b, eng->d_work_c, eng->d_work_e,
                                          eng->d_uscar_tmp, 1u, eng->d_uscar_hits);

                ScarGpuQw4ElemParams fep = {};
                fep.dim       = ly.qsa_o_in;
                fep.group_dim = D;
                fep.mode      = SCAR_QW4_ELEM_MODE_SCACHE_FINISH;
                fep.aux0      = (eng->has_uscar && is_anc && !mute_uscar) ? 1u : 0u;
                fep.aux1      = ly.qsa_has_gate;
                k_qw4_elem_op<<<(ly.qsa_o_in + 255u) / 256u, 256u, 0, eng->stream>>>(
                    fep, eng->d_work_e, eng->d_uscar_tmp, eng->d_work_a, eng->d_work_d, nullptr, nullptr);
                qw4_cu_launch_block_gemv(eng, ly.qsa_o, eng->d_work_d, eng->d_sub_out);
            }

            ScarGpuQw4ElemParams rep = {};
            rep.dim        = D;
            rep.num_groups = eng->info.hc_count;
            rep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD;
            rep.aux0       = ly.has_hc ? 1u : 0u;
            k_qw4_elem_op<<<(D + 255u) / 256u, 256u, 0, eng->stream>>>(
                rep, eng->d_sub_out, ly.has_hc ? eng->d_hc_inj : (const float*)eng->d_dummy,
                nullptr, eng->d_h_state, nullptr, nullptr);
        }

        if (ly.has_moe) {
            const float* sub_in = eng->d_h_state;
            if (ly.has_hc) {
                qw4_cu_launch_hc_mix_input(eng, eng->d_h_state, ly.hc_mlp_norm, ly.hc_mlp_down,
                                           ly.hc_mlp_up, &ly.hc_mlp_inject, eng->d_x_in, eng->d_hc_inj, 1u);
                sub_in = eng->d_x_in;
            }
            const float* norm_in = sub_in;
            if (ly.post_attn_norm.present) {
                qw4_cu_launch_rms_2e(eng, sub_in, &ly.post_attn_norm, 1u, D, 0u, 1u, eng->d_x_norm, 1u);
                norm_in = eng->d_x_norm;
            }

            const uint32_t K = qw4_cu_launch_moe_route(eng, l, ly, norm_in, 1u);
            qw4_cu_launch_moe_shared(eng, ly, norm_in, 1u);

            /* Routed Top-K MoE experts (100% HBM-resident, Zero-Sync) */
            ScarGpuBlockGemvParams dummy_gp = {};
            ScarGpuQw4ElemParams ep_gu = {};
            ep_gu.dim       = eng->gemv_scratch_stride;
            ep_gu.group_dim = eng->gemv_tile_stride;
            ep_gu.mode      = 1u;
            ep_gu.aux1      = 0u;
            ep_gu.beta      = 1.0f;
            k_qw4_gemv_prep_tiles<<<dim3(ly.moe_max_tiles_gu, K, 1u), 256u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids, norm_in, eng->d_signs64,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep_gu, nullptr, nullptr);
            if (ly.moe_max_scar_gu > 0u) {
                k_qw4_gemv_prep_scar<<<dim3(ly.moe_max_scar_gu, K, 1u), 128u, 0, eng->stream>>>(
                    dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids,
                    eng->d_x_col_m, eng->d_x_col_e, eng->d_z_scar, eng->d_z_e, ep_gu, nullptr);
            }
            ep_gu.aux1 = 2u * ly.moe_inter;
            uint32_t gu_rptg = scar_core_qw4_block_gemv_rows_per_tg(2u * ly.moe_inter, K);
            k_qw4_block_gemv<<<dim3(scar_core_qw4_row_tgs_u32(2u * ly.moe_inter, gu_rptg), K, 1u), 128u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
                eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, eng->d_moe_gu, ep_gu);

            ScarGpuQw4ElemParams aep = {};
            aep.dim  = ly.moe_inter;
            aep.mode = SCAR_QW4_ELEM_MODE_C1_GATE_MUL;
            k_qw4_elem_op<<<dim3((ly.moe_inter + 255u) / 256u, K, 1u), 256u, 0, eng->stream>>>(
                aep, eng->d_moe_gu, nullptr, nullptr, eng->d_moe_act, nullptr, nullptr);

            ScarGpuQw4ElemParams ep_dn = {};
            ep_dn.dim       = eng->gemv_scratch_stride;
            ep_dn.group_dim = eng->gemv_tile_stride;
            ep_dn.mode      = 2u;
            ep_dn.aux1      = ly.moe_inter;
            ep_dn.beta      = 1.0f;
            k_qw4_gemv_prep_tiles<<<dim3(ly.moe_max_tiles_dn, K, 1u), 256u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids, eng->d_moe_act, eng->d_signs64,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep_dn, nullptr, nullptr);
            if (ly.moe_max_scar_dn > 0u) {
                k_qw4_gemv_prep_scar<<<dim3(ly.moe_max_scar_dn, K, 1u), 128u, 0, eng->stream>>>(
                    dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids,
                    eng->d_x_col_m, eng->d_x_col_e, eng->d_z_scar, eng->d_z_e, ep_dn, nullptr);
            }
            ep_dn.aux1 = D;
            uint32_t dn_rptg = scar_core_qw4_block_gemv_rows_per_tg(D, K);
            k_qw4_block_gemv<<<dim3(scar_core_qw4_row_tgs_u32(D, dn_rptg), K, 1u), 128u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_topk_ids,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
                eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, eng->d_moe_exp_out, ep_dn);

            ScarGpuQw4ElemParams mep = {};
            mep.dim        = D;
            mep.num_groups = K;
            mep.group_dim  = K;
            mep.mode       = SCAR_QW4_ELEM_MODE_MOE_ACCUM;
            mep.aux0       = ly.moe_has_shared;
            mep.aux1       = ly.moe_shared_gate.present ? 1u : 0u;
            k_qw4_elem_op<<<(D + 255u) / 256u, 256u, 0, eng->stream>>>(
                mep, eng->d_moe_exp_out, eng->d_moe_topk_w, eng->d_moe_sh_out,
                eng->d_sub_out, eng->d_moe_sh_gate, nullptr);

            ScarGpuQw4ElemParams rep = {};
            rep.dim        = D;
            rep.num_groups = eng->info.hc_count;
            rep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD;
            rep.aux0       = ly.has_hc ? 1u : 0u;
            k_qw4_elem_op<<<(D + 255u) / 256u, 256u, 0, eng->stream>>>(
                rep, eng->d_sub_out, ly.has_hc ? eng->d_hc_inj : (const float*)eng->d_dummy,
                nullptr, eng->d_h_state, nullptr, nullptr);
        }
    }

    bool step_ok = true;
    if (!skip_readout) {
        qw4_cu_launch_final_readout(eng, eng->d_h_state, eng->step_idx);
        if (out_logits_opt != nullptr) {
            if (cudaMemcpyAsync(out_logits_opt, eng->d_logits, (size_t)V * sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                step_ok = false;
            }
        }
    }
    if (step_ok && (cudaGetLastError() != cudaSuccess ||
                    qw4_cu_enqueue_telemetry_d2h(eng, skip_readout) != cudaSuccess)) {
        step_ok = false;
    }
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) step_ok = false;
    if (!step_ok) {
        eng->h_pin_recent[old_recent_pos] = old_recent_val;
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        eng->state_poisoned = true;
        return -1;
    }

    memcpy(eng->ple_tok_hist, commit_ple_hist, sizeof(eng->ple_tok_hist));
    for (Qw4CudaLayer& ly : eng->layers) {
        if (ly.has_ple && ly.ple_conv_ring_len > 0u) ly.ple_conv_pos = (ly.ple_conv_pos + 1u) % ly.ple_conv_ring_len;
        if (ly.has_deltanet && ly.dn_conv_k > 0u)    ly.dn_conv_pos  = (ly.dn_conv_pos + 1u) % ly.dn_conv_k;
    }
    if (out_metrics != nullptr) {
        qw4_cu_populate_metrics_from_pinned(eng, skip_readout, eng->step_idx, out_metrics);
    }
    eng->step_idx++;
    return 0;
}

int scar_qw4_cuda_step_token(
    ScarQw4CudaEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_cuda_step_token_ex(eng, token_id, 0u, out_logits_opt, out_metrics);
}

static int qw4_cu_prefill_chunk_async(
    ScarQw4CudaEngine* eng,
    const uint32_t* chunk_tokens,
    uint32_t chunk_offset,
    uint32_t B,
    uint32_t engram_slot,
    bool engram_ev_armed[2],
    uint32_t cur_ple_hist[3],
    bool is_last_chunk,
    uint32_t step_flags,
    float* out_last_logits_opt
) {
    const bool skip_readout = (!is_last_chunk || (step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u);
    const bool mute_uscar   = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
    const uint32_t D  = eng->info.d_model;
    const uint32_t V  = eng->info.vocab_size;
    const uint32_t hc = eng->info.hc_count;
    const uint64_t base_step = eng->step_idx + (uint64_t)chunk_offset;
    const int has_bpe_i = eng->has_bpe ? 1 : 0;
    const uint32_t eos_id = eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u;

    if (eng->has_engram && eng->any_ple) {
        /* Wait ONLY on the prior H2D copy of this ping-pong slot (never blocks GPU layer pipeline!) */
        if (engram_ev_armed[engram_slot]) {
            if (cudaEventSynchronize(eng->engram_h2d_ev[engram_slot]) != cudaSuccess) {
                return -1;
            }
        }
        const uint32_t e_dim = eng->eng_reader.view.hdr.num_heads * eng->eng_reader.view.hdr.row_dim;
        float* h_slot = eng->h_pin_engram_cat[engram_slot];
        uint32_t step_h_all[SCAR_QW4_PREFILL_MAX_BATCH][3];
        for (uint32_t b = 0u; b < B; ++b) {
            uint32_t next_h[3];
            scar_qw4_ple_step_hist(cur_ple_hist, chunk_tokens[b], has_bpe_i, eos_id, V, step_h_all[b], next_h);
            memcpy(cur_ple_hist, next_h, 3u * sizeof(uint32_t));
        }
        if (scar_qw4_decode_engram_reader_batch_f32(&eng->eng_reader, &step_h_all[0][0], B, h_slot) != 0) {
            return -1;
        }
        if (cudaMemcpyAsync(eng->d_engram_cat, h_slot,
                            (size_t)B * (size_t)e_dim * sizeof(float),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaEventRecord(eng->engram_h2d_ev[engram_slot], eng->stream) != cudaSuccess) {
            return -1;
        }
        engram_ev_armed[engram_slot] = true;
    } else {
        for (uint32_t b = 0u; b < B; ++b) {
            uint32_t step_h[3], next_h[3];
            scar_qw4_ple_step_hist(cur_ple_hist, chunk_tokens[b], has_bpe_i, eos_id, V, step_h, next_h);
            memcpy(cur_ple_hist, next_h, 3u * sizeof(uint32_t));
        }
    }

    /* 1. Batched O(1) embed_tokens decode into d_batch_h_state[B * hc * D] (512B POD by value, zero H2D!) */
    {
        Qw4BatchTokIds batch_toks = {};
        memcpy(batch_toks.ids, chunk_tokens, (size_t)B * sizeof(uint32_t));
        qw4_cu_launch_embed_lookup(eng, 1u, 0u, batch_toks, B, eng->d_batch_h_state);
    }

    /* 2. All layers batched across B tokens on the SINGLE stream (Zero-Sync!) */
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CudaLayer& ly = eng->layers[l];

        if (ly.has_ple) {
            const uint32_t pr = ly.ple_key_proj.rows;
            qw4_cu_launch_block_gemm(eng, ly.ple_key_proj, eng->d_engram_cat, eng->d_work_b, B, pr);
            qw4_cu_launch_block_gemm(eng, ly.ple_value_proj, eng->d_engram_cat, eng->d_work_c, B, D);
            ScarGpuEngramFuseParams fp = {};
            fp.d_model       = D;
            fp.hc_count      = hc;
            fp.conv_kernel   = ly.ple_conv_k;
            fp.e_dim         = pr;
            fp.batch_size    = 1u;
            fp.flags         = (ly.ple_conv_k > 0u ? SCAR_QW4_ENGRAM_FLAG_HAS_CONV : 0u) |
                               (ly.ple_norm_key.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY : 0u) |
                               (ly.ple_norm_query.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY : 0u) |
                               (ly.ple_norm_conv.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV : 0u);
            fp.conv_dilation = (ly.ple_conv_k > 0u && ly.ple_conv_dil > 0u) ? ly.ple_conv_dil : 1u;
            for (uint32_t b = 0u; b < B; ++b) {
                fp.conv_pos = (ly.ple_conv_k > 0u && ly.ple_conv_ring_len > 0u)
                    ? (uint32_t)(((uint64_t)ly.ple_conv_pos + (uint64_t)chunk_offset + (uint64_t)b) % (uint64_t)ly.ple_conv_ring_len)
                    : 0u;
                k_qw4_engram_fuse<<<1u, 256u, 0, eng->stream>>>(
                    fp, eng->d_work_b + (size_t)b * (size_t)pr, eng->d_work_c + (size_t)b * (size_t)D,
                    ly.ple_norm_key.present   ? (const float*)ly.ple_norm_key.d_ptr   : (const float*)eng->d_dummy,
                    (ly.ple_conv_k > 0u)      ? (const uint16_t*)ly.ple_conv1d.d_ptr  : (const uint16_t*)eng->d_dummy,
                    (ly.ple_conv_k > 0u)      ? ly.d_ple_conv_ring                    : (float*)eng->d_dummy,
                    eng->d_batch_h_state + (size_t)b * (size_t)hc * (size_t)D,
                    ly.ple_norm_query.present ? (const float*)ly.ple_norm_query.d_ptr : (const float*)eng->d_dummy,
                    ly.ple_norm_conv.present  ? (const float*)ly.ple_norm_conv.d_ptr  : (const float*)eng->d_dummy,
                    eng->d_work_a);
            }
        }

        if (ly.has_deltanet || ly.has_scache) {
            const float* sub_in = eng->d_batch_h_state;
            if (ly.has_hc) {
                qw4_cu_launch_hc_mix_input(eng, eng->d_batch_h_state, ly.hc_attn_norm, ly.hc_attn_down,
                                           ly.hc_attn_up, &ly.hc_attn_inject, eng->d_x_in, eng->d_hc_inj, B);
                sub_in = eng->d_x_in;
            }
            const float* norm_in = sub_in;
            if (ly.input_norm.present) {
                qw4_cu_launch_rms_2e(eng, sub_in, &ly.input_norm, 1u, D, 0u, 1u, eng->d_x_norm, B);
                norm_in = eng->d_x_norm;
            }

            if (ly.has_deltanet) {
                qw4_cu_launch_block_gemm(eng, ly.dn_in_qkv, norm_in, eng->d_work_a, B, ly.dn_qkv_total);
                if (ly.dn_in_z.present) qw4_cu_launch_block_gemm(eng, ly.dn_in_z, norm_in, eng->d_work_b, B, ly.dn_in_z.rows);
                qw4_cu_launch_block_gemm(eng, ly.dn_in_a, norm_in, eng->d_work_c, B, ly.dn_num_v_heads);
                qw4_cu_launch_block_gemm(eng, ly.dn_in_b, norm_in, eng->d_work_d, B, ly.dn_num_v_heads);

                ScarGpuDeltaNetStepParams dp = {};
                dp.d_model     = D;
                dp.num_k_heads = ly.dn_num_k_heads;
                dp.num_v_heads = ly.dn_num_v_heads;
                dp.k_head_dim  = ly.dn_k_dim;
                dp.v_head_dim  = ly.dn_v_dim;
                dp.conv_kernel = ly.dn_conv_k;
                dp.conv_pos    = (ly.dn_conv_k > 0u)
                    ? (uint32_t)(((uint64_t)ly.dn_conv_pos + (uint64_t)chunk_offset) % (uint64_t)ly.dn_conv_k)
                    : 0u;
                dp.batch_size  = B;
                dp.has_norm    = ly.dn_norm.present ? 1u : 0u;
                dp.has_z_gate  = ly.dn_in_z.present ? 1u : 0u;

                k_qw4_deltanet_conv<<<(ly.dn_qkv_total + 127u) / 128u, 128u, 0, eng->stream>>>(
                    dp, eng->d_work_a, (const uint16_t*)ly.dn_conv1d.d_ptr, ly.d_dn_conv_ring, eng->d_work_e);
                k_qw4_deltanet_recur_batch<<<ly.dn_num_v_heads, 128u, 0, eng->stream>>>(
                    dp, eng->d_work_e,
                    ly.dn_in_z.present ? eng->d_work_b : (const float*)eng->d_dummy,
                    eng->d_work_c, eng->d_work_d,
                    (const float*)ly.dn_a_log.d_ptr, (const float*)ly.dn_dt_bias.d_ptr,
                    ly.dn_norm.present ? (const float*)ly.dn_norm.d_ptr : (const float*)eng->d_dummy,
                    ly.d_dn_state_s, eng->d_work_a);
                qw4_cu_launch_block_gemm(eng, ly.dn_out_proj, eng->d_work_a, eng->d_sub_out, B, D);
            } else {
                const uint32_t q_stride = (ly.qsa_has_gate != 0u) ? (2u * ly.qsa_o_in) : ly.qsa_o_in;
                if (ly.qsa_has_gate != 0u) {
                    qw4_cu_launch_block_gemm(eng, ly.qsa_q, norm_in, eng->d_work_e, B, q_stride);
                    ScarGpuQw4ElemParams dep = {};
                    dep.dim       = ly.qsa_o_in;
                    dep.group_dim = ly.qsa_hd;
                    dep.mode      = SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE;
                    k_qw4_elem_op<<<dim3((ly.qsa_o_in + 255u) / 256u, B, 1u), 256u, 0, eng->stream>>>(
                        dep, eng->d_work_e, nullptr, nullptr, eng->d_work_a, nullptr, nullptr);
                } else {
                    qw4_cu_launch_block_gemm(eng, ly.qsa_q, norm_in, eng->d_work_a, B, q_stride);
                }
                qw4_cu_launch_block_gemm(eng, ly.qsa_k, norm_in, eng->d_work_b, B, ly.qsa_kv_out);
                qw4_cu_launch_block_gemm(eng, ly.qsa_v, norm_in, eng->d_work_c, B, ly.qsa_kv_out);

                const bool is_anc = (l == eng->uscar_anchor_layer);
                for (uint32_t b = 0u; b < B; ++b) {
                    uint32_t* hit_ptr = (is_last_chunk && b + 1u == B) ? eng->d_uscar_hits : (eng->d_uscar_hits + SCAR_QW4_HIT_BUF_STRIDE);
                    qw4_cu_launch_scache_step(
                        eng, ly, base_step + (uint64_t)b, step_flags, is_anc, mute_uscar,
                        eng->d_work_a + (size_t)b * (size_t)q_stride,
                        eng->d_work_b + (size_t)b * (size_t)ly.qsa_kv_out,
                        eng->d_work_c + (size_t)b * (size_t)ly.qsa_kv_out,
                        eng->d_work_e + (size_t)b * (size_t)ly.qsa_o_in,
                        eng->d_uscar_tmp + (size_t)b * (size_t)D,
                        1u, hit_ptr);
                }

                ScarGpuQw4ElemParams fep = {};
                fep.dim       = ly.qsa_o_in;
                fep.group_dim = D;
                fep.mode      = SCAR_QW4_ELEM_MODE_SCACHE_FINISH;
                fep.aux0      = (eng->has_uscar && is_anc && !mute_uscar) ? 1u : 0u;
                fep.aux1      = ly.qsa_has_gate;
                k_qw4_elem_op<<<dim3((ly.qsa_o_in + 255u) / 256u, B, 1u), 256u, 0, eng->stream>>>(
                    fep, eng->d_work_e, eng->d_uscar_tmp, eng->d_work_a, eng->d_work_d, nullptr, nullptr);
                qw4_cu_launch_block_gemm(eng, ly.qsa_o, eng->d_work_d, eng->d_sub_out, B, D);
            }

            ScarGpuQw4ElemParams rep = {};
            rep.dim        = D;
            rep.num_groups = hc;
            rep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD;
            rep.aux0       = ly.has_hc ? 1u : 0u;
            k_qw4_elem_op<<<dim3((D + 255u) / 256u, B, 1u), 256u, 0, eng->stream>>>(
                rep, eng->d_sub_out, ly.has_hc ? eng->d_hc_inj : (const float*)eng->d_dummy,
                nullptr, eng->d_batch_h_state, nullptr, nullptr);
        }

        if (ly.has_moe) {
            const float* sub_in = eng->d_batch_h_state;
            if (ly.has_hc) {
                qw4_cu_launch_hc_mix_input(eng, eng->d_batch_h_state, ly.hc_mlp_norm, ly.hc_mlp_down,
                                           ly.hc_mlp_up, &ly.hc_mlp_inject, eng->d_x_in, eng->d_hc_inj, B);
                sub_in = eng->d_x_in;
            }
            const float* norm_in = sub_in;
            if (ly.post_attn_norm.present) {
                qw4_cu_launch_rms_2e(eng, sub_in, &ly.post_attn_norm, 1u, D, 0u, 1u, eng->d_x_norm, B);
                norm_in = eng->d_x_norm;
            }

            const uint32_t K = qw4_cu_launch_moe_route(eng, l, ly, norm_in, B);
            qw4_cu_launch_moe_shared(eng, ly, norm_in, B);

            /* Zero-Sync GPU-only grouped MoE sort + bounded grid.y with early-exit on d_moe_meta[0/1] */
            ScarGpuMoeGroupSortParams sp = {};
            sp.batch_size  = B;
            sp.top_k       = K;
            sp.num_experts = ly.moe_num_experts;
            k_qw4_moe_group_sort<<<1u, 256u, 0, eng->stream>>>(
                sp, eng->d_moe_topk_ids, eng->d_moe_topk_w,
                eng->d_moe_assign_eid, eng->d_moe_assign_tok, eng->d_moe_assign_dst,
                eng->d_moe_chunks, eng->d_moe_meta);

            const uint32_t max_assign = B * K;
            const uint32_t gu_scr  = qw4_cu_host_max_u32((uint32_t)SCAR_ALIGN64_U64((uint64_t)D), ly.moe_max_padded_gu);
            const uint32_t gu_tstr = qw4_cu_host_max_u32(ly.moe_max_tiles_gu, 1u);
            const uint32_t dn_scr  = qw4_cu_host_max_u32((uint32_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter), ly.moe_max_padded_dn);
            const uint32_t dn_tstr = qw4_cu_host_max_u32(ly.moe_max_tiles_dn, 1u);
            ScarGpuBlockGemvParams dummy_gp = {};

            /* Grouped gate_up */
            ScarGpuQw4ElemParams ep_gu = {};
            ep_gu.dim        = gu_scr;
            ep_gu.group_dim  = gu_tstr;
            ep_gu.mode       = 5u;
            ep_gu.aux0       = 0u;
            ep_gu.aux1       = D;
            ep_gu.num_groups = 1u;
            k_qw4_gemv_prep_tiles<<<dim3(gu_tstr, max_assign, 1u), 256u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_assign_eid, norm_in, eng->d_signs64,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep_gu, eng->d_moe_assign_tok, eng->d_moe_meta);
            if (ly.moe_max_scar_gu > 0u) {
                k_qw4_gemv_prep_scar<<<dim3(ly.moe_max_scar_gu, max_assign, 1u), 128u, 0, eng->stream>>>(
                    dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_assign_eid,
                    eng->d_x_col_m, eng->d_x_col_e, eng->d_z_scar, eng->d_z_e, ep_gu, eng->d_moe_meta);
            }
            ep_gu.mode = 1u;
            ep_gu.aux1 = 2u * ly.moe_inter;
            k_qw4_block_gemm<<<dim3(scar_core_qw4_row_tgs_u32(2u * ly.moe_inter, SCAR_QW4_GEMM_ROWS_PER_TG), max_assign, 1u), 128u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_chunks, eng->d_moe_assign_dst, eng->d_moe_meta,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
                eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, eng->d_moe_gu, ep_gu);

            /* C^1 gated mul */
            ScarGpuQw4ElemParams aep = {};
            aep.dim        = ly.moe_inter;
            aep.mode       = SCAR_QW4_ELEM_MODE_C1_GATE_MUL;
            aep.num_groups = 1u;
            k_qw4_elem_op<<<dim3((ly.moe_inter + 255u) / 256u, max_assign, 1u), 256u, 0, eng->stream>>>(
                aep, eng->d_moe_gu, nullptr, nullptr, eng->d_moe_act, nullptr, eng->d_moe_meta);

            /* Grouped down (scatters directly to d_moe_exp_out[assign_dst[a] * D]) */
            ScarGpuQw4ElemParams ep_dn = {};
            ep_dn.dim        = dn_scr;
            ep_dn.group_dim  = dn_tstr;
            ep_dn.mode       = 2u;
            ep_dn.aux1       = ly.moe_inter;
            ep_dn.num_groups = 1u;
            k_qw4_gemv_prep_tiles<<<dim3(dn_tstr, max_assign, 1u), 256u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_assign_eid, eng->d_moe_act, eng->d_signs64,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e, ep_dn, nullptr, eng->d_moe_meta);
            if (ly.moe_max_scar_dn > 0u) {
                k_qw4_gemv_prep_scar<<<dim3(ly.moe_max_scar_dn, max_assign, 1u), 128u, 0, eng->stream>>>(
                    dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_assign_eid,
                    eng->d_x_col_m, eng->d_x_col_e, eng->d_z_scar, eng->d_z_e, ep_dn, eng->d_moe_meta);
            }
            ep_dn.aux1 = D;
            k_qw4_block_gemm<<<dim3(scar_core_qw4_row_tgs_u32(D, SCAR_QW4_GEMM_ROWS_PER_TG), max_assign, 1u), 128u, 0, eng->stream>>>(
                dummy_gp, ly.d_moe_slab, ly.d_moe_slots, eng->d_moe_chunks, eng->d_moe_assign_dst, eng->d_moe_meta,
                eng->d_x_col_m, eng->d_x_col_e, eng->d_x_rot, eng->d_tile_e,
                eng->d_z_scar, eng->d_z_e, eng->d_e8_lut, eng->d_d4_lut, eng->d_e8h10_lut, eng->d_moe_exp_out, ep_dn);

            ScarGpuQw4ElemParams mep = {};
            mep.dim        = D;
            mep.num_groups = K;
            mep.group_dim  = K;
            mep.mode       = SCAR_QW4_ELEM_MODE_MOE_ACCUM;
            mep.aux0       = ly.moe_has_shared;
            mep.aux1       = ly.moe_shared_gate.present ? 1u : 0u;
            k_qw4_elem_op<<<dim3((D + 255u) / 256u, B, 1u), 256u, 0, eng->stream>>>(
                mep, eng->d_moe_exp_out, eng->d_moe_topk_w, eng->d_moe_sh_out,
                eng->d_sub_out, eng->d_moe_sh_gate, nullptr);

            ScarGpuQw4ElemParams rep = {};
            rep.dim        = D;
            rep.num_groups = hc;
            rep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD;
            rep.aux0       = ly.has_hc ? 1u : 0u;
            k_qw4_elem_op<<<dim3((D + 255u) / 256u, B, 1u), 256u, 0, eng->stream>>>(
                rep, eng->d_sub_out, ly.has_hc ? eng->d_hc_inj : (const float*)eng->d_dummy,
                nullptr, eng->d_batch_h_state, nullptr, nullptr);
        }
    }

    if (!skip_readout) {
        const float* d_h_last = eng->d_batch_h_state + (size_t)(B - 1u) * (size_t)hc * (size_t)D;
        qw4_cu_launch_final_readout(eng, d_h_last, base_step + (uint64_t)(B - 1u));
        if (out_last_logits_opt != nullptr) {
            if (cudaMemcpyAsync(out_last_logits_opt, eng->d_logits, (size_t)V * sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                return -1;
            }
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int scar_qw4_cuda_prefill_tokens(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
) {
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned || eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_prefill_args_ex(token_ids, count, eng->info.vocab_size, step_flags, eng->cfg.num_ring_banks, out_last_logits_opt) != 0) {
        return -1;
    }
    if (count == 1u) {
        return scar_qw4_cuda_step_token_ex(eng, token_ids[0], step_flags, out_last_logits_opt, out_last_metrics);
    }

    /* Update recent_tokens ONCE unconditionally & clear d_uscar_hits ONCE at prefill entry (100% Zero-Sync across chunks!) */
    uint32_t saved_recent[SCAR_QW4_RECENT_RING_CAP];
    memcpy(saved_recent, eng->h_pin_recent, sizeof(saved_recent));
    const uint32_t old_recent_pos = eng->recent_pos;
    const uint32_t old_recent_len = eng->recent_len;
    for (uint32_t i = 0u; i < count; ++i) {
        eng->h_pin_recent[eng->recent_pos] = token_ids[i];
        eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
        if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;
    }

    bool rec_h2d_ok = (cudaMemcpyAsync(eng->d_recent_tokens, eng->h_pin_recent,
                                       SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) == cudaSuccess);
    if (!rec_h2d_ok ||
        cudaMemsetAsync(eng->d_uscar_hits, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t), eng->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(eng->stream);
        memcpy(eng->h_pin_recent, saved_recent, sizeof(saved_recent));
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        if (rec_h2d_ok) eng->state_poisoned = true;
        return -1;
    }

    const bool final_skip_readout = ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u);
    uint32_t cur_ple_hist[3];
    memcpy(cur_ple_hist, eng->ple_tok_hist, sizeof(cur_ple_hist));
    bool engram_ev_armed[2] = { false, false };
    uint32_t chunk_idx = 0u;
    uint32_t pos = 0u;
    bool ok = true;
    while (pos < count) {
        const uint32_t B = qw4_cu_host_min_u32((uint32_t)SCAR_QW4_PREFILL_MAX_BATCH, count - pos);
        const bool is_last_chunk = (pos + B >= count);
        if (qw4_cu_prefill_chunk_async(
                eng, token_ids + pos, pos, B, (chunk_idx & 1u), engram_ev_armed, cur_ple_hist,
                is_last_chunk, step_flags, is_last_chunk ? out_last_logits_opt : nullptr) != 0) {
            ok = false;
            break;
        }
        pos += B;
        chunk_idx++;
    }

    if (ok && (cudaGetLastError() != cudaSuccess ||
               qw4_cu_enqueue_telemetry_d2h(eng, final_skip_readout) != cudaSuccess)) {
        ok = false;
    }
    /* Single prefill-boundary synchronization after all chunks finish on stream */
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) ok = false;
    if (!ok) {
        memcpy(eng->h_pin_recent, saved_recent, sizeof(saved_recent));
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        eng->state_poisoned = true;
        return -1;
    }

    memcpy(eng->ple_tok_hist, cur_ple_hist, sizeof(eng->ple_tok_hist));
    for (Qw4CudaLayer& ly : eng->layers) {
        if (ly.has_ple && ly.ple_conv_ring_len > 0u) {
            ly.ple_conv_pos = (uint32_t)(((uint64_t)ly.ple_conv_pos + (uint64_t)count) % (uint64_t)ly.ple_conv_ring_len);
        }
        if (ly.has_deltanet && ly.dn_conv_k > 0u) {
            ly.dn_conv_pos = (uint32_t)(((uint64_t)ly.dn_conv_pos + (uint64_t)count) % (uint64_t)ly.dn_conv_k);
        }
    }
    const uint64_t last_step_idx = eng->step_idx + (uint64_t)(count - 1u);
    if (out_last_metrics != nullptr) {
        qw4_cu_populate_metrics_from_pinned(eng, final_skip_readout, last_step_idx, out_last_metrics);
    }
    eng->step_idx += (uint64_t)count;
    return 0;
}

/* Surgical < 1 ms GDPR 0x00 Erasure on Host MAP_SHARED + Discrete HBM Mirror (allowed even when state_poisoned!) */
int scar_qw4_cuda_gdpr_wipe_0x00(ScarQw4CudaEngine* eng, uint64_t cartridge_hash) {
    if (eng == nullptr || !eng->has_uscar || eng->d_uscar_buf == nullptr ||
        eng->uscar_rw_mm.base_ptr == nullptr || eng->uscar_rw_mm.byte_len < sizeof(UScarHeaderV2)) {
        return -1;
    }

    /* 1. Pre-scan host metas[] BEFORE wipe to record exactVRAM payload spans & dirty buckets */
    struct WipeSpan { uint32_t cid; uint32_t bid; uint64_t pole_off; size_t slot_len; };
    std::vector<WipeSpan> wiped;
    std::vector<uint8_t>  dirty_b;
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr);
    const size_t   ulen  = eng->uscar_rw_mm.byte_len;
    UScarHeaderV2 pre_hdr;
    memcpy(&pre_hdr, ubase, sizeof(pre_hdr));
    const uint64_t pre_fp = scar_qw4_cuda_uscar_fingerprint(eng);
    if (pre_hdr.meta_offset <= (uint64_t)ulen &&
        pre_hdr.dir_offset <= (uint64_t)ulen &&
        pre_hdr.num_buckets > 0u) {
        dirty_b.assign((size_t)pre_hdr.num_buckets, 0u);
        for (uint32_t cid = 0u; cid < pre_hdr.num_cartridges; ++cid) {
            uint64_t m_off = pre_hdr.meta_offset + (uint64_t)cid * sizeof(ScarGpuUScarMeta);
            if (m_off + sizeof(ScarGpuUScarMeta) > (uint64_t)ulen) break;
            ScarGpuUScarMeta cm;
            memcpy(&cm, ubase + (size_t)m_off, sizeof(cm));
            if ((cm.flags & USCAR_FLAG_WIPED_0X00) == 0u && cm.cartridge_hash == cartridge_hash && cm.r_eff > 0u) {
                /* Full allocated slot span from max_rank (matches scar_uscar_v2.c:919-922, zeroes residual r_eff < max_rank & 64B pad!) */
                size_t p_raw = 0u, p_len = 0u, a_raw = 0u, a_len = 0u, b_raw = 0u, b_len = 0u, ab_len = 0u, slot_len = 0u;
                if (scar_checked_mul_sz((size_t)pre_hdr.d_world, sizeof(float), &p_raw) == 0 &&
                    scar_checked_align_pow2_sz(p_raw, 64u, &p_len) == 0 &&
                    scar_checked_mul3_sz((size_t)pre_hdr.max_rank, (size_t)pre_hdr.d_world, sizeof(float), &a_raw) == 0 &&
                    scar_checked_align_pow2_sz(a_raw, 64u, &a_len) == 0 &&
                    scar_checked_mul3_sz((size_t)pre_hdr.d_bus, (size_t)pre_hdr.max_rank, sizeof(float), &b_raw) == 0 &&
                    scar_checked_align_pow2_sz(b_raw, 64u, &b_len) == 0 &&
                    scar_checked_add_sz(p_len, a_len, &ab_len) == 0 &&
                    scar_checked_add_sz(ab_len, b_len, &slot_len) == 0 &&
                    cm.pole_off <= (uint64_t)ulen && slot_len <= ulen - (size_t)cm.pole_off) {
                    wiped.push_back({ cid, cm.bucket_id, cm.pole_off, slot_len });
                }
                if (cm.bucket_id < pre_hdr.num_buckets) dirty_b[cm.bucket_id] = 1u;
            }
        }
    }

    /* 2. Execute canonical host MAP_SHARED 0x00 wipe */
    cudaError_t err = cudaSuccess;
    int rc = uscar_v2_wipe_gdpr_0x00(&eng->uscar_rw_mm, cartridge_hash);
    scar_qw4_uscar_refresh_hdr(&eng->uscar_rw_mm, &eng->uscar_hdr);
    if (rc != 0) {
        bool host_mutated = (pre_hdr.payload_crc32 != eng->uscar_hdr.payload_crc32 ||
                             pre_fp != scar_qw4_cuda_uscar_fingerprint(eng));
        for (const WipeSpan& ws : wiped) {
            size_t m_off = (size_t)eng->uscar_hdr.meta_offset + (size_t)ws.cid * sizeof(ScarGpuUScarMeta);
            if (m_off + sizeof(ScarGpuUScarMeta) <= ulen) {
                ScarGpuUScarMeta post_cm;
                memcpy(&post_cm, ubase + m_off, sizeof(post_cm));
                if ((post_cm.flags & USCAR_FLAG_WIPED_0X00) != 0u) host_mutated = true;
            }
        }
        if (host_mutated) goto wipe_gpu_fail;
        return rc;
    }

    /* 3. Surgical < 1 ms GPU VRAM zeroing + dirty metadata/bucket H2D sync (or full H2D resync if uscar_poisoned) */
    if (eng->uscar_poisoned) {
        err = qw4_cu_sync_full_uscar_h2d(eng);
        if (err != cudaSuccess) goto wipe_gpu_fail;
        err = qw4_cu_clear_drain_ring_async(eng);
        if (err != cudaSuccess) goto wipe_gpu_fail;
        err = cudaStreamSynchronize(eng->stream);
        if (err != cudaSuccess) goto wipe_gpu_fail;
        eng->uscar_poisoned = false;
        return 0;
    }
    for (const WipeSpan& ws : wiped) {
        err = cudaMemsetAsync(eng->d_uscar_buf + (size_t)ws.pole_off, 0, ws.slot_len, eng->stream);
        if (err != cudaSuccess) goto wipe_gpu_fail;
        size_t m_off = (size_t)eng->uscar_hdr.meta_offset + (size_t)ws.cid * sizeof(ScarGpuUScarMeta);
        if (m_off + sizeof(ScarGpuUScarMeta) <= ulen) {
            err = cudaMemcpyAsync(eng->d_uscar_buf + m_off, ubase + m_off, sizeof(ScarGpuUScarMeta),
                                  cudaMemcpyHostToDevice, eng->stream);
            if (err != cudaSuccess) goto wipe_gpu_fail;
        }
    }
    for (uint32_t ub = 0u; ub < (uint32_t)dirty_b.size(); ++ub) {
        if (!dirty_b[ub]) continue;
        size_t d_off = (size_t)eng->uscar_hdr.dir_offset + (size_t)ub * sizeof(ScarGpuUScarBucketDir);
        if (d_off + sizeof(ScarGpuUScarBucketDir) > ulen) continue;
        err = cudaMemcpyAsync(eng->d_uscar_buf + d_off, ubase + d_off, sizeof(ScarGpuUScarBucketDir),
                              cudaMemcpyHostToDevice, eng->stream);
        if (err != cudaSuccess) goto wipe_gpu_fail;
        ScarGpuUScarBucketDir bd;
        memcpy(&bd, ubase + d_off, sizeof(bd));
        size_t cap = (size_t)eng->uscar_hdr.max_leaf_cap;
        size_t Dw  = (size_t)eng->uscar_hdr.d_world;
        auto sync_slice = [&](uint64_t soff, size_t slen) -> cudaError_t {
            if (slen == 0u || soff > (uint64_t)ulen || slen > ulen - (size_t)soff) return cudaSuccess;
            return cudaMemcpyAsync(eng->d_uscar_buf + (size_t)soff, ubase + (size_t)soff, slen,
                                   cudaMemcpyHostToDevice, eng->stream);
        };
        if ((err = sync_slice(bd.poles_block_off, cap * Dw * sizeof(float))) != cudaSuccess ||
            (err = sync_slice(bd.dual_poles_off,  cap * Dw * sizeof(float))) != cudaSuccess ||
            (err = sync_slice(bd.cholesky_l_off,  cap * cap * sizeof(float))) != cudaSuccess ||
            (err = sync_slice(bd.self_gain_off,   cap * (sizeof(float) + sizeof(uint32_t)))) != cudaSuccess) {
            goto wipe_gpu_fail;
        }
    }
    err = cudaMemcpyAsync(eng->d_uscar_buf, ubase, sizeof(UScarHeaderV2), cudaMemcpyHostToDevice, eng->stream);
    if (err != cudaSuccess) goto wipe_gpu_fail;
    err = qw4_cu_clear_drain_ring_async(eng);
    if (err != cudaSuccess) goto wipe_gpu_fail;
    err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) goto wipe_gpu_fail;
    return 0;

wipe_gpu_fail:
    /* Fail-closed GDPR guarantee: attempt full VRAM mirror zeroing & poison uscar mirror so stale data can NEVER be queried */
    qw4_cu_poison_uscar_mirror(eng);
    return -1;
}

int scar_qw4_cuda_uscar_get_stats(const ScarQw4CudaEngine* eng, UScarStatsV2* out_stats) {
    if (out_stats != nullptr) memset(out_stats, 0, sizeof(*out_stats));
    if (eng == nullptr || !eng->has_uscar || out_stats == nullptr) return -1;
    return uscar_v2_get_stats(&eng->uscar_rw_mm, out_stats);
}

int scar_qw4_cuda_uscar_remember_tokens(
    ScarQw4CudaEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
) {
    if (out_n_obs_opt != nullptr) *out_n_obs_opt = 0u;
    if (eng == nullptr || eng->uscar_poisoned || !eng->has_uscar || eng->uscar_anchor_layer >= eng->layers.size() ||
        scar_qw4_validate_uscar_remember_args(
            cartridge_hash, token_ids, count, eng->info.vocab_size, ridge_lambda, horizon_kappa) != 0) {
        return -1;
    }

    const uint32_t D = eng->info.d_model;
    uint16_t r_use = 0u;
    uint32_t max_obs = 0u, stride = 1u;
    scar_qw4_uscar_plan_capture(count, r_eff, &r_use, &max_obs, &stride);
    const size_t   row_f   = (size_t)scar_core_qw4_uscar_cap_row_floats(D);
    size_t         cap_sz  = 0u;
    if (scar_checked_mul3_sz((size_t)max_obs, row_f, sizeof(float), &cap_sz) != 0) return -1;

    float* d_cap = nullptr;
    if (qw4_cu_alloc_zero((void**)&d_cap, cap_sz, eng->stream) != cudaSuccess) return -1;

    int rc = -1;
    uint32_t n_obs = 0u;
    std::vector<float> h_cap;

    if (scar_qw4_cuda_reset_state(eng) == 0) {
        eng->d_cap_qy          = d_cap;
        eng->cap_max_obs       = max_obs;
        eng->cap_cur_obs       = 0u;
        eng->cap_stride_tokens = stride;
        eng->cap_step_counter  = 0u;

        int prc = scar_qw4_cuda_prefill_tokens(
            eng, token_ids, count,
            SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR,
            nullptr, nullptr);
        n_obs = eng->cap_cur_obs;

        eng->d_cap_qy          = nullptr;
        eng->cap_max_obs       = 0u;
        eng->cap_cur_obs       = 0u;
        eng->cap_stride_tokens = 1u;
        eng->cap_step_counter  = 0u;

        bool d2h_ok = false;
        if (prc == 0 && n_obs > 0u) {
            h_cap.assign((size_t)n_obs * row_f, 0.0f);
            if (cudaMemcpyAsync(h_cap.data(), d_cap, (size_t)n_obs * row_f * sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) == cudaSuccess &&
                cudaStreamSynchronize(eng->stream) == cudaSuccess) {
                d2h_ok = true;
            }
        }
        (void)cudaMemsetAsync(d_cap, 0, cap_sz, eng->stream);
        (void)cudaStreamSynchronize(eng->stream);
        int reset_rc = scar_qw4_cuda_reset_state(eng);

        if (d2h_ok && reset_rc == 0) {
            int host_mutated = 0;
            rc = scar_qw4_uscar_mint_from_cap_rows(
                &eng->uscar_rw_mm, &eng->uscar_hdr, h_cap.data(), n_obs, D,
                cartridge_hash, r_use, ridge_lambda, horizon_kappa, &host_mutated);
            if (rc == 0) {
                if (qw4_cu_sync_full_uscar_h2d(eng) != cudaSuccess) {
                    qw4_cu_poison_uscar_mirror(eng);
                    rc = -1;
                }
            } else if (host_mutated != 0) {
                /* Host MAP_SHARED mutated (e.g. replaced same-hash cartridge) before msync failed: fail-closed! */
                qw4_cu_poison_uscar_mirror(eng);
            }
        }
        if (!h_cap.empty()) scar_secure_zero_mem(h_cap.data(), h_cap.size() * sizeof(float));
    }

    (void)cudaFree(d_cap);
    if (rc == 0 && out_n_obs_opt != nullptr) *out_n_obs_opt = n_obs;
    return rc;
}

int scar_qw4_cuda_uscar_drain_biorth(
    ScarQw4CudaEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
) {
    if (out_drained_opt != nullptr) *out_drained_opt = 0u;
    if (out_hash_opt != nullptr) *out_hash_opt = 0ULL;
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned || !eng->has_uscar || eng->uscar_anchor_layer >= eng->layers.size()) {
        return -1;
    }
    Qw4CudaLayer& ly = eng->layers[(size_t)eng->uscar_anchor_layer];
    if (ly.d_sc_drain_buf == nullptr || ly.d_sc_drain_meta == nullptr) return -1;

    std::vector<uint32_t> h_dmeta(ly.sc_drain_meta_bytes / sizeof(uint32_t), 0u);
    std::vector<float>    h_dbuf(ly.sc_drain_buf_bytes / sizeof(float), 0.0f);
    bool drain_d2h_ok =
        (cudaMemcpyAsync(h_dmeta.data(), ly.d_sc_drain_meta, ly.sc_drain_meta_bytes, cudaMemcpyDeviceToHost, eng->stream) == cudaSuccess) &&
        (cudaMemcpyAsync(h_dbuf.data(),  ly.d_sc_drain_buf,  ly.sc_drain_buf_bytes,  cudaMemcpyDeviceToHost, eng->stream) == cudaSuccess);
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess || !drain_d2h_ok) {
        if (!h_dbuf.empty()) scar_secure_zero_mem(h_dbuf.data(), h_dbuf.size() * sizeof(float));
        return -1;
    }

    const uint64_t pre_fp  = scar_qw4_cuda_uscar_fingerprint(eng);
    const uint32_t pre_crc = eng->uscar_hdr.payload_crc32;
    int should_clear = 0;
    int rc = scar_qw4_drain_biorth_ring_to_uscar(
        &eng->uscar_rw_mm, h_dbuf.data(), h_dmeta.data(),
        ly.qsa_n_kv, ly.qsa_n_q, ly.qsa_hd, eng->info.d_model,
        min_batch, &eng->uscar_drain_rr_idx, &should_clear,
        out_drained_opt, out_hash_opt);
    scar_qw4_uscar_refresh_hdr(&eng->uscar_rw_mm, &eng->uscar_hdr);
    if (!h_dbuf.empty()) scar_secure_zero_mem(h_dbuf.data(), h_dbuf.size() * sizeof(float));

    if (rc == 1) {
        if (qw4_cu_sync_full_uscar_h2d(eng) != cudaSuccess) {
            qw4_cu_poison_uscar_mirror(eng);
            return -1;
        }
    } else if (rc < 0 && (scar_qw4_cuda_uscar_fingerprint(eng) != pre_fp ||
                          eng->uscar_hdr.payload_crc32 != pre_crc)) {
        qw4_cu_poison_uscar_mirror(eng);
        return -1;
    }
    if (should_clear) {
        if (qw4_cu_clear_drain_ring_async(eng) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            eng->state_poisoned = true;
            return -1;
        }
    }
    return rc;
}

uint64_t scar_qw4_cuda_uscar_fingerprint(const ScarQw4CudaEngine* eng) {
    if (eng == nullptr || !eng->has_uscar || eng->uscar_rw_mm.base_ptr == nullptr) return 0ULL;
    uint64_t fp = 0ULL;
    if (uscar_v2_compute_state_fingerprint(
            static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr), eng->uscar_rw_mm.byte_len, &fp) != 0) {
        return 0ULL;
    }
    return fp;
}

uint64_t scar_qw4_cuda_state_geom_hash(const ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return 0ULL;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_build_geom_bind(eng, &eb, &lbs) != 0) return 0ULL;
    return scar_qw4_state_compute_geom_hash(&eb);
}

size_t scar_qw4_cuda_state_snapshot_bytes(const ScarQw4CudaEngine* eng) {
    if (eng == nullptr) return 0u;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_build_geom_bind(eng, &eb, &lbs) != 0) return 0u;
    return scar_qw4_state_calc_total_bytes(&eb);
}

int scar_qw4_cuda_save_state_mem(
    const ScarQw4CudaEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
) {
    if (out_written != nullptr) *out_written = 0u;
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned) return -1;
    Qw4CudaStateStage st;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_alloc_stage_and_bind(eng, &st, &eb, &lbs) != 0) return -1;
    int rc = -1;
    if (qw4_cu_copy_state_d2h(eng, &st) == 0) {
        rc = scar_qw4_state_pack_mem(&eb, dst, dst_cap, out_written);
    }
    st.zero_all();
    return rc;
}

int scar_qw4_cuda_load_state_mem(
    ScarQw4CudaEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
) {
    if (eng == nullptr || src == nullptr || src_len == 0u) return -1;
    Qw4CudaStateStage st;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_alloc_stage_and_bind(eng, &st, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_unpack_mem(&eb, src, src_len, verify_crc);
    if (rc == 0) {
        rc = qw4_cu_commit_stage_h2d(eng, st);
    }
    st.zero_all();
    return rc;
}

int scar_qw4_cuda_save_state_file(const ScarQw4CudaEngine* eng, const char* path) {
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned || path == nullptr || path[0] == '\0') return -1;
    Qw4CudaStateStage st;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_alloc_stage_and_bind(eng, &st, &eb, &lbs) != 0) return -1;
    int rc = -1;
    if (qw4_cu_copy_state_d2h(eng, &st) == 0) {
        rc = scar_qw4_state_save_file_bind(&eb, path);
    }
    st.zero_all();
    return rc;
}

int scar_qw4_cuda_load_state_file(ScarQw4CudaEngine* eng, const char* path, int verify_crc) {
    if (eng == nullptr || path == nullptr || path[0] == '\0') return -1;
    Qw4CudaStateStage st;
    ScarQw4StateEngineBind eb;
    std::vector<ScarQw4StateLayerBind> lbs;
    if (qw4_cu_alloc_stage_and_bind(eng, &st, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_load_file_bind(&eb, path, verify_crc);
    if (rc == 0) {
        rc = qw4_cu_commit_stage_h2d(eng, st);
    }
    st.zero_all();
    return rc;
}

static int qw4_cu_spec_step_cb(
    void* ctx,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_cuda_step_token_ex((ScarQw4CudaEngine*)ctx, token_id, step_flags, out_logits_opt, out_metrics);
}

int scar_qw4_cuda_spec_verify_tokens(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
) {
    if (out_n_accepted != nullptr) *out_n_accepted = 0u;
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned ||
        eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_spec_verify_args(
            token_ids, count, eng->info.vocab_size, step_flags,
            eng->cfg.num_ring_banks, out_metrics, out_n_accepted) != 0) {
        return -1;
    }
    return scar_qw4_spec_verify_seq_cb(
        eng, qw4_cu_spec_step_cb, token_ids, count, step_flags, out_metrics, out_n_accepted);
}

int scar_qw4_cuda_collect_calib_stats(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
) {
    if (eng == nullptr || eng->state_poisoned || eng->uscar_poisoned) return -1;
    const uint32_t L = eng->info.num_layers;
    const uint32_t D = eng->info.d_model;
    const uint32_t E = eng->info.num_experts;
    if (scar_qw4_validate_collect_calib_args(
            token_ids, count, eng->info.vocab_size, L, D, E, out_gu_col_rms, out_exp_mass) != 0) {
        return -1;
    }
    if (scar_qw4_cuda_reset_state(eng) != 0) return -1;

    size_t gu_me_bytes = 0u, exp_me_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)L, (size_t)(2u * D), sizeof(float), &gu_me_bytes) != 0 ||
        (E > 0u && scar_checked_mul3_sz((size_t)L, (size_t)(2u * E), sizeof(float), &exp_me_bytes) != 0)) {
        return -1;
    }

    float* d_gu  = nullptr;
    float* d_exp = nullptr;
    std::vector<uint8_t> h_gu(gu_me_bytes, 0u);
    std::vector<uint8_t> h_exp(exp_me_bytes, 0u);
    if (qw4_cu_alloc_zero((void**)&d_gu, gu_me_bytes, eng->stream) != cudaSuccess ||
        (E > 0u && qw4_cu_alloc_zero((void**)&d_exp, exp_me_bytes, eng->stream) != cudaSuccess)) {
        (void)cudaStreamSynchronize(eng->stream);
        if (d_gu)  (void)cudaFree(d_gu);
        if (d_exp) (void)cudaFree(d_exp);
        (void)cudaGetLastError();
        (void)scar_qw4_cuda_reset_state(eng);
        return -1;
    }

    eng->d_cal_gu_me  = d_gu;
    eng->d_cal_exp_me = d_exp;
    int rc = scar_qw4_cuda_prefill_tokens(
        eng, token_ids, count, SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR, nullptr, nullptr);
    eng->d_cal_gu_me  = nullptr;
    eng->d_cal_exp_me = nullptr;

    if (rc == 0) {
        if (cudaMemcpyAsync(h_gu.data(), d_gu, gu_me_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            (E > 0u && cudaMemcpyAsync(h_exp.data(), d_exp, exp_me_bytes, cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            rc = -1;
        } else {
            scar_qw4_finalize_calib_2e_host(
                h_gu.data(), h_exp.data(), L, D, E, count, out_gu_col_rms, out_exp_mass);
        }
    } else {
        (void)cudaStreamSynchronize(eng->stream);
    }

    (void)cudaFree(d_gu);
    (void)cudaFree(d_exp);
    (void)cudaGetLastError();
    if (scar_qw4_cuda_reset_state(eng) != 0) return -1;
    return rc;
}

} /* extern "C" */

/*
 * native/src/cuda/scar_scientific_cuda.cu
 *
 * NVIDIA CUDA 80GB Sovereign Scientific ScarCodec Kernels (MIG-02 / MIG-06 / CHG-05):
 *   - 100% Zero-Sync stream-ordered execution (cudaStream_t, zero cudaDeviceSynchronize)
 *   - Single-source DRY reuse of scar_cuda_common.cuh (scar_dev_fwht64_2stage_smem,
 *     scar_warp_reduce_sum_f64, SCAR_CUDA_CHECK, scar_ternary_row_bytes, scar_unpack_ternary_elem)
 *   - Thread-safe, multi-GPU, multi-stream-safe LUT cache via static host tables +
 *     cudaEventRecord / cudaStreamWaitEvent (zero stack UAF, zero cross-stream race)
 *   - Explicit d_blob_base device pointer parameter (zero host-pointer GPU dereference)
 *   - CHG-05: Unit lattice codeword FWHT-64 * 0.125 * signs64 BEFORE post-butterfly bscale
 *     with exact 2^{-10}/2^{+10} split above 1e35f
 *   - Gate G0 sentinel (-1.0f), overflow-safe combined-exponent Ruiz unscaling, 64-bit POPCNT
 *   - 2-pass O(dim * eff_rank) in-place-safe Behrens-Scharf / GoldenSlice oblique projector
 */

#include "scar_cuda_common.cuh"
#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"

#include <mutex>

using CudaSci2DParams      = ScarGpuSci2DGatherParams;
using CudaSci2DQuantParams = ScarGpuSci2DQuantParams;
using CudaNdSynthParams    = ScarGpuNdSynthParams;
using CudaNdProjParams     = ScarGpuNdProjParams;
using CudaSzr6UnpackParams = ScarGpuSzr6UnpackParams;

union ScarCudaBlk64Smem {
    float    f[64];
    uint32_t u[64];
};

__device__ static __forceinline__ uint64_t cuda_popcnt_lookup(
    const uint8_t* base,
    uint32_t sec_off,
    uint32_t dir_words,
    uint32_t active_cnt,
    uint32_t blk
) {
    if (sec_off == 0u || active_cnt == 0u) return 0ULL;
    const uint64_t* dir = reinterpret_cast<const uint64_t*>(base + sec_off + 8u);
    const uint64_t* words = dir + dir_words;
    const uint32_t* pref = reinterpret_cast<const uint32_t*>(words + active_cnt);
    uint32_t w = blk >> 6;
    if (w >= dir_words) return 0ULL;
    uint64_t slot = 0ULL;
    if (!scar_core_popcnt_dir_slot_u64(dir[w], pref[w], blk & 63u, active_cnt, &slot)) return 0ULL;
    return words[slot];
}

/* Uses canonical SCAR_HD scar_unscale_bilateral_2e_f64() + scar_apply_bscale_f64() from scar_math_2e.h */

/* Single-source SC2DSCAR v2 Block-64 decode core (shared by gather & full-matrix decode).
 * Caller MUST pass a pure __shared__ ScarCudaBlk64Smem& (CUDA Law 6 — zero generic address space). */
__device__ static __forceinline__ void scar_cuda_sci2d_decode_one_block64(
    const uint8_t* blob,
    const float*   e8_lut,
    const float*   d4_lut_default,
    const float*   signs64,
    const CudaSci2DParams& P,
    uint32_t r,
    uint32_t cb,
    uint32_t tid,
    ScarCudaBlk64Smem& s_blk,
    uint32_t* out_u32,
    uint32_t* out_valid
) {
    uint32_t c0 = cb << 6;
    uint32_t rem = P.cols - c0;
    uint32_t valid = (rem >= 64u) ? 64u : rem;
    *out_valid = valid;

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        const uint32_t* raw_u = reinterpret_cast<const uint32_t*>(blob + P.codes_offset);
        *out_u32 = (tid < valid) ? raw_u[static_cast<size_t>(r) * P.cols + (c0 + tid)] : 0u;
        __syncthreads();
        return;
    }

    uint32_t blk = r * P.blocks_per_row + cb;
    const float* scales = reinterpret_cast<const float*>(blob + P.scales_offset);
    float bscale = scar_core_sanitize_f32(scales[blk]);
    uint64_t zm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u)
                      ? cuda_popcnt_lookup(blob, P.zmask_offset, P.dir_words, P.zmask_active_cnt, blk)
                      : 0ULL;
    uint64_t nzm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK) != 0u)
                       ? cuda_popcnt_lookup(blob, P.nzero_offset, P.dir_words, P.nzero_active_cnt, blk)
                       : 0ULL;
    uint64_t nm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                      ? cuda_popcnt_lookup(blob, P.nan_offset, P.dir_words, P.nan_active_cnt, blk)
                      : 0ULL;

    /* Gate G0 fast path ONLY for negative sentinel (-1.0f) or (bscale == 0.0f && scar_rank == 0) */
    if (bscale < 0.0f || (bscale == 0.0f && P.scar_rank == 0u)) {
        uint32_t g0_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1ULL) != 0ULL) {
                g0_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((nzm >> tid) & 1ULL) != 0ULL) {
                g0_bits = SCAR_IEEE_F32_NEG_ZERO_BITS;
            }
        }
        s_blk.u[tid] = g0_bits;
        __syncthreads();
    } else {
        /* CHG-05 / P0-12: Load UNIT lattice codeword FIRST, apply FWHT-64 * 0.125 * signs64
         * via canonical scar_dev_fwht64_2stage_smem, then multiply bscale in FP64. */
        double lat_d = 0.0;
        if (bscale > 0.0f) {
            float cw = 0.0f;
            if (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                uint8_t code = blob[P.codes_offset + static_cast<size_t>(blk) * 8u + (tid >> 3)];
                cw = e8_lut[static_cast<uint32_t>(code) * 8u + (tid & 7u)];
            } else {
                const float* d4 = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u)
                                      ? (scales + P.num_blocks)
                                      : d4_lut_default;
                uint8_t code = blob[P.codes_offset + static_cast<size_t>(blk) * 16u + (tid >> 2)];
                cw = scar_core_sanitize_f32(d4[static_cast<uint32_t>(code) * 4u + (tid & 3u)]);
            }
            float v = scar_dev_fwht64_2stage_smem(cw, signs64[tid], static_cast<int>(tid), s_blk.f, 1);
            lat_d = scar_apply_bscale_f64(v, bscale);
        }

        uint32_t out_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1ULL) != 0ULL) {
                out_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((zm >> tid) & 1ULL) != 0ULL) {
                out_bits = (((nzm >> tid) & 1ULL) != 0ULL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0u;
            } else {
                double sc_v = 0.0;
                if (P.scar_rank > 0u) {
                    const float* gammas = reinterpret_cast<const float*>(blob + P.gamma_offset);
                    uint32_t ta_rb = scar_ternary_row_bytes(P.cols);
                    uint32_t tb_rb = scar_ternary_row_bytes(P.scar_rank);
                    const uint8_t* tb_row = blob + P.tb_offset + static_cast<size_t>(r) * tb_rb;
                    uint32_t c = c0 + tid;
                    for (uint32_t k = 0u; k < P.scar_rank; ++k) {
                        float bv = scar_unpack_ternary_elem(tb_row, static_cast<size_t>(k));
                        if (bv == 0.0f) continue;
                        const uint8_t* ta_row = blob + P.ta_offset + static_cast<size_t>(k) * ta_rb;
                        float av = scar_unpack_ternary_elem(ta_row, static_cast<size_t>(c));
                        if (av == 0.0f) continue;
                        sc_v += static_cast<double>(bv * av) * static_cast<double>(scar_core_sanitize_f32(gammas[k]));
                    }
                }
                const uint8_t* p_deq = blob + P.deq_offset;
                const uint16_t* row_m = reinterpret_cast<const uint16_t*>(p_deq);
                const int16_t*  row_e = reinterpret_cast<const int16_t*>(p_deq + static_cast<size_t>(P.rows) * 2u);
                const uint16_t* col_m = reinterpret_cast<const uint16_t*>(p_deq + static_cast<size_t>(P.rows) * 4u);
                const int16_t*  col_e = reinterpret_cast<const int16_t*>(p_deq + static_cast<size_t>(P.rows) * 4u + static_cast<size_t>(P.cols) * 2u);
                uint32_t c = c0 + tid;
                float rmq = scar_core_sanitize_f32(scar_f16_bits_to_f32(row_m[r]));
                float cmq = scar_core_sanitize_f32(scar_f16_bits_to_f32(col_m[c]));
                float out_v = scar_unscale_bilateral_2e_f64(sc_v + lat_d, rmq, row_e[r], cmq, col_e[c]);
                out_bits = scar_f32_to_bits(out_v);
            }
        }
        s_blk.u[tid] = out_bits;
        __syncthreads();
    }

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u && P.num_spikes > 0u && tid < valid) {
        const uint32_t* row_offs = reinterpret_cast<const uint32_t*>(blob + P.spikes_offset);
        size_t offs_aligned = SCAR_ALIGN64((static_cast<size_t>(P.rows) + 1u) * sizeof(uint32_t));
        const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(blob + P.spikes_offset + offs_aligned);
        uint32_t lo = row_offs[r];
        uint32_t hi = row_offs[r + 1u];
        uint32_t target_c = c0 + tid;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (sp_u32[static_cast<size_t>(mid) * 2u] < target_c) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < row_offs[r + 1u] && sp_u32[static_cast<size_t>(lo) * 2u] == target_c) {
            s_blk.u[tid] = sp_u32[static_cast<size_t>(lo) * 2u + 1u];
        }
    }
    __syncthreads();
    *out_u32 = (tid < valid) ? s_blk.u[tid] : 0u;
    __syncthreads();
}

__global__ void scar_cuda_sci2d_gather_kernel(
    const uint8_t* blob,
    const float*   __restrict__ e8_lut,
    const float*   d4_lut_default,
    const float*   __restrict__ signs64,
    const uint32_t* __restrict__ row_indices,
    const uint32_t* __restrict__ col_blk_indices,
    float*         out_blocks64,
    CudaSci2DParams P
) {
    uint32_t tid = threadIdx.x;
    if (tid >= 64u) return;
    __shared__ ScarCudaBlk64Smem s_blk;

    /* Grid-stride loop in uint64_t supports arbitrary num_queries <= UINT32_MAX without wrap hang */
    #pragma unroll 1
    for (uint64_t q = static_cast<uint64_t>(blockIdx.x);
         q < static_cast<uint64_t>(P.num_queries);
         q += static_cast<uint64_t>(gridDim.x)) {
        uint32_t r = row_indices[q];
        uint32_t cb = col_blk_indices[q];
        uint32_t* out_u = reinterpret_cast<uint32_t*>(out_blocks64 + static_cast<size_t>(q) * 64u);
        if (r >= P.rows || cb >= P.blocks_per_row) {
            out_u[tid] = 0u;
            __syncthreads();
            continue;
        }
        uint32_t out_u32 = 0u;
        uint32_t valid = 0u;
        scar_cuda_sci2d_decode_one_block64(
            blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_blk, &out_u32, &valid
        );
        out_u[tid] = (tid < valid) ? out_u32 : 0u;
        __syncthreads();
    }
}

__global__ void scar_cuda_sci2d_decode_kernel(
    const uint8_t* blob,
    const float*   __restrict__ e8_lut,
    const float*   d4_lut_default,
    const float*   __restrict__ signs64,
    float*         out_mat,
    CudaSci2DParams P
) {
    uint32_t tid = threadIdx.x;
    if (tid >= 64u) return;
    __shared__ ScarCudaBlk64Smem s_blk;

    #pragma unroll 1
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x);
         blk < static_cast<uint64_t>(P.num_blocks);
         blk += static_cast<uint64_t>(gridDim.x)) {
        uint32_t blk32 = static_cast<uint32_t>(blk);
        uint32_t r = blk32 / P.blocks_per_row;
        uint32_t cb = blk32 - r * P.blocks_per_row;
        if (r >= P.rows || cb >= P.blocks_per_row) {
            __syncthreads();
            continue;
        }
        uint32_t out_u32 = 0u;
        uint32_t valid = 0u;
        scar_cuda_sci2d_decode_one_block64(
            blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_blk, &out_u32, &valid
        );
        if (tid < valid) {
            uint32_t* out_u = reinterpret_cast<uint32_t*>(out_mat);
            out_u[static_cast<size_t>(r) * P.cols + ((cb << 6) + tid)] = out_u32;
        }
        __syncthreads();
    }
}

struct ScarCudaQuant64Smem {
    float    s_z[64];
    float    s_work[64];
    float    s_best_u[64];
    float    s_cand_u[64];
    float    s_d4[256][4];
    float    s_d4_hn2[256];
    uint8_t  s_best_c[16];
    uint8_t  s_cand_c[16];
};

__device__ static __forceinline__ double scar_cuda_sci2d_quant_eval_cand64(
    ScarCudaQuant64Smem& sm,
    const float* e8_lut,
    float d4_max,
    int d4_has_tiny,
    uint32_t codec_mode,
    float sc_try,
    int tid,
    double* out_sc_eq
) {
    float inv_sc = scar_core_quant_safe_inv_scale_f32(sc_try);
    int warp = tid >> 5;
    int wlane = tid & 31;

    if (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
        if (tid < 8) {
            float v8[8];
            int base8 = tid << 3;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                v8[d] = scar_core_sanitize_f32(sm.s_z[base8 + d] * inv_sc);
            }
            sm.s_cand_c[tid] = scar_core_conway_sloane_encode_vec8(v8);
        }
        __syncthreads();
        uint32_t code = static_cast<uint32_t>(sm.s_cand_c[tid >> 3]);
        sm.s_cand_u[tid] = e8_lut[code * 8u + (tid & 7)];
        __syncthreads();
    } else {
        int tet = tid >> 2;
        int lane = tid & 3;
        int base4 = tet << 2;
        float v0 = scar_core_sanitize_f32(sm.s_z[base4 + 0] * inv_sc);
        float v1 = scar_core_sanitize_f32(sm.s_z[base4 + 1] * inv_sc);
        float v2 = scar_core_sanitize_f32(sm.s_z[base4 + 2] * inv_sc);
        float v3 = scar_core_sanitize_f32(sm.s_z[base4 + 3] * inv_sc);
        float amax_v4 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));

        double best_s = 0.0;
        uint32_t best_c = 0u;
        if (amax_v4 > 0.0f) {
            int c_start = lane << 6;
            int c_end   = c_start + 64;
            if (amax_v4 > SCAR_QUANT_D4_AMAX_F64_THRESH_F32 ||
                d4_max > SCAR_QUANT_D4_AMAX_F64_THRESH_F32 ||
                amax_v4 < SCAR_QUANT_D4_AMIN_F64_THRESH_F32 ||
                d4_has_tiny != 0) {
                double xd0 = static_cast<double>(v0);
                double xd1 = static_cast<double>(v1);
                double xd2 = static_cast<double>(v2);
                double xd3 = static_cast<double>(v3);
                for (int c = c_start; c < c_end; ++c) {
                    if (c == 0) continue;
                    double u0 = static_cast<double>(sm.s_d4[c][0]);
                    double u1 = static_cast<double>(sm.s_d4[c][1]);
                    double u2 = static_cast<double>(sm.s_d4[c][2]);
                    double u3 = static_cast<double>(sm.s_d4[c][3]);
                    double sc = (xd0 * u0 + xd1 * u1 + xd2 * u2 + xd3 * u3)
                              - 0.5 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3);
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = static_cast<uint32_t>(c);
                    }
                }
            } else {
                float best_sf = 0.0f;
                for (int c = c_start; c < c_end; ++c) {
                    if (c == 0) continue;
                    float sc = ((v0 * sm.s_d4[c][0] + v2 * sm.s_d4[c][2])
                              + (v1 * sm.s_d4[c][1] + v3 * sm.s_d4[c][3]))
                              - sm.s_d4_hn2[c];
                    if (sc > best_sf) {
                        best_sf = sc;
                        best_c = static_cast<uint32_t>(c);
                    }
                }
                best_s = static_cast<double>(best_sf);
            }
        }
        double os1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, best_s, 1);
        uint32_t oc1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, best_c, 1);
        if (os1 > best_s || (os1 == best_s && oc1 < best_c)) { best_s = os1; best_c = oc1; }
        double os2 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, best_s, 2);
        uint32_t oc2 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, best_c, 2);
        if (os2 > best_s || (os2 == best_s && oc2 < best_c)) { best_s = os2; best_c = oc2; }
        if (lane == 0) sm.s_cand_c[tet] = static_cast<uint8_t>(best_c);
        __syncthreads();
        uint32_t code = static_cast<uint32_t>(sm.s_cand_c[tet]);
        sm.s_cand_u[tid] = sm.s_d4[code][lane];
        __syncthreads();
    }

    double zi = static_cast<double>(sm.s_z[tid]);
    double ui = static_cast<double>(sm.s_cand_u[tid]);
    double dot_zu = scar_dev_coop64_reduce_sum_f64(zi * ui, warp, wlane);
    double dot_uu = scar_dev_coop64_reduce_sum_f64(ui * ui, warp, wlane);
    double sc_eq = (dot_uu > 0.0 && dot_zu > 0.0) ? (dot_zu / dot_uu) : 0.0;
    *out_sc_eq = sc_eq;
    double di = zi - sc_eq * ui;
    return scar_dev_coop64_reduce_sum_f64(di * di, warp, wlane);
}

__device__ static __forceinline__ void scar_cuda_sci2d_quant_write_zero_blk(
    uint64_t blk,
    int tid,
    uint32_t code_bytes,
    float scale_val,
    uint8_t* out_codes,
    float* out_scales,
    float* out_rec,
    uint32_t has_out_rec
) {
    if (tid == 0) out_scales[blk] = scale_val;
    if (static_cast<uint32_t>(tid) < code_bytes) {
        out_codes[static_cast<size_t>(blk) * code_bytes + static_cast<size_t>(tid)] = 0u;
    }
    if (has_out_rec != 0u && out_rec != nullptr) {
        out_rec[static_cast<size_t>(blk) * 64u + static_cast<size_t>(tid)] = 0.0f;
    }
}

__device__ static __forceinline__ void scar_cuda_sci2d_quant_commit_best(
    ScarCudaQuant64Smem& sm,
    int tid,
    uint32_t code_bytes
) {
    sm.s_best_u[tid] = sm.s_cand_u[tid];
    if (static_cast<uint32_t>(tid) < code_bytes) {
        sm.s_best_c[tid] = sm.s_cand_c[tid];
    }
}

__global__ void scar_cuda_sci2d_quantize_blocks_kernel(
    const float* blocks64_in,
    const float* __restrict__ e8_lut,
    const float* __restrict__ d4_lut,
    const float* __restrict__ signs64,
    uint8_t*     out_codes,
    float*       out_scales,
    float*       out_rec,
    CudaSci2DQuantParams P
) {
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= 64) return;
    int warp = tid >> 5;
    int wlane = tid & 31;
    __shared__ ScarCudaQuant64Smem sm;

    const uint32_t use_e8 = (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1u : 0u;
    const uint32_t code_bytes = use_e8 ? 8u : 16u;

    /* Stage D4 LUT once per CTA across all grid-stride blocks (tracking both max and any tiny <1e-12f)! */
    float d4_max = 0.0f;
    int   d4_has_tiny = 0;
    if (use_e8 == 0u) {
        float loc_max = 0.0f;
        float loc_tiny = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int c = tid + (k << 6);
            if (c == 0) {
                sm.s_d4[0][0] = 0.0f; sm.s_d4[0][1] = 0.0f; sm.s_d4[0][2] = 0.0f; sm.s_d4[0][3] = 0.0f;
                sm.s_d4_hn2[0] = 0.0f;
            } else {
                float u0 = scar_core_sanitize_f32(d4_lut[c * 4 + 0]);
                float u1 = scar_core_sanitize_f32(d4_lut[c * 4 + 1]);
                float u2 = scar_core_sanitize_f32(d4_lut[c * 4 + 2]);
                float u3 = scar_core_sanitize_f32(d4_lut[c * 4 + 3]);
                sm.s_d4[c][0] = u0; sm.s_d4[c][1] = u1; sm.s_d4[c][2] = u2; sm.s_d4[c][3] = u3;
                float a0 = fabsf(u0), a1 = fabsf(u1), a2 = fabsf(u2), a3 = fabsf(u3);
                float am = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
                if (am > loc_max) loc_max = am;
                if ((a0 > 0.0f && a0 < SCAR_QUANT_D4_AMIN_F64_THRESH_F32) ||
                    (a1 > 0.0f && a1 < SCAR_QUANT_D4_AMIN_F64_THRESH_F32) ||
                    (a2 > 0.0f && a2 < SCAR_QUANT_D4_AMIN_F64_THRESH_F32) ||
                    (a3 > 0.0f && a3 < SCAR_QUANT_D4_AMIN_F64_THRESH_F32)) {
                    loc_tiny = 1.0f;
                }
                double d0 = static_cast<double>(u0), d1 = static_cast<double>(u1);
                double d2 = static_cast<double>(u2), d3 = static_cast<double>(u3);
                sm.s_d4_hn2[c] = scar_dev_clamp_f64_to_f32(0.5 * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3));
            }
        }
        __syncthreads();
        d4_max = scar_dev_coop64_reduce_amax_f32(loc_max, warp, wlane);
        d4_has_tiny = (scar_dev_coop64_reduce_amax_f32(loc_tiny, warp, wlane) > 0.0f) ? 1 : 0;
    }

    float sg = (P.has_signs64 != 0u) ? scar_core_sanitize_f32(signs64[tid]) : 1.0f;

    #pragma unroll 1
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x);
         blk < static_cast<uint64_t>(P.num_blocks);
         blk += static_cast<uint64_t>(gridDim.x)) {
        float xi = scar_core_sanitize_f32(blocks64_in[static_cast<size_t>(blk) * 64u + static_cast<size_t>(tid)]);
        float max_in = scar_dev_coop64_reduce_amax_f32(fabsf(xi), warp, wlane);
        float zero_scale = (P.emit_g0_mask != 0u) ? SCAR_SCI2D_G0_SCALE_SENTINEL : 0.0f;
        if (max_in == 0.0f) {
            scar_cuda_sci2d_quant_write_zero_blk(
                blk, tid, code_bytes, zero_scale, out_codes, out_scales, out_rec, P.has_out_rec
            );
            __syncthreads();
            continue;
        }

        int be_exp = 0;
        if (max_in < SCAR_QUANT_PRESCALE_LO_F32 || max_in > SCAR_QUANT_PRESCALE_HI_F32) {
            float bs1 = 1.0f, bs2 = 1.0f, binv1 = 1.0f, binv2 = 1.0f;
            int bis_z = 0;
            scar_pow2_scales_from_amax_2e(max_in, &bs1, &bs2, &binv1, &binv2, &be_exp, &bis_z);
            (void)binv1; (void)binv2;
            if (bis_z) {
                scar_cuda_sci2d_quant_write_zero_blk(
                    blk, tid, code_bytes, zero_scale, out_codes, out_scales, out_rec, P.has_out_rec
                );
                __syncthreads();
                continue;
            }
            xi = (xi * bs1) * bs2;
        }

        float zi = scar_dev_fwht64_2stage_smem(xi, sg, tid, sm.s_work, 0);
        zi = scar_core_sanitize_f32(zi);
        sm.s_z[tid] = zi;
        __syncthreads();

        double sum_sq = scar_dev_coop64_reduce_sum_f64(static_cast<double>(zi) * static_cast<double>(zi), warp, wlane);
        float rms = static_cast<float>(sqrt(sum_sq * (1.0 / 64.0)));
        float max_z = scar_dev_coop64_reduce_amax_f32(fabsf(zi), warp, wlane);

        double sc_eq_d = 0.0;
        if (P.biorthogonal != 0u) {
            float cands[3];
            scar_core_quant_build_cands3(static_cast<int>(use_e8), rms, max_z, cands);
            double best_err = scar_cuda_sci2d_quant_eval_cand64(
                sm, e8_lut, d4_max, d4_has_tiny, P.codec_mode, cands[0], tid, &sc_eq_d
            );
            scar_cuda_sci2d_quant_commit_best(sm, tid, code_bytes);
            __syncthreads();

            #pragma unroll 1
            for (int ci = 1; ci < 3; ++ci) {
                if (!(cands[ci] > SCAR_QUANT_SCALE_MIN_F32) || !scar_core_isfinite_f32(cands[ci])) continue;
                double sc_t = 0.0;
                double err_t = scar_cuda_sci2d_quant_eval_cand64(
                    sm, e8_lut, d4_max, d4_has_tiny, P.codec_mode, cands[ci], tid, &sc_t
                );
                if (err_t < best_err) {
                    best_err = err_t;
                    sc_eq_d = sc_t;
                    scar_cuda_sci2d_quant_commit_best(sm, tid, code_bytes);
                }
                __syncthreads();
            }
            if (sc_eq_d > static_cast<double>(SCAR_QUANT_SCALE_MIN_F32) && scar_isfinite_f64(sc_eq_d)) {
                float sc2 = scar_dev_clamp_f64_to_f32(sc_eq_d);
                if (sc2 > SCAR_QUANT_SCALE_MIN_F32 && scar_core_isfinite_f32(sc2)) {
                    double sc_eq_d2 = 0.0;
                    double err2 = scar_cuda_sci2d_quant_eval_cand64(
                        sm, e8_lut, d4_max, d4_has_tiny, P.codec_mode, sc2, tid, &sc_eq_d2
                    );
                    if (err2 < best_err) {
                        sc_eq_d = sc_eq_d2;
                        scar_cuda_sci2d_quant_commit_best(sm, tid, code_bytes);
                    }
                    __syncthreads();
                }
            }
        } else {
            float sc_init = scar_core_quant_init_scale_f32(
                static_cast<int>(use_e8), (P.init_by_rms != 0u) ? 1 : 0, rms, max_z
            );
            (void)scar_cuda_sci2d_quant_eval_cand64(
                sm, e8_lut, d4_max, d4_has_tiny, P.codec_mode, sc_init, tid, &sc_eq_d
            );
            scar_cuda_sci2d_quant_commit_best(sm, tid, code_bytes);
            __syncthreads();
        }

        float sc_opt = (sc_eq_d > 0.0)
            ? scar_dev_clamp_f64_to_f32(scar_scale_pow2_f64(sc_eq_d, be_exp))
            : 0.0f;
        if (sc_opt == 0.0f) {
            scar_cuda_sci2d_quant_write_zero_blk(
                blk, tid, code_bytes, 0.0f, out_codes, out_scales, out_rec, P.has_out_rec
            );
        } else {
            if (tid == 0) out_scales[blk] = sc_opt;
            if (static_cast<uint32_t>(tid) < code_bytes) {
                out_codes[static_cast<size_t>(blk) * code_bytes + static_cast<size_t>(tid)] = sm.s_best_c[tid];
            }
            if (P.has_out_rec != 0u && out_rec != nullptr) {
                float u_best = sm.s_best_u[tid];
                float u_amax = scar_dev_coop64_reduce_amax_f32(fabsf(u_best), warp, wlane);
                int e_u_rec = 0;
                if (u_amax > 0.0f && (u_amax < SCAR_QUANT_PRESCALE_LO_F32 || u_amax > SCAR_QUANT_PRESCALE_HI_F32)) {
                    float us1 = 1.0f, us2 = 1.0f, uis1 = 1.0f, uis2 = 1.0f;
                    int u_iz = 0;
                    scar_pow2_scales_from_amax_2e(u_amax, &us1, &us2, &uis1, &uis2, &e_u_rec, &u_iz);
                    (void)uis1; (void)uis2;
                    u_best = (u_iz == 0) ? ((u_best * us1) * us2) : 0.0f;
                }
                float s_lat = scar_dev_fwht64_2stage_smem(u_best, sg, tid, sm.s_work, P.has_signs64 != 0u ? 1 : 0);
                out_rec[static_cast<size_t>(blk) * 64u + static_cast<size_t>(tid)] = (e_u_rec != 0)
                    ? scar_dev_clamp_f64_to_f32(scar_scale_pow2_f64(static_cast<double>(s_lat) * static_cast<double>(sc_opt), e_u_rec))
                    : scar_core_apply_bscale_split_f32(s_lat, sc_opt);
            }
        }
        __syncthreads();
    }
}

/* FP16 normal minimum (2^-14): intra-tile contrast + FP64 L2-norm helper for Dekker-WMMA Gram. */
#define SCAR_DEKKER_FP16_NORM_MIN_F64 6.103515625e-5

SCAR_DEV uint8_t scar_dev_dekker_is_hi_contrast_f32(float amax, float min_nz) {
    if (!(amax > 0.0f) || !(min_nz < FLT_MAX)) return 0u;
    double d_am = static_cast<double>(amax);
    double d_mn = static_cast<double>(min_nz);
    bool is_fast = (amax >= SCAR_DEKKER_FAST_AMAX_LO_F32 && amax <= SCAR_DEKKER_FAST_AMAX_HI_F32);
    double thresh = is_fast ? SCAR_DEKKER_FP16_NORM_MIN_F64 : (d_am * SCAR_DEKKER_FP16_NORM_MIN_F64);
    return (d_mn < thresh) ? 1u : 0u;
}

template <int N, int GroupThreads>
SCAR_DEV uint8_t scar_dev_dekker_group_hi_contrast_f32(
    const float vals[N],
    double& out_n2
) {
    static_assert(GroupThreads == 1 || GroupThreads == 2 || GroupThreads == 4,
                  "GroupThreads must be 1, 2, or 4");
    float am = 0.0f;
    float mn = FLT_MAX;
    double n2 = 0.0;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float av = fabsf(vals[j]);
        if (av > am) am = av;
        if (av > 0.0f && av < mn) mn = av;
        double dv = static_cast<double>(av);
        n2 += dv * dv;
    }
    if constexpr (GroupThreads >= 4) {
        am = fmaxf(am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, am, 2));
        mn = fminf(mn, __shfl_xor_sync(SCAR_FULL_WARP_MASK, mn, 2));
        n2 += __shfl_xor_sync(SCAR_FULL_WARP_MASK, n2, 2);
    }
    if constexpr (GroupThreads >= 2) {
        am = fmaxf(am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, am, 1));
        mn = fminf(mn, __shfl_xor_sync(SCAR_FULL_WARP_MASK, mn, 1));
        n2 += __shfl_xor_sync(SCAR_FULL_WARP_MASK, n2, 1);
    }
    out_n2 = n2;
    return scar_dev_dekker_is_hi_contrast_f32(am, mn);
}

/* Coalesced 64-frame Tiled Native-FP64 Oblique Projector (20.31 KiB = 20,800 B <= 48 KiB SMEM, 100% in-place safe):
 * 128 threads = 2 x 64 (ry = tid>>6 in 0..1, fx = tid&63 in 0..63 -> 100% coalesced 128B HBM bursts!).
 * Shares 1x coalesced HBM read of x_in across all ranks via s_x[8][65] in Pass 1 and executes 100% native
 * 53-bit IEEE-754 double precision in both Pass 1 (U_tilde_j^T @ X) and Pass 2 (X - U_j @ s_coeff),
 * saturating A100/H100 HBM bandwidth at 2x SM occupancy with 0-ULP immunity to multi-rank/jammer cancellation. */
__global__ void scar_cuda_oblique_proj_apply_tiled64_f64_kernel(
    const float* __restrict__ u_j,
    const float* __restrict__ u_tilde_j,
    const float* x_in,
    float*       x_out,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
) {
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= 128 || eff_rank == 0u || eff_rank > 32u) return;

    __shared__ double s_coeff[32][65];
    __shared__ double s_x[8][65];

    const int ry = tid >> 6;  /* 0..1 */
    const int fx = tid & 63;  /* 0..63 (64 contiguous frames = 2x 128B bursts) */
    const uint64_t n_tiles64 = (static_cast<uint64_t>(num_frames) + 63ULL) >> 6;

    #pragma unroll 1
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < n_tiles64; tile += static_cast<uint64_t>(gridDim.x)) {
        uint64_t t0 = tile << 6;
        uint64_t tc = t0 + static_cast<uint64_t>(fx);
        const bool valid_t = (tc < static_cast<uint64_t>(num_frames));

        double acc[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) acc[q] = 0.0;

        /* Pass 1: Shared 1x coalesced HBM load of x_in[d0..d0+7][t0..t0+63] + FP64 rank accumulation */
        #pragma unroll 1
        for (uint64_t d0 = 0ULL; d0 < static_cast<uint64_t>(dim); d0 += 8ULL) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int r_loc = ry + (s << 1); /* 0..7 */
                uint64_t dr = d0 + static_cast<uint64_t>(r_loc);
                s_x[r_loc][fx] = (valid_t && dr < static_cast<uint64_t>(dim))
                    ? static_cast<double>(scar_core_sanitize_f32(
                          x_in[static_cast<size_t>(dr) * num_frames + static_cast<size_t>(tc)]))
                    : 0.0;
            }
            __syncthreads();

            if (valid_t) {
                uint64_t k_end = (static_cast<uint64_t>(dim) - d0 < 8ULL) ? (static_cast<uint64_t>(dim) - d0) : 8ULL;
                for (uint64_t k = 0ULL; k < k_end; ++k) {
                    double xk = s_x[k][fx];
                    const float* ut_row = u_tilde_j + static_cast<size_t>(d0 + k) * eff_rank;
                    for (uint32_t r = static_cast<uint32_t>(ry); r < eff_rank; r += 2u) {
                        double ut = static_cast<double>(scar_core_sanitize_f32(ut_row[r]));
                        acc[r >> 1] += ut * xk;
                    }
                }
            }
            __syncthreads();
        }

        for (uint32_t r = static_cast<uint32_t>(ry); r < eff_rank; r += 2u) {
            s_coeff[r][fx] = acc[r >> 1];
        }
        __syncthreads();

        /* Pass 2: Coalesced in-place-safe write X_out[d, tc] = X_in[d, tc] - U_j[d, :] @ s_coeff[:, fx] */
        if (valid_t) {
            for (uint64_t d = static_cast<uint64_t>(ry); d < static_cast<uint64_t>(dim); d += 2ULL) {
                size_t off = static_cast<size_t>(d) * num_frames + static_cast<size_t>(tc);
                double xv = static_cast<double>(scar_core_sanitize_f32(x_in[off]));
                double sub = 0.0;
                const float* uj_row = u_j + static_cast<size_t>(d) * eff_rank;
                for (uint32_t r = 0u; r < eff_rank; ++r) {
                    sub += static_cast<double>(scar_core_sanitize_f32(uj_row[r])) * s_coeff[r][fx];
                }
                x_out[off] = scar_dev_clamp_f64_to_f32(xv - sub);
            }
        }
        __syncthreads();
    }
}

/* Single-source K-range 32x32x64 symmetric Dekker-WMMA tile engine (shared by single-pass and tall-skinny Split-K Gram!). */
SCAR_DEV void scar_dev_gram_sym_tile32_k64_range(
    const float* d_mat,
    uint32_t rows,
    uint32_t cols,
    uint32_t r0,
    uint32_t c0,
    bool is_diag,
    uint64_t k_beg,
    uint64_t k_end,
    ScarDekkerWmmaSmem32x32K64& sm,
    double s_row_n2_a[32],
    double s_row_n2_b[32],
    uint8_t s_row_hi_c_a[32],
    uint8_t s_row_hi_c_b[32],
    double acc8[8],
    int tid
) {
    if (tid < 32) {
        s_row_n2_a[tid]   = 0.0;
        s_row_n2_b[tid]   = 0.0;
        s_row_hi_c_a[tid] = 0u;
        s_row_hi_c_b[tid] = 0u;
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 8; ++u) acc8[u] = 0.0;

    int lr = tid >> 2;
    int lsub = tid & 3;

    #pragma unroll 1
    for (uint64_t k0 = k_beg; k0 < k_end; k0 += 64ULL) {
        float a16[16];
        uint32_t ra = r0 + static_cast<uint32_t>(lr);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint64_t kc = k0 + static_cast<uint64_t>(j * 4 + lsub);
            float va = (ra < rows && kc < k_end)
                ? scar_core_sanitize_f32(d_mat[static_cast<size_t>(ra) * cols + static_cast<size_t>(kc)])
                : 0.0f;
            a16[j] = va;
            sm.a.f_stage[lr][j * 4 + lsub] = va;
        }
        {
            double a_n2 = 0.0;
            uint8_t a_hc = scar_dev_dekker_group_hi_contrast_f32<16, 4>(a16, a_n2);
            if (lsub == 0) {
                if (a_hc != 0u) s_row_hi_c_a[lr] = 1u;
                s_row_n2_a[lr] += a_n2;
            }
        }
        if (!is_diag) {
            float b16[16];
            uint32_t rb = c0 + static_cast<uint32_t>(lr);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint64_t kc = k0 + static_cast<uint64_t>(j * 4 + lsub);
                float vb = (rb < rows && kc < k_end)
                    ? scar_core_sanitize_f32(d_mat[static_cast<size_t>(rb) * cols + static_cast<size_t>(kc)])
                    : 0.0f;
                b16[j] = vb;
                sm.b.f_stage[lr][j * 4 + lsub] = vb;
            }
            {
                double b_n2 = 0.0;
                uint8_t b_hc = scar_dev_dekker_group_hi_contrast_f32<16, 4>(b16, b_n2);
                if (lsub == 0) {
                    if (b_hc != 0u) s_row_hi_c_b[lr] = 1u;
                    s_row_n2_b[lr] += b_n2;
                }
            }
            scar_dev_dekker_wmma_step_32x32_k64<false>(sm, acc8, tid, 0);
        } else {
            scar_dev_dekker_wmma_step_32x32_k64<true>(sm, acc8, tid, 0);
        }
    }
}

/* Single-source a posteriori Cauchy-Schwarz (kMinCos=0.20) + contrast FP64 certification & symmetric Gram write. */
SCAR_DEV void scar_dev_gram_sym_certify_and_store(
    const float* d_mat,
    float* d_gram,
    uint32_t rows,
    uint32_t cols,
    uint32_t gr,
    uint32_t gc,
    bool is_diag,
    double g_val,
    double n2_a,
    double n2_b,
    uint8_t hc_pair
) {
    constexpr double kMinCos   = 0.20;
    constexpr double kMinCosSq = kMinCos * kMinCos;

    if (is_diag && gc == gr) {
        g_val = n2_a;
    } else {
        bool need_fp64 = (hc_pair != 0u) || !scar_isfinite_f64(g_val);
        if (!need_fp64 && n2_a > 0.0 && n2_b > 0.0) {
            if ((g_val * g_val) < kMinCosSq * (n2_a * n2_b)) {
                need_fp64 = true;
            }
        }
        if (need_fp64) {
            g_val = 0.0;
            const float* row_r = d_mat + static_cast<size_t>(gr) * cols;
            const float* row_c = d_mat + static_cast<size_t>(gc) * cols;
            for (uint64_t k = 0ULL; k < static_cast<uint64_t>(cols); ++k) {
                g_val += static_cast<double>(scar_core_sanitize_f32(row_r[k]))
                       * static_cast<double>(scar_core_sanitize_f32(row_c[k]));
            }
        }
    }
    float gv = scar_dev_clamp_f64_to_f32(g_val);
    d_gram[static_cast<size_t>(gr) * rows + gc] = gv;
    if (!is_diag || gc > gr) {
        d_gram[static_cast<size_t>(gc) * rows + gr] = gv;
    }
}

/* Symmetric Gram G[rows, rows] = M[rows, cols] @ M^T[cols, rows] via M5.5/M5.7 Dekker-WMMA 32x32x64 (23.30 KiB <= 48 KiB):
 * Diagonal tiles execute SymmetricA = true (halves SMEM packing! Exact 0-ULP diagonal directly from s_row_n2_a),
 * upper tiles mirror lower triangle for 2x Tensor Core throughput and bit-exact symmetry G[i, j] == G[j, i].
 * Per-K=64 FP64 flush with IncludeLL = true (scar_dev_dekker_wmma_step_32x32_k64<SymmetricA>) eliminates lo*lo omission
 * and bounds NVIDIA HMMA (K_fma, n_eab) alignment-truncation error independently of cols; certified a posteriori by
 * constant Cauchy-Schwarz guard (|g| >= 0.20 * ||a||_2 * ||b||_2) + intra-tile contrast (> 2^14) (< 5e-5 sm_70..120). */
__global__ void scar_cuda_gram_sym_f32_kernel(
    const float* __restrict__ d_mat,
    float*       d_gram,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t by = blockIdx.y;
    uint32_t bx = blockIdx.x;
    if (by > bx) return;
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= 128) return;

    uint32_t r0 = by << 5;
    uint32_t c0 = bx << 5;
    if (r0 >= rows || c0 >= rows) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ double  s_row_n2_a[32];
    __shared__ double  s_row_n2_b[32];
    __shared__ uint8_t s_row_hi_c_a[32];
    __shared__ uint8_t s_row_hi_c_b[32];

    const bool is_diag = (by == bx);
    double acc8[8];
    scar_dev_gram_sym_tile32_k64_range(
        d_mat, rows, cols, r0, c0, is_diag, 0ULL, static_cast<uint64_t>(cols),
        sm, s_row_n2_a, s_row_n2_b, s_row_hi_c_a, s_row_hi_c_b, acc8, tid
    );

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        uint32_t gr = r0 + static_cast<uint32_t>(rm);
        uint32_t gc = c0 + static_cast<uint32_t>(cn);
        if (gr < rows && gc < rows && (!is_diag || cn >= rm)) {
            uint8_t hc_pair = static_cast<uint8_t>(s_row_hi_c_a[rm] | (is_diag ? s_row_hi_c_a[cn] : s_row_hi_c_b[cn]));
            double n2_a = s_row_n2_a[rm];
            double n2_b = is_diag ? s_row_n2_a[cn] : s_row_n2_b[cn];
            scar_dev_gram_sym_certify_and_store(d_mat, d_gram, rows, cols, gr, gc, is_diag, acc8[u], n2_a, n2_b, hc_pair);
        }
    }
}

/* M5.7 Tall-Skinny Split-K Stage 1: partitions cols into 64-aligned strips across blockIdx.z for full SM saturation! */
__global__ void scar_cuda_gram_sym_splitk_f32_kernel(
    const float* __restrict__ d_mat,
    double*      d_part_g,
    double*      d_part_n2,
    uint8_t*     d_part_hc,
    uint32_t rows,
    uint32_t cols,
    uint32_t split_k
) {
    uint32_t by = blockIdx.y;
    uint32_t bx = blockIdx.x;
    uint32_t kz = blockIdx.z;
    if (by > bx || kz >= split_k) return;
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= 128) return;

    uint32_t r0 = by << 5;
    uint32_t c0 = bx << 5;
    if (r0 >= rows || c0 >= rows) return;

    uint64_t k_beg = 0ULL, k_end = 0ULL;
    scar_dev_splitk_chunk_range_u64(static_cast<uint64_t>(cols), split_k, kz, 6u, &k_beg, &k_end);

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ double  s_row_n2_a[32];
    __shared__ double  s_row_n2_b[32];
    __shared__ uint8_t s_row_hi_c_a[32];
    __shared__ uint8_t s_row_hi_c_b[32];

    const bool is_diag = (by == bx);
    double acc8[8];
    if (k_beg < k_end) {
        scar_dev_gram_sym_tile32_k64_range(
            d_mat, rows, cols, r0, c0, is_diag, k_beg, k_end,
            sm, s_row_n2_a, s_row_n2_b, s_row_hi_c_a, s_row_hi_c_b, acc8, tid
        );
    } else {
        if (tid < 32) {
            s_row_n2_a[tid]   = 0.0;
            s_row_hi_c_a[tid] = 0u;
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc8[u] = 0.0;
        __syncthreads();
    }

    size_t rr_sz = static_cast<size_t>(rows) * static_cast<size_t>(rows);
    double* pg_base = d_part_g + static_cast<size_t>(kz) * rr_sz;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        uint32_t gr = r0 + static_cast<uint32_t>(rm);
        uint32_t gc = c0 + static_cast<uint32_t>(cn);
        if (gr < rows && gc < rows && (!is_diag || cn >= rm)) {
            pg_base[static_cast<size_t>(gr) * rows + gc] = acc8[u];
        }
    }
    if (is_diag && tid < 32) {
        uint32_t gr = r0 + static_cast<uint32_t>(tid);
        if (gr < rows) {
            d_part_n2[static_cast<size_t>(kz) * rows + gr] = s_row_n2_a[tid];
            d_part_hc[static_cast<size_t>(kz) * rows + gr] = s_row_hi_c_a[tid];
        }
    }
}

/* M5.7 Tall-Skinny Split-K Stage 2: reduces FP64 partials and applies identical Cauchy-Schwarz + contrast certification. */
__global__ void scar_cuda_gram_sym_splitk_reduce_kernel(
    const float*   __restrict__ d_mat,
    const double*  __restrict__ d_part_g,
    const double*  __restrict__ d_part_n2,
    const uint8_t* __restrict__ d_part_hc,
    float*         d_gram,
    uint32_t rows,
    uint32_t cols,
    uint32_t split_k
) {
    uint32_t by = blockIdx.y;
    uint32_t bx = blockIdx.x;
    if (by > bx) return;
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= 128) return;

    uint32_t r0 = by << 5;
    uint32_t c0 = bx << 5;
    if (r0 >= rows || c0 >= rows) return;
    const bool is_diag = (by == bx);

    __shared__ double  s_n2_a[32];
    __shared__ double  s_n2_b[32];
    __shared__ uint8_t s_hc_a[32];
    __shared__ uint8_t s_hc_b[32];
    if (tid < 32 || (!is_diag && tid < 64)) {
        const bool is_b = (tid >= 32);
        int loc = is_b ? (tid - 32) : tid;
        uint32_t g_idx = (is_b ? c0 : r0) + static_cast<uint32_t>(loc);
        double n2 = 0.0;
        uint8_t hc = 0u;
        if (g_idx < rows) {
            for (uint32_t kz = 0u; kz < split_k; ++kz) {
                n2 += d_part_n2[static_cast<size_t>(kz) * rows + g_idx];
                hc = static_cast<uint8_t>(hc | d_part_hc[static_cast<size_t>(kz) * rows + g_idx]);
            }
        }
        if (is_b) {
            s_n2_b[loc] = n2;
            s_hc_b[loc] = hc;
        } else {
            s_n2_a[loc] = n2;
            s_hc_a[loc] = hc;
        }
    }
    __syncthreads();

    size_t rr_sz = static_cast<size_t>(rows) * static_cast<size_t>(rows);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        uint32_t gr = r0 + static_cast<uint32_t>(rm);
        uint32_t gc = c0 + static_cast<uint32_t>(cn);
        if (gr < rows && gc < rows && (!is_diag || cn >= rm)) {
            double g_sum = 0.0;
            size_t cell_off = static_cast<size_t>(gr) * rows + gc;
            for (uint32_t kz = 0u; kz < split_k; ++kz) {
                g_sum += d_part_g[static_cast<size_t>(kz) * rr_sz + cell_off];
            }
            uint8_t hc_pair = static_cast<uint8_t>(s_hc_a[rm] | (is_diag ? s_hc_a[cn] : s_hc_b[cn]));
            double n2_a = s_n2_a[rm];
            double n2_b = is_diag ? s_n2_a[cn] : s_n2_b[cn];
            scar_dev_gram_sym_certify_and_store(d_mat, d_gram, rows, cols, gr, gc, is_diag, g_sum, n2_a, n2_b, hc_pair);
        }
    }
}

/* In-place-safe 2-pass O(dim * eff_rank) oblique projector kernel:
 * 1 block per frame (128 threads = 4 warps cooperatively compute c_k = <u_tilde[:,k], x[:,t]>
 * via canonical scar_warp_reduce_sum_f64 BEFORE writing x_out[d, t], eliminating aliasing corruption). */
__global__ void scar_cuda_oblique_proj_apply_kernel(
    const float* u_j,
    const float* u_tilde_j,
    const float* x_in,
    float*       x_out,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
) {
    __shared__ double s_coeffs[SCAR_OBLIQUE_PROJ_MAX_RANK]; /* Supports eff_rank <= 256 per tile */
    uint32_t tid  = threadIdx.x;
    int      warp = static_cast<int>(tid >> 5);
    int      lane = static_cast<int>(tid & 31u);

    #pragma unroll 1
    for (uint64_t t = static_cast<uint64_t>(blockIdx.x);
         t < static_cast<uint64_t>(num_frames);
         t += static_cast<uint64_t>(gridDim.x)) {
        if (eff_rank == 0u) {
            for (uint64_t d = static_cast<uint64_t>(tid);
                 d < static_cast<uint64_t>(dim);
                 d += static_cast<uint64_t>(blockDim.x)) {
                x_out[static_cast<size_t>(d) * num_frames + static_cast<size_t>(t)] =
                    scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + static_cast<size_t>(t)]);
            }
            __syncthreads();
            continue;
        }

        uint32_t r_use = (eff_rank <= SCAR_OBLIQUE_PROJ_MAX_RANK) ? eff_rank : SCAR_OBLIQUE_PROJ_MAX_RANK;
        /* Pass 1: compute all c_k BEFORE modifying x_out (100% in-place safe!) */
        #pragma unroll 1
        for (uint32_t k = 0u; k < r_use; ++k) {
            double partial = 0.0;
            for (uint64_t d = static_cast<uint64_t>(tid);
                 d < static_cast<uint64_t>(dim);
                 d += static_cast<uint64_t>(blockDim.x)) {
                float xv = scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + static_cast<size_t>(t)]);
                partial += static_cast<double>(scar_core_sanitize_f32(u_tilde_j[static_cast<size_t>(d) * eff_rank + k]))
                           * static_cast<double>(xv);
            }
            double ck = scar_dev_coop128_reduce_sum_f64(partial, warp, lane);
            if (tid == 0u) {
                s_coeffs[k] = ck;
            }
            __syncthreads();
        }

        /* Pass 2: subtract U_J * c in O(dim * eff_rank) */
        for (uint64_t d = static_cast<uint64_t>(tid);
             d < static_cast<uint64_t>(dim);
             d += static_cast<uint64_t>(blockDim.x)) {
            double orig = static_cast<double>(scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + static_cast<size_t>(t)]));
            double sub = 0.0;
            const float* uj_row = u_j + static_cast<size_t>(d) * eff_rank;
            for (uint32_t k = 0u; k < r_use; ++k) {
                sub += static_cast<double>(scar_core_sanitize_f32(uj_row[k])) * s_coeffs[k];
            }
            x_out[static_cast<size_t>(d) * num_frames + static_cast<size_t>(t)] = scar_dev_clamp_f64_to_f32(orig - sub);
        }
        __syncthreads();
    }
}

/* Per-device, thread-safe, multi-stream-safe LUT cache (100% Zero-Sync via cudaEvent) */
struct CudaSciDevLuts {
    float*      d_e8_lut;
    float*      d_d4_lut;
    float*      d_signs64;
    cudaEvent_t init_done;
    int         ready;
};

static std::mutex g_cuda_lut_mtx;
static CudaSciDevLuts g_cuda_luts[16] = {};

static int ensure_cuda_dev_luts(cudaStream_t stream, CudaSciDevLuts** out_slot) {
    int dev_id = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev_id));
    if (dev_id < 0 || dev_id >= 16) return -1;
    std::lock_guard<std::mutex> lock(g_cuda_lut_mtx);
    CudaSciDevLuts* slot = &g_cuda_luts[dev_id];
    if (!slot->ready) {
        const float (*h_e8)[8] = scar_get_canonical_e8_lut();
        const float (*h_d4)[4] = scar_sci_get_default_d4_lut();
        const float*  h_sg     = scar_sci_get_default_signs64();
        const size_t e8_bytes = 256u * 8u * sizeof(float);
        const size_t d4_bytes = 256u * 4u * sizeof(float);
        const size_t sg_bytes = 64u * sizeof(float);
        float* t_e8 = nullptr;
        float* t_d4 = nullptr;
        float* t_sg = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&t_e8, e8_bytes) != cudaSuccess ||
            cudaMalloc(&t_d4, d4_bytes) != cudaSuccess ||
            cudaMalloc(&t_sg, sg_bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaMemcpyAsync(t_e8, h_e8, e8_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(t_d4, h_d4, d4_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(t_sg, h_sg, sg_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaEventRecord(ev, stream) != cudaSuccess) {
            if (t_e8) cudaFree(t_e8);
            if (t_d4) cudaFree(t_d4);
            if (t_sg) cudaFree(t_sg);
            if (ev)   cudaEventDestroy(ev);
            return -1;
        }
        slot->d_e8_lut = t_e8;
        slot->d_d4_lut = t_d4;
        slot->d_signs64 = t_sg;
        slot->init_done = ev;
        slot->ready = 1;
    } else {
        SCAR_CUDA_CHECK(cudaStreamWaitEvent(stream, slot->init_done, 0u));
    }
    *out_slot = slot;
    return 0;
}

extern "C" int scar_cuda_sci2d_gather_blocks_async(
    const ScarBlockViewV6* view,
    const uint8_t* d_blob_base,
    const uint32_t* d_row_indices,
    const uint32_t* d_col_block_indices,
    size_t num_queries,
    float* d_out_blocks64,
    void* cuda_stream_opaque
) {
    if (view == NULL || d_blob_base == NULL ||
        d_row_indices == NULL || d_col_block_indices == NULL || d_out_blocks64 == NULL ||
        !view->is_2d || view->blocks_per_row == 0u || view->byte_len < 128u ||
        !scar_cuda_ptr_is_device_aligned(d_blob_base, 8u) ||
        !scar_cuda_ptr_is_device_aligned(d_row_indices, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_col_block_indices, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_blocks64, 4u)) {
        return -1;
    }
    if (num_queries == 0u) return 0;
    size_t q_bytes = 0u, out_bytes = 0u;
    if (num_queries > static_cast<size_t>(UINT32_MAX) ||
        scar_checked_mul_sz(num_queries, sizeof(uint32_t), &q_bytes) != 0 ||
        scar_checked_mul_sz(num_queries, 64u * sizeof(float), &out_bytes) != 0 ||
        scar_byte_ranges_overlap(d_out_blocks64, out_bytes, d_blob_base, view->byte_len) ||
        scar_byte_ranges_overlap(d_out_blocks64, out_bytes, d_row_indices, q_bytes) ||
        scar_byte_ranges_overlap(d_out_blocks64, out_bytes, d_col_block_indices, q_bytes)) {
        return -1;
    }

    const uint8_t* dev_blob = d_blob_base;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaSciDevLuts* luts = nullptr;
    if (ensure_cuda_dev_luts(stream, &luts) != 0) return -1;

    /* Single-source SC2DSCAR v2 gather params via scar_sci2d_build_gather_params() */
    CudaSci2DParams P;
    scar_sci2d_build_gather_params(view, static_cast<uint32_t>(num_queries), &P);

    unsigned int grid = static_cast<unsigned int>(scar_cuda_grid1d_cap(num_queries));
    scar_cuda_sci2d_gather_kernel<<<grid, 64u, 0u, stream>>>(
        dev_blob, luts->d_e8_lut, luts->d_d4_lut, luts->d_signs64,
        d_row_indices, d_col_block_indices, d_out_blocks64, P
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_cuda_sci2d_decode_async(
    const ScarBlockViewV6* view,
    const uint8_t* d_blob_base,
    float* d_out_mat,
    size_t out_numel_cap,
    void* cuda_stream_opaque
) {
    size_t out_bytes = 0u;
    if (scar_sci2d_validate_decode_args(view, d_out_mat, out_numel_cap, NULL, &out_bytes) != 0 ||
        d_blob_base == NULL ||
        !scar_cuda_ptr_is_device_aligned(d_blob_base, 8u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_mat, 4u) ||
        scar_byte_ranges_overlap(d_out_mat, out_bytes, d_blob_base, view->byte_len)) {
        return -1;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaSciDevLuts* luts = nullptr;
    if (ensure_cuda_dev_luts(stream, &luts) != 0) return -1;

    CudaSci2DParams P;
    scar_sci2d_build_gather_params(view, view->hdr.num_blocks, &P);

    unsigned int grid = static_cast<unsigned int>(scar_cuda_grid1d_cap(static_cast<size_t>(P.num_blocks)));
    scar_cuda_sci2d_decode_kernel<<<grid, 64u, 0u, stream>>>(
        d_blob_base, luts->d_e8_lut, luts->d_d4_lut, luts->d_signs64, d_out_mat, P
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_cuda_sci2d_quantize_blocks_async(
    const float* d_blocks64_in,
    size_t num_blocks,
    uint32_t codec_mode,
    int biorthogonal,
    int init_by_rms,
    int emit_g0_mask,
    const float* d_d4_lut_opt,
    const float* d_signs64_opt,
    uint8_t* d_out_codes,
    float* d_out_scales,
    float* d_out_rec_opt,
    void* cuda_stream_opaque
) {
    size_t in_bytes = 0u, codes_bytes = 0u, scales_bytes = 0u;
    if (scar_sci2d_validate_quant_blocks_args(
            d_blocks64_in, num_blocks, codec_mode, d_out_codes, d_out_scales,
            &in_bytes, &codes_bytes, &scales_bytes) != 0 ||
        !scar_cuda_ptr_is_device_aligned(d_blocks64_in, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_codes, 1u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_scales, 4u) ||
        (d_d4_lut_opt != NULL && !scar_cuda_ptr_is_device_aligned(d_d4_lut_opt, 4u)) ||
        (d_signs64_opt != NULL && !scar_cuda_ptr_is_device_aligned(d_signs64_opt, 4u)) ||
        (d_out_rec_opt != NULL && !scar_cuda_ptr_is_device_aligned(d_out_rec_opt, 4u))) {
        return -1;
    }

    const size_t d4_bytes = 256u * 4u * sizeof(float);
    const size_t sg_bytes = 64u * sizeof(float);
    if (scar_byte_ranges_overlap(d_out_codes, codes_bytes, d_blocks64_in, in_bytes) ||
        scar_byte_ranges_overlap(d_out_codes, codes_bytes, d_out_scales, scales_bytes) ||
        scar_byte_ranges_overlap(d_out_scales, scales_bytes, d_blocks64_in, in_bytes) ||
        (d_d4_lut_opt != NULL && (scar_byte_ranges_overlap(d_out_codes, codes_bytes, d_d4_lut_opt, d4_bytes) ||
                                  scar_byte_ranges_overlap(d_out_scales, scales_bytes, d_d4_lut_opt, d4_bytes))) ||
        (d_signs64_opt != NULL && (scar_byte_ranges_overlap(d_out_codes, codes_bytes, d_signs64_opt, sg_bytes) ||
                                   scar_byte_ranges_overlap(d_out_scales, scales_bytes, d_signs64_opt, sg_bytes)))) {
        return -1;
    }
    if (d_out_rec_opt != NULL) {
        if ((d_out_rec_opt != d_blocks64_in &&
             scar_byte_ranges_overlap(d_out_rec_opt, in_bytes, d_blocks64_in, in_bytes)) ||
            scar_byte_ranges_overlap(d_out_rec_opt, in_bytes, d_out_codes, codes_bytes) ||
            scar_byte_ranges_overlap(d_out_rec_opt, in_bytes, d_out_scales, scales_bytes) ||
            (d_d4_lut_opt != NULL && scar_byte_ranges_overlap(d_out_rec_opt, in_bytes, d_d4_lut_opt, d4_bytes)) ||
            (d_signs64_opt != NULL && scar_byte_ranges_overlap(d_out_rec_opt, in_bytes, d_signs64_opt, sg_bytes))) {
            return -1;
        }
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaSciDevLuts* luts = nullptr;
    if (ensure_cuda_dev_luts(stream, &luts) != 0) return -1;

    CudaSci2DQuantParams P;
    scar_sci2d_build_quant_params(
        static_cast<uint32_t>(num_blocks), codec_mode, biorthogonal,
        (d_signs64_opt != NULL) ? 1 : 0, (d_out_rec_opt != NULL) ? 1 : 0,
        emit_g0_mask, init_by_rms, &P
    );

    const float* use_d4 = (d_d4_lut_opt != NULL) ? d_d4_lut_opt : luts->d_d4_lut;
    const float* use_sg = (d_signs64_opt != NULL) ? d_signs64_opt : luts->d_signs64;
    unsigned int grid = static_cast<unsigned int>(scar_cuda_grid1d_cap(num_blocks));
    scar_cuda_sci2d_quantize_blocks_kernel<<<grid, 64u, 0u, stream>>>(
        d_blocks64_in, luts->d_e8_lut, use_d4, use_sg, d_out_codes, d_out_scales, d_out_rec_opt, P
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_cuda_oblique_proj_apply_async(
    const float* d_u_j,
    const float* d_u_tilde_j,
    const float* d_in_d_by_t,
    float* d_out_d_by_t,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank,
    void* cuda_stream_opaque
) {
    if (scar_oblique_proj_validate_apply_args(
            d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank) != 0 ||
        !scar_cuda_ptr_is_device_aligned(d_in_d_by_t, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_d_by_t, 4u)) {
        return -1;
    }
    size_t io_bytes = 0u, u_bytes = 0u;
    if (scar_checked_mul3_sz(static_cast<size_t>(dim), static_cast<size_t>(num_frames), sizeof(float), &io_bytes) != 0) {
        return -1;
    }
    if (d_in_d_by_t != d_out_d_by_t &&
        scar_byte_ranges_overlap(d_in_d_by_t, io_bytes, d_out_d_by_t, io_bytes)) {
        return -1;
    }
    if (eff_rank > 0u) {
        if (!scar_cuda_ptr_is_device_aligned(d_u_j, 4u) ||
            !scar_cuda_ptr_is_device_aligned(d_u_tilde_j, 4u) ||
            scar_checked_mul3_sz(static_cast<size_t>(dim), static_cast<size_t>(eff_rank), sizeof(float), &u_bytes) != 0 ||
            scar_byte_ranges_overlap(d_out_d_by_t, io_bytes, d_u_j, u_bytes) ||
            scar_byte_ranges_overlap(d_out_d_by_t, io_bytes, d_u_tilde_j, u_bytes)) {
            return -1;
        }
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    if (eff_rank > 0u && eff_rank <= 32u && num_frames >= 16u) {
        uint64_t n_tiles64 = (static_cast<uint64_t>(num_frames) + 63ULL) >> 6;
        unsigned int grid = static_cast<unsigned int>(scar_cuda_grid1d_cap(static_cast<size_t>(n_tiles64)));
        scar_cuda_oblique_proj_apply_tiled64_f64_kernel<<<grid, 128u, 0u, stream>>>(
            d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank
        );
    } else {
        unsigned int grid = static_cast<unsigned int>(scar_cuda_grid1d_cap(static_cast<size_t>(num_frames)));
        scar_cuda_oblique_proj_apply_kernel<<<grid, 128u, 0u, stream>>>(
            d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank
        );
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_cuda_gram_sym_f32_async(
    const float* d_mat,
    float* d_gram,
    uint32_t rows,
    uint32_t cols,
    void* cuda_stream_opaque
) {
    if (d_mat == NULL || d_gram == NULL || rows == 0u || cols == 0u ||
        !scar_cuda_ptr_is_device_aligned(d_mat, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_gram, 4u)) {
        return -1;
    }
    size_t mat_bytes = 0u, gram_bytes = 0u;
    if (scar_checked_mul3_sz(static_cast<size_t>(rows), static_cast<size_t>(cols), sizeof(float), &mat_bytes) != 0 ||
        scar_checked_mul3_sz(static_cast<size_t>(rows), static_cast<size_t>(rows), sizeof(float), &gram_bytes) != 0 ||
        scar_byte_ranges_overlap(d_mat, mat_bytes, d_gram, gram_bytes)) {
        return -1;
    }
    uint64_t n_tiles64 = (static_cast<uint64_t>(rows) + 31ULL) >> 5;
    if (n_tiles64 == 0ULL || n_tiles64 > 65535ULL) {
        return -1;
    }
    unsigned int n_tiles = static_cast<unsigned int>(n_tiles64);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    uint64_t upper_tiles = (n_tiles64 * (n_tiles64 + 1ULL)) / 2ULL;
    int split_k = 1;
    if (upper_tiles < 64ULL && cols >= static_cast<uint32_t>(SCAR_UVV_SPLITK_MIN_TOKENS) &&
        cols <= static_cast<uint32_t>(INT32_MAX)) {
        split_k = scar_uvv_compute_split_k(static_cast<int>(cols), static_cast<int>(upper_tiles));
    }
    if (split_k > 1) {
        ScarCudaArenaBuilder ab;
        size_t rr_sz = ab.mul_sz(static_cast<size_t>(rows), static_cast<size_t>(rows));
        size_t sk_rr = ab.mul_sz(static_cast<size_t>(split_k), rr_sz);
        size_t sk_r  = ab.mul_sz(static_cast<size_t>(split_k), static_cast<size_t>(rows));
        size_t o_pg  = ab.push_bytes(ab.mul_sz(sk_rr, sizeof(double)));
        size_t o_n2  = ab.push_bytes(ab.mul_sz(sk_r,  sizeof(double)));
        size_t o_hc  = ab.push_bytes(sk_r);
        if (!ab.ovf && ab.off > 0u) {
            uint8_t* d_ws = nullptr;
            SCAR_CUDA_CHECK(scar_cuda_malloc_async(reinterpret_cast<void**>(&d_ws), ab.off, stream));
            double*  d_part_g  = reinterpret_cast<double*>(d_ws + o_pg);
            double*  d_part_n2 = reinterpret_cast<double*>(d_ws + o_n2);
            uint8_t* d_part_hc = d_ws + o_hc;
            dim3 grid_sk(n_tiles, n_tiles, static_cast<unsigned int>(split_k));
            scar_cuda_gram_sym_splitk_f32_kernel<<<grid_sk, 128u, 0u, stream>>>(
                d_mat, d_part_g, d_part_n2, d_part_hc, rows, cols, static_cast<uint32_t>(split_k)
            );
            cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) {
                dim3 grid_red(n_tiles, n_tiles, 1u);
                scar_cuda_gram_sym_splitk_reduce_kernel<<<grid_red, 128u, 0u, stream>>>(
                    d_mat, d_part_g, d_part_n2, d_part_hc, d_gram, rows, cols, static_cast<uint32_t>(split_k)
                );
                err = cudaGetLastError();
            }
            cudaError_t ferr = scar_cuda_free_async(d_ws, stream);
            if (err == cudaSuccess) err = ferr;
            if (err != cudaSuccess) return -static_cast<int>(err);
            return 0;
        }
    }
    dim3 grid(n_tiles, n_tiles, 1u);
    scar_cuda_gram_sym_f32_kernel<<<grid, 128u, 0u, stream>>>(d_mat, d_gram, rows, cols);
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * P4: 3D Spectral-Tucker SCARNDv1 & SZR6 v2 (14-Dtype) Zero-Sync CUDA Kernels
 *     Native FP64 accumulation for 3D synthesis/projection + single-source
 *     bit-exact IEEE-754 converters from scar_math_2e_core.inc.
 * ============================================================================ */

SCAR_DEV void scar_cuda_szr6_store_scalar(uint8_t* dst_u8, size_t elem_slot, uint32_t align_b, uint64_t val, int be) {
    if (align_b == 1u) {
        dst_u8[elem_slot] = static_cast<uint8_t>(val & 0xFFULL);
    } else if (align_b == 2u) {
        reinterpret_cast<uint16_t*>(dst_u8)[elem_slot] =
            static_cast<uint16_t>(scar_core_maybe_bswap16_u32(static_cast<uint32_t>(val), be));
    } else if (align_b == 4u) {
        reinterpret_cast<uint32_t*>(dst_u8)[elem_slot] =
            scar_core_maybe_bswap32(static_cast<uint32_t>(val), be);
    } else if (align_b == 8u) {
        reinterpret_cast<uint64_t*>(dst_u8)[elem_slot] = scar_core_maybe_bswap64(val, be);
    }
}

__global__ void scar_cuda_nd_synth_3d_kernel(
    const uint8_t* blob,
    const float*   __restrict__ emap,
    float*         dst_3d,
    CudaNdSynthParams P
) {
    uint32_t tid = threadIdx.x;
    if (tid >= SCAR_ND_TILE_M) return;

    __shared__ double s_u[SCAR_ND_TILE_T][SCAR_ND_K_TILE];

    const uint64_t m_sp        = static_cast<uint64_t>(P.m_spatial);
    const uint32_t d0          = P.d0;
    const uint32_t k_sp        = P.k_spec;
    const uint64_t n_mtiles    = (m_sp + (SCAR_ND_TILE_M - 1ULL)) >> SCAR_ND_TILE_M_SHIFT;
    const uint64_t total_tiles = scar_core_nd_tiles_128x8_u64(P.m_spatial, d0);
    const float* u_spec        = reinterpret_cast<const float*>(blob + P.u_spec_offset);
    const uint64_t* zf_u64     = ((P.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u)
                                     ? reinterpret_cast<const uint64_t*>(blob + P.zfiber_offset)
                                     : nullptr;
    uint32_t* dst_u32          = reinterpret_cast<uint32_t*>(dst_3d);

    #pragma unroll 1
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x);
         tile < total_tiles;
         tile += static_cast<uint64_t>(gridDim.x)) {
        uint64_t ty = tile / n_mtiles;
        uint64_t tx = tile - ty * n_mtiles;
        uint32_t t0 = static_cast<uint32_t>(ty << SCAR_ND_TILE_T_SHIFT);
        uint64_t m  = (tx << SCAR_ND_TILE_M_SHIFT) + static_cast<uint64_t>(tid);
        bool valid_m = (m < m_sp);
        bool is_zf = false;
        if (valid_m && zf_u64 != nullptr) {
            is_zf = (((zf_u64[m >> 6] >> (m & 63ULL)) & 1ULL) != 0ULL);
        }

        double acc[SCAR_ND_TILE_T];
        #pragma unroll
        for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) acc[r] = 0.0;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < k_sp; k0 += SCAR_ND_K_TILE) {
            uint32_t k_tile = (k_sp - k0 < SCAR_ND_K_TILE) ? (k_sp - k0) : SCAR_ND_K_TILE;
            uint32_t rr0 = tid >> 5;
            uint32_t kk  = tid & 31u;
            uint32_t r0  = rr0;
            uint32_t r1  = rr0 + 4u;
            s_u[r0][kk] = (t0 + r0 < d0 && kk < k_tile)
                ? static_cast<double>(scar_core_sanitize_f32(u_spec[static_cast<size_t>(t0 + r0) * k_sp + (k0 + kk)]))
                : 0.0;
            s_u[r1][kk] = (t0 + r1 < d0 && kk < k_tile)
                ? static_cast<double>(scar_core_sanitize_f32(u_spec[static_cast<size_t>(t0 + r1) * k_sp + (k0 + kk)]))
                : 0.0;
            __syncthreads();

            if (valid_m && !is_zf) {
                for (uint32_t k = 0u; k < k_tile; ++k) {
                    double ek = static_cast<double>(scar_core_sanitize_f32(
                        emap[static_cast<size_t>(k0 + k) * static_cast<size_t>(m_sp) + static_cast<size_t>(m)]));
                    #pragma unroll
                    for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) {
                        double utk = s_u[r][k];
                        if (utk != 0.0) acc[r] += utk * ek;
                    }
                }
            }
            __syncthreads();
        }

        if (valid_m) {
            #pragma unroll
            for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) {
                uint32_t t = t0 + r;
                if (t >= d0) break;
                uint32_t bits = is_zf ? 0u : scar_f32_to_bits(scar_dev_clamp_f64_to_f32(acc[r]));
                dst_u32[static_cast<size_t>(t) * static_cast<size_t>(m_sp) + static_cast<size_t>(m)] = bits;
            }
        }
    }
}

__global__ void scar_cuda_nd_apply_spikes3d_kernel(
    const uint8_t* blob,
    uint32_t*      dst_3d_u32,
    CudaNdSynthParams P
) {
    const ScarGpuNd3DSpike* sp = reinterpret_cast<const ScarGpuNd3DSpike*>(blob + P.spikes3d_offset);
    const uint64_t total = static_cast<uint64_t>(P.d0) * static_cast<uint64_t>(P.m_spatial);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
         i < static_cast<uint64_t>(P.num_3d_spikes);
         i += stride) {
        ScarGpuNd3DSpike e = sp[i];
        if (static_cast<uint64_t>(e.flat_idx) < total) {
            dst_3d_u32[e.flat_idx] = e.exact_bits;
        }
    }
}

__global__ void scar_cuda_nd_project_3d_kernel(
    const float* __restrict__ work_3d,
    const float* __restrict__ u_spec,
    float*       out_emap,
    CudaNdProjParams P
) {
    uint32_t tid = threadIdx.x;
    if (tid >= SCAR_ND_TILE_M) return;

    __shared__ double s_u[SCAR_ND_K_TILE][SCAR_ND_TILE_T];

    const uint64_t m_sp        = static_cast<uint64_t>(P.m_spatial);
    const uint32_t d0          = P.d0;
    const uint32_t k_sp        = P.k_spec;
    const uint64_t n_mtiles    = (m_sp + (SCAR_ND_TILE_M - 1ULL)) >> SCAR_ND_TILE_M_SHIFT;
    const uint64_t total_tiles = scar_core_nd_tiles_128x8_u64(P.m_spatial, k_sp);

    #pragma unroll 1
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x);
         tile < total_tiles;
         tile += static_cast<uint64_t>(gridDim.x)) {
        uint64_t ky = tile / n_mtiles;
        uint64_t tx = tile - ky * n_mtiles;
        uint32_t k0 = static_cast<uint32_t>(ky << SCAR_ND_TILE_T_SHIFT);
        uint64_t m  = (tx << SCAR_ND_TILE_M_SHIFT) + static_cast<uint64_t>(tid);
        bool valid_m = (m < m_sp);

        double acc[SCAR_ND_TILE_T];
        #pragma unroll
        for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) acc[r] = 0.0;

        #pragma unroll 1
        for (uint32_t t0 = 0u; t0 < d0; t0 += SCAR_ND_K_TILE) {
            uint32_t t_tile = (d0 - t0 < SCAR_ND_K_TILE) ? (d0 - t0) : SCAR_ND_K_TILE;
            for (uint32_t idx = tid; idx < SCAR_ND_K_TILE * SCAR_ND_TILE_T; idx += SCAR_ND_TILE_M) {
                uint32_t tt = idx >> SCAR_ND_TILE_T_SHIFT;
                uint32_t kr = idx & (SCAR_ND_TILE_T - 1u);
                s_u[tt][kr] = (tt < t_tile && k0 + kr < k_sp)
                    ? static_cast<double>(scar_core_sanitize_f32(
                          u_spec[static_cast<size_t>(t0 + tt) * k_sp + (k0 + kr)]))
                    : 0.0;
            }
            __syncthreads();

            if (valid_m) {
                for (uint32_t tt = 0u; tt < t_tile; ++tt) {
                    double wt = static_cast<double>(scar_core_sanitize_f32(
                        work_3d[static_cast<size_t>(t0 + tt) * static_cast<size_t>(m_sp) + static_cast<size_t>(m)]));
                    #pragma unroll
                    for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) {
                        double utk = s_u[tt][r];
                        if (utk != 0.0) acc[r] += utk * wt;
                    }
                }
            }
            __syncthreads();
        }

        if (valid_m) {
            #pragma unroll
            for (uint32_t r = 0u; r < SCAR_ND_TILE_T; ++r) {
                uint32_t k = k0 + r;
                if (k >= k_sp) break;
                out_emap[static_cast<size_t>(k) * static_cast<size_t>(m_sp) + static_cast<size_t>(m)] =
                    scar_dev_clamp_f64_to_f32(acc[r]);
            }
        }
    }
}

__global__ void scar_cuda_szr6_v2_unpack_kernel(
    const uint8_t*  src_blob,
    const uint32_t* f32_rec_u32,
    uint8_t*        dst_u8,
    CudaSzr6UnpackParams P
) {
    const uint32_t dt      = P.dtype_u32;
    const int      be      = (P.dst_big_endian != 0u) ? 1 : 0;
    const uint32_t align_b = scar_core_zarr_dtype_natural_align(dt);
    const uint32_t n_parts = (scar_core_zarr_dtype_is_complex(dt) != 0) ? 2u : 1u;
    const int      eff_exp2 = ((P.zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? P.f64_exp2_val : 0;
    const bool     is_raw  = ((P.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u);
    const bool     is_int  = (scar_core_zarr_dtype_is_int(dt) != 0);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
         i < static_cast<uint64_t>(P.numel);
         i += stride) {
        size_t idx = static_cast<size_t>(i);
        if (is_raw) {
            const uint8_t* raw_p = src_blob + P.raw_pay_offset;
            for (uint32_t part = 0u; part < n_parts; ++part) {
                size_t slot = idx * n_parts + part;
                uint64_t v = 0ULL;
                if (align_b == 1u)      v = static_cast<uint64_t>(raw_p[slot]);
                else if (align_b == 2u) v = static_cast<uint64_t>(reinterpret_cast<const uint16_t*>(raw_p)[slot]);
                else if (align_b == 4u) v = static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(raw_p)[slot]);
                else if (align_b == 8u) v = reinterpret_cast<const uint64_t*>(raw_p)[slot];
                scar_cuda_szr6_store_scalar(dst_u8, slot, align_b, v, be);
            }
            continue;
        }

        if (is_int) {
            uint64_t u = scar_core_f32_exp2_to_u64_modular_pred(scar_bits_to_f32(f32_rec_u32[idx]), eff_exp2, dt);
            if (dt == SCAR_ZARR_DT_BOOL) u = (u != 0ULL) ? 1ULL : 0ULL;
            scar_cuda_szr6_store_scalar(dst_u8, idx, align_b, u, be);
            continue;
        }

        for (uint32_t part = 0u; part < n_parts; ++part) {
            size_t slot = idx * n_parts + part;
            uint32_t fb = f32_rec_u32[slot];
            uint64_t out_v = 0ULL;
            if (dt == SCAR_ZARR_DT_F16) {
                out_v = static_cast<uint64_t>(scar_core_f32_to_f16_bits(scar_bits_to_f32(fb)));
            } else if (dt == SCAR_ZARR_DT_F32 || dt == SCAR_ZARR_DT_C64) {
                out_v = static_cast<uint64_t>(fb);
            } else if (dt == SCAR_ZARR_DT_F64 || dt == SCAR_ZARR_DT_C128) {
                out_v = scar_core_f32_ldexp_to_f64_bits(scar_bits_to_f32(fb), eff_exp2, 1);
            }
            scar_cuda_szr6_store_scalar(dst_u8, slot, align_b, out_v, be);
        }
    }
}

__global__ void scar_cuda_szr6_v2_apply_patches_kernel(
    const uint8_t* src_blob,
    uint8_t*       dst_u8,
    CudaSzr6UnpackParams P
) {
    const ScarGpuZarrPatchEntryU64* patches =
        reinterpret_cast<const ScarGpuZarrPatchEntryU64*>(src_blob + P.patch_offset);
    const uint32_t dt      = P.dtype_u32;
    const int      be      = (P.dst_big_endian != 0u) ? 1 : 0;
    const uint32_t align_b = scar_core_zarr_dtype_natural_align(dt);
    const uint64_t f_lim   = (scar_core_zarr_dtype_is_complex(dt) != 0)
                                 ? (static_cast<uint64_t>(P.numel) * 2ULL)
                                 : static_cast<uint64_t>(P.numel);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
         p < static_cast<uint64_t>(P.num_patches);
         p += stride) {
        ScarGpuZarrPatchEntryU64 pe = patches[p];
        uint32_t ei      = pe.elem_idx;
        uint64_t payload = pe.payload_u64;

        if ((P.zflags & SCAR_ZND_FLAG_EXACT_ELEM_U64) != 0u) {
            if (static_cast<uint64_t>(ei) >= static_cast<uint64_t>(P.numel)) continue;
            uint64_t cur = 0ULL;
            if (align_b == 1u) {
                cur = (dt == SCAR_ZARR_DT_BOOL) ? ((dst_u8[ei] != 0u) ? 1ULL : 0ULL)
                                                : static_cast<uint64_t>(dst_u8[ei]);
            } else if (align_b == 2u) {
                cur = static_cast<uint64_t>(scar_core_maybe_bswap16_u32(reinterpret_cast<uint16_t*>(dst_u8)[ei], be));
            } else if (align_b == 4u) {
                cur = static_cast<uint64_t>(scar_core_maybe_bswap32(reinterpret_cast<uint32_t*>(dst_u8)[ei], be));
            } else if (align_b == 8u) {
                cur = scar_core_maybe_bswap64(reinterpret_cast<uint64_t*>(dst_u8)[ei], be);
            }
            uint64_t res = cur + payload;
            if (dt == SCAR_ZARR_DT_BOOL) res = (res != 0ULL) ? 1ULL : 0ULL;
            scar_cuda_szr6_store_scalar(dst_u8, static_cast<size_t>(ei), align_b, res, be);
        } else if ((P.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u) {
            if (static_cast<uint64_t>(ei) >= f_lim) continue;
            scar_cuda_szr6_store_scalar(dst_u8, static_cast<size_t>(ei), align_b, payload, be);
        }
    }
}

extern "C" int scar_cuda_nd_decode_async(
    const ScarNDMmapView* view,
    const uint8_t* d_blob_base,
    float* d_out_3d,
    size_t out_numel_cap,
    void* cuda_stream_opaque
) {
    size_t m_sp = 0u, total = 0u, out_bytes = 0u;
    if (scar_nd_validate_decode_args(view, d_out_3d, out_numel_cap, &m_sp, &total, &out_bytes) != 0 ||
        d_blob_base == NULL ||
        !scar_cuda_ptr_is_device_aligned(d_blob_base, 8u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_3d, 4u) ||
        scar_byte_ranges_overlap(d_out_3d, out_bytes, d_blob_base, view->byte_len)) {
        return -1;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    if ((view->hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(
            d_out_3d, d_blob_base + view->hdr.sc2d_offset, out_bytes, cudaMemcpyDeviceToDevice, stream
        ));
        return 0;
    }

    size_t emap_numel = 0u, emap_bytes = 0u;
    if (scar_checked_mul_sz(static_cast<size_t>(view->hdr.k_spec), m_sp, &emap_numel) != 0 ||
        scar_checked_mul_sz(emap_numel, sizeof(float), &emap_bytes) != 0) {
        return -1;
    }

    float* d_emap = nullptr;
    SCAR_CUDA_CHECK(scar_cuda_malloc_async(reinterpret_cast<void**>(&d_emap), emap_bytes, stream));

    int rc = scar_cuda_sci2d_decode_async(
        &view->spatial_view, d_blob_base + view->hdr.sc2d_offset, d_emap, emap_numel, cuda_stream_opaque
    );
    if (rc == 0) {
        CudaNdSynthParams P;
        scar_nd_build_synth_params(view, &P);
        unsigned int grid = static_cast<unsigned int>(
            scar_cuda_grid1d_cap(static_cast<size_t>(scar_core_nd_tiles_128x8_u64(P.m_spatial, P.d0)))
        );
        scar_cuda_nd_synth_3d_kernel<<<grid, SCAR_ND_TILE_M, 0u, stream>>>(d_blob_base, d_emap, d_out_3d, P);
        cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess && P.num_3d_spikes > 0u) {
            unsigned int sgrid = static_cast<unsigned int>(
                scar_cuda_grid1d_cap(static_cast<size_t>(scar_core_ceil_div_256_u64(P.num_3d_spikes)))
            );
            scar_cuda_nd_apply_spikes3d_kernel<<<sgrid, SCAR_GPU_1D_BLOCK_256, 0u, stream>>>(
                d_blob_base, reinterpret_cast<uint32_t*>(d_out_3d), P
            );
            err = cudaGetLastError();
        }
        if (err != cudaSuccess) rc = -static_cast<int>(err);
    }
    cudaError_t ferr = scar_cuda_free_async(d_emap, stream);
    if (rc == 0 && ferr != cudaSuccess) rc = -static_cast<int>(ferr);
    return rc;
}

extern "C" int scar_cuda_nd_project_3d_async(
    const float* d_work_3d,
    const float* d_u_spec,
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t k_spec,
    float* d_out_emap,
    void* cuda_stream_opaque
) {
    size_t work_bytes = 0u, uspec_bytes = 0u, emap_bytes = 0u;
    if (scar_nd_validate_project_args(
            d_work_3d, d_u_spec, d_out_emap, d0, m_spatial, k_spec,
            &work_bytes, &uspec_bytes, &emap_bytes) != 0 ||
        !scar_cuda_ptr_is_device_aligned(d_work_3d, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_u_spec, 4u) ||
        !scar_cuda_ptr_is_device_aligned(d_out_emap, 4u) ||
        scar_byte_ranges_overlap(d_out_emap, emap_bytes, d_work_3d, work_bytes) ||
        scar_byte_ranges_overlap(d_out_emap, emap_bytes, d_u_spec, uspec_bytes)) {
        return -1;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaNdProjParams P;
    P.d0        = d0;
    P.m_spatial = m_spatial;
    P.k_spec    = k_spec;
    P.pad0      = 0u;

    unsigned int grid = static_cast<unsigned int>(
        scar_cuda_grid1d_cap(static_cast<size_t>(scar_core_nd_tiles_128x8_u64(m_spatial, k_spec)))
    );
    scar_cuda_nd_project_3d_kernel<<<grid, SCAR_ND_TILE_M, 0u, stream>>>(d_work_3d, d_u_spec, d_out_emap, P);
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_cuda_zarr3_nd_decode_contig_async(
    const uint8_t* h_src_hdr_view,
    size_t src_len,
    const uint8_t* d_src_blob,
    void* d_dst_buf,
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    int dst_big_endian,
    void* cuda_stream_opaque
) {
    ScarZarr3GpuDecodePlan plan;
    if (scar_zarr3_nd_prepare_gpu_plan(
            h_src_hdr_view, src_len, d_dst_buf, dst_byte_cap, expected_dtype, &plan) != 0) {
        return -1;
    }
    size_t nat_align = static_cast<size_t>(scar_core_zarr_dtype_natural_align(static_cast<uint32_t>(expected_dtype)));
    if (nat_align == 0u || d_src_blob == NULL ||
        !scar_cuda_ptr_is_device_aligned(d_src_blob, 8u) ||
        !scar_cuda_ptr_is_device_aligned(d_dst_buf, nat_align) ||
        scar_byte_ranges_overlap(d_dst_buf, static_cast<size_t>(plan.hdr.raw_bytes), d_src_blob, src_len)) {
        return -1;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaSzr6UnpackParams up;
    scar_zarr3_nd_build_unpack_params(&plan.hdr, plan.pay_off, plan.patch_off, dst_big_endian, &up);

    float* d_f32_tmp = nullptr;
    const uint32_t* d_f32_src = nullptr;
    int rc = 0;

    if (!plan.is_raw) {
        if (plan.is_tucker && plan.nd_raw_bypass) {
            d_f32_src = reinterpret_cast<const uint32_t*>(d_src_blob + plan.pay_off + plan.nd_view.hdr.sc2d_offset);
        } else {
            SCAR_CUDA_CHECK(scar_cuda_malloc_async(reinterpret_cast<void**>(&d_f32_tmp), plan.f32_bytes, stream));
            if (plan.is_tucker) {
                rc = scar_cuda_nd_decode_async(
                    &plan.nd_view, d_src_blob + plan.pay_off, d_f32_tmp, plan.f_count, cuda_stream_opaque
                );
            } else {
                rc = scar_cuda_sci2d_decode_async(
                    &plan.b2d_view, d_src_blob + plan.pay_off, d_f32_tmp, plan.f_count, cuda_stream_opaque
                );
            }
            d_f32_src = reinterpret_cast<const uint32_t*>(d_f32_tmp);
        }
    }

    if (rc == 0) {
        unsigned int ugrid = static_cast<unsigned int>(
            scar_cuda_grid1d_cap(static_cast<size_t>(scar_core_ceil_div_256_u64(up.numel)))
        );
        scar_cuda_szr6_v2_unpack_kernel<<<ugrid, SCAR_GPU_1D_BLOCK_256, 0u, stream>>>(
            d_src_blob, d_f32_src, static_cast<uint8_t*>(d_dst_buf), up
        );
        cudaError_t err = cudaGetLastError();
        if (err == cudaSuccess && !plan.is_raw && up.num_patches > 0u) {
            unsigned int pgrid = static_cast<unsigned int>(
                scar_cuda_grid1d_cap(static_cast<size_t>(scar_core_ceil_div_256_u64(up.num_patches)))
            );
            scar_cuda_szr6_v2_apply_patches_kernel<<<pgrid, SCAR_GPU_1D_BLOCK_256, 0u, stream>>>(
                d_src_blob, static_cast<uint8_t*>(d_dst_buf), up
            );
            err = cudaGetLastError();
        }
        if (err != cudaSuccess) rc = -static_cast<int>(err);
    }

    if (d_f32_tmp != nullptr) {
        cudaError_t ferr = scar_cuda_free_async(d_f32_tmp, stream);
        if (rc == 0 && ferr != cudaSuccess) rc = -static_cast<int>(ferr);
    }
    return rc;
}

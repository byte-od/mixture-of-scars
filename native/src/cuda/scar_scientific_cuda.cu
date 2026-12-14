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

using CudaSci2DParams = ScarGpuSci2DGatherParams;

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
    uint32_t bit = blk & 63u;
    uint64_t dw = dir[w];
    if (((dw >> bit) & 1ULL) == 0ULL) return 0ULL;
    uint64_t below = (bit == 0u) ? 0ULL : ((1ULL << bit) - 1ULL);
    uint64_t slot = static_cast<uint64_t>(pref[w])
                    + static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(dw & below)));
    if (slot >= static_cast<uint64_t>(active_cnt)) return 0ULL;
    return words[slot];
}

/* Uses canonical SCAR_HD scar_unscale_bilateral_2e_f64() + scar_apply_bscale_f64() from scar_math_2e.h */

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
    __shared__ union {
        float    f[64];
        uint32_t u[64];
    } s_blk;

    /* Grid-stride loop supports arbitrary num_queries <= UINT32_MAX without gridDim.x overflow */
    #pragma unroll 1
    for (uint32_t q = blockIdx.x; q < P.num_queries; q += gridDim.x) {
        uint32_t r = row_indices[q];
        uint32_t cb = col_blk_indices[q];
        float* out_b = out_blocks64 + static_cast<size_t>(q) * 64u;
        uint32_t* out_u = reinterpret_cast<uint32_t*>(out_b);
        if (r >= P.rows || cb >= P.blocks_per_row) {
            out_u[tid] = 0u;
            __syncthreads();
            continue;
        }

        uint32_t c0 = cb << 6;
        uint32_t valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
            const uint32_t* raw_u = reinterpret_cast<const uint32_t*>(blob + P.codes_offset);
            out_u[tid] = (tid < valid) ? raw_u[static_cast<size_t>(r) * P.cols + (c0 + tid)] : 0u;
            __syncthreads();
            continue;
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
             * via canonical scar_dev_fwht64_2stage_smem, then multiply bscale in FP64 (avoiding
             * premature FP32 clamp before bilateral 2^E unscale!). */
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
        out_u[tid] = (tid < valid) ? s_blk.u[tid] : 0u;
        __syncthreads();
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
    for (uint32_t t = blockIdx.x; t < num_frames; t += gridDim.x) {
        if (eff_rank == 0u) {
            for (uint32_t d = tid; d < dim; d += blockDim.x) {
                x_out[static_cast<size_t>(d) * num_frames + t] =
                    scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + t]);
            }
            __syncthreads();
            continue;
        }

        uint32_t r_use = (eff_rank <= SCAR_OBLIQUE_PROJ_MAX_RANK) ? eff_rank : SCAR_OBLIQUE_PROJ_MAX_RANK;
        /* Pass 1: compute all c_k BEFORE modifying x_out (100% in-place safe!) */
        #pragma unroll 1
        for (uint32_t k = 0u; k < r_use; ++k) {
            double partial = 0.0;
            for (uint32_t d = tid; d < dim; d += blockDim.x) {
                float xv = scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + t]);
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
        for (uint32_t d = tid; d < dim; d += blockDim.x) {
            double orig = static_cast<double>(scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + t]));
            double sub = 0.0;
            const float* uj_row = u_j + static_cast<size_t>(d) * eff_rank;
            for (uint32_t k = 0u; k < r_use; ++k) {
                sub += static_cast<double>(scar_core_sanitize_f32(uj_row[k])) * s_coeffs[k];
            }
            x_out[static_cast<size_t>(d) * num_frames + t] = scar_clamp_f64_to_f32(orig - sub);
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
    if (view == NULL || d_blob_base == NULL || ((uintptr_t)d_blob_base & 7u) != 0u ||
        d_row_indices == NULL || d_col_block_indices == NULL || d_out_blocks64 == NULL || !view->is_2d) {
        return -1;
    }
    if (num_queries == 0u) return 0;
    if (num_queries > static_cast<size_t>(UINT32_MAX)) return -1;

    const uint8_t* dev_blob = d_blob_base;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    CudaSciDevLuts* luts = nullptr;
    if (ensure_cuda_dev_luts(stream, &luts) != 0) return -1;

    /* Single-source SC2DSCAR v2 gather params via scar_sci2d_build_gather_params() */
    CudaSci2DParams P;
    scar_sci2d_build_gather_params(view, static_cast<uint32_t>(num_queries), &P);

    unsigned int grid = (num_queries < 65535u) ? static_cast<unsigned int>(num_queries) : 65535u;
    scar_cuda_sci2d_gather_kernel<<<grid, 64u, 0u, stream>>>(
        dev_blob, luts->d_e8_lut, luts->d_d4_lut, luts->d_signs64,
        d_row_indices, d_col_block_indices, d_out_blocks64, P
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
            d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank) != 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    unsigned int grid = (num_frames < 65535u) ? static_cast<unsigned int>(num_frames) : 65535u;
    scar_cuda_oblique_proj_apply_kernel<<<grid, 128u, 0u, stream>>>(
        d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

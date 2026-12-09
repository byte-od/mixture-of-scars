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

#include <mutex>

struct CudaSci2DParams {
    uint32_t rows;
    uint32_t cols;
    uint32_t blocks_per_row;
    uint32_t codec_mode;
    uint32_t scar_rank;
    uint32_t subflags2d;
    uint32_t num_blocks;
    uint32_t num_queries;
    uint32_t deq_offset;
    uint32_t gamma_offset;
    uint32_t ta_offset;
    uint32_t tb_offset;
    uint32_t codes_offset;
    uint32_t scales_offset;
    uint32_t zmask_offset;
    uint32_t nzero_offset;
    uint32_t spikes_offset;
    uint32_t num_spikes;
    uint32_t zmask_active_cnt;
    uint32_t nzero_active_cnt;
    uint32_t dir_words;
    uint32_t nan_offset;
    uint32_t nan_active_cnt;
    uint32_t pad0;
};
static_assert(sizeof(CudaSci2DParams) == 96, "CudaSci2DParams ABI mismatch");

static inline uint32_t cuda_bv6_u8_offset_or(
    const ScarBlockViewV6* view,
    const uint8_t* ptr,
    uint32_t fallback_off
) {
    if (view != nullptr && view->base_ptr != nullptr && ptr != nullptr &&
        ptr >= view->base_ptr && static_cast<size_t>(ptr - view->base_ptr) <= view->byte_len &&
        static_cast<size_t>(ptr - view->base_ptr) <= static_cast<size_t>(UINT32_MAX)) {
        return static_cast<uint32_t>(ptr - view->base_ptr);
    }
    return fallback_off;
}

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

__device__ static __forceinline__ float cuda_unscale_bilateral_2e(
    double eq_v, uint16_t rm_f16, int16_t re, uint16_t cm_f16, int16_t ce
) {
    if (!(eq_v == eq_v) || eq_v == 0.0) return 0.0f;
    float rmq = scar_core_sanitize_f32(scar_f16_bits_to_f32(rm_f16));
    float cmq = scar_core_sanitize_f32(scar_f16_bits_to_f32(cm_f16));
    if (rmq == 0.0f || cmq == 0.0f) return 0.0f;
    int tot_e = static_cast<int>(re) + static_cast<int>(ce);
    double base = eq_v * static_cast<double>(rmq) * static_cast<double>(cmq);
    if (tot_e < -1022) return 0.0f;
    if (tot_e > 1023)  return (base < 0.0) ? -FLT_MAX : FLT_MAX;
    double val = base * scar_pow2_exact_f64(tot_e);
    return scar_clamp_f64_to_f32(val);
}

__global__ void scar_cuda_sci2d_gather_kernel(
    const uint8_t* __restrict__ blob,
    const float*   __restrict__ e8_lut,
    const float*   __restrict__ d4_lut_default,
    const float*   __restrict__ signs64,
    const uint32_t* __restrict__ row_indices,
    const uint32_t* __restrict__ col_blk_indices,
    float*         __restrict__ out_blocks64,
    CudaSci2DParams P
) {
    uint32_t tid = threadIdx.x;
    if (tid >= 64u) return;
    __shared__ float s_buf[64];
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_buf);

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
                    g0_bits = 0x7FC00000u;
                } else if (((nzm >> tid) & 1ULL) != 0ULL) {
                    g0_bits = 0x80000000u;
                }
            }
            s_u32[tid] = g0_bits;
            __syncthreads();
        } else {
            /* CHG-05: Load UNIT lattice codeword FIRST, apply FWHT-64 * 0.125 * signs64
             * via canonical scar_dev_fwht64_2stage_smem, then multiply bscale AFTER the butterfly
             * (with exact 2^{-10}/2^{+10} split when bscale > 1e35f). */
            float lat_v = 0.0f;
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
                float v = scar_dev_fwht64_2stage_smem(cw, signs64[tid], static_cast<int>(tid), s_buf, 1);
                if (bscale > 1.0e35f) {
                    float bs1 = bscale * (1.0f / 1024.0f);
                    v = scar_core_sanitize_f32((v * bs1) * 1024.0f);
                } else {
                    v = scar_core_sanitize_f32(v * bscale);
                }
                lat_v = v;
            }

            uint32_t out_bits = 0u;
            if (tid < valid) {
                if (((nm >> tid) & 1ULL) != 0ULL) {
                    out_bits = 0x7FC00000u;
                } else if (((zm >> tid) & 1ULL) != 0ULL) {
                    out_bits = (((nzm >> tid) & 1ULL) != 0ULL) ? 0x80000000u : 0u;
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
                    float out_v = cuda_unscale_bilateral_2e(sc_v + static_cast<double>(lat_v), row_m[r], row_e[r], col_m[c], col_e[c]);
                    out_bits = scar_f32_to_bits(out_v);
                }
            }
            s_u32[tid] = out_bits;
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
                s_u32[tid] = sp_u32[static_cast<size_t>(lo) * 2u + 1u];
            }
        }
        __syncthreads();
        out_u[tid] = (tid < valid) ? s_u32[tid] : 0u;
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
    __shared__ double s_red[4];
    __shared__ double s_coeffs[256]; /* Supports eff_rank <= 256 per tile */
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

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

        uint32_t r_use = (eff_rank <= 256u) ? eff_rank : 256u;
        /* Pass 1: compute all c_k BEFORE modifying x_out (100% in-place safe!) */
        #pragma unroll 1
        for (uint32_t k = 0u; k < r_use; ++k) {
            double partial = 0.0;
            for (uint32_t d = tid; d < dim; d += blockDim.x) {
                float xv = scar_core_sanitize_f32(x_in[static_cast<size_t>(d) * num_frames + t]);
                partial += static_cast<double>(scar_core_sanitize_f32(u_tilde_j[static_cast<size_t>(d) * eff_rank + k]))
                           * static_cast<double>(xv);
            }
            partial = scar_warp_reduce_sum_f64(partial);
            if (lane == 0u) s_red[warp] = partial;
            __syncthreads();
            if (tid == 0u) {
                s_coeffs[k] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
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
static float g_host_e8_lut[256][8];
static float g_host_d4_lut[256][4];
static float g_host_signs64[64];
static int   g_host_luts_built = 0;

static int ensure_cuda_dev_luts(cudaStream_t stream, CudaSciDevLuts** out_slot) {
    int dev_id = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev_id));
    if (dev_id < 0 || dev_id >= 16) return -1;
    std::lock_guard<std::mutex> lock(g_cuda_lut_mtx);
    CudaSciDevLuts* slot = &g_cuda_luts[dev_id];
    if (!slot->ready) {
        if (!g_host_luts_built) {
            scar_build_canonical_e8_lut256(g_host_e8_lut);
            scar_sci_build_default_d4_lut(g_host_d4_lut);
            scar_sci_build_default_signs64(g_host_signs64);
            g_host_luts_built = 1;
        }
        float* t_e8 = nullptr;
        float* t_d4 = nullptr;
        float* t_sg = nullptr;
        cudaEvent_t ev = nullptr;
        if (cudaMalloc(&t_e8, sizeof(g_host_e8_lut)) != cudaSuccess ||
            cudaMalloc(&t_d4, sizeof(g_host_d4_lut)) != cudaSuccess ||
            cudaMalloc(&t_sg, sizeof(g_host_signs64)) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaMemcpyAsync(t_e8, g_host_e8_lut, sizeof(g_host_e8_lut), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(t_d4, g_host_d4_lut, sizeof(g_host_d4_lut), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(t_sg, g_host_signs64, sizeof(g_host_signs64), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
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

    /* CHG-03: ScarBlockViewV6 container pointers are alignment-safe const uint8_t* directly */
    CudaSci2DParams P;
    P.rows             = view->rows;
    P.cols             = view->cols;
    P.blocks_per_row   = view->blocks_per_row;
    P.codec_mode       = view->hdr.codec_mode;
    P.scar_rank        = view->hdr2d.scar_rank;
    P.subflags2d       = view->subflags2d;
    P.num_blocks       = view->hdr.num_blocks;
    P.num_queries      = static_cast<uint32_t>(num_queries);
    P.deq_offset       = cuda_bv6_u8_offset_or(view, view->row_m_f16, view->hdr2d.deq_offset);
    P.gamma_offset     = cuda_bv6_u8_offset_or(view, view->gamma_ranks, view->hdr2d.reserved[2]);
    P.ta_offset        = cuda_bv6_u8_offset_or(view, view->ta_2bit, view->hdr2d.ta_offset);
    P.tb_offset        = cuda_bv6_u8_offset_or(view, view->tb_2bit, view->hdr2d.tb_offset);
    P.codes_offset     = cuda_bv6_u8_offset_or(
        view,
        (view->raw_bypass_f32 != nullptr) ? view->raw_bypass_f32 : view->codes_u8,
        view->hdr.codes_offset
    );
    P.scales_offset    = cuda_bv6_u8_offset_or(view, view->block_scales, view->hdr.scales_offset);
    P.zmask_offset     = view->hdr2d.reserved[3];
    P.nzero_offset     = view->hdr2d.reserved[4];
    P.spikes_offset    = cuda_bv6_u8_offset_or(view, view->row_spike_offsets, view->hdr2d.reserved[5]);
    P.num_spikes       = view->hdr.num_spikes;
    P.zmask_active_cnt = view->zmask_active_cnt;
    P.nzero_active_cnt = view->nzero_active_cnt;
    P.dir_words        = static_cast<uint32_t>((static_cast<uint64_t>(view->hdr.num_blocks) + 63ULL) >> 6);
    P.nan_offset       = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                             ? view->hdr.masks_offset
                             : 0u;
    P.nan_active_cnt   = view->nan_active_cnt;
    P.pad0             = 0u;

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
    if (d_in_d_by_t == NULL || d_out_d_by_t == NULL || dim == 0u || num_frames == 0u) return -1;
    if (eff_rank > 0u && (d_u_j == NULL || d_u_tilde_j == NULL || eff_rank > 256u)) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_opaque);
    unsigned int grid = (num_frames < 65535u) ? static_cast<unsigned int>(num_frames) : 65535u;
    scar_cuda_oblique_proj_apply_kernel<<<grid, 128u, 0u, stream>>>(
        d_u_j, d_u_tilde_j, d_in_d_by_t, d_out_d_by_t, dim, num_frames, eff_rank
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

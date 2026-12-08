/*
 * native/src/cuda/e8_substrate.cu
 *
 * Phase 2 & 3 Sovereign CUDA Gosset E8 Substrate + UVV Zero-Shadow Plasticity:
 *   - Single 8 KiB __constant__ float c_lut_e8[256][8] per CUDA device
 *   - 2-Stage __shfl_xor_sync + SMEM FWHT-64 Rademacher
 *   - Zero-[O,I]-Materialization Fused E8 + UVV(4/8-bit) + 2-bit Ternary + Fast-Scar GEMMs (fwd & bwd_x)
 *   - Single-launch 16 KiB SMEM Block-64 Cholesky SPD Inverse (replaces 34 Halley GEMMs)
 *   - < 4.5 MiB Streaming Tile UVV(4,0) / UVV(8,16) + 5-step Quintic Newton-Schulz + Noble-8 QMC + ATLS + V1
 */

#include "scar_cuda_common.cuh"
#include <atomic>
#include <mutex>
#include <string.h>

/* Single 8 KiB Gosset E8 lookup table in constant memory per device */
static __constant__ float c_lut_e8[256][8];
static std::atomic<uint32_t> g_e8_lut_state[32];
static cudaEvent_t g_e8_lut_events[32];
static std::mutex g_e8_lut_mu;
static std::once_flag g_e8_lut_host_once;
static float g_e8_host_lut[256][8];

static int scar_cuda_ensure_e8_lut_initialized_on_stream(cudaStream_t stream) {
    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 32 && g_e8_lut_state[dev].load(std::memory_order_acquire) == 2u) {
        return 0;
    }

    std::call_once(g_e8_lut_host_once, []() {
        scar_build_canonical_e8_lut256(g_e8_host_lut);
    });

    std::lock_guard<std::mutex> lock(g_e8_lut_mu);
    if (dev < 0 || dev >= 32) {
        SCAR_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lut_e8, g_e8_host_lut, sizeof(g_e8_host_lut), 0, cudaMemcpyHostToDevice, stream));
        return 0;
    }

    uint32_t st = g_e8_lut_state[dev].load(std::memory_order_acquire);
    if (st == 2u) {
        return 0;
    }
    if (st == 1u) {
        cudaError_t q = cudaEventQuery(g_e8_lut_events[dev]);
        if (q == cudaSuccess) {
            g_e8_lut_state[dev].store(2u, std::memory_order_release);
            return 0;
        }
        if (q == cudaErrorNotReady) {
            SCAR_CUDA_CHECK(cudaStreamWaitEvent(stream, g_e8_lut_events[dev], 0));
            return 0;
        }
        /* Event invalidated (e.g. device reset): re-initialize below */
        g_e8_lut_events[dev] = nullptr;
    }

    if (g_e8_lut_events[dev] == nullptr) {
        size_t cur_stack = 0u;
        if (cudaDeviceGetLimit(&cur_stack, cudaLimitStackSize) != cudaSuccess) {
            (void)cudaGetLastError();
        } else if (cur_stack < 16384u) {
            if (cudaDeviceSetLimit(cudaLimitStackSize, 16384u) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
        SCAR_CUDA_CHECK(cudaEventCreateWithFlags(&g_e8_lut_events[dev], cudaEventDisableTiming));
    }
    SCAR_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lut_e8, g_e8_host_lut, sizeof(g_e8_host_lut), 0, cudaMemcpyHostToDevice, stream));
    SCAR_CUDA_CHECK(cudaEventRecord(g_e8_lut_events[dev], stream));
    g_e8_lut_state[dev].store(1u, std::memory_order_release);
    return 0;
}

int scar_cuda_ensure_e8_lut_initialized(void) {
    return scar_cuda_ensure_e8_lut_initialized_on_stream(0);
}

int scar_streaming_e8_accum_init(ScarStreamingE8Accum* acc, uint32_t max_in_features) {
    if (!acc) return -1;
    memset(acc, 0, sizeof(*acc));
    if (max_in_features > 0x3FFFFFFFu) {
        return -2;
    }
    uint32_t max_I = (max_in_features < 64u) ? 64u : ((max_in_features + 63u) & ~63u);
    uint32_t max_n_blk = max_I / 64u;

    /* Exact budget at max_I <= 6144 stays strictly < 4.50 MiB (tile_rows=16 at 6144 -> 4.133 MiB),
     * while scaling proportionally for d_model > 2048 (max_I > 6144) on CUDA 80GB! */
    size_t cov_bytes     = (size_t)max_n_blk * 64ULL * 64ULL * sizeof(float);
    size_t ns_bmat_bytes = 2048ULL * sizeof(float);
    size_t scalars_bytes = 64ULL * sizeof(float);

    size_t tile_rows = 32ULL;
    size_t tile_bytes = tile_rows * (size_t)max_I * sizeof(float);
    if (3ULL * tile_bytes + 2ULL * cov_bytes + ns_bmat_bytes + scalars_bytes >= SCAR_MAX_STREAM_WORKSPACE_BYTES) {
        tile_rows = 16ULL;
        tile_bytes = tile_rows * (size_t)max_I * sizeof(float);
    }
    size_t total = 3ULL * tile_bytes + 2ULL * cov_bytes + ns_bmat_bytes + scalars_bytes;
    uint8_t* raw = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc((void**)&raw, total));
    cudaError_t ce = cudaMemset(raw, 0, total);
    if (ce != cudaSuccess) {
        cudaFree(raw);
        return -((int)ce);
    }

    size_t off = 0;
    acc->d_tile_grad = (float*)(raw + off); off += tile_bytes;
    acc->d_tile_w    = (float*)(raw + off); off += tile_bytes;
    acc->d_tile_look = (float*)(raw + off); off += tile_bytes;
    acc->d_prec_mats = (float*)(raw + off); off += cov_bytes;
    acc->d_null_mats = (float*)(raw + off); off += cov_bytes;
    acc->d_ns_bmat   = (float*)(raw + off); off += ns_bmat_bytes;
    acc->d_scalars   = (float*)(raw + off);
    acc->tile_rows       = (uint32_t)tile_rows;
    acc->max_in_features = max_I;
    acc->workspace_bytes = total;
    cudaError_t se = cudaStreamSynchronize(0);
    if (se != cudaSuccess) {
        cudaFree(raw);
        memset(acc, 0, sizeof(*acc));
        return -((int)se);
    }
    return 0;
}

size_t scar_streaming_e8_accum_atls_ws_bytes(uint32_t O, uint32_t I, uint32_t r_s, uint32_t r_fast) {
    if (O == 0u || I == 0u || (I & 63u) != 0u) return 0u;
    auto sat_mul = [](size_t a, size_t b) -> size_t {
        if (a != 0u && b > SIZE_MAX / a) return SIZE_MAX;
        return a * b;
    };
    auto sat_add_a64 = [](size_t acc, size_t nb) -> size_t {
        if (acc == SIZE_MAX || nb == SIZE_MAX) return SIZE_MAX;
        if (nb == 0u) return acc;
        if (nb > SIZE_MAX - 63u) return SIZE_MAX;
        size_t a64 = SCAR_ALIGN64(nb);
        return (a64 > SIZE_MAX - acc) ? SIZE_MAX : (acc + a64);
    };

    size_t tot = 0u;
    size_t c_bytes = sat_mul((size_t)O, (size_t)(I >> 3));
    tot = sat_add_a64(tot, c_bytes);
    if (r_s > 0u) {
        size_t i_q = (size_t)scar_ternary_row_bytes(I);
        size_t r_q = (size_t)scar_ternary_row_bytes(r_s);
        tot = sat_add_a64(tot, sat_mul((size_t)r_s, i_q));
        tot = sat_add_a64(tot, sat_mul((size_t)O, r_q));
        tot = sat_add_a64(tot, sat_mul((size_t)O, sizeof(float)));
        tot = sat_add_a64(tot, sat_mul((size_t)r_s, sizeof(float)));
    }
    if (r_fast > 0u && r_fast <= 32u) {
        tot = sat_add_a64(tot, sat_mul(sat_mul((size_t)r_fast, (size_t)I), sizeof(float)));
    }
    return tot;
}

int scar_streaming_e8_accum_ensure_atls_ws(
    ScarStreamingE8Accum* acc,
    uint32_t O,
    uint32_t I,
    uint32_t r_s,
    uint32_t r_fast
) {
    if (!acc) return -1;
    size_t req = scar_streaming_e8_accum_atls_ws_bytes(O, I, r_s, r_fast);
    if (req == 0u) return 0;
    if (req == SIZE_MAX) return -2;
    if (acc->d_atls_ws != nullptr && acc->atls_ws_bytes >= req) {
        return 0;
    }
    void* new_ws = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc(&new_ws, req));
    if (acc->d_atls_ws != nullptr) {
        cudaFree(acc->d_atls_ws);
    }
    acc->d_atls_ws = new_ws;
    acc->atls_ws_bytes = req;
    return 0;
}

void scar_streaming_e8_accum_free(ScarStreamingE8Accum* acc) {
    if (!acc) return;
    if (acc->d_atls_ws) {
        cudaFree(acc->d_atls_ws);
    }
    if (acc->d_tile_grad) {
        cudaFree(acc->d_tile_grad);
    }
    memset(acc, 0, sizeof(*acc));
}

/* ============================================================================
 * 1. 2-Stage Warp-Shuffle + SMEM FWHT-64 Rademacher & Conway-Sloane E8 Encoder
 * ============================================================================ */

__global__ void scar_fwht64_rademacher_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_signs,
    float* __restrict__ d_y,
    size_t total_blocks64,
    size_t I_blocks64,
    int inverse
) {
    int tid = (int)threadIdx.x; /* 0..63 */
    __shared__ float smem64[64];

    for (size_t blk = (size_t)blockIdx.x; blk < total_blocks64; blk += (size_t)gridDim.x) {
        size_t col_blk = blk % I_blocks64;
        size_t idx = blk * 64ULL + (size_t)tid;
        float sgn = d_signs ? d_signs[col_blk * 64ULL + (size_t)tid] : scar_rademacher_sign(0ULL, tid);
        float x_val = d_x[idx];
        float out = scar_dev_fwht64_2stage_smem(x_val, sgn, tid, smem64, inverse);
        d_y[idx] = out;
    }
}

int cuda_fwht64_rademacher_batch(
    const float* d_x,
    const float* d_signs,
    float* d_y,
    int N,
    int I,
    int inverse,
    cudaStream_t stream
) {
    if (N <= 0 || I <= 0) return 0;
    if ((I & 63) != 0) return -2;
    size_t i_blks = (size_t)(I >> 6);
    size_t total_blks = (size_t)N * i_blks;
    uint32_t gx = (total_blks > 2147483647ULL) ? 2147483647u : (uint32_t)total_blks;
    scar_fwht64_rademacher_kernel<<<gx, 64, 0, stream>>>(
        d_x, d_signs, d_y, total_blks, i_blks, inverse
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Overflow-immune IEEE-754 double Gosset E8 Voronoi encoder over c_lut_e8[256][8]:
 * Maximizes <x, u_c> - 0.5 * ||u_c||_2^2 in double without ||x||_2^2 overflow or ULP absorption.
 * When prefer_old != 0, retains old_c unless another codeword strictly improves score by > 1e-12. */
SCAR_DEV uint8_t scar_dev_encode_e8_lut_f64(const float* x8, int prefer_old, uint8_t old_c) {
    double x_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x_reg[k] = (double)scar_dev_sanitize(x8[k]);
    }
    double best_score   = 0.0;
    double best_half_n2 = 0.0;
    uint8_t best_c      = 0u;
    if (prefer_old) {
        double dot0 = 0.0;
        double n2_0 = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double u = (double)c_lut_e8[old_c][k];
            dot0 += x_reg[k] * u;
            n2_0 += u * u;
        }
        best_half_n2 = 0.5 * n2_0;
        best_score   = dot0 - best_half_n2;
        best_c       = old_c;
        #pragma unroll 1
        for (int c = 0; c < 256; ++c) {
            double dot = 0.0;
            double n2  = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                double u = (double)c_lut_e8[c][k];
                dot += x_reg[k] * u;
                n2  += u * u;
            }
            double half_n2 = 0.5 * n2;
            double score   = dot - half_n2;
            if (score > best_score + 1e-12 ||
                (score == best_score && fabs(score) > 1e16 && half_n2 + 1e-12 < best_half_n2)) {
                best_score   = score;
                best_half_n2 = half_n2;
                best_c       = (uint8_t)c;
            }
        }
    } else {
        #pragma unroll 1
        for (int c = 1; c < 256; ++c) {
            double dot = 0.0;
            double n2  = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                double u = (double)c_lut_e8[c][k];
                dot += x_reg[k] * u;
                n2  += u * u;
            }
            double half_n2 = 0.5 * n2;
            double score   = dot - half_n2;
            if (score > best_score || (score == best_score && half_n2 < best_half_n2)) {
                best_score   = score;
                best_half_n2 = half_n2;
                best_c       = (uint8_t)c;
            }
        }
    }
    return best_c;
}

/* M5.3 Cooperative 8-lane intra-octad Gosset E8 Voronoi encoder (0.0-ULP bit-identical to
 * scar_dev_encode_e8_lut_f64(x8, 0, 0u)!). All 8 lanes sub_lane in 0..7 of an octad MUST live
 * contiguously within the same 32-lane warp (e.g. oct = tid >> 3, sub_lane = tid & 7 in 64-thread CTA). */
SCAR_DEV uint8_t scar_dev_encode_e8_lut_octad8_f64(const float* x8, int sub_lane) {
    double x_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x_reg[k] = (double)scar_dev_sanitize(x8[k]);
    }
    int c_start = sub_lane << 5;
    double best_score   = 0.0;
    double best_half_n2 = 0.0;
    uint32_t best_c     = (uint32_t)c_start;
    bool has_best       = false;
    #pragma unroll 1
    for (int c = c_start; c < c_start + 32; ++c) {
        double dot = 0.0;
        double n2  = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double u = (double)c_lut_e8[c][k];
            dot += x_reg[k] * u;
            n2  += u * u;
        }
        double half_n2 = 0.5 * n2;
        double score   = dot - half_n2;
        if (!has_best ||
            score > best_score ||
            (score == best_score && (half_n2 < best_half_n2 || (half_n2 == best_half_n2 && (uint32_t)c < best_c)))) {
            best_score   = score;
            best_half_n2 = half_n2;
            best_c       = (uint32_t)c;
            has_best     = true;
        }
    }
    #pragma unroll
    for (int delta = 4; delta >= 1; delta >>= 1) {
        int o_shi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, __double2hiint(best_score), delta);
        int o_slo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, __double2loint(best_score), delta);
        double o_score = __hiloint2double(o_shi, o_slo);

        int o_nhi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, __double2hiint(best_half_n2), delta);
        int o_nlo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, __double2loint(best_half_n2), delta);
        double o_half_n2 = __hiloint2double(o_nhi, o_nlo);

        uint32_t o_c = __shfl_xor_sync(SCAR_FULL_WARP_MASK, best_c, delta);
        if (o_score > best_score ||
            (o_score == best_score && (o_half_n2 < best_half_n2 || (o_half_n2 == best_half_n2 && o_c < best_c)))) {
            best_score   = o_score;
            best_half_n2 = o_half_n2;
            best_c       = o_c;
        }
    }
    return (uint8_t)best_c;
}

/* UB-free clamped float-to-int quantizers (guards against |val| > INT_MAX / NaN PTX cvt UB) */
SCAR_DEV int scar_dev_quant_clamped_rn(float val, int lo, int hi) {
    float c = scar_dev_clamp_finite(val, (float)lo, (float)hi);
    int q = __float2int_rn(c);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

SCAR_DEV int scar_dev_quant_clamped_floor(float val, int lo, int hi) {
    float c = scar_dev_clamp_finite(val, (float)lo, (float)hi);
    int q = (int)floorf(c);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

__global__ void scar_e8_encode_vec8_kernel(
    const float* __restrict__ d_w_rot,
    uint8_t* __restrict__ d_codes,
    size_t total_vec8
) {
    for (size_t idx8 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
         idx8 < total_vec8;
         idx8 += (size_t)gridDim.x * (size_t)blockDim.x) {
        d_codes[idx8] = scar_dev_encode_e8_lut_f64(d_w_rot + (idx8 << 3), 0, 0u);
    }
}

int cuda_e8_encode_rows(
    const float* d_w_rot_scaled,
    uint8_t* d_codes_u8,
    int O,
    int I,
    cudaStream_t stream
) {
    if (O <= 0 || I <= 0) return 0;
    if ((I & 7) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;
    size_t total_vec8 = (size_t)O * (size_t)(I >> 3);
    uint32_t threads = 256u;
    size_t blocks_sz = (total_vec8 + (size_t)threads - 1ULL) / (size_t)threads;
    uint32_t blocks = (blocks_sz > 2147483647ULL) ? 2147483647u : (uint32_t)blocks_sz;
    scar_e8_encode_vec8_kernel<<<blocks, threads, 0, stream>>>(d_w_rot_scaled, d_codes_u8, total_vec8);
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Shared-LUT 2-Level Gosset E8 Bucket Router for USCARv2 (uses the SINGLE c_lut_e8[256][8]!) */
__global__ void scar_uscar_route_e8_buckets_kernel(
    const float* __restrict__ d_h_world,
    const uint32_t* __restrict__ d_N_p_ptr,
    const uint8_t* __restrict__ d_bucket_cents_e8,
    const uint32_t* __restrict__ d_bucket_counts,
    uint32_t max_leaf_cap,
    int require_room,
    int32_t* __restrict__ d_top_buckets_out,
    int N_p_max,
    uint32_t d_world,
    uint32_t num_buckets,
    uint32_t top_m,
    uint32_t row_stride_floats,
    const uint32_t* __restrict__ d_total_minted = nullptr,
    const uint32_t* __restrict__ d_gate_nonzero = nullptr
) {
    int n = (int)blockIdx.x;
    int n_act = d_N_p_ptr ? (int)d_N_p_ptr[0] : N_p_max;
    if (n >= n_act || n >= N_p_max) return;
    if ((d_gate_nonzero != nullptr && d_gate_nonzero[0] == 0u) ||
        (!require_room && d_total_minted != nullptr && d_total_minted[0] == 0u)) {
        if (threadIdx.x == 0u) {
            d_top_buckets_out[(size_t)n * 2ULL + 0ULL] = -1;
            d_top_buckets_out[(size_t)n * 2ULL + 1ULL] = -1;
        }
        return;
    }

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ float s_rot[512];
    __shared__ double sd_red[2];

    const float* hw = d_h_world + (size_t)n * (size_t)row_stride_floats;
    double nrm2 = 0.0;
    for (uint32_t c = (uint32_t)tid; c < d_world; c += 64u) {
        float v = scar_dev_sanitize(hw[c]);
        nrm2 += (double)v * (double)v;
    }
    nrm2 = scar_warp_reduce_sum_f64(nrm2);
    if (lane == 0) sd_red[warp] = nrm2;
    __syncthreads();
    double tot_n2 = sd_red[0] + sd_red[1];
    if (tot_n2 <= 1e-300 || d_world == 0u) {
        if (tid == 0) {
            d_top_buckets_out[(size_t)n * 2ULL + 0ULL] = -1;
            d_top_buckets_out[(size_t)n * 2ULL + 1ULL] = -1;
        }
        return;
    }
    double inv_n = 1.0 / sqrt(tot_n2);

    uint32_t ng8 = d_world >> 3;
    float inv_sqrt_dw = rsqrtf((float)d_world);
    int b0 = -1, b1 = -1;
    float s0 = -FLT_MAX, s1 = -FLT_MAX;

    /* Outer loop over 64-bucket batches, inner loop over 512-channel SMEM tiles (supports arbitrary d_world!) */
    for (uint32_t b_base = 0u; b_base < num_buckets; b_base += 64u) {
        uint32_t b = b_base + (uint32_t)tid;
        bool active_b = (b < num_buckets) &&
                        !(require_room && d_bucket_counts != nullptr && d_bucket_counts[b] >= max_leaf_cap);
        float acc = 0.0f;

        for (uint32_t c0 = 0u; c0 < d_world; c0 += 512u) {
            uint32_t chunk = (c0 + 512u <= d_world) ? 512u : (d_world - c0);
            if ((d_world & 63u) == 0u) {
                uint32_t n_sb = chunk >> 6;
                for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                    uint32_t col = c0 + (sb << 6) + (uint32_t)tid;
                    float sgn = scar_rademacher_sign(0ULL, (int)(col & 63u));
                    float u_val = (float)((double)scar_dev_sanitize(hw[col]) * inv_n);
                    s_rot[(sb << 6) + (uint32_t)tid] = scar_dev_fwht64_2stage_smem(u_val, sgn, tid, smem64, 0);
                }
            } else {
                for (uint32_t i = (uint32_t)tid; i < chunk; i += 64u) {
                    s_rot[i] = (float)((double)scar_dev_sanitize(hw[c0 + i]) * inv_n);
                }
            }
            __syncthreads();

            if (active_b) {
                const uint8_t* ce8 = d_bucket_cents_e8 + (size_t)b * (size_t)ng8 + (size_t)(c0 >> 3);
                uint32_t cg8 = chunk >> 3;
                for (uint32_t g = 0u; g < cg8; ++g) {
                    uint8_t cd = ce8[g];
                    if (cd != 0u) {
                        const float* qr = s_rot + (g << 3);
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            acc = fmaf(qr[d], c_lut_e8[cd][d], acc);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_b) {
            float sc = acc * inv_sqrt_dw;
            if (sc > s0 || (sc == s0 && (b0 < 0 || (int)b < b0))) {
                s1 = s0; b1 = b0;
                s0 = sc; b0 = (int)b;
            } else if (sc > s1 || (sc == s1 && (b1 < 0 || (int)b < b1))) {
                s1 = sc; b1 = (int)b;
            }
        }
    }

    __shared__ float s_cand_s[64][2];
    __shared__ int   s_cand_b[64][2];
    s_cand_s[tid][0] = s0; s_cand_b[tid][0] = b0;
    s_cand_s[tid][1] = s1; s_cand_b[tid][1] = b1;
    __syncthreads();

    if (tid == 0) {
        int wb0 = -1, wb1 = -1;
        float ws0 = -FLT_MAX, ws1 = -FLT_MAX;
        int lim = (num_buckets < 64u) ? (int)num_buckets : 64;
        for (int t = 0; t < lim; ++t) {
            for (int k = 0; k < 2; ++k) {
                int cb = s_cand_b[t][k];
                float cs = s_cand_s[t][k];
                if (cb < 0) continue;
                if (cb == wb0 || cb == wb1) continue;
                if (cs > ws0 || (cs == ws0 && (wb0 < 0 || cb < wb0))) {
                    ws1 = ws0; wb1 = wb0;
                    ws0 = cs;  wb0 = cb;
                } else if (cs > ws1 || (cs == ws1 && (wb1 < 0 || cb < wb1))) {
                    ws1 = cs;  wb1 = cb;
                }
            }
        }
        d_top_buckets_out[(size_t)n * 2ULL + 0ULL] = wb0;
        d_top_buckets_out[(size_t)n * 2ULL + 1ULL] = (top_m >= 2u) ? wb1 : -1;
    }
}

int cuda_uscar_route_e8_top_buckets(
    const float* d_h_world,
    const uint32_t* d_N_p_ptr,
    const uint8_t* d_bucket_cents_e8,
    const uint32_t* d_bucket_counts,
    uint32_t max_leaf_cap,
    int require_room,
    int32_t* d_top_buckets_out,
    int N_p_max,
    uint32_t d_world,
    uint32_t num_buckets,
    uint32_t top_m,
    cudaStream_t stream,
    uint32_t row_stride_floats,
    const uint32_t* d_total_minted,
    const uint32_t* d_gate_nonzero
) {
    if (N_p_max <= 0 || num_buckets == 0u) return 0;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;
    uint32_t eff_stride = (row_stride_floats >= d_world) ? row_stride_floats : d_world;
    scar_uscar_route_e8_buckets_kernel<<<N_p_max, 64, 0, stream>>>(
        d_h_world, d_N_p_ptr, d_bucket_cents_e8, d_bucket_counts,
        max_leaf_cap, require_room, d_top_buckets_out,
        N_p_max, d_world, num_buckets, top_m, eff_stride,
        d_total_minted, d_gate_nonzero
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 2. Zero-[O,I]-Materialization Fused E8 + Vernier + 2-Bit Ternary + Fast Scar GEMMs
 *    Includes exact 2^E Sterbenz-Dekker dynamic-range protection for +-FLT_MAX & 1e-42!
 * ============================================================================ */

SCAR_DEV float scar_dev_decode_vernier_elem(
    const void* d_vor,
    uint32_t vernier_bits,
    size_t row,
    int col,
    int I
) {
    if (!d_vor || vernier_bits == 0u) return 0.0f;
    if (vernier_bits == 4u) {
        const uint8_t* vor_u8 = (const uint8_t*)d_vor;
        uint8_t b = vor_u8[row * (size_t)(I >> 1) + (size_t)(col >> 1)];
        int8_t q = scar_unpack_s4_nibble(b, col & 1);
        return (float)q * SCAR_VORONOI_DELTA_4BIT;
    } else {
        const int8_t* vor_i8 = (const int8_t*)d_vor;
        int8_t q = vor_i8[row * (size_t)I + (size_t)col];
        return (float)q * SCAR_VORONOI_DELTA_8BIT;
    }
}

/*
 * Pre-pass: 2^E safe FWHT-64 Rademacher per row!
 * Each block handles one row n in [0..N-1] when we also compute row 2^E exponent,
 * OR to stay fast for large I, 256 threads compute row amax -> (s1, s2), then 2-stage FWHT-64!
 */
__global__ void scar_fwht64_2e_prep_fwd_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_signs,
    float* __restrict__ d_x_rot,
    int32_t* __restrict__ d_row_exp,    /* [N] */
    uint8_t* __restrict__ d_row_zero,   /* [N] */
    int N,
    int I,
    const uint32_t* __restrict__ d_N_active
) {
    int n = (int)blockIdx.x;
    if (n >= N) return;
    int tid = (int)threadIdx.x; /* 256 threads = 4 groups of 64! */
    if (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) {
        if (tid == 0) {
            d_row_exp[n] = 0;
            d_row_zero[n] = 1u;
        }
        float* yr_z = d_x_rot + (size_t)n * (size_t)I;
        for (int i = tid; i < I; i += 256) yr_z[i] = 0.0f;
        return;
    }
    const float* x_row = d_x + (size_t)n * (size_t)I;
    float* yr_row = d_x_rot + (size_t)n * (size_t)I;

    float lmax = 0.0f;
    for (int i = tid; i < I; i += 256) {
        float v = fabsf(scar_dev_sanitize(x_row[i]));
        if (v > lmax) lmax = v;
    }
    float wmax = scar_warp_reduce_max(lmax);
    __shared__ float s_wmax[8];
    __shared__ float s_fwht[4][64];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_wmax[warp] = wmax;
    __syncthreads();

    float amax = 0.0f;
    if (tid < 8) amax = s_wmax[tid];
    amax = scar_warp_reduce_max(amax);
    if (tid == 0) s_wmax[0] = amax;
    __syncthreads();
    amax = s_wmax[0];

    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_exp = 0, is_z = (amax == 0.0f) ? 1 : 0;
    bool need_scale = false;
    if (!is_z && amax > 1e30f) {
        int e_raw = 0;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_raw, &is_z);
        if (!is_z && e_raw > 100) {
            e_exp = e_raw - 100; /* <= 27 at FLT_MAX: prevents FWHT64 overflow while preserving 1e-20f! */
            s1 = scar_pow2_exact_f32(-e_exp);
            s2 = 1.0f;
            need_scale = true;
        }
    } else if (!is_z && amax < 1e-15f) {
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
        need_scale = (!is_z && e_exp != 0);
    }
    if (tid == 0) {
        d_row_exp[n] = need_scale ? e_exp : 0;
        d_row_zero[n] = (uint8_t)is_z;
    }

    /* 4 groups of 64 threads transform 4 blocks of 64 elements per iteration */
    int grp = tid >> 6;      /* 0..3 */
    int tid64 = tid & 63;    /* 0..63 */
    int n_blk64 = I >> 6;
    #pragma unroll 1
    for (int b0 = 0; b0 < n_blk64; b0 += 4) {
        int b = b0 + grp;
        float val = 0.0f;
        float sgn = 1.0f;
        if (b < n_blk64 && !is_z) {
            int col = (b << 6) + tid64;
            float xv = scar_dev_sanitize(x_row[col]);
            val = need_scale ? ((xv * s1) * s2) : xv;
            sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        }
        /* Intra-warp stages 1..16 */
        val *= sgn;
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            float p = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, m);
            val = (lane & m) ? (p - val) : (val + p);
        }
        s_fwht[grp][tid64] = val;
        __syncthreads();
        float p32 = s_fwht[grp][tid64 ^ 32];
        val = ((tid64 & 32) ? (p32 - val) : (val + p32)) * 0.125f;
        __syncthreads();
        if (b < n_blk64) {
            yr_row[(b << 6) + tid64] = is_z ? 0.0f : val;
        }
    }
}

/* Compute low-rank projections xa_tern [N, r_s] and xap_fast [N, r_fast] in rotated x_rot space
 * (100% bit-aligned with scar_simd_e8_ternary_gemm_f32 in src/c99/scar_codec_simd.c!) */
__global__ void scar_lowrank_proj_fwd_kernel(
    const float* __restrict__ d_x_rot,         /* [N, I] already 2^E scaled! */
    const uint8_t* __restrict__ d_row_zero,
    const uint8_t* __restrict__ d_a_tern_2bit, /* [r_s, I/4] */
    const __half* __restrict__ d_ap_f16,       /* [r_fast, I] */
    float* __restrict__ d_xa_out,              /* [N, r_s + r_fast] */
    int N,
    int I,
    int r_s,
    int r_fast
) {
    int n = (int)blockIdx.x;
    int r_tot = r_s + r_fast;
    if (n >= N || (int)blockIdx.y >= r_tot) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_row_zero[n]) {
        if (tid == 0) {
            for (int r_idx = (int)blockIdx.y; r_idx < r_tot; r_idx += (int)gridDim.y) {
                d_xa_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ float s_red[4];
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* xr_row = d_x_rot + (size_t)n * (size_t)I;

    for (int r_idx = (int)blockIdx.y; r_idx < r_tot; r_idx += (int)gridDim.y) {
        float sum = 0.0f;
        if (r_idx < r_s) {
            const uint8_t* a_row = d_a_tern_2bit + (size_t)r_idx * (size_t)(I >> 2);
            for (int i = tid; i < I; i += 128) {
                float xv = xr_row[i];
                float a_val = scar_unpack_ternary_elem(a_row, (size_t)i);
                sum += xv * a_val;
            }
        } else {
            int rf = r_idx - r_s;
            const __half* ap_row = d_ap_f16 + (size_t)rf * (size_t)I;
            for (int i = tid; i < I; i += 128) {
                float xv = xr_row[i];
                float ap_val = scar_dev_sanitize(__half2float(ap_row[i]));
                sum += xv * ap_val;
            }
        }

        float wsum = scar_warp_reduce_sum(sum);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            d_xa_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = tot;
        }
        __syncthreads();
    }
}

/*
 * M5.2 On-the-fly 2-Slice FP16 Dekker-WMMA Tensor Core E8 + Vernier + 2-Bit Ternary + Fast Scar GEMM Forward
 * Block: 128 threads (4 warps), Tile: BM=32 tokens x BN=32 output channels x BK=64 input channels.
 * Gosset E8 ({0, +-1, +-1.5, +-2}) + 4/8-bit Vernier is 0.0-ULP bit-exact in 1 __half slice!
 * ZERO [O, I] BF16/FP32 VRAM buffer!
 */
__global__ void scar_e8_vernier_ternary_gemm_fwd_kernel(
    const float* __restrict__ d_x_rot,          /* [N, I] */
    const int32_t* __restrict__ d_row_exp,      /* [N] */
    const uint8_t* __restrict__ d_row_zero,     /* [N] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const uint8_t* __restrict__ d_b_tern_2bit,  /* [O, r_s/4] or NULL */
    const __half* __restrict__ d_bp_f16,        /* [O, r_fast] or NULL */
    const float* __restrict__ d_xa_proj,        /* [N, r_s + r_fast] or NULL */
    const float* __restrict__ d_tau_gamma,      /* [2] or NULL */
    float host_tau,
    float host_gamma,
    float* __restrict__ d_y_out,                /* [N, O] */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    const uint32_t* __restrict__ d_N_active
) {
    const int tid = (int)threadIdx.x; /* 0..127 (4 warps) */
    const int m0 = (int)blockIdx.x * 32;

    int n_lim = N;
    if (d_N_active != nullptr) {
        uint32_t na = d_N_active[0];
        if ((int)na < n_lim) n_lim = (int)na;
    }
    if (m0 >= n_lim) {
        for (int n0 = (int)blockIdx.y * 32; n0 < O; n0 += (int)gridDim.y * 32) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                int gm = m0 + (idx >> 5);
                int go = n0 + (idx & 31);
                if (gm < N && go < O) {
                    d_y_out[(size_t)gm * (size_t)O + (size_t)go] = 0.0f;
                }
            }
        }
        return;
    }

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    const int i_bytes = I >> 3;
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;
    int r_tot = r_s + r_fast;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);

    #pragma unroll 1
    for (int n0 = (int)blockIdx.y * 32; n0 < O; n0 += (int)gridDim.y * 32) {
        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        #pragma unroll 1
        for (int k0 = 0; k0 < I; k0 += 64) {
            /* Cooperatively load sm.a.f_stage[32][64]: 128 threads load 2048 floats (16 each) */
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                int gm = m0 + r;
                sm.a.f_stage[r][c] = (gm < n_lim && !d_row_zero[gm])
                                         ? scar_dev_sanitize(d_x_rot[(size_t)gm * (size_t)I + (size_t)(k0 + c)])
                                         : 0.0f;
            }
            /* Cooperatively decode 32 x 8 = 256 E8 codewords into 0.0-ULP exact __half sm.b.h.hi[32][72] */
            #pragma unroll
            for (int cw_i = tid; cw_i < 256; cw_i += 128) {
                int r_o = cw_i >> 3;       /* 0..31 */
                int c_b = cw_i & 7;        /* 0..7  */
                int go = n0 + r_o;
                int k_byte = (k0 >> 3) + c_b;
                int col_base = c_b << 3;
                if (go < O) {
                    uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)k_byte];
                    if (vernier_bits == 0u || !d_vor) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sm.b.h.hi[r_o][col_base + j] = __half_as_ushort(__float2half_rn(c_lut_e8[code][j]));
                        }
                    } else if (vernier_bits == 4u) {
                        const uint8_t* vor_row = (const uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1) + (size_t)((k0 + col_base) >> 1);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint8_t vb = vor_row[j];
                            float v0 = (float)scar_unpack_s4_nibble(vb, 0) * SCAR_VORONOI_DELTA_4BIT;
                            float v1 = (float)scar_unpack_s4_nibble(vb, 1) * SCAR_VORONOI_DELTA_4BIT;
                            sm.b.h.hi[r_o][col_base + 2 * j + 0] = __half_as_ushort(__float2half_rn(c_lut_e8[code][2 * j + 0] + v0));
                            sm.b.h.hi[r_o][col_base + 2 * j + 1] = __half_as_ushort(__float2half_rn(c_lut_e8[code][2 * j + 1] + v1));
                        }
                    } else {
                        const int8_t* vor_row = (const int8_t*)d_vor + (size_t)go * (size_t)I + (size_t)(k0 + col_base);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sm.b.h.hi[r_o][col_base + j] = __half_as_ushort(__float2half_rn(c_lut_e8[code][j] + (float)vor_row[j] * SCAR_VORONOI_DELTA_8BIT));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sm.b.h.hi[r_o][col_base + j] = 0u;
                    }
                }
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 1);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int gm = m0 + (idx >> 5);
            int go = n0 + (idx & 31);
            if (gm >= N || go >= O) continue;
            if (gm >= n_lim || d_row_zero[gm]) {
                d_y_out[(size_t)gm * (size_t)O + (size_t)go] = 0.0f;
                continue;
            }
            int e_x = d_row_exp[gm];
            int ec_x = (e_x > 300) ? 300 : ((e_x < -300) ? -300 : e_x);
            double scale_ex = (e_x != 0) ? scar_pow2_exact_f64(ec_x) : 1.0;
            double y_s = acc8[u] * (double)sc_base;

            if (r_s > 0 && d_b_tern_2bit && d_xa_proj && sc_tern != 0.0f) {
                const uint8_t* b_row = d_b_tern_2bit + (size_t)go * (size_t)r_q;
                const float* xa_row = d_xa_proj + (size_t)gm * (size_t)r_tot;
                double t_sum = 0.0;
                for (int r = 0; r < r_s; ++r) {
                    t_sum += (double)scar_dev_sanitize(xa_row[r]) * (double)scar_unpack_ternary_elem(b_row, (size_t)r);
                }
                y_s += t_sum * (double)sc_tern;
            }
            if (r_fast > 0 && d_bp_f16 && d_xa_proj && tau != 0.0f) {
                const __half* bp_row = d_bp_f16 + (size_t)go * (size_t)r_fast;
                const float* xap_row = d_xa_proj + (size_t)gm * (size_t)r_tot + (size_t)r_s;
                double f_sum = 0.0;
                for (int rf = 0; rf < r_fast; ++rf) {
                    f_sum += (double)scar_dev_sanitize(xap_row[rf]) * (double)scar_dev_sanitize(__half2float(bp_row[rf]));
                }
                y_s += f_sum * (double)tau;
            }

            d_y_out[(size_t)gm * (size_t)O + (size_t)go] = scar_dev_clamp_f64_to_f32(y_s * scale_ex);
        }
    }
}

int cuda_e8_fwht64_vernier_ternary_gemm_fwd(
    const float* d_x,
    const uint8_t* d_codes_u8,
    const void* d_vor,
    uint32_t vernier_bits,
    const uint8_t* d_a_tern_2bit,
    const uint8_t* d_b_tern_2bit,
    const __half* d_bp_f16,
    const __half* d_ap_f16,
    const float* d_signs_in,
    const float* d_tau_gamma,
    float host_tau_base,
    float host_gamma_scar,
    float* d_y_out,
    float* d_x_rot_scratch,
    float* d_xa_scratch,
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream,
    const uint32_t* d_N_active
) {
    if (N <= 0 || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    int r_tot  = eff_rs + eff_rf;

    size_t rot_bytes = SCAR_ALIGN64((size_t)N * (size_t)I * sizeof(float));
    size_t xa_bytes  = SCAR_ALIGN64((size_t)N * (size_t)(r_tot + 2) * sizeof(float));
    uint8_t* tmp_alloc = nullptr;
    size_t tmp_need = (d_x_rot_scratch ? 0ULL : rot_bytes) + (d_xa_scratch ? 0ULL : xa_bytes);
    if (tmp_need > 0ULL) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_alloc, tmp_need, stream));
    }

    size_t tmp_off = 0ULL;
    float* x_rot_buf = d_x_rot_scratch;
    if (!x_rot_buf) {
        x_rot_buf = (float*)(void*)(tmp_alloc + tmp_off);
        tmp_off += rot_bytes;
    }
    float* xa_buf = d_xa_scratch;
    if (!xa_buf) {
        xa_buf = (float*)(void*)(tmp_alloc + tmp_off);
    }

    float* d_xa_proj = xa_buf;
    int32_t* d_row_exp = (int32_t*)(xa_buf + (size_t)N * (size_t)(eff_rs + eff_rf));
    uint8_t* d_row_zero = (uint8_t*)(d_row_exp + N);

    scar_fwht64_2e_prep_fwd_kernel<<<N, 256, 0, stream>>>(
        d_x, d_signs_in, x_rot_buf, d_row_exp, d_row_zero, N, I, d_N_active
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    if (r_tot > 0) {
        unsigned gy_lr = ((unsigned)r_tot > 65535u) ? 65535u : (unsigned)r_tot;
        dim3 grid_lr((unsigned)N, gy_lr, 1u);
        scar_lowrank_proj_fwd_kernel<<<grid_lr, 128, 0, stream>>>(
            x_rot_buf, d_row_zero,
            eff_rs > 0 ? d_a_tern_2bit : nullptr,
            eff_rf > 0 ? d_ap_f16 : nullptr,
            d_xa_proj, N, I, eff_rs, eff_rf
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    unsigned n_tiles_fwd = (unsigned)(((uint64_t)(unsigned)N + 31ULL) / 32ULL);
    unsigned o_tiles = (unsigned)(((uint64_t)(unsigned)O + 31ULL) / 32ULL);
    unsigned gy_gemm = (o_tiles > 65535u) ? 65535u : o_tiles;
    dim3 grid_gemm(n_tiles_fwd, gy_gemm, 1u);
    scar_e8_vernier_ternary_gemm_fwd_kernel<<<grid_gemm, 128, 0, stream>>>(
        x_rot_buf, d_row_exp, d_row_zero, d_codes_u8, d_vor, vernier_bits,
        eff_rs > 0 ? d_b_tern_2bit : nullptr,
        eff_rf > 0 ? d_bp_f16 : nullptr,
        r_tot > 0 ? d_xa_proj : nullptr,
        d_tau_gamma, host_tau_base, host_gamma_scar,
        d_y_out, N, O, I, eff_rs, eff_rf, d_N_active
    );
    err = cudaGetLastError();
    if (tmp_alloc) {
        scar_cuda_free_async(tmp_alloc, stream);
    }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

/* ============================================================================
 * 3. Zero-[O,I]-Materialization Fused E8 + Vernier + Ternary Backward wrt x (bwd_x)
 * ============================================================================ */

__global__ void scar_dy_2e_prep_bwd_kernel(
    const float* __restrict__ d_dy,
    int32_t* __restrict__ d_row_exp,
    uint8_t* __restrict__ d_row_zero,
    int N,
    int O,
    const uint32_t* __restrict__ d_N_active
) {
    int n = (int)blockIdx.x;
    if (n >= N) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) {
        if (tid == 0) {
            d_row_exp[n] = 0;
            d_row_zero[n] = 1u;
        }
        return;
    }
    const float* dy_row = d_dy + (size_t)n * (size_t)O;
    float lmax = 0.0f;
    for (int o = tid; o < O; o += 128) {
        float v = fabsf(scar_dev_sanitize(dy_row[o]));
        if (v > lmax) lmax = v;
    }
    float wmax = scar_warp_reduce_max(lmax);
    __shared__ float s_max[4];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_max[warp] = wmax;
    __syncthreads();
    if (tid == 0) {
        float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
        int e_exp = 0, is_z = (amax == 0.0f) ? 1 : 0;
        if (!is_z && amax > 1e30f) {
            int e_raw = 0;
            scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_raw, &is_z);
            e_exp = (!is_z && e_raw > 100) ? (e_raw - 100) : 0;
        } else if (!is_z && amax < 1e-15f) {
            scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
            if (is_z) e_exp = 0;
        }
        d_row_exp[n] = e_exp;
        d_row_zero[n] = (uint8_t)is_z;
    }
}

__global__ void scar_lowrank_proj_bwd_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_zero,
    const uint8_t* __restrict__ d_b_tern_2bit, /* [O, r_s/4] */
    const __half* __restrict__ d_bp_f16,       /* [O, r_fast] */
    float* __restrict__ d_dyb_out,             /* [N, r_s + r_fast] */
    int N,
    int O,
    int r_s,
    int r_fast
) {
    int n = (int)blockIdx.x;
    int r_tot = r_s + r_fast;
    if (n >= N || (int)blockIdx.y >= r_tot) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_row_zero[n]) {
        if (tid == 0) {
            for (int r_idx = (int)blockIdx.y; r_idx < r_tot; r_idx += (int)gridDim.y) {
                d_dyb_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = 0.0f;
            }
        }
        return;
    }
    int e_dy = d_row_exp[n];
    float s1 = 1.0f, s2 = 1.0f;
    if (e_dy != 0) {
        int neg_e = -e_dy;
        int e1 = neg_e / 2;
        s1 = scar_pow2_exact_f32(e1);
        s2 = scar_pow2_exact_f32(neg_e - e1);
    }
    __shared__ float s_red[4];
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* dy_row = d_dy + (size_t)n * (size_t)O;

    for (int r_idx = (int)blockIdx.y; r_idx < r_tot; r_idx += (int)gridDim.y) {
        float sum = 0.0f;
        if (r_idx < r_s) {
            int r_bytes = (int)scar_ternary_row_bytes((uint32_t)r_s);
            for (int o = tid; o < O; o += 128) {
                float dv = scar_dev_sanitize(dy_row[o]);
                if (e_dy != 0) dv = (dv * s1) * s2;
                const uint8_t* b_row = d_b_tern_2bit + (size_t)o * (size_t)r_bytes;
                sum += dv * scar_unpack_ternary_elem(b_row, (size_t)r_idx);
            }
        } else {
            int rf = r_idx - r_s;
            for (int o = tid; o < O; o += 128) {
                float dv = scar_dev_sanitize(dy_row[o]);
                if (e_dy != 0) dv = (dv * s1) * s2;
                float bpv = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)o * (size_t)r_fast + (size_t)rf]));
                sum += dv * bpv;
            }
        }
        float wsum = scar_warp_reduce_sum(sum);
        if (lane == 0) s_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            d_dyb_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        }
        __syncthreads();
    }
}

/*
 * M5.2 2-Slice FP16 Dekker-WMMA Transpose GEMM: dx_rot [N, I] = (tau / sqrt(I)) * (dy_scaled @ W_rot)
 * Block: 128 threads (4 warps), Tile: BM=32 tokens x BI=32 input channels (4 E8 bytes) x BO=64 output channels.
 */
__global__ void scar_e8_vernier_bwd_dxrot_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_zero,
    const uint8_t* __restrict__ d_codes_u8,
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const float* __restrict__ d_tau_gamma,
    float host_tau,
    float* __restrict__ d_dx_rot_out, /* [N, I] */
    int N,
    int O,
    int I,
    const uint32_t* __restrict__ d_N_active
) {
    const int tid = (int)threadIdx.x; /* 0..127 */
    const int m0 = (int)blockIdx.x * 32;

    int n_lim = N;
    if (d_N_active != nullptr) {
        uint32_t na = d_N_active[0];
        if ((int)na < n_lim) n_lim = (int)na;
    }
    if (m0 >= n_lim) {
        for (int i0 = (int)blockIdx.y * 32; i0 < I; i0 += (int)gridDim.y * 32) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                int gm = m0 + (idx >> 5);
                int gi = i0 + (idx & 31);
                if (gm < N && gi < I) {
                    d_dx_rot_out[(size_t)gm * (size_t)I + (size_t)gi] = 0.0f;
                }
            }
        }
        return;
    }

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    const int i_bytes = I >> 3;
    float sc_base = tau / sqrtf((float)I);

    #pragma unroll 1
    for (int i0 = (int)blockIdx.y * 32; i0 < I; i0 += (int)gridDim.y * 32) {
        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        #pragma unroll 1
        for (int o0 = 0; o0 < O; o0 += 64) {
            /* Load sm.a.f_stage[32][64] = dy_scaled[m0..m0+31, o0..o0+63] */
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                int gm = m0 + r;
                int go = o0 + c;
                float v = 0.0f;
                if (gm < n_lim && go < O && !d_row_zero[gm]) {
                    v = scar_dev_sanitize(d_dy[(size_t)gm * (size_t)O + (size_t)go]);
                    int e_dy = d_row_exp[gm];
                    if (e_dy != 0) {
                        int neg_e = -e_dy;
                        int e1 = neg_e / 2;
                        v = (v * scar_pow2_exact_f32(e1)) * scar_pow2_exact_f32(neg_e - e1);
                    }
                }
                sm.a.f_stage[r][c] = v;
            }
            /* Decode 64 x 4 = 256 E8 codewords transposed into 0.0-ULP exact __half sm.b.h.hi[32][72] */
            #pragma unroll
            for (int cw_i = tid; cw_i < 256; cw_i += 128) {
                int r_o = cw_i >> 2; /* 0..63 */
                int c_b = cw_i & 3;  /* 0..3 (4 E8 bytes = 32 cols of I) */
                int go = o0 + r_o;
                int k_byte = (i0 >> 3) + c_b;
                int col_base = c_b << 3;
                if (go < O && (i0 + col_base) < I) {
                    uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)k_byte];
                    if (vernier_bits == 0u || !d_vor) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sm.b.h.hi[col_base + j][r_o] = __half_as_ushort(__float2half_rn(c_lut_e8[code][j]));
                        }
                    } else if (vernier_bits == 4u) {
                        const uint8_t* vor_row = (const uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1) + (size_t)((i0 + col_base) >> 1);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint8_t vb = vor_row[j];
                            sm.b.h.hi[col_base + 2 * j + 0][r_o] = __half_as_ushort(__float2half_rn(c_lut_e8[code][2 * j + 0] + (float)scar_unpack_s4_nibble(vb, 0) * SCAR_VORONOI_DELTA_4BIT));
                            sm.b.h.hi[col_base + 2 * j + 1][r_o] = __half_as_ushort(__float2half_rn(c_lut_e8[code][2 * j + 1] + (float)scar_unpack_s4_nibble(vb, 1) * SCAR_VORONOI_DELTA_4BIT));
                        }
                    } else {
                        const int8_t* vor_row = (const int8_t*)d_vor + (size_t)go * (size_t)I + (size_t)(i0 + col_base);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sm.b.h.hi[col_base + j][r_o] = __half_as_ushort(__float2half_rn(c_lut_e8[code][j] + (float)vor_row[j] * SCAR_VORONOI_DELTA_8BIT));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sm.b.h.hi[col_base + j][r_o] = 0u;
                    }
                }
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 1);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int gm = m0 + (idx >> 5);
            int gi = i0 + (idx & 31);
            if (gm < N && gi < I) {
                d_dx_rot_out[(size_t)gm * (size_t)I + (size_t)gi] =
                    (gm >= n_lim || d_row_zero[gm]) ? 0.0f : scar_dev_clamp_f64_to_f32(acc8[u] * (double)sc_base);
            }
        }
    }
}

/* Fused Inverse FWHT-64 + Low-Rank Ternary/Fast-Scar Pullback + 2^E Unscaling */
__global__ void scar_bwd_fwht_inv_epilogue_kernel(
    const float* __restrict__ d_dx_rot,         /* [N, I] */
    const int32_t* __restrict__ d_row_exp,      /* [N] */
    const uint8_t* __restrict__ d_row_zero,     /* [N] */
    const float* __restrict__ d_signs,          /* [I] */
    const uint8_t* __restrict__ d_a_tern_2bit,  /* [r_s, I/4] or NULL */
    const __half* __restrict__ d_ap_f16,        /* [r_fast, I] or NULL */
    const float* __restrict__ d_dyb_proj,       /* [N, r_s + r_fast] or NULL */
    const float* __restrict__ d_tau_gamma,
    float host_tau,
    float host_gamma,
    float* __restrict__ d_dx_out,               /* [N, I] */
    int N,
    int I,
    int r_s,
    int r_fast
) {
    size_t i_blks = (size_t)(I >> 6);
    size_t total_blks = (size_t)N * i_blks;

    int tid = (int)threadIdx.x; /* 0..63 */
    __shared__ float smem64[64];
    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);
    int r_tot = r_s + r_fast;
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;

    for (size_t blk = (size_t)blockIdx.x; blk < total_blks; blk += (size_t)gridDim.x) {
        size_t n = blk / i_blks;
        size_t b64 = blk - n * i_blks;
        size_t gi = (b64 << 6) + (size_t)tid;

        if (d_row_zero[n]) {
            d_dx_out[n * (size_t)I + gi] = 0.0f;
            continue;
        }

        float sgn = d_signs ? d_signs[gi] : scar_rademacher_sign(0ULL, (int)(gi & 63ULL));

        /* Accumulate rotated low-rank pullbacks into dx_rot BEFORE inverse FWHT-64! */
        double dx_rot_tot = (double)scar_dev_sanitize(d_dx_rot[n * (size_t)I + gi]);
        if (r_s > 0 && d_a_tern_2bit && d_dyb_proj && gam != 0.0f) {
            const float* dyb_row = d_dyb_proj + n * (size_t)r_tot;
            int i_q = I >> 2;
            double t_sum = 0.0;
            for (int r = 0; r < r_s; ++r) {
                const uint8_t* a_row = d_a_tern_2bit + (size_t)r * (size_t)i_q;
                t_sum += (double)scar_dev_sanitize(dyb_row[r]) * (double)scar_unpack_ternary_elem(a_row, gi);
            }
            dx_rot_tot += t_sum * (double)sc_tern;
        }
        if (r_fast > 0 && d_ap_f16 && d_dyb_proj && tau != 0.0f) {
            const float* dybp_row = d_dyb_proj + n * (size_t)r_tot + (size_t)r_s;
            double f_sum = 0.0;
            for (int rf = 0; rf < r_fast; ++rf) {
                f_sum += (double)scar_dev_sanitize(dybp_row[rf]) * (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + gi]));
            }
            dx_rot_tot += f_sum * (double)tau;
        }

        float dx_rot_clamped = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(dx_rot_tot), -1.0e36f, 1.0e36f);
        float dx_s = scar_dev_fwht64_2stage_smem(dx_rot_clamped, sgn, tid, smem64, 1);
        int e_dy = d_row_exp[n];
        d_dx_out[n * (size_t)I + gi] = (e_dy != 0) ? scar_dev_scale_2step(dx_s, e_dy) : scar_dev_sanitize(dx_s);
    }
}

int cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
    const float* d_dy,
    const uint8_t* d_codes_u8,
    const void* d_vor,
    uint32_t vernier_bits,
    const uint8_t* d_a_tern_2bit,
    const uint8_t* d_b_tern_2bit,
    const __half* d_bp_f16,
    const __half* d_ap_f16,
    const float* d_signs_in,
    const float* d_tau_gamma,
    float host_tau_base,
    float host_gamma_scar,
    float* d_dx_out,
    float* d_dx_rot_scratch,
    float* d_dyb_scratch,
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream,
    const uint32_t* d_N_active
) {
    if (N <= 0 || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    int r_tot  = eff_rs + eff_rf;

    size_t rot_bytes = SCAR_ALIGN64((size_t)N * (size_t)I * sizeof(float));
    size_t dyb_bytes = SCAR_ALIGN64((size_t)N * (size_t)(r_tot + 2) * sizeof(float));
    uint8_t* tmp_alloc = nullptr;
    size_t tmp_need = (d_dx_rot_scratch ? 0ULL : rot_bytes) + (d_dyb_scratch ? 0ULL : dyb_bytes);
    if (tmp_need > 0ULL) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_alloc, tmp_need, stream));
    }

    size_t tmp_off = 0ULL;
    float* dx_rot_buf = d_dx_rot_scratch;
    if (!dx_rot_buf) {
        dx_rot_buf = (float*)(void*)(tmp_alloc + tmp_off);
        tmp_off += rot_bytes;
    }
    float* dyb_buf = d_dyb_scratch;
    if (!dyb_buf) {
        dyb_buf = (float*)(void*)(tmp_alloc + tmp_off);
    }

    float* d_dyb_proj = dyb_buf;
    int32_t* d_row_exp = (int32_t*)(dyb_buf + (size_t)N * (size_t)r_tot);
    uint8_t* d_row_zero = (uint8_t*)(d_row_exp + N);

    scar_dy_2e_prep_bwd_kernel<<<N, 128, 0, stream>>>(d_dy, d_row_exp, d_row_zero, N, O, d_N_active);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    if (r_tot > 0) {
        unsigned gy_lr = ((unsigned)r_tot > 65535u) ? 65535u : (unsigned)r_tot;
        dim3 grid_lr((unsigned)N, gy_lr, 1u);
        scar_lowrank_proj_bwd_kernel<<<grid_lr, 128, 0, stream>>>(
            d_dy, d_row_exp, d_row_zero,
            eff_rs > 0 ? d_b_tern_2bit : nullptr,
            eff_rf > 0 ? d_bp_f16 : nullptr,
            d_dyb_proj, N, O, eff_rs, eff_rf
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    unsigned n_tiles_bwd = (unsigned)(((uint64_t)(unsigned)N + 31ULL) / 32ULL);
    unsigned i_tiles = (unsigned)(((uint64_t)(unsigned)I + 31ULL) / 32ULL);
    unsigned gy_bwd = (i_tiles > 65535u) ? 65535u : i_tiles;
    dim3 grid_bwd(n_tiles_bwd, gy_bwd, 1u);
    scar_e8_vernier_bwd_dxrot_kernel<<<grid_bwd, 128, 0, stream>>>(
        d_dy, d_row_exp, d_row_zero, d_codes_u8, d_vor, vernier_bits,
        d_tau_gamma, host_tau_base, dx_rot_buf, N, O, I, d_N_active
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    size_t total_blks64 = (size_t)N * (size_t)(I >> 6);
    uint32_t gx_epi = (total_blks64 > 2147483647ULL) ? 2147483647u : (uint32_t)total_blks64;
    scar_bwd_fwht_inv_epilogue_kernel<<<gx_epi, 64, 0, stream>>>(
        dx_rot_buf, d_row_exp, d_row_zero, d_signs_in,
        eff_rs > 0 ? d_a_tern_2bit : nullptr,
        eff_rf > 0 ? d_ap_f16 : nullptr,
        r_tot > 0 ? d_dyb_proj : nullptr,
        d_tau_gamma, host_tau_base, host_gamma_scar,
        d_dx_out, N, I, eff_rs, eff_rf
    );
    err = cudaGetLastError();
    if (tmp_alloc) {
        scar_cuda_free_async(tmp_alloc, stream);
    }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

/* ============================================================================
 * 4. Single-Launch 16 KiB SMEM Block-64 Cholesky SPD Inverse (Fixes A-03!)
 *    Computes scale_num * (cov_blocks[b] + eff_ridge * I_64)^{-1} in 1 launch!
 * ============================================================================ */

__global__ void scar_block64_cholesky_inv_k64_kernel(
    const float* __restrict__ d_cov,
    float* __restrict__ d_inv,
    int n_blk,
    float ridge_min,
    float scale_num
) {
    int b = (int)blockIdx.x;
    if (b >= n_blk) return;
    int tid = (int)threadIdx.x; /* 256 threads */

    /* Exactly 16,640 B (~16.25 KiB) bank-conflict-free shared memory! */
    __shared__ float s_m[64][65];
    __shared__ float s_red[8];

    const float* src = d_cov + (size_t)b * 4096ULL;
    float* dst       = d_inv + (size_t)b * 4096ULL;

    /* Symmetrize without +-FLT_MAX sum overflow, sanitize, and find block amax for 2^E scaling */
    float ridge_c = fmaxf(scar_dev_sanitize(ridge_min), 0.0f);
    double scale_d = (double)scar_dev_sanitize(scale_num);

    float lmax = 0.0f;
    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        float a  = scar_dev_sanitize(src[r * 64 + c]);
        float at = scar_dev_sanitize(src[c * 64 + r]);
        float sym = 0.5f * a + 0.5f * at;
        s_m[r][c] = sym;
        float av = fabsf(sym);
        if (av > lmax) lmax = av;
    }
    float wmax = scar_warp_reduce_max(lmax);
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_red[warp] = wmax;
    __syncthreads();

    if (tid == 0) {
        float amax = 0.0f;
        for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_red[w]);
        float ref_max = fmaxf(amax, ridge_c);
        float s1 = 1.0f, s2 = 1.0f;
        if (ref_max > 0.0f) {
            float inv1 = 1.0f, inv2 = 1.0f;
            int e_exp = 0, is_z = 0;
            scar_pow2_scales_from_amax_2e(ref_max, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
            float amax_sc  = (amax * s1) * s2;
            float ridge_sc = (ridge_c * s1) * s2;
            float ref_sc   = fmaxf(amax_sc, ridge_sc);
            s_red[0] = fmaxf(amax_sc * 1e-5f, fmaxf(ridge_sc, 1e-6f * ref_sc));
        } else {
            s_red[0] = 1.0f;
        }
        s_red[2] = s1;
        s_red[3] = s2;
    }
    __syncthreads();
    float eff_ridge = s_red[0];
    float sc_s1     = s_red[2];
    float sc_s2     = s_red[3];
    if (sc_s1 != 1.0f || sc_s2 != 1.0f) {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            s_m[r][c] = (s_m[r][c] * sc_s1) * sc_s2;
        }
        __syncthreads();
    }

    if (tid < 64) {
        s_m[tid][tid] += eff_ridge;
    }
    __syncthreads();

    /* Step 1: In-place Cholesky factorization A = L L^T in lower triangle of s_m
     * (with Gill-Murray-Wright SPD safeguard if caller passes a non-PSD matrix!) */
    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        if (tid == 0) {
            float raw_diag = s_m[k][k];
            bool ok_spd = (raw_diag > 1e-8f);
            float diag = ok_spd ? raw_diag : 1e-6f;
            float l_kk = sqrtf(diag);
            s_m[k][k] = l_kk;
            s_red[1] = ok_spd ? (1.0f / l_kk) : 0.0f;
        }
        __syncthreads();
        float inv_lkk = s_red[1];
        if (tid > k && tid < 64) {
            s_m[tid][k] *= inv_lkk;
        }
        __syncthreads();

        /* Trailing submatrix rank-1 update for i >= j > k */
        for (int idx = tid; idx < 4096; idx += 256) {
            int i = idx >> 6;
            int j = idx & 63;
            if (j > k && i >= j) {
                s_m[i][j] -= s_m[i][k] * s_m[j][k];
            }
        }
        __syncthreads();
    }

    /* Zero strictly upper triangle so we can store L^{-1}^T or solve columns cleanly */
    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        if (r < c) s_m[r][c] = 0.0f;
    }
    __syncthreads();

    /* Invert L in parallel across all 64 columns j = tid (for tid < 64)! */
    if (tid < 64) {
        int j = tid;
        double diag_inv_j = 1.0 / (double)fmaxf(s_m[j][j], 1e-10f);
        for (int i = j + 1; i < 64; ++i) {
            double sum = (double)s_m[i][j] * diag_inv_j;
            for (int p = j + 1; p < i; ++p) {
                sum += (double)s_m[i][p] * (double)s_m[j][p]; /* s_m[j][p] holds (L^{-1})[p, j]! */
            }
            s_m[j][i] = scar_dev_clamp_f64_to_f32(-sum / (double)fmaxf(s_m[i][i], 1e-10f));
        }
    }
    __syncthreads();

    if (tid < 64) {
        s_m[tid][tid] = 1.0f / fmaxf(s_m[tid][tid], 1e-10f);
    }
    __syncthreads();

    double post_scale = (double)sc_s1 * (double)sc_s2 * scale_d;
    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        int p_start = (r > c) ? r : c;
        double acc_inv = 0.0;
        for (int p = p_start; p < 64; ++p) {
            float l_pr = s_m[r][p]; /* valid for both p == r and p > r! */
            float l_pc = s_m[c][p];
            acc_inv += (double)l_pr * (double)l_pc;
        }
        dst[r * 64 + c] = scar_dev_clamp_f64_to_f32(acc_inv * post_scale);
    }
}

int cuda_block64_cholesky_solve_k64(
    const float* d_cov_blocks,
    float* d_out_inv_blocks,
    int n_blk,
    float ridge_min,
    float scale_num,
    cudaStream_t stream
) {
    if (n_blk <= 0) return 0;
    scar_block64_cholesky_inv_k64_kernel<<<n_blk, 256, 0, stream>>>(
        d_cov_blocks, d_out_inv_blocks, n_blk, ridge_min, scale_num
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Block-64 V1 Nullspace Projector: P_null[b] = I_64 - sym(C_cum[b]) / max(tr(C_cum[b]), 1e-6f) */
__global__ void scar_block64_nullspace_from_cov_kernel(
    const float* __restrict__ d_cum_cov,
    float* __restrict__ d_null_out,
    int n_blk
) {
    int b = (int)blockIdx.x;
    if (b >= n_blk) return;
    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[8];

    const float* src = d_cum_cov + (size_t)b * 4096ULL;
    float* dst       = d_null_out + (size_t)b * 4096ULL;

    double tr_part = 0.0;
    if (tid < 64) {
        float diag = fmaxf(scar_dev_sanitize(src[tid * 64 + tid]), 0.0f);
        tr_part = (double)diag;
    }
    tr_part = scar_warp_reduce_sum_f64(tr_part);
    if (lane == 0) sd_red[warp] = tr_part;
    __syncthreads();
    double tr = sd_red[0] + sd_red[1];
    double inv_tr = (tr > 1e-300) ? (1.0 / tr) : 0.0;

    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        double sym = 0.5 * ((double)scar_dev_sanitize(src[r * 64 + c]) +
                            (double)scar_dev_sanitize(src[c * 64 + r]));
        double eye = (r == c) ? 1.0 : 0.0;
        double val = fmin(fmax(eye - sym * inv_tr, -1.0), 1.0);
        dst[idx] = (float)val;
    }
}

int cuda_block64_nullspace_projector_from_cov(
    const float* d_cum_cov_blocks,
    float* d_out_null_blocks,
    int n_blk,
    cudaStream_t stream
) {
    if (n_blk <= 0) return 0;
    scar_block64_nullspace_from_cov_kernel<<<n_blk, 256, 0, stream>>>(
        d_cum_cov_blocks, d_out_null_blocks, n_blk
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * 5. Riemannian Tangent-Space Muon (5-Step Quintic Newton-Schulz + Exp Retract)
 * ============================================================================ */

/* Clean general-shape GPU kernels for Riemannian Muon supporting arbitrary R and D */
__global__ void scar_muon_tangent_nesterov_kernel(
    float* __restrict__ d_poles,       /* [R, D] normalized in-place */
    const float* __restrict__ d_grad,  /* [R, D] */
    float* __restrict__ d_vel,         /* [R, D] */
    float* __restrict__ d_look_out,    /* [R, D] */
    float* __restrict__ d_frob_sq_tile,/* [num_tiles] */
    int R,
    int D,
    float mom
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_red[4];
    float mom_c = scar_dev_clamp_finite(mom, -1.0f, 1.0f);

    float* p_row = d_poles + (size_t)r * (size_t)D;
    const float* g_row = d_grad + (size_t)r * (size_t)D;
    float* v_row = d_vel + (size_t)r * (size_t)D;
    float* l_row = d_look_out + (size_t)r * (size_t)D;

    /* 1. 2^E-safe unit projection of p_row */
    float p_amax = 0.0f;
    float g_amax = 0.0f;
    for (int c = tid; c < D; c += 128) {
        p_amax = fmaxf(p_amax, fabsf(scar_dev_sanitize(p_row[c])));
        g_amax = fmaxf(g_amax, fabsf(scar_dev_sanitize(g_row[c])));
    }
    p_amax = scar_warp_reduce_max(p_amax);
    g_amax = scar_warp_reduce_max(g_amax);
    if (lane == 0) s_red[warp] = p_amax;
    __syncthreads();
    if (tid == 0) s_red[0] = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();
    p_amax = s_red[0];
    __syncthreads();

    if (lane == 0) s_red[warp] = g_amax;
    __syncthreads();
    if (tid == 0) s_red[0] = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();
    g_amax = s_red[0];

    float ps1, ps2, pinv1, pinv2;
    int pe, piz;
    scar_pow2_scales_from_amax_2e(p_amax, &ps1, &ps2, &pinv1, &pinv2, &pe, &piz);

    double p_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pv = piz ? 0.0f : ((scar_dev_sanitize(p_row[c]) * ps1) * ps2);
        p_sq += (double)pv * (double)pv;
    }
    p_sq = scar_warp_reduce_sum_f64(p_sq);
    __shared__ double sd_red[4];
    if (lane == 0) sd_red[warp] = p_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    float inv_pnrm = (sd_red[0] > 1e-16) ? (1.0f / (float)sqrt(sd_red[0])) : 0.0f;
    __syncthreads();

    float gs1, gs2, ginv1, ginv2;
    int ge, giz;
    scar_pow2_scales_from_amax_2e(g_amax, &gs1, &gs2, &ginv1, &ginv2, &ge, &giz);
    /* Only scale g down if huge (> 1e8) so normal small gradients preserve relative magnitude */
    bool scale_g = (!giz) && (g_amax > 1e8f);

    double dot_gp = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = piz ? ((c == 0) ? 1.0f : 0.0f) : (((scar_dev_sanitize(p_row[c]) * ps1) * ps2) * inv_pnrm);
        p_row[c] = pu;
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        dot_gp += (double)gv * (double)pu;
    }
    dot_gp = scar_warp_reduce_sum_f64(dot_gp);
    if (lane == 0) sd_red[warp] = dot_gp;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double d_dot_gp = sd_red[0];
    __syncthreads();

    /* Update v = mom_c * v + g_perp, project onto T_p S^{D-1}, form look = g_perp + mom_c * v */
    double dot_vp = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = p_row[c];
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        double g_perp = (double)gv - d_dot_gp * (double)pu;
        float v_in = scar_dev_clamp_finite(v_row[c], -65504.0f, 65504.0f);
        double vn_d = (double)mom_c * (double)v_in + g_perp;
        float vn = scar_dev_clamp_f64_to_f32(vn_d);
        v_row[c] = vn;
        dot_vp += (double)vn * (double)pu;
    }
    dot_vp = scar_warp_reduce_sum_f64(dot_vp);
    if (lane == 0) sd_red[warp] = dot_vp;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    double d_dot_vp = sd_red[0];
    __syncthreads();

    double look_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = p_row[c];
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        double g_perp = (double)gv - d_dot_gp * (double)pu;
        float v_cl = scar_dev_clamp_finite(
            scar_dev_clamp_f64_to_f32((double)v_row[c] - d_dot_vp * (double)pu),
            -65504.0f, 65504.0f
        );
        v_row[c] = v_cl;
        float lk = scar_dev_clamp_f64_to_f32(g_perp + (double)mom_c * (double)v_cl);
        l_row[c] = lk;
        look_sq += (double)lk * (double)lk;
    }
    look_sq = scar_warp_reduce_sum_f64(look_sq);
    if (lane == 0) sd_red[warp] = look_sq;
    __syncthreads();
    double row_sq_d = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    if (row_sq_d > 1e30) {
        double inv_rs = 1.0 / sqrt(row_sq_d);
        for (int c = tid; c < D; c += 128) {
            l_row[c] = (float)((double)l_row[c] * inv_rs);
        }
        row_sq_d = 1.0;
    }
    if (tid == 0) {
        float row_sq = (float)fmin(fmax(row_sq_d, 0.0), 0.01 * (double)FLT_MAX);
        atomicAdd(&d_frob_sq_tile[r >> 5], row_sq);
    }
}

/* Normalize each 32-row tile by Frobenius norm for Quintic Newton-Schulz */
__global__ void scar_ns_tile_fro_norm_kernel(
    float* __restrict__ d_x,
    const float* __restrict__ d_frob_sq_tile,
    int R,
    int D
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    float fsq = d_frob_sq_tile[r >> 5];
    float inv_f = (fsq > 1e-14f) ? rsqrtf(fsq) : 0.0f;
    float* row = d_x + (size_t)r * (size_t)D;
    for (int c = (int)threadIdx.x; c < D; c += 128) {
        row[c] *= inv_f;
    }
}

/* One Quintic Newton-Schulz step on 32-row tiles:
 *   XX^T [32, 32] -> B = b * XX^T + c * (XX^T)^2 -> X_next = a * X + B @ X
 *   with (a, b, c) = (3.4445f, -4.7750f, 2.0315f) */
__global__ void scar_ns_tile32_gram_bmat_kernel(
    const float* __restrict__ d_x,
    float* __restrict__ d_bmat, /* [num_tiles, 32, 32] */
    int R,
    int D
) {
    int tile = (int)blockIdx.x;
    int r0 = tile * 32;
    int r_cnt = (r0 + 32 <= R) ? 32 : (R - r0);
    if (r_cnt <= 0) return;

    int tid = (int)threadIdx.x; /* 256 threads */
    __shared__ float s_g[32][33];
    __shared__ float s_x[32][65];

    /* Compute 32x32 Gram G = X_tile @ X_tile^T via 64-col SMEM staging (16x less global reads, 0.0-ULP exact!) */
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c0 = 0; c0 < D; c0 += 64) {
        int c_cnt = (c0 + 64 <= D) ? 64 : (D - c0);
        for (int idx = tid; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int k = idx & 63;
            s_x[r][k] = (r < r_cnt && k < c_cnt)
                ? d_x[(size_t)(r0 + r) * (size_t)D + (size_t)(c0 + k)]
                : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 256;
            int i = idx >> 5;
            int j = idx & 31;
            if (i < r_cnt && j < r_cnt && i <= j) {
                float sum = g_acc[u];
                for (int k = 0; k < c_cnt; ++k) {
                    sum += s_x[i][k] * s_x[j][k];
                }
                g_acc[u] = sum;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 256;
        int i = idx >> 5;
        int j = idx & 31;
        s_g[i][j] = g_acc[u];
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        if (i > j && i < r_cnt && j < r_cnt) s_g[i][j] = s_g[j][i];
    }
    __syncthreads();

    /* B = -4.7750 * G + 2.0315 * (G @ G) */
    float* dst_b = d_bmat + (size_t)tile * 1024ULL;
    for (int idx = tid; idx < 1024; idx += 256) {
        int i = idx >> 5;
        int j = idx & 31;
        float g2 = 0.0f;
        if (i < r_cnt && j < r_cnt) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                g2 += s_g[i][k] * s_g[k][j];
            }
            dst_b[i * 32 + j] = -4.7750f * s_g[i][j] + 2.0315f * g2;
        } else {
            dst_b[i * 32 + j] = 0.0f;
        }
    }
}

__global__ void scar_ns_tile32_apply_kernel(
    const float* __restrict__ d_x_in,
    const float* __restrict__ d_bmat,
    float* __restrict__ d_x_out,
    int R,
    int D
) {
    int tile = (int)blockIdx.x;
    int r0 = tile * 32;
    int r_cnt = (r0 + 32 <= R) ? 32 : (R - r0);
    if (r_cnt <= 0 || D <= 0) return;

    int tid = (int)threadIdx.x;
    __shared__ float s_b[32][33];
    __shared__ float s_x[32][65];

    const float* src_b = d_bmat + (size_t)tile * 1024ULL;
    for (int idx = tid; idx < 1024; idx += 256) {
        s_b[idx >> 5][idx & 31] = src_b[idx];
    }
    __syncthreads();

    for (size_t c0 = (size_t)blockIdx.y * 64ULL; c0 < (size_t)D; c0 += (size_t)gridDim.y * 64ULL) {
        for (int idx = tid; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            s_x[r][c] = (r < r_cnt && (c0 + (size_t)c) < (size_t)D)
                ? d_x_in[(size_t)(r0 + r) * (size_t)D + (c0 + (size_t)c)]
                : 0.0f;
        }
        __syncthreads();

        for (int idx = tid; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            if (r < r_cnt && (c0 + (size_t)c) < (size_t)D) {
                float bx = 0.0f;
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    bx += s_b[r][k] * s_x[k][c];
                }
                d_x_out[(size_t)(r0 + r) * (size_t)D + (c0 + (size_t)c)] = 3.4445f * s_x[r][c] + bx;
            }
        }
        __syncthreads();
    }
}

/* Geodesic Exponential Map Retraction on S^{D-1}: Exp_p(-lr * u_tan) */
__global__ void scar_muon_geodesic_retract_kernel(
    float* __restrict__ d_poles,            /* [R, D] */
    const float* __restrict__ d_u_orth,     /* [R, D] */
    const float* __restrict__ d_null_mats,  /* [D/64, 64, 64] or NULL */
    int R,
    int D,
    float lr,
    const uint32_t* __restrict__ d_active_rows = nullptr,
    int allow_subunit = 0
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ double sd_psq[4];
    __shared__ float s_blk[64];

    float* p_row = d_poles + (size_t)r * (size_t)D;
    const float* u_row = d_u_orth + (size_t)r * (size_t)D;

    /* Tangent projection <u, p> = 0 (smoothly radial inside B^D when allow_subunit && ||p|| < 0.5) */
    double dot1 = 0.0;
    double p_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        double pv = (double)scar_dev_sanitize(p_row[c]);
        dot1 += (double)scar_dev_sanitize(u_row[c]) * pv;
        p_sq += pv * pv;
    }
    dot1 = scar_warp_reduce_sum_f64(dot1);
    p_sq = scar_warp_reduce_sum_f64(p_sq);
    if (lane == 0) {
        sd_red[warp] = dot1;
        sd_psq[warp] = p_sq;
    }
    __syncthreads();
    if (tid == 0) {
        sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        sd_psq[0] = sd_psq[0] + sd_psq[1] + sd_psq[2] + sd_psq[3];
    }
    __syncthreads();
    float f_dot1 = (float)sd_red[0];
    bool is_subunit = (allow_subunit != 0) && (sd_psq[0] < 0.25);
    __syncthreads();

    double nrm_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float ut = scar_dev_sanitize(u_row[c]) - f_dot1 * p_row[c];
        nrm_sq += (double)ut * (double)ut;
    }
    nrm_sq = scar_warp_reduce_sum_f64(nrm_sq);
    if (lane == 0) sd_red[warp] = nrm_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    float u_nrm = (float)sqrt(sd_red[0]);
    __syncthreads();
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (u_nrm <= 1e-8f || !(lr_c > 0.0f)) return;
    float inv_unrm = 1.0f / u_nrm;

    /* Optional V1 Block-64 Nullspace Projection if d_null_mats != NULL */
    if (d_null_mats && (D & 63) == 0) {
        /* Apply blockwise 64x64 null_mats and retract */
        int n_blk = D >> 6;
        /* Store projected step temporarily in p_row? No, compute norm in 2 passes over 64-blocks! */
        double dot_v1_p = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            if (tid < 64) {
                int c = (b << 6) + tid;
                s_blk[tid] = (scar_dev_sanitize(u_row[c]) - f_dot1 * p_row[c]) * inv_unrm;
            }
            __syncthreads();
            if (tid < 64) {
                const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
                float s = 0.0f;
                for (int k = 0; k < 64; ++k) s += nm[k] * s_blk[k];
                dot_v1_p += (double)s * (double)p_row[(b << 6) + tid];
            }
            __syncthreads();
        }
        dot_v1_p = scar_warp_reduce_sum_f64(dot_v1_p);
        if (lane == 0) sd_red[warp] = dot_v1_p;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1]; /* only warps 0 & 1 had tid < 64 */
        __syncthreads();
        float f_dv1 = (float)sd_red[0];
        __syncthreads();

        double v1_sq = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            if (tid < 64) {
                int c = (b << 6) + tid;
                s_blk[tid] = (scar_dev_sanitize(u_row[c]) - f_dot1 * p_row[c]) * inv_unrm;
            }
            __syncthreads();
            if (tid < 64) {
                int c = (b << 6) + tid;
                const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
                float s = 0.0f;
                for (int k = 0; k < 64; ++k) s += nm[k] * s_blk[k];
                float st = s - f_dv1 * p_row[c];
                v1_sq += (double)st * (double)st;
            }
            __syncthreads();
        }
        v1_sq = scar_warp_reduce_sum_f64(v1_sq);
        if (lane == 0) sd_red[warp] = v1_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1];
        __syncthreads();
        float v1_nrm = (float)sqrt(sd_red[0]);
        __syncthreads();
        if (v1_nrm <= 1e-8f) return;

        float theta = lr_c * fminf(v1_nrm, 1.5f);
        float c_th = cosf(theta);
        float s_th = sinf(theta) / v1_nrm;

        double new_sq = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            if (tid < 64) {
                int c = (b << 6) + tid;
                s_blk[tid] = (scar_dev_sanitize(u_row[c]) - f_dot1 * p_row[c]) * inv_unrm;
            }
            __syncthreads();
            if (tid < 64) {
                int c = (b << 6) + tid;
                const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
                float s = 0.0f;
                for (int k = 0; k < 64; ++k) s += nm[k] * s_blk[k];
                float st = s - f_dv1 * p_row[c];
                float pn = (is_subunit ? p_row[c] : (c_th * p_row[c])) - s_th * st;
                p_row[c] = pn;
                new_sq += (double)pn * (double)pn;
            }
            __syncthreads();
        }
        new_sq = scar_warp_reduce_sum_f64(new_sq);
        if (lane == 0) sd_red[warp] = new_sq;
        __syncthreads();
        if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1];
        __syncthreads();
        if (!is_subunit || sd_red[0] > 1.0) {
            float inv_nn = 1.0f / fmaxf((float)sqrt(sd_red[0]), 1e-8f);
            for (int c = tid; c < D; c += 128) p_row[c] *= inv_nn;
        }
        return;
    }

    float theta = lr_c;
    float c_th = cosf(theta);
    float s_th = sinf(theta);
    double new_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float ut = (scar_dev_sanitize(u_row[c]) - f_dot1 * p_row[c]) * inv_unrm;
        float pn = (is_subunit ? p_row[c] : (c_th * p_row[c])) - s_th * ut;
        p_row[c] = pn;
        new_sq += (double)pn * (double)pn;
    }
    new_sq = scar_warp_reduce_sum_f64(new_sq);
    if (lane == 0) sd_red[warp] = new_sq;
    __syncthreads();
    if (tid == 0) sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    __syncthreads();
    if (!is_subunit || sd_red[0] > 1.0) {
        float inv_nn = 1.0f / fmaxf((float)sqrt(sd_red[0]), 1e-8f);
        for (int c = tid; c < D; c += 128) {
            p_row[c] *= inv_nn;
        }
    }
}

int cuda_riemannian_muon_2d_step(
    float* d_poles,
    const float* d_grad,
    float* d_vel,
    const float* d_null_mats,
    int R,
    int D,
    float lr,
    float momentum,
    int ns_steps,
    cudaStream_t stream,
    float* d_work_scratch,
    size_t work_scratch_floats
) {
    if (R <= 0 || D <= 0 || !(lr > 0.0f)) return 0;
    if ((size_t)(unsigned)R > (SIZE_MAX / sizeof(float)) / (size_t)(unsigned)D / 4ULL) return -2;

    size_t rd_floats = (size_t)(unsigned)R * (size_t)(unsigned)D;
    size_t n_tiles   = ((size_t)(unsigned)R + 31ULL) / 32ULL;
    if (n_tiles > (size_t)INT32_MAX) return -2;
    size_t req_floats = 2ULL * rd_floats + n_tiles * 1024ULL + n_tiles + 16ULL;

    float* tmp_alloc = nullptr;
    float* base = d_work_scratch;
    if (!base || work_scratch_floats < req_floats) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_alloc, req_floats * sizeof(float), stream));
        base = tmp_alloc;
    }

    float* d_buf0 = base;
    float* d_buf1 = d_buf0 + rd_floats;
    float* d_bmat = d_buf1 + rd_floats;
    float* d_frob = d_bmat + n_tiles * 1024ULL;

    cudaError_t err = cudaMemsetAsync(d_frob, 0, n_tiles * sizeof(float), stream);
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    scar_muon_tangent_nesterov_kernel<<<R, 128, 0, stream>>>(
        d_poles, d_grad, d_vel, d_buf0, d_frob, R, D, momentum
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    float* cur = d_buf0;
    float* alt = d_buf1;
    if (ns_steps > 0 && R >= 2 && D >= 4) {
        scar_ns_tile_fro_norm_kernel<<<R, 128, 0, stream>>>(cur, d_frob, R, D);
        unsigned d_tiles = (unsigned)(((uint64_t)(unsigned)D + 63ULL) / 64ULL);
        unsigned gy_apply = (d_tiles > 65535u) ? 65535u : d_tiles;
        dim3 grid_apply((unsigned)n_tiles, gy_apply, 1u);
        for (int it = 0; it < ns_steps; ++it) {
            scar_ns_tile32_gram_bmat_kernel<<<(unsigned)n_tiles, 256, 0, stream>>>(cur, d_bmat, R, D);
            scar_ns_tile32_apply_kernel<<<grid_apply, 256, 0, stream>>>(cur, d_bmat, alt, R, D);
            float* tmp = cur; cur = alt; alt = tmp;
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    scar_muon_geodesic_retract_kernel<<<R, 128, 0, stream>>>(
        d_poles, cur, d_null_mats, R, D, lr, nullptr
    );
    err = cudaGetLastError();
    if (tmp_alloc) {
        scar_cuda_free_async(tmp_alloc, stream);
    }
    if (err != cudaSuccess) return -((int)err);
    return 0;
}

/* ============================================================================
 * 6. Tiled UVV(4,0) / UVV(8,16) Step, Gear Shift & ATLS Zero-Drift Crystal Flush
 * ============================================================================ */

/* Block-64 input covariance accumulator: d_cov_ema[b] = (1 - alpha) * d_cov_ema[b] + alpha * (1/N_act) * X_b^T X_b */
__global__ void scar_uvv_batch_cov64_kernel(
    const float* __restrict__ d_x,              /* [N, I] */
    float* __restrict__ d_cov_ema,              /* [n_blk, 64, 64] */
    int N,
    int I,
    float ema_alpha,
    const uint32_t* __restrict__ d_active_rows
) {
    int b = (int)blockIdx.x;
    int n_blk = I >> 6;
    if (b >= n_blk) return;

    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0) return;

    int tid = (int)threadIdx.x; /* 256 threads (16x16, each computes 4x4 subtile of 64x64) */
    int tx = tid & 15;
    int ty = tid >> 4;
    __shared__ float s_x[32][65];

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    int col0 = b << 6;
    for (int t0 = 0; t0 < n_act; t0 += 32) {
        for (int idx = tid; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            int gn = t0 + r;
            float v = (gn < n_act) ? scar_dev_clamp_finite(d_x[(size_t)gn * (size_t)I + (size_t)(col0 + c)], -65504.0f, 65504.0f) : 0.0f;
            s_x[r][c] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float xi[4], xj[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                xi[u] = s_x[r][ty * 4 + u];
                xj[u] = s_x[r][tx * 4 + u];
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    acc[u][v] += xi[u] * xj[v];
                }
            }
        }
        __syncthreads();
    }

    float inv_n = 1.0f / (float)n_act;
    float* dst = d_cov_ema + (size_t)b * 4096ULL;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int r = ty * 4 + u;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int c = tx * 4 + v;
            float prev = scar_dev_sanitize(dst[r * 64 + c]);
            dst[r * 64 + c] = (1.0f - ema_alpha) * prev + ema_alpha * (acc[u][v] * inv_n);
        }
    }
}

/* M5.2 2-Slice FP16 Dekker-WMMA Tiled Gradient GEMM:
 *   d_tile_grad [c_rows, I] = grad_sc * dy[:n_act, r0:r0+c_rows]^T @ x[:n_act]
 *   Block: 128 threads (4 warps), Tile: 32 rows of c_rows x 32 cols of I x 64 tokens per step. */
__global__ void scar_uvv_tile_grad_gemm_kernel(
    const float* __restrict__ d_x,              /* [N, I] */
    const float* __restrict__ d_dy,             /* [N, O] */
    float* __restrict__ d_tile_grad,            /* [c_rows, I] */
    int N,
    int O,
    int I,
    int r0,
    int c_rows,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    int col0 = (int)blockIdx.x * 32;
    int row_sub = (int)blockIdx.y * 32;
    if (col0 >= I || row_sub >= c_rows) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int warp = tid >> 5;
    int lane = tid & 31;

    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int rr_z = row_sub + (idx >> 5);
            int ci = col0 + (idx & 31);
            if (rr_z < c_rows && ci < I) {
                d_tile_grad[(size_t)rr_z * (size_t)I + (size_t)ci] = 0.0f;
            }
        }
        return;
    }

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    int go_lane = r0 + row_sub + lane;
    int gi_lane = col0 + lane;

    #pragma unroll 1
    for (int t0 = 0; t0 < n_act; t0 += 64) {
        #pragma unroll
        for (int k = warp; k < 64; k += 4) {
            int gn = t0 + k;
            sm.a.f_stage[lane][k] = (gn < n_act && (row_sub + lane) < c_rows && go_lane < O)
                                        ? scar_dev_clamp_finite(d_dy[(size_t)gn * (size_t)O + (size_t)go_lane], -1e15f, 1e15f)
                                        : 0.0f;
            sm.b.f_stage[lane][k] = (gn < n_act && gi_lane < I)
                                        ? scar_dev_clamp_finite(d_x[(size_t)gn * (size_t)I + (size_t)gi_lane], -1e15f, 1e15f)
                                        : 0.0f;
        }
        scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
    }

    double grad_sc = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rr = row_sub + (idx >> 5);
        int ci = col0 + (idx & 31);
        if (rr < c_rows && ci < I) {
            d_tile_grad[(size_t)rr * (size_t)I + (size_t)ci] = scar_dev_clamp_f64_to_f32(acc8[u] * grad_sc);
        }
    }
}

/* Reconstruct unit-norm w_u [c_rows, I] on-the-fly for tile [r0 .. r0+c_rows) */
__global__ void scar_uvv_reconstruct_tile_w_kernel(
    const uint8_t* __restrict__ d_codes_u8,
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const uint8_t* __restrict__ d_a_tern_2bit,
    const uint8_t* __restrict__ d_b_tern_2bit,
    const __half* __restrict__ d_bp_f16,
    const __half* __restrict__ d_ap_f16,
    const float* __restrict__ d_signs,
    const float* __restrict__ d_tau_gamma,
    float* __restrict__ d_tile_w_out, /* [c_rows, I] */
    int O,
    int I,
    int r_s,
    int r_fast,
    int r0,
    int c_rows,
    int unit_norm
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float smem64[64];
    __shared__ double sd_red[2];

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : 1.0f;
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.0f;
    float tau_safe = (fabsf(tau) > 1e-12f) ? tau : 1.0f;
    double sc_tern_rot_d = (r_s > 0 && fabsf(gam) > 0.0f && fabsf(tau) > 1e-12f)
                               ? (((double)gam / sqrt((double)r_s)) / (double)tau_safe)
                               : 0.0;
    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    float* dst_row = d_tile_w_out + (size_t)rr * (size_t)I;

    double sum_sq = 0.0;
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        double w_rot_d = (double)c_lut_e8[code][col & 7] +
                         (double)scar_dev_decode_vernier_elem(d_vor, vernier_bits, (size_t)go, col, I);

        if (r_fast > 0 && d_bp_f16 && d_ap_f16) {
            const __half* bp_r = d_bp_f16 + (size_t)go * (size_t)r_fast;
            double f_add = 0.0;
            for (int rf = 0; rf < r_fast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_r[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
            w_rot_d += f_add * (double)sqrt_i;
        }
        if (sc_tern_rot_d != 0.0 && d_a_tern_2bit && d_b_tern_2bit) {
            const uint8_t* b_r = d_b_tern_2bit + (size_t)go * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
            int i_q = I >> 2;
            double t_add = 0.0;
            for (int r = 0; r < r_s; ++r) {
                float bv = scar_unpack_ternary_elem(b_r, (size_t)r);
                float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col);
                t_add += (double)(bv * av);
            }
            if (t_add != 0.0) {
                w_rot_d += t_add * sc_tern_rot_d;
            }
        }
        float w_scaled = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(w_rot_d * (double)inv_sqrt_i), -1.0e36f, 1.0e36f);
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_std = scar_dev_fwht64_2stage_smem(w_scaled, sgn, tid, smem64, 1);
        dst_row[col] = w_std;
        sum_sq += (double)w_std * (double)w_std;
    }

    if (unit_norm) {
        sum_sq = scar_warp_reduce_sum_f64(sum_sq);
        int warp = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) sd_red[warp] = sum_sq;
        __syncthreads();
        double tot = sd_red[0] + sd_red[1];
        double nrm = (tot > 1e-300) ? sqrt(tot) : 0.0;
        /* Avoid 50x inflation of sub-unit waking 0x00-promoted rows while normalizing active rows */
        double inv_n = (nrm > 0.0) ? (1.0 / fmax(nrm, 0.5)) : 0.0;
        for (int col = tid; col < I; col += 64) {
            dst_row[col] = (float)((double)dst_row[col] * inv_n);
        }
    }
}

/* Precondition tile_grad by prec_mats, accumulate g_tau, update INT4/INT8 Block-64 Nesterov momentum, write d_tile_look */
__global__ void scar_uvv_whiten_and_mom_kernel(
    const float* __restrict__ d_tile_grad,   /* [c_rows, I] */
    const float* __restrict__ d_tile_w,      /* [c_rows, I] unit rows */
    const float* __restrict__ d_prec_mats,   /* [I/64, 64, 64] */
    void* __restrict__ d_mom_q,              /* [O, I/2] or [O, I] */
    __half* __restrict__ d_mom_sc_f16,       /* [O, I/64] */
    __half* __restrict__ d_row_act_ema_f16,  /* [O] */
    float* __restrict__ d_tile_look_out,     /* [c_rows, I] */
    float* __restrict__ d_frob_sq_tile,      /* [(c_rows+31)/32] */
    float* __restrict__ d_g_tau_accum,       /* [1] device scalar */
    uint32_t vernier_bits,
    int O,
    int I,
    int r0,
    int c_rows,
    const uint32_t* __restrict__ d_active_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_g64[64];
    __shared__ double sd_red[2];

    const float* g_row = d_tile_grad + (size_t)rr * (size_t)I;
    const float* w_row = d_tile_w + (size_t)rr * (size_t)I;
    float* l_row = d_tile_look_out + (size_t)rr * (size_t)I;
    int n_blk = I >> 6;

    /* Pre-scan g_row amax for 2^E scaling when > 1e8f so look_sq never overflows float in d_frob_sq_tile! */
    float g_amax_loc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        g_amax_loc = fmaxf(g_amax_loc, fabsf(scar_dev_sanitize(g_row[col])));
    }
    g_amax_loc = scar_warp_reduce_max(g_amax_loc);
    if (lane == 0) sd_red[warp] = (double)g_amax_loc;
    __syncthreads();
    float g_amax = (float)fmax(sd_red[0], sd_red[1]);
    __syncthreads();
    float gs1 = 1.0f, gs2 = 1.0f, ginv1 = 1.0f, ginv2 = 1.0f;
    int ge = 0, giz = 0;
    scar_pow2_scales_from_amax_2e(g_amax, &gs1, &gs2, &ginv1, &ginv2, &ge, &giz);
    bool scale_g = (!giz) && (g_amax > 1e8f);

    /* Pass 1: accumulate exact forward <g_raw, w_u> for tau_base & apply prec_mats per 64-block */
    double dot_gw = 0.0;
    double g_sq_sum = 0.0;
    double g_tau_row = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float gr_raw = scar_dev_sanitize(g_row[col]);
        double w_c = (double)scar_dev_sanitize(w_row[col]);
        g_tau_row += (double)gr_raw * w_c;
        s_g64[tid] = scale_g ? ((gr_raw * gs1) * gs2) : gr_raw;
        __syncthreads();
        const float* pm = d_prec_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
        double gp_d = 0.0;
        for (int k = 0; k < 64; ++k) gp_d += (double)scar_dev_sanitize(pm[k]) * (double)s_g64[k];
        float gp = scar_dev_clamp_f64_to_f32(gp_d);
        l_row[col] = gp;
        dot_gw += (double)gp * w_c;
        g_sq_sum += (double)gp * (double)gp;
        __syncthreads();
    }

    g_tau_row = scar_warp_reduce_sum_f64(g_tau_row);
    if (lane == 0) sd_red[warp] = g_tau_row;
    __syncthreads();
    if (tid == 0 && d_g_tau_accum) {
        double gtau_cap = 0.02 * (double)FLT_MAX / (double)((O > 0) ? O : 1);
        double gtau_cl  = fmin(fmax(sd_red[0] + sd_red[1], -gtau_cap), gtau_cap);
        atomicAdd(d_g_tau_accum, scar_dev_sanitize((float)gtau_cl));
    }
    __syncthreads();

    dot_gw = scar_warp_reduce_sum_f64(dot_gw);
    if (lane == 0) sd_red[warp] = dot_gw;
    __syncthreads();
    double d_dot_gw = sd_red[0] + sd_red[1];
    __syncthreads();

    g_sq_sum = scar_warp_reduce_sum_f64(g_sq_sum);
    if (lane == 0) sd_red[warp] = g_sq_sum;
    __syncthreads();
    if (tid == 0 && d_row_act_ema_f16) {
        double raw_rms_sq = (sd_red[0] + sd_red[1]) / (double)((I > 0) ? I : 1);
        float r_rms = (float)fmin(sqrt(fmax(raw_rms_sq, 0.0)), 65504.0);
        float prev = scar_dev_sanitize(__half2float(d_row_act_ema_f16[go]));
        float next = fminf(fmaxf(0.85f * prev + 0.15f * r_rms, 0.0f), 65504.0f);
        d_row_act_ema_f16[go] = __float2half(next);
    }
    __syncthreads();

    /* Stage L8 Pure Crystal (vernier_bits == 0u): d_mom_q (Block-64 INT8, q_div=127) holds the
     * Zero-Shadow sub-Voronoi geodesic velocity accumulator updated in scar_l8_velocity_retract_kernel
     * and discharged via Voronoi residual feedback in scar_uvv_commit_vernier_crystal_kernel. */
    if (vernier_bits == 0u) {
        double look_sq0 = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            int col = (b << 6) + tid;
            float g_perp = scar_dev_clamp_f64_to_f32((double)l_row[col] - d_dot_gw * (double)scar_dev_sanitize(w_row[col]));
            l_row[col] = g_perp;
            look_sq0 += (double)g_perp * (double)g_perp;
        }
        look_sq0 = scar_warp_reduce_sum_f64(look_sq0);
        if (lane == 0) sd_red[warp] = look_sq0;
        __syncthreads();
        double row_sq0 = sd_red[0] + sd_red[1];
        __syncthreads();
        if (row_sq0 > 1e30) {
            double inv_r0 = 1.0 / sqrt(row_sq0);
            for (int b = 0; b < n_blk; ++b) {
                int col = (b << 6) + tid;
                l_row[col] = (float)((double)l_row[col] * inv_r0);
            }
            row_sq0 = 1.0;
        }
        if (tid == 0) {
            atomicAdd(&d_frob_sq_tile[rr >> 5], (float)fmin(fmax(row_sq0, 0.0), 0.01 * (double)FLT_MAX));
        }
        return;
    }

    /* Pass 2: unpack mom_q block-64, update m_next = 0.88 * m_cur + g_perp, project onto T_w, repack! */
    double dot_mw = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float sc = scar_dev_sanitize(__half2float(d_mom_sc_f16[(size_t)go * (size_t)n_blk + (size_t)b]));
        float m_cur = 0.0f;
        if (vernier_bits == 4u) {
            const uint8_t* mq = (const uint8_t*)d_mom_q + (size_t)go * (size_t)(I >> 1);
            m_cur = (float)scar_unpack_s4_nibble(mq[col >> 1], col & 1) * sc;
        } else {
            const int8_t* mq = (const int8_t*)d_mom_q + (size_t)go * (size_t)I;
            m_cur = (float)mq[col] * sc;
        }
        float g_perp = scar_dev_clamp_f64_to_f32((double)l_row[col] - d_dot_gw * (double)scar_dev_sanitize(w_row[col]));
        double m_next_d = 0.88 * (double)m_cur + (double)g_perp;
        l_row[col] = g_perp;
        dot_mw += m_next_d * (double)scar_dev_sanitize(w_row[col]);
    }
    dot_mw = scar_warp_reduce_sum_f64(dot_mw);
    if (lane == 0) sd_red[warp] = dot_mw;
    __syncthreads();
    double d_dot_mw = sd_red[0] + sd_red[1];
    __syncthreads();

    double look_sq = 0.0;
    __shared__ int8_t s_q64[64];
    __shared__ float s_amax[2];
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float sc_old = scar_dev_sanitize(__half2float(d_mom_sc_f16[(size_t)go * (size_t)n_blk + (size_t)b]));
        float m_cur = 0.0f;
        if (vernier_bits == 4u) {
            const uint8_t* mq = (const uint8_t*)d_mom_q + (size_t)go * (size_t)(I >> 1);
            m_cur = (float)scar_unpack_s4_nibble(mq[col >> 1], col & 1) * sc_old;
        } else {
            const int8_t* mq = (const int8_t*)d_mom_q + (size_t)go * (size_t)I;
            m_cur = (float)mq[col] * sc_old;
        }
        float g_perp = l_row[col];
        float m_tan = scar_dev_clamp_finite(
            scar_dev_clamp_f64_to_f32((0.88 * (double)m_cur + (double)g_perp) - d_dot_mw * (double)scar_dev_sanitize(w_row[col])),
            -65504.0f, 65504.0f
        );

        /* Block-64 max abs for INT4 / INT8 quantization */
        float av = fabsf(m_tan);
        float wav = scar_warp_reduce_max(av);
        if (lane == 0) s_amax[warp] = wav;
        __syncthreads();
        float blk_max = fmaxf(s_amax[0], s_amax[1]);
        __syncthreads();
        float q_div = (vernier_bits == 4u) ? 7.0f : 127.0f;
        float sc_new = (blk_max > 1e-12f) ? fminf(blk_max / q_div, 65504.0f) : 0.0f;
        if (tid == 0) {
            d_mom_sc_f16[(size_t)go * (size_t)n_blk + (size_t)b] = __float2half(sc_new);
        }
        int q_lo_m = (vernier_bits == 4u) ? -8 : -127;
        int q_hi_m = (vernier_bits == 4u) ?  7 :  127;
        int q_i = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_tan / sc_new, q_lo_m, q_hi_m) : 0;
        if (vernier_bits == 4u) {
            s_q64[tid] = (int8_t)q_i;
            __syncthreads();
            if (tid < 32) {
                uint8_t* mq = (uint8_t*)d_mom_q + (size_t)go * (size_t)(I >> 1) + (size_t)(b << 5);
                mq[tid] = scar_pack_s4_pair(s_q64[2 * tid], s_q64[2 * tid + 1]);
            }
            __syncthreads();
        } else {
            if (q_i < -127) q_i = -127;
            if (q_i > 127)  q_i = 127;
            int8_t* mq = (int8_t*)d_mom_q + (size_t)go * (size_t)I + (size_t)(b << 6);
            mq[tid] = (int8_t)q_i;
        }

        float lk = scar_dev_clamp_f64_to_f32((double)g_perp + 0.88 * (double)m_tan);
        l_row[col] = lk;
        look_sq += (double)lk * (double)lk;
    }

    look_sq = scar_warp_reduce_sum_f64(look_sq);
    if (lane == 0) sd_red[warp] = look_sq;
    __syncthreads();
    double row_sq = sd_red[0] + sd_red[1];
    __syncthreads();
    if (row_sq > 1e30) {
        double inv_r = 1.0 / sqrt(row_sq);
        for (int b = 0; b < n_blk; ++b) {
            int col = (b << 6) + tid;
            l_row[col] = (float)((double)l_row[col] * inv_r);
        }
        row_sq = 1.0;
    }
    if (tid == 0) {
        atomicAdd(&d_frob_sq_tile[rr >> 5], (float)fmin(fmax(row_sq, 0.0), 0.01 * (double)FLT_MAX));
    }
}

/* Stage L8 Zero-Shadow Sub-Voronoi Geodesic Velocity Accumulator + Exp Retraction (Block-64 INT8, 0 FP32 shadow!) */
__global__ void scar_l8_velocity_retract_kernel(
    float* __restrict__ d_w_inout,          /* [c_rows, I] unit w_old on entry -> unit w_new on exit */
    const float* __restrict__ d_ns_dir,     /* [c_rows, I] Newton-Schulz orthogonalized tangent dir */
    const float* __restrict__ d_null_mats,  /* [I/64, 64, 64] optional V1 nullspace projector or NULL */
    void* __restrict__ d_mom_q,             /* [O, I] int8_t Block-64 sub-Voronoi velocity */
    __half* __restrict__ d_mom_sc_f16,      /* [O, I/64] FP16 Block-64 velocity scales */
    int O,
    int I,
    int r0,
    int c_rows,
    float lr,
    const uint32_t* __restrict__ d_active_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (rr >= c_rows || go >= O || !(lr_c > 0.0f)) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_blk[64];
    __shared__ float s_amax[2];
    __shared__ double sd_red[2];

    float* w_row = d_w_inout + (size_t)rr * (size_t)I;
    const float* u_row = d_ns_dir + (size_t)rr * (size_t)I;
    int has_mom = (d_mom_q != nullptr && d_mom_sc_f16 != nullptr) ? 1 : 0;
    int8_t* mq_row = has_mom ? ((int8_t*)d_mom_q + (size_t)go * (size_t)I) : nullptr;
    __half* sc_row = has_mom ? (d_mom_sc_f16 + (size_t)go * (size_t)(I >> 6)) : nullptr;
    int n_blk = I >> 6;

    /* 1. Project Newton-Schulz direction (with optional V1 nullspace) onto T_{w_old} S^{I-1} */
    double dot_uw = 0.0;
    double w0_sq = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_sanitize(u_row[col]);
        if (d_null_mats) {
            s_blk[tid] = up;
            __syncthreads();
            const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
            float acc = 0.0f;
            for (int k = 0; k < 64; ++k) acc += nm[k] * s_blk[k];
            up = scar_dev_sanitize(acc);
            __syncthreads();
        }
        float wc = scar_dev_sanitize(w_row[col]);
        dot_uw += (double)up * (double)wc;
        w0_sq  += (double)wc * (double)wc;
    }
    dot_uw = scar_warp_reduce_sum_f64(dot_uw);
    if (lane == 0) sd_red[warp] = dot_uw;
    __syncthreads();
    float f_dot_uw = (float)(sd_red[0] + sd_red[1]);
    __syncthreads();
    w0_sq = scar_warp_reduce_sum_f64(w0_sq);
    if (lane == 0) sd_red[warp] = w0_sq;
    __syncthreads();
    bool was_subunit = ((sd_red[0] + sd_red[1]) < 0.25);
    __syncthreads();

    double u_sq = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_sanitize(u_row[col]);
        if (d_null_mats) {
            s_blk[tid] = up;
            __syncthreads();
            const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
            float acc = 0.0f;
            for (int k = 0; k < 64; ++k) acc += nm[k] * s_blk[k];
            up = scar_dev_sanitize(acc);
            __syncthreads();
        }
        float ut = up - f_dot_uw * w_row[col];
        u_sq += (double)ut * (double)ut;
    }
    u_sq = scar_warp_reduce_sum_f64(u_sq);
    if (lane == 0) sd_red[warp] = u_sq;
    __syncthreads();
    float u_nrm = (float)sqrt(sd_red[0] + sd_red[1]);
    __syncthreads();
    float inv_unrm = (u_nrm > 1e-8f) ? (1.0f / u_nrm) : 0.0f;

    /* 2. Accumulate sub-Voronoi velocity vel_raw = 0.90 * vel_old - lr * u_unit and project onto T_{w_old} */
    double dot_vw = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_sanitize(u_row[col]);
        if (d_null_mats) {
            s_blk[tid] = up;
            __syncthreads();
            const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
            float acc = 0.0f;
            for (int k = 0; k < 64; ++k) acc += nm[k] * s_blk[k];
            up = scar_dev_sanitize(acc);
            __syncthreads();
        }
        float ut_unit = (up - f_dot_uw * w_row[col]) * inv_unrm;
        float vel_old = 0.0f;
        if (has_mom) {
            float sc_old = scar_dev_sanitize(__half2float(sc_row[b]));
            vel_old = (float)mq_row[col] * sc_old;
        }
        float v_raw = 0.90f * vel_old - lr_c * ut_unit;
        dot_vw += (double)v_raw * (double)w_row[col];
    }
    dot_vw = scar_warp_reduce_sum_f64(dot_vw);
    if (lane == 0) sd_red[warp] = dot_vw;
    __syncthreads();
    float f_dot_vw = (float)(sd_red[0] + sd_red[1]);
    __syncthreads();

    double vel_sq = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_sanitize(u_row[col]);
        if (d_null_mats) {
            s_blk[tid] = up;
            __syncthreads();
            const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
            float acc = 0.0f;
            for (int k = 0; k < 64; ++k) acc += nm[k] * s_blk[k];
            up = scar_dev_sanitize(acc);
            __syncthreads();
        }
        float ut_unit = (up - f_dot_uw * w_row[col]) * inv_unrm;
        float vel_old = 0.0f;
        if (has_mom) {
            float sc_old = scar_dev_sanitize(__half2float(sc_row[b]));
            vel_old = (float)mq_row[col] * sc_old;
        }
        float m_tan = (0.90f * vel_old - lr_c * ut_unit) - f_dot_vw * w_row[col];
        vel_sq += (double)m_tan * (double)m_tan;
    }
    vel_sq = scar_warp_reduce_sum_f64(vel_sq);
    if (lane == 0) sd_red[warp] = vel_sq;
    __syncthreads();
    float vel_nrm = (float)sqrt(sd_red[0] + sd_red[1]);
    __syncthreads();
    float vel_clip = (vel_nrm > 1.25f) ? (1.25f / vel_nrm) : 1.0f;
    float eff_vnrm = fminf(vel_nrm, 1.25f);
    float c_th = cosf(eff_vnrm);
    float s_th = (eff_vnrm > 1e-8f) ? (sinf(eff_vnrm) / eff_vnrm) : 1.0f;

    /* 3. Quantize m_tan into Block-64 INT8 d_mom_q (q_div = 127) and retract w_new = Exp_{w_old}(m_tan) */
    double wn_sq = 0.0;
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_sanitize(u_row[col]);
        if (d_null_mats) {
            s_blk[tid] = up;
            __syncthreads();
            const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
            float acc = 0.0f;
            for (int k = 0; k < 64; ++k) acc += nm[k] * s_blk[k];
            up = scar_dev_sanitize(acc);
            __syncthreads();
        }
        float ut_unit = (up - f_dot_uw * w_row[col]) * inv_unrm;
        float vel_old = 0.0f;
        if (has_mom) {
            float sc_old = scar_dev_sanitize(__half2float(sc_row[b]));
            vel_old = (float)mq_row[col] * sc_old;
        }
        float m_tan = scar_dev_clamp_finite(((0.90f * vel_old - lr_c * ut_unit) - f_dot_vw * w_row[col]) * vel_clip, -2.0f, 2.0f);

        if (has_mom) {
            float wav = scar_warp_reduce_max(fabsf(m_tan));
            if (lane == 0) s_amax[warp] = wav;
            __syncthreads();
            float blk_max = fmaxf(s_amax[0], s_amax[1]);
            float sc_new = (blk_max > 1e-12f) ? fminf(blk_max / 127.0f, 65504.0f) : 0.0f;
            if (tid == 0) {
                sc_row[b] = __float2half(sc_new);
            }
            int q_i = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_tan / sc_new, -127, 127) : 0;
            mq_row[col] = (int8_t)q_i;
        }

        float wn = scar_dev_sanitize(was_subunit ? (w_row[col] + s_th * m_tan) : (c_th * w_row[col] + s_th * m_tan));
        w_row[col] = wn;
        wn_sq += (double)wn * (double)wn;
        __syncthreads();
    }

    wn_sq = scar_warp_reduce_sum_f64(wn_sq);
    if (lane == 0) sd_red[warp] = wn_sq;
    __syncthreads();
    double wtot = sd_red[0] + sd_red[1];
    if (!was_subunit || wtot > 1.0) {
        double inv_w = (wtot > 1e-300) ? (1.0 / sqrt(wtot)) : 0.0;
        for (int col = tid; col < I; col += 64) {
            w_row[col] = (float)((double)w_row[col] * inv_w);
        }
    }
}

/* Commit retracted w_next vs old w_u:
 *   delta_std = w_next - w_old -> d_rot = fwht64(delta_std) * sqrt(I)
 *   + Noble-8 QMC dither -> Vernier update (4/8-bit) or Pure Crystal L8 Zero-Shadow Voronoi Residual (0-bit)! */
__global__ void scar_uvv_commit_vernier_crystal_kernel(
    const float* __restrict__ d_w_old,      /* [c_rows, I] */
    const float* __restrict__ d_w_new,      /* [c_rows, I] */
    uint8_t* __restrict__ d_codes_u8,       /* [O, I/8] */
    void* __restrict__ d_vor,               /* [O, I/2], [O, I], or NULL when vernier_bits == 0u */
    __half* __restrict__ d_bp_f16,          /* [O, r_fast] or NULL */
    const __half* __restrict__ d_ap_f16,    /* [r_fast, I] or NULL */
    const float* __restrict__ d_signs,
    uint32_t* __restrict__ d_flips_counter, /* [1] device counter */
    uint32_t vernier_bits,
    int O,
    int I,
    int r_fast,
    int r0,
    int c_rows,
    uint64_t step_count,
    float fast_lr_blend,
    const uint32_t* __restrict__ d_active_rows,
    void* __restrict__ d_mom_q = nullptr,
    __half* __restrict__ d_mom_sc_f16 = nullptr,
    float* __restrict__ d_res_rot_scratch = nullptr,
    float lr = 0.05f
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ float s_wrot[64];
    __shared__ int8_t s_qnew[64];
    __shared__ float s_amax[2];
    __shared__ int s_blk_jumped;
    __shared__ double sd_red[2];

    const float* w0_row = d_w_old + (size_t)rr * (size_t)I;
    const float* wn_row = d_w_new + (size_t)rr * (size_t)I;

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    float v_del = (vernier_bits == 4u) ? SCAR_VORONOI_DELTA_4BIT : SCAR_VORONOI_DELTA_8BIT;
    int q_lo = (vernier_bits == 4u) ? -8 : -128;
    /* Homothetic 16:1 dyadic envelope [-128, +112] == 16 * [-8, +7] == [-0.5000, +0.4375]
     * eliminates asymmetric [+0.4375, +0.4961] upper-boundary clipping on UVV-8 -> UVV-4 downshifts. */
    int q_hi = (vernier_bits == 4u) ?  7 :  112;

    /* Optional UVV(8,16) Fast Scar Projection in rotated space: ap_f16 [r_fast, I] lives in rotated space! */
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    float bp_delta[32]; /* register tile for 32-chunked r_fast (supports arbitrary r_fast!) */
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    float* res_rot_row = (eff_rf > 32 && d_res_rot_scratch != nullptr)
                             ? (d_res_rot_scratch + (size_t)rr * (size_t)I)
                             : nullptr;

    __shared__ float s_nbp[32];
    if (eff_rf > 0 && eff_rf <= 32) {
        for (int rf = 0; rf < eff_rf; ++rf) bp_delta[rf] = 0.0f;
        for (int b64 = 0; b64 < n_blk64; ++b64) {
            int col = (b64 << 6) + tid;
            float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
            float d_rot_u = scar_dev_fwht64_2stage_smem(wn_row[col] - w0_row[col], sgn, tid, smem64, 0);
            for (int rf = 0; rf < eff_rf; ++rf) {
                const __half* ap_r = d_ap_f16 + (size_t)rf * (size_t)I;
                double p = scar_warp_reduce_sum_f64((double)d_rot_u * (double)scar_dev_sanitize(__half2float(ap_r[col])));
                if (lane == 0) sd_red[warp] = p;
                __syncthreads();
                bp_delta[rf] += (float)(sd_red[0] + sd_red[1]) * fast_lr_blend;
                __syncthreads();
            }
        }
        /* Continuous 65% consolidation of old_bp into Gosset E8 + Vernier with 0-ULP FP16 residual conservation */
        for (int rf = 0; rf < eff_rf; ++rf) {
            float old_bp = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)rf]));
            float cand_bp = scar_dev_clamp_finite(0.35f * old_bp + bp_delta[rf], -64.0f, 64.0f);
            __half h_new = __float2half(cand_bp);
            float new_bp = scar_dev_sanitize(__half2float(h_new));
            bp_delta[rf] = new_bp - old_bp;
            if (tid == 0) s_nbp[rf] = new_bp;
        }
        __syncthreads();
        for (int rf = tid; rf < eff_rf; rf += 64) {
            d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)rf] = __float2half(s_nbp[rf]);
        }
        __syncthreads();
    } else if (eff_rf > 32) {
        if (res_rot_row != nullptr) {
            for (int b64 = 0; b64 < n_blk64; ++b64) {
                int col = (b64 << 6) + tid;
                float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
                res_rot_row[col] = scar_dev_fwht64_2stage_smem(wn_row[col] - w0_row[col], sgn, tid, smem64, 0) * sqrt_i;
            }
        }
        for (int rf0 = 0; rf0 < eff_rf; rf0 += 32) {
            int rf_cnt = (eff_rf - rf0 > 32) ? 32 : (eff_rf - rf0);
            for (int rf = 0; rf < rf_cnt; ++rf) bp_delta[rf] = 0.0f;
            for (int b64 = 0; b64 < n_blk64; ++b64) {
                int col = (b64 << 6) + tid;
                float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
                float d_rot_u = scar_dev_fwht64_2stage_smem(wn_row[col] - w0_row[col], sgn, tid, smem64, 0);
                for (int rf = 0; rf < rf_cnt; ++rf) {
                    const __half* ap_r = d_ap_f16 + (size_t)(rf0 + rf) * (size_t)I;
                    double p = scar_warp_reduce_sum_f64((double)d_rot_u * (double)scar_dev_sanitize(__half2float(ap_r[col])));
                    if (lane == 0) sd_red[warp] = p;
                    __syncthreads();
                    bp_delta[rf] += (float)(sd_red[0] + sd_red[1]) * fast_lr_blend;
                    __syncthreads();
                }
            }
            if (res_rot_row != nullptr) {
                for (int rf = 0; rf < rf_cnt; ++rf) {
                    float old_bp = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + rf)]));
                    float cand_bp = scar_dev_clamp_finite(0.35f * old_bp + bp_delta[rf], -64.0f, 64.0f);
                    __half h_new = __float2half(cand_bp);
                    float new_bp = scar_dev_sanitize(__half2float(h_new));
                    bp_delta[rf] = new_bp - old_bp;
                    if (tid == 0) s_nbp[rf] = new_bp;
                }
                __syncthreads();
                for (int rf = tid; rf < rf_cnt; rf += 64) {
                    d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + rf)] = __float2half(s_nbp[rf]);
                }
                __syncthreads();
            } else {
                if (tid == 0) {
                    for (int rf = 0; rf < rf_cnt; ++rf) {
                        float old_bp = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + rf)]));
                        d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + rf)] = __float2half(scar_dev_clamp_finite(old_bp + bp_delta[rf], -64.0f, 64.0f));
                    }
                }
                __syncthreads();
            }
            if (res_rot_row != nullptr) {
                for (int b64 = 0; b64 < n_blk64; ++b64) {
                    int col = (b64 << 6) + tid;
                    float dr = res_rot_row[col];
                    for (int rf = 0; rf < rf_cnt; ++rf) {
                        dr -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(d_ap_f16[(size_t)(rf0 + rf) * (size_t)I + (size_t)col]));
                    }
                    res_rot_row[col] = dr;
                }
                __syncthreads();
            }
        }
    }

    uint32_t row_flips = 0u;

    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float d_rot = 0.0f;
        if (eff_rf <= 32) {
            d_rot = scar_dev_fwht64_2stage_smem(wn_row[col] - w0_row[col], sgn, tid, smem64, 0) * sqrt_i;
            for (int rf = 0; rf < eff_rf; ++rf) {
                d_rot -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
        } else if (res_rot_row != nullptr) {
            d_rot = res_rot_row[col];
        } else {
            /* Standalone null-scratch fallback for r_fast > 32: 2-pass recompute per 32-chunk */
            d_rot = scar_dev_fwht64_2stage_smem(wn_row[col] - w0_row[col], sgn, tid, smem64, 0) * sqrt_i;
            #pragma unroll 1
            for (int rf0 = 0; rf0 < eff_rf; rf0 += 32) {
                int rf_cnt = (eff_rf - rf0 > 32) ? 32 : (eff_rf - rf0);
                for (int rf = 0; rf < rf_cnt; ++rf) bp_delta[rf] = 0.0f;
                #pragma unroll 1
                for (int bb = 0; bb < n_blk64; ++bb) {
                    int bcol = (bb << 6) + tid;
                    float bsgn = d_signs ? d_signs[bcol] : scar_rademacher_sign(0ULL, bcol & 63);
                    float d_rot_u = scar_dev_fwht64_2stage_smem(wn_row[bcol] - w0_row[bcol], bsgn, tid, smem64, 0);
                    #pragma unroll 1
                    for (int rf = 0; rf < rf_cnt; ++rf) {
                        const __half* ap_r = d_ap_f16 + (size_t)(rf0 + rf) * (size_t)I;
                        double p = scar_warp_reduce_sum_f64((double)d_rot_u * (double)scar_dev_sanitize(__half2float(ap_r[bcol])));
                        if (lane == 0) sd_red[warp] = p;
                        __syncthreads();
                        bp_delta[rf] += (float)(sd_red[0] + sd_red[1]) * fast_lr_blend;
                        __syncthreads();
                    }
                }
                for (int rf = 0; rf < rf_cnt; ++rf) {
                    d_rot -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(d_ap_f16[(size_t)(rf0 + rf) * (size_t)I + (size_t)col]));
                }
            }
        }

        uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float w_rot_base = c_lut_e8[old_c][col & 7];

        if (vernier_bits == 0u) {
            float dither_amp = fminf(0.25f, 8.0f * fmaxf(scar_dev_sanitize(lr), 0.0f));
            float w_base_target = w_rot_base + d_rot + dither_amp * scar_dev_noble8_kronecker_dither(step_count, go, col);
            s_wrot[tid] = w_base_target;
            if (tid == 0) s_blk_jumped = 0;
            __syncthreads();

            __shared__ uint8_t s_new_c0[8];
            int oct0 = tid >> 3;
            int sub0 = tid & 7;
            uint8_t best_code0 = scar_dev_encode_e8_lut_octad8_f64(&s_wrot[oct0 << 3], sub0);
            if (sub0 == 0) {
                int g_byte = (b64 << 3) + oct0;
                uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                s_new_c0[oct0] = best_code0;
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code0;
                if (best_code0 != prev_code) {
                    row_flips += 1u;
                    atomicExch(&s_blk_jumped, 1);
                }
            }
            __syncthreads();

            /* Zero-Shadow Voronoi Residual Feedback: m_rem = m_tan - FWHT64_inv((lut[new] - lut[old]) / sqrt(I)) */
            if (s_blk_jumped && d_mom_q && d_mom_sc_f16) {
                uint8_t new_c = s_new_c0[tid >> 3];
                float delta_rot = (new_c != old_c) ? ((c_lut_e8[new_c][col & 7] - w_rot_base) * inv_sqrt_i) : 0.0f;
                float delta_e8_std = scar_dev_fwht64_2stage_smem(delta_rot, sgn, tid, smem64, 1);

                __half* sc_ptr = d_mom_sc_f16 + (size_t)go * (size_t)n_blk64 + (size_t)b64;
                int8_t* mq = (int8_t*)d_mom_q + (size_t)go * (size_t)I + (size_t)(b64 << 6);
                float sc_old = scar_dev_sanitize(__half2float(sc_ptr[0]));
                float m_tan = (float)mq[tid] * sc_old;
                float m_rem = scar_dev_clamp_finite(m_tan - delta_e8_std, -2.0f, 2.0f);

                float wav = scar_warp_reduce_max(fabsf(m_rem));
                if (lane == 0) s_amax[warp] = wav;
                __syncthreads();
                float blk_max = fmaxf(s_amax[0], s_amax[1]);
                float sc_new = (blk_max > 1e-12f) ? fminf(blk_max / 127.0f, 65504.0f) : 0.0f;
                if (tid == 0) sc_ptr[0] = __float2half(sc_new);
                int q_i = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_rem / sc_new, -127, 127) : 0;
                mq[tid] = (int8_t)q_i;
            }
            __syncthreads();
            continue;
        }

        int q_old = 0;
        if (vernier_bits == 4u) {
            const uint8_t* v_u8 = (const uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1);
            q_old = (int)scar_unpack_s4_nibble(v_u8[col >> 1], col & 1);
        } else if (vernier_bits == 8u) {
            const int8_t* v_i8 = (const int8_t*)d_vor + (size_t)go * (size_t)I;
            q_old = (int)v_i8[col];
        }

        /* Noble-8 Kronecker QMC dither in (-0.5, +0.5) -> +0.5 gives unbiased stochastic rounding in (0, 1).
         * Evaluate E8 Voronoi transition on UNCLAMPED w_base_target so 0x00 vacuum & D8 cells never trap,
         * then clamp the re-centered Vernier residual around new_c to [q_lo, q_hi]! */
        float u01 = scar_dev_noble8_kronecker_dither(step_count, go, col) + 0.5f;
        int dq = scar_dev_quant_clamped_floor((d_rot / v_del) + u01, -512, 512);
        int q_unclamped = q_old + dq;

        float w_base_target = w_rot_base + (float)q_unclamped * v_del;
        s_wrot[tid] = w_base_target;
        __syncthreads();

        /* All 64 threads cooperatively encode the 8 E8 octads (8 lanes/octad, 0.0-ULP exact!) */
        __shared__ uint8_t s_new_c[8];
        int oct = tid >> 3;
        int sub = tid & 7;
        uint8_t best_code = scar_dev_encode_e8_lut_octad8_f64(&s_wrot[oct << 3], sub);
        if (sub == 0) {
            int g_byte = (b64 << 3) + oct;
            uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            s_new_c[oct] = best_code;
            d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code;
            if (best_code != prev_code) {
                row_flips += 1u;
            }
        }
        __syncthreads();

        uint8_t new_c = s_new_c[tid >> 3];
        int q_final = q_unclamped;
        if (new_c != old_c) {
            q_final = scar_dev_quant_clamped_rn((w_base_target - c_lut_e8[new_c][col & 7]) / v_del, q_lo, q_hi);
        } else {
            if (q_final < q_lo) q_final = q_lo;
            if (q_final > q_hi) q_final = q_hi;
        }
        s_qnew[tid] = (int8_t)q_final;
        __syncthreads();

        if (vernier_bits == 4u) {
            if (tid < 32) {
                uint8_t* v_u8 = (uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1) + (size_t)(b64 << 5);
                v_u8[tid] = scar_pack_s4_pair(s_qnew[2 * tid], s_qnew[2 * tid + 1]);
            }
        } else if (vernier_bits == 8u) {
            int8_t* v_i8 = (int8_t*)d_vor + (size_t)go * (size_t)I + (size_t)(b64 << 6);
            v_i8[tid] = s_qnew[tid];
        }
        __syncthreads();
    }

    /* Reduce row_flips across BOTH warps (octads 0..3 in warp 0, octads 4..7 in warp 1) and atomicAdd once per row */
    __shared__ uint32_t s_flips[2];
    for (int m = 16; m >= 1; m >>= 1) {
        row_flips += __shfl_xor_sync(SCAR_FULL_WARP_MASK, row_flips, m);
    }
    if (lane == 0) s_flips[warp] = row_flips;
    __syncthreads();
    if (tid == 0) {
        uint32_t tot_flips = s_flips[0] + s_flips[1];
        if (tot_flips > 0u && d_flips_counter) {
            atomicAdd(d_flips_counter, tot_flips);
        }
    }
}

/* Saddle-probe scalar update for tau_base & gamma_scar when |tau|, |gamma| < 0.05 */
__global__ void scar_uvv_update_tau_gamma_saddle_kernel(
    float* __restrict__ d_tau_gamma,    /* [2] {tau, gamma} */
    const float* __restrict__ d_g_tau,  /* [1] */
    const float* __restrict__ d_g_gam,  /* [1] or NULL */
    float lr,
    int update_gamma,
    const uint32_t* __restrict__ d_active_rows
) {
    if (threadIdx.x != 0) return;
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (!(lr_c > 0.0f)) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;
    float tau_old = scar_dev_sanitize(d_tau_gamma[0]);
    float g_tau = d_g_tau ? scar_dev_sanitize(d_g_tau[0]) : 0.0f;
    if (fabsf(tau_old) < 0.05f && fabsf(g_tau) > 1e-12f) {
        /* Escape flat saddle point near tau == 0 */
        g_tau = g_tau / (fabsf(g_tau) + 1e-4f);
    }
    float tau_new = scar_dev_clamp_finite(tau_old - 0.25f * lr_c * g_tau, -4.0f, 4.0f);
    if (fabsf(tau_new) < 1e-4f) tau_new = (tau_old >= 0.0f) ? 1e-4f : -1e-4f;
    d_tau_gamma[0] = tau_new;

    if (update_gamma && d_g_gam) {
        float gam_old = scar_dev_sanitize(d_tau_gamma[1]);
        float g_gam = scar_dev_sanitize(d_g_gam[0]);
        if (fabsf(gam_old) < 0.05f && fabsf(g_gam) > 1e-12f) {
            g_gam = g_gam / (fabsf(g_gam) + 1e-4f);
        }
        float gam_new = scar_dev_clamp_finite(gam_old - 0.25f * lr_c * g_gam, -2.5f, 2.5f);
        d_tau_gamma[1] = gam_new;
    }
}

/* ============================================================================
 * M5.3 Zero-Atomic Factored 2-Slice FP16 Dekker-WMMA Ternary Scar Pullback
 *   y_tern = (gamma / sqrt(I * r_s)) * (x_rot @ A_tern^T) @ B_tern^T
 *   Replaces 5.3B-21.5B contended L2 atomicAdds with exact factored WMMA projections:
 *     1. X_rot [n_act, I]     = FWHT64(clamp(X, +-1e15))              (once per op)
 *     2. XA    [n_act, rc]    = X_rot @ A_pre^T                       (b_is_exact_half=1)
 *     3. DYB   [n_act, rc]    = clamp(dY, +-1e15) @ B_pre             (b_is_exact_half=1)
 *     4. g_gam                = <XA, DYB> * norm_n / sqrt(I * r_s)    (<= 256 CTAs)
 *     5. ga    [rc, I]        = sc_tern * (DYB^T @ X_rot)             (0 atomics!)
 *     6. gb    [o_cnt, r_s]   = sc_tern * (clamp(dY)^T @ XA)          (0 atomics!)
 * ============================================================================ */

__global__ void scar_uvv_tern_prep_xrot_kernel(
    const float* __restrict__ d_x,              /* [N, I] */
    const float* __restrict__ d_signs,          /* [I] or NULL */
    float* __restrict__ d_x_rot,                /* [N, I] */
    int N,
    int I,
    const uint32_t* __restrict__ d_active_rows
) {
    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0 || I <= 0) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float smem64[64];
    size_t i_blks = (size_t)(I >> 6);
    size_t total_blks = (size_t)n_act * i_blks;

    #pragma unroll 1
    for (size_t blk = (size_t)blockIdx.x; blk < total_blks; blk += (size_t)gridDim.x) {
        size_t n = blk / i_blks;
        size_t b64 = blk - n * i_blks;
        size_t col = (b64 << 6) + (size_t)tid;
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, tid);
        float xc = scar_dev_clamp_finite(d_x[n * (size_t)I + col], -1e15f, 1e15f);
        d_x_rot[n * (size_t)I + col] = scar_dev_fwht64_2stage_smem(xc, sgn, tid, smem64, 0);
    }
}

__global__ void scar_uvv_tern_proj_xa_wmma_kernel(
    const float* __restrict__ d_x_rot,          /* [N, I] */
    const uint8_t* __restrict__ d_a_src_2bit,   /* [r_s, I/4] */
    float* __restrict__ d_xa_out,               /* [N, r_chunk] */
    int N,
    int I,
    int r0_s,
    int r_chunk,
    const uint32_t* __restrict__ d_active_rows
) {
    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    int m0 = (int)blockIdx.x * 32;
    if (n_act <= 0 || m0 >= n_act || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    #pragma unroll 1
    for (int k0 = 0; k0 < I; k0 += 64) {
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            int gm = m0 + r;
            int gi = k0 + c;
            sm.a.f_stage[r][c] = (gm < n_act && gi < I)
                ? scar_dev_sanitize(d_x_rot[(size_t)gm * (size_t)I + (size_t)gi])
                : 0.0f;
            float av = (r < r_chunk && gi < I)
                ? scar_unpack_ternary_elem(d_a_src_2bit + (size_t)(r0_s + r) * (size_t)i_q, (size_t)gi)
                : 0.0f;
            sm.b.h.hi[r][c] = __half_as_ushort(__float2half_rn(av));
        }
        scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 1);
    }

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int gm = m0 + (idx >> 5);
        int rc = idx & 31;
        if (gm < n_act && rc < r_chunk) {
            d_xa_out[(size_t)gm * (size_t)r_chunk + (size_t)rc] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc8[u]), -1e30f, 1e30f);
        }
    }
}

__global__ void scar_uvv_tern_proj_dyb_wmma_kernel(
    const float* __restrict__ d_dy,             /* [N, O] */
    const uint8_t* __restrict__ d_b_src_2bit,   /* [O, r_s/4] */
    float* __restrict__ d_dyb_out,              /* [N, r_chunk] */
    int N,
    int O,
    int r_s,
    int r0_s,
    int r_chunk,
    const uint32_t* __restrict__ d_active_rows
) {
    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    int m0 = (int)blockIdx.x * 32;
    if (n_act <= 0 || m0 >= n_act || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    #pragma unroll 1
    for (int o0 = 0; o0 < O; o0 += 64) {
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            int gm = m0 + r;
            int go = o0 + c;
            sm.a.f_stage[r][c] = (gm < n_act && go < O)
                ? scar_dev_clamp_finite(d_dy[(size_t)gm * (size_t)O + (size_t)go], -1e15f, 1e15f)
                : 0.0f;
            float bv = (r < r_chunk && go < O)
                ? scar_unpack_ternary_elem(d_b_src_2bit + (size_t)go * (size_t)r_q, (size_t)(r0_s + r))
                : 0.0f;
            sm.b.h.hi[r][c] = __half_as_ushort(__float2half_rn(bv));
        }
        scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 1);
    }

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int gm = m0 + (idx >> 5);
        int rc = idx & 31;
        if (gm < n_act && rc < r_chunk) {
            d_dyb_out[(size_t)gm * (size_t)r_chunk + (size_t)rc] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc8[u]), -1e30f, 1e30f);
        }
    }
}

__global__ void scar_uvv_tern_gamma_dot_kernel(
    const float* __restrict__ d_xa,             /* [N, r_chunk] */
    const float* __restrict__ d_dyb,            /* [N, r_chunk] */
    float* __restrict__ d_g_gam_out,            /* [1] */
    int N,
    int I,
    int r_s,
    int r_chunk,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    if (!d_g_gam_out || r_chunk <= 0) return;
    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[8];

    size_t tot = (size_t)n_act * (size_t)r_chunk;
    double acc = 0.0;
    for (size_t idx = (size_t)blockIdx.x * 256ULL + (size_t)tid; idx < tot; idx += (size_t)gridDim.x * 256ULL) {
        acc += (double)scar_dev_sanitize(d_xa[idx]) * (double)scar_dev_sanitize(d_dyb[idx]);
    }
    acc = scar_warp_reduce_sum_f64(acc);
    if (lane == 0) sd_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += sd_red[w];
        double norm_n = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
        double d_inv_sqrt_ir = norm_n / sqrt((double)I * (double)r_s);
        float contrib = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(sum * d_inv_sqrt_ir), -1e34f, 1e34f);
        if (contrib != 0.0f) {
            atomicAdd(d_g_gam_out, contrib);
        }
    }
}

__global__ void scar_uvv_tern_ga_wmma_kernel(
    const float* __restrict__ d_dyb,            /* [N, r_chunk] */
    const float* __restrict__ d_x_rot,          /* [N, I] */
    const float* __restrict__ d_tau_gamma,      /* [2] */
    float* __restrict__ d_ga_out,               /* [r_chunk, I] */
    int N,
    int I,
    int r_s,
    int r_chunk,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    int col0 = (int)blockIdx.x * 32;
    if (col0 >= I || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int warp = tid >> 5;
    int lane = tid & 31;

    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int rc = idx >> 5;
            int gi = col0 + (idx & 31);
            if (rc < r_chunk && gi < I) {
                d_ga_out[(size_t)rc * (size_t)I + (size_t)gi] = 0.0f;
            }
        }
        return;
    }

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int gi_lane = col0 + lane;

    #pragma unroll 1
    for (int t0 = 0; t0 < n_act; t0 += 64) {
        #pragma unroll
        for (int k = warp; k < 64; k += 4) {
            int gn = t0 + k;
            sm.a.f_stage[lane][k] = (gn < n_act && lane < r_chunk)
                ? scar_dev_sanitize(d_dyb[(size_t)gn * (size_t)r_chunk + (size_t)lane])
                : 0.0f;
            sm.b.f_stage[lane][k] = (gn < n_act && gi_lane < I)
                ? scar_dev_sanitize(d_x_rot[(size_t)gn * (size_t)I + (size_t)gi_lane])
                : 0.0f;
        }
        scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
    }

    double norm_n = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    double d_inv_sqrt_ir = norm_n / sqrt((double)I * (double)r_s);
    float gam_raw = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.05f;
    float gam_eff = (fabsf(gam_raw) < 0.02f) ? ((gam_raw >= 0.0f) ? 0.02f : -0.02f) : gam_raw;
    double sc_tern_d = (double)gam_eff * d_inv_sqrt_ir;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rc = idx >> 5;
        int gi = col0 + (idx & 31);
        if (rc < r_chunk && gi < I) {
            d_ga_out[(size_t)rc * (size_t)I + (size_t)gi] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc8[u] * sc_tern_d), -1e34f, 1e34f);
        }
    }
}

__global__ void scar_uvv_tern_gb_wmma_kernel(
    const float* __restrict__ d_dy,             /* [N, O] */
    const float* __restrict__ d_xa,             /* [N, r_chunk] */
    const float* __restrict__ d_tau_gamma,      /* [2] */
    float* __restrict__ d_gb_tile_out,          /* [o_cnt, r_s] (writes cols r0_s .. r0_s+r_chunk-1) */
    int N,
    int O,
    int I,
    int r_s,
    int r0_s,
    int r_chunk,
    int o0,
    int o_cnt,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    int row_sub = (int)blockIdx.x * 32;
    if (row_sub >= o_cnt || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int warp = tid >> 5;
    int lane = tid & 31;

    int n_act = d_active_rows ? (int)d_active_rows[0] : N;
    if (n_act > N) n_act = N;
    if (n_act <= 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int rr = row_sub + (idx >> 5);
            int rc = idx & 31;
            if (rr < o_cnt && rc < r_chunk) {
                d_gb_tile_out[(size_t)rr * (size_t)r_s + (size_t)(r0_s + rc)] = 0.0f;
            }
        }
        return;
    }

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int rr_lane = row_sub + lane;
    int go_lane = o0 + rr_lane;

    #pragma unroll 1
    for (int t0 = 0; t0 < n_act; t0 += 64) {
        #pragma unroll
        for (int k = warp; k < 64; k += 4) {
            int gn = t0 + k;
            sm.a.f_stage[lane][k] = (gn < n_act && rr_lane < o_cnt && go_lane < O)
                ? scar_dev_clamp_finite(d_dy[(size_t)gn * (size_t)O + (size_t)go_lane], -1e15f, 1e15f)
                : 0.0f;
            sm.b.f_stage[lane][k] = (gn < n_act && lane < r_chunk)
                ? scar_dev_sanitize(d_xa[(size_t)gn * (size_t)r_chunk + (size_t)lane])
                : 0.0f;
        }
        scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
    }

    double norm_n = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    double d_inv_sqrt_ir = norm_n / sqrt((double)I * (double)r_s);
    float gam_raw = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.05f;
    float gam_eff = (fabsf(gam_raw) < 0.02f) ? ((gam_raw >= 0.0f) ? 0.02f : -0.02f) : gam_raw;
    double sc_tern_d = (double)gam_eff * d_inv_sqrt_ir;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rr = row_sub + (idx >> 5);
        int rc = idx & 31;
        if (rr < o_cnt && rc < r_chunk) {
            d_gb_tile_out[(size_t)rr * (size_t)r_s + (size_t)(r0_s + rc)] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc8[u] * sc_tern_d), -1e34f, 1e34f);
        }
    }
}

__global__ void scar_uvv_apply_rational_c1_ternary_rows_kernel(
    uint8_t* __restrict__ d_packed_rows,        /* [rows, full_cols/4] updated in-place */
    const float* __restrict__ d_grad_rows,      /* [rows, cols] */
    int rows,
    int cols,                                   /* active columns updated (multiple of 4) */
    int full_cols,                              /* row stride in elements of d_packed_rows */
    int row_offset,
    uint64_t step_seed,
    float lr,
    float c1_tau,
    const uint32_t* __restrict__ d_active_rows
) {
    int rr = (int)blockIdx.x;
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (rr >= rows || cols < 1 || !(lr_c > 0.0f)) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[2];

    uint8_t* p_row = d_packed_rows + (size_t)rr * (size_t)scar_ternary_row_bytes((uint32_t)full_cols);
    const float* g_row = d_grad_rows + (size_t)rr * (size_t)cols;

    float sigma = 0.68f * rsqrtf((float)cols);
    float inv_sigma = 1.0f / fmaxf(sigma, 1e-8f);

    double w_sq = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float wv = scar_unpack_ternary_elem(p_row, (size_t)c);
        w_sq += (double)wv * (double)wv;
    }
    w_sq = scar_warp_reduce_sum_f64(w_sq);
    if (lane == 0) sd_red[warp] = w_sq;
    __syncthreads();
    double w_tot = sd_red[0] + sd_red[1];
    __syncthreads();
    double inv_wn_d = (w_tot > 1e-300) ? (1.0 / sqrt(w_tot)) : 0.0;

    /* Rational C^1 Zero-STE pullback + exact Riemannian tangent projection <g_tan, w> == 0 */
    double inv_wn_eff_d = (inv_wn_d > 0.0) ? inv_wn_d : 1.0;
    double dot_gw = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float t_raw = scar_unpack_ternary_elem(p_row, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(g_row[c]) * (double)psi_p * (double)inv_sigma;
        dot_gw += gr_d * (double)wc;
    }
    dot_gw = scar_warp_reduce_sum_f64(dot_gw);
    if (lane == 0) sd_red[warp] = dot_gw;
    __syncthreads();
    double f_dot_gw_d = sd_red[0] + sd_red[1];
    __syncthreads();

    double gtan_sq = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float t_raw = scar_unpack_ternary_elem(p_row, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(g_row[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        gtan_sq += gt_d * gt_d;
    }
    gtan_sq = scar_warp_reduce_sum_f64(gtan_sq);
    if (lane == 0) sd_red[warp] = gtan_sq;
    __syncthreads();
    double g_nrm_d = (sd_red[0] + sd_red[1] > 0.0) ? sqrt(sd_red[0] + sd_red[1]) : 0.0;
    __syncthreads();
    if (!(g_nrm_d > 1e-12)) return;

    float step_th = (float)fmin(0.35 * (double)lr_c, 2.5 * (double)lr_c * g_nrm_d);
    float c_th = cosf(step_th);
    double s_th_d = (double)sinf(step_th) / g_nrm_d;

    double wnew_sq = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float t_raw = scar_unpack_ternary_elem(p_row, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (psi_p < 0.05f) psi_p = 0.05f;
        double gr_d = (double)scar_dev_sanitize(g_row[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
        wnew_sq += (double)wn * (double)wn;
    }
    wnew_sq = scar_warp_reduce_sum_f64(wnew_sq);
    if (lane == 0) sd_red[warp] = wnew_sq;
    __syncthreads();
    float rms = sqrtf(scar_dev_clamp_f64_to_f32((sd_red[0] + sd_red[1]) / (double)cols));
    float thresh = 0.68f * rms;
    int global_row = row_offset + rr;

    int cols4 = (int)scar_ternary_row_bytes((uint32_t)cols);
    for (int q = tid; q < cols4; q += 64) {
        int base = q << 2;
        int8_t t_q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base + j;
            if (c >= cols) {
                t_q[j] = 0;
                continue;
            }
            float t_raw = scar_unpack_ternary_elem(p_row, (size_t)c);
            float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
            float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
            if (psi_p < 0.05f) psi_p = 0.05f;
            double gr_d = (double)scar_dev_sanitize(g_row[c]) * (double)psi_p * (double)inv_sigma;
            double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
            float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
            float delta = wn - wc;
            float u_qmc = fminf(fmaxf(scar_dev_noble8_kronecker_dither(step_seed, global_row, c) + 0.5f, 1e-4f), 0.9999f);
            if (t_raw == 0.0f) {
                if (wn > thresh || (delta > 0.0f && delta > u_qmc * thresh)) {
                    t_q[j] = 1;
                } else if (wn < -thresh || (delta < 0.0f && (-delta) > u_qmc * thresh)) {
                    t_q[j] = -1;
                } else {
                    t_q[j] = 0;
                }
            } else if (t_raw > 0.0f) {
                float gap = fmaxf(wc - thresh, 0.15f * rms);
                if (wn < -thresh) {
                    t_q[j] = -1;
                } else if (wn < thresh || (delta < 0.0f && (-delta) > u_qmc * gap)) {
                    t_q[j] = 0;
                } else {
                    t_q[j] = 1;
                }
            } else {
                float gap = fmaxf((-wc) - thresh, 0.15f * rms);
                if (wn > thresh) {
                    t_q[j] = 1;
                } else if (wn > -thresh || (delta > 0.0f && delta > u_qmc * gap)) {
                    t_q[j] = 0;
                } else {
                    t_q[j] = -1;
                }
            }
        }
        p_row[q] = scar_pack_ternary4(t_q[0], t_q[1], t_q[2], t_q[3]);
    }
}

/* ============================================================================
 * ATLS (Rank-by-Rank Orthogonalized Deflation Alternating Ternary Least Squares)
 *   Fits each rank r in 0 .. eff_rs - 1 sequentially against the deflated rotated
 *   residual R^{(-r)} = R^{(0)} - sum_{k != r} alpha_k b_k a_k^T with zero [O,I] buffer!
 * ============================================================================ */

__global__ void scar_atls_rank_accum_aproj_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] std space */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint8_t* __restrict__ d_a_tern_2bit,  /* [r_s, (I+3)/4] */
    const uint8_t* __restrict__ d_b_tern_2bit,  /* [O, (r_s+3)/4] */
    const float* __restrict__ d_alpha_r,        /* [r_s] */
    const float* __restrict__ d_signs,          /* [I] */
    float* __restrict__ d_a_proj_accum,         /* [I] */
    int O,
    int I,
    int r_s,
    int r_target,
    int r0,
    int c_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O || r_target < 0 || r_target >= r_s) return;

    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    const uint8_t* b_r = d_b_tern_2bit + (size_t)go * (size_t)r_q;
    float bv_target = scar_unpack_ternary_elem(b_r, (size_t)r_target);
    if (bv_target == 0.0f) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float smem64[64];

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;

    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
        float w_tot_rot = scar_dev_fwht64_2stage_smem(w_in, sgn, tid, smem64, 0) * sqrt_i;
        double res_def = ((double)w_tot_rot - (double)c_lut_e8[code][col & 7]) * (double)inv_sqrt_i;

        for (int k = 0; k < r_s; ++k) {
            if (k == r_target) continue;
            float ak = scar_dev_sanitize(d_alpha_r[k]);
            if (ak == 0.0f) continue;
            float bk = scar_unpack_ternary_elem(b_r, (size_t)k);
            if (bk == 0.0f) continue;
            float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)k * (size_t)i_q, (size_t)col);
            res_def -= (double)ak * (double)bk * (double)av;
        }
        float contrib = scar_dev_clamp_f64_to_f32((double)bv_target * res_def);
        if (contrib != 0.0f) {
            atomicAdd(&d_a_proj_accum[col], contrib);
        }
    }
}

/* Quantize [1, cols] float32 projection into 2-bit ternary at 0.68 * rms (or wake deterministically if zero) */
__global__ void scar_atls_quantize_or_wake_a_row_kernel(
    const float* __restrict__ d_proj,   /* [cols] */
    uint8_t* __restrict__ d_packed_2bit,/* [(cols+3)/4] */
    int cols,
    int rank_id
) {
    if (blockIdx.x != 0 || cols <= 0) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[2];

    double sq = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float v = scar_dev_sanitize(d_proj[c]);
        sq += (double)v * (double)v;
    }
    sq = scar_warp_reduce_sum_f64(sq);
    if (lane == 0) sd_red[warp] = sq;
    __syncthreads();
    double tot_sq = sd_red[0] + sd_red[1];
    float rms = sqrtf(scar_dev_clamp_f64_to_f32(tot_sq / (double)cols));
    float thresh = 0.68f * rms;
    bool do_wake = !(tot_sq > 1e-36);

    int cols4 = (int)scar_ternary_row_bytes((uint32_t)cols);
    for (int q = tid; q < cols4; q += 64) {
        int base = q << 2;
        int8_t t_q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base + j;
            if (c >= cols) {
                t_q[j] = 0;
            } else if (do_wake) {
                t_q[j] = (int8_t)scar_rademacher_sign(0xA715ULL + (uint64_t)rank_id, c);
            } else {
                t_q[j] = scar_quantize_ternary_elem(scar_dev_sanitize(d_proj[c]), thresh);
            }
        }
        d_packed_2bit[q] = scar_pack_ternary4(t_q[0], t_q[1], t_q[2], t_q[3]);
    }
}

/* Compute deflated row projections b_proj[go] = <R^{(-r_target)}_go, A[r_target, :]> for tile [r0 .. r0+c_rows) */
__global__ void scar_atls_rank_bproj_tile_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint8_t* __restrict__ d_a_tern_2bit,  /* [r_s, (I+3)/4] */
    const uint8_t* __restrict__ d_b_tern_2bit,  /* [O, (r_s+3)/4] */
    const float* __restrict__ d_alpha_r,        /* [r_s] */
    const float* __restrict__ d_signs,          /* [I] */
    float* __restrict__ d_bproj_col_out,        /* [O] */
    int O,
    int I,
    int r_s,
    int r_target,
    int r0,
    int c_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O || r_target < 0 || r_target >= r_s) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ double sd2[2];

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;
    const uint8_t* b_r = d_b_tern_2bit + (size_t)go * (size_t)r_q;
    const uint8_t* a_target = d_a_tern_2bit + (size_t)r_target * (size_t)i_q;

    double row_dot = 0.0;
    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
        float w_tot_rot = scar_dev_fwht64_2stage_smem(w_in, sgn, tid, smem64, 0) * sqrt_i;
        double res_def = ((double)w_tot_rot - (double)c_lut_e8[code][col & 7]) * (double)inv_sqrt_i;

        for (int k = 0; k < r_s; ++k) {
            if (k == r_target) continue;
            float ak = scar_dev_sanitize(d_alpha_r[k]);
            if (ak == 0.0f) continue;
            float bk = scar_unpack_ternary_elem(b_r, (size_t)k);
            if (bk == 0.0f) continue;
            float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)k * (size_t)i_q, (size_t)col);
            res_def -= (double)ak * (double)bk * (double)av;
        }
        float av_t = scar_unpack_ternary_elem(a_target, (size_t)col);
        row_dot += res_def * (double)av_t;
    }

    row_dot = scar_warp_reduce_sum_f64(row_dot);
    if (lane == 0) sd2[warp] = row_dot;
    __syncthreads();
    if (tid == 0) {
        d_bproj_col_out[go] = scar_dev_clamp_f64_to_f32(sd2[0] + sd2[1]);
    }
}

/* Quantize column B[:, r_target] across all O rows and commit LS rank scale alpha_r[r_target]! */
__global__ void scar_atls_rank_quant_b_and_alpha_kernel(
    const float* __restrict__ d_bproj_col,      /* [O] */
    const uint8_t* __restrict__ d_a_row_2bit,   /* [(I+3)/4] */
    uint8_t* __restrict__ d_b_tern_2bit,        /* [O, (r_s+3)/4] updated at slot r_target */
    float* __restrict__ d_alpha_r,              /* [r_s] */
    int O,
    int I,
    int r_s,
    int r_target
) {
    if (blockIdx.x != 0 || O <= 0 || I <= 0 || r_target < 0 || r_target >= r_s) return;
    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_a[8];
    __shared__ double sd_b[8];
    __shared__ float s_th_b;
    __shared__ double s_na2;

    double loc_sq_b = 0.0;
    for (int o = tid; o < O; o += 256) {
        double v = (double)scar_dev_sanitize(d_bproj_col[o]);
        loc_sq_b += v * v;
    }
    double loc_na2 = 0.0;
    for (int c = tid; c < I; c += 256) {
        float av = scar_unpack_ternary_elem(d_a_row_2bit, (size_t)c);
        loc_na2 += (double)av * (double)av;
    }
    loc_sq_b = scar_warp_reduce_sum_f64(loc_sq_b);
    loc_na2  = scar_warp_reduce_sum_f64(loc_na2);
    if (lane == 0) {
        sd_a[warp] = loc_sq_b;
        sd_b[warp] = loc_na2;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_sq_b = 0.0, tot_na2 = 0.0;
        for (int w = 0; w < 8; ++w) {
            tot_sq_b += sd_a[w];
            tot_na2  += sd_b[w];
        }
        s_th_b = 0.68f * sqrtf(scar_dev_clamp_f64_to_f32(tot_sq_b / (double)O));
        s_na2  = tot_na2;
    }
    __syncthreads();

    float th_b = s_th_b;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    int q_idx = r_target >> 2;
    int sub_idx = r_target & 3;
    int base_r = q_idx << 2;

    double loc_num = 0.0;
    double loc_cnt = 0.0;
    for (int o = tid; o < O; o += 256) {
        float pv = scar_dev_sanitize(d_bproj_col[o]);
        int8_t b_new = scar_quantize_ternary_elem(pv, th_b);
        uint8_t* b_row = d_b_tern_2bit + (size_t)o * (size_t)r_q;
        int8_t t_q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int rk = base_r + j;
            if (rk >= r_s) {
                t_q[j] = 0;
            } else if (j == sub_idx) {
                t_q[j] = b_new;
            } else {
                float bv = scar_unpack_ternary_elem(b_row, (size_t)rk);
                t_q[j] = (int8_t)((bv > 0.5f) ? 1 : ((bv < -0.5f) ? -1 : 0));
            }
        }
        b_row[q_idx] = scar_pack_ternary4(t_q[0], t_q[1], t_q[2], t_q[3]);
        if (b_new != 0) {
            loc_num += (double)b_new * (double)pv;
            loc_cnt += 1.0;
        }
    }
    loc_num = scar_warp_reduce_sum_f64(loc_num);
    loc_cnt = scar_warp_reduce_sum_f64(loc_cnt);
    if (lane == 0) {
        sd_a[warp] = loc_num;
        sd_b[warp] = loc_cnt;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_num = 0.0, tot_cnt = 0.0;
        for (int w = 0; w < 8; ++w) {
            tot_num += sd_a[w];
            tot_cnt += sd_b[w];
        }
        double den_r = tot_cnt * s_na2;
        d_alpha_r[r_target] = (den_r > 1e-12) ? scar_dev_clamp_f64_to_f32(tot_num / den_r) : 0.0f;
    }
}

/* Accumulate shared scalar gamma_scar LS numerator & denominator over tile [r0 .. r0+c_rows) */
__global__ void scar_atls_accum_gamma_ls_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint8_t* __restrict__ d_a_tern_2bit,  /* [r_s, (I+3)/4] */
    const uint8_t* __restrict__ d_b_tern_2bit,  /* [O, (r_s+3)/4] */
    const float* __restrict__ d_signs,          /* [I] */
    float* __restrict__ d_num_den_accum,        /* [2] {num, den} */
    int O,
    int I,
    int r_s,
    int r0,
    int c_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O || r_s <= 0) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem64[64];
    __shared__ double sd2[2];

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;
    const uint8_t* b_dst = d_b_tern_2bit + (size_t)go * (size_t)r_q;

    double row_num = 0.0;
    double row_den = 0.0;
    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
        float w_tot_rot = scar_dev_fwht64_2stage_smem(w_in, sgn, tid, smem64, 0) * sqrt_i;
        double res = ((double)w_tot_rot - (double)c_lut_e8[code][col & 7]) * (double)inv_sqrt_i;

        double ba = 0.0;
        for (int r = 0; r < r_s; ++r) {
            ba += (double)(scar_unpack_ternary_elem(b_dst, (size_t)r) *
                           scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col));
        }
        row_num += res * ba;
        row_den += ba * ba;
    }
    row_num = scar_warp_reduce_sum_f64(row_num);
    if (lane == 0) sd2[warp] = row_num;
    __syncthreads();
    if (tid == 0) atomicAdd(&d_num_den_accum[0], scar_dev_clamp_f64_to_f32(sd2[0] + sd2[1]));
    __syncthreads();

    row_den = scar_warp_reduce_sum_f64(row_den);
    if (lane == 0) sd2[warp] = row_den;
    __syncthreads();
    if (tid == 0) atomicAdd(&d_num_den_accum[1], scar_dev_clamp_f64_to_f32(sd2[0] + sd2[1]));
}

__global__ void scar_atls_commit_gamma_kernel(
    float* __restrict__ d_tau_gamma,
    const float* __restrict__ d_num_den,
    int I,
    int r_s
) {
    if (threadIdx.x != 0) return;
    float tau = scar_dev_sanitize(d_tau_gamma[0]);
    float num = scar_dev_sanitize(d_num_den[0]);
    float den = scar_dev_sanitize(d_num_den[1]);
    if (den > 1e-6f && fabsf(tau) > 1e-12f) {
        /* Recall w_std = w_q + (b @ a) * (gamma / (sqrt(I * r_s) * tau))
         * => LS optimal (gamma / (sqrt(I * r_s) * tau)) = num / den
         * => gamma = (num / den) * tau * sqrt(I * r_s) */
        float gam = (num / den) * tau * sqrtf((float)((double)I * (double)r_s));
        d_tau_gamma[1] = scar_dev_clamp_finite(gam, -2.5f, 2.5f);
    }
}

/* Re-center Vernier (or flush to 0x88/0 for crystal_only export) after ATLS update! */
__global__ void scar_atls_recenter_vernier_or_crystal_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] */
    uint8_t* __restrict__ d_codes_u8,           /* [O, I/8] */
    void* __restrict__ d_vor,                   /* [O, I/2] or [O, I] */
    const uint8_t* __restrict__ d_a_tern_2bit,
    const uint8_t* __restrict__ d_b_tern_2bit,
    const __half* __restrict__ d_bp_f16,
    const __half* __restrict__ d_ap_f16,
    const float* __restrict__ d_signs,
    const float* __restrict__ d_tau_gamma,
    uint32_t* __restrict__ d_flips_counter,
    uint32_t vernier_bits,
    int O,
    int I,
    int r_s,
    int r_fast,
    int r0,
    int c_rows,
    int reassign_e8_and_zero_vernier /* 1 on anneal_and_export_v9, 0 on mid-training heal */
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float smem64[64];
    __shared__ float s_target_rot[64];
    __shared__ uint8_t s_new_c[8];
    __shared__ int8_t s_q[64];

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : 1.0f;
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.0f;
    float tau_safe = (fabsf(tau) > 1e-12f) ? tau : 1.0f;
    double sc_tern_rot_d = (r_s > 0 && fabsf(gam) > 0.0f && fabsf(tau) > 1e-12f)
                               ? (((double)gam / sqrt((double)r_s)) / (double)tau_safe)
                               : 0.0;
    float sqrt_i = sqrtf((float)I);
    float v_del = (vernier_bits == 4u) ? SCAR_VORONOI_DELTA_4BIT : SCAR_VORONOI_DELTA_8BIT;
    int q_lo = (vernier_bits == 4u) ? -8 : -128;
    int q_hi = (vernier_bits == 4u) ?  7 :  112;

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = I >> 2;
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;
    uint32_t flips = 0u;

    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
        double rem_rot_d = (double)scar_dev_fwht64_2stage_smem(w_in, sgn, tid, smem64, 0) * (double)sqrt_i;

        if (sc_tern_rot_d != 0.0 && d_a_tern_2bit && d_b_tern_2bit) {
            const uint8_t* b_r = d_b_tern_2bit + (size_t)go * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
            double t_sum = 0.0;
            for (int r = 0; r < r_s; ++r) {
                t_sum += (double)(scar_unpack_ternary_elem(b_r, (size_t)r) *
                                  scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col));
            }
            if (t_sum != 0.0) {
                rem_rot_d -= t_sum * sc_tern_rot_d;
            }
        }
        (void)d_bp_f16;
        (void)d_ap_f16;
        (void)r_fast;

        float rem_rot = scar_dev_clamp_f64_to_f32(rem_rot_d);
        s_target_rot[tid] = rem_rot;
        __syncthreads();

        if (tid < 8) {
            int g_byte = (b64 << 3) + tid;
            uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            uint8_t best_c = old_c;
            if (!reassign_e8_and_zero_vernier && vernier_bits == 4u) {
                double best_d2 = 0.0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    double rem_k = (double)s_target_rot[(tid << 3) + k] - (double)c_lut_e8[old_c][k];
                    int qk = scar_dev_quant_clamped_rn(
                        scar_dev_clamp_f64_to_f32(rem_k / (double)SCAR_VORONOI_DELTA_4BIT), -8, 7
                    );
                    double err_k = rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                    best_d2 += err_k * err_k;
                }
                if (best_d2 > 1e-12) {
                    #pragma unroll 1
                    for (int c = 0; c < 256; ++c) {
                        double d2 = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            double rem_k = (double)s_target_rot[(tid << 3) + k] - (double)c_lut_e8[c][k];
                            int qk = scar_dev_quant_clamped_rn(
                                scar_dev_clamp_f64_to_f32(rem_k / (double)SCAR_VORONOI_DELTA_4BIT), -8, 7
                            );
                            double err_k = rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                            d2 += err_k * err_k;
                        }
                        if (d2 + 1e-12 < best_d2) {
                            best_d2 = d2;
                            best_c = (uint8_t)c;
                        }
                    }
                }
            } else {
                best_c = scar_dev_encode_e8_lut_f64(
                    &s_target_rot[tid << 3], reassign_e8_and_zero_vernier ? 1 : 0, old_c
                );
            }
            s_new_c[tid] = best_c;
            d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
            if (best_c != old_c) flips += 1u;
        }
        __syncthreads();

        if (reassign_e8_and_zero_vernier) {
            if (d_vor) {
                if (vernier_bits == 4u && tid < 32) {
                    ((uint8_t*)d_vor)[(size_t)go * (size_t)(I >> 1) + (size_t)(b64 << 5) + (size_t)tid] = 0x88u;
                } else if (vernier_bits == 8u) {
                    ((int8_t*)d_vor)[(size_t)go * (size_t)I + (size_t)(b64 << 6) + (size_t)tid] = 0;
                }
            }
        } else if (d_vor) {
            uint8_t cur_c = s_new_c[tid >> 3];
            double rem_d = (double)rem_rot - (double)c_lut_e8[cur_c][col & 7];
            int q_n = scar_dev_quant_clamped_rn(scar_dev_clamp_f64_to_f32(rem_d / (double)v_del), q_lo, q_hi);
            s_q[tid] = (int8_t)q_n;
            __syncthreads();
            if (vernier_bits == 4u && tid < 32) {
                ((uint8_t*)d_vor)[(size_t)go * (size_t)(I >> 1) + (size_t)(b64 << 5) + (size_t)tid] =
                    scar_pack_s4_pair(s_q[2 * tid], s_q[2 * tid + 1]);
            } else if (vernier_bits == 8u) {
                ((int8_t*)d_vor)[(size_t)go * (size_t)I + (size_t)(b64 << 6) + (size_t)tid] = s_q[tid];
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int m = 16; m >= 1; m >>= 1) flips += __shfl_xor_sync(SCAR_FULL_WARP_MASK, flips, m);
        if (tid == 0 && flips > 0u && d_flips_counter) atomicAdd(d_flips_counter, flips);
    }
}

/* Deterministic Rademacher wake for all-zero b_tern rows (e.g. newly promoted 64->128 rows)
 * so ATLS iteration 0 captures residuals on newly grown rows/columns; truly zero residual rows
 * quantize right back to 0x00 in scar_atls_fit_b_and_corr_kernel! */
__global__ void scar_atls_wake_zero_b_rows_kernel(
    uint8_t* __restrict__ d_b_tern_2bit,
    int O,
    int r_s
) {
    int go = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (go >= O || r_s <= 0 || !d_b_tern_2bit) return;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    uint8_t* b_row = d_b_tern_2bit + (size_t)go * (size_t)r_q;
    bool any_nz = false;
    for (int r = 0; r < r_s; ++r) {
        if (scar_unpack_ternary_elem(b_row, (size_t)r) != 0.0f) {
            any_nz = true;
            break;
        }
    }
    if (!any_nz) {
        for (int q = 0; q < r_q; ++q) {
            int base = q << 2;
            int8_t t0 = (base + 0 < r_s) ? (int8_t)scar_rademacher_sign(0xA17EULL + (uint64_t)(base + 0), go) : 0;
            int8_t t1 = (base + 1 < r_s) ? (int8_t)scar_rademacher_sign(0xA17EULL + (uint64_t)(base + 1), go) : 0;
            int8_t t2 = (base + 2 < r_s) ? (int8_t)scar_rademacher_sign(0xA17EULL + (uint64_t)(base + 2), go) : 0;
            int8_t t3 = (base + 3 < r_s) ? (int8_t)scar_rademacher_sign(0xA17EULL + (uint64_t)(base + 3), go) : 0;
            b_row[q] = scar_pack_ternary4(t0, t1, t2, t3);
        }
    } else if ((r_s & 3) != 0) {
        uint8_t keep = scar_ternary_tail_mask((uint32_t)r_s);
        b_row[r_q - 1] &= keep;
    }
}

/* Zero-Sync live basis alignment of UVV(8,16) ap_f16 [r_fast, I] against post-ATLS Vernier residual.
 * Strictly invoked ONLY AFTER d_bp_f16 has been drained to 0 so bp_f16 @ ap_f16 == 0 (0.0-ULP crystal invariance!). */
__global__ void scar_atls_ap_init_damped_kernel(
    const __half* __restrict__ d_ap_old_f16,
    float* __restrict__ d_ap_new_f32,
    size_t tot_elems
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < tot_elems) {
        d_ap_new_f32[idx] = 0.25f * scar_dev_sanitize(__half2float(d_ap_old_f16[idx]));
    }
}

__global__ void scar_atls_ap_subspace_accum_kernel(
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const __half* __restrict__ d_ap_old_f16,
    float* __restrict__ d_ap_new_f32,
    int O,
    int I,
    int r_fast,
    int r0,
    int c_rows
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O || r_fast <= 0 || !d_vor || !d_ap_old_f16 || !d_ap_new_f32 || vernier_bits == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd2[2];
    int n_blk64 = I >> 6;
    double inv_o = 1.0 / (double)O;

    #pragma unroll 1
    for (int rf = 0; rf < r_fast; ++rf) {
        const __half* ap_r = d_ap_old_f16 + (size_t)rf * (size_t)I;
        double dot = 0.0;
        for (int b64 = 0; b64 < n_blk64; ++b64) {
            int col = (b64 << 6) + tid;
            float vr = scar_dev_decode_vernier_elem(d_vor, vernier_bits, (size_t)go, col, I);
            dot += (double)vr * (double)scar_dev_sanitize(__half2float(ap_r[col]));
        }
        dot = scar_warp_reduce_sum_f64(dot);
        if (lane == 0) sd2[warp] = dot;
        __syncthreads();
        double coeff = (sd2[0] + sd2[1]) * inv_o;
        __syncthreads();
        if (fabs(coeff) > 1e-18) {
            float* dst_r = d_ap_new_f32 + (size_t)rf * (size_t)I;
            for (int b64 = 0; b64 < n_blk64; ++b64) {
                int col = (b64 << 6) + tid;
                float vr = scar_dev_decode_vernier_elem(d_vor, vernier_bits, (size_t)go, col, I);
                float contrib = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(coeff * (double)vr), -1e12f, 1e12f);
                if (contrib != 0.0f) {
                    atomicAdd(&dst_r[col], contrib);
                }
            }
        }
    }
}

__global__ void scar_atls_ap_mgs2_commit_f16_kernel(
    float* __restrict__ d_ap_work_f32,
    __half* __restrict__ d_ap_out_f16,
    int r_fast,
    int I
) {
    if (blockIdx.x != 0 || r_fast <= 0 || I <= 0 || !d_ap_work_f32 || !d_ap_out_f16) return;
    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[8];
    __shared__ double s_scalar;

    #pragma unroll 1
    for (int rf = 0; rf < r_fast; ++rf) {
        float* row = d_ap_work_f32 + (size_t)rf * (size_t)I;

        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll 1
            for (int j = 0; j < rf; ++j) {
                const float* prev = d_ap_work_f32 + (size_t)j * (size_t)I;
                double d = 0.0;
                for (int c = tid; c < I; c += 256) {
                    d += (double)scar_dev_sanitize(row[c]) * (double)scar_dev_sanitize(prev[c]);
                }
                d = scar_warp_reduce_sum_f64(d);
                if (lane == 0) sd_red[warp] = d;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    for (int w = 0; w < 8; ++w) tot += sd_red[w];
                    s_scalar = tot;
                }
                __syncthreads();
                double proj = s_scalar;
                for (int c = tid; c < I; c += 256) {
                    row[c] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(row[c]) - proj * (double)scar_dev_sanitize(prev[c]));
                }
                __syncthreads();
            }
        }

        double n2 = 0.0;
        for (int c = tid; c < I; c += 256) {
            double v = (double)scar_dev_sanitize(row[c]);
            n2 += v * v;
        }
        n2 = scar_warp_reduce_sum_f64(n2);
        if (lane == 0) sd_red[warp] = n2;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += sd_red[w];
            s_scalar = tot;
        }
        __syncthreads();

        if (!(s_scalar > 1e-24)) {
            for (int c = tid; c < I; c += 256) {
                row[c] = scar_rademacher_sign(0xA9F16000ULL + (uint64_t)rf, c);
            }
            __syncthreads();
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                #pragma unroll 1
                for (int j = 0; j < rf; ++j) {
                    const float* prev = d_ap_work_f32 + (size_t)j * (size_t)I;
                    double d = 0.0;
                    for (int c = tid; c < I; c += 256) {
                        d += (double)row[c] * (double)prev[c];
                    }
                    d = scar_warp_reduce_sum_f64(d);
                    if (lane == 0) sd_red[warp] = d;
                    __syncthreads();
                    if (tid == 0) {
                        double tot = 0.0;
                        for (int w = 0; w < 8; ++w) tot += sd_red[w];
                        s_scalar = tot;
                    }
                    __syncthreads();
                    double proj = s_scalar;
                    for (int c = tid; c < I; c += 256) {
                        row[c] = scar_dev_clamp_f64_to_f32((double)row[c] - proj * (double)prev[c]);
                    }
                    __syncthreads();
                }
            }
            double n2_w = 0.0;
            for (int c = tid; c < I; c += 256) {
                double v = (double)scar_dev_sanitize(row[c]);
                n2_w += v * v;
            }
            n2_w = scar_warp_reduce_sum_f64(n2_w);
            if (lane == 0) sd_red[warp] = n2_w;
            __syncthreads();
            if (tid == 0) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += sd_red[w];
                s_scalar = tot;
            }
            __syncthreads();
        }

        double inv_n = (s_scalar > 1e-300) ? (1.0 / sqrt(s_scalar)) : 0.0;
        __half* out_r = d_ap_out_f16 + (size_t)rf * (size_t)I;
        for (int c = tid; c < I; c += 256) {
            float vn = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(row[c]) * inv_n);
            row[c] = vn;
            out_r[c] = __float2half_rn(vn);
        }
        __syncthreads();
    }
}

static int scar_run_atls_pass_internal(
    ScarStreamingE8Accum* accum,
    uint8_t* d_codes_u8,
    void* d_vor,
    uint32_t vernier_bits,
    uint8_t* d_a_tern_2bit,
    uint8_t* d_b_tern_2bit,
    __half* d_bp_f16,
    __half* d_ap_f16,
    const float* d_signs_in,
    float* d_tau_gamma,
    uint32_t* d_e8_flips_counter,
    int O,
    int I,
    int r_s,
    int r_fast,
    int atls_iters,
    int flush_to_crystal_only,
    cudaStream_t stream
) {
    if (!accum || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;

    int rc = 0;
    cudaError_t ce = cudaSuccess;
    uint8_t* tmp_atls_alloc = nullptr;
    uint8_t* d_codes_orig = nullptr;
    uint8_t* d_a_orig = nullptr;
    uint8_t* d_b_orig = nullptr;
    float*   d_bproj_col = nullptr;
    float*   d_alpha_r = nullptr;
    float*   d_ap_new = nullptr;
    const float* d_tau_gamma_orig = (d_tau_gamma != nullptr) ? (accum->d_scalars + 6) : nullptr;

    int tile_rows = (int)accum->tile_rows;
    if (tile_rows < 1) tile_rows = 1;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int passes = (flush_to_crystal_only && eff_rs > 0) ? 2 : 1;
    int n_atls = (atls_iters > 0) ? atls_iters : 1;
    size_t c_bytes = (size_t)O * (size_t)(I >> 3);
    size_t i_q = (size_t)scar_ternary_row_bytes((uint32_t)I);
    size_t r_q = (size_t)scar_ternary_row_bytes((uint32_t)eff_rs);
    size_t a_bytes = (size_t)eff_rs * i_q;
    size_t b_bytes = (size_t)O * r_q;
    int need_ap_new = (!flush_to_crystal_only && r_fast > 0 && r_fast <= 32 &&
                       d_bp_f16 != nullptr && d_ap_f16 != nullptr &&
                       d_vor != nullptr && vernier_bits != 0u) ? 1 : 0;
    size_t ap_elems = need_ap_new ? ((size_t)r_fast * (size_t)I) : 0u;
    size_t ap_bytes = ap_elems * sizeof(float);

    size_t ws_off = 0u;
    size_t o_codes = 0u, o_a = 0u, o_b = 0u, o_bproj = 0u, o_alpha = 0u, o_ap = 0u;
    bool ws_ovf = false;
    auto push_ws = [&](size_t nb) -> size_t {
        if (nb == 0u) return ws_off;
        if (nb > SIZE_MAX - 63u) { ws_ovf = true; return 0u; }
        size_t a64 = SCAR_ALIGN64(nb);
        if (a64 > SIZE_MAX - ws_off) { ws_ovf = true; return 0u; }
        size_t o = ws_off;
        ws_off += a64;
        return o;
    };
    if (passes > 1)  o_codes = push_ws(c_bytes);
    if (eff_rs > 0) {
        o_a     = push_ws(a_bytes);
        o_b     = push_ws(b_bytes);
        o_bproj = push_ws((size_t)O * sizeof(float));
        o_alpha = push_ws((size_t)eff_rs * sizeof(float));
    }
    if (need_ap_new) o_ap = push_ws(ap_bytes);
    if (ws_ovf) return -2;

    if (ws_off > 0u) {
        uint8_t* ws_base = nullptr;
        if (accum->d_atls_ws != nullptr && accum->atls_ws_bytes >= ws_off) {
            ws_base = (uint8_t*)accum->d_atls_ws;
        } else {
            ce = scar_cuda_malloc_async((void**)&tmp_atls_alloc, ws_off, stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
            ws_base = tmp_atls_alloc;
        }
        if (passes > 1)  d_codes_orig = ws_base + o_codes;
        if (eff_rs > 0) {
            d_a_orig    = ws_base + o_a;
            d_b_orig    = ws_base + o_b;
            d_bproj_col = (float*)(void*)(ws_base + o_bproj);
            d_alpha_r   = (float*)(void*)(ws_base + o_alpha);
        }
        if (need_ap_new) d_ap_new = (float*)(void*)(ws_base + o_ap);
    }

    /* Snapshot exact pre-ATLS operator state ONCE before pass 0 so pass 1 refits against true W_tot! */
    if (passes > 1) {
        ce = cudaMemcpyAsync(d_codes_orig, d_codes_u8, c_bytes, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
    }
    if (eff_rs > 0) {
        ce = cudaMemcpyAsync(d_a_orig, d_a_tern_2bit, a_bytes, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        ce = cudaMemcpyAsync(d_b_orig, d_b_tern_2bit, b_bytes, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        scar_atls_wake_zero_b_rows_kernel<<<(unsigned)((O + 63) / 64), 64, 0, stream>>>(
            d_b_tern_2bit, O, eff_rs
        );
    }
    if (d_tau_gamma != nullptr) {
        ce = cudaMemcpyAsync(accum->d_scalars + 6, d_tau_gamma, 2 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
    }

    for (int p = 0; p < passes; ++p) {
        const uint8_t* codes_for_recon = (d_codes_orig != nullptr) ? d_codes_orig : d_codes_u8;

        if (eff_rs > 0) {
            ce = cudaMemsetAsync(d_alpha_r, 0, (size_t)eff_rs * sizeof(float), stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }

            for (int it = 0; it < n_atls; ++it) {
                for (int r_target = 0; r_target < eff_rs; ++r_target) {
                    /* 1. Fit A[r_target, :] on deflated rotated residual R^{(-r_target)} */
                    ce = cudaMemsetAsync(accum->d_tile_look, 0, (size_t)I * sizeof(float), stream);
                    if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
                    for (int r0 = 0; r0 < O; r0 += tile_rows) {
                        int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
                        scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                            codes_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                            accum->d_tile_w, O, I, eff_rs, r_fast, r0, c_rows, 0
                        );
                        scar_atls_rank_accum_aproj_kernel<<<c_rows, 64, 0, stream>>>(
                            accum->d_tile_w, d_codes_u8, d_a_tern_2bit, d_b_tern_2bit,
                            d_alpha_r, d_signs_in, accum->d_tile_look,
                            O, I, eff_rs, r_target, r0, c_rows
                        );
                    }
                    scar_atls_quantize_or_wake_a_row_kernel<<<1u, 64u, 0, stream>>>(
                        accum->d_tile_look, d_a_tern_2bit + (size_t)r_target * i_q, I, r_target
                    );

                    /* 2. Fit B[:, r_target] on R^{(-r_target)} @ A[r_target, :]^T and update d_alpha_r[r_target] */
                    for (int r0 = 0; r0 < O; r0 += tile_rows) {
                        int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
                        scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                            codes_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                            accum->d_tile_w, O, I, eff_rs, r_fast, r0, c_rows, 0
                        );
                        scar_atls_rank_bproj_tile_kernel<<<c_rows, 64, 0, stream>>>(
                            accum->d_tile_w, d_codes_u8, d_a_tern_2bit, d_b_tern_2bit,
                            d_alpha_r, d_signs_in, d_bproj_col,
                            O, I, eff_rs, r_target, r0, c_rows
                        );
                    }
                    scar_atls_rank_quant_b_and_alpha_kernel<<<1u, 256u, 0, stream>>>(
                        d_bproj_col, d_a_tern_2bit + (size_t)r_target * i_q,
                        d_b_tern_2bit, d_alpha_r, O, I, eff_rs, r_target
                    );
                }
            }

            /* 3. Fit shared scalar gamma_scar on total Rank-r_s ternary residual B @ A */
            ce = cudaMemsetAsync(accum->d_scalars, 0, 4 * sizeof(float), stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
            for (int r0 = 0; r0 < O; r0 += tile_rows) {
                int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
                scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                    codes_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                    d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                    accum->d_tile_w, O, I, eff_rs, r_fast, r0, c_rows, 0
                );
                scar_atls_accum_gamma_ls_kernel<<<c_rows, 64, 0, stream>>>(
                    accum->d_tile_w, d_codes_u8, d_a_tern_2bit, d_b_tern_2bit,
                    d_signs_in, accum->d_scalars, O, I, eff_rs, r0, c_rows
                );
            }
        }

        const float* d_tau_gamma_new = nullptr;
        if (d_tau_gamma != nullptr) {
            ce = cudaMemcpyAsync(accum->d_scalars + 4, d_tau_gamma, 2 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
            if (eff_rs > 0) {
                scar_atls_commit_gamma_kernel<<<1, 1, 0, stream>>>(accum->d_scalars + 4, accum->d_scalars, I, eff_rs);
            }
            d_tau_gamma_new = accum->d_scalars + 4;
        }

        /* Keep d_vor intact until the final pass so pass 1 reconstructs exact pre-export W_tot! */
        void* d_vor_recenter = (!flush_to_crystal_only || (p == passes - 1)) ? d_vor : nullptr;
        for (int r0 = 0; r0 < O; r0 += tile_rows) {
            int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
            scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                codes_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                accum->d_tile_w, O, I, eff_rs, r_fast, r0, c_rows, 0
            );
            scar_atls_recenter_vernier_or_crystal_kernel<<<c_rows, 64, 0, stream>>>(
                accum->d_tile_w, d_codes_u8, d_vor_recenter, d_a_tern_2bit, d_b_tern_2bit,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_new, d_e8_flips_counter,
                vernier_bits, O, I, eff_rs, r_fast, r0, c_rows, flush_to_crystal_only
            );
        }
        if (d_tau_gamma != nullptr) {
            ce = cudaMemcpyAsync(d_tau_gamma, accum->d_scalars + 4, 2 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        }
    }
    /* Drain bp_f16 on BOTH mid-training ATLS heal and crystal export (already absorbed into tern + E8 + vor!) */
    if (r_fast > 0 && d_bp_f16) {
        ce = cudaMemsetAsync(d_bp_f16, 0, (size_t)O * (size_t)r_fast * sizeof(__half), stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        /* Live Zero-Sync ap_f16 orthonormal subspace alignment against post-ATLS Vernier residual (0.0-ULP since bp==0!) */
        if (need_ap_new && d_ap_new != nullptr) {
            scar_atls_ap_init_damped_kernel<<<(unsigned)((ap_elems + 255ULL) / 256ULL), 256u, 0, stream>>>(
                d_ap_f16, d_ap_new, ap_elems
            );
            for (int r0 = 0; r0 < O; r0 += tile_rows) {
                int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
                scar_atls_ap_subspace_accum_kernel<<<c_rows, 64u, 0, stream>>>(
                    d_vor, vernier_bits, d_ap_f16, d_ap_new, O, I, r_fast, r0, c_rows
                );
            }
            scar_atls_ap_mgs2_commit_f16_kernel<<<1u, 256u, 0, stream>>>(
                d_ap_new, d_ap_f16, r_fast, I
            );
        }
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        rc = -((int)ce);
    }

cleanup:
    if (tmp_atls_alloc) {
        cudaError_t fe = scar_cuda_free_async(tmp_atls_alloc, stream);
        if (rc == 0 && fe != cudaSuccess) rc = -((int)fe);
    }
    return rc;
}

int cuda_uvv_step_local_tiled(
    ScarStreamingE8Accum* accum,
    const float* d_x,
    const float* d_dy,
    uint8_t* d_codes_u8,
    void* d_vor,
    void* d_mom_q,
    __half* d_mom_sc_f16,
    float* d_cov_blocks,
    const float* d_cum_cov_blocks,
    __half* d_row_act_ema_f16,
    uint8_t* d_a_tern_2bit,
    uint8_t* d_b_tern_2bit,
    __half* d_bp_f16,
    __half* d_ap_f16,
    const float* d_signs_in,
    float* d_tau_gamma,
    uint32_t* d_e8_flips_counter,
    uint32_t vernier_bits,
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    uint64_t step_count,
    float lr,
    int do_heal_atls,
    cudaStream_t stream,
    const uint32_t* d_active_rows,
    int dy_already_scaled,
    float* d_ext_work,
    size_t ext_work_floats,
    float* d_ext_x_rot,
    size_t ext_x_rot_floats
) {
    if (!accum || N <= 0 || O <= 0 || I <= 0 || !(lr > 0.0f)) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int n_blk = I >> 6;
    /* 1. Update Block-64 input covariance EMA directly in d_cov_blocks (0.95 * d_cov + 0.05 * batch_cov)! */
    scar_uvv_batch_cov64_kernel<<<n_blk, 256, 0, stream>>>(d_x, d_cov_blocks, N, I, 0.05f, d_active_rows);
    SCAR_CUDA_CHECK(cudaGetLastError());

    rc = cuda_block64_cholesky_solve_k64(d_cov_blocks, accum->d_prec_mats, n_blk, 0.015f, 1.0f, stream);
    if (rc != 0) return rc;

    const float* null_mats_ptr = nullptr;
    if (d_cum_cov_blocks) {
        rc = cuda_block64_cholesky_solve_k64(d_cum_cov_blocks, accum->d_null_mats, n_blk, 0.05f, 0.05f, stream);
        if (rc != 0) return rc;
        null_mats_ptr = accum->d_null_mats;
    }

    /* 2. Zero device scalar accumulators: d_scalars[0] = g_tau, d_scalars[1] = g_gam, d_scalars[8..63] = tile frob */
    SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_scalars, 0, 64 * sizeof(float), stream));

    int has_tern = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? 1 : 0;
    if (has_tern && (size_t)N > (SIZE_MAX / sizeof(float)) / 64ULL) return -2;
    size_t tern_proj_floats = has_tern ? (2ULL * (size_t)N * 32ULL) : 0ULL;

    /* Select wide arena-backed tile scratch (up to 512 rows, <= 16 NS tiles <= 56 frob slots) while preserving
     * standalone ScarStreamingE8Accum::workspace_bytes < 4.5 MiB when d_ext_work == nullptr! */
    float* d_tile_grad_eff = accum->d_tile_grad;
    float* d_tile_w_eff    = accum->d_tile_w;
    float* d_tile_look_eff = accum->d_tile_look;
    float* d_ns_bmat_eff   = accum->d_ns_bmat;
    float* d_xa_tern_buf   = nullptr;
    float* d_dyb_tern_buf  = nullptr;

    int tile_rows = (int)accum->tile_rows;
    if (tile_rows < 1) tile_rows = 1;
    size_t tile_cap_floats = (size_t)tile_rows * (size_t)accum->max_in_features;

    if (d_ext_work != nullptr && ext_work_floats > 0ULL) {
        int max_tr = (O >= 4096) ? 512 : 256;
        int o_rnd32 = (O + 31) & ~31;
        if (o_rnd32 < max_tr) max_tr = o_rnd32;
        if (max_tr < 32) max_tr = 32;
        if (max_tr > 512) max_tr = 512;
        int chosen_tr = 0;
        for (int cand = max_tr; cand >= 32; cand -= 32) {
            size_t ns_fl = (size_t)(cand >> 5) * 1024ULL;
            size_t tb_fl = (size_t)cand * (size_t)I;
            if (tb_fl <= (SIZE_MAX - ns_fl - tern_proj_floats) / 3ULL &&
                ext_work_floats >= 3ULL * tb_fl + ns_fl + tern_proj_floats) {
                chosen_tr = cand;
                break;
            }
        }
        if (chosen_tr > tile_rows) {
            size_t off_e = 0ULL;
            size_t tb_fl = (size_t)chosen_tr * (size_t)I;
            size_t ns_fl = (size_t)(chosen_tr >> 5) * 1024ULL;
            d_tile_grad_eff = d_ext_work + off_e; off_e += tb_fl;
            d_tile_w_eff    = d_ext_work + off_e; off_e += tb_fl;
            d_tile_look_eff = d_ext_work + off_e; off_e += tb_fl;
            d_ns_bmat_eff   = d_ext_work + off_e; off_e += ns_fl;
            if (has_tern) {
                d_xa_tern_buf  = d_ext_work + off_e; off_e += (size_t)N * 32ULL;
                d_dyb_tern_buf = d_ext_work + off_e; off_e += (size_t)N * 32ULL;
            }
            tile_rows = chosen_tr;
            tile_cap_floats = tb_fl;
        } else if (has_tern && ext_work_floats >= tern_proj_floats) {
            d_xa_tern_buf  = d_ext_work;
            d_dyb_tern_buf = d_ext_work + (size_t)N * 32ULL;
        }
    }

    for (int r0 = 0; r0 < O; r0 += tile_rows) {
        int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
        int n_ns_tiles = (c_rows + 31) / 32;

        dim3 grid_g((unsigned)((I + 31) / 32), (unsigned)((c_rows + 31) / 32), 1u);
        scar_uvv_tile_grad_gemm_kernel<<<grid_g, 128, 0, stream>>>(
            d_x, d_dy, d_tile_grad_eff, N, O, I, r0, c_rows, d_active_rows, dy_already_scaled
        );

        scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
            d_codes_u8, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma,
            d_tile_w_eff, O, I, r_s, r_fast, r0, c_rows, 1
        );

        SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_scalars + 8, 0, (size_t)n_ns_tiles * sizeof(float), stream));
        scar_uvv_whiten_and_mom_kernel<<<c_rows, 64, 0, stream>>>(
            d_tile_grad_eff, d_tile_w_eff, accum->d_prec_mats,
            d_mom_q, d_mom_sc_f16, d_row_act_ema_f16,
            d_tile_look_eff, accum->d_scalars + 8, accum->d_scalars + 0,
            vernier_bits, O, I, r0, c_rows, d_active_rows
        );

        /* Batched Multi-Tile 5-Step Quintic Newton-Schulz across all n_ns_tiles in parallel! */
        float* d_ns_dir = d_tile_look_eff;
        float* d_w_new  = d_tile_grad_eff;
        if (c_rows >= 2) {
            scar_ns_tile_fro_norm_kernel<<<c_rows, 128, 0, stream>>>(
                d_tile_look_eff, accum->d_scalars + 8, c_rows, I
            );
            unsigned i_tiles_ap = (unsigned)(((uint64_t)(unsigned)I + 63ULL) / 64ULL);
            unsigned gy_ap = (i_tiles_ap > 65535u) ? 65535u : i_tiles_ap;
            dim3 grid_ap((unsigned)n_ns_tiles, gy_ap, 1u);
            float* cur_ns = d_tile_look_eff;
            float* alt_ns = d_tile_grad_eff;
            for (int it = 0; it < 5; ++it) {
                scar_ns_tile32_gram_bmat_kernel<<<(unsigned)n_ns_tiles, 256, 0, stream>>>(
                    cur_ns, d_ns_bmat_eff, c_rows, I
                );
                scar_ns_tile32_apply_kernel<<<grid_ap, 256, 0, stream>>>(
                    cur_ns, d_ns_bmat_eff, alt_ns, c_rows, I
                );
                float* tmp = cur_ns; cur_ns = alt_ns; alt_ns = tmp;
            }
            SCAR_CUDA_CHECK(cudaGetLastError());
            /* After 5 (odd) steps, orthogonalized update is in d_tile_grad_eff; use d_tile_look_eff for d_w_new! */
            d_ns_dir = d_tile_grad_eff;
            d_w_new  = d_tile_look_eff;
        }

        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_w_new, d_tile_w_eff, (size_t)c_rows * (size_t)I * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (vernier_bits == 0u) {
            float lr_l8_vel = fminf(0.35f, 3.5f * lr);
            scar_l8_velocity_retract_kernel<<<c_rows, 64, 0, stream>>>(
                d_w_new, d_ns_dir, null_mats_ptr, d_mom_q, d_mom_sc_f16,
                O, I, r0, c_rows, lr_l8_vel, d_active_rows
            );
        } else {
            scar_muon_geodesic_retract_kernel<<<c_rows, 128, 0, stream>>>(
                d_w_new, d_ns_dir, null_mats_ptr, c_rows, I, lr, d_active_rows, 1
            );
        }

        float fast_blend = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? 0.25f : 0.0f;
        float* d_free_tile = (d_w_new == d_tile_look_eff) ? d_tile_grad_eff : d_tile_look_eff;
        scar_uvv_commit_vernier_crystal_kernel<<<c_rows, 64, 0, stream>>>(
            d_tile_w_eff, d_w_new,
            d_codes_u8, d_vor, d_bp_f16, d_ap_f16, d_signs_in,
            d_e8_flips_counter, vernier_bits, O, I, r_fast, r0, c_rows,
            step_count, fast_blend, d_active_rows,
            d_mom_q, d_mom_sc_f16, d_free_tile, lr
        );
    }

    int do_step_tern = has_tern;
    int has_gam_grad = 0;
    if (do_step_tern) {
        has_gam_grad = 1;
        size_t i_q = (size_t)scar_ternary_row_bytes((uint32_t)I);
        size_t r_q = (size_t)scar_ternary_row_bytes((uint32_t)r_s);
        size_t ni_floats = (size_t)N * (size_t)I;

        float* d_x_rot_async = nullptr;
        float* d_tern_proj_async = nullptr;
        uint8_t* d_a_snap_async = nullptr;
        float* gb_buf_async = nullptr;
        auto cleanup_tern = [&](cudaError_t primary_err) -> int {
            if (gb_buf_async) {
                cudaError_t fe = scar_cuda_free_async(gb_buf_async, stream);
                if (primary_err == cudaSuccess) primary_err = fe;
            }
            if (d_a_snap_async) {
                cudaError_t fe = scar_cuda_free_async(d_a_snap_async, stream);
                if (primary_err == cudaSuccess) primary_err = fe;
            }
            if (d_tern_proj_async) {
                cudaError_t fe = scar_cuda_free_async(d_tern_proj_async, stream);
                if (primary_err == cudaSuccess) primary_err = fe;
            }
            if (d_x_rot_async) {
                cudaError_t fe = scar_cuda_free_async(d_x_rot_async, stream);
                if (primary_err == cudaSuccess) primary_err = fe;
            }
            return (primary_err != cudaSuccess) ? -((int)primary_err) : 0;
        };

        float* d_x_rot_tern = d_ext_x_rot;
        if (!d_x_rot_tern || ext_x_rot_floats < ni_floats) {
            cudaError_t ae = scar_cuda_malloc_async((void**)&d_x_rot_async, ni_floats * sizeof(float), stream);
            if (ae != cudaSuccess) return cleanup_tern(ae);
            d_x_rot_tern = d_x_rot_async;
        }
        if (!d_xa_tern_buf || !d_dyb_tern_buf) {
            cudaError_t ae = scar_cuda_malloc_async((void**)&d_tern_proj_async, tern_proj_floats * sizeof(float), stream);
            if (ae != cudaSuccess) return cleanup_tern(ae);
            d_xa_tern_buf  = d_tern_proj_async;
            d_dyb_tern_buf = d_tern_proj_async + (size_t)N * 32ULL;
        }

        /* Step T0: Pre-rotate X -> X_rot [n_act, I] once for both XA & ga! */
        size_t total_blks_rot = (size_t)N * (size_t)(I >> 6);
        uint32_t gx_rot = (total_blks_rot > 2147483647ULL) ? 2147483647u : (uint32_t)total_blks_rot;
        scar_uvv_tern_prep_xrot_kernel<<<gx_rot, 64, 0, stream>>>(
            d_x, d_signs_in, d_x_rot_tern, N, I, d_active_rows
        );
        cudaError_t te = cudaGetLastError();
        if (te != cudaSuccess) return cleanup_tern(te);

        int max_r_chunk = (tile_rows < 32) ? tile_rows : 32;
        if (max_r_chunk < 1) max_r_chunk = 1;
        unsigned grid_m_tern = (unsigned)(((uint64_t)(unsigned)N + 31ULL) / 32ULL);
        unsigned gx_ga_tern  = (unsigned)(((uint64_t)(unsigned)I + 31ULL) / 32ULL);

        float* gb_buf = d_tile_look_eff;
        size_t b_tile_sz = tile_cap_floats / (size_t)r_s;
        if (b_tile_sz > (size_t)O) b_tile_sz = (size_t)O;
        int b_tile_rows = (int)b_tile_sz;
        if (b_tile_rows < 1) {
            b_tile_rows = 1;
            te = scar_cuda_malloc_async((void**)&gb_buf_async, (size_t)r_s * sizeof(float), stream);
            if (te != cudaSuccess) return cleanup_tern(te);
            gb_buf = gb_buf_async;
        }

        if (r_s <= max_r_chunk) {
            /* Fast single-chunk path (r_s <= min(32, tile_rows)): XA computed once from A_pre, 0 snapshot copy! */
            scar_uvv_tern_proj_xa_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                d_x_rot_tern, d_a_tern_2bit, d_xa_tern_buf, N, I, 0, r_s, d_active_rows
            );
            scar_uvv_tern_proj_dyb_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                d_dy, d_b_tern_2bit, d_dyb_tern_buf, N, O, r_s, 0, r_s, d_active_rows
            );
            uint64_t tot_gd = (uint64_t)(unsigned)N * (uint64_t)(unsigned)r_s;
            uint32_t gx_gd = (tot_gd > 65536ULL) ? 256u : (uint32_t)((tot_gd + 255ULL) / 256ULL);
            if (gx_gd < 1u) gx_gd = 1u;
            scar_uvv_tern_gamma_dot_kernel<<<gx_gd, 256, 0, stream>>>(
                d_xa_tern_buf, d_dyb_tern_buf, accum->d_scalars + 1,
                N, I, r_s, r_s, d_active_rows, dy_already_scaled
            );
            scar_uvv_tern_ga_wmma_kernel<<<gx_ga_tern, 128, 0, stream>>>(
                d_dyb_tern_buf, d_x_rot_tern, d_tau_gamma, d_tile_grad_eff,
                N, I, r_s, r_s, d_active_rows, dy_already_scaled
            );
            scar_uvv_apply_rational_c1_ternary_rows_kernel<<<r_s, 64, 0, stream>>>(
                d_a_tern_2bit, d_tile_grad_eff, r_s, I, I, 0,
                step_count + 0xA17EULL, lr, 0.50f, d_active_rows
            );
            for (int o0 = 0; o0 < O; o0 += b_tile_rows) {
                int o_cnt = (o0 + b_tile_rows <= O) ? b_tile_rows : (O - o0);
                unsigned gx_gb = (unsigned)(((uint64_t)(unsigned)o_cnt + 31ULL) / 32ULL);
                scar_uvv_tern_gb_wmma_kernel<<<gx_gb, 128, 0, stream>>>(
                    d_dy, d_xa_tern_buf, d_tau_gamma, gb_buf,
                    N, O, I, r_s, 0, r_s, o0, o_cnt, d_active_rows, dy_already_scaled
                );
                scar_uvv_apply_rational_c1_ternary_rows_kernel<<<o_cnt, 64, 0, stream>>>(
                    d_b_tern_2bit + (size_t)o0 * r_q,
                    gb_buf, o_cnt, r_s, r_s, o0,
                    step_count + 0xB28FULL, lr, 0.50f, d_active_rows
                );
            }
        } else {
            /* Unrestricted multi-chunk path (arbitrary r_s > max_r_chunk): exact A_pre snapshot, 0 atomics! */
            size_t a_bytes = (size_t)r_s * i_q;
            uint8_t* d_a_snap = (uint8_t*)d_tile_w_eff;
            if (a_bytes > tile_cap_floats * sizeof(float)) {
                te = scar_cuda_malloc_async((void**)&d_a_snap_async, a_bytes, stream);
                if (te != cudaSuccess) return cleanup_tern(te);
                d_a_snap = d_a_snap_async;
            }
            te = cudaMemcpyAsync(d_a_snap, d_a_tern_2bit, a_bytes, cudaMemcpyDeviceToDevice, stream);
            if (te != cudaSuccess) return cleanup_tern(te);

            for (int r0_s = 0; r0_s < r_s; r0_s += max_r_chunk) {
                int r_chunk = (r0_s + max_r_chunk <= r_s) ? max_r_chunk : (r_s - r0_s);
                scar_uvv_tern_proj_xa_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                    d_x_rot_tern, d_a_snap, d_xa_tern_buf, N, I, r0_s, r_chunk, d_active_rows
                );
                scar_uvv_tern_proj_dyb_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                    d_dy, d_b_tern_2bit, d_dyb_tern_buf, N, O, r_s, r0_s, r_chunk, d_active_rows
                );
                uint64_t tot_gd = (uint64_t)(unsigned)N * (uint64_t)(unsigned)r_chunk;
                uint32_t gx_gd = (tot_gd > 65536ULL) ? 256u : (uint32_t)((tot_gd + 255ULL) / 256ULL);
                if (gx_gd < 1u) gx_gd = 1u;
                scar_uvv_tern_gamma_dot_kernel<<<gx_gd, 256, 0, stream>>>(
                    d_xa_tern_buf, d_dyb_tern_buf, accum->d_scalars + 1,
                    N, I, r_s, r_chunk, d_active_rows, dy_already_scaled
                );
                scar_uvv_tern_ga_wmma_kernel<<<gx_ga_tern, 128, 0, stream>>>(
                    d_dyb_tern_buf, d_x_rot_tern, d_tau_gamma, d_tile_grad_eff,
                    N, I, r_s, r_chunk, d_active_rows, dy_already_scaled
                );
                scar_uvv_apply_rational_c1_ternary_rows_kernel<<<r_chunk, 64, 0, stream>>>(
                    d_a_tern_2bit + (size_t)r0_s * i_q,
                    d_tile_grad_eff, r_chunk, I, I, r0_s,
                    step_count + 0xA17EULL, lr, 0.50f, d_active_rows
                );
            }
            for (int o0 = 0; o0 < O; o0 += b_tile_rows) {
                int o_cnt = (o0 + b_tile_rows <= O) ? b_tile_rows : (O - o0);
                unsigned gx_gb = (unsigned)(((uint64_t)(unsigned)o_cnt + 31ULL) / 32ULL);
                for (int r0_s = 0; r0_s < r_s; r0_s += max_r_chunk) {
                    int r_chunk = (r0_s + max_r_chunk <= r_s) ? max_r_chunk : (r_s - r0_s);
                    scar_uvv_tern_proj_xa_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                        d_x_rot_tern, d_a_snap, d_xa_tern_buf, N, I, r0_s, r_chunk, d_active_rows
                    );
                    scar_uvv_tern_gb_wmma_kernel<<<gx_gb, 128, 0, stream>>>(
                        d_dy, d_xa_tern_buf, d_tau_gamma, gb_buf,
                        N, O, I, r_s, r0_s, r_chunk, o0, o_cnt, d_active_rows, dy_already_scaled
                    );
                }
                scar_uvv_apply_rational_c1_ternary_rows_kernel<<<o_cnt, 64, 0, stream>>>(
                    d_b_tern_2bit + (size_t)o0 * r_q,
                    gb_buf, o_cnt, r_s, r_s, o0,
                    step_count + 0xB28FULL, lr, 0.50f, d_active_rows
                );
            }
        }
        te = cudaGetLastError();
        int crc = cleanup_tern(te);
        if (crc != 0) return crc;
    }

    if (d_tau_gamma != nullptr) {
        scar_uvv_update_tau_gamma_saddle_kernel<<<1, 1, 0, stream>>>(
            d_tau_gamma, accum->d_scalars + 0, has_gam_grad ? (accum->d_scalars + 1) : nullptr,
            lr, has_gam_grad, d_active_rows
        );
    }

    if (do_heal_atls && vernier_bits != 0u) {
        rc = scar_run_atls_pass_internal(
            accum, d_codes_u8, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma, d_e8_flips_counter,
            O, I, r_s, r_fast, 1, 0, stream
        );
        if (rc != 0) return rc;
    }

    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Accumulate active non-vacuum 8-block energy of W_base_rot = E8 + src_vor + sqrt(I) * (bp @ ap) without [O,I] VRAM.
 * Note: Canonical Gosset E8 LUT (scar_build_canonical_e8_lut256) has ||u||_2^2 = 8.0 -> per-element RMS = 1.000! */
__global__ void scar_uvv_base_energy_kernel(
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const void* __restrict__ d_src_vor,         /* [O, I/2], [O, I], or NULL */
    uint32_t src_vernier_bits,                  /* 0, 4, or 8 */
    const __half* __restrict__ d_bp_f16,        /* [O, r_fast] or NULL */
    const __half* __restrict__ d_ap_f16,        /* [r_fast, I] or NULL */
    float* __restrict__ d_stats_out,            /* [2] {mean_sq_all, act_frac} accumulated atomically */
    int O,
    int I,
    int r_fast
) {
    int go = (int)blockIdx.x;
    if (go >= O || I <= 0) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_sq[2];
    __shared__ double sd_act[2];

    float sqrt_i = sqrtf((float)I);
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    const __half* bp_row = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? (d_bp_f16 + (size_t)go * (size_t)r_fast) : nullptr;
    double row_sq = 0.0;
    double row_act = 0.0;

    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float old_vor = scar_dev_decode_vernier_elem(d_src_vor, src_vernier_bits, (size_t)go, col, I);
        double f_add = 0.0;
        if (bp_row) {
            for (int rf = 0; rf < r_fast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_row[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
        }
        double w_val = (double)c_lut_e8[old_c][col & 7] + (double)old_vor + f_add * (double)sqrt_i;
        double sq_elem = w_val * w_val;
        double blk8_sq = sq_elem;
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 1);
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 2);
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 4);
        if (blk8_sq > 1e-10) {
            row_sq += sq_elem;
            row_act += 1.0;
        }
    }

    row_sq = scar_warp_reduce_sum_f64(row_sq);
    row_act = scar_warp_reduce_sum_f64(row_act);
    if (lane == 0) {
        sd_sq[warp] = row_sq;
        sd_act[warp] = row_act;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_elems = (double)O * (double)I;
        float part_sq = scar_dev_clamp_f64_to_f32((sd_sq[0] + sd_sq[1]) / tot_elems);
        float part_act = scar_dev_clamp_f64_to_f32((sd_act[0] + sd_act[1]) / tot_elems);
        atomicAdd(&d_stats_out[0], part_sq);
        atomicAdd(&d_stats_out[1], part_act);
    }
}

/* Compressive-ONLY overflow safeguard onto canonical 1.000 Gosset E8 shell (alpha <= 1.0f; NEVER amplifies!):
 * Only activates if active non-vacuum 8-block RMS exceeds 1.15 due to large bp_f16 @ ap_f16 overload. */
__global__ void scar_uvv_compute_shell_alpha_kernel(
    const float* __restrict__ d_stats_in,
    float* __restrict__ d_alpha_out,
    float* __restrict__ d_tau_gamma
) {
    if (threadIdx.x != 0) return;
    double mean_sq = (double)scar_dev_sanitize(d_stats_in[0]);
    double act_frac = (double)scar_dev_sanitize(d_stats_in[1]);
    double rms_act = (mean_sq > 0.0 && act_frac > 1e-6) ? sqrt(mean_sq / act_frac) : 0.0;
    float alpha = 1.0f;
    if (d_tau_gamma != nullptr && rms_act > 1.15) {
        float tau = scar_dev_sanitize(d_tau_gamma[0]);
        if (fabsf(tau) > 1e-6f) {
            double a_d = 1.00 / rms_act; /* strictly < 1.0 */
            double min_a = fmax(0.25, fabs((double)tau) / 16.0);
            if (min_a < 1.0) {
                if (a_d < min_a) a_d = min_a;
                if (a_d > 1.0)   a_d = 1.0;
                float tau_new = scar_dev_clamp_finite((float)((double)tau / a_d), -16.0f, 16.0f);
                if (fabsf(tau_new) > 1e-6f) {
                    alpha = (float)((double)tau / (double)tau_new);
                    d_tau_gamma[0] = tau_new;
                }
            }
        }
    }
    d_alpha_out[0] = alpha;
}

/* Lossless 1-step fold of UVV(8,16) fast scar bp_f16 @ ap_f16 + src_vor into E8 crystal + dst_vor! */
__global__ void scar_uvv_fold_fast_scar_kernel(
    uint8_t* __restrict__ d_codes_u8,           /* [O, I/8] */
    const void* d_src_vor,                      /* [O, I/2] or [O, I] or NULL (may alias d_dst_vor) */
    uint32_t src_vernier_bits,                  /* 0, 4 or 8 */
    void* d_dst_vor,                            /* [O, I/2] or [O, I] or NULL (may alias d_src_vor) */
    uint32_t dst_vernier_bits,                  /* 0, 4 or 8 */
    const __half* __restrict__ d_bp_f16,        /* [O, r_fast] or NULL */
    const __half* __restrict__ d_ap_f16,        /* [r_fast, I] or NULL */
    uint32_t* __restrict__ d_flips_counter,
    int O,
    int I,
    int r_fast,
    uint64_t step_seed,
    const float* __restrict__ d_alpha_ptr = nullptr
) {
    (void)step_seed;
    int go = (int)blockIdx.x;
    if (go >= O) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float s_wrot[64];
    __shared__ uint8_t s_new_c[8];
    __shared__ int8_t s_qnew[64];

    float alpha = d_alpha_ptr ? scar_dev_sanitize(d_alpha_ptr[0]) : 1.0f;
    if (!(alpha > 0.0f)) alpha = 1.0f;
    float sqrt_i = sqrtf((float)I);
    float v_del = (dst_vernier_bits == 4u) ? SCAR_VORONOI_DELTA_4BIT : SCAR_VORONOI_DELTA_8BIT;
    int q_lo = (dst_vernier_bits == 4u) ? -8 : -128;
    int q_hi = (dst_vernier_bits == 4u) ?  7 :  127;
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    const __half* bp_row = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? (d_bp_f16 + (size_t)go * (size_t)r_fast) : nullptr;
    uint32_t row_flips = 0u;
    bool identity_pass = (bp_row == nullptr && d_src_vor == d_dst_vor &&
                          src_vernier_bits == dst_vernier_bits && fabsf(alpha - 1.0f) <= 1e-6f);
    bool use_joint_4bit = (dst_vernier_bits == 4u && !identity_pass);

    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float old_vor = scar_dev_decode_vernier_elem(d_src_vor, src_vernier_bits, (size_t)go, col, I);
        double f_add = 0.0;
        if (bp_row) {
            for (int rf = 0; rf < r_fast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_row[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
        }
        float w_target = scar_dev_clamp_f64_to_f32((double)alpha * ((double)c_lut_e8[old_c][col & 7] + (double)old_vor + f_add * (double)sqrt_i));
        s_wrot[tid] = w_target;
        __syncthreads();

        if (tid < 8) {
            int g_byte = (b64 << 3) + tid;
            uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            uint8_t best_code = prev_code;
            if (!identity_pass) {
                if (use_joint_4bit) {
                    double best_d2 = 0.0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float rem_k = s_wrot[(tid << 3) + k] - c_lut_e8[prev_code][k];
                        int qk = scar_dev_quant_clamped_rn(rem_k / SCAR_VORONOI_DELTA_4BIT, -8, 7);
                        double err_k = (double)rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                        best_d2 += err_k * err_k;
                    }
                    if (best_d2 > 1e-12) {
                        #pragma unroll 1
                        for (int c = 0; c < 256; ++c) {
                            double d2 = 0.0;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float rem_k = s_wrot[(tid << 3) + k] - c_lut_e8[c][k];
                                int qk = scar_dev_quant_clamped_rn(rem_k / SCAR_VORONOI_DELTA_4BIT, -8, 7);
                                double err_k = (double)rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                                d2 += err_k * err_k;
                            }
                            if (d2 + 1e-12 < best_d2) {
                                best_d2 = d2;
                                best_code = (uint8_t)c;
                            }
                        }
                    }
                } else {
                    best_code = scar_dev_encode_e8_lut_f64(&s_wrot[tid << 3], 0, 0u);
                }
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code;
                if (best_code != prev_code) row_flips += 1u;
            }
            s_new_c[tid] = best_code;
        }
        __syncthreads();

        uint8_t new_c = s_new_c[tid >> 3];
        if (!identity_pass && d_dst_vor && (dst_vernier_bits == 4u || dst_vernier_bits == 8u)) {
            float rem = w_target - c_lut_e8[new_c][col & 7];
            int q_final = scar_dev_quant_clamped_rn(rem / v_del, q_lo, q_hi);
            s_qnew[tid] = (int8_t)q_final;
        }
        __syncthreads();

        if (!identity_pass && d_dst_vor) {
            if (dst_vernier_bits == 4u) {
                if (tid < 32) {
                    uint8_t* v_u8 = (uint8_t*)d_dst_vor + (size_t)go * (size_t)(I >> 1) + (size_t)(b64 << 5);
                    v_u8[tid] = scar_pack_s4_pair(s_qnew[2 * tid], s_qnew[2 * tid + 1]);
                }
            } else if (dst_vernier_bits == 8u) {
                int8_t* v_i8 = (int8_t*)d_dst_vor + (size_t)go * (size_t)I + (size_t)(b64 << 6);
                v_i8[tid] = s_qnew[tid];
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int m = 16; m >= 1; m >>= 1) {
            row_flips += __shfl_xor_sync(SCAR_FULL_WARP_MASK, row_flips, m);
        }
        if (tid == 0 && row_flips > 0u && d_flips_counter) {
            atomicAdd(d_flips_counter, row_flips);
        }
    }
}

int cuda_uvv_fold_fast_scar_into_vernier(
    ScarStreamingE8Accum* accum,
    uint8_t* d_codes_u8,
    void* d_vor,
    uint32_t vernier_bits,
    __half* d_bp_f16,
    const __half* d_ap_f16,
    uint32_t* d_e8_flips_counter,
    int O,
    int I,
    int r_fast,
    uint64_t step_seed,
    cudaStream_t stream,
    float* d_tau_gamma,
    const void* d_src_vor,
    uint32_t src_vernier_bits
) {
    bool has_fast = (r_fast > 0 && d_bp_f16 != nullptr && d_ap_f16 != nullptr);
    if (O <= 0 || I <= 0 || !has_fast) return 0;
    if ((I & 63) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    const void* eff_src_vor = (src_vernier_bits != 0xFFFFFFFFu || d_src_vor != nullptr) ? d_src_vor : d_vor;
    uint32_t eff_src_bits = (src_vernier_bits != 0xFFFFFFFFu) ? src_vernier_bits : vernier_bits;

    const float* d_alpha_ptr = nullptr;
    if (accum != nullptr && d_tau_gamma != nullptr && accum->d_scalars != nullptr) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_scalars + 2, 0, 3 * sizeof(float), stream));
        scar_uvv_base_energy_kernel<<<O, 64, 0, stream>>>(
            d_codes_u8, eff_src_vor, eff_src_bits, d_bp_f16, d_ap_f16,
            accum->d_scalars + 2, O, I, r_fast
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        scar_uvv_compute_shell_alpha_kernel<<<1, 1, 0, stream>>>(
            accum->d_scalars + 2, accum->d_scalars + 4, d_tau_gamma
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        d_alpha_ptr = accum->d_scalars + 4;
    }

    scar_uvv_fold_fast_scar_kernel<<<O, 64, 0, stream>>>(
        d_codes_u8, eff_src_vor, eff_src_bits, d_vor, vernier_bits, d_bp_f16, d_ap_f16,
        d_e8_flips_counter, O, I, r_fast, step_seed, d_alpha_ptr
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_bp_f16, 0, (size_t)O * (size_t)r_fast * sizeof(__half), stream));
    return 0;
}

int cuda_uvv_flush_and_heal_crystal_only(
    ScarStreamingE8Accum* accum,
    uint8_t* d_codes_u8,
    void* d_vor,
    uint32_t vernier_bits,
    uint8_t* d_a_tern_2bit,
    uint8_t* d_b_tern_2bit,
    __half* d_bp_f16,
    __half* d_ap_f16,
    const __half* d_row_act_ema_f16,
    const float* d_signs_in,
    float* d_tau_gamma,
    uint32_t* d_e8_flips_counter,
    int O,
    int I,
    int r_s,
    int r_fast,
    int atls_iters,
    cudaStream_t stream
) {
    (void)d_row_act_ema_f16;
    if (!accum || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;

    /* Absorb unclipped (d_vor + bp_f16 @ ap_f16) directly into (A_tern, B_tern, gamma_scar) + Gosset E8
     * over 2 true-W_tot ATLS passes without premature 8-bit clipping or tau_base distortion! */
    if (eff_rs > 0 && atls_iters > 0) {
        int n_it = (atls_iters < 4) ? 4 : atls_iters;
        rc = scar_run_atls_pass_internal(
            accum, d_codes_u8, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma, d_e8_flips_counter,
            O, I, eff_rs, eff_rf, n_it, 1, stream
        );
        if (rc != 0) return rc;
    } else {
        int tile_rows = (int)accum->tile_rows;
        if (tile_rows < 1) tile_rows = 1;
        for (int r0 = 0; r0 < O; r0 += tile_rows) {
            int c_rows = (r0 + tile_rows <= O) ? tile_rows : (O - r0);
            scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                d_codes_u8, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma,
                accum->d_tile_w, O, I, eff_rs, eff_rf, r0, c_rows, 0
            );
            scar_atls_recenter_vernier_or_crystal_kernel<<<c_rows, 64, 0, stream>>>(
                accum->d_tile_w, d_codes_u8, d_vor, d_a_tern_2bit, d_b_tern_2bit,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma, d_e8_flips_counter,
                vernier_bits, O, I, eff_rs, eff_rf, r0, c_rows, 1
            );
        }
        if (eff_rf > 0) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_bp_f16, 0, (size_t)O * (size_t)eff_rf * sizeof(__half), stream));
        }
    }

    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Elastic Gear Shift: 0-bit (L8 Pure Crystal) <-> 4-bit <-> 8-bit Vernier & Momentum Re-encoding! */
__global__ void scar_uvv_switch_gear_kernel(
    const void* __restrict__ d_old_vor,
    uint32_t old_bits,
    void* __restrict__ d_new_vor,
    const void* __restrict__ d_old_mom_q,
    const __half* __restrict__ d_old_mom_sc,
    void* __restrict__ d_new_mom_q,
    __half* __restrict__ d_new_mom_sc,
    uint32_t new_bits,
    int O,
    int I,
    uint64_t step_seed,
    uint8_t* __restrict__ d_codes_u8 = nullptr,
    const float* __restrict__ d_signs_in = nullptr,
    uint32_t* __restrict__ d_flips_counter = nullptr,
    const __half* __restrict__ d_old_bp_f16 = nullptr,
    const __half* __restrict__ d_old_ap_f16 = nullptr,
    int old_rfast = 0
) {
    (void)step_seed;
    int go = (int)blockIdx.x;
    if (go >= O) return;
    int tid = (int)threadIdx.x; /* 64 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem64[64];
    __shared__ float s_wrot[64];
    __shared__ uint8_t s_new_c[8];
    __shared__ int8_t s_vor64[64];
    __shared__ int8_t s_mom64[64];
    __shared__ float s_amax[2];

    float new_del = (new_bits == 4u) ? SCAR_VORONOI_DELTA_4BIT : SCAR_VORONOI_DELTA_8BIT;
    int v_lo = (new_bits == 4u) ? -8 : -128;
    int v_hi = (new_bits == 4u) ?  7 : ((d_codes_u8 == nullptr) ? 112 : 127);
    int m_lo = (new_bits == 4u) ? -8 : -127;
    int m_hi = (new_bits == 4u) ?  7 :  127;
    int n_blk = I >> 6;
    int i_bytes = I >> 3;
    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    const __half* bp_row = (old_rfast > 0 && d_old_bp_f16 != nullptr && d_old_ap_f16 != nullptr)
                               ? (d_old_bp_f16 + (size_t)go * (size_t)old_rfast)
                               : nullptr;
    uint32_t row_flips = 0u;

    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float r_rot = scar_dev_decode_vernier_elem(d_old_vor, old_bits, (size_t)go, col, I);
        if (bp_row != nullptr) {
            double f_add = 0.0;
            for (int rf = 0; rf < old_rfast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_row[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_old_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
            r_rot = scar_dev_clamp_f64_to_f32((double)r_rot + f_add * (double)sqrt_i);
        }
        float rem_std = 0.0f;

        if (new_bits == 0u) {
            /* Snap old_vor into Gosset E8 crystal if d_codes_u8 != nullptr; otherwise pure-phase carry into L8 momentum! */
            if ((old_bits != 0u || bp_row != nullptr) && d_codes_u8 != nullptr) {
                uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
                float w_target = c_lut_e8[old_c][col & 7] + r_rot;
                s_wrot[tid] = w_target;
                __syncthreads();
                if (tid < 8) {
                    int g_byte = (b << 3) + tid;
                    uint8_t prev_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                    uint8_t best_c = scar_dev_encode_e8_lut_f64(&s_wrot[tid << 3], 0, 0u);
                    s_new_c[tid] = best_c;
                    d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
                    if (best_c != prev_c) row_flips += 1u;
                }
                __syncthreads();
                uint8_t nc = s_new_c[tid >> 3];
                float sgn = d_signs_in ? d_signs_in[col] : scar_rademacher_sign(0ULL, col & 63);
                rem_std = scar_dev_fwht64_2stage_smem((w_target - c_lut_e8[nc][col & 7]) * inv_sqrt_i, sgn, tid, smem64, 1);
            } else if (old_bits != 0u || bp_row != nullptr) {
                float sgn = d_signs_in ? d_signs_in[col] : scar_rademacher_sign(0ULL, col & 63);
                rem_std = scar_dev_fwht64_2stage_smem(r_rot * inv_sqrt_i, sgn, tid, smem64, 1);
            }
            s_vor64[tid] = 0;
        } else if (old_bits > new_bits && new_bits == 4u && d_codes_u8 != nullptr) {
            /* Exact Joint (Gosset E8 + 4-bit Vernier) Minkowskian Lattice Min-MSE Projection!
             * Evaluates prev_c first so 4->8->4 roundtrips stay 0-ULP bit-exact with 0 flips,
             * while trained 8->4 downshifts unlock phase-interleaved E8 + 0.16*Z_4^8 cosets. */
            uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
            float w_target = c_lut_e8[old_c][col & 7] + r_rot;
            s_wrot[tid] = w_target;
            __syncthreads();
            if (tid < 8) {
                int g_byte = (b << 3) + tid;
                uint8_t prev_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                uint8_t best_c = prev_c;
                double best_d2 = 0.0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float rem_k = s_wrot[(tid << 3) + k] - c_lut_e8[prev_c][k];
                    int qk = scar_dev_quant_clamped_rn(rem_k / SCAR_VORONOI_DELTA_4BIT, -8, 7);
                    double err_k = (double)rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                    best_d2 += err_k * err_k;
                }
                if (best_d2 > 1e-12) {
                    for (int c = 0; c < 256; ++c) {
                        double d2 = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float rem_k = s_wrot[(tid << 3) + k] - c_lut_e8[c][k];
                            int qk = scar_dev_quant_clamped_rn(rem_k / SCAR_VORONOI_DELTA_4BIT, -8, 7);
                            double err_k = (double)rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                            d2 += err_k * err_k;
                        }
                        if (d2 + 1e-12 < best_d2) {
                            best_d2 = d2;
                            best_c = (uint8_t)c;
                        }
                    }
                }
                s_new_c[tid] = best_c;
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
                if (best_c != prev_c) row_flips += 1u;
            }
            __syncthreads();
            uint8_t nc = s_new_c[tid >> 3];
            int q_v = scar_dev_quant_clamped_rn((w_target - c_lut_e8[nc][col & 7]) / new_del, v_lo, v_hi);
            s_vor64[tid] = (int8_t)q_v;
        } else {
            /* Euclidean minimum-MSE lattice projection (0-ULP on 0->4/8 and 4->8) */
            int q_v = scar_dev_quant_clamped_rn(r_rot / new_del, v_lo, v_hi);
            s_vor64[tid] = (int8_t)q_v;
        }

        /* 2. Convert Momentum Block-64 */
        float sc_o = d_old_mom_sc ? scar_dev_sanitize(__half2float(d_old_mom_sc[(size_t)go * (size_t)n_blk + (size_t)b])) : 0.0f;
        float m_val = 0.0f;
        if (d_old_mom_q) {
            if (old_bits == 4u) {
                const uint8_t* mq = (const uint8_t*)d_old_mom_q + (size_t)go * (size_t)(I >> 1);
                m_val = (float)scar_unpack_s4_nibble(mq[col >> 1], col & 1) * sc_o;
            } else {
                const int8_t* mq = (const int8_t*)d_old_mom_q + (size_t)go * (size_t)I;
                m_val = (float)mq[col] * sc_o;
            }
        }
        if ((old_bits != 0u || bp_row != nullptr) && new_bits == 0u) {
            float carry_m = (old_bits == 0u) ? m_val : (-0.10f * m_val);
            m_val = scar_dev_clamp_finite(rem_std + carry_m, -2.0f, 2.0f);
        } else if (old_bits == 0u && new_bits != 0u) {
            m_val = -m_val;
        }

        float wav = scar_warp_reduce_max(fabsf(m_val));
        if (lane == 0) s_amax[warp] = wav;
        __syncthreads();
        float bmax = fmaxf(s_amax[0], s_amax[1]);
        float q_div = (new_bits == 4u) ? 7.0f : 127.0f;
        float sc_n = (bmax > 1e-12f) ? fminf(bmax / q_div, 65504.0f) : 0.0f;
        if (tid == 0 && d_new_mom_sc != nullptr) {
            d_new_mom_sc[(size_t)go * (size_t)n_blk + (size_t)b] = __float2half(sc_n);
        }
        int q_m = (sc_n > 0.0f) ? scar_dev_quant_clamped_rn(m_val / sc_n, m_lo, m_hi) : 0;
        s_mom64[tid] = (int8_t)q_m;
        __syncthreads();

        if (new_bits == 4u) {
            if (tid < 32) {
                if (d_new_vor) {
                    ((uint8_t*)d_new_vor)[(size_t)go * (size_t)(I >> 1) + (size_t)(b << 5) + (size_t)tid] =
                        scar_pack_s4_pair(s_vor64[2 * tid], s_vor64[2 * tid + 1]);
                }
                if (d_new_mom_q) {
                    ((uint8_t*)d_new_mom_q)[(size_t)go * (size_t)(I >> 1) + (size_t)(b << 5) + (size_t)tid] =
                        scar_pack_s4_pair(s_mom64[2 * tid], s_mom64[2 * tid + 1]);
                }
            }
        } else {
            if (new_bits == 8u && d_new_vor) {
                ((int8_t*)d_new_vor)[(size_t)go * (size_t)I + (size_t)(b << 6) + (size_t)tid] = s_vor64[tid];
            }
            if (d_new_mom_q) {
                ((int8_t*)d_new_mom_q)[(size_t)go * (size_t)I + (size_t)(b << 6) + (size_t)tid] = s_mom64[tid];
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int m = 16; m >= 1; m >>= 1) {
            row_flips += __shfl_xor_sync(SCAR_FULL_WARP_MASK, row_flips, m);
        }
        if (tid == 0 && row_flips > 0u && d_flips_counter) {
            atomicAdd(d_flips_counter, row_flips);
        }
    }
}

int cuda_uvv_switch_gear_buffers(
    const void* d_old_vor,
    uint32_t old_bits,
    void* d_new_vor,
    const void* d_old_mom_q,
    const __half* d_old_mom_sc,
    void* d_new_mom_q,
    __half* d_new_mom_sc,
    uint32_t new_bits,
    int O,
    int I,
    uint64_t step_seed,
    cudaStream_t stream,
    uint8_t* d_codes_u8,
    const float* d_signs_in,
    uint32_t* d_e8_flips_counter,
    const __half* d_old_bp_f16,
    const __half* d_old_ap_f16,
    int old_rfast
) {
    if (O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 ||
        (old_bits != 0u && old_bits != 4u && old_bits != 8u) ||
        (new_bits != 0u && new_bits != 4u && new_bits != 8u)) {
        return -2;
    }
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;
    scar_uvv_switch_gear_kernel<<<O, 64, 0, stream>>>(
        d_old_vor, old_bits, d_new_vor,
        d_old_mom_q, d_old_mom_sc, d_new_mom_q, d_new_mom_sc,
        new_bits, O, I, step_seed, d_codes_u8, d_signs_in, d_e8_flips_counter,
        d_old_bp_f16, d_old_ap_f16, old_rfast
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

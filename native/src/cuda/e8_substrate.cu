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

/* Single 8 KiB FP32 + 4 KiB 0.0-ULP FP16 (packed uint4, 16B-aligned) Gosset E8 LUTs in constant memory */
static __constant__ float c_lut_e8[256][8];
static __constant__ uint4 c_lut_e8_h16[256];
/* Wave 7A-4: Compile-time exact IEEE binary16 pair constants for canonical E8-MultiShell dyadic multipliers
 * {0.50f -> 0x3800, 0.8125f -> 0x3A80, 1.125f -> 0x3C80, 1.625f -> 0x3E80} (zero branch, zero float->half2!) */
static __constant__ const uint32_t c_e8_ms_h2[4] = {
    0x38003800u, 0x3A803A80u, 0x3C803C80u, 0x3E803E80u
};
static std::atomic<uint32_t> g_e8_lut_state[32];
static cudaEvent_t g_e8_lut_events[32];
static std::mutex g_e8_lut_mu;
static std::once_flag g_e8_lut_host_once;
static float g_e8_host_lut[256][8];
static uint4 g_e8_host_lut_h16[256];

static int scar_cuda_ensure_e8_lut_initialized_on_stream(cudaStream_t stream) {
    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 32 && g_e8_lut_state[dev].load(std::memory_order_acquire) == 2u) {
        return 0;
    }

    std::call_once(g_e8_lut_host_once, []() {
        scar_build_canonical_e8_lut256(g_e8_host_lut);
        for (int c = 0; c < 256; ++c) {
            uint16_t h[8];
            for (int j = 0; j < 8; ++j) {
                h[j] = scar_f32_to_f16_bits(g_e8_host_lut[c][j]);
            }
            g_e8_host_lut_h16[c].x = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
            g_e8_host_lut_h16[c].y = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
            g_e8_host_lut_h16[c].z = (uint32_t)h[4] | ((uint32_t)h[5] << 16);
            g_e8_host_lut_h16[c].w = (uint32_t)h[6] | ((uint32_t)h[7] << 16);
        }
    });

    std::lock_guard<std::mutex> lock(g_e8_lut_mu);
    if (dev < 0 || dev >= 32) {
        SCAR_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lut_e8, g_e8_host_lut, sizeof(g_e8_host_lut), 0, cudaMemcpyHostToDevice, stream));
        SCAR_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lut_e8_h16, g_e8_host_lut_h16, sizeof(g_e8_host_lut_h16), 0, cudaMemcpyHostToDevice, stream));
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
    SCAR_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lut_e8_h16, g_e8_host_lut_h16, sizeof(g_e8_host_lut_h16), 0, cudaMemcpyHostToDevice, stream));
    SCAR_CUDA_CHECK(cudaEventRecord(g_e8_lut_events[dev], stream));
    g_e8_lut_state[dev].store(1u, std::memory_order_release);
    return 0;
}

int scar_cuda_ensure_e8_lut_initialized(void) {
    return scar_cuda_ensure_e8_lut_initialized_on_stream(0);
}

int scar_cuda_ensure_e8_lut_ready_for_capture(cudaStream_t stream) {
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;
    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 32) {
        SCAR_CUDA_CHECK(cudaStreamSynchronize(stream));
        return 0;
    }
    if (g_e8_lut_state[dev].load(std::memory_order_acquire) == 2u) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_e8_lut_mu);
    if (g_e8_lut_state[dev].load(std::memory_order_acquire) == 1u && g_e8_lut_events[dev] != nullptr) {
        SCAR_CUDA_CHECK(cudaEventSynchronize(g_e8_lut_events[dev]));
        g_e8_lut_state[dev].store(2u, std::memory_order_release);
    }
    return 0;
}

int scar_streaming_e8_accum_init(ScarStreamingE8Accum* acc, uint32_t max_in_features) {
    if (!acc) return -1;
    memset(acc, 0, sizeof(*acc));
    if (max_in_features > 0x3FFFFFFFu) {
        return -2;
    }
    uint32_t max_I = (max_in_features < 64u) ? 64u : (uint32_t)SCAR_ALIGN64((size_t)max_in_features);
    uint32_t max_n_blk = max_I / 64u;

    /* Exact budget at max_I <= 6144 stays strictly < 4.50 MiB (tile_rows=16 at 6144 -> 4.133 MiB),
     * while scaling proportionally for d_model > 2048 (max_I > 6144) on CUDA 80GB! */
    size_t cov_bytes     = (size_t)max_n_blk * 64ULL * 64ULL * sizeof(float);
    size_t ns_bmat_bytes = 2048ULL * sizeof(float);
    size_t scalars_bytes = SCAR_ALIGN64((size_t)SCAR_UVV_SCALARS_COUNT * sizeof(float));
    size_t rscale_bytes  = (size_t)SCAR_UVV_EXT_TILE_ROWS_MAX * sizeof(float);

    size_t tile_rows = 32ULL;
    size_t tile_bytes = tile_rows * (size_t)max_I * sizeof(float);
    if (3ULL * tile_bytes + 2ULL * cov_bytes + ns_bmat_bytes + scalars_bytes + rscale_bytes >= SCAR_MAX_STREAM_WORKSPACE_BYTES) {
        tile_rows = 16ULL;
        tile_bytes = tile_rows * (size_t)max_I * sizeof(float);
    }
    size_t total = 3ULL * tile_bytes + 2ULL * cov_bytes + ns_bmat_bytes + scalars_bytes + rscale_bytes;
    uint8_t* raw = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc((void**)&raw, total));
    cudaError_t ce = cudaMemset(raw, 0, total);
    if (ce != cudaSuccess) {
        cudaFree(raw);
        return -((int)ce);
    }

    size_t off = 0;
    acc->d_tile_grad  = (float*)(raw + off); off += tile_bytes;
    acc->d_tile_w     = (float*)(raw + off); off += tile_bytes;
    acc->d_tile_look  = (float*)(raw + off); off += tile_bytes;
    acc->d_prec_mats  = (float*)(raw + off); off += cov_bytes;
    acc->d_null_mats  = (float*)(raw + off); off += cov_bytes;
    acc->d_ns_bmat    = (float*)(raw + off); off += ns_bmat_bytes;
    acc->d_scalars    = (float*)(raw + off); off += scalars_bytes;
    acc->d_row_scales = (float*)(raw + off);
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

struct ScarAtlsWsLayout {
    size_t o_codes;
    size_t o_shells;
    size_t o_a;
    size_t o_b;
    size_t o_bproj;
    size_t o_alpha;
    size_t o_ap;
    size_t total_bytes;
};

static int scar_atls_compute_ws_layout(
    uint32_t O,
    uint32_t I,
    uint32_t r_s,
    uint32_t r_fast,
    int need_codes,
    int need_ap_new,
    ScarAtlsWsLayout* out
) {
    if (out == nullptr || O == 0u || I == 0u || (I & 63u) != 0u) return -1;
    memset(out, 0, sizeof(*out));
    ScarCudaArenaBuilder ab;
    if (need_codes) {
        size_t c_bytes = ab.mul_sz((size_t)O, (size_t)(I >> 3));
        size_t s_bytes = ab.mul_sz(ab.mul_sz((size_t)O, (size_t)(I >> 6)), sizeof(uint16_t));
        out->o_codes  = ab.push_bytes(c_bytes);
        out->o_shells = ab.push_bytes(s_bytes);
    }
    if (r_s > 0u) {
        size_t i_q = (size_t)scar_ternary_row_bytes(I);
        size_t r_q = (size_t)scar_ternary_row_bytes(r_s);
        out->o_a     = ab.push_bytes(ab.mul_sz((size_t)r_s, i_q));
        out->o_b     = ab.push_bytes(ab.mul_sz((size_t)O, r_q));
        out->o_bproj = ab.push_bytes(ab.mul_sz((size_t)O, sizeof(float)));
        out->o_alpha = ab.push_bytes(ab.mul_sz((size_t)r_s, sizeof(float)));
    }
    if (need_ap_new && r_fast > 0u && r_fast <= 32u) {
        size_t ap_elems = ab.mul_sz((size_t)r_fast, (size_t)I);
        out->o_ap = ab.push_bytes(ab.mul_sz(ap_elems, sizeof(float)));
    }
    if (ab.ovf) return -2;
    out->total_bytes = ab.off;
    return 0;
}

size_t scar_streaming_e8_accum_atls_ws_bytes(uint32_t O, uint32_t I, uint32_t r_s, uint32_t r_fast) {
    if (O == 0u || I == 0u || (I & 63u) != 0u) return 0u;
    ScarAtlsWsLayout lay;
    int need_ap = (r_fast > 0u && r_fast <= 32u) ? 1 : 0;
    if (scar_atls_compute_ws_layout(O, I, r_s, r_fast, 1, need_ap, &lay) != 0) {
        return SIZE_MAX;
    }
    return lay.total_bytes;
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

    #pragma unroll 1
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
SCAR_DEV double scar_dev_e8_lut_score_f64(const double x_reg[8], int c, double* out_half_n2) {
    if (x_reg == nullptr || c < 0 || c >= 256) {
        if (out_half_n2 != nullptr) *out_half_n2 = 0.0;
        return 0.0;
    }
    double dot = 0.0;
    double n2  = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double raw = x_reg[k];
        double xk  = scar_isfinite_f64(raw)
            ? fmin(fmax(raw, -(double)FLT_MAX), (double)FLT_MAX)
            : ((raw > 0.0) ? (double)FLT_MAX : ((raw < 0.0) ? -(double)FLT_MAX : 0.0));
        double u   = (double)c_lut_e8[c][k];
        dot += xk * u;
        n2  += u * u;
    }
    double half_n2 = 0.5 * n2;
    if (out_half_n2 != nullptr) *out_half_n2 = half_n2;
    return dot - half_n2;
}

SCAR_DEV int scar_dev_is_exact_legacy_h8_241(const float x8[8]) {
    double d2_241 = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double dk = (double)scar_dev_sanitize(x8[k]) - (double)c_lut_e8[241][k];
        d2_241 += dk * dk;
    }
    return (d2_241 <= 1e-12) ? 1 : 0;
}

SCAR_DEV uint8_t scar_dev_encode_e8_lut_f64(const float* x8, int prefer_old, uint8_t old_c, int sym_h8 = 1) {
    float x_f[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x_f[k] = scar_dev_sanitize(x8[k]);
    }
    if (sym_h8 != 0 && prefer_old != 0 && old_c == 241u && scar_dev_is_exact_legacy_h8_241(x_f)) {
        return 241u;
    }
    uint8_t best_c = scar_core_conway_sloane_encode_vec8_ex(x_f, sym_h8);
    if (!prefer_old || best_c == old_c || (sym_h8 != 0 && old_c == 241u)) {
        return best_c;
    }
    double x_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x_reg[k] = (double)x_f[k];
    }
    double old_half_n2 = 0.0, cand_half_n2 = 0.0;
    double old_score   = scar_dev_e8_lut_score_f64(x_reg, (int)old_c, &old_half_n2);
    double cand_score  = scar_dev_e8_lut_score_f64(x_reg, (int)best_c, &cand_half_n2);
    if (cand_score > old_score + 1e-12 ||
        (cand_score == old_score && fabs(cand_score) > 1e16 && cand_half_n2 + 1e-12 < old_half_n2)) {
        return best_c;
    }
    return old_c;
}

/* Law-6 pure-.shared octad loader -> canonical O(8) fast FP32 Conway-Sloane E8 encoder
 * (with automatic 0-mismatch exact FP64 fallback for extremes & near-ties; 64x ALU on L4/T4!).
 * Wave 6A (V1.2): sym_h8=1 skips asymmetric code 241 (+1.5*h0) in training while preserving exact
 * zero-residual legacy checkpoints (prev_code == 241 && d2_241 <= 1e-12). */
SCAR_DEV uint8_t scar_dev_encode_e8_smem_octad(const float s_wrot[64], int oct, int sym_h8 = 1, uint8_t prev_code = 0u) {
    float x8[8];
    int base = oct << 3;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x8[k] = s_wrot[base + k];
    }
    if (sym_h8 != 0 && prev_code == 241u && scar_dev_is_exact_legacy_h8_241(x8)) {
        return 241u;
    }
    return scar_core_conway_sloane_encode_vec8_fast_f32_ex(x8, sym_h8);
}

/* Law-6 pure-.shared octad loader -> canonical O(8) Gosset E8-MultiShell encoder (codes <= 240u, shells 0..3).
 * Falls back cleanly to single-shell scar_dev_encode_e8_smem_octad ONLY when has_shells == false (legacy unit tests). */
SCAR_DEV uint8_t scar_dev_encode_e8_ms_smem_octad(
    const float s_wrot[64],
    int oct,
    bool has_shells,
    uint8_t prev_code,
    uint8_t* out_sh2
) {
    if (!has_shells) {
        if (out_sh2) *out_sh2 = 0u;
        return scar_dev_encode_e8_smem_octad(s_wrot, oct, 1, prev_code);
    }
    float x8[8];
    int base = oct << 3;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x8[k] = s_wrot[base + k];
    }
    uint8_t sh2 = 0u;
    uint8_t code = scar_core_conway_sloane_encode_vec8_ms_fast_f32(x8, &sh2);
    if (out_sh2) *out_sh2 = (code != 0u) ? sh2 : 0u;
    return code;
}

/* scar_dev_quant_clamped_rn is defined canonically in scar_cuda_common.cuh */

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
        d_codes[idx8] = scar_dev_encode_e8_lut_f64(d_w_rot + (idx8 << 3), 0, 0u, 0);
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
    int n_act = scar_dev_clamp_active_rows(N_p_max, d_N_p_ptr);
    if (n >= n_act) return;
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

    const float* hw = d_h_world + (size_t)n * (size_t)row_stride_floats;
    double nrm2 = 0.0;
    for (uint32_t c = (uint32_t)tid; c < d_world; c += 64u) {
        float v = scar_dev_sanitize(hw[c]);
        nrm2 += (double)v * (double)v;
    }
    double tot_n2 = scar_dev_coop64_reduce_sum_f64(nrm2, warp, lane);
    double inv_n = scar_unit_inv_norm_f64(tot_n2);
    if (inv_n == 0.0 || d_world == 0u) {
        if (tid == 0) {
            d_top_buckets_out[(size_t)n * 2ULL + 0ULL] = -1;
            d_top_buckets_out[(size_t)n * 2ULL + 1ULL] = -1;
        }
        return;
    }

    uint32_t ng8 = d_world >> 3;
    float inv_sqrt_dw = rsqrtf((float)d_world);
    int b0 = -1, b1 = -1;
    float s0 = -FLT_MAX, s1 = -FLT_MAX;

    /* Outer loop over 64-bucket batches, inner loop over 512-channel SMEM tiles (supports arbitrary d_world!) */
    #pragma unroll 1
    for (uint32_t b_base = 0u; b_base < num_buckets; b_base += 64u) {
        uint32_t b = b_base + (uint32_t)tid;
        bool active_b = (b < num_buckets) &&
                        !(require_room && d_bucket_counts != nullptr && d_bucket_counts[b] >= max_leaf_cap);
        float acc = 0.0f;

        #pragma unroll 1
        for (uint32_t c0 = 0u; c0 < d_world; c0 += 512u) {
            uint32_t chunk = (c0 + 512u <= d_world) ? 512u : (d_world - c0);
            if ((d_world & 63u) == 0u) {
                uint32_t n_sb = chunk >> 6;
                #pragma unroll 1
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

/* Single-source 2^E row dynamic-range policy (> 1e30f capped to e_raw-100, < 1e-15f full upshift) */
SCAR_DEV void scar_dev_row_amax_2e_policy(
    float amax,
    float* out_s1,
    float* out_s2,
    int* out_e_exp,
    int* out_is_z,
    bool* out_need_scale
) {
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
        if (is_z) e_exp = 0;
        need_scale = (!is_z && e_exp != 0);
    }
    if (out_s1) *out_s1 = s1;
    if (out_s2) *out_s2 = s2;
    if (out_e_exp) *out_e_exp = need_scale ? e_exp : 0;
    if (out_is_z) *out_is_z = is_z;
    if (out_need_scale) *out_need_scale = need_scale;
}

/* Single-source row-norm clamp (> 1e30) + Frobenius tile accumulation (Threads=64 or 128, pure .shared) */
template <int Threads>
SCAR_DEV void scar_dev_row_sq_clamp_and_accum_tile(
    float* l_row,
    int D,
    double look_sq,
    float* d_frob_sq_tile,
    int tile_idx,
    int tid,
    int warp,
    int lane
) {
    static_assert(Threads == 64 || Threads == 128, "Threads must be 64 or 128");
    double row_sq_d = 0.0;
    if constexpr (Threads == 64) {
        row_sq_d = scar_dev_coop64_reduce_sum_f64(look_sq, warp, lane);
    } else {
        row_sq_d = scar_dev_coop128_reduce_sum_f64(look_sq, warp, lane);
    }
    double inv_rs = scar_cap_inv_norm_f64(row_sq_d, 1e30);
    if (inv_rs < 1.0) {
        for (int c = tid; c < D; c += Threads) {
            l_row[c] = (float)((double)l_row[c] * inv_rs);
        }
        row_sq_d = 1.0;
    }
    if (tid == 0) {
        float row_sq = (float)fmin(fmax(row_sq_d, 0.0), 0.01 * (double)FLT_MAX);
        atomicAdd(&d_frob_sq_tile[tile_idx], row_sq);
    }
}

/* Single-source Block-64 INT4/INT8 momentum element unpack */
SCAR_DEV float scar_dev_unpack_mom_elem(
    const void* d_mom_q,
    const __half* d_mom_sc,
    uint32_t bits,
    size_t go,
    int b,
    int n_blk,
    int col,
    int I
) {
    if (!d_mom_q || !d_mom_sc) return 0.0f;
    float sc = scar_dev_sanitize(__half2float(d_mom_sc[go * (size_t)n_blk + (size_t)b]));
    if (bits == 4u) {
        const uint8_t* mq = (const uint8_t*)d_mom_q + go * (size_t)(I >> 1);
        return (float)scar_unpack_s4_nibble(mq[col >> 1], col & 1) * sc;
    }
    const int8_t* mq = (const int8_t*)d_mom_q + go * (size_t)I;
    return (float)mq[col] * sc;
}

/* Single-source warp-0 E8 flip counter reduction & atomic commit */
SCAR_DEV void scar_dev_warp0_accum_flips(uint32_t flips, int tid, uint32_t* d_flips_counter) {
    if (tid < 32) {
        flips = scar_warp_reduce_sum_u32(flips);
        if (tid == 0 && flips > 0u && d_flips_counter) {
            atomicAdd(d_flips_counter, flips);
        }
    }
}

/* Unified exact 2-slice FP16 Dekker dynamic range ceiling (2^22 = 4,194,304):
 * Guarantees every non-zero K=32 slice has sl_amax_scaled >= 2^-22 -> max quantization error 2^-36
 * -> worst-case relative error <= 2^-14 = 6.10e-5 (< 1e-4) even under 100% vacuum 0x00 on all other slices! */
#define SCAR_E8_PREPACK_RANGE_MAX 4194304.0

static inline uint32_t* scar_e8_any_ext_ptr(uint8_t* d_row_flags, int N) {
    return (N >= 2) ? (uint32_t*)(void*)(d_row_flags + (((size_t)N + 3ULL) & ~3ULL)) : nullptr;
}

/* Law-6-pure scalar 4-way (max, min_nz, any_nz) reducer shared by fwd_prep and bwd_prep. */
SCAR_DEV void scar_dev_e8_reduce4_max_min_nz(
    float m0, float m1, float m2, float m3,
    float n0, float n1, float n2, float n3,
    uint8_t z0, uint8_t z1, uint8_t z2, uint8_t z3,
    float* out_amax,
    float* out_min_nz,
    bool* out_any_nz
) {
    const float ms[4]   = {m0, m1, m2, m3};
    const float ns[4]   = {n0, n1, n2, n3};
    const uint8_t zs[4] = {z0, z1, z2, z3};
    float amax = 0.0f;
    float min_nz = 0.0f;
    bool any_nz = false;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (ms[k] > amax) amax = ms[k];
        if (zs[k] != 0u) {
            if (!any_nz || ns[k] < min_nz) {
                min_nz = ns[k];
                any_nz = true;
            }
        }
    }
    *out_amax   = amax;
    *out_min_nz = min_nz;
    *out_any_nz = any_nz;
}

/* Single-source M5.11 row prepack-vs-ext 2^E policy shared by fwd_prep and bwd_prep. */
SCAR_DEV void scar_dev_e8_classify_row_2e_policy(
    float amax,
    float min_nz,
    bool any_nz,
    double range_thresh,
    bool emit_ext_atomic,
    uint32_t* d_any_ext,
    float* out_s1,
    float* out_s2,
    int* out_e_exp,
    int* out_is_z,
    bool* out_need_scale,
    bool* out_can_prepack,
    uint8_t* out_rflags
) {
    float s1 = 1.0f, s2 = 1.0f;
    int e_exp = 0, is_z = 1;
    bool need_scale = false;
    bool can_prepack = false;
    uint8_t rflags = SCAR_E8_ROW_FLAG_ZERO;

    if (any_nz && amax > 0.0f) {
        if ((double)min_nz * range_thresh >= (double)amax) {
            float inv1 = 1.0f, inv2 = 1.0f;
            scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
            if (!is_z) {
                need_scale = (e_exp != 0);
                can_prepack = true;
                rflags = SCAR_E8_ROW_FLAG_PREPACKED;
            } else {
                e_exp = 0;
            }
        } else {
            scar_dev_row_amax_2e_policy(amax, &s1, &s2, &e_exp, &is_z, &need_scale);
            rflags = is_z ? SCAR_E8_ROW_FLAG_ZERO : 0u;
            if (emit_ext_atomic && !is_z && d_any_ext != nullptr) {
                atomicOr(d_any_ext, 1u);
            }
        }
    }
    if (out_s1)          *out_s1          = s1;
    if (out_s2)          *out_s2          = s2;
    if (out_e_exp)       *out_e_exp       = e_exp;
    if (out_is_z)        *out_is_z        = is_z;
    if (out_need_scale)  *out_need_scale  = need_scale;
    if (out_can_prepack) *out_can_prepack = can_prepack;
    if (out_rflags)      *out_rflags      = rflags;
}

/* Single-source aligned 128-bit load of pre-packed octad (8x hi16 + 8x lo16 = 32B) from x_rot_buf. */
SCAR_DEV void scar_dev_load_prepack_octad_u4(
    const float* base_row,
    size_t col_off,
    bool row_valid,
    uint4* out_hi4,
    uint4* out_lo4
) {
    if (!row_valid) {
        *out_hi4 = {0u, 0u, 0u, 0u};
        *out_lo4 = {0u, 0u, 0u, 0u};
        return;
    }
    const uint32_t* p = reinterpret_cast<const uint32_t*>(base_row + col_off);
    if ((((uintptr_t)p) & 15u) == 0u) {
        *out_hi4 = *reinterpret_cast<const uint4*>(p);
        *out_lo4 = *reinterpret_cast<const uint4*>(p + 4);
    } else {
        *out_hi4 = {p[0], p[1], p[2], p[3]};
        *out_lo4 = {p[4], p[5], p[6], p[7]};
    }
}

/* Unpack 1 scalar float32 from an octad-packed (hi8, lo8) row in x_rot_buf. */
SCAR_DEV float scar_dev_unpack_prepack_octad_elem_f32(
    const uint32_t* row_u32,
    size_t col
) {
    const size_t base_u = (col >> 3) << 3;
    const size_t sub    = col & 7u;
    const uint32_t hw   = row_u32[base_u + (sub >> 1)];
    const uint32_t lw   = row_u32[base_u + 4u + (sub >> 1)];
    const uint16_t hi16 = (sub & 1u) ? (uint16_t)(hw >> 16) : (uint16_t)(hw & 0xFFFFu);
    const uint16_t lo16 = (sub & 1u) ? (uint16_t)(lw >> 16) : (uint16_t)(lw & 0xFFFFu);
    return scar_dev_dekker_join_u16_to_f32(hi16, lo16);
}

/*
 * M5.11 Pre-pass: 2^E safe FWHT-64 Rademacher + 1x Verified Dekker Pre-Packing per row!
 * Pass 1 screens row dynamic range across non-zero 64-blocks (min_nz_blk64 * 2^22 >= amax).
 * Pass 2 verifies EVERY post-FWHT-64 32-element K-slice amax in [2^-22, 16.0] (5 warp shuffles,
 * catching exact FWHT-64 slice cancellation and non-unit d_signs!). Rows passing both checks are
 * emitted as octad-packed (hi8, lo8) (4 B/elem = 0 B extra VRAM, rel_err <= 2^-14 < 1e-4); any
 * mixed-scale or cancelled row seamlessly downgrades to exact raw float32 + d_any_ext[0]=1.
 */
__global__ void scar_fwht64_2e_prep_fwd_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_signs,
    float* __restrict__ d_x_rot,
    int32_t* __restrict__ d_row_exp,    /* [N] */
    uint8_t* __restrict__ d_row_flags,  /* [N]: bit0=ZERO, bit1=PREPACKED, bit2=PREPACKED_1SLICE */
    uint32_t* __restrict__ d_any_ext,   /* [1] or NULL when N < 2 */
    int N,
    int I,
    const uint32_t* __restrict__ d_N_active,
    int fast_1slice = 0
) {
    int n = (int)blockIdx.x;
    if (n >= N) return;
    int tid = (int)threadIdx.x; /* 256 threads = 4 groups of 64! */
    if (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) {
        if (tid == 0) {
            d_row_exp[n] = 0;
            d_row_flags[n] = SCAR_E8_ROW_FLAG_ZERO;
        }
        float* yr_z = d_x_rot + (size_t)n * (size_t)I;
        for (int i = tid; i < I; i += 256) yr_z[i] = 0.0f;
        return;
    }
    const float* x_row = d_x + (size_t)n * (size_t)I;
    float* yr_row = d_x_rot + (size_t)n * (size_t)I;
    uint32_t* yr_u32 = reinterpret_cast<uint32_t*>(yr_row);
    uint16_t* yr_u16 = reinterpret_cast<uint16_t*>(yr_row);

    __shared__ float s_x_cache[4096]; /* Wave 7A-4: 16 KiB 1-pass HBM cache for I <= 4096 (scalar select, Law 6 pure!) */
    __shared__ float s_fwht[4][64];
    __shared__ float s_grp_max[4];
    __shared__ float s_grp_min[4];
    __shared__ uint8_t s_grp_nz[4];
    __shared__ uint32_t s_downgrade_w[8];

    const int grp      = tid >> 6;        /* 0..3 */
    const int tid64    = tid & 63;        /* 0..63 */
    const int w_in_grp = (tid >> 5) & 1;  /* 0..1 */
    const int lane     = tid & 31;        /* 0..31 */
    const int n_blk64  = I >> 6;
    const bool use_x_cache = (I <= 4096);

    /* Pass 1: per-64-block amax + row amax + min non-zero block amax (+ 1-pass SMEM cache when I <= 4096!) */
    float lmax = 0.0f;
    float lmin_nz = 0.0f;
    bool lhas_nz = false;
    #pragma unroll 1
    for (int b0 = 0; b0 < n_blk64; b0 += 4) {
        const int b = b0 + grp;
        const int ping = ((b0 >> 2) & 1) << 1;
        float xv_raw = 0.0f;
        if (b < n_blk64) {
            int col = (b << 6) + tid64;
            xv_raw = scar_dev_sanitize(x_row[col]);
            if (use_x_cache) s_x_cache[col] = xv_raw;
        }
        float wmax = scar_warp_reduce_max(fabsf(xv_raw));
        if (lane == 0) s_fwht[grp][ping + w_in_grp] = wmax;
        __syncthreads();
        float blk_amax = fmaxf(s_fwht[grp][ping], s_fwht[grp][ping + 1]);
        if (b < n_blk64) {
            if (blk_amax > lmax) lmax = blk_amax;
            if (blk_amax > 0.0f && (!lhas_nz || blk_amax < lmin_nz)) {
                lmin_nz = blk_amax;
                lhas_nz = true;
            }
        }
    }
    __syncthreads();
    if (tid64 == 0) {
        s_grp_max[grp] = lmax;
        s_grp_min[grp] = lmin_nz;
        s_grp_nz[grp]  = lhas_nz ? 1u : 0u;
    }
    if (tid < 8) s_downgrade_w[tid] = 0u;
    __syncthreads();

    float amax = 0.0f, min_nz_blk = 0.0f;
    bool any_nz = false;
    scar_dev_e8_reduce4_max_min_nz(
        s_grp_max[0], s_grp_max[1], s_grp_max[2], s_grp_max[3],
        s_grp_min[0], s_grp_min[1], s_grp_min[2], s_grp_min[3],
        s_grp_nz[0],  s_grp_nz[1],  s_grp_nz[2],  s_grp_nz[3],
        &amax, &min_nz_blk, &any_nz
    );

    const double range_max = (fast_1slice != 0) ? SCAR_FP16_1SLICE_RANGE_MAX : SCAR_E8_PREPACK_RANGE_MAX;
    const float sl_min_floor = 1.0f / (float)range_max;
    float s1 = 1.0f, s2 = 1.0f;
    int e_exp = 0, is_z = 1;
    bool need_scale = false, can_prepack = false;
    uint8_t rflags = SCAR_E8_ROW_FLAG_ZERO;
    scar_dev_e8_classify_row_2e_policy(
        amax, min_nz_blk, any_nz, range_max, (tid == 0), d_any_ext,
        &s1, &s2, &e_exp, &is_z, &need_scale, &can_prepack, &rflags
    );
    if (fast_1slice != 0 && can_prepack) {
        rflags = (uint8_t)(SCAR_E8_ROW_FLAG_PREPACKED | SCAR_E8_ROW_FLAG_PREPACKED_1SLICE);
    }
    if (tid == 0) {
        d_row_exp[n] = e_exp;
        d_row_flags[n] = rflags;
    }

    /* Pass 2: 4 groups of 64 threads run FWHT-64 from SMEM cache (I <= 4096) or HBM, verify every 32-slice
     * post-FWHT amax in [1/range_max, 16.0], and emit dense 1-slice FP16, octad-packed (hi8, lo8), or raw float32. */
    const int lane_base8 = tid64 & 24;         /* 0, 8, 16, 24 within 32-lane warp */
    const int sub8       = tid64 & 7;          /* 0..7 */
    const int pair_idx   = (sub8 & 3) << 1;    /* 0, 2, 4, 6 */
    #pragma unroll 1
    for (int b0 = 0; b0 < n_blk64; b0 += 4) {
        int b = b0 + grp;
        float val = 0.0f;
        float sgn = 1.0f;
        if (b < n_blk64 && !is_z) {
            int col = (b << 6) + tid64;
            float xv = use_x_cache ? s_x_cache[col] : scar_dev_sanitize(x_row[col]);
            val = need_scale ? ((xv * s1) * s2) : xv;
            sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        }
        val = scar_dev_fwht64_2stage_smem(val, sgn, tid64, s_fwht[grp], 0);
        if (b < n_blk64) {
            if (is_z) {
                yr_row[(b << 6) + tid64] = 0.0f;
            } else if (can_prepack) {
                float val_s = scar_dev_sanitize(val);
                /* Exact post-FWHT 32-slice amax check (1 warp == 1 exact K=32 slice; catches cancellation & non-unit signs!) */
                float sl_amax = scar_warp_reduce_max(fabsf(val_s));
                if (lane == 0 && (sl_amax > SCAR_DEKKER_FAST_AMAX_HI_F32 ||
                                  (sl_amax > 0.0f && sl_amax < sl_min_floor))) {
                    s_downgrade_w[tid >> 5] = 1u;
                }
                if (fast_1slice != 0) {
                    yr_u16[(b << 6) + tid64] = __half_as_ushort(__float2half_rn(val_s));
                } else {
                    uint16_t hi16 = 0u, lo16 = 0u;
                    scar_dev_dekker_split_f32_to_u16(val_s, &hi16, &lo16);
                    /* All 32 warp lanes execute __shfl_sync convergently (sm_70+ ITS deadlock-free!) */
                    uint32_t hi_e = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)hi16, lane_base8 + pair_idx);
                    uint32_t hi_o = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)hi16, lane_base8 + pair_idx + 1);
                    uint32_t lo_e = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)lo16, lane_base8 + pair_idx);
                    uint32_t lo_o = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)lo16, lane_base8 + pair_idx + 1);
                    uint32_t packed = (sub8 < 4)
                        ? ((hi_e & 0xFFFFu) | (hi_o << 16))
                        : ((lo_e & 0xFFFFu) | (lo_o << 16));
                    yr_u32[(b << 6) + tid64] = packed;
                }
            } else {
                yr_row[(b << 6) + tid64] = val;
            }
        }
    }

    /* Rare downgrade path (exact FWHT-64 32-slice cancellation below 2^-22 or > 16.0): re-emit exact raw float32! */
    __syncthreads();
    if (can_prepack && ((s_downgrade_w[0] | s_downgrade_w[1] | s_downgrade_w[2] | s_downgrade_w[3] |
                         s_downgrade_w[4] | s_downgrade_w[5] | s_downgrade_w[6] | s_downgrade_w[7]) != 0u)) {
        scar_dev_row_amax_2e_policy(amax, &s1, &s2, &e_exp, &is_z, &need_scale);
        if (tid == 0) {
            d_row_exp[n] = e_exp;
            d_row_flags[n] = is_z ? SCAR_E8_ROW_FLAG_ZERO : 0u;
            if (!is_z && d_any_ext != nullptr) {
                atomicOr(d_any_ext, 1u);
            }
        }
        #pragma unroll 1
        for (int b0 = 0; b0 < n_blk64; b0 += 4) {
            int b = b0 + grp;
            float val = 0.0f;
            float sgn = 1.0f;
            if (b < n_blk64 && !is_z) {
                int col = (b << 6) + tid64;
                float xv = use_x_cache ? s_x_cache[col] : scar_dev_sanitize(x_row[col]);
                val = need_scale ? ((xv * s1) * s2) : xv;
                sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
            }
            val = scar_dev_fwht64_2stage_smem(val, sgn, tid64, s_fwht[grp], 0);
            if (b < n_blk64) {
                yr_row[(b << 6) + tid64] = is_z ? 0.0f : val;
            }
        }
    }
}

/* Compute low-rank projections xa_tern [N, r_s] and xap_fast [N, r_fast] in rotated x_rot space.
 * Wave 7A-4: fuses up to 16 ranks per CTA (gy_lr = 1 for r_tot <= 16 -> 2x less HBM!) + 2-barrier s_red16! */
__global__ void scar_lowrank_proj_fwd_kernel(
    const float* __restrict__ d_x_rot,         /* [N, I] already 2^E scaled (octad-packed if PREPACKED)! */
    const uint8_t* __restrict__ d_row_flags,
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
    int r_base0 = (int)blockIdx.y * 16;
    if (n >= N || r_base0 >= r_tot) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    const uint8_t rflags = d_row_flags[n];
    if (scar_dev_e8_row_is_zero(rflags)) {
        if (tid == 0) {
            for (int r_base = r_base0; r_base < r_tot; r_base += (int)gridDim.y * 16) {
                int r_end = (r_base + 16 < r_tot) ? (r_base + 16) : r_tot;
                for (int r_idx = r_base; r_idx < r_end; ++r_idx) {
                    d_xa_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = 0.0f;
                }
            }
        }
        return;
    }

    const bool is_pre_1s = scar_dev_e8_row_is_prepacked_1slice(rflags);
    const bool is_pre = scar_dev_e8_row_is_prepacked(rflags);
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_red16[4][16];
    const float* xr_row = d_x_rot + (size_t)n * (size_t)I;
    const uint32_t* xr_u32 = reinterpret_cast<const uint32_t*>(xr_row);
    const uint16_t* xr_u16 = reinterpret_cast<const uint16_t*>(xr_row);
    const size_t a_stride = (size_t)scar_ternary_row_bytes((uint32_t)I);

    #pragma unroll 1
    for (int r_base = r_base0; r_base < r_tot; r_base += (int)gridDim.y * 16) {
        int r_cnt = r_tot - r_base;
        if (r_cnt > 16) r_cnt = 16;
        float sum[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum[k] = 0.0f;
        for (int i = tid; i < I; i += 128) {
            float xv = is_pre_1s
                ? __half2float(__ushort_as_half(xr_u16[i]))
                : (is_pre ? scar_dev_unpack_prepack_octad_elem_f32(xr_u32, (size_t)i) : xr_row[i]);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < r_cnt) {
                    int r_idx = r_base + k;
                    if (r_idx < r_s) {
                        const uint8_t* a_row = d_a_tern_2bit + (size_t)r_idx * a_stride;
                        sum[k] += xv * scar_unpack_ternary_elem(a_row, (size_t)i);
                    } else {
                        int rf = r_idx - r_s;
                        float ap_val = scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)i]));
                        sum[k] += xv * ap_val;
                    }
                }
            }
        }
        for (int k = 0; k < r_cnt; ++k) {
            float ws = scar_warp_reduce_sum(sum[k]);
            if (lane == 0) s_red16[warp][k] = ws;
        }
        __syncthreads();
        if (tid < r_cnt) {
            float tot = (s_red16[0][tid] + s_red16[1][tid]) + (s_red16[2][tid] + s_red16[3][tid]);
            d_xa_out[(size_t)n * (size_t)r_tot + (size_t)(r_base + tid)] = scar_dev_sanitize(tot);
        }
        __syncthreads();
    }
}

/* Non-blocking packed 4-bit (32b -> lo32) or 8-bit (64b -> u64) Vernier codeword prefetch.
 * Issued right before Tensor Core HMMA so global Vernier loads overlap with 8x HMMA; fail-closed alignment check! */
SCAR_DEV uint64_t scar_dev_prefetch_e8_vernier_raw(
    const void* d_vor,
    uint32_t vernier_bits,
    size_t go,
    size_t col_abs,
    size_t I,
    bool valid
) {
    if (!valid || vernier_bits == 0u || !d_vor) return 0ULL;
    if (vernier_bits == 4u) {
        const uint8_t* p = (const uint8_t*)d_vor + go * (I >> 1) + (col_abs >> 1);
        if ((((uintptr_t)p) & 3u) == 0u) {
            return (uint64_t)(*reinterpret_cast<const uint32_t*>(p));
        }
        return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24);
    }
    const uint8_t* p = (const uint8_t*)d_vor + go * I + col_abs;
    if ((((uintptr_t)p) & 7u) == 0u) {
        return *reinterpret_cast<const uint64_t*>(p);
    }
    return (uint64_t)p[0]        | ((uint64_t)p[1] << 8)  | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
          ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

/* 0.0-ULP exact FP16 pair FMA: base_e8_h2 + (v0, v1) * delta (multiples of 2^-8 in [-2.5, +2.49609375] are 100% exact in FP16!). */
SCAR_DEV uint32_t scar_dev_hadd_e8_pair_u32(
    uint32_t base_h2_u,
    float v0,
    float v1,
    float delta
) {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __half2 b2;
    memcpy(&b2, &base_h2_u, sizeof(b2));
    __half2 d2 = __float2half2_rn(delta);
    __half2 v2 = __float22half2_rn(make_float2(v0, v1));
    __half2 r2 = __hfma2(v2, d2, b2);
    uint32_t out_u = 0u;
    memcpy(&out_u, &r2, sizeof(out_u));
    return out_u;
#else
    float b0 = __half2float(__ushort_as_half((uint16_t)(base_h2_u & 0xFFFFu)));
    float b1 = __half2float(__ushort_as_half((uint16_t)(base_h2_u >> 16)));
    uint16_t h0 = __half_as_ushort(__float2half_rn(b0 + v0 * delta));
    uint16_t h1 = __half_as_ushort(__float2half_rn(b1 + v1 * delta));
    return (uint32_t)h0 | ((uint32_t)h1 << 16);
#endif
}

/* Wave 7A-4: 0.0-ULP branchless FP16 pair scale from pre-packed c_e8_ms_h2[sh2 & 3u] (zero float->half2!) */
SCAR_DEV uint32_t scar_dev_hmul_e8_pair_u32(
    uint32_t base_h2_u,
    uint32_t mul_h2_u
) {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __half2 b2, m2;
    memcpy(&b2, &base_h2_u, sizeof(b2));
    memcpy(&m2, &mul_h2_u, sizeof(m2));
    __half2 r2 = __hmul2(b2, m2);
    uint32_t out_u = 0u;
    memcpy(&out_u, &r2, sizeof(out_u));
    return out_u;
#else
    float b0 = __half2float(__ushort_as_half((uint16_t)(base_h2_u & 0xFFFFu)));
    float b1 = __half2float(__ushort_as_half((uint16_t)(base_h2_u >> 16)));
    float m0 = __half2float(__ushort_as_half((uint16_t)(mul_h2_u & 0xFFFFu)));
    uint16_t h0 = __half_as_ushort(__float2half_rn(b0 * m0));
    uint16_t h1 = __half_as_ushort(__float2half_rn(b1 * m0));
    return (uint32_t)h0 | ((uint32_t)h1 << 16);
#endif
}

/* Single-source E8-MultiShell + 4/8-bit Vernier 8-element 0.0-ULP FP16 codeword decode packed into 128-bit uint4.
 * Reads 100% from 32-bank SMEM s_e8_h16[256] (0 B extra SMEM!) + branchless c_e8_ms_h2[sh2 & 3u] HMUL2 + HFMA2! */
SCAR_DEV uint4 scar_dev_decode_e8_vernier_cw_h16(
    uint8_t code,
    uint8_t sh2,
    bool has_shells,
    uint64_t vor_raw,
    const uint4 s_e8_h16[256],
    uint32_t vernier_bits,
    bool has_vor
) {
    uint4 base = s_e8_h16[code];
    if (has_shells && code != 0u) {
        uint32_t mul_h2 = c_e8_ms_h2[sh2 & 3u];
        base.x = scar_dev_hmul_e8_pair_u32(base.x, mul_h2);
        base.y = scar_dev_hmul_e8_pair_u32(base.y, mul_h2);
        base.z = scar_dev_hmul_e8_pair_u32(base.z, mul_h2);
        base.w = scar_dev_hmul_e8_pair_u32(base.w, mul_h2);
    }
    if (vernier_bits == 0u || !has_vor) {
        return base;
    }
    uint4 out;
    const uint32_t lo = (uint32_t)(vor_raw & 0xFFFFFFFFULL);
    if (vernier_bits == 4u) {
        uint8_t b0 = (uint8_t)(lo & 0xFFu);
        uint8_t b1 = (uint8_t)((lo >> 8) & 0xFFu);
        uint8_t b2 = (uint8_t)((lo >> 16) & 0xFFu);
        uint8_t b3 = (uint8_t)((lo >> 24) & 0xFFu);
        out.x = scar_dev_hadd_e8_pair_u32(base.x, (float)scar_unpack_s4_nibble(b0, 0), (float)scar_unpack_s4_nibble(b0, 1), SCAR_VORONOI_DELTA_4BIT);
        out.y = scar_dev_hadd_e8_pair_u32(base.y, (float)scar_unpack_s4_nibble(b1, 0), (float)scar_unpack_s4_nibble(b1, 1), SCAR_VORONOI_DELTA_4BIT);
        out.z = scar_dev_hadd_e8_pair_u32(base.z, (float)scar_unpack_s4_nibble(b2, 0), (float)scar_unpack_s4_nibble(b2, 1), SCAR_VORONOI_DELTA_4BIT);
        out.w = scar_dev_hadd_e8_pair_u32(base.w, (float)scar_unpack_s4_nibble(b3, 0), (float)scar_unpack_s4_nibble(b3, 1), SCAR_VORONOI_DELTA_4BIT);
    } else {
        const uint32_t hi = (uint32_t)(vor_raw >> 32);
        float v0 = (float)(int)(int8_t)(uint8_t)(lo & 0xFFu);
        float v1 = (float)(int)(int8_t)(uint8_t)((lo >> 8) & 0xFFu);
        float v2 = (float)(int)(int8_t)(uint8_t)((lo >> 16) & 0xFFu);
        float v3 = (float)(int)(int8_t)(uint8_t)((lo >> 24) & 0xFFu);
        float v4 = (float)(int)(int8_t)(uint8_t)(hi & 0xFFu);
        float v5 = (float)(int)(int8_t)(uint8_t)((hi >> 8) & 0xFFu);
        float v6 = (float)(int)(int8_t)(uint8_t)((hi >> 16) & 0xFFu);
        float v7 = (float)(int)(int8_t)(uint8_t)((hi >> 24) & 0xFFu);
        out.x = scar_dev_hadd_e8_pair_u32(base.x, v0, v1, SCAR_VORONOI_DELTA_8BIT);
        out.y = scar_dev_hadd_e8_pair_u32(base.y, v2, v3, SCAR_VORONOI_DELTA_8BIT);
        out.z = scar_dev_hadd_e8_pair_u32(base.z, v4, v5, SCAR_VORONOI_DELTA_8BIT);
        out.w = scar_dev_hadd_e8_pair_u32(base.w, v6, v7, SCAR_VORONOI_DELTA_8BIT);
    }
    return out;
}

/* Single-source aligned float4 / scalar N-element global load (+ optional bounds & sanitize).
 * Set Sanitize=false for non-blocking LDG.128 prefetch before Tensor Core HMMA (sanitized on Dekker pack).
 * N must be a multiple of 4 (8 for 256-thread 64x64 E8 GEMMs, 16 for 128-thread 32x32 NS Gram). */
template <int N, bool CheckBounds, bool Sanitize = true>
SCAR_DEV void scar_dev_load_sanitized_f32(
    const float* base_row,
    size_t col_off,
    size_t max_cols,
    bool row_valid,
    float out[N]
) {
    static_assert((N > 0) && ((N & 3) == 0), "N must be a positive multiple of 4");
    if (!row_valid || (CheckBounds && col_off >= max_cols)) {
        #pragma unroll
        for (int j = 0; j < N; ++j) out[j] = 0.0f;
        return;
    }
    size_t avail = CheckBounds ? (max_cols - col_off) : (size_t)N;
    const float* src = base_row + col_off;
    bool can_vec4 = (!CheckBounds || avail >= (size_t)N) && ((((uintptr_t)src) & 15u) == 0u);
    if (can_vec4) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        #pragma unroll
        for (int q = 0; q < (N >> 2); ++q) {
            float4 fv = src4[q];
            if constexpr (Sanitize) {
                out[q * 4 + 0] = scar_dev_sanitize(fv.x);
                out[q * 4 + 1] = scar_dev_sanitize(fv.y);
                out[q * 4 + 2] = scar_dev_sanitize(fv.z);
                out[q * 4 + 3] = scar_dev_sanitize(fv.w);
            } else {
                out[q * 4 + 0] = fv.x;
                out[q * 4 + 1] = fv.y;
                out[q * 4 + 2] = fv.z;
                out[q * 4 + 3] = fv.w;
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        if (!CheckBounds || (size_t)j < avail) {
            out[j] = Sanitize ? scar_dev_sanitize(src[j]) : src[j];
        } else {
            out[j] = 0.0f;
        }
    }
}

/* Load 8 elements from x_rot_buf into float[8], transparently unpacking 1-slice or 2-slice pre-packed rows on mixed tiles. */
SCAR_DEV void scar_dev_load_xrot_8_f32(
    const float* base_row,
    size_t col_off,
    size_t i_sz,
    bool row_valid,
    bool row_prepacked,
    float out[8],
    bool row_prepacked_1slice = false
) {
    if (!row_valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = 0.0f;
        return;
    }
    if (row_prepacked_1slice) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(base_row) + col_off;
        if ((((uintptr_t)p16) & 15u) == 0u) {
            uint4 h4 = *reinterpret_cast<const uint4*>(p16);
            const uint32_t hw[4] = {h4.x, h4.y, h4.z, h4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                out[p * 2 + 0] = __half2float(__ushort_as_half((uint16_t)(hw[p] & 0xFFFFu)));
                out[p * 2 + 1] = __half2float(__ushort_as_half((uint16_t)(hw[p] >> 16)));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[j] = __half2float(__ushort_as_half(p16[j]));
            }
        }
        return;
    }
    if (!row_prepacked) {
        scar_dev_load_sanitized_f32<8, false, false>(base_row, col_off, i_sz, true, out);
        return;
    }
    uint4 hi4, lo4;
    scar_dev_load_prepack_octad_u4(base_row, col_off, true, &hi4, &lo4);
    const uint32_t hw[4] = {hi4.x, hi4.y, hi4.z, hi4.w};
    const uint32_t lw[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        out[p * 2 + 0] = scar_dev_dekker_join_u16_to_f32((uint16_t)(hw[p] & 0xFFFFu), (uint16_t)(lw[p] & 0xFFFFu));
        out[p * 2 + 1] = scar_dev_dekker_join_u16_to_f32((uint16_t)(hw[p] >> 16),      (uint16_t)(lw[p] >> 16));
    }
}

/* Decode 1 prefetched E8-MultiShell + Vernier codeword per thread into row-major b_hi[TileN][SCAR_DEKKER_K32_SMEM_LDM] (1x STS.128, 0 bank conflicts). */
template <int TileN = SCAR_DEKKER_TILE_64>
SCAR_DEV void scar_dev_store_b64x32_fwd_h16(
    uint16_t (&dst_b_hi)[TileN][SCAR_DEKKER_K32_SMEM_LDM],
    uint8_t code,
    uint8_t sh2,
    bool has_shells,
    uint64_t vor_raw,
    bool b_valid,
    const uint4 s_e8_h16[256],
    uint32_t vernier_bits,
    bool has_vor,
    int b_ro,
    int b_col_base
) {
    static_assert(TileN == 64 || TileN == 128, "TileN must be 64 or 128");
    uint4 h4 = {0u, 0u, 0u, 0u};
    if (b_valid) h4 = scar_dev_decode_e8_vernier_cw_h16(code, sh2, has_shells, vor_raw, s_e8_h16, vernier_bits, has_vor);
    *reinterpret_cast<uint4*>(&dst_b_hi[b_ro][b_col_base]) = h4;
}

/* Wave 7A-4: Coalesced (c_b = tid & 7, lane_o = tid >> 3) + warp-convergent paired STS.32 transpose into
 * b_hi[64][SCAR_DEKKER_K32_SMEM_LDM] (2x fewer STS instructions, 8x fewer L2 sectors, 0 .local spill!). */
SCAR_DEV void scar_dev_store_b64x32_bwd_h16(
    uint16_t dst_b_hi[SCAR_DEKKER_TILE_64][SCAR_DEKKER_K32_SMEM_LDM],
    uint8_t code,
    uint8_t sh2,
    bool has_shells,
    uint64_t vor_raw,
    bool v_valid,
    const uint4 s_e8_h16[256],
    uint32_t vernier_bits,
    bool has_vor,
    int col_base,
    int lane_o
) {
    uint4 h4 = {0u, 0u, 0u, 0u};
    if (v_valid) h4 = scar_dev_decode_e8_vernier_cw_h16(code, sh2, has_shells, vor_raw, s_e8_h16, vernier_bits, has_vor);
    /* Pair even/odd lane_o at identical c_b via lane^8 (unconditional across all 32 warp lanes — Law 6 ITS!). */
    const int is_odd = lane_o & 1;
    const int lane_o_even = lane_o & ~1;
    const uint32_t send0 = is_odd ? h4.x : h4.z;
    const uint32_t send1 = is_odd ? h4.y : h4.w;
    const uint32_t peer0 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, send0, 8);
    const uint32_t peer1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, send1, 8);
    const uint32_t e01 = is_odd ? peer0 : h4.x;
    const uint32_t o01 = is_odd ? h4.z  : peer0;
    const uint32_t e23 = is_odd ? peer1 : h4.y;
    const uint32_t o23 = is_odd ? h4.w  : peer1;
    const int r_off = col_base + (is_odd << 2);
    *reinterpret_cast<uint32_t*>(&dst_b_hi[r_off + 0][lane_o_even]) = (e01 & 0xFFFFu) | ((o01 & 0xFFFFu) << 16);
    *reinterpret_cast<uint32_t*>(&dst_b_hi[r_off + 1][lane_o_even]) = (e01 >> 16)     | (o01 & 0xFFFF0000u);
    *reinterpret_cast<uint32_t*>(&dst_b_hi[r_off + 2][lane_o_even]) = (e23 & 0xFFFFu) | ((o23 & 0xFFFFu) << 16);
    *reinterpret_cast<uint32_t*>(&dst_b_hi[r_off + 3][lane_o_even]) = (e23 >> 16)     | (o23 & 0xFFFF0000u);
}

/* Post-prefetch exact 2-step 2^E row prescale for 8 raw floats in e8_bwd_dxrot (zero latency stall before HMMA!). */
SCAR_DEV void scar_dev_scale_reg8_2step(
    float v[8],
    int e_dy,
    float s1,
    float s2
) {
    if (e_dy != 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = scar_dev_sanitize((scar_dev_sanitize(v[j]) * s1) * s2);
        }
    }
}

/* Single-source E8 forward epilogue writer (low-rank ternary + fast scar + 2^E row unscale). */
SCAR_DEV void scar_dev_e8_fwd_write_epilogue_elem(
    double y_base_f64,
    double scale_ex,
    size_t gm,
    size_t go,
    size_t out_idx,
    int r_s,
    int r_fast,
    int r_tot,
    int r_q,
    float sc_base,
    float sc_tern,
    float tau,
    const uint8_t* d_b_tern_2bit,
    const __half* d_bp_f16,
    const float* d_xa_proj,
    float* d_y_out
) {
    double y_s = y_base_f64 * (double)sc_base;
    if (r_s > 0 && d_b_tern_2bit && d_xa_proj && sc_tern != 0.0f) {
        const uint8_t* b_row = d_b_tern_2bit + go * (size_t)r_q;
        const float* xa_row = d_xa_proj + gm * (size_t)r_tot;
        float t_sum = 0.0f;
        for (int r = 0; r < r_s; ++r) {
            t_sum += scar_dev_sanitize(xa_row[r]) * scar_unpack_ternary_elem(b_row, (size_t)r);
        }
        if (scar_isfinite_f32(t_sum)) {
            y_s += (double)t_sum * (double)sc_tern;
        } else {
            double t_sum_d = 0.0;
            for (int r = 0; r < r_s; ++r) {
                t_sum_d += (double)scar_dev_sanitize(xa_row[r]) * (double)scar_unpack_ternary_elem(b_row, (size_t)r);
            }
            y_s += t_sum_d * (double)sc_tern;
        }
    }
    if (r_fast > 0 && d_bp_f16 && d_xa_proj && tau != 0.0f) {
        const __half* bp_row = d_bp_f16 + go * (size_t)r_fast;
        const float* xap_row = d_xa_proj + gm * (size_t)r_tot + (size_t)r_s;
        float f_sum = 0.0f;
        for (int rf = 0; rf < r_fast; ++rf) {
            f_sum += scar_dev_sanitize(xap_row[rf]) * scar_dev_sanitize(__half2float(bp_row[rf]));
        }
        if (scar_isfinite_f32(f_sum)) {
            y_s += (double)f_sum * (double)tau;
        } else {
            double f_sum_d = 0.0;
            for (int rf = 0; rf < r_fast; ++rf) {
                f_sum_d += (double)scar_dev_sanitize(xap_row[rf]) * (double)scar_dev_sanitize(__half2float(bp_row[rf]));
            }
            y_s += f_sum_d * (double)tau;
        }
    }
    d_y_out[out_idx] = scar_dev_clamp_f64_to_f32(y_s * scale_ex);
}

/* Single-source Law-6 pure-.shared cooperative 256T epilogue low-rank stager (shared by 64x64 prepack & 128x128 1-slice!). */
template <int TileM, int TileN>
SCAR_DEV bool scar_dev_e8_fwd_stage_epilogue_256t(
    float (&xa_ep)[TileM][SCAR_E8_EPI_XA_LDM],
    uint8_t (&b_u8)[TileN][SCAR_E8_EPI_B_U8_MAX],
    uint16_t (&bp_h)[TileN][SCAR_E8_EPI_MAX_RFAST],
    const float* d_xa_proj,
    const uint8_t* d_row_flags,
    const uint8_t* d_b_tern_2bit,
    const __half* d_bp_f16,
    size_t m0,
    size_t n0,
    size_t n_lim,
    size_t o_sz,
    int r_s,
    int r_fast,
    int r_tot,
    int r_q,
    float sc_tern,
    float tau,
    int tid
) {
    const bool stage_epi = (r_tot > 0 && d_xa_proj != nullptr &&
                            r_s <= SCAR_E8_EPI_MAX_RS &&
                            r_fast <= SCAR_E8_EPI_MAX_RFAST &&
                            r_tot <= SCAR_E8_EPI_MAX_RTOT);
    if (!stage_epi) return false;
    for (int idx = tid; idx < TileM * r_tot; idx += 256) {
        int rm = idx / r_tot;
        int rk = idx - rm * r_tot;
        size_t gm = m0 + (size_t)rm;
        xa_ep[rm][rk] = (gm < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm]))
            ? scar_dev_sanitize(d_xa_proj[gm * (size_t)r_tot + (size_t)rk]) : 0.0f;
    }
    if (r_s > 0 && d_b_tern_2bit != nullptr && sc_tern != 0.0f) {
        for (int idx = tid; idx < TileN * r_q; idx += 256) {
            int cn = idx / r_q;
            int qb = idx - cn * r_q;
            size_t go = n0 + (size_t)cn;
            b_u8[cn][qb] = (go < o_sz) ? d_b_tern_2bit[go * (size_t)r_q + (size_t)qb] : 0u;
        }
    }
    if (r_fast > 0 && d_bp_f16 != nullptr && tau != 0.0f) {
        for (int idx = tid; idx < TileN * r_fast; idx += 256) {
            int cn = idx / r_fast;
            int rf = idx - cn * r_fast;
            size_t go = n0 + (size_t)cn;
            bp_h[cn][rf] = (go < o_sz) ? __half_as_ushort(d_bp_f16[go * (size_t)r_fast + (size_t)rf]) : 0u;
        }
    }
    __syncthreads();
    return true;
}

/* Single-source Law-6 pure-.shared staged E8 forward epilogue writer (shared by 64x64 prepack & 128x128 1-slice!). */
template <int TileM, int TileN>
SCAR_DEV void scar_dev_e8_fwd_write_epilogue_staged_elem(
    double y_base_f64,
    double scale_ex,
    int rm,
    int cn,
    size_t out_idx,
    int r_s,
    int r_fast,
    float sc_base,
    float sc_tern,
    float tau,
    bool has_b_tern,
    bool has_bp_f16,
    const float (&xa_ep)[TileM][SCAR_E8_EPI_XA_LDM],
    const uint8_t (&b_u8)[TileN][SCAR_E8_EPI_B_U8_MAX],
    const uint16_t (&bp_h)[TileN][SCAR_E8_EPI_MAX_RFAST],
    float* d_y_out
) {
    double y_s = y_base_f64 * (double)sc_base;
    if (r_s > 0 && has_b_tern && sc_tern != 0.0f) {
        float t_sum = 0.0f;
        for (int r = 0; r < r_s; ++r) {
            t_sum += xa_ep[rm][r] * scar_unpack_ternary_elem(b_u8[cn], (size_t)r);
        }
        if (scar_isfinite_f32(t_sum)) {
            y_s += (double)t_sum * (double)sc_tern;
        } else {
            double t_sum_d = 0.0;
            for (int r = 0; r < r_s; ++r) {
                t_sum_d += (double)xa_ep[rm][r] * (double)scar_unpack_ternary_elem(b_u8[cn], (size_t)r);
            }
            y_s += t_sum_d * (double)sc_tern;
        }
    }
    if (r_fast > 0 && has_bp_f16 && tau != 0.0f) {
        float f_sum = 0.0f;
        for (int rf = 0; rf < r_fast; ++rf) {
            f_sum += xa_ep[rm][r_s + rf] * scar_dev_sanitize(__half2float(__ushort_as_half(bp_h[cn][rf])));
        }
        if (scar_isfinite_f32(f_sum)) {
            y_s += (double)f_sum * (double)tau;
        } else {
            double f_sum_d = 0.0;
            for (int rf = 0; rf < r_fast; ++rf) {
                f_sum_d += (double)xa_ep[rm][r_s + rf] * (double)scar_dev_sanitize(__half2float(__ushort_as_half(bp_h[cn][rf])));
            }
            y_s += f_sum_d * (double)tau;
        }
    }
    d_y_out[out_idx] = scar_dev_clamp_f64_to_f32(y_s * scale_ex);
}

/*
 * M5.11 Zero-Spill Pre-Packed 2-Stage 64x64x32 E8 + Vernier + 2-Bit Ternary GEMM Forward (2 CTAs/SM!).
 * - Consumes octad-packed (hi8, lo8) from scar_fwht64_2e_prep_fwd_kernel via 2x LDG.128 -> 2x STS.128:
 *   ZERO Dekker packing ALU, ZERO amax shuffles, ZERO ext/reanchor fallback inside the hot K-loop!
 * - 34.51 KiB static SMEM (< 48 KiB Law 6), 0 B stack frame, 0 B register spill at __launch_bounds__(256, 2)!
 * - Skips any tile containing a mixed-scale extreme row (handled seamlessly by exact fallback kernel).
 */
__global__ void __launch_bounds__(256, 2) scar_e8_vernier_ternary_gemm_fwd_prepack_kernel(
    const float* __restrict__ d_x_rot,          /* [N, I] octad-packed (hi8, lo8) on PREPACKED rows */
    const int32_t* __restrict__ d_row_exp,      /* [N] */
    const uint8_t* __restrict__ d_row_flags,    /* [N] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
    const int tid = (int)threadIdx.x; /* 0..255 (8 warps) */
    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_FWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * (size_t)SCAR_DEKKER_TILE_64;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) {
        for (size_t n0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; n0 < o_sz; n0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
            scar_dev_zero_tile_64x64_256t(d_y_out, m0, n0, n_sz, o_sz, o_sz, tid);
        }
        return;
    }
    if (scar_dev_e8_tile64_has_ext(d_row_flags, m0, n_lim, tid)) return;

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);

    __shared__ ScarDekkerWmmaSmem64x64K32Fast sm;
    __shared__ uint4  s_e8_h16[256];
    __shared__ double s_row_scale[64];
    s_e8_h16[tid] = c_lut_e8_h16[tid];
    if (tid < 64) {
        size_t gm_s = m0 + (size_t)tid;
        s_row_scale[tid] = (gm_s < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_s]))
            ? scar_dev_pow2_clamped_f64(d_row_exp[gm_s]) : 0.0;
    }

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;
    int r_tot = r_s + r_fast;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);

    const int a_row = tid >> 2;                     /* 0..63 */
    const size_t a_col0 = (size_t)((tid & 3) * 8);  /* 0, 8, 16, 24 */
    const size_t gm_a = m0 + (size_t)a_row;
    const bool a_row_valid = (gm_a < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_a]));
    const float* x_row_a = a_row_valid ? (d_x_rot + gm_a * i_sz) : nullptr;

    const int b_ro = tid >> 2;
    const int b_cb = tid & 3;
    const int b_col_base = b_cb << 3;
    const size_t n_k = (i_sz + 31ULL) >> 5;
    __syncthreads();

    #pragma unroll 1
    for (size_t n0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; n0 < o_sz; n0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
        ScarDekkerWmmaAcc64x64Fast acc;
        scar_dev_dekker_wmma_64x64_fast_init(acc);

        const size_t go_b = n0 + (size_t)b_ro;
        const bool b_valid = (go_b < o_sz);
        const uint8_t* codes_row_b = b_valid ? (d_codes_u8 + go_b * i_bytes) : nullptr;
        const uint16_t* sh_row_b = (b_valid && has_shells) ? (d_shells_u16 + go_b * i_sh) : nullptr;

        if (n_k > 0u) {
            uint4 hi0, lo0;
            scar_dev_load_prepack_octad_u4(x_row_a, a_col0, a_row_valid, &hi0, &lo0);
            uint8_t c0 = b_valid ? codes_row_b[(size_t)b_cb] : 0u;
            uint8_t sh0 = sh_row_b ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_row_b[0], (uint32_t)b_cb) : 0u;
            uint64_t v0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b, (size_t)b_col_base, i_sz, b_valid);
            *reinterpret_cast<uint4*>(&sm.u.st[0].ab.a_hi[a_row][a_col0]) = hi0;
            *reinterpret_cast<uint4*>(&sm.u.st[0].ab.a_lo[a_row][a_col0]) = lo0;
            scar_dev_store_b64x32_fwd_h16(
                sm.u.st[0].ab.b_hi, c0, sh0, has_shells, v0, b_valid, s_e8_h16, vernier_bits, has_vor, b_ro, b_col_base
            );
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t k_next = (k_idx + 1u) << 5;
            const bool has_next = (k_next < i_sz);

            uint4 hi_n = {0u, 0u, 0u, 0u}, lo_n = {0u, 0u, 0u, 0u};
            uint8_t c_n = 0u, sh_n = 0u;
            uint64_t v_n = 0ULL;
            if (has_next) {
                scar_dev_load_prepack_octad_u4(x_row_a, k_next + a_col0, a_row_valid, &hi_n, &lo_n);
                if (b_valid) c_n = codes_row_b[(k_next >> 3) + (size_t)b_cb];
                if (sh_row_b) sh_n = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_row_b[k_next >> 6], (uint32_t)(((k_next >> 3) & 7ULL) + (size_t)b_cb));
                v_n = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b, k_next + (size_t)b_col_base, i_sz, b_valid);
            }

            scar_dev_dekker_wmma_64x64_fast_step_k32(sm, acc, cur, tid);

            if (has_next) {
                *reinterpret_cast<uint4*>(&sm.u.st[nxt].ab.a_hi[a_row][a_col0]) = hi_n;
                *reinterpret_cast<uint4*>(&sm.u.st[nxt].ab.a_lo[a_row][a_col0]) = lo_n;
                scar_dev_store_b64x32_fwd_h16(
                    sm.u.st[nxt].ab.b_hi, c_n, sh_n, has_shells, v_n, b_valid, s_e8_h16, vernier_bits, has_vor, b_ro, b_col_base
                );
            }
            __syncthreads();
        }

        scar_dev_dekker_wmma_64x64_fast_finalize(sm, acc, tid);

        /* Wave 7A-4: Zero-SMEM (+0 B) epilogue staging in sm.u.epi (64x fewer HBM reads!) */
        const bool stage_epi = scar_dev_e8_fwd_stage_epilogue_256t<64, 64>(
            sm.u.epi.xa_ep, sm.u.epi.b_u8, sm.u.epi.bp_h,
            d_xa_proj, d_row_flags, d_b_tern_2bit, d_bp_f16,
            m0, n0, n_lim, o_sz, r_s, r_fast, r_tot, r_q, sc_tern, tau, tid
        );

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int rm = idx >> 6;
            int cn = idx & 63;
            size_t gm = m0 + (size_t)rm;
            size_t go = n0 + (size_t)cn;
            if (gm >= n_sz || go >= o_sz) continue;
            const size_t out_idx = gm * o_sz + go;
            if (gm >= n_lim || scar_dev_e8_row_is_zero(d_row_flags[gm])) {
                d_y_out[out_idx] = 0.0f;
                continue;
            }
            if (stage_epi) {
                scar_dev_e8_fwd_write_epilogue_staged_elem<64, 64>(
                    (double)scar_dev_sanitize(sm.u.epi.c_acc[rm][cn]), s_row_scale[rm],
                    rm, cn, out_idx, r_s, r_fast, sc_base, sc_tern, tau,
                    (d_b_tern_2bit != nullptr), (d_bp_f16 != nullptr),
                    sm.u.epi.xa_ep, sm.u.epi.b_u8, sm.u.epi.bp_h, d_y_out
                );
            } else {
                scar_dev_e8_fwd_write_epilogue_elem(
                    (double)scar_dev_sanitize(sm.u.epi.c_acc[rm][cn]), s_row_scale[rm],
                    gm, go, out_idx, r_s, r_fast, r_tot, r_q,
                    sc_base, sc_tern, tau, d_b_tern_2bit, d_bp_f16, d_xa_proj, d_y_out
                );
            }
        }
        __syncthreads();
    }
}

/*
 * Wave 7B-1 Opt-In 1-Slice FP16 + 2^E 128x128x32 E8 + Vernier + 2-Bit Ternary GEMM Forward:
 * - 2-stage cp.async (A) + sequential E8-MS/Vernier decode (B) + ldmatrix.x4 + mma.sync.m16n8k16 (45.02 KiB SMEM <= 48 KiB).
 * - Register-direct epilogue with +0 B SMEM low-rank staging; skips any 128-row tile containing an EXT row
 *   (covered seamlessly by paired 64x64 exact 2-slice Dekker fallback; zeroes inactive upper tail if m0+64 >= n_lim!).
 */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
scar_e8_vernier_ternary_gemm_fwd_1slice_kernel(
    const float* __restrict__ d_x_rot,          /* [N, I] dense uint16_t in first 2*I bytes on PREPACKED_1SLICE rows */
    const int32_t* __restrict__ d_row_exp,      /* [N] */
    const uint8_t* __restrict__ d_row_flags,    /* [N] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
    const int tid  = (int)threadIdx.x; /* 0..255 (8 warps = 4x2 grid of 32x64 tiles) */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 64;

    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_FWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * 128ULL;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) {
        for (size_t n0 = (size_t)tile_y * 128ULL; n0 < o_sz; n0 += (size_t)gridDim.y * 128ULL) {
            scar_dev_zero_tile_256t<128, 128>(d_y_out, m0, n0, n_sz, o_sz, o_sz, tid);
        }
        return;
    }
    if (scar_dev_e8_tile_has_ext<128>(d_row_flags, m0, n_lim, tid)) {
        if (m0 + 64ULL >= n_lim && m0 + 64ULL < n_sz) {
            for (size_t n0 = (size_t)tile_y * 128ULL; n0 < o_sz; n0 += (size_t)gridDim.y * 128ULL) {
                scar_dev_zero_tile_256t<64, 128>(d_y_out, m0 + 64ULL, n0, n_sz, o_sz, o_sz, tid);
            }
        }
        return;
    }

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);

    __shared__ ScarFp16MmaSmem128x128K32 sm;
    __shared__ uint4  s_e8_h16[256];
    __shared__ double s_row_scale[128];
    s_e8_h16[tid] = c_lut_e8_h16[tid];
    if (tid < 128) {
        size_t gm_s = m0 + (size_t)tid;
        s_row_scale[tid] = (gm_s < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_s]))
            ? scar_dev_pow2_clamped_f64(d_row_exp[gm_s]) : 0.0;
    }

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;
    int r_tot = r_s + r_fast;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);

    const int a_r0 = tid >> 2;                      /* 0..63 */
    const int a_col0 = (tid & 3) << 3;              /* 0, 8, 16, 24 */
    const size_t gm_a0 = m0 + (size_t)a_r0;
    const size_t gm_a1 = m0 + (size_t)(a_r0 + 64);
    const bool a_v0 = (gm_a0 < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_a0]));
    const bool a_v1 = (gm_a1 < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_a1]));
    const uint16_t* x_u16_0 = a_v0 ? reinterpret_cast<const uint16_t*>(d_x_rot + gm_a0 * i_sz) : nullptr;
    const uint16_t* x_u16_1 = a_v1 ? reinterpret_cast<const uint16_t*>(d_x_rot + gm_a1 * i_sz) : nullptr;

    const int b_ro0 = tid >> 2;
    const int b_cb = tid & 3;
    const int b_col_base = b_cb << 3;
    const size_t n_k = (i_sz + 31ULL) >> 5;
    __syncthreads();

    #pragma unroll 1
    for (size_t n0 = (size_t)tile_y * 128ULL; n0 < o_sz; n0 += (size_t)gridDim.y * 128ULL) {
        ScarFp16MmaAcc32xN<64> acc;
        scar_dev_fp16_mma_acc_init<64>(acc);

        const size_t go_b0 = n0 + (size_t)b_ro0;
        const size_t go_b1 = n0 + (size_t)(b_ro0 + 64);
        const bool b_v0 = (go_b0 < o_sz);
        const bool b_v1 = (go_b1 < o_sz);
        const uint8_t* codes_b0 = b_v0 ? (d_codes_u8 + go_b0 * i_bytes) : nullptr;
        const uint8_t* codes_b1 = b_v1 ? (d_codes_u8 + go_b1 * i_bytes) : nullptr;
        const uint16_t* sh_b0 = (b_v0 && has_shells) ? (d_shells_u16 + go_b0 * i_sh) : nullptr;
        const uint16_t* sh_b1 = (b_v1 && has_shells) ? (d_shells_u16 + go_b1 * i_sh) : nullptr;

        if (n_k > 0u) {
            scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, a_r0,      a_col0, a_v0 ? (x_u16_0 + a_col0) : nullptr, a_v0);
            scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, a_r0 + 64, a_col0, a_v1 ? (x_u16_1 + a_col0) : nullptr, a_v1);
            scar_dev_cp_async_commit_group();
            /* Sequential u=0 then u=1 B decode keeps live uint4 regs minimal (0 spill!) */
            {
                uint8_t c0  = b_v0 ? codes_b0[(size_t)b_cb] : 0u;
                uint8_t sh0 = sh_b0 ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_b0[0], (uint32_t)b_cb) : 0u;
                uint64_t v0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b0, (size_t)b_col_base, i_sz, b_v0);
                scar_dev_store_b64x32_fwd_h16<128>(sm.u.st[0].b_hi, c0, sh0, has_shells, v0, b_v0, s_e8_h16, vernier_bits, has_vor, b_ro0, b_col_base);
            }
            {
                uint8_t c1  = b_v1 ? codes_b1[(size_t)b_cb] : 0u;
                uint8_t sh1 = sh_b1 ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_b1[0], (uint32_t)b_cb) : 0u;
                uint64_t v1 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b1, (size_t)b_col_base, i_sz, b_v1);
                scar_dev_store_b64x32_fwd_h16<128>(sm.u.st[0].b_hi, c1, sh1, has_shells, v1, b_v1, s_e8_h16, vernier_bits, has_vor, b_ro0 + 64, b_col_base);
            }
            scar_dev_cp_async_wait_group<0>();
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t k_next = (k_idx + 1u) << 5;
            const bool has_next = (k_next < i_sz);

            uint8_t cn0 = 0u, shn0 = 0u, cn1 = 0u, shn1 = 0u;
            uint64_t vn0 = 0ULL, vn1 = 0ULL;
            if (has_next) {
                scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, a_r0,      a_col0, a_v0 ? (x_u16_0 + k_next + a_col0) : nullptr, a_v0);
                scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, a_r0 + 64, a_col0, a_v1 ? (x_u16_1 + k_next + a_col0) : nullptr, a_v1);
                scar_dev_cp_async_commit_group();
                const size_t k_byte_off = (k_next >> 3) + (size_t)b_cb;
                const size_t k_sh_blk   = k_next >> 6;
                const uint32_t k_sh_oct = (uint32_t)(((k_next >> 3) & 7ULL) + (size_t)b_cb);
                if (b_v0) cn0 = codes_b0[k_byte_off];
                if (sh_b0) shn0 = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_b0[k_sh_blk], k_sh_oct);
                vn0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b0, k_next + (size_t)b_col_base, i_sz, b_v0);
                if (b_v1) cn1 = codes_b1[k_byte_off];
                if (sh_b1) shn1 = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_b1[k_sh_blk], k_sh_oct);
                vn1 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b1, k_next + (size_t)b_col_base, i_sz, b_v1);
            }

            scar_dev_fp16_mma_step_32xN_k32<128, 64>(sm.u.st[cur], acc, wm_base, wn_base, lane);

            if (has_next) {
                scar_dev_store_b64x32_fwd_h16<128>(sm.u.st[nxt].b_hi, cn0, shn0, has_shells, vn0, b_v0, s_e8_h16, vernier_bits, has_vor, b_ro0, b_col_base);
                scar_dev_store_b64x32_fwd_h16<128>(sm.u.st[nxt].b_hi, cn1, shn1, has_shells, vn1, b_v1, s_e8_h16, vernier_bits, has_vor, b_ro0 + 64, b_col_base);
                scar_dev_cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        const bool stage_epi = scar_dev_e8_fwd_stage_epilogue_256t<128, 128>(
            sm.u.epi.xa_ep, sm.u.epi.b_u8, sm.u.epi.bp_h,
            d_xa_proj, d_row_flags, d_b_tern_2bit, d_bp_f16,
            m0, n0, n_lim, o_sz, r_s, r_fast, r_tot, r_q, sc_tern, tau, tid
        );

        scar_dev_fp16_mma_for_each_elem_32xN<64>(
            acc, sm.u.epi.t_tmp, wm_base, wn_base, warp, lane,
            [&](int rm, int cn, float val_f) {
                size_t gm = m0 + (size_t)rm;
                size_t go = n0 + (size_t)cn;
                if (gm >= n_sz || go >= o_sz) return;
                const size_t out_idx = gm * o_sz + go;
                if (gm >= n_lim || scar_dev_e8_row_is_zero(d_row_flags[gm])) {
                    d_y_out[out_idx] = 0.0f;
                    return;
                }
                if (stage_epi) {
                    scar_dev_e8_fwd_write_epilogue_staged_elem<128, 128>(
                        (double)scar_dev_sanitize(val_f), s_row_scale[rm],
                        rm, cn, out_idx, r_s, r_fast, sc_base, sc_tern, tau,
                        (d_b_tern_2bit != nullptr), (d_bp_f16 != nullptr),
                        sm.u.epi.xa_ep, sm.u.epi.b_u8, sm.u.epi.bp_h, d_y_out
                    );
                } else {
                    scar_dev_e8_fwd_write_epilogue_elem(
                        (double)scar_dev_sanitize(val_f), s_row_scale[rm],
                        gm, go, out_idx, r_s, r_fast, r_tot, r_q,
                        sc_base, sc_tern, tau, d_b_tern_2bit, d_bp_f16, d_xa_proj, d_y_out
                    );
                }
            }
        );
        __syncthreads();
    }
}

/*
 * Exact Mixed-Scale Fallback 2-Stage 64x64x32 E8 + Vernier + 2-Bit Ternary GEMM Forward.
 * - Short-circuits in ~3 us when d_any_ext[0] == 0 (99.9999% of runs, Zero-Sync!).
 * - Handles mixed-scale adversarial tiles (e.g. 1e30 + 1e-20 in the same row) with full anchored
 *   per-slice 2^E fallback + upward re-anchor at __launch_bounds__(256, 1) (0 B stack / 0 B spill!).
 */
__global__ void __launch_bounds__(256, 1) scar_e8_vernier_ternary_gemm_fwd_kernel(
    const float* __restrict__ d_x_rot,          /* [N, I] */
    const int32_t* __restrict__ d_row_exp,      /* [N] */
    const uint8_t* __restrict__ d_row_flags,    /* [N] */
    const uint32_t* __restrict__ d_any_ext,     /* [1] or NULL */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
    const uint32_t* __restrict__ d_N_active,
    int paired_128 = 0
) {
    if (d_any_ext != nullptr && d_any_ext[0] == 0u) return;
    const int tid = (int)threadIdx.x; /* 0..255 (8 warps) */
    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_FWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * (size_t)SCAR_DEKKER_TILE_64;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) return;
    const bool tile_has_ext = (paired_128 != 0)
        ? scar_dev_e8_tile_has_ext<128>(d_row_flags, m0 & ~127ULL, n_lim, tid)
        : scar_dev_e8_tile64_has_ext(d_row_flags, m0, n_lim, tid);
    if (!tile_has_ext) return;

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);

    __shared__ ScarDekkerWmmaSmem64x64K32E8 sm;
    __shared__ uint4  s_e8_h16[256];
    __shared__ double s_row_scale[64];
    s_e8_h16[tid] = c_lut_e8_h16[tid];
    if (tid < 64) {
        size_t gm_s = m0 + (size_t)tid;
        s_row_scale[tid] = (gm_s < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_s]))
            ? scar_dev_pow2_clamped_f64(d_row_exp[gm_s]) : 0.0;
    }

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;
    int r_tot = r_s + r_fast;
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);

    const int a_row = tid >> 2;                     /* 0..63 */
    const size_t a_col0 = (size_t)((tid & 3) * 8);  /* 0, 8, 16, 24 */
    const size_t gm_a = m0 + (size_t)a_row;
    const uint8_t a_flags = (gm_a < n_lim) ? d_row_flags[gm_a] : SCAR_E8_ROW_FLAG_ZERO;
    const bool a_row_valid = !scar_dev_e8_row_is_zero(a_flags);
    const bool a_row_prepacked = scar_dev_e8_row_is_prepacked(a_flags);
    const bool a_row_1slice = scar_dev_e8_row_is_prepacked_1slice(a_flags);
    const float* x_row_a = a_row_valid ? (d_x_rot + gm_a * i_sz) : nullptr;

    const int b_ro = tid >> 2;
    const int b_cb = tid & 3;
    const int b_col_base = b_cb << 3;
    const size_t n_k = (i_sz + 31ULL) >> 5;

    #pragma unroll 1
    for (size_t n0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; n0 < o_sz; n0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
        ScarDekkerWmmaAcc64x64E8 acc;
        scar_dev_dekker_wmma_64x64_e8_init(sm, acc, tid);

        const size_t go_b = n0 + (size_t)b_ro;
        const bool b_valid = (go_b < o_sz);
        const uint8_t* codes_row_b = b_valid ? (d_codes_u8 + go_b * i_bytes) : nullptr;
        const uint16_t* sh_row_b = (b_valid && has_shells) ? (d_shells_u16 + go_b * i_sh) : nullptr;

        if (n_k > 0u) {
            float va0[8];
            scar_dev_load_xrot_8_f32(x_row_a, a_col0, i_sz, a_row_valid, a_row_prepacked, va0, a_row_1slice);
            uint8_t c0 = b_valid ? codes_row_b[(size_t)b_cb] : 0u;
            uint8_t sh0 = sh_row_b ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_row_b[0], (uint32_t)b_cb) : 0u;
            uint64_t v0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b, (size_t)b_col_base, i_sz, b_valid);
            scar_dev_dekker_pack_a64x32_stage_from_reg8(sm, acc, 0, va0, tid);
            scar_dev_store_b64x32_fwd_h16(
                sm.u.st[0].ab.b_hi, c0, sh0, has_shells, v0, b_valid, s_e8_h16, vernier_bits, has_vor, b_ro, b_col_base
            );
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t k_next = (k_idx + 1u) << 5;
            const bool has_next = (k_next < i_sz);

            float va_next[8];
            uint8_t c_next = 0u, sh_next = 0u;
            uint64_t v_next = 0ULL;
            if (has_next) {
                scar_dev_load_xrot_8_f32(x_row_a, k_next + a_col0, i_sz, a_row_valid, a_row_prepacked, va_next, a_row_1slice);
                if (b_valid) c_next = codes_row_b[(k_next >> 3) + (size_t)b_cb];
                if (sh_row_b) sh_next = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)sh_row_b[k_next >> 6], (uint32_t)(((k_next >> 3) & 7ULL) + (size_t)b_cb));
                v_next = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_b, k_next + (size_t)b_col_base, i_sz, b_valid);
            }

            scar_dev_dekker_wmma_step_64x64_k32_e8(
                sm, acc, cur, d_y_out, m0, n0, n_lim, o_sz, o_sz, tid
            );

            if (has_next) {
                scar_dev_dekker_pack_a64x32_stage_from_reg8(sm, acc, nxt, va_next, tid);
                scar_dev_store_b64x32_fwd_h16(
                    sm.u.st[nxt].ab.b_hi, c_next, sh_next, has_shells, v_next, b_valid, s_e8_h16, vernier_bits, has_vor, b_ro, b_col_base
                );
            }
            __syncthreads();
        }

        double acc_sc = scar_dev_dekker_wmma_64x64_e8_finalize(sm, acc, tid);

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int rm = idx >> 6;
            int cn = idx & 63;
            size_t gm = m0 + (size_t)rm;
            size_t go = n0 + (size_t)cn;
            if (gm >= n_sz || go >= o_sz) continue;
            const size_t out_idx = gm * o_sz + go;
            if (gm >= n_lim || scar_dev_e8_row_is_zero(d_row_flags[gm])) {
                d_y_out[out_idx] = 0.0f;
                continue;
            }
            scar_dev_e8_fwd_write_epilogue_elem(
                scar_dev_dekker_wmma_64x64_e8_read_elem_f64(sm, acc_sc, d_y_out, rm, cn, out_idx),
                s_row_scale[rm], gm, go, out_idx, r_s, r_fast, r_tot, r_q,
                sc_base, sc_tern, tau, d_b_tern_2bit, d_bp_f16, d_xa_proj, d_y_out
            );
        }
        __syncthreads();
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
    const uint32_t* d_N_active,
    const uint16_t* d_shells_u16,
    int fast_1slice
) {
    if (N <= 0 || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    int r_tot  = eff_rs + eff_rf;

    size_t rot_bytes = SCAR_ALIGN64((size_t)N * (size_t)I * sizeof(float));
    size_t xa_bytes  = SCAR_ALIGN64((size_t)N * (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)r_tot) * sizeof(float));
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

    const bool eff_fast_1slice = (fast_1slice != 0) && scar_cuda_ptr_is_device_aligned(x_rot_buf, 16u);

    float* d_xa_proj = xa_buf;
    int32_t* d_row_exp = (int32_t*)(xa_buf + (size_t)N * (size_t)(eff_rs + eff_rf));
    uint8_t* d_row_flags = (uint8_t*)(d_row_exp + N);
    uint32_t* d_any_ext = scar_e8_any_ext_ptr(d_row_flags, N);

    cudaError_t err = cudaSuccess;
    if (d_any_ext != nullptr) {
        err = cudaMemsetAsync(d_any_ext, 0, sizeof(uint32_t), stream);
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    scar_fwht64_2e_prep_fwd_kernel<<<N, 256, 0, stream>>>(
        d_x, d_signs_in, x_rot_buf, d_row_exp, d_row_flags, d_any_ext, N, I, d_N_active, (int)eff_fast_1slice
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    if (r_tot > 0) {
        unsigned gy_lr = (unsigned)((r_tot + 15) / 16);
        if (gy_lr > 65535u) gy_lr = 65535u;
        dim3 grid_lr((unsigned)N, gy_lr, 1u);
        scar_lowrank_proj_fwd_kernel<<<grid_lr, 128, 0, stream>>>(
            x_rot_buf, d_row_flags,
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

    unsigned n_tiles_fwd = (unsigned)(((uint64_t)(unsigned)N + (uint64_t)(SCAR_DEKKER_TILE_64 - 1u)) / (uint64_t)SCAR_DEKKER_TILE_64);
    unsigned o_tiles = (unsigned)(((uint64_t)(unsigned)O + (uint64_t)(SCAR_DEKKER_TILE_64 - 1u)) / (uint64_t)SCAR_DEKKER_TILE_64);
    unsigned gy_gemm = (o_tiles > 65535u) ? 65535u : o_tiles;
    dim3 grid_gemm(n_tiles_fwd, gy_gemm, 1u);
    if (eff_fast_1slice) {
        unsigned n_tiles_1s = (unsigned)(((uint64_t)(unsigned)N + 127ULL) / 128ULL);
        unsigned o_tiles_1s = (unsigned)(((uint64_t)(unsigned)O + 127ULL) / 128ULL);
        unsigned gy_1s = (o_tiles_1s > 65535u) ? 65535u : o_tiles_1s;
        dim3 grid_1s(n_tiles_1s, gy_1s, 1u);
        scar_e8_vernier_ternary_gemm_fwd_1slice_kernel<<<grid_1s, 256, 0, stream>>>(
            x_rot_buf, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
            eff_rs > 0 ? d_b_tern_2bit : nullptr,
            eff_rf > 0 ? d_bp_f16 : nullptr,
            r_tot > 0 ? d_xa_proj : nullptr,
            d_tau_gamma, host_tau_base, host_gamma_scar,
            d_y_out, N, O, I, eff_rs, eff_rf, d_N_active
        );
    } else {
        scar_e8_vernier_ternary_gemm_fwd_prepack_kernel<<<grid_gemm, 256, 0, stream>>>(
            x_rot_buf, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
            eff_rs > 0 ? d_b_tern_2bit : nullptr,
            eff_rf > 0 ? d_bp_f16 : nullptr,
            r_tot > 0 ? d_xa_proj : nullptr,
            d_tau_gamma, host_tau_base, host_gamma_scar,
            d_y_out, N, O, I, eff_rs, eff_rf, d_N_active
        );
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }
    scar_e8_vernier_ternary_gemm_fwd_kernel<<<grid_gemm, 256, 0, stream>>>(
        x_rot_buf, d_row_exp, d_row_flags, d_any_ext, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
        eff_rs > 0 ? d_b_tern_2bit : nullptr,
        eff_rf > 0 ? d_bp_f16 : nullptr,
        r_tot > 0 ? d_xa_proj : nullptr,
        d_tau_gamma, host_tau_base, host_gamma_scar,
        d_y_out, N, O, I, eff_rs, eff_rf, d_N_active, (int)eff_fast_1slice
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
 *    Wave 7A-4: Optional d_dy octad-prepack + 16-rank/CTA lowrank + coalesced 8T/row
 *    paired STS.32 + fused warp-32 inverse FWHT-64 epilogue (-32 GB/step HBM!)
 * ============================================================================ */

__global__ void scar_dy_2e_prep_bwd_kernel(
    const float* __restrict__ d_dy,
    float* __restrict__ d_dy_prepack, /* [N, O] optional octad-packed or dense 1-slice FP16, or NULL */
    int32_t* __restrict__ d_row_exp,
    uint8_t* __restrict__ d_row_flags,
    uint32_t* __restrict__ d_any_ext,
    int N,
    int O,
    const uint32_t* __restrict__ d_N_active,
    int fast_1slice = 0
) {
    int n = (int)blockIdx.x;
    if (n >= N) return;
    int tid = (int)threadIdx.x; /* 128 threads = 4 warps of 32 */
    if (d_N_active != nullptr && (uint32_t)n >= d_N_active[0]) {
        if (tid == 0) {
            d_row_exp[n] = 0;
            d_row_flags[n] = SCAR_E8_ROW_FLAG_ZERO;
        }
        return;
    }
    const float* dy_row = d_dy + (size_t)n * (size_t)O;
    const int warp   = tid >> 5;   /* 0..3 */
    const int lane   = tid & 31;   /* 0..31 */
    const int n_sl32 = (O + 31) >> 5;

    float lmax = 0.0f;
    float lmin_nz = 0.0f;
    bool lhas_nz = false;
    #pragma unroll 1
    for (int s0 = 0; s0 < n_sl32; s0 += 4) {
        const int s = s0 + warp;
        const int o = (s << 5) + lane;
        float v = (s < n_sl32 && o < O) ? fabsf(scar_dev_sanitize(dy_row[o])) : 0.0f;
        float sl_amax = scar_warp_reduce_max(v);
        if (s < n_sl32) {
            if (sl_amax > lmax) lmax = sl_amax;
            if (sl_amax > 0.0f && (!lhas_nz || sl_amax < lmin_nz)) {
                lmin_nz = sl_amax;
                lhas_nz = true;
            }
        }
    }

    __shared__ float s_wmax[4];
    __shared__ float s_wmin[4];
    __shared__ uint8_t s_wnz[4];
    if (lane == 0) {
        s_wmax[warp] = lmax;
        s_wmin[warp] = lmin_nz;
        s_wnz[warp]  = lhas_nz ? 1u : 0u;
    }
    __syncthreads();

    float amax = 0.0f, min_nz = 0.0f;
    bool any_nz = false;
    scar_dev_e8_reduce4_max_min_nz(
        s_wmax[0], s_wmax[1], s_wmax[2], s_wmax[3],
        s_wmin[0], s_wmin[1], s_wmin[2], s_wmin[3],
        s_wnz[0],  s_wnz[1],  s_wnz[2],  s_wnz[3],
        &amax, &min_nz, &any_nz
    );
    const double range_max = (fast_1slice != 0) ? SCAR_FP16_1SLICE_RANGE_MAX : SCAR_E8_PREPACK_RANGE_MAX;
    float s1 = 1.0f, s2 = 1.0f;
    int e_exp = 0, is_z = 1;
    bool need_scale = false, can_prepack = false;
    uint8_t rflags = SCAR_E8_ROW_FLAG_ZERO;
    scar_dev_e8_classify_row_2e_policy(
        amax, min_nz, any_nz, range_max, (tid == 0), d_any_ext,
        &s1, &s2, &e_exp, &is_z, &need_scale, &can_prepack, &rflags
    );
    if (fast_1slice != 0 && can_prepack && d_dy_prepack != nullptr) {
        rflags = (uint8_t)(SCAR_E8_ROW_FLAG_PREPACKED | SCAR_E8_ROW_FLAG_PREPACKED_1SLICE);
    }
    if (tid == 0) {
        d_row_exp[n] = e_exp;
        d_row_flags[n] = rflags;
    }

    /* Optional Pass 2: emit dense 1-slice FP16 (O<=2*I) or coalesced octad-packed (hi8, lo8) (O<=I) when d_dy_prepack != NULL. */
    if (d_dy_prepack != nullptr && can_prepack && !is_z) {
        if (fast_1slice != 0) {
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(d_dy_prepack) + (size_t)n * (size_t)O;
            #pragma unroll 1
            for (int s0 = 0; s0 < n_sl32; s0 += 4) {
                const int s = s0 + warp;
                if (s < n_sl32) {
                    const int o = (s << 5) + lane;
                    if (o < O) {
                        float dv = scar_dev_sanitize(dy_row[o]);
                        float val_s = scar_dev_sanitize(need_scale ? ((dv * s1) * s2) : dv);
                        dst_u16[o] = __half_as_ushort(__float2half_rn(val_s));
                    }
                }
            }
        } else {
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(d_dy_prepack + (size_t)n * (size_t)O);
            const int lane_base8 = lane & 24;
            const int sub8       = lane & 7;
            const int pair_idx   = (sub8 & 3) << 1;
            #pragma unroll 1
            for (int s0 = 0; s0 < n_sl32; s0 += 4) {
                const int s = s0 + warp;
                if (s < n_sl32) {
                    const int o = (s << 5) + lane;
                    float dv = (o < O) ? scar_dev_sanitize(dy_row[o]) : 0.0f;
                    float val_s = scar_dev_sanitize(need_scale ? ((dv * s1) * s2) : dv);
                    uint16_t hi16 = 0u, lo16 = 0u;
                    scar_dev_dekker_split_f32_to_u16(val_s, &hi16, &lo16);
                    uint32_t hi_e = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)hi16, lane_base8 + pair_idx);
                    uint32_t hi_o = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)hi16, lane_base8 + pair_idx + 1);
                    uint32_t lo_e = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)lo16, lane_base8 + pair_idx);
                    uint32_t lo_o = __shfl_sync(SCAR_FULL_WARP_MASK, (uint32_t)lo16, lane_base8 + pair_idx + 1);
                    if (o < O) {
                        dst_u32[o] = (sub8 < 4)
                            ? ((hi_e & 0xFFFFu) | (hi_o << 16))
                            : ((lo_e & 0xFFFFu) | (lo_o << 16));
                    }
                }
            }
        }
    }
}

/* Wave 7A-4: Fuses up to 16 ranks per CTA (gy_lr = 1 for r_tot <= 16 -> 2x less HBM!) + 2-barrier s_red16! */
__global__ void scar_lowrank_proj_bwd_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_flags,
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
    int r_base0 = (int)blockIdx.y * 16;
    if (n >= N || r_base0 >= r_tot) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    if (scar_dev_e8_row_is_zero(d_row_flags[n])) {
        if (tid == 0) {
            for (int r_base = r_base0; r_base < r_tot; r_base += (int)gridDim.y * 16) {
                int r_end = (r_base + 16 < r_tot) ? (r_base + 16) : r_tot;
                for (int r_idx = r_base; r_idx < r_end; ++r_idx) {
                    d_dyb_out[(size_t)n * (size_t)r_tot + (size_t)r_idx] = 0.0f;
                }
            }
        }
        return;
    }
    int e_dy = d_row_exp[n];
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_red16[4][16];
    const float* dy_row = d_dy + (size_t)n * (size_t)O;
    const size_t r_bytes = (r_s > 0) ? (size_t)scar_ternary_row_bytes((uint32_t)r_s) : 0u;

    #pragma unroll 1
    for (int r_base = r_base0; r_base < r_tot; r_base += (int)gridDim.y * 16) {
        int r_cnt = r_tot - r_base;
        if (r_cnt > 16) r_cnt = 16;
        float sum[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum[k] = 0.0f;
        for (int o = tid; o < O; o += 128) {
            float dv = (e_dy != 0) ? scar_dev_scale_2step(dy_row[o], -e_dy) : scar_dev_sanitize(dy_row[o]);
            const uint8_t* b_row = (r_base < r_s) ? (d_b_tern_2bit + (size_t)o * r_bytes) : nullptr;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < r_cnt) {
                    int r_idx = r_base + k;
                    if (r_idx < r_s) {
                        sum[k] += dv * scar_unpack_ternary_elem(b_row, (size_t)r_idx);
                    } else {
                        int rf = r_idx - r_s;
                        float bpv = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)o * (size_t)r_fast + (size_t)rf]));
                        sum[k] += dv * bpv;
                    }
                }
            }
        }
        for (int k = 0; k < r_cnt; ++k) {
            float ws = scar_warp_reduce_sum(sum[k]);
            if (lane == 0) s_red16[warp][k] = ws;
        }
        __syncthreads();
        if (tid < r_cnt) {
            float tot = (s_red16[0][tid] + s_red16[1][tid]) + (s_red16[2][tid] + s_red16[3][tid]);
            d_dyb_out[(size_t)n * (size_t)r_tot + (size_t)(r_base + tid)] = scar_dev_sanitize(tot);
        }
        __syncthreads();
    }
}

/* Direct zero-shuffle 8-element Dekker packer for pre-verified normal-range rows (4x F2FP -> 2x STS.128!). */
SCAR_DEV void scar_dev_dekker_pack_a64x32_fast_from_reg8(
    uint16_t dst_hi[SCAR_DEKKER_TILE_64][SCAR_DEKKER_K32_SMEM_LDM],
    uint16_t dst_lo[SCAR_DEKKER_TILE_64][SCAR_DEKKER_K32_SMEM_LDM],
    const float vals8[8],
    int is_z,
    int is_fast,
    float s1,
    float s2,
    int tid
) {
    const int r    = tid >> 2;
    const int col0 = (tid & 3) << 3;
    uint4 hi4, lo4;
    scar_dev_dekker_pack_pair_u32(scar_dev_sanitize(vals8[0]), scar_dev_sanitize(vals8[1]), is_z, is_fast, s1, s2, &hi4.x, &lo4.x);
    scar_dev_dekker_pack_pair_u32(scar_dev_sanitize(vals8[2]), scar_dev_sanitize(vals8[3]), is_z, is_fast, s1, s2, &hi4.y, &lo4.y);
    scar_dev_dekker_pack_pair_u32(scar_dev_sanitize(vals8[4]), scar_dev_sanitize(vals8[5]), is_z, is_fast, s1, s2, &hi4.z, &lo4.z);
    scar_dev_dekker_pack_pair_u32(scar_dev_sanitize(vals8[6]), scar_dev_sanitize(vals8[7]), is_z, is_fast, s1, s2, &hi4.w, &lo4.w);
    *reinterpret_cast<uint4*>(&dst_hi[r][col0]) = hi4;
    *reinterpret_cast<uint4*>(&dst_lo[r][col0]) = lo4;
}

/* Wave 7A-4: Single-source fused warp-32 inverse FWHT-64 + low-rank ternary/fast-scar pullback + 2^E unscale
 * epilogue for 64x64 E8 bwd_x tiles (1 warp per row -> 100% warp-uniform, 0 B dx_rot HBM traffic, 0 B spill!). */
SCAR_DEV void scar_dev_e8_bwd_fused_fwht_row_warp32(
    double dx_rot0,
    double dx_rot1,
    size_t gm,
    size_t i0,
    size_t n_lim,
    size_t i_sz,
    int lane,
    const int32_t* d_row_exp,
    const uint8_t* d_row_flags,
    const float* d_signs,
    const uint8_t* d_a_tern_2bit,
    const __half* d_ap_f16,
    const float* d_dyb_proj,
    float tau,
    float sc_tern,
    int r_s,
    int r_fast,
    int r_tot,
    size_t i_q,
    float* d_dx_out
) {
    const size_t gi0 = i0 + (size_t)(lane << 1);
    const size_t out0 = gm * i_sz + gi0;
    if (gm >= n_lim || scar_dev_e8_row_is_zero(d_row_flags[gm])) {
        d_dx_out[out0]     = 0.0f;
        d_dx_out[out0 + 1] = 0.0f;
        return;
    }
    if (r_s > 0 && d_a_tern_2bit != nullptr && d_dyb_proj != nullptr && sc_tern != 0.0f) {
        const float* dyb_row = d_dyb_proj + gm * (size_t)r_tot;
        double t0 = 0.0, t1 = 0.0;
        #pragma unroll 1
        for (int r = 0; r < r_s; ++r) {
            double dv = (double)scar_dev_sanitize(dyb_row[r]);
            const uint8_t* a_row = d_a_tern_2bit + (size_t)r * i_q;
            t0 += dv * (double)scar_unpack_ternary_elem(a_row, gi0);
            t1 += dv * (double)scar_unpack_ternary_elem(a_row, gi0 + 1ULL);
        }
        dx_rot0 += t0 * (double)sc_tern;
        dx_rot1 += t1 * (double)sc_tern;
    }
    if (r_fast > 0 && d_ap_f16 != nullptr && d_dyb_proj != nullptr && tau != 0.0f) {
        const float* dybp_row = d_dyb_proj + gm * (size_t)r_tot + (size_t)r_s;
        double f0 = 0.0, f1 = 0.0;
        #pragma unroll 1
        for (int rf = 0; rf < r_fast; ++rf) {
            double dv = (double)scar_dev_sanitize(dybp_row[rf]);
            const __half* ap_r = d_ap_f16 + (size_t)rf * i_sz;
            f0 += dv * (double)scar_dev_sanitize(__half2float(ap_r[gi0]));
            f1 += dv * (double)scar_dev_sanitize(__half2float(ap_r[gi0 + 1ULL]));
        }
        dx_rot0 += f0 * (double)tau;
        dx_rot1 += f1 * (double)tau;
    }

    float v0 = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(dx_rot0), -1.0e36f, 1.0e36f);
    float v1 = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(dx_rot1), -1.0e36f, 1.0e36f);
    float sgn0 = d_signs ? d_signs[gi0]        : scar_rademacher_sign(0ULL, (int)(gi0 & 63ULL));
    float sgn1 = d_signs ? d_signs[gi0 + 1ULL] : scar_rademacher_sign(0ULL, (int)((gi0 + 1ULL) & 63ULL));
    scar_dev_warp32_fwht64_signed_prescaled_f32(v0, v1, sgn0, sgn1, lane, 1);

    int e_dy = d_row_exp[gm];
    d_dx_out[out0]     = (e_dy != 0) ? scar_dev_scale_2step(v0, e_dy) : scar_dev_sanitize(v0);
    d_dx_out[out0 + 1] = (e_dy != 0) ? scar_dev_scale_2step(v1, e_dy) : scar_dev_sanitize(v1);
}

/*
 * Wave 7A-4 Zero-Spill Fast 2-Stage 64x64x32 E8 Transpose GEMM Backward + Fused Inverse FWHT-64 Epilogue (2 CTAs/SM!):
 * - Coalesced (c_b = tid & 7, lane_o = tid >> 3) + paired STS.32 transpose -> 8x fewer L2 sectors!
 * - Optional UseDyPrepack=true reads octad-packed d_dy (2x LDG.128 -> 2x STS.128, zero packing ALU!).
 * - Fuses inverse FWHT-64 + low-rank pullback + 2^E unscaling directly into d_dx_out (-32 GB/step HBM!).
 */
template <bool UseDyPrepack>
__global__ void __launch_bounds__(256, 2) scar_e8_vernier_bwd_dxrot_fast_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_flags,
    const uint8_t* __restrict__ d_codes_u8,
    const uint16_t* __restrict__ d_shells_u16,
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const float* __restrict__ d_signs,
    const uint8_t* __restrict__ d_a_tern_2bit,
    const __half* __restrict__ d_ap_f16,
    const float* __restrict__ d_dyb_proj,
    const float* __restrict__ d_tau_gamma,
    float host_tau,
    float host_gamma,
    float* __restrict__ d_dx_out, /* [N, I] */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    const uint32_t* __restrict__ d_N_active
) {
    const int tid  = (int)threadIdx.x; /* 0..255 (8 warps) */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_BWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * (size_t)SCAR_DEKKER_TILE_64;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) {
        for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
            scar_dev_zero_tile_64x64_256t(d_dx_out, m0, i0, n_sz, i_sz, i_sz, tid);
        }
        return;
    }
    if (scar_dev_e8_tile64_has_ext(d_row_flags, m0, n_lim, tid)) return;

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);
    __shared__ ScarDekkerWmmaSmem64x64K32Fast sm;
    __shared__ uint4 s_e8_h16[256];
    s_e8_h16[tid] = c_lut_e8_h16[tid];

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const size_t i_q     = (r_s > 0) ? (size_t)scar_ternary_row_bytes((uint32_t)I) : 0ULL;
    const int r_tot      = r_s + r_fast;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;

    const int a_row = tid >> 2;
    const size_t a_col0 = (size_t)((tid & 3) * 8);
    const size_t gm_a = m0 + (size_t)a_row;
    const bool a_row_valid = (gm_a < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_a]));
    const float* dy_row_a = a_row_valid ? (d_dy + gm_a * o_sz) : nullptr;
    const int e_dy_a = a_row_valid ? d_row_exp[gm_a] : 0;
    const int a_is_z = a_row_valid ? 0 : 1;
    const int a_is_fast = (e_dy_a == 0) ? 1 : 0;
    float dy_s1 = 1.0f, dy_s2 = 1.0f;
    if constexpr (!UseDyPrepack) {
        if (e_dy_a != 0) {
            scar_dev_pow2_2step_neg_exp(e_dy_a, &dy_s1, &dy_s2);
        }
    }

    const int c_b      = tid & 7;
    const int lane_o   = tid >> 3;
    const int col_base = c_b << 3;
    const size_t n_k   = (o_sz + 31ULL) >> 5;
    __syncthreads();

    #pragma unroll 1
    for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
        ScarDekkerWmmaAcc64x64Fast acc;
        scar_dev_dekker_wmma_64x64_fast_init(acc);

        const size_t k_byte = (i0 >> 3) + (size_t)c_b;
        const size_t sh_blk = i0 >> 6;
        const size_t i_col  = i0 + (size_t)col_base;
        const bool i_valid  = (i_col < i_sz);

        if (n_k > 0u) {
            uint4 hi0 = {0u, 0u, 0u, 0u}, lo0 = {0u, 0u, 0u, 0u};
            float va0[8];
            if constexpr (UseDyPrepack) {
                scar_dev_load_prepack_octad_u4(dy_row_a, a_col0, a_row_valid, &hi0, &lo0);
            } else {
                scar_dev_load_sanitized_f32<8, true, false>(dy_row_a, a_col0, o_sz, a_row_valid, va0);
            }
            const size_t go0 = (size_t)lane_o;
            const bool v_ok = (go0 < o_sz && i_valid);
            uint8_t c0 = v_ok ? d_codes_u8[go0 * i_bytes + k_byte] : 0u;
            uint8_t sh0 = (v_ok && has_shells) ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go0 * i_sh + sh_blk], (uint32_t)c_b) : 0u;
            uint64_t vr0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go0, i_col, i_sz, v_ok);
            if constexpr (UseDyPrepack) {
                *reinterpret_cast<uint4*>(&sm.u.st[0].ab.a_hi[a_row][a_col0]) = hi0;
                *reinterpret_cast<uint4*>(&sm.u.st[0].ab.a_lo[a_row][a_col0]) = lo0;
            } else {
                scar_dev_dekker_pack_a64x32_fast_from_reg8(sm.u.st[0].ab.a_hi, sm.u.st[0].ab.a_lo, va0, a_is_z, a_is_fast, dy_s1, dy_s2, tid);
            }
            scar_dev_store_b64x32_bwd_h16(
                sm.u.st[0].ab.b_hi, c0, sh0, has_shells, vr0, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
            );
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t o_next = (k_idx + 1u) << 5;
            const bool has_next = (o_next < o_sz);

            uint4 hi_n = {0u, 0u, 0u, 0u}, lo_n = {0u, 0u, 0u, 0u};
            float va_next[8];
            uint8_t c_next = 0u, sh_next = 0u;
            uint64_t vr_next = 0ULL;
            bool v_ok = false;
            if (has_next) {
                if constexpr (UseDyPrepack) {
                    scar_dev_load_prepack_octad_u4(dy_row_a, o_next + a_col0, a_row_valid, &hi_n, &lo_n);
                } else {
                    scar_dev_load_sanitized_f32<8, true, false>(dy_row_a, o_next + a_col0, o_sz, a_row_valid, va_next);
                }
                const size_t go_n = o_next + (size_t)lane_o;
                v_ok = (go_n < o_sz && i_valid);
                if (v_ok) c_next = d_codes_u8[go_n * i_bytes + k_byte];
                if (v_ok && has_shells) sh_next = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go_n * i_sh + sh_blk], (uint32_t)c_b);
                vr_next = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_n, i_col, i_sz, v_ok);
            }

            scar_dev_dekker_wmma_64x64_fast_step_k32(sm, acc, cur, tid);

            if (has_next) {
                if constexpr (UseDyPrepack) {
                    *reinterpret_cast<uint4*>(&sm.u.st[nxt].ab.a_hi[a_row][a_col0]) = hi_n;
                    *reinterpret_cast<uint4*>(&sm.u.st[nxt].ab.a_lo[a_row][a_col0]) = lo_n;
                } else {
                    scar_dev_dekker_pack_a64x32_fast_from_reg8(sm.u.st[nxt].ab.a_hi, sm.u.st[nxt].ab.a_lo, va_next, a_is_z, a_is_fast, dy_s1, dy_s2, tid);
                }
                scar_dev_store_b64x32_bwd_h16(
                    sm.u.st[nxt].ab.b_hi, c_next, sh_next, has_shells, vr_next, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
                );
            }
            __syncthreads();
        }

        scar_dev_dekker_wmma_64x64_fast_finalize(sm, acc, tid);

        #pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            int rm = warp + u * 8;
            size_t gm = m0 + (size_t)rm;
            if (gm < n_sz) {
                double dx_rot0 = (double)scar_dev_sanitize(sm.u.epi.c_acc[rm][lane << 1])       * (double)sc_base;
                double dx_rot1 = (double)scar_dev_sanitize(sm.u.epi.c_acc[rm][(lane << 1) + 1]) * (double)sc_base;
                scar_dev_e8_bwd_fused_fwht_row_warp32(
                    dx_rot0, dx_rot1, gm, i0, n_lim, i_sz, lane,
                    d_row_exp, d_row_flags, d_signs, d_a_tern_2bit, d_ap_f16, d_dyb_proj,
                    tau, sc_tern, r_s, r_fast, r_tot, i_q, d_dx_out
                );
            }
        }
        __syncthreads();
    }
}

/*
 * Wave 7B-1 Opt-In 1-Slice FP16 + 2^E 128x64x32 E8 Transpose GEMM Backward + Fused Inverse FWHT-64 Epilogue:
 * - 34.02 KiB SMEM (<= 48 KiB), 32 acc regs, 2-stage cp.async (UseDyPrepack=true) or dual-row F2FP (false).
 * - 2-half flush into sm.u.c_acc[64][64] -> fused warp-32 inverse FWHT-64 + low-rank pullback + 2^E unscale!
 * - Skips any 128-row tile containing an EXT row (covered by paired 64x64 fallback; zeroes inactive upper half!).
 */
template <bool UseDyPrepack>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
scar_e8_vernier_bwd_dxrot_1slice_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_flags,
    const uint8_t* __restrict__ d_codes_u8,
    const uint16_t* __restrict__ d_shells_u16,
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const float* __restrict__ d_signs,
    const uint8_t* __restrict__ d_a_tern_2bit,
    const __half* __restrict__ d_ap_f16,
    const float* __restrict__ d_dyb_proj,
    const float* __restrict__ d_tau_gamma,
    float host_tau,
    float host_gamma,
    float* __restrict__ d_dx_out, /* [N, I] */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    const uint32_t* __restrict__ d_N_active
) {
    const int tid  = (int)threadIdx.x; /* 0..255 (8 warps = 4x2 grid of 32x32 tiles) */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 32;

    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_BWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * 128ULL;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) {
        for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
            scar_dev_zero_tile_256t<128, 64>(d_dx_out, m0, i0, n_sz, i_sz, i_sz, tid);
        }
        return;
    }
    if (scar_dev_e8_tile_has_ext<128>(d_row_flags, m0, n_lim, tid)) {
        if (m0 + 64ULL >= n_lim && m0 + 64ULL < n_sz) {
            for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
                scar_dev_zero_tile_256t<64, 64>(d_dx_out, m0 + 64ULL, i0, n_sz, i_sz, i_sz, tid);
            }
        }
        return;
    }

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);
    __shared__ ScarFp16MmaSmem128x64K32 sm;
    __shared__ uint4 s_e8_h16[256];
    s_e8_h16[tid] = c_lut_e8_h16[tid];

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const size_t i_q     = (r_s > 0) ? (size_t)scar_ternary_row_bytes((uint32_t)I) : 0ULL;
    const int r_tot      = r_s + r_fast;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;

    const int a_r0 = tid >> 2;
    const int a_col0 = (tid & 3) << 3;
    bool a_row_valid[2];
    const float* dy_row_a[2];
    const uint16_t* dy_u16_a[2];
    int a_is_z[2];
    int a_is_fast[2];
    float dy_s1[2], dy_s2[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        size_t gm_au = m0 + (size_t)(a_r0 + u * 64);
        a_row_valid[u] = (gm_au < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_au]));
        dy_row_a[u] = a_row_valid[u] ? (d_dy + gm_au * o_sz) : nullptr;
        dy_u16_a[u] = a_row_valid[u] ? (reinterpret_cast<const uint16_t*>(d_dy) + gm_au * o_sz) : nullptr;
        int e_dy_au = a_row_valid[u] ? d_row_exp[gm_au] : 0;
        a_is_z[u] = a_row_valid[u] ? 0 : 1;
        a_is_fast[u] = (e_dy_au == 0) ? 1 : 0;
        dy_s1[u] = 1.0f; dy_s2[u] = 1.0f;
        if constexpr (!UseDyPrepack) {
            if (e_dy_au != 0) {
                scar_dev_pow2_2step_neg_exp(e_dy_au, &dy_s1[u], &dy_s2[u]);
            }
        }
    }

    const int c_b      = tid & 7;
    const int lane_o   = tid >> 3;
    const int col_base = c_b << 3;
    const size_t n_k   = (o_sz + 31ULL) >> 5;
    __syncthreads();

    #pragma unroll 1
    for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
        ScarFp16MmaAcc32xN<32> acc;
        scar_dev_fp16_mma_acc_init<32>(acc);

        const size_t k_byte = (i0 >> 3) + (size_t)c_b;
        const size_t sh_blk = i0 >> 6;
        const size_t i_col  = i0 + (size_t)col_base;
        const bool i_valid  = (i_col < i_sz);

        if (n_k > 0u) {
            if constexpr (UseDyPrepack) {
                scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, a_r0,      a_col0, a_row_valid[0] ? (dy_u16_a[0] + (size_t)a_col0) : nullptr, a_row_valid[0]);
                scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, a_r0 + 64, a_col0, a_row_valid[1] ? (dy_u16_a[1] + (size_t)a_col0) : nullptr, a_row_valid[1]);
                scar_dev_cp_async_commit_group();
            } else {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float va[8];
                    scar_dev_load_sanitized_f32<8, true, false>(dy_row_a[u], (size_t)a_col0, o_sz, a_row_valid[u], va);
                    *reinterpret_cast<uint4*>(&sm.u.st[0].a_hi[a_r0 + u * 64][a_col0]) =
                        scar_dev_pack_1slice_f32_8_to_u4(va, a_is_z[u], a_is_fast[u], dy_s1[u], dy_s2[u]);
                }
            }
            const size_t go0 = (size_t)lane_o;
            const bool v_ok = (go0 < o_sz && i_valid);
            uint8_t c0 = v_ok ? d_codes_u8[go0 * i_bytes + k_byte] : 0u;
            uint8_t sh0 = (v_ok && has_shells) ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go0 * i_sh + sh_blk], (uint32_t)c_b) : 0u;
            uint64_t vr0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go0, i_col, i_sz, v_ok);
            scar_dev_store_b64x32_bwd_h16(
                sm.u.st[0].b_hi, c0, sh0, has_shells, vr0, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
            );
            if constexpr (UseDyPrepack) {
                scar_dev_cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t o_next = (k_idx + 1u) << 5;
            const bool has_next = (o_next < o_sz);

            float va_next0[8], va_next1[8];
            uint8_t c_next = 0u, sh_next = 0u;
            uint64_t vr_next = 0ULL;
            bool v_ok = false;
            if (has_next) {
                if constexpr (UseDyPrepack) {
                    scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, a_r0,      a_col0, a_row_valid[0] ? (dy_u16_a[0] + o_next + (size_t)a_col0) : nullptr, a_row_valid[0]);
                    scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, a_r0 + 64, a_col0, a_row_valid[1] ? (dy_u16_a[1] + o_next + (size_t)a_col0) : nullptr, a_row_valid[1]);
                    scar_dev_cp_async_commit_group();
                } else {
                    scar_dev_load_sanitized_f32<8, true, false>(dy_row_a[0], o_next + (size_t)a_col0, o_sz, a_row_valid[0], va_next0);
                    scar_dev_load_sanitized_f32<8, true, false>(dy_row_a[1], o_next + (size_t)a_col0, o_sz, a_row_valid[1], va_next1);
                }
                const size_t go_n = o_next + (size_t)lane_o;
                v_ok = (go_n < o_sz && i_valid);
                if (v_ok) c_next = d_codes_u8[go_n * i_bytes + k_byte];
                if (v_ok && has_shells) sh_next = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go_n * i_sh + sh_blk], (uint32_t)c_b);
                vr_next = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_n, i_col, i_sz, v_ok);
            }

            scar_dev_fp16_mma_step_32xN_k32<64, 32>(sm.u.st[cur], acc, wm_base, wn_base, lane);

            if (has_next) {
                if constexpr (!UseDyPrepack) {
                    *reinterpret_cast<uint4*>(&sm.u.st[nxt].a_hi[a_r0][a_col0]) =
                        scar_dev_pack_1slice_f32_8_to_u4(va_next0, a_is_z[0], a_is_fast[0], dy_s1[0], dy_s2[0]);
                    *reinterpret_cast<uint4*>(&sm.u.st[nxt].a_hi[a_r0 + 64][a_col0]) =
                        scar_dev_pack_1slice_f32_8_to_u4(va_next1, a_is_z[1], a_is_fast[1], dy_s1[1], dy_s2[1]);
                }
                scar_dev_store_b64x32_bwd_h16(
                    sm.u.st[nxt].b_hi, c_next, sh_next, has_shells, vr_next, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
                );
                if constexpr (UseDyPrepack) {
                    scar_dev_cp_async_wait_group<0>();
                }
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            scar_dev_fp16_mma_store_half64x64(acc, sm.u.c_acc, half_idx, warp, lane);
            const size_t m_half = m0 + (size_t)half_idx * 64ULL;
            #pragma unroll 1
            for (int u = 0; u < 8; ++u) {
                int rm = warp + u * 8;
                size_t gm = m_half + (size_t)rm;
                if (gm < n_sz) {
                    double dx_rot0 = (double)scar_dev_sanitize(sm.u.c_acc[rm][lane << 1])       * (double)sc_base;
                    double dx_rot1 = (double)scar_dev_sanitize(sm.u.c_acc[rm][(lane << 1) + 1]) * (double)sc_base;
                    scar_dev_e8_bwd_fused_fwht_row_warp32(
                        dx_rot0, dx_rot1, gm, i0, n_lim, i_sz, lane,
                        d_row_exp, d_row_flags, d_signs, d_a_tern_2bit, d_ap_f16, d_dyb_proj,
                        tau, sc_tern, r_s, r_fast, r_tot, i_q, d_dx_out
                    );
                }
            }
            __syncthreads();
        }
    }
}

/*
 * Exact Mixed-Scale Fallback 2-Stage 64x64x32 E8 Transpose GEMM Backward + Fused Inverse FWHT-64 Epilogue.
 * - Short-circuits in ~3 us when d_any_ext[0] == 0 (Zero-Sync!); __launch_bounds__(256, 1) -> 0 B spill!
 */
__global__ void __launch_bounds__(256, 1) scar_e8_vernier_bwd_dxrot_kernel(
    const float* __restrict__ d_dy,
    const int32_t* __restrict__ d_row_exp,
    const uint8_t* __restrict__ d_row_flags,
    const uint32_t* __restrict__ d_any_ext,
    const uint8_t* __restrict__ d_codes_u8,
    const uint16_t* __restrict__ d_shells_u16,
    const void* __restrict__ d_vor,
    uint32_t vernier_bits,
    const float* __restrict__ d_signs,
    const uint8_t* __restrict__ d_a_tern_2bit,
    const __half* __restrict__ d_ap_f16,
    const float* __restrict__ d_dyb_proj,
    const float* __restrict__ d_tau_gamma,
    float host_tau,
    float host_gamma,
    float* d_exact_scratch, /* [N, I] exact K-loop partial buffer (may alias d_dx_out safely!) */
    float* d_dx_out,        /* [N, I] final unscaled dx output */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    const uint32_t* __restrict__ d_N_active,
    int paired_128 = 0
) {
    if (d_any_ext != nullptr && d_any_ext[0] == 0u) return;
    const int tid  = (int)threadIdx.x; /* 0..255 (8 warps) */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t tile_m = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_E8_BWD, &tile_m, &tile_y);
    const size_t m0 = (size_t)tile_m * (size_t)SCAR_DEKKER_TILE_64;
    const size_t n_sz = (N > 0) ? (size_t)N : 0ULL;
    const size_t o_sz = (O > 0) ? (size_t)O : 0ULL;
    const size_t i_sz = (I > 0) ? (size_t)I : 0ULL;
    const size_t n_lim = (size_t)scar_dev_clamp_active_rows(N, d_N_active);
    if (m0 >= n_lim) return;
    const bool tile_has_ext = (paired_128 != 0)
        ? scar_dev_e8_tile_has_ext<128>(d_row_flags, m0 & ~127ULL, n_lim, tid)
        : scar_dev_e8_tile64_has_ext(d_row_flags, m0, n_lim, tid);
    if (!tile_has_ext) return;

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : scar_dev_sanitize(host_tau);
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : scar_dev_sanitize(host_gamma);
    __shared__ ScarDekkerWmmaSmem64x64K32E8 sm;
    __shared__ uint4 s_e8_h16[256];
    s_e8_h16[tid] = c_lut_e8_h16[tid];

    const size_t i_bytes = i_sz >> 3;
    const size_t i_sh    = i_sz >> 6;
    const size_t i_q     = (r_s > 0) ? (size_t)scar_ternary_row_bytes((uint32_t)I) : 0ULL;
    const int r_tot      = r_s + r_fast;
    const bool has_shells = (d_shells_u16 != nullptr);
    const bool has_vor = (vernier_bits != 0u && d_vor != nullptr);
    float sc_base = tau / sqrtf((float)I);
    float sc_tern = (r_s > 0) ? (gam / sqrtf((float)((double)I * (double)r_s))) : 0.0f;

    const int a_row = tid >> 2;
    const size_t a_col0 = (size_t)((tid & 3) * 8);
    const size_t gm_a = m0 + (size_t)a_row;
    const bool a_row_valid = (gm_a < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm_a]));
    const float* dy_row_a = a_row_valid ? (d_dy + gm_a * o_sz) : nullptr;
    const int e_dy_a = a_row_valid ? d_row_exp[gm_a] : 0;
    float dy_s1 = 1.0f, dy_s2 = 1.0f;
    if (e_dy_a != 0) {
        scar_dev_pow2_2step_neg_exp(e_dy_a, &dy_s1, &dy_s2);
    }

    const int c_b      = tid & 7;
    const int lane_o   = tid >> 3;
    const int col_base = c_b << 3;
    const size_t n_k   = (o_sz + 31ULL) >> 5;

    #pragma unroll 1
    for (size_t i0 = (size_t)tile_y * (size_t)SCAR_DEKKER_TILE_64; i0 < i_sz; i0 += (size_t)gridDim.y * (size_t)SCAR_DEKKER_TILE_64) {
        ScarDekkerWmmaAcc64x64E8 acc;
        scar_dev_dekker_wmma_64x64_e8_init(sm, acc, tid);

        const size_t k_byte = (i0 >> 3) + (size_t)c_b;
        const size_t sh_blk = i0 >> 6;
        const size_t i_col  = i0 + (size_t)col_base;
        const bool i_valid  = (i_col < i_sz);

        if (n_k > 0u) {
            float va0[8];
            scar_dev_load_sanitized_f32<8, true, false>(dy_row_a, a_col0, o_sz, a_row_valid, va0);
            const size_t go0 = (size_t)lane_o;
            const bool v_ok = (go0 < o_sz && i_valid);
            uint8_t c0 = v_ok ? d_codes_u8[go0 * i_bytes + k_byte] : 0u;
            uint8_t sh0 = (v_ok && has_shells) ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go0 * i_sh + sh_blk], (uint32_t)c_b) : 0u;
            uint64_t vr0 = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go0, i_col, i_sz, v_ok);
            scar_dev_scale_reg8_2step(va0, e_dy_a, dy_s1, dy_s2);
            scar_dev_dekker_pack_a64x32_stage_from_reg8(sm, acc, 0, va0, tid);
            scar_dev_store_b64x32_bwd_h16(
                sm.u.st[0].ab.b_hi, c0, sh0, has_shells, vr0, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
            );
            __syncthreads();
        }

        #pragma unroll 1
        for (size_t k_idx = 0u; k_idx < n_k; ++k_idx) {
            const int cur = (int)(k_idx & 1u);
            const int nxt = cur ^ 1;
            const size_t o_next = (k_idx + 1u) << 5;
            const bool has_next = (o_next < o_sz);

            float va_next[8];
            uint8_t c_next = 0u, sh_next = 0u;
            uint64_t vr_next = 0ULL;
            bool v_ok = false;
            if (has_next) {
                scar_dev_load_sanitized_f32<8, true, false>(dy_row_a, o_next + a_col0, o_sz, a_row_valid, va_next);
                const size_t go_n = o_next + (size_t)lane_o;
                v_ok = (go_n < o_sz && i_valid);
                if (v_ok) c_next = d_codes_u8[go_n * i_bytes + k_byte];
                if (v_ok && has_shells) sh_next = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)d_shells_u16[go_n * i_sh + sh_blk], (uint32_t)c_b);
                vr_next = scar_dev_prefetch_e8_vernier_raw(d_vor, vernier_bits, go_n, i_col, i_sz, v_ok);
            }

            scar_dev_dekker_wmma_step_64x64_k32_e8(
                sm, acc, cur, d_exact_scratch, m0, i0, n_lim, i_sz, i_sz, tid
            );

            if (has_next) {
                scar_dev_scale_reg8_2step(va_next, e_dy_a, dy_s1, dy_s2);
                scar_dev_dekker_pack_a64x32_stage_from_reg8(sm, acc, nxt, va_next, tid);
                scar_dev_store_b64x32_bwd_h16(
                    sm.u.st[nxt].ab.b_hi, c_next, sh_next, has_shells, vr_next, v_ok, s_e8_h16, vernier_bits, has_vor, col_base, lane_o
                );
            }
            __syncthreads();
        }

        double acc_sc = scar_dev_dekker_wmma_64x64_e8_finalize(sm, acc, tid);

        #pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            int rm = warp + u * 8;
            size_t gm = m0 + (size_t)rm;
            if (gm < n_sz) {
                const int cn0 = lane << 1;
                const size_t out_idx0 = gm * i_sz + i0 + (size_t)cn0;
                double dx_rot0 = (gm < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm]))
                    ? (scar_dev_dekker_wmma_64x64_e8_read_elem_f64(sm, acc_sc, d_exact_scratch, rm, cn0,     out_idx0)     * (double)sc_base)
                    : 0.0;
                double dx_rot1 = (gm < n_lim && !scar_dev_e8_row_is_zero(d_row_flags[gm]))
                    ? (scar_dev_dekker_wmma_64x64_e8_read_elem_f64(sm, acc_sc, d_exact_scratch, rm, cn0 + 1, out_idx0 + 1) * (double)sc_base)
                    : 0.0;
                scar_dev_e8_bwd_fused_fwht_row_warp32(
                    dx_rot0, dx_rot1, gm, i0, n_lim, i_sz, lane,
                    d_row_exp, d_row_flags, d_signs, d_a_tern_2bit, d_ap_f16, d_dyb_proj,
                    tau, sc_tern, r_s, r_fast, r_tot, i_q, d_dx_out
                );
            }
        }
        __syncthreads();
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
    const uint32_t* d_N_active,
    const uint16_t* d_shells_u16,
    int fast_1slice
) {
    if (N <= 0 || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    int r_tot  = eff_rs + eff_rf;

    auto ptr_overlap = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) -> bool {
        if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
        uintptr_t a0 = (uintptr_t)a, b0 = (uintptr_t)b;
        uintptr_t a1 = a0 + a_bytes, b1 = b0 + b_bytes;
        return (a0 < b1) && (b0 < a1);
    };

    size_t dy_bytes  = (size_t)N * (size_t)O * sizeof(float);
    size_t dx_bytes  = (size_t)N * (size_t)I * sizeof(float);
    size_t rot_bytes = SCAR_ALIGN64(dx_bytes);
    size_t dyb_bytes = SCAR_ALIGN64((size_t)N * (size_t)scar_op_xa_scratch_per_row_floats((uint32_t)r_tot) * sizeof(float));

    const bool dy_aliases_out = ptr_overlap(d_dy, dy_bytes, d_dx_out, dx_bytes);
    const bool scratch_free_for_out = (d_dx_rot_scratch != nullptr) &&
        !ptr_overlap(d_dx_rot_scratch, dx_bytes, d_dy, dy_bytes) &&
        !ptr_overlap(d_dx_rot_scratch, dx_bytes, d_dx_out, dx_bytes) &&
        !ptr_overlap(d_dx_rot_scratch, dx_bytes, d_dyb_scratch, dyb_bytes);

    uint8_t* tmp_alloc = nullptr;
    size_t tmp_need = ((dy_aliases_out && !scratch_free_for_out) ? rot_bytes : 0ULL) + (d_dyb_scratch ? 0ULL : dyb_bytes);
    if (tmp_need > 0ULL) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_alloc, tmp_need, stream));
    }

    size_t tmp_off = 0ULL;
    float* dx_eff_out = d_dx_out;
    if (dy_aliases_out) {
        if (scratch_free_for_out) {
            dx_eff_out = d_dx_rot_scratch;
        } else {
            dx_eff_out = (float*)(void*)(tmp_alloc + tmp_off);
            tmp_off += rot_bytes;
        }
    }
    float* dyb_buf = d_dyb_scratch;
    if (!dyb_buf) {
        dyb_buf = (float*)(void*)(tmp_alloc + tmp_off);
    }

    const bool eff_fast_1slice = (fast_1slice != 0);
    const size_t dy_prepack_bytes = eff_fast_1slice
        ? ((size_t)N * (size_t)O * sizeof(uint16_t))
        : dy_bytes;
    const bool o_fits_prepack = eff_fast_1slice ? ((size_t)O <= 2ULL * (size_t)I) : (O <= I);
    const bool use_dy_prepack = (!dy_aliases_out) &&
        o_fits_prepack && ((O & 63) == 0) &&
        (d_dx_rot_scratch != nullptr) &&
        scar_cuda_ptr_is_device_aligned(d_dx_rot_scratch, 16u) &&
        !ptr_overlap(d_dx_rot_scratch, dy_prepack_bytes, d_dy, dy_bytes) &&
        !ptr_overlap(d_dx_rot_scratch, dy_prepack_bytes, dx_eff_out, dx_bytes) &&
        !ptr_overlap(d_dx_rot_scratch, dy_prepack_bytes, dyb_buf, dyb_bytes);
    float* d_dy_prepack = use_dy_prepack ? d_dx_rot_scratch : nullptr;

    float* d_dyb_proj = dyb_buf;
    int32_t* d_row_exp = (int32_t*)(dyb_buf + (size_t)N * (size_t)r_tot);
    uint8_t* d_row_flags = (uint8_t*)(d_row_exp + N);
    uint32_t* d_any_ext = scar_e8_any_ext_ptr(d_row_flags, N);

    cudaError_t err = cudaSuccess;
    if (d_any_ext != nullptr) {
        err = cudaMemsetAsync(d_any_ext, 0, sizeof(uint32_t), stream);
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    scar_dy_2e_prep_bwd_kernel<<<N, 128, 0, stream>>>(
        d_dy, d_dy_prepack, d_row_exp, d_row_flags, d_any_ext, N, O, d_N_active, (int)eff_fast_1slice
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    if (r_tot > 0) {
        unsigned gy_lr = (unsigned)((r_tot + 15) / 16);
        if (gy_lr > 65535u) gy_lr = 65535u;
        dim3 grid_lr((unsigned)N, gy_lr, 1u);
        scar_lowrank_proj_bwd_kernel<<<grid_lr, 128, 0, stream>>>(
            d_dy, d_row_exp, d_row_flags,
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

    unsigned n_tiles_bwd = (unsigned)(((uint64_t)(unsigned)N + (uint64_t)(SCAR_DEKKER_TILE_64 - 1u)) / (uint64_t)SCAR_DEKKER_TILE_64);
    unsigned i_tiles = (unsigned)(((uint64_t)(unsigned)I + (uint64_t)(SCAR_DEKKER_TILE_64 - 1u)) / (uint64_t)SCAR_DEKKER_TILE_64);
    unsigned gy_bwd = (i_tiles > 65535u) ? 65535u : i_tiles;
    dim3 grid_bwd(n_tiles_bwd, gy_bwd, 1u);
    if (eff_fast_1slice) {
        unsigned n_tiles_1s = (unsigned)(((uint64_t)(unsigned)N + 127ULL) / 128ULL);
        dim3 grid_bwd_1s(n_tiles_1s, gy_bwd, 1u);
        if (use_dy_prepack) {
            scar_e8_vernier_bwd_dxrot_1slice_kernel<true><<<grid_bwd_1s, 256, 0, stream>>>(
                d_dy_prepack, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
                d_signs_in, eff_rs > 0 ? d_a_tern_2bit : nullptr, eff_rf > 0 ? d_ap_f16 : nullptr,
                r_tot > 0 ? d_dyb_proj : nullptr, d_tau_gamma, host_tau_base, host_gamma_scar,
                dx_eff_out, N, O, I, eff_rs, eff_rf, d_N_active
            );
        } else {
            scar_e8_vernier_bwd_dxrot_1slice_kernel<false><<<grid_bwd_1s, 256, 0, stream>>>(
                d_dy, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
                d_signs_in, eff_rs > 0 ? d_a_tern_2bit : nullptr, eff_rf > 0 ? d_ap_f16 : nullptr,
                r_tot > 0 ? d_dyb_proj : nullptr, d_tau_gamma, host_tau_base, host_gamma_scar,
                dx_eff_out, N, O, I, eff_rs, eff_rf, d_N_active
            );
        }
    } else if (use_dy_prepack) {
        scar_e8_vernier_bwd_dxrot_fast_kernel<true><<<grid_bwd, 256, 0, stream>>>(
            d_dy_prepack, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
            d_signs_in, eff_rs > 0 ? d_a_tern_2bit : nullptr, eff_rf > 0 ? d_ap_f16 : nullptr,
            r_tot > 0 ? d_dyb_proj : nullptr, d_tau_gamma, host_tau_base, host_gamma_scar,
            dx_eff_out, N, O, I, eff_rs, eff_rf, d_N_active
        );
    } else {
        scar_e8_vernier_bwd_dxrot_fast_kernel<false><<<grid_bwd, 256, 0, stream>>>(
            d_dy, d_row_exp, d_row_flags, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
            d_signs_in, eff_rs > 0 ? d_a_tern_2bit : nullptr, eff_rf > 0 ? d_ap_f16 : nullptr,
            r_tot > 0 ? d_dyb_proj : nullptr, d_tau_gamma, host_tau_base, host_gamma_scar,
            dx_eff_out, N, O, I, eff_rs, eff_rf, d_N_active
        );
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }
    float* d_exact_scratch = (!use_dy_prepack && scratch_free_for_out) ? d_dx_rot_scratch : dx_eff_out;
    scar_e8_vernier_bwd_dxrot_kernel<<<grid_bwd, 256, 0, stream>>>(
        d_dy, d_row_exp, d_row_flags, d_any_ext, d_codes_u8, d_shells_u16, d_vor, vernier_bits,
        d_signs_in, eff_rs > 0 ? d_a_tern_2bit : nullptr, eff_rf > 0 ? d_ap_f16 : nullptr,
        r_tot > 0 ? d_dyb_proj : nullptr, d_tau_gamma, host_tau_base, host_gamma_scar,
        d_exact_scratch, dx_eff_out, N, O, I, eff_rs, eff_rf, d_N_active, (int)eff_fast_1slice
    );
    err = cudaGetLastError();
    if (err == cudaSuccess && dy_aliases_out) {
        err = cudaMemcpyAsync(d_dx_out, dx_eff_out, dx_bytes, cudaMemcpyDeviceToDevice, stream);
    }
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

/* Single-source Law-6 pure-.shared Block-64 Cholesky inverse core (shared by prec_mats and V1 nullspace):
 * Expects SPD-regularized s_m[64][65] already loaded in SMEM; writes post_scale * (s_m)^{-1} to dst[64x64].
 * When AbortOnNonSpd == true, aborts cleanly (returns 0 across entire CTA) if any Cholesky pivot <= diag_floor. */
template <bool AbortOnNonSpd>
SCAR_DEV int scar_dev_block64_cholesky_inv_smem256(
    float (&s_m)[64][65],
    float (&s_bcast)[4],
    double diag_floor,
    double post_scale,
    float* __restrict__ dst,
    int tid
) {
    /* Step 1: In-place Cholesky factorization A = L L^T in lower triangle of s_m */
    if (tid == 0) s_bcast[0] = 1.0f;
    __syncthreads();
    #pragma unroll 1
    for (int k = 0; k < 64; ++k) {
        if (tid == 0) {
            float raw_diag = s_m[k][k];
            bool ok_spd = ((double)raw_diag > diag_floor) && scar_isfinite_f32(raw_diag);
            if constexpr (AbortOnNonSpd) {
                if (!ok_spd) s_bcast[0] = 0.0f;
            }
            float diag = ok_spd ? raw_diag : 1e-6f;
            float l_kk = sqrtf(diag);
            s_m[k][k] = l_kk;
            s_bcast[1] = ok_spd ? (1.0f / l_kk) : 0.0f;
        }
        __syncthreads();
        if constexpr (AbortOnNonSpd) {
            if (s_bcast[0] == 0.0f) return 0;
        }
        float inv_lkk = s_bcast[1];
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

    /* Zero strictly upper triangle so we can store L^{-1}^T cleanly */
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
    return 1;
}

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
    __shared__ float s_bcast[4];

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
    int warp = tid >> 5;
    int lane = tid & 31;
    float amax = scar_dev_coop256_reduce_amax_f32(lmax, warp, lane);

    if (tid == 0) {
        float ref_max = fmaxf(amax, ridge_c);
        float s1 = 1.0f, s2 = 1.0f;
        if (ref_max > 0.0f) {
            float inv1 = 1.0f, inv2 = 1.0f;
            int e_exp = 0, is_z = 0;
            scar_pow2_scales_from_amax_2e(ref_max, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
            float amax_sc  = (amax * s1) * s2;
            float ridge_sc = (ridge_c * s1) * s2;
            float ref_sc   = fmaxf(amax_sc, ridge_sc);
            s_bcast[0] = fmaxf(amax_sc * 1e-5f, fmaxf(ridge_sc, 1e-6f * ref_sc));
        } else {
            s_bcast[0] = 1.0f;
        }
        s_bcast[2] = s1;
        s_bcast[3] = s2;
    }
    __syncthreads();
    float eff_ridge = s_bcast[0];
    float sc_s1     = s_bcast[2];
    float sc_s2     = s_bcast[3];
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

    double post_scale = (double)sc_s1 * (double)sc_s2 * scale_d;
    (void)scar_dev_block64_cholesky_inv_smem256<false>(s_m, s_bcast, 1e-8, post_scale, dst, tid);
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

/* Scale-invariant Block-64 V1 Kalman Nullspace Projector:
 *   P_null = lambda_eff * (C_sym + lambda_eff * I_64)^(-1), lambda_eff = 1e-2 * tr(C) / 64,
 * evaluated after 2^E prescaling so subnormals (5.6e-41f) through FLT_MAX are 100% scale-invariant
 * (0.25% uniform leakage vs 47%-97% under I - C/tr(C) or unscaled ridge). */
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

    __shared__ float s_m[64][65];
    __shared__ float s_bcast[4];

    const float* src = d_cum_cov + (size_t)b * 4096ULL;
    float* dst       = d_null_out + (size_t)b * 4096ULL;

    double tr_part = 0.0;
    if (tid < 64) {
        float diag = fmaxf(scar_dev_sanitize(src[tid * 64 + tid]), 0.0f);
        tr_part = (double)diag;
    }
    double tr_raw = scar_dev_coop256_reduce_sum_f64(tr_part, warp, lane);

    float lmax = 0.0f;
    for (int idx = tid; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        float a  = scar_dev_sanitize(src[r * 64 + c]);
        float at = scar_dev_sanitize(src[c * 64 + r]);
        float sym = 0.5f * a + 0.5f * at;
        if (r == c && sym < 0.0f) sym = 0.0f;
        s_m[r][c] = sym;
        float av = fabsf(sym);
        if (av > lmax) lmax = av;
    }
    float amax = scar_dev_coop256_reduce_amax_f32(lmax, warp, lane);

    if (!(tr_raw > SCAR_V1_NULLSPACE_TRACE_EPS_F64) || !(amax > 0.0f)) {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            dst[idx] = (r == c) ? 1.0f : 0.0f;
        }
        return;
    }

    if (tid == 0) {
        float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
        int e_exp = 0, is_z = 0;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
        s_bcast[2] = s1;
        s_bcast[3] = s2;
    }
    __syncthreads();
    float sc_s1 = s_bcast[2];
    float sc_s2 = s_bcast[3];
    if (sc_s1 != 1.0f || sc_s2 != 1.0f) {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            s_m[r][c] = (s_m[r][c] * sc_s1) * sc_s2;
        }
        __syncthreads();
    }

    double tr_sc_part = 0.0;
    if (tid < 64) {
        tr_sc_part = (double)fmaxf(s_m[tid][tid], 0.0f);
    }
    double tr_sc = scar_dev_coop256_reduce_sum_f64(tr_sc_part, warp, lane);
    double amax_sc = (double)((amax * sc_s1) * sc_s2);
    double lambda_sc = SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64 * (tr_sc / 64.0);
    if (!(lambda_sc > 0.0)) lambda_sc = 1e-6 * ((amax_sc > 0.0) ? amax_sc : 1.0);

    if (tid < 64) {
        s_m[tid][tid] += (float)lambda_sc;
    }
    __syncthreads();

    /* Prescale (s1 * s2) cancels algebraically in lambda_sc * (C_sc + lambda_sc * I)^(-1)!
     * On non-PSD input covariance, abort Cholesky cleanly and fall back to bounded diagonal Tikhonov (matches C99). */
    double v1_diag_floor = fmax(1e-8, 1e-12 * (amax_sc + lambda_sc));
    int spd_ok = scar_dev_block64_cholesky_inv_smem256<true>(s_m, s_bcast, v1_diag_floor, lambda_sc, dst, tid);
    if (!spd_ok) {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            if (r == c) {
                double di = (double)((fmaxf(scar_dev_sanitize(src[r * 64 + r]), 0.0f) * sc_s1) * sc_s2);
                dst[idx] = (float)(lambda_sc / (di + lambda_sc));
            } else {
                dst[idx] = 0.0f;
            }
        }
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
    float* __restrict__ d_row_scale,   /* [R] optional trust-region row scale or NULL */
    int R,
    int D,
    float mom
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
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
    p_amax = scar_dev_coop128_reduce_amax_f32(p_amax, warp, lane);
    g_amax = scar_dev_coop128_reduce_amax_f32(g_amax, warp, lane);

    float ps1, ps2, pinv1, pinv2;
    int pe, piz;
    scar_pow2_scales_from_amax_2e(p_amax, &ps1, &ps2, &pinv1, &pinv2, &pe, &piz);

    double p_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pv = piz ? 0.0f : ((scar_dev_sanitize(p_row[c]) * ps1) * ps2);
        p_sq += (double)pv * (double)pv;
    }
    double p_sq_tot = scar_dev_coop128_reduce_sum_f64(p_sq, warp, lane);
    float inv_pnrm = (float)scar_safe_inv_sqrt_f64(p_sq_tot, 1e-16, 1);

    float gs1, gs2, ginv1, ginv2;
    int ge, giz;
    scar_pow2_scales_from_amax_2e(g_amax, &gs1, &gs2, &ginv1, &ginv2, &ge, &giz);
    /* Only scale g down if huge (> SCAR_UVV_GRAD_PRESCALE_AMAX_F32) so normal small gradients preserve relative magnitude */
    bool scale_g = (!giz) && (g_amax > SCAR_UVV_GRAD_PRESCALE_AMAX_F32);

    double dot_gp = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = piz ? ((c == 0) ? 1.0f : 0.0f) : (((scar_dev_sanitize(p_row[c]) * ps1) * ps2) * inv_pnrm);
        p_row[c] = pu;
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        dot_gp += (double)gv * (double)pu;
    }
    double d_dot_gp = scar_dev_coop128_reduce_sum_f64(dot_gp, warp, lane);

    /* Update v = mom_c * v + g_perp, project onto T_p S^{D-1}, form look = g_perp + mom_c * v */
    double dot_vp = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = p_row[c];
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        double g_perp = (double)gv - d_dot_gp * (double)pu;
        float v_in = scar_dev_clamp_finite(v_row[c], -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
        double vn_d = (double)mom_c * (double)v_in + g_perp;
        float vn = scar_dev_clamp_f64_to_f32(vn_d);
        v_row[c] = vn;
        dot_vp += (double)vn * (double)pu;
    }
    double d_dot_vp = scar_dev_coop128_reduce_sum_f64(dot_vp, warp, lane);

    double look_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float pu = p_row[c];
        float gv = giz ? 0.0f : (scale_g ? ((scar_dev_sanitize(g_row[c]) * gs1) * gs2) : scar_dev_sanitize(g_row[c]));
        double g_perp = (double)gv - d_dot_gp * (double)pu;
        float v_cl = scar_dev_clamp_finite(
            scar_dev_clamp_f64_to_f32((double)v_row[c] - d_dot_vp * (double)pu),
            -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32
        );
        v_row[c] = v_cl;
        float lk = scar_dev_clamp_f64_to_f32(g_perp + (double)mom_c * (double)v_cl);
        l_row[c] = lk;
        look_sq += (double)lk * (double)lk;
    }
    if (d_row_scale != nullptr) {
        double lk_tot = scar_dev_coop128_reduce_sum_f64(look_sq, warp, lane);
        if (tid == 0) {
            if (giz) {
                /* Unseen row with exact zero gradient: decay velocity cleanly without phantom constant-angle drift */
                d_row_scale[r] = 0.0f;
            } else if (scale_g || !scar_isfinite_f64(lk_tot)) {
                /* Huge gradient (prescaled by 2^E or overflowed): full trust-region step (never NaN -> 0!) */
                d_row_scale[r] = 1.0f;
            } else {
                double lk_nrm = sqrt(fmax(lk_tot, 0.0));
                d_row_scale[r] = (lk_nrm > 0.0)
                    ? (float)(lk_nrm / (lk_nrm + (double)SCAR_MUON_TRUST_REGION_REF_F32))
                    : 0.0f;
            }
        }
    }
    scar_dev_row_sq_clamp_and_accum_tile<128>(l_row, D, look_sq, d_frob_sq_tile, r >> 5, tid, warp, lane);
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

/* Shared 32x32 symmetric mirror + B = b * G + c * (G @ G) epilogue (used by single-pass & Split-K NS Gram!) */
SCAR_DEV void scar_dev_ns_tile32_sym_bmat_from_sg(
    float s_g[32][33],
    float* dst_b,
    int r_cnt,
    int tid
) {
    for (int idx = tid; idx < 1024; idx += 128) {
        int i = idx >> 5;
        int j = idx & 31;
        if (i > j && i < r_cnt && j < r_cnt) s_g[i][j] = s_g[j][i];
    }
    __syncthreads();

    /* B = -4.7750 * G + 2.0315 * (G @ G) */
    for (int idx = tid; idx < 1024; idx += 128) {
        int i = idx >> 5;
        int j = idx & 31;
        float g2 = 0.0f;
        if (i < r_cnt && j < r_cnt) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                g2 += s_g[i][k] * s_g[k][j];
            }
            dst_b[i * 32 + j] = SCAR_MUON_NS_B * s_g[i][j] + SCAR_MUON_NS_C * g2;
        } else {
            dst_b[i * 32 + j] = 0.0f;
        }
    }
}

/* Shared 32x32 symmetric Gram range accumulator X[r0..r0+r_cnt, c_beg..c_end) @ X^T via persistent Dekker-WMMA. */
SCAR_DEV void scar_dev_ns_tile32_gram_range(
    const float* d_x,
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    int r0,
    int r_cnt,
    int D,
    size_t c_beg,
    size_t c_end,
    int tid
) {
    scar_dev_dekker_wmma_acc32x32_init(sm, acc, tid);
    const int lr = tid >> 2;                       /* 0..31 */
    const size_t lcol0 = (size_t)((tid & 3) * 16); /* 0, 16, 32, 48 */
    const bool r_valid = (lr < r_cnt);
    const size_t d_sz = (size_t)D;
    const float* x_row_l = r_valid ? (d_x + (size_t)(r0 + lr) * d_sz) : nullptr;
    float dummy_b[16];
    #pragma unroll 1
    for (size_t c0 = c_beg; c0 < c_end; c0 += 64ULL) {
        float va[16];
        scar_dev_load_sanitized_f32<16, true, true>(x_row_l, c0 + lcol0, c_end, r_valid, va);
        scar_dev_dekker_wmma_step_32x32_k64_persist_reg<false, true, true>(sm, acc, va, dummy_b, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(sm, acc, tid);
}

/* One Quintic Newton-Schulz step on 32-row tiles (M5.5 Dekker-WMMA Tensor Core):
 *   XX^T [32, 32] -> B = b * XX^T + c * (XX^T)^2 -> X_next = a * X + B @ X
 *   with (a, b, c) = (3.4445f, -4.7750f, 2.0315f), 128 threads = 4 warps. */
__global__ void scar_ns_tile32_gram_bmat_kernel(
    const float* __restrict__ d_x,
    float* __restrict__ d_bmat, /* [num_tiles, 32, 32] */
    int R,
    int D
) {
    uint64_t r0_u64 = (uint64_t)blockIdx.x * 32ULL;
    if (R <= 0 || D <= 0 || r0_u64 >= (uint64_t)(unsigned)R) return;
    int tile = (int)blockIdx.x;
    int r0 = (int)r0_u64;
    int r_cnt = (R - r0 >= 32) ? 32 : (R - r0);

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ float s_g[32][33];
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_ns_tile32_gram_range(d_x, sm, acc, r0, r_cnt, D, 0ULL, (size_t)D, tid);

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int i = idx >> 5;
        int j = idx & 31;
        s_g[i][j] = (i < r_cnt && j < r_cnt) ? scar_dev_clamp_f64_to_f32(acc.acc8[u]) : 0.0f;
    }
    __syncthreads();
    scar_dev_ns_tile32_sym_bmat_from_sg(s_g, d_bmat + (size_t)tile * 1024ULL, r_cnt, tid);
}

/* M5.12 Split-K Gram accumulator for low-tile-count wide-D NS (saturates 108 SMs when n_tiles < 64 && D >= 1024). */
__global__ void scar_ns_tile32_gram_part_kernel(
    const float* __restrict__ d_x,
    float* __restrict__ d_gram_out, /* [num_tiles, 32, 32] zeroed before launch (upper-tri accumulated) */
    int R,
    int D
) {
    uint64_t r0_u64 = (uint64_t)blockIdx.x * 32ULL;
    if (R <= 0 || D <= 0 || r0_u64 >= (uint64_t)(unsigned)R) return;
    int tile = (int)blockIdx.x;
    int r0 = (int)r0_u64;
    int r_cnt = (R - r0 >= 32) ? 32 : (R - r0);

    uint32_t split_k = gridDim.y;
    uint32_t kz = blockIdx.y;
    uint64_t c_beg64 = 0ULL, c_end64 = (uint64_t)(unsigned)D;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)D, split_k, kz, 6u, &c_beg64, &c_end64);
    if (c_beg64 >= c_end64) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_ns_tile32_gram_range(d_x, sm, acc, r0, r_cnt, D, (size_t)c_beg64, (size_t)c_end64, tid);

    float* dst_g = d_gram_out + (size_t)tile * 1024ULL;
    const double part_cap = scar_dev_atomic_grad_cap_f64((double)split_k, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int i = idx >> 5;
        int j = idx & 31;
        if (i <= j && i < r_cnt && j < r_cnt) {
            scar_dev_store_or_atomic_add_capped_f64_to_f32(&dst_g[i * 32 + j], acc.acc8[u], (int)split_k, part_cap);
        }
    }
}

/* M5.12 In-place symmetric mirror + B = b * G + c * (G @ G) finisher after Split-K NS Gram accumulation. */
__global__ void scar_ns_tile32_bmat_from_gram_kernel(
    float* __restrict__ d_bmat, /* [num_tiles, 32, 32] in: upper-tri G, out: B */
    int R
) {
    uint64_t r0_u64 = (uint64_t)blockIdx.x * 32ULL;
    if (R <= 0 || r0_u64 >= (uint64_t)(unsigned)R) return;
    int tile = (int)blockIdx.x;
    int r0 = (int)r0_u64;
    int r_cnt = (R - r0 >= 32) ? 32 : (R - r0);

    int tid = (int)threadIdx.x; /* 128 threads */
    __shared__ float s_g[32][33];
    float* dst_b = d_bmat + (size_t)tile * 1024ULL;
    for (int idx = tid; idx < 1024; idx += 128) {
        int i = idx >> 5;
        int j = idx & 31;
        s_g[i][j] = (i <= j && i < r_cnt && j < r_cnt) ? scar_dev_sanitize(dst_b[i * 32 + j]) : 0.0f;
    }
    __syncthreads();
    scar_dev_ns_tile32_sym_bmat_from_sg(s_g, dst_b, r_cnt, tid);
}

__global__ void scar_ns_tile32_apply_kernel(
    const float* __restrict__ d_x_in,
    const float* __restrict__ d_bmat,
    float* __restrict__ d_x_out,
    int R,
    int D
) {
    uint64_t r0_u64 = (uint64_t)blockIdx.x * 32ULL;
    if (R <= 0 || D <= 0 || r0_u64 >= (uint64_t)(unsigned)R) return;
    int tile = (int)blockIdx.x;
    int r0 = (int)r0_u64;
    int r_cnt = (R - r0 >= 32) ? 32 : (R - r0);

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    __shared__ ScarDekkerWmmaSmem32x64K32 sm;
    __shared__ float s_x_raw[32][65];

    /* Pack B[32, 32] ONCE outside the column loop! */
    const float* src_b = d_bmat + (size_t)tile * 1024ULL;
    float vb8[8];
    int rb = tid >> 2;
    int sub_b = tid & 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = j * 4 + sub_b;
        vb8[j] = (rb < r_cnt && col < r_cnt) ? scar_dev_sanitize(src_b[rb * 32 + col]) : 0.0f;
    }
    scar_dev_dekker_pack_l32x32_from_reg8(sm, vb8, tid);

    const int row8 = tid >> 4;        /* 0..7 */
    const int c4   = (tid & 15) << 2; /* 0, 4, ..., 60 */
    const size_t d_sz = (size_t)D;

    #pragma unroll 1
    for (size_t c0 = (size_t)blockIdx.y * 64ULL; c0 < d_sz; c0 += (size_t)gridDim.y * 64ULL) {
        const bool in_v4 = scar_dev_tile64_vec4_aligned(d_x_in, d_sz, c0, d_sz);
        if (in_v4) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = row8 + (u << 3);
                float4 v4 = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r < r_cnt) {
                    v4 = *reinterpret_cast<const float4*>(d_x_in + (size_t)(r0 + r) * d_sz + c0 + (size_t)c4);
                    v4.x = scar_dev_sanitize(v4.x);
                    v4.y = scar_dev_sanitize(v4.y);
                    v4.z = scar_dev_sanitize(v4.z);
                    v4.w = scar_dev_sanitize(v4.w);
                }
                s_x_raw[r][c4 + 0] = v4.x;
                s_x_raw[r][c4 + 1] = v4.y;
                s_x_raw[r][c4 + 2] = v4.z;
                s_x_raw[r][c4 + 3] = v4.w;
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                s_x_raw[r][c] = (r < r_cnt && (c0 + (size_t)c) < d_sz)
                    ? scar_dev_sanitize(d_x_in[(size_t)(r0 + r) * d_sz + (c0 + (size_t)c)])
                    : 0.0f;
            }
        }
        __syncthreads();

        float vx16[16];
        int cx = tid >> 1;
        int k0_x = (tid & 1) * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vx16[j] = s_x_raw[k0_x + j][cx];
        }
        scar_dev_dekker_pack_r32x64_from_reg16(sm, vx16, tid);
        scar_dev_dekker_wmma_exec_32x64_k32<false>(sm, tid);

        const bool out_v4 = scar_dev_tile64_vec4_aligned(d_x_out, d_sz, c0, d_sz);
        if (out_v4) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = row8 + (u << 3);
                if (r < r_cnt) {
                    float4 o4;
                    o4.x = scar_dev_sanitize(SCAR_MUON_NS_A * s_x_raw[r][c4 + 0] + sm.c_out[r][c4 + 0]);
                    o4.y = scar_dev_sanitize(SCAR_MUON_NS_A * s_x_raw[r][c4 + 1] + sm.c_out[r][c4 + 1]);
                    o4.z = scar_dev_sanitize(SCAR_MUON_NS_A * s_x_raw[r][c4 + 2] + sm.c_out[r][c4 + 2]);
                    o4.w = scar_dev_sanitize(SCAR_MUON_NS_A * s_x_raw[r][c4 + 3] + sm.c_out[r][c4 + 3]);
                    *reinterpret_cast<float4*>(d_x_out + (size_t)(r0 + r) * d_sz + c0 + (size_t)c4) = o4;
                }
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                if (r < r_cnt && (c0 + (size_t)c) < d_sz) {
                    d_x_out[(size_t)(r0 + r) * d_sz + (c0 + (size_t)c)] =
                        scar_dev_sanitize(SCAR_MUON_NS_A * s_x_raw[r][c] + sm.c_out[r][c]);
                }
            }
        }
        __syncthreads();
    }
}

/* Single-source Quintic Newton-Schulz multi-step launcher (shared by cuda_riemannian_muon_step & cuda_uvv_step_local_tiled).
 * Automatically enables Split-K Gram when n_tiles < 64 && D >= 1024 to saturate all A100/H100 SMs! */
static inline cudaError_t scar_cuda_launch_ns_tile32_steps(
    float* d_buf0,
    float* d_buf1,
    float* d_bmat,
    int R,
    int D,
    int ns_steps,
    cudaStream_t stream,
    float** out_final_buf
) {
    float* cur = d_buf0;
    float* alt = d_buf1;
    if (R <= 0 || D <= 0 || ns_steps <= 0) {
        if (out_final_buf) *out_final_buf = cur;
        return cudaSuccess;
    }
    uint64_t n_tiles64 = ((uint64_t)(unsigned)R + 31ULL) / 32ULL;
    if (n_tiles64 > (uint64_t)INT32_MAX) {
        if (out_final_buf) *out_final_buf = cur;
        return cudaErrorInvalidValue;
    }
    int n_tiles = (int)n_tiles64;
    size_t d_tiles = (size_t)(((uint64_t)(unsigned)D + 63ULL) / 64ULL);
    unsigned gy_apply = scar_cuda_grid1d_cap(d_tiles);
    dim3 grid_apply((unsigned)n_tiles, gy_apply, 1u);

    int sk = 1;
    if (D >= SCAR_NS_SPLITK_MIN_DIM && n_tiles > 0 && n_tiles < SCAR_NS_SPLITK_MAX_TILES) {
        int want = (SCAR_NS_SPLITK_TARGET_CTAS + n_tiles - 1) / n_tiles;
        int max_d = D / SCAR_NS_SPLITK_MIN_DIM_PER_PART;
        sk = (want < max_d) ? want : max_d;
        if (sk > SCAR_NS_SPLITK_MAX_PARTS) sk = SCAR_NS_SPLITK_MAX_PARTS;
        if (sk < 1) sk = 1;
    }

    for (int it = 0; it < ns_steps; ++it) {
        if (sk > 1) {
            cudaError_t me = cudaMemsetAsync(d_bmat, 0, (size_t)n_tiles * 1024ULL * sizeof(float), stream);
            if (me != cudaSuccess) {
                if (out_final_buf) *out_final_buf = cur;
                return me;
            }
            dim3 grid_sk((unsigned)n_tiles, (unsigned)sk, 1u);
            scar_ns_tile32_gram_part_kernel<<<grid_sk, 128, 0, stream>>>(cur, d_bmat, R, D);
            scar_ns_tile32_bmat_from_gram_kernel<<<(unsigned)n_tiles, 128, 0, stream>>>(d_bmat, R);
        } else {
            scar_ns_tile32_gram_bmat_kernel<<<(unsigned)n_tiles, 128, 0, stream>>>(cur, d_bmat, R, D);
        }
        scar_ns_tile32_apply_kernel<<<grid_apply, 128, 0, stream>>>(cur, d_bmat, alt, R, D);
        float* tmp = cur; cur = alt; alt = tmp;
    }
    if (out_final_buf) *out_final_buf = cur;
    return cudaGetLastError();
}

/* Geodesic Exponential Map Retraction on S^{D-1}: Exp_p(-lr * u_tan).
 * Wave 7A-4: Supports zero-copy out-of-place d_w_in != d_poles (copies p_in -> p_out on every early return!). */
__global__ void scar_muon_geodesic_retract_kernel(
    float* d_poles,                         /* [R, D] output (also input when d_w_in == nullptr) */
    const float* __restrict__ d_u_orth,     /* [R, D] */
    const float* __restrict__ d_null_mats,  /* [D/64, 64, 64] or NULL */
    int R,
    int D,
    float lr,
    const uint32_t* __restrict__ d_active_rows = nullptr,
    int allow_subunit = 0,
    const float* __restrict__ d_row_scale = nullptr,
    const float* d_w_in = nullptr,          /* [R, D] optional read-only input (eliminates D2D cudaMemcpyAsync!) */
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f,
    int ctrl_use_pole_lr = 0
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_blk[64];

    float* p_out = d_poles + (size_t)r * (size_t)D;
    const float* p_in = (d_w_in != nullptr) ? (d_w_in + (size_t)r * (size_t)D) : p_out;
    const bool copy_on_noop = (d_w_in != nullptr && d_w_in != d_poles);
    auto flush_noop = [&]() {
        if (copy_on_noop) {
            for (int c = tid; c < D; c += 128) {
                p_out[c] = scar_dev_sanitize(p_in[c]);
            }
        }
    };
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) {
        flush_noop();
        return;
    }
    const float* u_row = d_u_orth + (size_t)r * (size_t)D;

    /* Tangent projection <u, p> = 0 (smoothly radial inside B^D when allow_subunit && ||p|| < 0.5) */
    double dot1 = 0.0;
    double p_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        double pv = (double)scar_dev_sanitize(p_in[c]);
        dot1 += (double)scar_dev_sanitize(u_row[c]) * pv;
        p_sq += pv * pv;
    }
    float f_dot1 = (float)scar_dev_coop128_reduce_sum_f64(dot1, warp, lane);
    bool is_subunit = (allow_subunit != 0) && (scar_dev_coop128_reduce_sum_f64(p_sq, warp, lane) < SCAR_E8_SUBUNIT_NORM_SQ_THRESH);

    double nrm_sq = 0.0;
    for (int c = tid; c < D; c += 128) {
        float ut = scar_dev_sanitize(u_row[c]) - f_dot1 * scar_dev_sanitize(p_in[c]);
        nrm_sq += (double)ut * (double)ut;
    }
    float u_nrm = (float)sqrt(scar_dev_coop128_reduce_sum_f64(nrm_sq, warp, lane));
    float row_sc = (d_row_scale != nullptr) ? scar_dev_clamp_finite(d_row_scale[r], 0.0f, 1.0f) : 1.0f;
    float eff_lr = (ctrl_use_pole_lr != 0)
        ? scar_dev_ctrl_lr_pole(d_step_ctrl, lr, ctrl_lr_scale)
        : scar_dev_ctrl_lr_e8(d_step_ctrl, lr, ctrl_lr_scale);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f) * row_sc;
    if (!(u_nrm > 1e-8f) || !(lr_c > 0.0f)) {
        flush_noop();
        return;
    }
    float inv_unrm = 1.0f / u_nrm;

    /* Optional V1 Block-64 Nullspace Projection if d_null_mats != NULL */
    double new_sq = 0.0;
    if (d_null_mats && (D & 63) == 0) {
        int n_blk = D >> 6;
        auto v1_proj_blk = [&](int b) -> float {
            if (tid < 64) {
                int c = (b << 6) + tid;
                s_blk[tid] = (scar_dev_sanitize(u_row[c]) - f_dot1 * scar_dev_sanitize(p_in[c])) * inv_unrm;
            }
            __syncthreads();
            float s = 0.0f;
            if (tid < 64) {
                const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
                for (int k = 0; k < 64; ++k) s += nm[k] * s_blk[k];
            }
            __syncthreads();
            return s;
        };

        double dot_v1_p = 0.0;
        #pragma unroll 1
        for (int b = 0; b < n_blk; ++b) {
            float s = v1_proj_blk(b);
            if (tid < 64) dot_v1_p += (double)s * (double)scar_dev_sanitize(p_in[(b << 6) + tid]);
        }
        float f_dv1 = (float)scar_dev_coop128_reduce_sum_f64(dot_v1_p, warp, lane);

        double v1_sq = 0.0;
        #pragma unroll 1
        for (int b = 0; b < n_blk; ++b) {
            float s = v1_proj_blk(b);
            if (tid < 64) {
                float st = s - f_dv1 * scar_dev_sanitize(p_in[(b << 6) + tid]);
                v1_sq += (double)st * (double)st;
            }
        }
        float v1_nrm = (float)sqrt(scar_dev_coop128_reduce_sum_f64(v1_sq, warp, lane));
        if (!(v1_nrm > 1e-8f)) {
            flush_noop();
            return;
        }

        float theta = lr_c * fminf(v1_nrm, 1.5f);
        float c_th = cosf(theta);
        float s_th = sinf(theta) / v1_nrm;

        #pragma unroll 1
        for (int b = 0; b < n_blk; ++b) {
            float s = v1_proj_blk(b);
            if (tid < 64) {
                int c = (b << 6) + tid;
                float pc = scar_dev_sanitize(p_in[c]);
                float st = s - f_dv1 * pc;
                float pn = (is_subunit ? pc : (c_th * pc)) - s_th * st;
                p_out[c] = pn;
                new_sq += (double)pn * (double)pn;
            }
        }
    } else {
        float theta = lr_c;
        float c_th = cosf(theta);
        float s_th = sinf(theta);
        for (int c = tid; c < D; c += 128) {
            float pc = scar_dev_sanitize(p_in[c]);
            float ut = (scar_dev_sanitize(u_row[c]) - f_dot1 * pc) * inv_unrm;
            float pn = (is_subunit ? pc : (c_th * pc)) - s_th * ut;
            p_out[c] = pn;
            new_sq += (double)pn * (double)pn;
        }
    }
    double new_sq_tot = scar_dev_coop128_reduce_sum_f64(new_sq, warp, lane);
    if (!is_subunit || new_sq_tot > 1.0) {
        float inv_nn = 1.0f / fmaxf((float)sqrt(new_sq_tot), 1e-8f);
        for (int c = tid; c < D; c += 128) {
            p_out[c] *= inv_nn;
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
    size_t work_scratch_floats,
    const ScarStepControlBlock* d_step_ctrl
) {
    if (R <= 0 || D <= 0 || (d_step_ctrl == nullptr && !(lr > 0.0f))) return 0;
    if ((size_t)(unsigned)R > (SIZE_MAX / sizeof(float)) / (size_t)(unsigned)D / 4ULL) return -2;

    size_t rd_floats = (size_t)(unsigned)R * (size_t)(unsigned)D;
    size_t n_tiles   = ((size_t)(unsigned)R + 31ULL) / 32ULL;
    if (n_tiles > (size_t)INT32_MAX) return -2;
    size_t req_floats = 2ULL * rd_floats + n_tiles * 1024ULL + n_tiles + (size_t)(unsigned)R + 16ULL;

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
    float* d_row_scale = d_frob + n_tiles;

    cudaError_t err = cudaMemsetAsync(d_frob, 0, n_tiles * sizeof(float), stream);
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    scar_muon_tangent_nesterov_kernel<<<R, 128, 0, stream>>>(
        d_poles, d_grad, d_vel, d_buf0, d_frob, d_row_scale, R, D, momentum
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
        return -((int)err);
    }

    float* cur = d_buf0;
    if (ns_steps > 0 && R >= 2 && D >= 4) {
        scar_ns_tile_fro_norm_kernel<<<R, 128, 0, stream>>>(cur, d_frob, R, D);
        err = scar_cuda_launch_ns_tile32_steps(d_buf0, d_buf1, d_bmat, R, D, ns_steps, stream, &cur);
        if (err != cudaSuccess) {
            if (tmp_alloc) scar_cuda_free_async(tmp_alloc, stream);
            return -((int)err);
        }
    }

    scar_muon_geodesic_retract_kernel<<<R, 128, 0, stream>>>(
        d_poles, cur, d_null_mats, R, D, lr, nullptr, 0, d_row_scale, nullptr, d_step_ctrl, 1.0f, 1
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

/* Wave 7A-4: Split-K + 2^E-Scaled Symmetric Dekker-WMMA Block-64 Input Covariance Accumulator!
 * Saturates 100% of SMs via grid(n_blk, split_k) + Tensor Cores (X_b^T @ X_b reusing A == B).
 * When gridDim.y == 1: writes EMA directly to d_cov_out. When gridDim.y > 1: accumulates raw sum
 * into zeroed d_cov_out (reusing dead accum->d_prec_mats!) followed by scar_uvv_cov64_ema_finalize_kernel. */
__global__ void scar_uvv_batch_cov64_kernel(
    const float* __restrict__ d_x,              /* [N, I] */
    float* __restrict__ d_cov_out,              /* [n_blk, 64, 64] (d_cov_ema if gy==1, else zeroed tmp) */
    int N,
    int I,
    float ema_alpha,
    const uint32_t* __restrict__ d_active_rows
) {
    int b = (int)blockIdx.x;
    int n_blk = I >> 6;
    if (b >= n_blk) return;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) return;

    uint64_t t_beg_u = 0ULL, t_end_u = 0ULL;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)n_act, gridDim.y, blockIdx.y, 5u, &t_beg_u, &t_end_u);
    if (t_beg_u >= t_end_u) return;

    const int tid  = (int)threadIdx.x; /* 256 threads = 8 warps = 4x2 WMMA 16x16 tiles covering 64x64 */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_row = tid >> 2;        /* 0..63 */
    const int sub   = tid & 3;         /* 0..3 */

    union Cov64Smem {
        struct {
            float    s_tr[32][64];                       /* 8,192 B XOR-swizzled coalesced transpose */
            uint16_t a_hi[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B (reused as BOTH A and B!) */
            uint16_t a_lo[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B */
        } st;
        float c_tmp[64][64];                             /* 16,384 B <= 18,432 B (+0 B SMEM!) */
    };
    __shared__ Cov64Smem sm;
    __shared__ float s_wmax[8];

    double acc_f64[16];
    #pragma unroll
    for (int u = 0; u < 16; ++u) acc_f64[u] = 0.0;

    const size_t col0 = (size_t)(b << 6);
    const size_t i_sz = (size_t)I;
    const size_t t_end = (size_t)t_end_u;
    const bool x_vec4 = scar_dev_tile64_vec4_aligned(d_x, i_sz, col0, i_sz);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_hh[2], c_mid[2];
    auto zero_frags = [&]() {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::fill_fragment(c_hh[ni], 0.0f);
            wmma::fill_fragment(c_mid[ni], 0.0f);
        }
    };
    auto flush_frags = [&](int cur_e) {
        __syncthreads();
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            scar_dev_dekker_wmma_fold_hl_frag(c_hh[ni], c_mid[ni]);
            wmma::store_matrix_sync(&sm.c_tmp[wm_base][wn_base + ni * 16], c_hh[ni], 64, wmma::mem_row_major);
        }
        __syncthreads();
        double sc1 = scar_dev_pow2_clamped_f64(cur_e);
        double sc2 = sc1 * sc1;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            acc_f64[u] += (double)scar_dev_sanitize(sm.c_tmp[idx >> 6][idx & 63]) * sc2;
        }
        __syncthreads();
        zero_frags();
    };
    zero_frags();
    int cur_e = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    bool has_pending = false;
#endif

    #pragma unroll 1
    for (size_t t0 = (size_t)t_beg_u; t0 < t_end; t0 += 32u) {
        /* Coalesced 32x64 load clamped to [-SCAR_FP16_MAX_F32, +SCAR_FP16_MAX_F32] into XOR-swizzled SMEM */
        float lmax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int r = (tid >> 4) + q * 16;
            int g = (tid & 15) << 2;
            size_t gn = t0 + (size_t)r;
            float4 fv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gn < t_end) {
                const float* row_p = d_x + gn * i_sz + col0 + (size_t)g;
                if (x_vec4) {
                    fv = *reinterpret_cast<const float4*>(row_p);
                } else {
                    fv.x = row_p[0]; fv.y = row_p[1]; fv.z = row_p[2]; fv.w = row_p[3];
                }
                fv.x = scar_dev_clamp_finite(fv.x, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
                fv.y = scar_dev_clamp_finite(fv.y, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
                fv.z = scar_dev_clamp_finite(fv.z, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
                fv.w = scar_dev_clamp_finite(fv.w, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
            }
            const int c_swz = g ^ ((r >> 3) << 3);
            *reinterpret_cast<float4*>(&sm.st.s_tr[r][c_swz]) = fv;
        }
        float wmax = scar_warp_reduce_max(lmax);
        if (lane == 0) s_wmax[warp] = wmax;
        __syncthreads();
        float tile_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        if (tile_amax == 0.0f) {
            __syncthreads();
            continue;
        }

        float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
        int e_tile = 0, is_z = 1;
        scar_pow2_scales_from_amax_2e(tile_amax, &s1, &s2, &inv1, &inv2, &e_tile, &is_z);
        /* Snap normal range [-4..+2] to e_tile=0 via canonical policy so WMMA fragments stay persistent across tiles */
        if (!is_z && scar_dev_dekker_snap_anchor_exp(e_tile) == 0) {
            e_tile = 0; s1 = 1.0f; s2 = 1.0f;
        }
        float v8[8];
        scar_dev_load_reg8_from_swizzled_32x64_256t(sm.st.s_tr, v8, tid);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (has_pending && e_tile != cur_e) {
            flush_frags(cur_e);
            has_pending = false;
        }
        cur_e = e_tile;
        const int is_fast = (e_tile == 0) ? 1 : 0;
        uint4 hi4, lo4;
        scar_dev_dekker_pack_pair_u32(v8[0], v8[1], 0, is_fast, s1, s2, &hi4.x, &lo4.x);
        scar_dev_dekker_pack_pair_u32(v8[2], v8[3], 0, is_fast, s1, s2, &hi4.y, &lo4.y);
        scar_dev_dekker_pack_pair_u32(v8[4], v8[5], 0, is_fast, s1, s2, &hi4.z, &lo4.z);
        scar_dev_dekker_pack_pair_u32(v8[6], v8[7], 0, is_fast, s1, s2, &hi4.w, &lo4.w);
        *reinterpret_cast<uint4*>(&sm.st.a_hi[r_row][sub << 3]) = hi4;
        *reinterpret_cast<uint4*>(&sm.st.a_lo[r_row][sub << 3]) = lo4;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
            wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&sm.st.a_hi[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&sm.st.a_lo[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi, fb_lo;
                wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&sm.st.a_hi[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
                wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.st.a_lo[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
                wmma::mma_sync(c_hh[ni], fa_hi, fb_hi, c_hh[ni]);
                wmma::mma_sync(c_mid[ni], fa_lo, fb_hi, c_mid[ni]);
                wmma::mma_sync(c_mid[ni], fa_hi, fb_lo, c_mid[ni]);
            }
        }
        has_pending = true;
        __syncthreads();
#else
        /* < sm_70 exact FP64 fallback */
        (void)r_row; (void)sub; (void)s1; (void)s2; (void)e_tile; (void)v8;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int ri = idx >> 6;
            int cj = idx & 63;
            double sum = 0.0;
            for (int k = 0; k < 32; ++k) {
                const int k_sw = (k >> 3) << 3;
                sum += (double)sm.st.s_tr[k][ri ^ k_sw] * (double)sm.st.s_tr[k][cj ^ k_sw];
            }
            acc_f64[u] += sum;
        }
        __syncthreads();
#endif
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (has_pending) {
        flush_frags(cur_e);
    }
#endif

    float* dst = d_cov_out + (size_t)b * 4096ULL;
    const bool is_splitk = (gridDim.y > 1u);
    if (is_splitk) {
        double part_cap = scar_dev_atomic_grad_cap_f64((double)gridDim.y, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64);
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            scar_dev_store_or_atomic_add_capped_f64_to_f32(&dst[idx], acc_f64[u], 1, part_cap);
        }
    } else {
        double inv_n = 1.0 / (double)n_act;
        double a_d = (double)scar_dev_sanitize(ema_alpha);
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            double prev = (double)scar_dev_sanitize(dst[idx]);
            dst[idx] = scar_dev_clamp_f64_to_f32((1.0 - a_d) * prev + a_d * (acc_f64[u] * inv_n));
        }
    }
}

__global__ void scar_uvv_cov64_ema_finalize_kernel(
    const float* __restrict__ d_cov_sum,        /* [n_blk, 64, 64] Split-K accumulated raw X^T X */
    float* __restrict__ d_cov_ema,              /* [n_blk, 64, 64] updated in-place */
    int N,
    int n_blk,
    float ema_alpha,
    const uint32_t* __restrict__ d_active_rows
) {
    int b = (int)blockIdx.x;
    if (b >= n_blk) return;
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) return; /* Strictly no-op when 0 active rows (never decay d_cov_ema!) */
    int tid = (int)threadIdx.x; /* 256 threads */
    double inv_n = 1.0 / (double)n_act;
    double a_d = (double)scar_dev_sanitize(ema_alpha);
    const float* src = d_cov_sum + (size_t)b * 4096ULL;
    float* dst       = d_cov_ema + (size_t)b * 4096ULL;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        double prev = (double)scar_dev_sanitize(dst[idx]);
        double cur  = (double)scar_dev_sanitize(src[idx]) * inv_n;
        dst[idx] = scar_dev_clamp_f64_to_f32((1.0 - a_d) * prev + a_d * cur);
    }
}

/* Shared K=32 swizzled transpose + overlapped next-tile prefetch helper for scar_uvv_prepack_mat_t_kernel Pass 1 & 2. */
SCAR_DEV void scar_dev_uvv_prepack_stage_k32(
    const float* d_src,
    float s_tr[32][64],
    float4 pf[2],
    float v8[8],
    size_t t0,
    size_t n_act_sz,
    size_t s_stride,
    size_t src_col0,
    size_t src_col_lim,
    int tid
) {
    scar_dev_store_32x64_swizzled_256t(s_tr, pf, tid);
    __syncthreads();
    scar_dev_load_reg8_from_swizzled_32x64_256t(s_tr, v8, tid);
    const size_t t_next = t0 + 32u;
    if (t_next < n_act_sz) {
        scar_dev_prefetch_32x64_swizzled_256t(d_src, t_next, n_act_sz, s_stride, src_col0, src_col_lim, tid, pf);
    }
    __syncthreads();
}

/* Single-source UVV prepack row 2^E scale & contrast classifier (shared by mat_t_kernel & mat_t_emit_kernel). */
SCAR_DEV int scar_dev_uvv_prepack_classify_row(
    float row_amax,
    float row_min_nz_slice,
    int has_nz_slice,
    int col_out,
    int cols,
    int fast_1slice,
    float* out_s1,
    float* out_s2,
    int* out_e_r,
    int* out_is_z
) {
    const double range_max = (fast_1slice != 0) ? SCAR_FP16_1SLICE_RANGE_MAX : SCAR_UVV_PREPACK_SLICE_RANGE_MAX;
    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_r = 0, is_z = 1;
    scar_pow2_scales_from_amax_2e(row_amax, &s1, &s2, &inv1, &inv2, &e_r, &is_z);
    *out_s1   = s1;
    *out_s2   = s2;
    *out_e_r  = e_r;
    *out_is_z = is_z;
    if (col_out < cols && !is_z && has_nz_slice &&
        (double)row_amax > (double)row_min_nz_slice * range_max) {
        return 1;
    }
    return 0;
}

/* Single-source UVV prepack 1-slice vs 2-slice octad STG.128 emitter (shared by mat_t_kernel & mat_t_emit_kernel). */
SCAR_DEV void scar_dev_uvv_prepack_store_octad_u4(
    uint16_t* d_hi_out,
    uint16_t* d_lo_out,
    size_t dst_off,
    const float v8[8],
    int is_z,
    int is_fast,
    float s1,
    float s2,
    int fast_1slice
) {
    if (fast_1slice != 0 && d_lo_out == nullptr) {
        *reinterpret_cast<uint4*>(d_hi_out + dst_off) =
            scar_dev_pack_1slice_f32_8_to_u4(v8, is_z, is_fast, s1, s2);
    } else {
        uint4 hi4, lo4;
        scar_dev_dekker_pack_pair_u32(v8[0], v8[1], is_z, is_fast, s1, s2, &hi4.x, &lo4.x);
        scar_dev_dekker_pack_pair_u32(v8[2], v8[3], is_z, is_fast, s1, s2, &hi4.y, &lo4.y);
        scar_dev_dekker_pack_pair_u32(v8[4], v8[5], is_z, is_fast, s1, s2, &hi4.z, &lo4.z);
        scar_dev_dekker_pack_pair_u32(v8[6], v8[7], is_z, is_fast, s1, s2, &hi4.w, &lo4.w);
        *reinterpret_cast<uint4*>(d_hi_out + dst_off) = hi4;
        if (d_lo_out != nullptr) {
            *reinterpret_cast<uint4*>(d_lo_out + dst_off) = lo4;
        }
    }
}

/* M5.12 1x Pre-Transpose & Per-Row 2^E Dekker Pre-Pack Kernel for UVV Tile Grad (d_x ONCE/layer, d_dy ONCE/tile).
 * Reads d_src[0..n_act, col_base..col_base+cols) coalesced via LDG.128 -> XOR-swizzled SMEM (0 bank conflicts),
 * verifies per-K32-slice contrast <= SCAR_UVV_PREPACK_SLICE_RANGE_MAX (2^18, rel_err <= 2^-18), and emits
 * 16B-aligned uint4 (STG.128) transposed (hi16, lo16) + per-row exponent int16_t. Any tile exceeding 2^18 slice
 * contrast sets d_tile_ext[tile_id]=1 & atomicOr(d_any_ext, 1u) so ONLY that tile runs exact fallback! */
__global__ void scar_uvv_prepack_mat_t_kernel(
    const float* __restrict__ d_src,            /* [N, src_stride] */
    uint16_t* __restrict__ d_hi_out,            /* [cols, n_pad32] 64B-aligned */
    uint16_t* __restrict__ d_lo_out,            /* [cols, n_pad32] 64B-aligned or NULL when fast_1slice != 0 */
    int16_t* __restrict__ d_exp_out,            /* [cols] */
    uint32_t* __restrict__ d_tile_ext_out,      /* [ceil(cols / 64)] */
    uint32_t* __restrict__ d_any_ext_out,       /* [1] zeroed before launch */
    int N,
    int src_stride,
    int col_base,
    int cols,
    size_t n_pad32,
    const uint32_t* __restrict__ d_active_rows,
    int fast_1slice = 0
) {
    uint32_t tile_id = blockIdx.x;
    int col0 = (int)tile_id * (int)SCAR_DEKKER_TILE_64;
    if (col0 >= cols) return;

    int tid  = (int)threadIdx.x; /* 256 threads = 8 warps = 64 rows x 4 threads/row */
    int warp = tid >> 5;
    int lane = tid & 31;
    int r    = tid >> 2;         /* 0..63 */
    int sub  = tid & 3;          /* 0..3  */
    int col_out = col0 + r;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (tid == 0) d_tile_ext_out[tile_id] = 0u;
        if (sub == 0 && col_out < cols) d_exp_out[col_out] = (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        return;
    }

    const size_t n_act_sz    = (size_t)n_act;
    const size_t s_stride    = (size_t)src_stride;
    const size_t src_col0    = (size_t)col_base + (size_t)col0;
    const size_t src_col_lim = ((size_t)col_base + (size_t)cols < s_stride)
        ? ((size_t)col_base + (size_t)cols) : s_stride;

    __shared__ float s_tr[32][64];
    __shared__ uint32_t s_ext_w[8];

    /* Pass 1: Exact per-row amax + per-K32-slice min_nz_slice across [0..n_act) */
    float row_amax = 0.0f;
    float row_min_nz_slice = FLT_MAX;
    int has_nz_slice = 0;

    float4 pf[2];
    scar_dev_prefetch_32x64_swizzled_256t(d_src, 0u, n_act_sz, s_stride, src_col0, src_col_lim, tid, pf);
    #pragma unroll 1
    for (size_t t0 = 0u; t0 < n_act_sz; t0 += 32u) {
        float v8[8];
        scar_dev_uvv_prepack_stage_k32(d_src, s_tr, pf, v8, t0, n_act_sz, s_stride, src_col0, src_col_lim, tid);

        float s_am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float av = fabsf(v8[j]);
            if (av > s_am) s_am = av;
        }
        s_am = fmaxf(s_am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, s_am, 2));
        s_am = fmaxf(s_am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, s_am, 1));
        if (s_am > row_amax) row_amax = s_am;
        if (s_am > 0.0f) {
            if (!has_nz_slice || s_am < row_min_nz_slice) row_min_nz_slice = s_am;
            has_nz_slice = 1;
        }
    }

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1;
    int row_ext = scar_dev_uvv_prepack_classify_row(
        row_amax, row_min_nz_slice, has_nz_slice, col_out, cols, fast_1slice, &s1, &s2, &e_r, &is_z
    );

    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, row_ext != 0) != 0u) ? 1u : 0u;
    if (lane == 0) s_ext_w[warp] = w_ext;
    __syncthreads();
    uint32_t tile_ext = (s_ext_w[0] | s_ext_w[1] | s_ext_w[2] | s_ext_w[3]) |
                        (s_ext_w[4] | s_ext_w[5] | s_ext_w[6] | s_ext_w[7]);
    if (tile_ext != 0u) {
        if (tid == 0) {
            d_tile_ext_out[tile_id] = 1u;
            atomicOr(d_any_ext_out, 1u);
        }
        return;
    }
    if (tid == 0) d_tile_ext_out[tile_id] = 0u;
    if (sub == 0 && col_out < cols) {
        d_exp_out[col_out] = is_z ? (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL : (int16_t)e_r;
    }
    __syncthreads();

    /* Pass 2: Coalesced 16B-aligned uint4 (STG.128) transposed 1-slice or 2-slice FP16 Dekker emission (zero-padded tail!) */
    const int is_fast = (is_z || e_r == 0) ? 1 : 0;
    const size_t dst_row_base = (size_t)col_out * n_pad32 + (size_t)(sub << 3);
    scar_dev_prefetch_32x64_swizzled_256t(d_src, 0u, n_act_sz, s_stride, src_col0, src_col_lim, tid, pf);
    #pragma unroll 1
    for (size_t t0 = 0u; t0 < n_act_sz; t0 += 32u) {
        float v8[8];
        scar_dev_uvv_prepack_stage_k32(d_src, s_tr, pf, v8, t0, n_act_sz, s_stride, src_col0, src_col_lim, tid);

        if (col_out < cols) {
            scar_dev_uvv_prepack_store_octad_u4(
                d_hi_out, d_lo_out, dst_row_base + t0, v8, is_z, is_fast, s1, s2, fast_1slice
            );
        }
    }
}

/* Wave 7A-4: 2-Stage Split-N Prepack Stage 1 (saturates 100% of SMs via grid(tiles, split_n), chunk_shift=5u!).
 * Accumulates exact global per-row amax & inverted-bits min_nz_slice via single-word atomicMax (zero init kernel!). */
__global__ void scar_uvv_prepack_mat_t_stats_kernel(
    const float* __restrict__ d_src,            /* [N, src_stride] */
    uint32_t* __restrict__ d_col_amax_u32,      /* [cols] pre-zeroed */
    uint32_t* __restrict__ d_col_inv_min_u32,   /* [cols] pre-zeroed (0x7F800000u - float_bits) */
    int N,
    int src_stride,
    int col_base,
    int cols,
    const uint32_t* __restrict__ d_active_rows
) {
    uint32_t tile_id = blockIdx.x;
    int col0 = (int)tile_id * (int)SCAR_DEKKER_TILE_64;
    if (col0 >= cols) return;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) return;

    uint64_t t_beg_u = 0ULL, t_end_u = 0ULL;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)n_act, gridDim.y, blockIdx.y, 5u, &t_beg_u, &t_end_u);
    if (t_beg_u >= t_end_u) return;

    int tid = (int)threadIdx.x;
    int r   = tid >> 2;
    int sub = tid & 3;
    int col_out = col0 + r;

    const size_t t_end       = (size_t)t_end_u;
    const size_t s_stride    = (size_t)src_stride;
    const size_t src_col0    = (size_t)col_base + (size_t)col0;
    const size_t src_col_lim = ((size_t)col_base + (size_t)cols < s_stride)
        ? ((size_t)col_base + (size_t)cols) : s_stride;

    __shared__ float s_tr[32][64];
    float row_amax = 0.0f;
    float row_min_nz_slice = FLT_MAX;
    int has_nz_slice = 0;

    float4 pf[2];
    scar_dev_prefetch_32x64_swizzled_256t(d_src, (size_t)t_beg_u, t_end, s_stride, src_col0, src_col_lim, tid, pf);
    #pragma unroll 1
    for (size_t t0 = (size_t)t_beg_u; t0 < t_end; t0 += 32u) {
        float v8[8];
        scar_dev_uvv_prepack_stage_k32(d_src, s_tr, pf, v8, t0, t_end, s_stride, src_col0, src_col_lim, tid);
        float s_am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float av = fabsf(v8[j]);
            if (av > s_am) s_am = av;
        }
        s_am = fmaxf(s_am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, s_am, 2));
        s_am = fmaxf(s_am, __shfl_xor_sync(SCAR_FULL_WARP_MASK, s_am, 1));
        if (s_am > row_amax) row_amax = s_am;
        if (s_am > 0.0f) {
            if (!has_nz_slice || s_am < row_min_nz_slice) row_min_nz_slice = s_am;
            has_nz_slice = 1;
        }
    }

    if (sub == 0 && col_out < cols && row_amax > 0.0f) {
        uint32_t am_u = __float_as_uint(row_amax);
        atomicMax(&d_col_amax_u32[col_out], am_u);
        if (has_nz_slice) {
            uint32_t mn_u = __float_as_uint(row_min_nz_slice);
            uint32_t inv_u = (mn_u < 0x7F800000u) ? (0x7F800000u - mn_u) : 1u;
            atomicMax(&d_col_inv_min_u32[col_out], inv_u);
        }
    }
}

/* Wave 7A-4: 2-Stage Split-N Prepack Stage 2 (parallel STG.128 emission across [t_beg, t_end), sn==0 writes metadata!). */
__global__ void scar_uvv_prepack_mat_t_emit_kernel(
    const float* __restrict__ d_src,            /* [N, src_stride] */
    const uint32_t* __restrict__ d_col_amax_u32,
    const uint32_t* __restrict__ d_col_inv_min_u32,
    uint16_t* __restrict__ d_hi_out,            /* [cols, n_pad32] 64B-aligned */
    uint16_t* __restrict__ d_lo_out,            /* [cols, n_pad32] 64B-aligned or NULL when fast_1slice != 0 */
    int16_t* __restrict__ d_exp_out,            /* [cols] */
    uint32_t* __restrict__ d_tile_ext_out,      /* [ceil(cols / 64)] */
    uint32_t* __restrict__ d_any_ext_out,       /* [1] zeroed before launch */
    int N,
    int src_stride,
    int col_base,
    int cols,
    size_t n_pad32,
    const uint32_t* __restrict__ d_active_rows,
    int fast_1slice = 0
) {
    uint32_t tile_id = blockIdx.x;
    uint32_t sn      = blockIdx.y;
    int col0 = (int)tile_id * (int)SCAR_DEKKER_TILE_64;
    if (col0 >= cols) return;

    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r    = tid >> 2;
    int sub  = tid & 3;
    int col_out = col0 + r;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (sn == 0u) {
            if (tid == 0) d_tile_ext_out[tile_id] = 0u;
            if (sub == 0 && col_out < cols) d_exp_out[col_out] = (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        }
        return;
    }

    float row_amax = 0.0f;
    float row_min_nz_slice = FLT_MAX;
    int has_nz_slice = 0;
    if (col_out < cols) {
        uint32_t am_u  = d_col_amax_u32[col_out];
        uint32_t inv_u = d_col_inv_min_u32[col_out];
        row_amax = __uint_as_float(am_u);
        if (inv_u != 0u && inv_u < 0x7F800000u) {
            row_min_nz_slice = __uint_as_float(0x7F800000u - inv_u);
            has_nz_slice = 1;
        }
    }

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1;
    int row_ext = scar_dev_uvv_prepack_classify_row(
        row_amax, row_min_nz_slice, has_nz_slice, col_out, cols, fast_1slice, &s1, &s2, &e_r, &is_z
    );

    __shared__ float s_tr[32][64];
    __shared__ uint32_t s_ext_w[8];
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, row_ext != 0) != 0u) ? 1u : 0u;
    if (lane == 0) s_ext_w[warp] = w_ext;
    __syncthreads();
    uint32_t tile_ext = (s_ext_w[0] | s_ext_w[1] | s_ext_w[2] | s_ext_w[3]) |
                        (s_ext_w[4] | s_ext_w[5] | s_ext_w[6] | s_ext_w[7]);
    if (tile_ext != 0u) {
        if (sn == 0u && tid == 0) {
            d_tile_ext_out[tile_id] = 1u;
            atomicOr(d_any_ext_out, 1u);
        }
        return;
    }
    if (sn == 0u) {
        if (tid == 0) d_tile_ext_out[tile_id] = 0u;
        if (sub == 0 && col_out < cols) {
            d_exp_out[col_out] = is_z ? (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL : (int16_t)e_r;
        }
    }
    __syncthreads();

    uint64_t t_beg_u = 0ULL, t_end_u = 0ULL;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)n_act, gridDim.y, sn, 5u, &t_beg_u, &t_end_u);
    if (t_beg_u >= t_end_u) return;

    const size_t t_end       = (size_t)t_end_u;
    const size_t s_stride    = (size_t)src_stride;
    const size_t src_col0    = (size_t)col_base + (size_t)col0;
    const size_t src_col_lim = ((size_t)col_base + (size_t)cols < s_stride)
        ? ((size_t)col_base + (size_t)cols) : s_stride;
    const int is_fast = (is_z || e_r == 0) ? 1 : 0;
    const size_t dst_row_base = (size_t)col_out * n_pad32 + (size_t)(sub << 3);

    float4 pf[2];
    scar_dev_prefetch_32x64_swizzled_256t(d_src, (size_t)t_beg_u, t_end, s_stride, src_col0, src_col_lim, tid, pf);
    #pragma unroll 1
    for (size_t t0 = (size_t)t_beg_u; t0 < t_end; t0 += 32u) {
        float v8[8];
        scar_dev_uvv_prepack_stage_k32(d_src, s_tr, pf, v8, t0, t_end, s_stride, src_col0, src_col_lim, tid);
        if (col_out < cols) {
            scar_dev_uvv_prepack_store_octad_u4(
                d_hi_out, d_lo_out, dst_row_base + t0, v8, is_z, is_fast, s1, s2, fast_1slice
            );
        }
    }
}

/* Shared 2^(ea+eb) epilogue writer for scar_uvv_tile_grad_prepack_kernel (unifies sm_70+ & < sm_70 paths). */
SCAR_DEV void scar_dev_uvv_prepack_write_elem(
    float* d_tile_grad,
    int rr,
    int ci,
    int I,
    int ea,
    int eb,
    double raw_sum,
    double grad_sc,
    int split_k,
    double part_cap
) {
    double v = 0.0;
    if (ea > SCAR_DEKKER_EXP_VALID_FLOOR && eb > SCAR_DEKKER_EXP_VALID_FLOOR) {
        v = raw_sum * scar_pow2_exact_f64(ea + eb) * grad_sc;
    }
    scar_dev_store_or_atomic_add_capped_f64_to_f32(&d_tile_grad[(size_t)rr * (size_t)I + (size_t)ci], v, split_k, part_cap);
}

/* M5.12 2-Stage Double-Buffered Zero-Spill 64x64x32 Pre-Packed UVV Tile Grad Tensor Core GEMM (2 CTAs/SM!):
 *   - 40.25 KiB SMEM (< 48 KiB), 32 persistent WMMA acc regs, ONLY 1 __syncthreads()/K=32 tile (vs 4!),
 *   - ZERO transpose, ZERO Dekker pack ALU, ZERO ext branches in K-loop; exact 2^(e_a[r]+e_b[c]) FP64 epilogue! */
__global__ void __launch_bounds__(256, 2) scar_uvv_tile_grad_prepack_kernel(
    const uint16_t* __restrict__ d_x_hi,        /* [I, n_pad32] */
    const uint16_t* __restrict__ d_x_lo,        /* [I, n_pad32] */
    const int16_t* __restrict__ d_x_exp,        /* [I] */
    const uint32_t* __restrict__ d_x_tile_ext,  /* [ceil(I/64)] */
    const uint16_t* __restrict__ d_dy_hi,       /* [c_rows, n_pad32] */
    const uint16_t* __restrict__ d_dy_lo,       /* [c_rows, n_pad32] */
    const int16_t* __restrict__ d_dy_exp,       /* [c_rows] */
    const uint32_t* __restrict__ d_dy_tile_ext, /* [ceil(c_rows/64)] */
    float* __restrict__ d_tile_grad,            /* [c_rows, I] */
    int N,
    int I,
    int c_rows,
    size_t n_pad32,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    uint32_t tile_x = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_UVV_GRAD, &tile_x, &tile_y);
    int col0 = (int)tile_x * (int)SCAR_DEKKER_TILE_64;
    int row_sub = (int)tile_y * (int)SCAR_DEKKER_TILE_64;
    if (col0 >= I || row_sub >= c_rows) return;
    if ((d_dy_tile_ext[tile_y] | d_x_tile_ext[tile_x]) != 0u) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int split_k = (int)gridDim.z;
    int kz = (int)blockIdx.z;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (split_k <= 1) {
            scar_dev_zero_tile_64x64_256t(d_tile_grad, (size_t)row_sub, (size_t)col0, (size_t)c_rows, (size_t)I, (size_t)I, tid);
        }
        return;
    }

    size_t n_act_sz = (size_t)n_act;
    uint64_t t_beg64 = 0ULL;
    uint64_t t_end64 = (uint64_t)n_act_sz;
    if (split_k > 1) {
        scar_dev_splitk_chunk_range_u64((uint64_t)n_act_sz, (uint32_t)split_k, (uint32_t)kz, 5u, &t_beg64, &t_end64);
        if (t_beg64 >= t_end64) return;
    }
    const size_t t_beg = (size_t)t_beg64;
    const size_t t_end = (size_t)t_end64;

    __shared__ ScarDekkerWmmaSmem64x64K32FullPrepack sm;
    if (tid < 64) {
        sm.exp_a[tid] = (row_sub + tid < c_rows) ? d_dy_exp[row_sub + tid] : (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        sm.exp_b[tid] = (col0 + tid < I)         ? d_x_exp[col0 + tid]     : (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    }

    const int r_loc   = tid >> 2;          /* 0..63 */
    const int k_col0  = (tid & 3) << 3;    /* 0, 8, 16, 24 */
    const bool a_ok   = (row_sub + r_loc < c_rows);
    const bool b_ok   = (col0 + r_loc < I);
    const size_t a_row_base = (size_t)(row_sub + r_loc) * n_pad32 + (size_t)k_col0;
    const size_t b_row_base = (size_t)(col0 + r_loc) * n_pad32 + (size_t)k_col0;

    ScarDekkerWmmaAcc64x64Fast acc;
    scar_dev_dekker_wmma_64x64_fast_init(acc);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
#endif

    /* Prologue: Load first K=32 slice into stage 0 via 4x LDG.128 -> 4x STS.128 */
    {
        uint4 a_hi0 = {0u, 0u, 0u, 0u}, a_lo0 = {0u, 0u, 0u, 0u};
        uint4 b_hi0 = {0u, 0u, 0u, 0u}, b_lo0 = {0u, 0u, 0u, 0u};
        if (a_ok) {
            a_hi0 = *reinterpret_cast<const uint4*>(d_dy_hi + a_row_base + t_beg);
            a_lo0 = *reinterpret_cast<const uint4*>(d_dy_lo + a_row_base + t_beg);
        }
        if (b_ok) {
            b_hi0 = *reinterpret_cast<const uint4*>(d_x_hi + b_row_base + t_beg);
            b_lo0 = *reinterpret_cast<const uint4*>(d_x_lo + b_row_base + t_beg);
        }
        *reinterpret_cast<uint4*>(&sm.u.st[0].a_hi[r_loc][k_col0]) = a_hi0;
        *reinterpret_cast<uint4*>(&sm.u.st[0].a_lo[r_loc][k_col0]) = a_lo0;
        *reinterpret_cast<uint4*>(&sm.u.st[0].b_hi[r_loc][k_col0]) = b_hi0;
        *reinterpret_cast<uint4*>(&sm.u.st[0].b_lo[r_loc][k_col0]) = b_lo0;
    }
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (size_t t0 = t_beg; t0 < t_end; t0 += 32u) {
        const size_t t_next = t0 + 32u;
        const bool has_next = (t_next < t_end);
        uint4 na_hi = {0u, 0u, 0u, 0u}, na_lo = {0u, 0u, 0u, 0u};
        uint4 nb_hi = {0u, 0u, 0u, 0u}, nb_lo = {0u, 0u, 0u, 0u};
        if (has_next) {
            if (a_ok) {
                na_hi = *reinterpret_cast<const uint4*>(d_dy_hi + a_row_base + t_next);
                na_lo = *reinterpret_cast<const uint4*>(d_dy_lo + a_row_base + t_next);
            }
            if (b_ok) {
                nb_hi = *reinterpret_cast<const uint4*>(d_x_hi + b_row_base + t_next);
                nb_lo = *reinterpret_cast<const uint4*>(d_x_lo + b_row_base + t_next);
            }
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        scar_dev_dekker_wmma_mma_64x64_k32_full(sm.u.st[cur], acc.c_hh, acc.c_lh, wm_base, wn_base);
#else
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int rm = idx >> 6;
            int cn = idx & 63;
            double sum = 0.0;
            for (int k = 0; k < 32; ++k) {
                float af = scar_dev_dekker_join_u16_to_f32(sm.u.st[cur].a_hi[rm][k], sm.u.st[cur].a_lo[rm][k]);
                float bf = scar_dev_dekker_join_u16_to_f32(sm.u.st[cur].b_hi[cn][k], sm.u.st[cur].b_lo[cn][k]);
                sum += (double)af * (double)bf;
            }
            acc.c_f64[u] += sum;
        }
#endif
        if (has_next) {
            int nxt = cur ^ 1;
            *reinterpret_cast<uint4*>(&sm.u.st[nxt].a_hi[r_loc][k_col0]) = na_hi;
            *reinterpret_cast<uint4*>(&sm.u.st[nxt].a_lo[r_loc][k_col0]) = na_lo;
            *reinterpret_cast<uint4*>(&sm.u.st[nxt].b_hi[r_loc][k_col0]) = nb_hi;
            *reinterpret_cast<uint4*>(&sm.u.st[nxt].b_lo[r_loc][k_col0]) = nb_lo;
        }
        __syncthreads();
        cur ^= 1;
    }

    const double grad_sc = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    const double part_cap = (split_k > 1)
        ? scar_dev_atomic_grad_cap_f64((double)split_k, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64)
        : 0.0;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh[ni], acc.c_lh[ni]);
        nvcuda::wmma::store_matrix_sync(&sm.u.t_tmp[warp][0][0], acc.c_hh[ni], 16, nvcuda::wmma::mem_row_major);
        __syncwarp(SCAR_FULL_WARP_MASK);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = lane + u * 32;
            int r = idx >> 4;
            int c = idx & 15;
            int rm = wm_base + r;
            int cn = wn_base + ni * 16 + c;
            int rr = row_sub + rm;
            int ci = col0 + cn;
            if (rr < c_rows && ci < I) {
                scar_dev_uvv_prepack_write_elem(
                    d_tile_grad, rr, ci, I, (int)sm.exp_a[rm], (int)sm.exp_b[cn],
                    (double)scar_dev_sanitize(sm.u.t_tmp[warp][r][c]), grad_sc, split_k, part_cap
                );
            }
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
    }
#else
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        int rm = idx >> 6;
        int cn = idx & 63;
        int rr = row_sub + rm;
        int ci = col0 + cn;
        if (rr < c_rows && ci < I) {
            scar_dev_uvv_prepack_write_elem(
                d_tile_grad, rr, ci, I, (int)sm.exp_a[rm], (int)sm.exp_b[cn],
                acc.c_f64[u], grad_sc, split_k, part_cap
            );
        }
    }
#endif
}

/* Wave 7B-1 Opt-In 1-Slice FP16 + 2^E 128x128x32 Pre-Packed UVV Tile Grad Tensor Core GEMM:
 * - 40.50 KiB SMEM (<= 48 KiB), 2-stage cp.async for BOTH d_dy_hi and d_x_hi (0 d_lo traffic!),
 *   ldmatrix.x4 + mma.sync.m16n8k16 + direct register epilogue (0 SMEM store on sm_80+!).
 * - Exact disjoint XOR partition via scar_dev_uvv_tile_is_ext<128> paired with 64x64 fallback! */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
scar_uvv_tile_grad_prepack_1slice_kernel(
    const uint16_t* __restrict__ d_x_hi,        /* [I, n_pad32] */
    const int16_t* __restrict__ d_x_exp,        /* [I] */
    const uint32_t* __restrict__ d_x_tile_ext,  /* [ceil(I/64)] */
    const uint16_t* __restrict__ d_dy_hi,       /* [c_rows, n_pad32] */
    const int16_t* __restrict__ d_dy_exp,       /* [c_rows] */
    const uint32_t* __restrict__ d_dy_tile_ext, /* [ceil(c_rows/64)] */
    float* __restrict__ d_tile_grad,            /* [c_rows, I] */
    int N,
    int I,
    int c_rows,
    size_t n_pad32,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled
) {
    uint32_t tile_x = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_UVV_GRAD, &tile_x, &tile_y);
    int col0    = (int)tile_x * 128;
    int row_sub = (int)tile_y * 128;
    if (col0 >= I || row_sub >= c_rows) return;
    const uint32_t n_dy64 = (uint32_t)((c_rows + 63) >> 6);
    const uint32_t n_x64  = (uint32_t)((I + 63) >> 6);
    if (scar_dev_uvv_tile_is_ext<128>(d_dy_tile_ext, d_x_tile_ext, tile_y * 2u, tile_x * 2u, n_dy64, n_x64)) return;

    int tid     = (int)threadIdx.x; /* 256 threads = 8 warps = 4x2 grid of 32x64 tiles */
    int warp    = tid >> 5;
    int lane    = tid & 31;
    int wm_base = (warp >> 1) * 32;
    int wn_base = (warp & 1) * 64;
    int split_k = (int)gridDim.z;
    int kz      = (int)blockIdx.z;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (split_k <= 1) {
            scar_dev_zero_tile_256t<128, 128>(d_tile_grad, (size_t)row_sub, (size_t)col0, (size_t)c_rows, (size_t)I, (size_t)I, tid);
        }
        return;
    }

    size_t n_act_sz = (size_t)n_act;
    uint64_t t_beg64 = 0ULL;
    uint64_t t_end64 = (uint64_t)n_act_sz;
    if (split_k > 1) {
        scar_dev_splitk_chunk_range_u64((uint64_t)n_act_sz, (uint32_t)split_k, (uint32_t)kz, 5u, &t_beg64, &t_end64);
        if (t_beg64 >= t_end64) return;
    }
    const size_t t_beg = (size_t)t_beg64;
    const size_t t_end = (size_t)t_end64;

    __shared__ ScarFp16MmaSmem128x128K32 sm;
    __shared__ int16_t s_exp_a[128];
    __shared__ int16_t s_exp_b[128];
    if (tid < 128) {
        s_exp_a[tid] = (row_sub + tid < c_rows) ? d_dy_exp[row_sub + tid] : (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        s_exp_b[tid] = (col0 + tid < I)         ? d_x_exp[col0 + tid]     : (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    }

    const int r_loc0 = tid >> 2;          /* 0..63 */
    const int k_col0 = (tid & 3) << 3;    /* 0, 8, 16, 24 */
    const bool a_ok0 = (row_sub + r_loc0 < c_rows);
    const bool a_ok1 = (row_sub + r_loc0 + 64 < c_rows);
    const bool b_ok0 = (col0 + r_loc0 < I);
    const bool b_ok1 = (col0 + r_loc0 + 64 < I);
    const size_t a_base0 = a_ok0 ? ((size_t)(row_sub + r_loc0) * n_pad32 + (size_t)k_col0) : 0ULL;
    const size_t a_base1 = a_ok1 ? ((size_t)(row_sub + r_loc0 + 64) * n_pad32 + (size_t)k_col0) : 0ULL;
    const size_t b_base0 = b_ok0 ? ((size_t)(col0 + r_loc0) * n_pad32 + (size_t)k_col0) : 0ULL;
    const size_t b_base1 = b_ok1 ? ((size_t)(col0 + r_loc0 + 64) * n_pad32 + (size_t)k_col0) : 0ULL;

    ScarFp16MmaAcc32xN<64> acc;
    scar_dev_fp16_mma_acc_init<64>(acc);

    /* Prologue: 4x 16B cp.async per thread -> stage 0 */
    scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, r_loc0,      k_col0, d_dy_hi + a_base0 + t_beg, a_ok0);
    scar_dev_cp_async_cg_16b_zero(sm.u.st[0].a_hi, r_loc0 + 64, k_col0, d_dy_hi + a_base1 + t_beg, a_ok1);
    scar_dev_cp_async_cg_16b_zero(sm.u.st[0].b_hi, r_loc0,      k_col0, d_x_hi  + b_base0 + t_beg, b_ok0);
    scar_dev_cp_async_cg_16b_zero(sm.u.st[0].b_hi, r_loc0 + 64, k_col0, d_x_hi  + b_base1 + t_beg, b_ok1);
    scar_dev_cp_async_commit_group();
    scar_dev_cp_async_wait_group<0>();
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (size_t t0 = t_beg; t0 < t_end; t0 += 32u) {
        const size_t t_next = t0 + 32u;
        const bool has_next = (t_next < t_end);
        if (has_next) {
            const int nxt = cur ^ 1;
            scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, r_loc0,      k_col0, d_dy_hi + a_base0 + t_next, a_ok0);
            scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].a_hi, r_loc0 + 64, k_col0, d_dy_hi + a_base1 + t_next, a_ok1);
            scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].b_hi, r_loc0,      k_col0, d_x_hi  + b_base0 + t_next, b_ok0);
            scar_dev_cp_async_cg_16b_zero(sm.u.st[nxt].b_hi, r_loc0 + 64, k_col0, d_x_hi  + b_base1 + t_next, b_ok1);
            scar_dev_cp_async_commit_group();
        }
        scar_dev_fp16_mma_step_32xN_k32<128, 64>(sm.u.st[cur], acc, wm_base, wn_base, lane);
        if (has_next) {
            scar_dev_cp_async_wait_group<0>();
        }
        __syncthreads();
        cur ^= 1;
    }

    const double grad_sc = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    const double part_cap = (split_k > 1)
        ? scar_dev_atomic_grad_cap_f64((double)split_k, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64)
        : 0.0;

    scar_dev_fp16_mma_for_each_elem_32xN<64>(
        acc, sm.u.epi.t_tmp, wm_base, wn_base, warp, lane,
        [&](int rm, int cn, float val_f) {
            int rr = row_sub + rm;
            int ci = col0 + cn;
            if (rr < c_rows && ci < I) {
                scar_dev_uvv_prepack_write_elem(
                    d_tile_grad, rr, ci, I, (int)s_exp_a[rm], (int)s_exp_b[cn],
                    (double)scar_dev_sanitize(val_f), grad_sc, split_k, part_cap
                );
            }
        }
    );
}

/* Streamed UVV Tile Gradient GEMM (M5.9b 256-Thread 8-Warp 64x64x32 Coalesced Swizzled Full Dekker-WMMA):
 *   - Exact fallback for ext tiles (slice contrast > threshold) and standalone callers without prepack arena.
 *   - Zero-Sync device short-circuit via d_any_ext_pair & per-tile (d_dy_tile_ext, d_x_tile_ext)! */
__global__ void __launch_bounds__(256, 2) scar_uvv_tile_grad_gemm_kernel(
    const float* __restrict__ d_x,              /* [N, I] */
    const float* __restrict__ d_dy,             /* [N, O] */
    float* __restrict__ d_tile_grad,            /* [c_rows, I] */
    int N,
    int O,
    int I,
    int r0,
    int c_rows,
    const uint32_t* __restrict__ d_active_rows,
    int dy_already_scaled,
    const uint32_t* __restrict__ d_any_ext_pair = nullptr, /* [2]: {any_ext_x, any_ext_dy} */
    const uint32_t* __restrict__ d_dy_tile_ext  = nullptr, /* [ceil(c_rows/64)] */
    const uint32_t* __restrict__ d_x_tile_ext   = nullptr, /* [ceil(I/64)] */
    int paired_128 = 0
) {
    if (d_any_ext_pair != nullptr && (d_any_ext_pair[0] | d_any_ext_pair[1]) == 0u) return;
    uint32_t tile_x = 0u, tile_y = 0u;
    scar_dev_swizzle_grid2d_group_x(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, SCAR_L2_SWIZZLE_GROUP_UVV_GRAD, &tile_x, &tile_y);
    int col0 = (int)tile_x * (int)SCAR_DEKKER_TILE_64;
    int row_sub = (int)tile_y * (int)SCAR_DEKKER_TILE_64;
    if (col0 >= I || row_sub >= c_rows) return;
    if (d_dy_tile_ext != nullptr && d_x_tile_ext != nullptr) {
        const uint32_t n_dy64 = (uint32_t)((c_rows + 63) >> 6);
        const uint32_t n_x64  = (uint32_t)((I + 63) >> 6);
        const bool is_ext = (paired_128 != 0)
            ? scar_dev_uvv_tile_is_ext<128>(d_dy_tile_ext, d_x_tile_ext, tile_y, tile_x, n_dy64, n_x64)
            : scar_dev_uvv_tile_is_ext<64>(d_dy_tile_ext, d_x_tile_ext, tile_y, tile_x, n_dy64, n_x64);
        if (!is_ext) return;
    }

    int tid = (int)threadIdx.x; /* 256 threads (8 warps) */
    int split_k = (int)gridDim.z;
    int kz = (int)blockIdx.z;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (split_k <= 1) {
            scar_dev_zero_tile_64x64_256t(d_tile_grad, (size_t)row_sub, (size_t)col0, (size_t)c_rows, (size_t)I, (size_t)I, tid);
        }
        return;
    }

    size_t n_act_sz = (size_t)n_act;
    uint64_t t_beg64 = 0ULL;
    uint64_t t_end64 = (uint64_t)n_act_sz;
    if (split_k > 1) {
        scar_dev_splitk_chunk_range_u64((uint64_t)n_act_sz, (uint32_t)split_k, (uint32_t)kz, 5u, &t_beg64, &t_end64);
        if (t_beg64 >= t_end64) return;
    }
    size_t t_beg = (size_t)t_beg64;
    size_t t_end = (size_t)t_end64;

    __shared__ ScarDekkerWmmaSmem64x64K32Full sm;
    ScarDekkerWmmaAcc64x64Full acc;
    scar_dev_dekker_wmma_64x64_full_init(sm, acc, tid);

    const size_t o_stride   = (size_t)O;
    const size_t i_stride   = (size_t)I;
    const size_t dy_col0    = (size_t)r0 + (size_t)row_sub;
    const size_t dy_col_lim = (c_rows < O - r0) ? ((size_t)r0 + (size_t)c_rows) : (size_t)O;
    const size_t x_col0     = (size_t)col0;

    float4 pf_a[2], pf_b[2];
    scar_dev_prefetch_32x64_swizzled_256t(d_dy, t_beg, t_end, o_stride, dy_col0, dy_col_lim, tid, pf_a);
    scar_dev_prefetch_32x64_swizzled_256t(d_x,  t_beg, t_end, i_stride, x_col0,  i_stride,   tid, pf_b);

    #pragma unroll 1
    for (size_t t0 = t_beg; t0 < t_end; t0 += 32u) {
        scar_dev_store_32x64_swizzled_256t(sm.u.tr.a, pf_a, tid);
        scar_dev_store_32x64_swizzled_256t(sm.u.tr.b, pf_b, tid);
        __syncthreads();

        float va8[8], vb8[8];
        scar_dev_load_reg8_from_swizzled_32x64_256t(sm.u.tr.a, va8, tid);
        scar_dev_load_reg8_from_swizzled_32x64_256t(sm.u.tr.b, vb8, tid);
        __syncthreads();

        scar_dev_dekker_pack_ab64x32_from_reg8(sm, acc, va8, vb8, tid);
        __syncthreads();

        /* Non-blocking 4x LDG.128 prefetch for next tile overlapped with 12x HMMA (reuses dead va8/vb8 regs!) */
        const size_t t_next = t0 + 32u;
        if (t_next < t_end) {
            scar_dev_prefetch_32x64_swizzled_256t(d_dy, t_next, t_end, o_stride, dy_col0, dy_col_lim, tid, pf_a);
            scar_dev_prefetch_32x64_swizzled_256t(d_x,  t_next, t_end, i_stride, x_col0,  i_stride,   tid, pf_b);
        }
        scar_dev_dekker_wmma_step_64x64_k32_full_presynced(sm, acc, tid);
    }

    scar_dev_dekker_wmma_64x64_full_finalize(sm, acc, tid);

    const double grad_sc = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    const double part_cap = (split_k > 1)
        ? scar_dev_atomic_grad_cap_f64((double)split_k, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64)
        : 0.0;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        int rm = idx >> 6;
        int cn = idx & 63;
        int rr = row_sub + rm;
        int ci = col0 + cn;
        if (rr < c_rows && ci < I) {
            double v = (double)scar_dev_sanitize(sm.c_acc[rm][cn]) * grad_sc;
            scar_dev_store_or_atomic_add_capped_f64_to_f32(
                &d_tile_grad[(size_t)rr * (size_t)I + (size_t)ci], v, split_k, part_cap
            );
        }
    }
}

/* Reconstruct unit-norm w_u [c_rows, I] on-the-fly for tile [r0 .. r0+c_rows).
 * M5.5: Caches row-invariant bp_r[0..63] and b_tern[0..63] once in SMEM (48x fewer HBM reads!),
 * and optionally fuses g_tau = <g_raw, w_u> + 2^E extreme pre-scaling of d_tile_grad in-place! */
__global__ void scar_uvv_reconstruct_tile_w_kernel(
    const uint8_t* __restrict__ d_codes_u8,
    const uint16_t* __restrict__ d_shells_u16,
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
    int unit_norm,
    float* __restrict__ d_tile_grad_io = nullptr,
    float* __restrict__ d_g_tau_accum = nullptr,
    const uint32_t* __restrict__ d_active_rows = nullptr,
    float* __restrict__ d_row_scales = nullptr
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    __shared__ float smem64[64];
    __shared__ float s_bp[64];
    __shared__ float s_bt[64];

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : 1.0f;
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.0f;
    float tau_safe = (fabsf(tau) > SCAR_UNIT_NORM_EPS_F32) ? tau : 1.0f;
    double sc_tern_rot_d = (r_s > 0 && fabsf(gam) > 0.0f && fabsf(tau) > SCAR_UNIT_NORM_EPS_F32)
                               ? (((double)gam / sqrt((double)r_s)) / (double)tau_safe)
                               : 0.0;
    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;

    const int bp_cached = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? ((r_fast < 64) ? r_fast : 64) : 0;
    if (tid < bp_cached) {
        s_bp[tid] = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)tid]));
    }
    const int bt_cached = (sc_tern_rot_d != 0.0 && d_a_tern_2bit && d_b_tern_2bit) ? ((r_s < 64) ? r_s : 64) : 0;
    const uint8_t* b_r = (bt_cached > 0) ? (d_b_tern_2bit + (size_t)go * (size_t)scar_ternary_row_bytes((uint32_t)r_s)) : nullptr;
    if (tid < bt_cached) {
        s_bt[tid] = scar_unpack_ternary_elem(b_r, (size_t)tid);
    }
    __syncthreads();

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (bt_cached > 0) ? (int)scar_ternary_row_bytes((uint32_t)I) : 0;
    float* dst_row = d_tile_w_out + (size_t)rr * (size_t)I;

    bool sc_tern_normal = (sc_tern_rot_d == 0.0) || (fabs(sc_tern_rot_d) <= 1.0e18 && fabs(sc_tern_rot_d) >= 1.0e-30);
    float sc_tern_rot_f = sc_tern_normal ? (float)sc_tern_rot_d : 0.0f;
    float sum_sq_f = 0.0f;
    float w_amax_loc = 0.0f;
    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float mu = (code != 0u) ? scar_dev_e8_ms_shell_mul(d_shells_u16, (size_t)go, col, I) : 0.0f;
        float w_scaled = 0.0f;
        bool fast_ok = false;
        if (sc_tern_normal) {
            float w_rot_f = mu * c_lut_e8[code][col & 7] +
                            scar_dev_decode_vernier_elem(d_vor, vernier_bits, (size_t)go, col, I);
            if (r_fast > 0 && d_bp_f16 && d_ap_f16) {
                const __half* bp_r = d_bp_f16 + (size_t)go * (size_t)r_fast;
                float f_add = 0.0f;
                for (int rf = 0; rf < r_fast; ++rf) {
                    float bp_v = (rf < 64) ? s_bp[rf] : scar_dev_sanitize(__half2float(bp_r[rf]));
                    if (bp_v != 0.0f) {
                        f_add += bp_v * scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
                    }
                }
                w_rot_f += f_add * sqrt_i;
            }
            if (sc_tern_rot_f != 0.0f && d_a_tern_2bit && d_b_tern_2bit) {
                float t_add = 0.0f;
                for (int r = 0; r < r_s; ++r) {
                    float bv = (r < 64) ? s_bt[r] : scar_unpack_ternary_elem(b_r, (size_t)r);
                    if (bv != 0.0f) {
                        float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col);
                        t_add += bv * av;
                    }
                }
                if (t_add != 0.0f) {
                    w_rot_f += t_add * sc_tern_rot_f;
                }
            }
            float w_prod_f = w_rot_f * inv_sqrt_i;
            if (scar_isfinite_f32(w_rot_f) && scar_isfinite_f32(w_prod_f)) {
                w_scaled = scar_dev_clamp_finite(w_prod_f, -1.0e36f, 1.0e36f);
                fast_ok = true;
            }
        }
        if (!fast_ok) {
            double w_rot_d = (double)mu * (double)c_lut_e8[code][col & 7] +
                             (double)scar_dev_decode_vernier_elem(d_vor, vernier_bits, (size_t)go, col, I);
            if (r_fast > 0 && d_bp_f16 && d_ap_f16) {
                const __half* bp_r = d_bp_f16 + (size_t)go * (size_t)r_fast;
                double f_add = 0.0;
                for (int rf = 0; rf < r_fast; ++rf) {
                    float bp_v = (rf < 64) ? s_bp[rf] : scar_dev_sanitize(__half2float(bp_r[rf]));
                    if (bp_v != 0.0f) {
                        f_add += (double)bp_v *
                                 (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
                    }
                }
                w_rot_d += f_add * (double)sqrt_i;
            }
            if (sc_tern_rot_d != 0.0 && d_a_tern_2bit && d_b_tern_2bit) {
                double t_add = 0.0;
                for (int r = 0; r < r_s; ++r) {
                    float bv = (r < 64) ? s_bt[r] : scar_unpack_ternary_elem(b_r, (size_t)r);
                    if (bv != 0.0f) {
                        float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col);
                        t_add += (double)(bv * av);
                    }
                }
                if (t_add != 0.0) {
                    w_rot_d += t_add * sc_tern_rot_d;
                }
            }
            w_scaled = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(w_rot_d * (double)inv_sqrt_i), -1.0e36f, 1.0e36f);
        }
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_std = scar_dev_fwht64_2stage_smem(w_scaled, sgn, tid, smem64, 1);
        dst_row[col] = w_std;
        float aw = fabsf(w_std);
        if (aw > w_amax_loc) w_amax_loc = aw;
        sum_sq_f += w_std * w_std;
    }

    if (unit_norm) {
        int warp = tid >> 5;
        int lane = tid & 31;
        float w_amax = scar_dev_coop64_reduce_amax_f32(w_amax_loc, warp, lane);
        /* Law 3: CTA-uniform envelope (<= 1e6 -> I*1e12 <= 6.5e16 << FLT_MAX, inv_n >= 1e-9 >> FLT_MIN) */
        const bool w_normal = (w_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32);
        double tot = 0.0;
        if (w_normal) {
            tot = (double)scar_dev_coop64_reduce_sum_f32(sum_sq_f, warp, lane);
        } else {
            double sum_sq_d = 0.0;
            for (int col = tid; col < I; col += 64) {
                double wd = (double)dst_row[col];
                sum_sq_d += wd * wd;
            }
            tot = scar_dev_coop64_reduce_sum_f64(sum_sq_d, warp, lane);
        }
        double nrm = (tot > SCAR_UNIT_NORM_SQ_EPS_F64) ? sqrt(tot) : 0.0;
        /* Avoid 50x inflation of sub-unit waking 0x00-promoted rows while normalizing active rows */
        double row_scale_d = fmax(nrm, 0.5);
        double inv_n = (nrm > 0.0) ? (1.0 / row_scale_d) : 0.0;
        float inv_n_f = (float)inv_n;
        if (tid == 0 && d_row_scales != nullptr) {
            d_row_scales[rr] = scar_dev_clamp_finite((float)row_scale_d, SCAR_E8_MS_SHELL0_F32, (float)SCAR_E8_MS_RADIAL_RMS_CEIL);
        }
        const int fuse_grad = (d_tile_grad_io != nullptr &&
                               (d_active_rows == nullptr || d_active_rows[0] != 0u)) ? 1 : 0;
        if (!fuse_grad) {
            for (int col = tid; col < I; col += 64) {
                dst_row[col] = w_normal ? (dst_row[col] * inv_n_f) : (float)((double)dst_row[col] * inv_n);
            }
        } else {
            float* g_row = d_tile_grad_io + (size_t)rr * (size_t)I;
            float g_tau_f = 0.0f;
            float g_amax_loc = 0.0f;
            for (int col = tid; col < I; col += 64) {
                float w_std_v = dst_row[col];
                float w_u = w_normal ? (w_std_v * inv_n_f) : (float)((double)w_std_v * inv_n);
                dst_row[col] = w_u;
                float gr = scar_dev_sanitize(g_row[col]);
                /* SOV-P4-02: accumulate g_tau against UNNORMALIZED w_std for exact MultiShell FD parity! */
                g_tau_f += gr * w_std_v;
                g_amax_loc = fmaxf(g_amax_loc, fabsf(gr));
            }
            float g_amax = scar_dev_coop64_reduce_amax_f32(g_amax_loc, warp, lane);
            double g_tau_tot = 0.0;
            if (w_normal && g_amax <= SCAR_CUDA_FP32_FAST_AMAX_F32) {
                g_tau_tot = (double)scar_dev_coop64_reduce_sum_f32(g_tau_f, warp, lane);
            } else {
                double g_tau_row = 0.0;
                for (int col = tid; col < I; col += 64) {
                    g_tau_row += (double)scar_dev_sanitize(g_row[col]) * ((double)dst_row[col] * row_scale_d);
                }
                g_tau_tot = scar_dev_coop64_reduce_sum_f64(g_tau_row, warp, lane);
            }
            if (tid == 0 && d_g_tau_accum) {
                double gtau_cap = scar_dev_atomic_grad_cap_f64((double)((O > 0) ? O : 1));
                double gtau_cl  = fmin(fmax(g_tau_tot, -gtau_cap), gtau_cap);
                atomicAdd(d_g_tau_accum, scar_dev_sanitize((float)gtau_cl));
            }
            if (g_amax > SCAR_UVV_GRAD_PRESCALE_AMAX_F32) {
                float gs1 = 1.0f, gs2 = 1.0f, ginv1 = 1.0f, ginv2 = 1.0f;
                int ge = 0, giz = 0;
                scar_pow2_scales_from_amax_2e(g_amax, &gs1, &gs2, &ginv1, &ginv2, &ge, &giz);
                if (!giz) {
                    for (int col = tid; col < I; col += 64) {
                        float gr = scar_dev_sanitize(g_row[col]);
                        g_row[col] = (gr * gs1) * gs2;
                    }
                }
            }
        }
    }
}

/* M5.5 Tensor Core Block-64 Preconditioner: GP[c_rows, I] = G[c_rows, I] @ diag(P_0^T, ..., P_{B-1}^T).
 * Reads each 64x64 preconditioner block ONCE per 32 rows (32x less HBM traffic) on Dekker-WMMA Tensor Cores! */
__global__ void scar_uvv_precond_block64_wmma_kernel(
    const float* __restrict__ d_tile_grad,   /* [c_rows, I] (already 2^E pre-scaled when amax > 1e8f) */
    const float* __restrict__ d_prec_mats,   /* [I/64, 64, 64] */
    float* __restrict__ d_tile_look_out,     /* [c_rows, I] */
    int I,
    int c_rows,
    const uint32_t* __restrict__ d_active_rows
) {
    int b = (int)blockIdx.x;
    int row_sub = (int)blockIdx.y * 32;
    if (b >= (I >> 6) || row_sub >= c_rows) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 128 threads = 4 warps */
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;

    const int col_base = b << 6;
    const float* p_blk = d_prec_mats + (size_t)b * 4096ULL;

    /* Pack A = G[row_sub..+31, col_base..+63] ONCE for both 32-col output halves of P_b! */
    #pragma unroll
    for (int idx = tid; idx < 2048; idx += 128) {
        int r = idx >> 6;
        int k = idx & 63;
        int rr = row_sub + r;
        sm.a.f_stage[r][k] = (rr < c_rows)
            ? scar_dev_sanitize(d_tile_grad[(size_t)rr * (size_t)I + (size_t)(col_base + k)])
            : 0.0f;
    }
    __syncthreads();
    float va[16];
    scar_dev_dekker_load_reg16(sm.a, va, tid);
    __syncthreads();
    (void)scar_dev_dekker_pack_reg16(sm.a, va, sm.exp_a, sm.zero_a, tid);
    __syncthreads();

    #pragma unroll 1
    for (int half_c = 0; half_c < 2; ++half_c) {
        const int p_row0 = half_c * 32;
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 6;
            int k = idx & 63;
            sm.b.f_stage[r][k] = scar_dev_sanitize(p_blk[(size_t)(p_row0 + r) * 64ULL + (size_t)k]);
        }
        __syncthreads();
        float vb[16];
        scar_dev_dekker_load_reg16(sm.b, vb, tid);
        __syncthreads();
        (void)scar_dev_dekker_pack_reg16(sm.b, vb, sm.exp_b, sm.zero_b, tid);
        __syncthreads();

        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<false, false>(sm, acc8, tid);

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int rm = idx >> 5;
            int cn = idx & 31;
            int rr = row_sub + rm;
            if (rr < c_rows) {
                d_tile_look_out[(size_t)rr * (size_t)I + (size_t)(col_base + p_row0 + cn)] =
                    scar_dev_clamp_f64_to_f32(acc8[u]);
            }
        }
    }
}

/* Stream Tensor-Core preconditioned GP in d_tile_look_out, project onto tangent space T_w,
 * update INT4/INT8 Block-64 Nesterov momentum, and write Nesterov lookahead direction into d_tile_look_out.
 * Wave 4 (128 threads = 4 warps/CTA, 1 warp per Block-64, 2 elems/lane):
 *   - Algebraically eliminates Pass 2 (<m_next, w> = 0.88*<m_cur, w> + <g, w> - <g, w>*<w, w>)!
 *   - Eliminates ALL ~83M per-Block-64 __syncthreads() barriers via warp-level max + register nibble pack!
 *   - Uses 2^E-guarded FP32 with automatic exact FP64 fallback for extremes (> 1e12f)! */
__global__ void scar_uvv_whiten_and_mom_kernel(
    const float* __restrict__ d_tile_w,      /* [c_rows, I] unit rows */
    void* d_mom_q,                           /* [O, I/2] or [O, I] */
    __half* d_mom_sc_f16,                    /* [O, I/64] */
    __half* __restrict__ d_row_act_ema_f16,  /* [O] */
    float* __restrict__ d_tile_look_out,     /* [c_rows, I] in: GP from precond_block64_wmma; out: lookahead */
    float* __restrict__ d_frob_sq_tile,      /* [(c_rows+31)/32] */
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

    int tid  = (int)threadIdx.x; /* 128 threads = 4 warps; each warp owns whole Block-64s (2 elems/lane) */
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* w_row = d_tile_w + (size_t)rr * (size_t)I;
    float* l_row = d_tile_look_out + (size_t)rr * (size_t)I;
    int n_blk = I >> 6;
    const bool has_mom = (vernier_bits != 0u && d_mom_q != nullptr && d_mom_sc_f16 != nullptr);
    const uint8_t* mq4_row_ro = (has_mom && vernier_bits == 4u)
        ? ((const uint8_t*)d_mom_q + (size_t)go * (size_t)(I >> 1)) : nullptr;
    const int8_t* mq8_row_ro = (has_mom && vernier_bits != 4u)
        ? ((const int8_t*)d_mom_q + (size_t)go * (size_t)I) : nullptr;
    const __half* msc_row_ro = has_mom ? (d_mom_sc_f16 + (size_t)go * (size_t)n_blk) : nullptr;

    /* Pass 1: accumulate <g, w>, <g, g>, <w, w>, and <m_cur, w> in 1 pass (eliminates Pass 2!) */
    float dot_gw_f = 0.0f, g_sq_f = 0.0f, w_sq_f = 0.0f, dot_mw_cur_f = 0.0f;
    float amax_loc = 0.0f;
    for (int b = warp; b < n_blk; b += 4) {
        int c0 = (b << 6) + (lane << 1);
        int c1 = c0 + 1;
        float gp0 = scar_dev_sanitize(l_row[c0]);
        float gp1 = scar_dev_sanitize(l_row[c1]);
        float w0  = scar_dev_sanitize(w_row[c0]);
        float w1  = scar_dev_sanitize(w_row[c1]);
        amax_loc = fmaxf(amax_loc, fmaxf(fmaxf(fabsf(gp0), fabsf(gp1)), fmaxf(fabsf(w0), fabsf(w1))));
        dot_gw_f += gp0 * w0 + gp1 * w1;
        g_sq_f   += gp0 * gp0 + gp1 * gp1;
        w_sq_f   += w0 * w0 + w1 * w1;
        if (has_mom) {
            float sc = scar_dev_sanitize(__half2float(msc_row_ro[b]));
            float m0 = 0.0f, m1 = 0.0f;
            if (vernier_bits == 4u) {
                uint8_t pk = mq4_row_ro[(size_t)(b << 5) + (size_t)lane];
                m0 = (float)scar_unpack_s4_nibble(pk, 0) * sc;
                m1 = (float)scar_unpack_s4_nibble(pk, 1) * sc;
            } else {
                m0 = (float)mq8_row_ro[c0] * sc;
                m1 = (float)mq8_row_ro[c1] * sc;
            }
            amax_loc = fmaxf(amax_loc, fmaxf(fabsf(m0), fabsf(m1)));
            dot_mw_cur_f += m0 * w0 + m1 * w1;
        }
    }

    float amax_row = scar_dev_coop128_reduce_amax_f32(amax_loc, warp, lane);
    bool normal_row = (amax_row <= SCAR_CUDA_FP32_FAST_AMAX_F32);
    double d_dot_gw = 0.0, g_sq_tot = 0.0, d_w_sq = 0.0, d_dot_mw_cur = 0.0;
    if (normal_row) {
        d_dot_gw     = (double)scar_dev_coop128_reduce_sum_f32(dot_gw_f, warp, lane);
        g_sq_tot     = (double)scar_dev_coop128_reduce_sum_f32(g_sq_f,   warp, lane);
        d_w_sq       = (double)scar_dev_coop128_reduce_sum_f32(w_sq_f,   warp, lane);
        d_dot_mw_cur = has_mom ? (double)scar_dev_coop128_reduce_sum_f32(dot_mw_cur_f, warp, lane) : 0.0;
    } else {
        double gw_d = 0.0, gs_d = 0.0, ws_d = 0.0, mw_d = 0.0;
        for (int b = warp; b < n_blk; b += 4) {
            int c0 = (b << 6) + (lane << 1);
            int c1 = c0 + 1;
            double gp0 = (double)scar_dev_sanitize(l_row[c0]);
            double gp1 = (double)scar_dev_sanitize(l_row[c1]);
            double w0  = (double)scar_dev_sanitize(w_row[c0]);
            double w1  = (double)scar_dev_sanitize(w_row[c1]);
            gw_d += gp0 * w0 + gp1 * w1;
            gs_d += gp0 * gp0 + gp1 * gp1;
            ws_d += w0 * w0 + w1 * w1;
            if (has_mom) {
                float sc = scar_dev_sanitize(__half2float(msc_row_ro[b]));
                double m0 = 0.0, m1 = 0.0;
                if (vernier_bits == 4u) {
                    uint8_t pk = mq4_row_ro[(size_t)(b << 5) + (size_t)lane];
                    m0 = (double)((float)scar_unpack_s4_nibble(pk, 0) * sc);
                    m1 = (double)((float)scar_unpack_s4_nibble(pk, 1) * sc);
                } else {
                    m0 = (double)((float)mq8_row_ro[c0] * sc);
                    m1 = (double)((float)mq8_row_ro[c1] * sc);
                }
                mw_d += m0 * w0 + m1 * w1;
            }
        }
        d_dot_gw     = scar_dev_coop128_reduce_sum_f64(gw_d, warp, lane);
        g_sq_tot     = scar_dev_coop128_reduce_sum_f64(gs_d, warp, lane);
        d_w_sq       = scar_dev_coop128_reduce_sum_f64(ws_d, warp, lane);
        d_dot_mw_cur = has_mom ? scar_dev_coop128_reduce_sum_f64(mw_d, warp, lane) : 0.0;
    }

    if (tid == 0 && d_row_act_ema_f16) {
        double raw_rms_sq = g_sq_tot / (double)((I > 0) ? I : 1);
        float r_rms = (float)fmin(sqrt(fmax(raw_rms_sq, 0.0)), (double)SCAR_FP16_MAX_F32);
        float prev = scar_dev_sanitize(__half2float(d_row_act_ema_f16[go]));
        float next = fminf(fmaxf(0.85f * prev + 0.15f * r_rms, 0.0f), SCAR_FP16_MAX_F32);
        d_row_act_ema_f16[go] = __float2half(next);
    }

    /* Stage L8 Pure Crystal (vernier_bits == 0u): d_mom_q holds Zero-Shadow velocity accumulator */
    if (vernier_bits == 0u) {
        double look_sq0 = 0.0;
        float f_dot_gw = (float)d_dot_gw;
        for (int b = warp; b < n_blk; b += 4) {
            int c0 = (b << 6) + (lane << 1);
            int c1 = c0 + 1;
            float g_perp0 = normal_row
                ? scar_dev_sanitize(l_row[c0] - f_dot_gw * scar_dev_sanitize(w_row[c0]))
                : scar_dev_clamp_f64_to_f32((double)l_row[c0] - d_dot_gw * (double)scar_dev_sanitize(w_row[c0]));
            float g_perp1 = normal_row
                ? scar_dev_sanitize(l_row[c1] - f_dot_gw * scar_dev_sanitize(w_row[c1]))
                : scar_dev_clamp_f64_to_f32((double)l_row[c1] - d_dot_gw * (double)scar_dev_sanitize(w_row[c1]));
            l_row[c0] = g_perp0;
            l_row[c1] = g_perp1;
            look_sq0 += (double)g_perp0 * (double)g_perp0 + (double)g_perp1 * (double)g_perp1;
        }
        scar_dev_row_sq_clamp_and_accum_tile<128>(l_row, I, look_sq0, d_frob_sq_tile, rr >> 5, tid, warp, lane);
        return;
    }

    /* Exact algebraic Pass-2 identity: <0.88*m_cur + (g - d_dot_gw*w), w> = 0.88*<m_cur, w> + d_dot_gw*(1 - <w, w>) */
    double d_dot_mw = 0.88 * d_dot_mw_cur + (d_dot_gw - d_dot_gw * d_w_sq);
    normal_row = normal_row && (fabs(d_dot_gw) <= 1.0e15 && fabs(d_dot_mw) <= 1.0e15);
    float f_dot_gw  = (float)d_dot_gw;
    float f_dot_mw  = (float)d_dot_mw;
    float q_div = 0.0f;
    int q_lo_m = 0, q_hi_m = 0;
    scar_uvv_mom_bounds(vernier_bits, &q_div, &q_lo_m, &q_hi_m);

    /* Pass 2: warp-owned Block-64 tangent momentum update + register INT4/INT8 pack (0 __syncthreads!) */
    double look_sq = 0.0;
    for (int b = warp; b < n_blk; b += 4) {
        int c0 = (b << 6) + (lane << 1);
        int c1 = c0 + 1;
        float w0 = scar_dev_sanitize(w_row[c0]);
        float w1 = scar_dev_sanitize(w_row[c1]);
        float gp0 = scar_dev_sanitize(l_row[c0]);
        float gp1 = scar_dev_sanitize(l_row[c1]);
        float m0 = 0.0f, m1 = 0.0f;
        if (has_mom) {
            float sc = scar_dev_sanitize(__half2float(msc_row_ro[b]));
            if (vernier_bits == 4u) {
                uint8_t pk = mq4_row_ro[(size_t)(b << 5) + (size_t)lane];
                m0 = (float)scar_unpack_s4_nibble(pk, 0) * sc;
                m1 = (float)scar_unpack_s4_nibble(pk, 1) * sc;
            } else {
                m0 = (float)mq8_row_ro[c0] * sc;
                m1 = (float)mq8_row_ro[c1] * sc;
            }
        }
        float g_perp0, g_perp1, m_tan0, m_tan1;
        if (normal_row) {
            g_perp0 = scar_dev_sanitize(gp0 - f_dot_gw * w0);
            g_perp1 = scar_dev_sanitize(gp1 - f_dot_gw * w1);
            m_tan0  = scar_dev_clamp_finite((0.88f * m0 + g_perp0) - f_dot_mw * w0, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
            m_tan1  = scar_dev_clamp_finite((0.88f * m1 + g_perp1) - f_dot_mw * w1, -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
        } else {
            g_perp0 = scar_dev_clamp_f64_to_f32((double)gp0 - d_dot_gw * (double)w0);
            g_perp1 = scar_dev_clamp_f64_to_f32((double)gp1 - d_dot_gw * (double)w1);
            m_tan0  = scar_dev_clamp_finite(
                scar_dev_clamp_f64_to_f32((0.88 * (double)m0 + (double)g_perp0) - d_dot_mw * (double)w0),
                -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
            m_tan1  = scar_dev_clamp_finite(
                scar_dev_clamp_f64_to_f32((0.88 * (double)m1 + (double)g_perp1) - d_dot_mw * (double)w1),
                -SCAR_FP16_MAX_F32, SCAR_FP16_MAX_F32);
        }

        /* Warp-only Block-64 max abs (32 lanes x 2 elems = 64 elems -> 0 SMEM, 0 __syncthreads!) */
        float blk_max = scar_warp_reduce_max(fmaxf(fabsf(m_tan0), fabsf(m_tan1)));
        float sc_new  = (blk_max > SCAR_UNIT_NORM_EPS_F32) ? fminf(blk_max / q_div, SCAR_FP16_MAX_F32) : 0.0f;
        if (has_mom) {
            if (lane == 0) {
                d_mom_sc_f16[(size_t)go * (size_t)n_blk + (size_t)b] = __float2half(sc_new);
            }
            int q0 = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_tan0 / sc_new, q_lo_m, q_hi_m) : 0;
            int q1 = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_tan1 / sc_new, q_lo_m, q_hi_m) : 0;
            if (vernier_bits == 4u) {
                uint8_t* mq = (uint8_t*)d_mom_q + (size_t)go * (size_t)(I >> 1) + (size_t)(b << 5);
                mq[lane] = scar_pack_s4_pair((int8_t)q0, (int8_t)q1);
            } else {
                int8_t* mq = (int8_t*)d_mom_q + (size_t)go * (size_t)I + (size_t)(b << 6);
                mq[lane << 1]       = (int8_t)q0;
                mq[(lane << 1) + 1] = (int8_t)q1;
            }
        }

        float lk0 = normal_row ? scar_dev_sanitize(g_perp0 + 0.88f * m_tan0)
                               : scar_dev_clamp_f64_to_f32((double)g_perp0 + 0.88 * (double)m_tan0);
        float lk1 = normal_row ? scar_dev_sanitize(g_perp1 + 0.88f * m_tan1)
                               : scar_dev_clamp_f64_to_f32((double)g_perp1 + 0.88 * (double)m_tan1);
        l_row[c0] = lk0;
        l_row[c1] = lk1;
        look_sq += (double)lk0 * (double)lk0 + (double)lk1 * (double)lk1;
    }

    scar_dev_row_sq_clamp_and_accum_tile<128>(l_row, I, look_sq, d_frob_sq_tile, rr >> 5, tid, warp, lane);
}

/* Single-source Block-64 V1 nullspace projection for 64-thread velocity retraction (pure .shared SMEM) */
SCAR_DEV float scar_dev_nullspace_proj_vel_elem(
    const float* u_row,
    const float* d_null_mats,
    int b,
    int col,
    int tid
) {
    __shared__ float s_ns_blk[64];
    float up = scar_dev_sanitize(u_row[col]);
    if (d_null_mats) {
        s_ns_blk[tid] = up;
        __syncthreads();
        const float* nm = d_null_mats + (size_t)b * 4096ULL + (size_t)tid * 64ULL;
        float acc = 0.0f;
        for (int k = 0; k < 64; ++k) acc += nm[k] * s_ns_blk[k];
        up = scar_dev_sanitize(acc);
        __syncthreads();
    }
    return up;
}

/* Stage L8 Zero-Shadow Sub-Voronoi Geodesic Velocity Accumulator + Exp Retraction (Block-64 INT8, 0 FP32 shadow!)
 * Wave 7A-4: Supports zero-copy out-of-place d_w_in != d_w_inout (copies w_in -> w_out on early return!). */
__global__ void scar_l8_velocity_retract_kernel(
    float* d_w_inout,                       /* [c_rows, I] output (also input when d_w_in == nullptr) */
    const float* __restrict__ d_ns_dir,     /* [c_rows, I] Newton-Schulz orthogonalized tangent dir */
    const float* __restrict__ d_null_mats,  /* [I/64, 64, 64] optional V1 nullspace projector or NULL */
    void* __restrict__ d_mom_q,             /* [O, I] int8_t Block-64 sub-Voronoi velocity */
    __half* __restrict__ d_mom_sc_f16,      /* [O, I/64] FP16 Block-64 velocity scales */
    int O,
    int I,
    int r0,
    int c_rows,
    float lr,
    const uint32_t* __restrict__ d_active_rows,
    const float* d_w_in = nullptr,          /* [c_rows, I] optional read-only input */
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    float* w_out = d_w_inout + (size_t)rr * (size_t)I;
    const float* w_in = (d_w_in != nullptr) ? (d_w_in + (size_t)rr * (size_t)I) : w_out;
    float eff_lr = (d_step_ctrl != nullptr)
        ? scar_l8_vel_lr_f32(scar_dev_ctrl_lr_e8(d_step_ctrl, 0.0f, ctrl_lr_scale))
        : scar_dev_sanitize(lr);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if ((d_active_rows != nullptr && d_active_rows[0] == 0u) || !(lr_c > 0.0f)) {
        if (d_w_in != nullptr && d_w_in != d_w_inout) {
            for (int col = tid; col < I; col += 64) {
                w_out[col] = scar_dev_sanitize(w_in[col]);
            }
        }
        return;
    }

    int warp = tid >> 5;
    int lane = tid & 31;

    const float* u_row = d_ns_dir + (size_t)rr * (size_t)I;
    int has_mom = (d_mom_q != nullptr && d_mom_sc_f16 != nullptr) ? 1 : 0;
    int8_t* mq_row = has_mom ? ((int8_t*)d_mom_q + (size_t)go * (size_t)I) : nullptr;
    __half* sc_row = has_mom ? (d_mom_sc_f16 + (size_t)go * (size_t)(I >> 6)) : nullptr;
    int n_blk = I >> 6;

    /* 1. Project Newton-Schulz direction (with optional V1 nullspace) onto T_{w_old} S^{I-1} */
    double dot_uw = 0.0;
    double w0_sq = 0.0;
    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_nullspace_proj_vel_elem(u_row, d_null_mats, b, col, tid);
        float wc = scar_dev_sanitize(w_in[col]);
        dot_uw += (double)up * (double)wc;
        w0_sq  += (double)wc * (double)wc;
    }
    float f_dot_uw = (float)scar_dev_coop64_reduce_sum_f64(dot_uw, warp, lane);
    bool was_subunit = (scar_dev_coop64_reduce_sum_f64(w0_sq, warp, lane) < SCAR_E8_SUBUNIT_NORM_SQ_THRESH);

    double u_sq = 0.0;
    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_nullspace_proj_vel_elem(u_row, d_null_mats, b, col, tid);
        float ut = up - f_dot_uw * scar_dev_sanitize(w_in[col]);
        u_sq += (double)ut * (double)ut;
    }
    float u_nrm = (float)sqrt(scar_dev_coop64_reduce_sum_f64(u_sq, warp, lane));
    float inv_unrm = (u_nrm > 1e-8f) ? (1.0f / u_nrm) : 0.0f;

    /* 2. Accumulate sub-Voronoi velocity vel_raw = 0.90 * vel_old - lr * u_unit and project onto T_{w_old} */
    double dot_vw = 0.0;
    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_nullspace_proj_vel_elem(u_row, d_null_mats, b, col, tid);
        float wc = scar_dev_sanitize(w_in[col]);
        float ut_unit = (up - f_dot_uw * wc) * inv_unrm;
        float vel_old = has_mom ? scar_dev_unpack_mom_elem(d_mom_q, d_mom_sc_f16, 8u, (size_t)go, b, n_blk, col, I) : 0.0f;
        float v_raw = SCAR_MUON_DEFAULT_MOMENTUM * vel_old - lr_c * ut_unit;
        dot_vw += (double)v_raw * (double)wc;
    }
    float f_dot_vw = (float)scar_dev_coop64_reduce_sum_f64(dot_vw, warp, lane);

    double vel_sq = 0.0;
    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_nullspace_proj_vel_elem(u_row, d_null_mats, b, col, tid);
        float wc = scar_dev_sanitize(w_in[col]);
        float ut_unit = (up - f_dot_uw * wc) * inv_unrm;
        float vel_old = has_mom ? scar_dev_unpack_mom_elem(d_mom_q, d_mom_sc_f16, 8u, (size_t)go, b, n_blk, col, I) : 0.0f;
        float m_tan = (SCAR_MUON_DEFAULT_MOMENTUM * vel_old - lr_c * ut_unit) - f_dot_vw * wc;
        vel_sq += (double)m_tan * (double)m_tan;
    }
    float vel_nrm = (float)sqrt(scar_dev_coop64_reduce_sum_f64(vel_sq, warp, lane));
    float vel_clip = (vel_nrm > 1.25f) ? (1.25f / vel_nrm) : 1.0f;
    float eff_vnrm = fminf(vel_nrm, 1.25f);
    float c_th = cosf(eff_vnrm);
    float s_th = (eff_vnrm > 1e-8f) ? (sinf(eff_vnrm) / eff_vnrm) : 1.0f;

    /* 3. Quantize m_tan into Block-64 INT8 d_mom_q (q_div = 127) and retract w_new = Exp_{w_old}(m_tan) */
    double wn_sq = 0.0;
    #pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        int col = (b << 6) + tid;
        float up = scar_dev_nullspace_proj_vel_elem(u_row, d_null_mats, b, col, tid);
        float wc = scar_dev_sanitize(w_in[col]);
        float ut_unit = (up - f_dot_uw * wc) * inv_unrm;
        float vel_old = has_mom ? scar_dev_unpack_mom_elem(d_mom_q, d_mom_sc_f16, 8u, (size_t)go, b, n_blk, col, I) : 0.0f;
        float m_tan = scar_dev_clamp_finite(((SCAR_MUON_DEFAULT_MOMENTUM * vel_old - lr_c * ut_unit) - f_dot_vw * wc) * vel_clip, -2.0f, 2.0f);

        if (has_mom) {
            float blk_max = scar_dev_coop64_reduce_amax_f32(fabsf(m_tan), warp, lane);
            float q_div = 0.0f;
            int q_lo_m = 0, q_hi_m = 0;
            scar_uvv_mom_bounds(0u, &q_div, &q_lo_m, &q_hi_m);
            float sc_new = (blk_max > SCAR_UNIT_NORM_EPS_F32) ? fminf(blk_max / q_div, SCAR_FP16_MAX_F32) : 0.0f;
            if (tid == 0) {
                sc_row[b] = __float2half(sc_new);
            }
            int q_i = (sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_tan / sc_new, q_lo_m, q_hi_m) : 0;
            mq_row[col] = (int8_t)q_i;
        }

        float wn = scar_dev_sanitize(was_subunit ? (wc + s_th * m_tan) : (c_th * wc + s_th * m_tan));
        w_out[col] = wn;
        wn_sq += (double)wn * (double)wn;
        __syncthreads();
    }

    double wtot = scar_dev_coop64_reduce_sum_f64(wn_sq, warp, lane);
    if (!was_subunit || wtot > 1.0) {
        double inv_w = scar_unit_inv_norm_f64(wtot);
        for (int col = tid; col < I; col += 64) {
            w_out[col] = (float)((double)w_out[col] * inv_w);
        }
    }
}

/* Wave 7A-4: 8-warp (256T) zero-SMEM-FWHT fast-scar bp_delta projection (8 Block-64s in parallel!) */
SCAR_DEV void scar_dev_project_bp_delta_tile256(
    const float* wn_row,
    const float* w0_row,
    const __half* d_ap_f16,
    const float* d_signs,
    float bp_delta[32],
    int n_blk64,
    int I,
    int rf0,
    int rf_cnt,
    float fast_lr_blend,
    float row_scale,
    int tid,
    int warp,
    int lane
) {
    if (rf_cnt <= 0) return;
    if (rf_cnt > 32) rf_cnt = 32;
    __shared__ double s_rf_red[8][32];
    double p_acc[32];
    for (int rf = 0; rf < rf_cnt; ++rf) p_acc[rf] = 0.0;
    #pragma unroll 1
    for (int b64 = warp; b64 < n_blk64; b64 += 8) {
        int col0 = (b64 << 6) + (lane << 1);
        float s0 = d_signs ? d_signs[col0]     : scar_rademacher_sign(0ULL, col0 & 63);
        float s1 = d_signs ? d_signs[col0 + 1] : scar_rademacher_sign(0ULL, (col0 + 1) & 63);
        float d0 = wn_row[col0]     - w0_row[col0];
        float d1 = wn_row[col0 + 1] - w0_row[col0 + 1];
        scar_dev_warp32_fwht64_signed_prescaled_f32(d0, d1, s0, s1, lane, 0);
        d0 *= row_scale;
        d1 *= row_scale;
        #pragma unroll 1
        for (int rf = 0; rf < rf_cnt; ++rf) {
            const __half* ap_r = d_ap_f16 + (size_t)(rf0 + rf) * (size_t)I;
            p_acc[rf] += (double)d0 * (double)scar_dev_sanitize(__half2float(ap_r[col0]))
                       + (double)d1 * (double)scar_dev_sanitize(__half2float(ap_r[col0 + 1]));
        }
    }
    for (int rf = 0; rf < rf_cnt; ++rf) {
        double w_sum = scar_warp_reduce_sum_f64(p_acc[rf]);
        if (lane == 0) s_rf_red[warp][rf] = w_sum;
    }
    __syncthreads();
    double blend_d = (double)scar_dev_sanitize(fast_lr_blend);
    for (int rf = 0; rf < rf_cnt; ++rf) {
        double tot = (s_rf_red[0][rf] + s_rf_red[1][rf]) + (s_rf_red[2][rf] + s_rf_red[3][rf])
                   + (s_rf_red[4][rf] + s_rf_red[5][rf]) + (s_rf_red[6][rf] + s_rf_red[7][rf]);
        bp_delta[rf] = scar_dev_clamp_f64_to_f32(tot * blend_d);
    }
    __syncthreads();
    (void)tid;
}

/* Wave 7A-4: 8-warp (256T) cooperative fast-scar bp_delta projection & 65% consolidation tile helper */
SCAR_DEV void scar_dev_project_and_consolidate_bp_tile256(
    const float* wn_row,
    const float* w0_row,
    const __half* d_ap_f16,
    __half* d_bp_f16,
    const float* d_signs,
    float bp_delta[32],
    int n_blk64,
    int I,
    int go,
    int r_fast,
    int rf0,
    int rf_cnt,
    float fast_lr_blend,
    float row_scale,
    bool consolidate_65pct,
    int tid,
    int warp,
    int lane
) {
    if (rf_cnt <= 0) return;
    if (rf_cnt > 32) rf_cnt = 32;
    __shared__ float s_nbp[32];
    scar_dev_project_bp_delta_tile256(
        wn_row, w0_row, d_ap_f16, d_signs, bp_delta,
        n_blk64, I, rf0, rf_cnt, fast_lr_blend, row_scale, tid, warp, lane
    );
    if (consolidate_65pct) {
        for (int rf = 0; rf < rf_cnt; ++rf) {
            float old_bp = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + rf)]));
            float cand_bp = scar_dev_clamp_finite(0.35f * old_bp + bp_delta[rf], -64.0f, 64.0f);
            __half h_new = __float2half(cand_bp);
            float new_bp = scar_dev_sanitize(__half2float(h_new));
            bp_delta[rf] = new_bp - old_bp;
            if (tid == 0) s_nbp[rf] = new_bp;
        }
        __syncthreads();
        if (tid < rf_cnt) {
            d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + tid)] = __float2half(s_nbp[tid]);
        }
        __syncthreads();
    } else {
        if (tid < rf_cnt) {
            float old_bp = scar_dev_sanitize(__half2float(d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + tid)]));
            d_bp_f16[(size_t)go * (size_t)r_fast + (size_t)(rf0 + tid)] = __float2half(
                scar_dev_clamp_finite(old_bp + bp_delta[tid], -64.0f, 64.0f)
            );
        }
        __syncthreads();
    }
}

/* Wave 7A-4: 8-Warp (256T, 1 Block-64/warp!) Zero-Deadlock Commit of Retracted w_next vs old w_u!
 * - Zero __syncthreads() inside per-Block-64 loop (uses warp-32 register FWHT-64 + __syncwarp() only!)
 * - Encodes 64 E8-MultiShell octads in parallel via fast FP32 Conway-Sloane + exact Noble-8 QMC dither! */
__global__ void scar_uvv_commit_vernier_crystal_kernel(
    const float* __restrict__ d_w_old,      /* [c_rows, I] */
    const float* __restrict__ d_w_new,      /* [c_rows, I] */
    uint8_t* __restrict__ d_codes_u8,       /* [O, I/8] */
    uint16_t* __restrict__ d_shells_u16,    /* [O, I/64] or NULL */
    void* d_vor,                            /* [O, I/2], [O, I], or NULL when vernier_bits == 0u */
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
    float lr = 0.05f,
    const float* __restrict__ d_row_scales = nullptr,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f
) {
    int rr = (int)blockIdx.x;
    int go = r0 + rr;
    if (rr >= c_rows || go >= O) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;
    const float eff_lr = scar_dev_ctrl_lr_e8(d_step_ctrl, lr, ctrl_lr_scale);
    const uint64_t eff_step = scar_dev_ctrl_step_add(d_step_ctrl, step_count, 0ULL);

    int tid  = (int)threadIdx.x; /* 256 threads = 8 warps, 1 Block-64 per warp! */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float    s_wrot[8][64];
    __shared__ uint8_t  s_new_c[8][8];
    __shared__ uint8_t  s_new_sh[8][8];
    __shared__ uint32_t s_flips_w[8];

    const float* w0_row = d_w_old + (size_t)rr * (size_t)I;
    const float* wn_row = d_w_new + (size_t)rr * (size_t)I;

    const bool has_shells = (d_shells_u16 != nullptr);
    const float row_scale = (has_shells && d_row_scales != nullptr)
        ? scar_dev_clamp_finite(d_row_scales[rr], SCAR_E8_MS_SHELL0_F32, (float)SCAR_E8_MS_RADIAL_RMS_CEIL)
        : 1.0f;
    float sqrt_i = sqrtf((float)I);
    float eff_sqrt_i = row_scale * sqrt_i;
    float inv_eff_sqrt_i = 1.0f / eff_sqrt_i;
    float v_del = SCAR_VORONOI_DELTA_8BIT;
    int q_lo = SCAR_UVV_Q8_LO, q_hi = SCAR_UVV_Q8_HI_HOMOTHETIC;
    scar_uvv_vernier_bounds(vernier_bits, 1, &v_del, &q_lo, &q_hi);

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    float bp_delta[32];
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;
    float* res_rot_row = (eff_rf > 32 && d_res_rot_scratch != nullptr)
                             ? (d_res_rot_scratch + (size_t)rr * (size_t)I)
                             : nullptr;

    if (eff_rf > 0 && eff_rf <= 32) {
        scar_dev_project_and_consolidate_bp_tile256(
            wn_row, w0_row, d_ap_f16, d_bp_f16, d_signs, bp_delta,
            n_blk64, I, go, r_fast, 0, eff_rf, fast_lr_blend, row_scale, true, tid, warp, lane
        );
    } else if (eff_rf > 32) {
        if (res_rot_row != nullptr) {
            #pragma unroll 1
            for (int b64 = warp; b64 < n_blk64; b64 += 8) {
                int col0 = (b64 << 6) + (lane << 1);
                float s0 = d_signs ? d_signs[col0]     : scar_rademacher_sign(0ULL, col0 & 63);
                float s1 = d_signs ? d_signs[col0 + 1] : scar_rademacher_sign(0ULL, (col0 + 1) & 63);
                float d0 = wn_row[col0]     - w0_row[col0];
                float d1 = wn_row[col0 + 1] - w0_row[col0 + 1];
                scar_dev_warp32_fwht64_signed_prescaled_f32(d0, d1, s0, s1, lane, 0);
                res_rot_row[col0]     = d0 * eff_sqrt_i;
                res_rot_row[col0 + 1] = d1 * eff_sqrt_i;
            }
            __syncthreads();
        }
        #pragma unroll 1
        for (int rf0 = 0; rf0 < eff_rf; rf0 += 32) {
            int rf_cnt = (eff_rf - rf0 > 32) ? 32 : (eff_rf - rf0);
            scar_dev_project_and_consolidate_bp_tile256(
                wn_row, w0_row, d_ap_f16, d_bp_f16, d_signs, bp_delta,
                n_blk64, I, go, r_fast, rf0, rf_cnt, fast_lr_blend, row_scale,
                (res_rot_row != nullptr), tid, warp, lane
            );
            if (res_rot_row != nullptr) {
                for (int col = tid; col < I; col += 256) {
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

    uint32_t warp_flips = 0u;
    const int n_b0_iters = (n_blk64 + 7) >> 3;

    #pragma unroll 1
    for (int bi = 0; bi < n_b0_iters; ++bi) {
        int b64 = (bi << 3) + warp;
        bool blk_ok = (b64 < n_blk64);

        /* Handle rare standalone eff_rf > 32 && res_rot_row == nullptr CTA-uniformly BEFORE warp-only work! */
        float d_rot0 = 0.0f, d_rot1 = 0.0f;
        int col0 = blk_ok ? ((b64 << 6) + (lane << 1)) : 0;
        float sgn0 = blk_ok ? (d_signs ? d_signs[col0]     : scar_rademacher_sign(0ULL, col0 & 63)) : 1.0f;
        float sgn1 = blk_ok ? (d_signs ? d_signs[col0 + 1] : scar_rademacher_sign(0ULL, (col0 + 1) & 63)) : 1.0f;

        if (eff_rf > 32 && res_rot_row == nullptr) {
            if (blk_ok) {
                float w0v = wn_row[col0] - w0_row[col0];
                float w1v = wn_row[col0 + 1] - w0_row[col0 + 1];
                scar_dev_warp32_fwht64_signed_prescaled_f32(w0v, w1v, sgn0, sgn1, lane, 0);
                d_rot0 = w0v * eff_sqrt_i;
                d_rot1 = w1v * eff_sqrt_i;
            }
            #pragma unroll 1
            for (int rf0 = 0; rf0 < eff_rf; rf0 += 32) {
                int rf_cnt = (eff_rf - rf0 > 32) ? 32 : (eff_rf - rf0);
                scar_dev_project_bp_delta_tile256(
                    wn_row, w0_row, d_ap_f16, d_signs, bp_delta,
                    n_blk64, I, rf0, rf_cnt, fast_lr_blend, row_scale, tid, warp, lane
                );
                if (blk_ok) {
                    for (int rf = 0; rf < rf_cnt; ++rf) {
                        const __half* ap_r = d_ap_f16 + (size_t)(rf0 + rf) * (size_t)I;
                        d_rot0 -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(ap_r[col0]));
                        d_rot1 -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(ap_r[col0 + 1]));
                    }
                }
            }
        }
        if (!blk_ok) continue;

        if (eff_rf <= 32) {
            float w0v = wn_row[col0] - w0_row[col0];
            float w1v = wn_row[col0 + 1] - w0_row[col0 + 1];
            scar_dev_warp32_fwht64_signed_prescaled_f32(w0v, w1v, sgn0, sgn1, lane, 0);
            d_rot0 = w0v * eff_sqrt_i;
            d_rot1 = w1v * eff_sqrt_i;
            for (int rf = 0; rf < eff_rf; ++rf) {
                const __half* ap_r = d_ap_f16 + (size_t)rf * (size_t)I;
                d_rot0 -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(ap_r[col0]));
                d_rot1 -= (bp_delta[rf] * sqrt_i) * scar_dev_sanitize(__half2float(ap_r[col0 + 1]));
            }
        } else if (res_rot_row != nullptr) {
            d_rot0 = res_rot_row[col0];
            d_rot1 = res_rot_row[col0 + 1];
        }

        const int oct_id = lane >> 2; /* 0..7: lane*2 and lane*2+1 always belong to SAME octad! */
        const int sub0   = (lane & 3) << 1;
        uint8_t old_c    = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)((b64 << 3) + oct_id)];
        uint16_t old_sh16 = has_shells ? d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] : 0u;
        uint8_t old_sh   = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)oct_id) : 0u;
        float mu_old     = (old_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)old_sh) : 1.0f) : 0.0f;
        float w_rot_b0   = mu_old * c_lut_e8[old_c][sub0];
        float w_rot_b1   = mu_old * c_lut_e8[old_c][sub0 + 1];

        if (vernier_bits == 0u) {
            float dither_amp = has_shells
                ? fminf(SCAR_E8_MS_L8_DITHER_MAX_F32, 4.0f * fmaxf(scar_dev_sanitize(eff_lr), 0.0f))
                : fminf(0.25f, 8.0f * fmaxf(scar_dev_sanitize(eff_lr), 0.0f));
            s_wrot[warp][lane << 1]       = w_rot_b0 + d_rot0 + dither_amp * scar_dev_noble8_kronecker_dither(eff_step, go, col0);
            s_wrot[warp][(lane << 1) + 1] = w_rot_b1 + d_rot1 + dither_amp * scar_dev_noble8_kronecker_dither(eff_step, go, col0 + 1);
            __syncwarp(SCAR_FULL_WARP_MASK);

            int my_jumped = 0;
            if (lane < 8) {
                int g_byte = (b64 << 3) + lane;
                uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                uint8_t prev_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)lane) : 0u;
                uint8_t best_sh0 = 0u;
                uint8_t best_code0 = scar_dev_encode_e8_ms_smem_octad(s_wrot[warp], lane, has_shells, prev_code, &best_sh0);
                s_new_c[warp][lane]  = best_code0;
                s_new_sh[warp][lane] = best_sh0;
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code0;
                if (best_code0 != prev_code || (has_shells && best_code0 != 0u && best_sh0 != prev_sh)) {
                    warp_flips += 1u;
                    my_jumped = 1;
                }
            }
            int blk_jumped = __any_sync(SCAR_FULL_WARP_MASK, my_jumped);
            __syncwarp(SCAR_FULL_WARP_MASK);
            if (lane == 0 && has_shells) {
                uint8_t sh8_loc[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[warp][k];
                d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
            }

            if (blk_jumped && d_mom_q && d_mom_sc_f16) {
                uint8_t new_c  = s_new_c[warp][oct_id];
                uint8_t new_sh = s_new_sh[warp][oct_id];
                bool oct_jumped = (new_c != old_c) || (has_shells && new_c != 0u && new_sh != old_sh);
                float mu_new = (new_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)new_sh) : 1.0f) : 0.0f;
                float dr0 = oct_jumped ? ((mu_new * c_lut_e8[new_c][sub0]     - w_rot_b0) * inv_eff_sqrt_i) : 0.0f;
                float dr1 = oct_jumped ? ((mu_new * c_lut_e8[new_c][sub0 + 1] - w_rot_b1) * inv_eff_sqrt_i) : 0.0f;
                scar_dev_warp32_fwht64_signed_prescaled_f32(dr0, dr1, sgn0, sgn1, lane, 1);

                __half* sc_ptr = d_mom_sc_f16 + (size_t)go * (size_t)n_blk64 + (size_t)b64;
                int8_t* mq = (int8_t*)d_mom_q + (size_t)go * (size_t)I + (size_t)(b64 << 6);
                float m_tan0 = scar_dev_unpack_mom_elem(d_mom_q, d_mom_sc_f16, 8u, (size_t)go, b64, n_blk64, col0,     I);
                float m_tan1 = scar_dev_unpack_mom_elem(d_mom_q, d_mom_sc_f16, 8u, (size_t)go, b64, n_blk64, col0 + 1, I);
                float m_rem0 = scar_dev_clamp_finite(m_tan0 - dr0, -2.0f, 2.0f);
                float m_rem1 = scar_dev_clamp_finite(m_tan1 - dr1, -2.0f, 2.0f);

                float blk_max = scar_warp_reduce_max(fmaxf(fabsf(m_rem0), fabsf(m_rem1)));
                float q_div = 0.0f;
                int q_lo_m = 0, q_hi_m = 0;
                scar_uvv_mom_bounds(0u, &q_div, &q_lo_m, &q_hi_m);
                float sc_new = (blk_max > SCAR_UNIT_NORM_EPS_F32) ? fminf(blk_max / q_div, SCAR_FP16_MAX_F32) : 0.0f;
                if (lane == 0) sc_ptr[0] = __float2half(sc_new);
                mq[lane << 1]       = (int8_t)((sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_rem0 / sc_new, q_lo_m, q_hi_m) : 0);
                mq[(lane << 1) + 1] = (int8_t)((sc_new > 0.0f) ? scar_dev_quant_clamped_rn(m_rem1 / sc_new, q_lo_m, q_hi_m) : 0);
            }
            continue;
        }

        int q_old0 = 0, q_old1 = 0;
        if (vernier_bits == 4u) {
            const uint8_t* v_u8 = (const uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1);
            uint8_t pb = v_u8[col0 >> 1];
            q_old0 = (int)scar_unpack_s4_nibble(pb, 0);
            q_old1 = (int)scar_unpack_s4_nibble(pb, 1);
        } else if (vernier_bits == 8u) {
            const int8_t* v_i8 = (const int8_t*)d_vor + (size_t)go * (size_t)I;
            q_old0 = (int)v_i8[col0];
            q_old1 = (int)v_i8[col0 + 1];
        }

        float u01_0 = scar_dev_noble8_kronecker_dither(eff_step, go, col0)     + 0.5f;
        float u01_1 = scar_dev_noble8_kronecker_dither(eff_step, go, col0 + 1) + 0.5f;
        int q_uncl0 = q_old0 + scar_dev_quant_clamped_floor((d_rot0 / v_del) + u01_0, -512, 512);
        int q_uncl1 = q_old1 + scar_dev_quant_clamped_floor((d_rot1 / v_del) + u01_1, -512, 512);

        float w_tgt0 = w_rot_b0 + (float)q_uncl0 * v_del;
        float w_tgt1 = w_rot_b1 + (float)q_uncl1 * v_del;
        s_wrot[warp][lane << 1]       = w_tgt0;
        s_wrot[warp][(lane << 1) + 1] = w_tgt1;
        __syncwarp(SCAR_FULL_WARP_MASK);

        if (lane < 8) {
            int g_byte = (b64 << 3) + lane;
            uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            uint8_t prev_sh   = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)lane) : 0u;
            uint8_t best_sh   = 0u;
            uint8_t best_code = scar_dev_encode_e8_ms_smem_octad(s_wrot[warp], lane, has_shells, prev_code, &best_sh);
            s_new_c[warp][lane]  = best_code;
            s_new_sh[warp][lane] = best_sh;
            d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code;
            if (best_code != prev_code || (has_shells && best_code != 0u && best_sh != prev_sh)) {
                warp_flips += 1u;
            }
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
        if (lane == 0 && has_shells) {
            uint8_t sh8_loc[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[warp][k];
            d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
        }

        uint8_t new_c  = s_new_c[warp][oct_id];
        uint8_t new_sh = s_new_sh[warp][oct_id];
        bool jumped = (new_c != old_c) || (has_shells && new_c != 0u && new_sh != old_sh);
        int q_fin0 = q_uncl0, q_fin1 = q_uncl1;
        if (jumped) {
            float mu_new = (new_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)new_sh) : 1.0f) : 0.0f;
            q_fin0 = scar_dev_quant_clamped_rn((w_tgt0 - mu_new * c_lut_e8[new_c][sub0])     / v_del, q_lo, q_hi);
            q_fin1 = scar_dev_quant_clamped_rn((w_tgt1 - mu_new * c_lut_e8[new_c][sub0 + 1]) / v_del, q_lo, q_hi);
        } else {
            if (q_fin0 < q_lo) q_fin0 = q_lo; else if (q_fin0 > q_hi) q_fin0 = q_hi;
            if (q_fin1 < q_lo) q_fin1 = q_lo; else if (q_fin1 > q_hi) q_fin1 = q_hi;
        }

        if (vernier_bits == 4u) {
            uint8_t* v_u8 = (uint8_t*)d_vor + (size_t)go * (size_t)(I >> 1) + (size_t)(b64 << 5);
            v_u8[lane] = scar_pack_s4_pair((int8_t)q_fin0, (int8_t)q_fin1);
        } else if (vernier_bits == 8u) {
            int8_t* v_i8 = (int8_t*)d_vor + (size_t)go * (size_t)I + (size_t)(b64 << 6);
            v_i8[lane << 1]       = (int8_t)q_fin0;
            v_i8[(lane << 1) + 1] = (int8_t)q_fin1;
        }
    }

    /* 8-warp cooperative flip counter reduction -> 1 single atomicAdd per CTA! */
    warp_flips = scar_warp_reduce_sum_u32(warp_flips);
    if (lane == 0) s_flips_w[warp] = warp_flips;
    __syncthreads();
    if (tid == 0 && d_flips_counter != nullptr) {
        uint32_t tot_f = (s_flips_w[0] + s_flips_w[1]) + (s_flips_w[2] + s_flips_w[3])
                       + (s_flips_w[4] + s_flips_w[5]) + (s_flips_w[6] + s_flips_w[7]);
        if (tot_f > 0u) atomicAdd(d_flips_counter, tot_f);
    }
}

/* Saddle-probe scalar update for tau_base & gamma_scar when |tau|, |gamma| < 0.05 */
__global__ void scar_uvv_update_tau_gamma_saddle_kernel(
    float* __restrict__ d_tau_gamma,    /* [2] {tau, gamma} */
    const float* __restrict__ d_g_tau,  /* [1] */
    const float* __restrict__ d_g_gam,  /* [1] or NULL */
    float lr,
    int update_gamma,
    const uint32_t* __restrict__ d_active_rows,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f
) {
    if (threadIdx.x != 0) return;
    float eff_lr = scar_dev_ctrl_lr_e8(d_step_ctrl, lr, ctrl_lr_scale);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if (!(lr_c > 0.0f)) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;
    float tau_old = scar_dev_sanitize(d_tau_gamma[0]);
    float g_tau = d_g_tau ? scar_dev_sanitize(d_g_tau[0]) : 0.0f;
    if (fabsf(tau_old) < SCAR_TAU_SADDLE_PROBE_EPS && fabsf(g_tau) > SCAR_UNIT_NORM_EPS_F32) {
        /* Escape flat saddle point near tau == 0 */
        g_tau = g_tau / (fabsf(g_tau) + SCAR_TAU_ZERO_DEADZONE);
    }
    float tau_new = scar_dev_clamp_finite(tau_old - 0.25f * lr_c * g_tau, SCAR_TAU_UPDATE_LO_CUDA, SCAR_TAU_UPDATE_HI_CUDA);
    if (fabsf(tau_new) < SCAR_TAU_ZERO_DEADZONE) {
        tau_new = (tau_old >= 0.0f) ? SCAR_TAU_ZERO_DEADZONE : -SCAR_TAU_ZERO_DEADZONE;
    }
    d_tau_gamma[0] = tau_new;

    if (update_gamma && d_g_gam) {
        float gam_old = scar_dev_sanitize(d_tau_gamma[1]);
        float g_gam = scar_dev_sanitize(d_g_gam[0]);
        if (fabsf(gam_old) < SCAR_TAU_SADDLE_PROBE_EPS && fabsf(g_gam) > SCAR_UNIT_NORM_EPS_F32) {
            g_gam = g_gam / (fabsf(g_gam) + SCAR_TAU_ZERO_DEADZONE);
        }
        float gam_new = scar_dev_clamp_finite(gam_old - 0.25f * lr_c * g_gam, -SCAR_GAMMA_UPDATE_ABS_MAX, SCAR_GAMMA_UPDATE_ABS_MAX);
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
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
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
        float xc = scar_dev_clamp_finite(d_x[n * (size_t)I + col], -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32);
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
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    int m0 = (int)blockIdx.x * 32;
    if (n_act <= 0 || m0 >= n_act || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_dekker_wmma_acc32x32_init(sm, acc, tid);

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
        scar_dev_dekker_wmma_step_32x32_k64_persist<true, false>(sm, acc, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(sm, acc, tid);

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int gm = m0 + (idx >> 5);
        int rc = idx & 31;
        if (gm < n_act && rc < r_chunk) {
            d_xa_out[(size_t)gm * (size_t)r_chunk + (size_t)rc] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc.acc8[u]), -1e30f, 1e30f);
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
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    int m0 = (int)blockIdx.x * 32;
    if (n_act <= 0 || m0 >= n_act || r_chunk <= 0) return;

    int tid = (int)threadIdx.x; /* 128 threads (4 warps) */
    int r_q = (int)scar_ternary_row_bytes((uint32_t)r_s);
    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_dekker_wmma_acc32x32_init(sm, acc, tid);

    #pragma unroll 1
    for (int o0 = 0; o0 < O; o0 += 64) {
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            int gm = m0 + r;
            int go = o0 + c;
            sm.a.f_stage[r][c] = (gm < n_act && go < O)
                ? scar_dev_clamp_finite(d_dy[(size_t)gm * (size_t)O + (size_t)go], -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32)
                : 0.0f;
            float bv = (r < r_chunk && go < O)
                ? scar_unpack_ternary_elem(d_b_src_2bit + (size_t)go * (size_t)r_q, (size_t)(r0_s + r))
                : 0.0f;
            sm.b.h.hi[r][c] = __half_as_ushort(__float2half_rn(bv));
        }
        scar_dev_dekker_wmma_step_32x32_k64_persist<true, false>(sm, acc, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(sm, acc, tid);

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int gm = m0 + (idx >> 5);
        int rc = idx & 31;
        if (gm < n_act && rc < r_chunk) {
            d_dyb_out[(size_t)gm * (size_t)r_chunk + (size_t)rc] =
                scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(acc.acc8[u]), -1e30f, 1e30f);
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
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) return;

    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    size_t tot = (size_t)n_act * (size_t)r_chunk;
    double acc = 0.0;
    for (size_t idx = (size_t)blockIdx.x * 256ULL + (size_t)tid; idx < tot; idx += (size_t)gridDim.x * 256ULL) {
        acc += (double)scar_dev_sanitize(d_xa[idx]) * (double)scar_dev_sanitize(d_dyb[idx]);
    }
    double sum = scar_dev_coop256_reduce_sum_f64(acc, warp, lane);
    if (tid == 0) {
        double norm_n = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
        double d_inv_sqrt_ir = norm_n / sqrt((double)I * (double)r_s);
        float contrib = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(sum * d_inv_sqrt_ir), -1e34f, 1e34f);
        if (contrib != 0.0f) {
            atomicAdd(d_g_gam_out, contrib);
        }
    }
}

SCAR_DEV double scar_dev_tern_grad_scale_f64(
    const float* d_tau_gamma,
    int n_act,
    int I,
    int r_s,
    int dy_already_scaled
) {
    double norm_n = dy_already_scaled ? 1.0 : (1.0 / (double)n_act);
    double d_inv_sqrt_ir = norm_n / sqrt((double)I * (double)r_s);
    float gam_raw = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.05f;
    float gam_eff = (fabsf(gam_raw) < 0.02f) ? ((gam_raw >= 0.0f) ? 0.02f : -0.02f) : gam_raw;
    return (double)gam_eff * d_inv_sqrt_ir;
}

__global__ void scar_uvv_tern_ga_wmma_kernel(
    const float* __restrict__ d_dyb,            /* [N, r_chunk] */
    const float* __restrict__ d_x_rot,          /* [N, I] */
    const float* __restrict__ d_tau_gamma,      /* [2] */
    float* __restrict__ d_ga_out,               /* [r_chunk, I] (pre-zeroed when gridDim.y > 1) */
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
    const int is_splitk = (gridDim.y > 1u) ? 1 : 0;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (!is_splitk) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                int rc = idx >> 5;
                int gi = col0 + (idx & 31);
                if (rc < r_chunk && gi < I) {
                    d_ga_out[(size_t)rc * (size_t)I + (size_t)gi] = 0.0f;
                }
            }
        }
        return;
    }

    uint64_t t_beg_u = 0ULL, t_end_u = 0ULL;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)n_act, gridDim.y, blockIdx.y, 6u, &t_beg_u, &t_end_u);
    if (t_beg_u >= t_end_u) return;
    int t_end = (int)t_end_u;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_dekker_wmma_acc32x32_init(sm, acc, tid);
    int gi_lane = col0 + lane;

    #pragma unroll 1
    for (int t0 = (int)t_beg_u; t0 < t_end; t0 += 64) {
        #pragma unroll
        for (int k = warp; k < 64; k += 4) {
            int gn = t0 + k;
            sm.a.f_stage[lane][k] = (gn < t_end && lane < r_chunk)
                ? scar_dev_sanitize(d_dyb[(size_t)gn * (size_t)r_chunk + (size_t)lane])
                : 0.0f;
            sm.b.f_stage[lane][k] = (gn < t_end && gi_lane < I)
                ? scar_dev_sanitize(d_x_rot[(size_t)gn * (size_t)I + (size_t)gi_lane])
                : 0.0f;
        }
        scar_dev_dekker_wmma_step_32x32_k64_persist<false, false>(sm, acc, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(sm, acc, tid);

    double sc_tern_d = scar_dev_tern_grad_scale_f64(d_tau_gamma, n_act, I, r_s, dy_already_scaled);
    double cap = is_splitk
        ? fmin(scar_dev_atomic_grad_cap_f64((double)gridDim.y, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64), 1e34 / (double)gridDim.y)
        : 1e34;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rc = idx >> 5;
        int gi = col0 + (idx & 31);
        if (rc < r_chunk && gi < I) {
            scar_dev_store_or_atomic_add_capped_f64_to_f32(
                &d_ga_out[(size_t)rc * (size_t)I + (size_t)gi],
                acc.acc8[u] * sc_tern_d, is_splitk, cap
            );
        }
    }
}

__global__ void scar_uvv_tern_gb_wmma_kernel(
    const float* __restrict__ d_dy,             /* [N, O] */
    const float* __restrict__ d_xa,             /* [N, r_chunk] */
    const float* __restrict__ d_tau_gamma,      /* [2] */
    float* __restrict__ d_gb_tile_out,          /* [o_cnt, r_s] (pre-zeroed per o0 tile when gridDim.y > 1) */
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
    const int is_splitk = (gridDim.y > 1u) ? 1 : 0;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    if (n_act <= 0) {
        if (!is_splitk) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                int rr = row_sub + (idx >> 5);
                int rc = idx & 31;
                if (rr < o_cnt && rc < r_chunk) {
                    d_gb_tile_out[(size_t)rr * (size_t)r_s + (size_t)(r0_s + rc)] = 0.0f;
                }
            }
        }
        return;
    }

    uint64_t t_beg_u = 0ULL, t_end_u = 0ULL;
    scar_dev_splitk_chunk_range_u64((uint64_t)(unsigned)n_act, gridDim.y, blockIdx.y, 6u, &t_beg_u, &t_end_u);
    if (t_beg_u >= t_end_u) return;
    int t_end = (int)t_end_u;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    ScarDekkerWmmaAcc32x32 acc;
    scar_dev_dekker_wmma_acc32x32_init(sm, acc, tid);
    int rr_lane = row_sub + lane;
    int go_lane = o0 + rr_lane;

    #pragma unroll 1
    for (int t0 = (int)t_beg_u; t0 < t_end; t0 += 64) {
        #pragma unroll
        for (int k = warp; k < 64; k += 4) {
            int gn = t0 + k;
            sm.a.f_stage[lane][k] = (gn < t_end && rr_lane < o_cnt && go_lane < O)
                ? scar_dev_clamp_finite(d_dy[(size_t)gn * (size_t)O + (size_t)go_lane], -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32)
                : 0.0f;
            sm.b.f_stage[lane][k] = (gn < t_end && lane < r_chunk)
                ? scar_dev_sanitize(d_xa[(size_t)gn * (size_t)r_chunk + (size_t)lane])
                : 0.0f;
        }
        scar_dev_dekker_wmma_step_32x32_k64_persist<false, false>(sm, acc, tid);
    }
    scar_dev_dekker_wmma_acc32x32_finalize(sm, acc, tid);

    double sc_tern_d = scar_dev_tern_grad_scale_f64(d_tau_gamma, n_act, I, r_s, dy_already_scaled);
    double cap = is_splitk
        ? fmin(scar_dev_atomic_grad_cap_f64((double)gridDim.y, SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64), 1e34 / (double)gridDim.y)
        : 1e34;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rr = row_sub + (idx >> 5);
        int rc = idx & 31;
        if (rr < o_cnt && rc < r_chunk) {
            scar_dev_store_or_atomic_add_capped_f64_to_f32(
                &d_gb_tile_out[(size_t)rr * (size_t)r_s + (size_t)(r0_s + rc)],
                acc.acc8[u] * sc_tern_d, is_splitk, cap
            );
        }
    }
}

__global__ void scar_uvv_apply_rational_c1_ternary_rows_kernel(
    uint8_t* d_packed_rows,                     /* [rows, full_cols/4] updated in-place */
    const float* __restrict__ d_grad_rows,      /* [rows, cols] */
    int rows,
    int cols,                                   /* active columns updated (multiple of 4) */
    int full_cols,                              /* row stride in elements of d_packed_rows */
    int row_offset,
    uint64_t step_seed,
    float lr,
    float c1_tau,
    const uint32_t* __restrict__ d_active_rows,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f,
    uint64_t ctrl_step_add = 0ULL
) {
    int rr = (int)blockIdx.x;
    float eff_lr = scar_dev_ctrl_lr_e8(d_step_ctrl, lr, ctrl_lr_scale);
    uint64_t eff_seed = scar_dev_ctrl_step_add(d_step_ctrl, step_seed, ctrl_step_add);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if (rr >= rows || cols < 1 || !(lr_c > 0.0f)) return;
    if (d_active_rows != nullptr && d_active_rows[0] == 0u) return;

    int tid = (int)threadIdx.x; /* 64 threads */
    uint8_t* p_row = d_packed_rows + (size_t)rr * (size_t)scar_ternary_row_bytes((uint32_t)full_cols);
    const float* g_row = d_grad_rows + (size_t)rr * (size_t)cols;
    scar_dev_apply_rational_c1_ternary_row_common<64>(
        p_row, p_row, nullptr, nullptr, g_row,
        cols, lr_c, c1_tau, tid, eff_seed, row_offset + rr, 1
    );
}

/* ============================================================================
 * ATLS (Rank-by-Rank Orthogonalized Deflation Alternating Ternary Least Squares)
 *   Fits each rank r in 0 .. eff_rs - 1 sequentially against the deflated rotated
 *   residual R^{(-r)} = R^{(0)} - sum_{k != r} alpha_k b_k a_k^T with zero [O,I] buffer!
 * ============================================================================ */

/* Single-source ATLS deflated rotated residual element (64T pure .shared FWHT-64, Law 6 clean) */
SCAR_DEV double scar_dev_atls_deflated_res_elem_f64(
    const float* w_tot_row,
    const uint8_t* d_codes_u8,
    const uint16_t* d_shells_u16,
    const uint8_t* d_a_tern_2bit,
    const uint8_t* b_r,
    const float* d_alpha_r,
    const float* d_signs,
    int go,
    int col,
    int I,
    int i_bytes,
    int i_q,
    int r_s,
    int r_target,
    float sqrt_i,
    float inv_sqrt_i,
    int tid
) {
    __shared__ float s_atls_fwht64[64];
    uint8_t code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
    float mu = (code != 0u) ? scar_dev_e8_ms_shell_mul(d_shells_u16, (size_t)go, col, I) : 0.0f;
    float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
    float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
    float w_tot_rot = scar_dev_fwht64_2stage_smem(w_in, sgn, tid, s_atls_fwht64, 0) * sqrt_i;
    double res_def = ((double)w_tot_rot - (double)mu * (double)c_lut_e8[code][col & 7]) * (double)inv_sqrt_i;
    for (int k = 0; k < r_s; ++k) {
        if (k == r_target) continue;
        float ak = scar_dev_sanitize(d_alpha_r[k]);
        if (ak == 0.0f) continue;
        float bk = scar_unpack_ternary_elem(b_r, (size_t)k);
        if (bk == 0.0f) continue;
        float av = scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)k * (size_t)i_q, (size_t)col);
        res_def -= (double)ak * (double)bk * (double)av;
    }
    return res_def;
}

__global__ void scar_atls_rank_accum_aproj_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] std space */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;

    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        double res_def = scar_dev_atls_deflated_res_elem_f64(
            w_tot_row, d_codes_u8, d_shells_u16, d_a_tern_2bit, b_r, d_alpha_r, d_signs,
            go, col, I, i_bytes, i_q, r_s, r_target, sqrt_i, inv_sqrt_i, tid
        );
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

    double sq = 0.0;
    for (int c = tid; c < cols; c += 64) {
        float v = scar_dev_sanitize(d_proj[c]);
        sq += (double)v * (double)v;
    }
    double tot_sq = scar_dev_coop64_reduce_sum_f64(sq, warp, lane);
    float rms = sqrtf(scar_dev_clamp_f64_to_f32(tot_sq / (double)cols));
    float thresh = SCAR_TERNARY_THRESH_RMS_COEFF * rms;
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
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
        double res_def = scar_dev_atls_deflated_res_elem_f64(
            w_tot_row, d_codes_u8, d_shells_u16, d_a_tern_2bit, b_r, d_alpha_r, d_signs,
            go, col, I, i_bytes, i_q, r_s, r_target, sqrt_i, inv_sqrt_i, tid
        );
        float av_t = scar_unpack_ternary_elem(a_target, (size_t)col);
        row_dot += res_def * (double)av_t;
    }

    double dot_tot = scar_dev_coop64_reduce_sum_f64(row_dot, warp, lane);
    if (tid == 0) {
        d_bproj_col_out[go] = scar_dev_clamp_f64_to_f32(dot_tot);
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
    double tot_sq_b = scar_dev_coop256_reduce_sum_f64(loc_sq_b, warp, lane);
    double tot_na2  = scar_dev_coop256_reduce_sum_f64(loc_na2, warp, lane);
    float th_b = SCAR_TERNARY_THRESH_RMS_COEFF * sqrtf(scar_dev_clamp_f64_to_f32(tot_sq_b / (double)O));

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
    double tot_num = scar_dev_coop256_reduce_sum_f64(loc_num, warp, lane);
    double tot_cnt = scar_dev_coop256_reduce_sum_f64(loc_cnt, warp, lane);
    if (tid == 0) {
        double den_r = tot_cnt * tot_na2;
        d_alpha_r[r_target] = (den_r > 1e-12) ? scar_dev_clamp_f64_to_f32(tot_num / den_r) : 0.0f;
    }
}

/* Accumulate shared scalar gamma_scar LS numerator & denominator over tile [r0 .. r0+c_rows) */
__global__ void scar_atls_accum_gamma_ls_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] */
    const uint8_t* __restrict__ d_codes_u8,     /* [O, I/8] */
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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
        float mu = (code != 0u) ? scar_dev_e8_ms_shell_mul(d_shells_u16, (size_t)go, col, I) : 0.0f;
        float sgn = d_signs ? d_signs[col] : scar_rademacher_sign(0ULL, col & 63);
        float w_in = scar_dev_clamp_finite(w_tot_row[col], -1.0e36f, 1.0e36f);
        float w_tot_rot = scar_dev_fwht64_2stage_smem(w_in, sgn, tid, smem64, 0) * sqrt_i;
        double res = ((double)w_tot_rot - (double)mu * (double)c_lut_e8[code][col & 7]) * (double)inv_sqrt_i;

        double ba = 0.0;
        for (int r = 0; r < r_s; ++r) {
            ba += (double)(scar_unpack_ternary_elem(b_dst, (size_t)r) *
                           scar_unpack_ternary_elem(d_a_tern_2bit + (size_t)r * (size_t)i_q, (size_t)col));
        }
        row_num += res * ba;
        row_den += ba * ba;
    }
    double tot_num = scar_dev_coop64_reduce_sum_f64(row_num, warp, lane);
    double tot_den = scar_dev_coop64_reduce_sum_f64(row_den, warp, lane);
    if (tid == 0) {
        atomicAdd(&d_num_den_accum[0], scar_dev_clamp_f64_to_f32(tot_num));
        atomicAdd(&d_num_den_accum[1], scar_dev_clamp_f64_to_f32(tot_den));
    }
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
    if (den > 1e-6f && fabsf(tau) > SCAR_UNIT_NORM_EPS_F32) {
        /* Recall w_std = w_q + (b @ a) * (gamma / (sqrt(I * r_s) * tau))
         * => LS optimal (gamma / (sqrt(I * r_s) * tau)) = num / den
         * => gamma = (num / den) * tau * sqrt(I * r_s) */
        float gam = (num / den) * tau * sqrtf((float)((double)I * (double)r_s));
        d_tau_gamma[1] = scar_dev_clamp_finite(gam, -SCAR_GAMMA_UPDATE_ABS_MAX, SCAR_GAMMA_UPDATE_ABS_MAX);
    }
}

/* Re-center Vernier (or flush to 0x88/0 for crystal_only export) after ATLS update! */
__global__ void scar_atls_recenter_vernier_or_crystal_kernel(
    const float* __restrict__ d_tile_w_tot,     /* [c_rows, I] */
    uint8_t* __restrict__ d_codes_u8,           /* [O, I/8] */
    uint16_t* __restrict__ d_shells_u16,        /* [O, I/64] or NULL */
    void* __restrict__ d_vor,                   /* [O, I/2] or [O, I] */
    const uint8_t* __restrict__ d_a_tern_2bit,
    const uint8_t* __restrict__ d_b_tern_2bit,
    const float* __restrict__ d_signs,
    const float* __restrict__ d_tau_gamma,
    uint32_t* __restrict__ d_flips_counter,
    uint32_t vernier_bits,
    int O,
    int I,
    int r_s,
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
    __shared__ uint8_t s_new_sh[8];
    __shared__ int8_t s_q[64];
    const bool has_shells = (d_shells_u16 != nullptr);

    float tau = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[0]) : 1.0f;
    float gam = d_tau_gamma ? scar_dev_sanitize(d_tau_gamma[1]) : 0.0f;
    float tau_safe = (fabsf(tau) > SCAR_UNIT_NORM_EPS_F32) ? tau : 1.0f;
    double sc_tern_rot_d = (r_s > 0 && fabsf(gam) > 0.0f && fabsf(tau) > SCAR_UNIT_NORM_EPS_F32)
                               ? (((double)gam / sqrt((double)r_s)) / (double)tau_safe)
                               : 0.0;
    float sqrt_i = sqrtf((float)I);
    float v_del = SCAR_VORONOI_DELTA_8BIT;
    int q_lo = SCAR_UVV_Q8_LO, q_hi = SCAR_UVV_Q8_HI_HOMOTHETIC;
    scar_uvv_vernier_bounds(vernier_bits, 1, &v_del, &q_lo, &q_hi);

    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    int i_q = (int)scar_ternary_row_bytes((uint32_t)I);
    const float* w_tot_row = d_tile_w_tot + (size_t)rr * (size_t)I;
    uint32_t flips = 0u;

    #pragma unroll 1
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
        float rem_rot = scar_dev_clamp_f64_to_f32(rem_rot_d);
        s_target_rot[tid] = rem_rot;
        __syncthreads();

        uint16_t old_sh16 = has_shells ? d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] : 0u;
        if (tid < 8) {
            int g_byte = (b64 << 3) + tid;
            uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            uint8_t old_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)tid) : 0u;
            uint8_t best_c = old_c;
            uint8_t best_sh = old_sh;
            if (!reassign_e8_and_zero_vernier && vernier_bits == 4u) {
                if (has_shells) {
                    best_c = scar_dev_uvv_joint_e8_ms_vernier4_min_mse(&s_target_rot[tid << 3], old_c, old_sh, c_lut_e8, &best_sh);
                } else {
                    best_c = scar_dev_uvv_joint_e8_vernier4_min_mse(&s_target_rot[tid << 3], old_c, c_lut_e8);
                    best_sh = 0u;
                }
            } else if (has_shells) {
                best_c = scar_dev_encode_e8_ms_smem_octad(s_target_rot, tid, true, old_c, &best_sh);
            } else {
                best_c = scar_dev_encode_e8_lut_f64(
                    &s_target_rot[tid << 3], reassign_e8_and_zero_vernier ? 1 : 0, old_c
                );
                best_sh = 0u;
            }
            s_new_c[tid]  = best_c;
            s_new_sh[tid] = best_sh;
            d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
            if (best_c != old_c || (has_shells && best_c != 0u && best_sh != old_sh)) flips += 1u;
        }
        __syncthreads();
        if (tid == 0 && has_shells) {
            uint8_t sh8_loc[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[k];
            d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
        }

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
            uint8_t cur_sh = s_new_sh[tid >> 3];
            double mu_cur = (cur_c != 0u) ? (has_shells ? (double)scar_core_e8_ms_shell_mul_f32((uint32_t)cur_sh) : 1.0) : 0.0;
            double rem_d = (double)rem_rot - mu_cur * (double)c_lut_e8[cur_c][col & 7];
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

    scar_dev_warp0_accum_flips(flips, tid, d_flips_counter);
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
        double coeff = scar_dev_coop64_reduce_sum_f64(dot, warp, lane) * inv_o;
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
    float* d_ap_work_f32,
    __half* __restrict__ d_ap_out_f16,
    int r_fast,
    int I
) {
    if (blockIdx.x != 0 || r_fast <= 0 || I <= 0 || !d_ap_work_f32 || !d_ap_out_f16) return;
    int tid = (int)threadIdx.x; /* 256 threads = 8 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    #pragma unroll 1
    for (int rf = 0; rf < r_fast; ++rf) {
        float* row = d_ap_work_f32 + (size_t)rf * (size_t)I;
        auto mgs2_ortho_and_norm_sq = [&]() -> double {
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                #pragma unroll 1
                for (int j = 0; j < rf; ++j) {
                    const float* prev = d_ap_work_f32 + (size_t)j * (size_t)I;
                    double d = 0.0;
                    for (int c = tid; c < I; c += 256) {
                        d += (double)scar_dev_sanitize(row[c]) * (double)scar_dev_sanitize(prev[c]);
                    }
                    double proj = scar_dev_coop256_reduce_sum_f64(d, warp, lane);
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
            return scar_dev_coop256_reduce_sum_f64(n2, warp, lane);
        };

        double n2_tot = mgs2_ortho_and_norm_sq();
        if (!(n2_tot > 1e-24)) {
            for (int c = tid; c < I; c += 256) {
                row[c] = scar_rademacher_sign(SCAR_FAST_SCAR_AP_SEED + (uint64_t)rf, c);
            }
            __syncthreads();
            n2_tot = mgs2_ortho_and_norm_sq();
        }

        double inv_n = scar_unit_inv_norm_f64(n2_tot);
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
    uint16_t* d_shells_u16,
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
    cudaStream_t stream,
    float* d_ext_tile_w = nullptr,
    size_t ext_tile_w_floats = 0u
) {
    if (!accum || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;

    int rc = 0;
    cudaError_t ce = cudaSuccess;
    uint8_t*  tmp_atls_alloc = nullptr;
    uint8_t*  d_codes_orig = nullptr;
    uint16_t* d_shells_orig = nullptr;
    uint8_t*  d_a_orig = nullptr;
    uint8_t*  d_b_orig = nullptr;
    float*    d_bproj_col = nullptr;
    float*    d_alpha_r = nullptr;
    float*    d_ap_new = nullptr;
    const float* d_tau_gamma_orig = (d_tau_gamma != nullptr) ? (accum->d_scalars + 6) : nullptr;

    int tile_rows = (int)accum->tile_rows;
    if (tile_rows < 1) tile_rows = 1;
    float* d_tile_w_buf = accum->d_tile_w;
    if (d_ext_tile_w != nullptr && ext_tile_w_floats >= (size_t)I) {
        size_t wide_r_sz = ext_tile_w_floats / (size_t)I;
        if (wide_r_sz > (size_t)SCAR_UVV_EXT_TILE_ROWS_MAX) wide_r_sz = (size_t)SCAR_UVV_EXT_TILE_ROWS_MAX;
        if ((int)wide_r_sz > tile_rows) {
            tile_rows = (int)wide_r_sz;
            d_tile_w_buf = d_ext_tile_w;
        }
    }

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int passes = (flush_to_crystal_only && eff_rs > 0) ? 2 : 1;
    int n_atls = (atls_iters > 0) ? atls_iters : 1;
    size_t c_bytes = (size_t)scar_op_e8_bytes((uint32_t)O, (uint32_t)I);
    size_t s_bytes = (size_t)scar_op_e8_shells_bytes((uint32_t)O, (uint32_t)I);
    size_t i_q = (size_t)scar_ternary_row_bytes((uint32_t)I);
    size_t r_q = (size_t)scar_ternary_row_bytes((uint32_t)eff_rs);
    size_t a_bytes = (size_t)eff_rs * i_q;
    size_t b_bytes = (size_t)O * r_q;
    int need_ap_new = (!flush_to_crystal_only && r_fast > 0 && r_fast <= 32 &&
                       d_bp_f16 != nullptr && d_ap_f16 != nullptr &&
                       d_vor != nullptr && vernier_bits != 0u) ? 1 : 0;
    size_t ap_elems = need_ap_new ? ((size_t)r_fast * (size_t)I) : 0u;

    ScarAtlsWsLayout ws_lay;
    if (scar_atls_compute_ws_layout(
            (uint32_t)O, (uint32_t)I, (uint32_t)eff_rs, (uint32_t)(r_fast > 0 ? r_fast : 0),
            (passes > 1) ? 1 : 0, need_ap_new, &ws_lay) != 0) {
        return -2;
    }

    if (ws_lay.total_bytes > 0u) {
        uint8_t* ws_base = nullptr;
        if (accum->d_atls_ws != nullptr && accum->atls_ws_bytes >= ws_lay.total_bytes) {
            ws_base = (uint8_t*)accum->d_atls_ws;
        } else {
            ce = scar_cuda_malloc_async((void**)&tmp_atls_alloc, ws_lay.total_bytes, stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
            ws_base = tmp_atls_alloc;
        }
        if (passes > 1) {
            d_codes_orig = ws_base + ws_lay.o_codes;
            if (d_shells_u16 != nullptr) d_shells_orig = (uint16_t*)(void*)(ws_base + ws_lay.o_shells);
        }
        if (eff_rs > 0) {
            d_a_orig    = ws_base + ws_lay.o_a;
            d_b_orig    = ws_base + ws_lay.o_b;
            d_bproj_col = (float*)(void*)(ws_base + ws_lay.o_bproj);
            d_alpha_r   = (float*)(void*)(ws_base + ws_lay.o_alpha);
        }
        if (need_ap_new) d_ap_new = (float*)(void*)(ws_base + ws_lay.o_ap);
    }

    /* Snapshot exact pre-ATLS operator state ONCE before pass 0 so pass 1 refits against true W_tot! */
    if (passes > 1) {
        ce = cudaMemcpyAsync(d_codes_orig, d_codes_u8, c_bytes, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        if (d_shells_orig != nullptr && d_shells_u16 != nullptr) {
            ce = cudaMemcpyAsync(d_shells_orig, d_shells_u16, s_bytes, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) { rc = -((int)ce); goto cleanup; }
        }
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
        const uint8_t* codes_for_recon   = (d_codes_orig != nullptr) ? d_codes_orig : d_codes_u8;
        const uint16_t* shells_for_recon = (d_shells_orig != nullptr) ? d_shells_orig : d_shells_u16;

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
                            codes_for_recon, shells_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                            d_tile_w_buf, O, I, eff_rs, r_fast, r0, c_rows, 0
                        );
                        scar_atls_rank_accum_aproj_kernel<<<c_rows, 64, 0, stream>>>(
                            d_tile_w_buf, d_codes_u8, d_shells_u16, d_a_tern_2bit, d_b_tern_2bit,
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
                            codes_for_recon, shells_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                            d_tile_w_buf, O, I, eff_rs, r_fast, r0, c_rows, 0
                        );
                        scar_atls_rank_bproj_tile_kernel<<<c_rows, 64, 0, stream>>>(
                            d_tile_w_buf, d_codes_u8, d_shells_u16, d_a_tern_2bit, d_b_tern_2bit,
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
                    codes_for_recon, shells_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                    d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                    d_tile_w_buf, O, I, eff_rs, r_fast, r0, c_rows, 0
                );
                scar_atls_accum_gamma_ls_kernel<<<c_rows, 64, 0, stream>>>(
                    d_tile_w_buf, d_codes_u8, d_shells_u16, d_a_tern_2bit, d_b_tern_2bit,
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
                codes_for_recon, shells_for_recon, d_vor, vernier_bits, d_a_orig, d_b_orig,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma_orig,
                d_tile_w_buf, O, I, eff_rs, r_fast, r0, c_rows, 0
            );
            scar_atls_recenter_vernier_or_crystal_kernel<<<c_rows, 64, 0, stream>>>(
                d_tile_w_buf, d_codes_u8, d_shells_u16, d_vor_recenter, d_a_tern_2bit, d_b_tern_2bit,
                d_signs_in, d_tau_gamma_new, d_e8_flips_counter,
                vernier_bits, O, I, eff_rs, r0, c_rows, flush_to_crystal_only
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
            scar_atls_ap_init_damped_kernel<<<(unsigned)scar_core_ceil_div_256_u64((uint64_t)ap_elems), SCAR_GPU_1D_BLOCK_256, 0, stream>>>(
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

/* ============================================================================
 * Wave 7B-2: Zero-Shadow Block-64 FP16 + 2^E Micro-Batch Gradient Accumulation
 * ============================================================================ */

__global__ void scar_grad_accum_add_f32_kernel(
    float* __restrict__ d_dst,
    const float* __restrict__ d_src,
    size_t count,
    const uint32_t* __restrict__ d_active_guard
) {
    if (d_active_guard != nullptr && d_active_guard[0] == 0u) return;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        double sum = (double)scar_dev_sanitize(d_dst[i]) + (double)scar_dev_sanitize(d_src[i]);
        d_dst[i] = scar_dev_clamp_f64_to_f32(sum);
    }
}

__global__ void scar_grad_accum_scale_f32_kernel(
    float* __restrict__ d_buf,
    size_t count,
    double scale,
    const uint32_t* __restrict__ d_active_guard,
    const uint32_t* __restrict__ d_denom_u32
) {
    if (d_active_guard != nullptr && d_active_guard[0] == 0u) return;
    double s = 0.0;
    const bool valid_pos_scale = (scale > 0.0 && scar_dev_isfinite_f64(scale));
    if (d_denom_u32 != nullptr && !valid_pos_scale) {
        uint32_t d = d_denom_u32[0];
        s = (d > 0u) ? (1.0 / (double)d) : 0.0;
    } else {
        s = scar_dev_isfinite_f64(scale) ? scale : 0.0;
    }
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        d_buf[i] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(d_buf[i]) * s);
    }
}

__global__ void scar_grad_accum_fill_i16_kernel(
    int16_t* __restrict__ d_buf,
    size_t count,
    int16_t val
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        d_buf[i] = val;
    }
}

int cuda_grad_accum_add_f32(
    float* d_dst,
    const float* d_src,
    size_t count,
    const uint32_t* d_active_guard,
    cudaStream_t stream
) {
    if (count == 0u) return 0;
    if (!d_dst || !d_src) return -2;
    uint32_t grid = scar_cuda_grid1d_cap(count);
    scar_grad_accum_add_f32_kernel<<<grid, SCAR_GPU_1D_BLOCK_256, 0, stream>>>(d_dst, d_src, count, d_active_guard);
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_grad_accum_scale_f32(
    float* d_buf,
    size_t count,
    double scale,
    const uint32_t* d_active_guard,
    cudaStream_t stream,
    const uint32_t* d_denom_u32
) {
    if (count == 0u) return 0;
    if (!d_buf) return -2;
    uint32_t grid = scar_cuda_grid1d_cap(count);
    scar_grad_accum_scale_f32_kernel<<<grid, SCAR_GPU_1D_BLOCK_256, 0, stream>>>(
        d_buf, count, scale, d_active_guard, d_denom_u32
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int cuda_grad_accum_fill_i16(
    int16_t* d_buf,
    size_t count,
    int16_t val,
    cudaStream_t stream
) {
    if (count == 0u) return 0;
    if (!d_buf) return -2;
    uint32_t grid = scar_cuda_grid1d_cap(count);
    scar_grad_accum_fill_i16_kernel<<<grid, SCAR_GPU_1D_BLOCK_256, 0, stream>>>(d_buf, count, val);
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

__global__ void scar_uvv_grad_accum_mark_active_kernel(
    uint32_t* __restrict__ d_active_micros,
    const uint32_t* __restrict__ d_active_rows,
    int N,
    int is_reset
) {
    if (threadIdx.x != 0 || !d_active_micros) return;
    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    uint32_t inc = (n_act > 0) ? 1u : 0u;
    d_active_micros[0] = is_reset ? inc : (d_active_micros[0] + inc);
}

/* Block-64 transient FP16 + 2^E gradient merge kernel (Zero-Shadow, IEEE-754 extreme-safe):
 * Stores e_store = clamp(e_raw - 14, -250, +250) so max(|sum|) * 2^-e_store in [16384, 32768) < 65504,
 * absorbing 16 * FLT_MAX and FLT_TRUE_MIN (2^-149) with +14 extra bits of normal FP16 intra-block range.
 * On is_commit: averages in FP64 -> writes d_tile_grad and resets d_grad_exp to EMPTY sentinel. */
__global__ void scar_uvv_grad_accum_fp16_2e_kernel(
    float* __restrict__ d_tile_grad,              /* [c_rows, I] */
    uint16_t* __restrict__ d_grad_h16_tile,       /* [c_rows, I] */
    int16_t* __restrict__ d_grad_exp_tile,        /* [c_rows, I/64] */
    const uint32_t* __restrict__ d_active_rows,   /* micro-batch active rows guard */
    const uint32_t* __restrict__ d_active_micros, /* [1] window active micro-batches count */
    int N,
    int I,
    int c_rows,
    int is_reset,
    int is_commit,
    float avg_denom
) {
    int r = (int)blockIdx.x;
    int b64 = (int)blockIdx.y;
    int n_blk64 = I >> 6;
    if (r >= c_rows || b64 >= n_blk64) return;

    int tid = (int)threadIdx.x; /* 64 threads = 2 warps */
    int warp = tid >> 5;
    int lane = tid & 31;

    int n_act = scar_dev_clamp_active_rows(N, d_active_rows);
    int mb_act = (n_act > 0) ? 1 : 0;
    /* CTA-uniform early-out: empty intermediate micro-batch causes 0 HBM traffic and 0 re-quant drift */
    if (!is_reset && !is_commit && !mb_act) return;

    size_t blk_idx  = (size_t)r * (size_t)n_blk64 + (size_t)b64;
    size_t elem_idx = (size_t)r * (size_t)I + (size_t)((b64 << 6) + tid);

    constexpr int kGaExpClamp = 250;
    double prev_v = 0.0;
    if (!is_reset) {
        int e_old = (int)d_grad_exp_tile[blk_idx];
        if (e_old > SCAR_DEKKER_EXP_VALID_FLOOR) {
            int e_clamped = (e_old < -kGaExpClamp) ? -kGaExpClamp : ((e_old > kGaExpClamp) ? kGaExpClamp : e_old);
            double h_val = (double)scar_dev_sanitize(__half2float(__ushort_as_half(d_grad_h16_tile[elem_idx])));
            prev_v = h_val * scar_pow2_exact_f64(e_clamped);
        }
    }

    double cur_v = mb_act ? (double)scar_dev_sanitize(d_tile_grad[elem_idx]) : 0.0;
    double sum_v = prev_v + cur_v;
    if (!scar_dev_isfinite_f64(sum_v)) sum_v = 0.0;

    if (is_commit) {
        double denom = 1.0;
        if (avg_denom > 0.0f && scar_isfinite_f32(avg_denom)) {
            denom = (double)avg_denom;
        } else if (d_active_micros != nullptr) {
            uint32_t act_m = d_active_micros[0];
            denom = (act_m > 0u) ? (double)act_m : 1.0;
        }
        d_tile_grad[elem_idx] = scar_dev_clamp_f64_to_f32(sum_v / denom);
        if (tid == 0) {
            d_grad_exp_tile[blk_idx] = (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        }
        return;
    }

    double amax_d = scar_dev_coop64_reduce_amax_f64(fabs(sum_v), warp, lane);
    if (!scar_dev_isfinite_f64(amax_d) || amax_d < scar_pow2_exact_f64(-220)) {
        d_grad_h16_tile[elem_idx] = 0u;
        if (tid == 0) {
            d_grad_exp_tile[blk_idx] = (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        }
    } else {
        int e_raw = scar_dev_f64_exponent(amax_d);
        int e_store = e_raw - 14;
        if (e_store < -kGaExpClamp) e_store = -kGaExpClamp;
        if (e_store >  kGaExpClamp) e_store =  kGaExpClamp;
        double scaled = sum_v * scar_pow2_exact_f64(-e_store);
        if (!scar_dev_isfinite_f64(scaled)) scaled = 0.0;
        if (scaled >  (double)SCAR_FP16_MAX_F32) scaled =  (double)SCAR_FP16_MAX_F32;
        if (scaled < -(double)SCAR_FP16_MAX_F32) scaled = -(double)SCAR_FP16_MAX_F32;
        d_grad_h16_tile[elem_idx] = __half_as_ushort(__float2half_rn((float)scaled));
        if (tid == 0) {
            d_grad_exp_tile[blk_idx] = (int16_t)e_store;
        }
    }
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
    size_t ext_x_rot_floats,
    uint16_t* d_shells_u16,
    int fast_1slice,
    const ScarUvvGradAccum* grad_accum,
    const ScarStepControlBlock* d_step_ctrl,
    float ctrl_lr_scale
) {
    if (!accum || N <= 0 || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;

    const bool use_ga = (grad_accum != nullptr && grad_accum->accum_k > 1u);
    if (grad_accum != nullptr) {
        if (grad_accum->accum_k == 0u || grad_accum->micro_idx >= grad_accum->accum_k) return -2;
        if (use_ga) {
            if (!grad_accum->d_grad_h16 || !grad_accum->d_grad_exp || !grad_accum->d_active_micros) return -2;
            if (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) {
                if (!grad_accum->d_ga_acc || !grad_accum->d_gb_acc || !grad_accum->d_gam_acc) return -2;
            }
        }
    }
    if (!use_ga && d_step_ctrl == nullptr && !(lr > 0.0f)) return 0;

    const bool is_reset  = !use_ga || (grad_accum->micro_idx == 0u);
    const bool is_commit = !use_ga || (grad_accum->micro_idx + 1u == grad_accum->accum_k);
    const bool do_commit_weights = is_commit && (d_step_ctrl != nullptr || lr > 0.0f);
    const uint32_t* d_commit_active = use_ga ? grad_accum->d_active_micros : d_active_rows;

    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    if (use_ga) {
        scar_uvv_grad_accum_mark_active_kernel<<<1, 1, 0, stream>>>(
            grad_accum->d_active_micros, d_active_rows, N, is_reset ? 1 : 0
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    int n_blk = I >> 6;
    float cov_ema = use_ga ? (0.05f / (float)grad_accum->accum_k) : 0.05f;
    /* 1. Update Block-64 input covariance EMA via Split-K + Dekker-WMMA (reuses dead accum->d_prec_mats!). */
    int sk_cov = 1;
    if (N >= 512 && n_blk > 0 && n_blk < 128) {
        sk_cov = (128 + n_blk - 1) / n_blk;
        int max_sk = N / 256;
        if (sk_cov > max_sk) sk_cov = max_sk;
        if (sk_cov > 16) sk_cov = 16;
        if (sk_cov < 1) sk_cov = 1;
    }
    if (sk_cov > 1) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_prec_mats, 0, (size_t)n_blk * 4096ULL * sizeof(float), stream));
        dim3 grid_cov((unsigned)n_blk, (unsigned)sk_cov, 1u);
        scar_uvv_batch_cov64_kernel<<<grid_cov, 256, 0, stream>>>(d_x, accum->d_prec_mats, N, I, cov_ema, d_active_rows);
        SCAR_CUDA_CHECK(cudaGetLastError());
        scar_uvv_cov64_ema_finalize_kernel<<<(unsigned)n_blk, 256, 0, stream>>>(
            accum->d_prec_mats, d_cov_blocks, N, n_blk, cov_ema, d_active_rows
        );
    } else {
        scar_uvv_batch_cov64_kernel<<<(unsigned)n_blk, 256, 0, stream>>>(d_x, d_cov_blocks, N, I, cov_ema, d_active_rows);
    }
    SCAR_CUDA_CHECK(cudaGetLastError());

    const float* null_mats_ptr = nullptr;
    if (do_commit_weights) {
        rc = cuda_block64_cholesky_solve_k64(d_cov_blocks, accum->d_prec_mats, n_blk, 0.015f, 1.0f, stream);
        if (rc != 0) return rc;

        if (d_cum_cov_blocks) {
            rc = cuda_block64_nullspace_projector_from_cov(d_cum_cov_blocks, accum->d_null_mats, n_blk, stream);
            if (rc != 0) return rc;
            null_mats_ptr = accum->d_null_mats;
        }
    }

    /* 2. Zero device scalar accumulators: d_scalars[0] = g_tau, d_scalars[1] = g_gam, d_scalars[8..135] = tile frob */
    if (!use_ga || do_commit_weights) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_scalars, 0, (size_t)SCAR_UVV_SCALARS_COUNT * sizeof(float), stream));
    }

    int has_tern = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? 1 : 0;
    if (has_tern && (size_t)N > (SIZE_MAX / sizeof(float)) / 64ULL) return -2;
    size_t tern_proj_floats = has_tern ? (2ULL * (size_t)N * 32ULL) : 0ULL;

    /* Select wide arena-backed tile scratch (up to SCAR_UVV_EXT_TILE_ROWS_MAX=4096 rows, <= 128 NS tiles in
     * d_scalars[8..135]) while preserving standalone ScarStreamingE8Accum::workspace_bytes < 4.5 MiB when d_ext_work == nullptr! */
    float* d_tile_grad_eff = accum->d_tile_grad;
    float* d_tile_w_eff    = accum->d_tile_w;
    float* d_tile_look_eff = accum->d_tile_look;
    float* d_ns_bmat_eff   = accum->d_ns_bmat;
    float* d_xa_tern_buf   = nullptr;
    float* d_dyb_tern_buf  = nullptr;

    int base_tile_rows = (int)accum->tile_rows;
    if (base_tile_rows < 1) base_tile_rows = 1;
    int tile_rows = base_tile_rows;
    size_t tile_cap_floats = (size_t)tile_rows * (size_t)accum->max_in_features;
    ScarUvvPrepackLayout pp_lay{};
    size_t pp_off = SIZE_MAX;
    bool use_uvv_prepack = false;

    if (d_ext_work != nullptr && ext_work_floats > 0ULL) {
        int max_tr = (O < (int)SCAR_UVV_EXT_TILE_ROWS_MAX) ? ((O + 31) & ~31) : (int)SCAR_UVV_EXT_TILE_ROWS_MAX;
        if (max_tr < 32) max_tr = 32;
        int chosen_tr = 0;
        const bool ext_aligned = scar_cuda_ptr_is_device_aligned(d_ext_work, 16u);

        /* Pass A: Pick largest tile_rows preserving M5.12 1x pre-transposed Dekker workspace (avoids greedy tail theft!). */
        if (ext_aligned) {
            for (int cand = max_tr; cand >= 32; cand -= 32) {
                size_t eff_rows = (cand > base_tile_rows) ? (size_t)cand : (size_t)base_tile_rows;
                size_t cap_rows = (eff_rows < (size_t)O) ? eff_rows : (size_t)O;
                size_t need_base = 0ULL;
                if (cand > base_tile_rows) {
                    size_t ns_fl = (size_t)(cand >> 5) * 1024ULL;
                    size_t tb_fl = (size_t)cand * (size_t)I;
                    if (tb_fl > (SIZE_MAX - ns_fl - tern_proj_floats) / 3ULL) continue;
                    need_base = 3ULL * tb_fl + ns_fl + tern_proj_floats;
                } else {
                    need_base = tern_proj_floats;
                }
                size_t cand_pp_off = 0ULL;
                ScarUvvPrepackLayout cand_lay;
                if (scar_checked_align_pow2_sz(need_base, 16u, &cand_pp_off) == 0 &&
                    scar_uvv_compute_prepack_layout((size_t)N, (size_t)I, cap_rows, &cand_lay) &&
                    cand_pp_off <= ext_work_floats &&
                    (ext_work_floats - cand_pp_off) >= cand_lay.total_floats) {
                    chosen_tr = (cand > base_tile_rows) ? cand : 0;
                    pp_lay = cand_lay;
                    pp_off = cand_pp_off;
                    use_uvv_prepack = true;
                    break;
                }
            }
        }
        /* Pass B: Legacy prepack-less fallback when d_ext_work cannot fit both tile scratch and prepack. */
        if (!use_uvv_prepack) {
            for (int cand = max_tr; cand >= 32; cand -= 32) {
                size_t ns_fl = (size_t)(cand >> 5) * 1024ULL;
                size_t tb_fl = (size_t)cand * (size_t)I;
                if (tb_fl <= (SIZE_MAX - ns_fl - tern_proj_floats) / 3ULL &&
                    ext_work_floats >= 3ULL * tb_fl + ns_fl + tern_proj_floats) {
                    chosen_tr = cand;
                    break;
                }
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

    /* M5.12 + Wave 7A-4 2-Stage Split-N Pre-Transposed 2^E Dekker workspace inside d_ext_work (64B aligned!). */
    uint16_t* d_pp_x_hi      = nullptr;
    uint16_t* d_pp_x_lo      = nullptr;
    uint16_t* d_pp_dy_hi     = nullptr;
    uint16_t* d_pp_dy_lo     = nullptr;
    int16_t*  d_pp_x_exp     = nullptr;
    int16_t*  d_pp_dy_exp    = nullptr;
    uint32_t* d_pp_x_ext     = nullptr;
    uint32_t* d_pp_dy_ext    = nullptr;
    uint32_t* d_pp_any_ext   = nullptr;
    uint32_t* d_pp_col_amax  = nullptr;
    uint32_t* d_pp_col_imin  = nullptr;
    const bool eff_uvv_1slice = (fast_1slice != 0) && use_uvv_prepack;
    auto launch_prepack_t = [&](const float* d_src, uint16_t* d_hi, uint16_t* d_lo,
                                int16_t* d_exp, uint32_t* d_ext, uint32_t* d_any_e,
                                int stride, int col_base, int cols) -> cudaError_t {
        int n_tiles = (cols + (int)(SCAR_DEKKER_TILE_64 - 1u)) / (int)SCAR_DEKKER_TILE_64;
        uint16_t* d_lo_eff = eff_uvv_1slice ? nullptr : d_lo;
        int sn = 1;
        if (N >= 4096 && n_tiles > 0 && n_tiles <= 32) {
            sn = (128 + n_tiles - 1) / n_tiles;
            int max_sn = N / 512;
            if (sn > max_sn) sn = max_sn;
            if (sn > 16) sn = 16;
            if (sn < 2) sn = 1;
        }
        if (sn > 1) {
            cudaError_t me = cudaMemsetAsync(d_pp_col_amax, 0, (size_t)cols * sizeof(uint32_t), stream);
            if (me != cudaSuccess) return me;
            me = cudaMemsetAsync(d_pp_col_imin, 0, (size_t)cols * sizeof(uint32_t), stream);
            if (me != cudaSuccess) return me;
            dim3 g_pp((unsigned)n_tiles, (unsigned)sn, 1u);
            scar_uvv_prepack_mat_t_stats_kernel<<<g_pp, 256, 0, stream>>>(
                d_src, d_pp_col_amax, d_pp_col_imin, N, stride, col_base, cols, d_active_rows
            );
            me = cudaGetLastError();
            if (me != cudaSuccess) return me;
            scar_uvv_prepack_mat_t_emit_kernel<<<g_pp, 256, 0, stream>>>(
                d_src, d_pp_col_amax, d_pp_col_imin,
                d_hi, d_lo_eff, d_exp, d_ext, d_any_e,
                N, stride, col_base, cols, pp_lay.n_pad32, d_active_rows, (int)eff_uvv_1slice
            );
            return cudaGetLastError();
        }
        scar_uvv_prepack_mat_t_kernel<<<(unsigned)n_tiles, 256, 0, stream>>>(
            d_src, d_hi, d_lo_eff, d_exp, d_ext, d_any_e,
            N, stride, col_base, cols, pp_lay.n_pad32, d_active_rows, (int)eff_uvv_1slice
        );
        return cudaGetLastError();
    };
    if (use_uvv_prepack) {
        float* pp_base = d_ext_work + pp_off;
        d_pp_x_hi     = reinterpret_cast<uint16_t*>(pp_base + pp_lay.x_hi_off);
        d_pp_x_lo     = reinterpret_cast<uint16_t*>(pp_base + pp_lay.x_lo_off);
        d_pp_dy_hi    = reinterpret_cast<uint16_t*>(pp_base + pp_lay.dy_hi_off);
        d_pp_dy_lo    = reinterpret_cast<uint16_t*>(pp_base + pp_lay.dy_lo_off);
        d_pp_x_exp    = reinterpret_cast<int16_t*>(pp_base + pp_lay.x_exp_off);
        d_pp_dy_exp   = reinterpret_cast<int16_t*>(pp_base + pp_lay.dy_exp_off);
        d_pp_x_ext    = reinterpret_cast<uint32_t*>(pp_base + pp_lay.x_ext_off);
        d_pp_dy_ext   = reinterpret_cast<uint32_t*>(pp_base + pp_lay.dy_ext_off);
        d_pp_any_ext  = reinterpret_cast<uint32_t*>(pp_base + pp_lay.any_ext_off);
        d_pp_col_amax = reinterpret_cast<uint32_t*>(pp_base + pp_lay.col_amax_off);
        d_pp_col_imin = reinterpret_cast<uint32_t*>(pp_base + pp_lay.col_inv_min_off);
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_pp_any_ext, 0, 2u * sizeof(uint32_t), stream));
        SCAR_CUDA_CHECK(launch_prepack_t(d_x, d_pp_x_hi, d_pp_x_lo, d_pp_x_exp, d_pp_x_ext, d_pp_any_ext + 0, I, 0, I));
    }

    for (int r0 = 0; r0 < O; ) {
        int rem_o = O - r0;
        int c_rows = (rem_o < tile_rows) ? rem_o : tile_rows;
        int n_ns_tiles = (c_rows + 31) / 32;

        int gx_g = I >> 6;
        int gy_g = (c_rows + (int)(SCAR_DEKKER_TILE_64 - 1u)) / (int)SCAR_DEKKER_TILE_64;
        int split_k_ext = scar_uvv_compute_split_k(N, gx_g * gy_g);
        if (eff_uvv_1slice) {
            int gx_1s = (I + 127) >> 7;
            int gy_1s = (c_rows + 127) >> 7;
            int split_k_1s = scar_uvv_compute_split_k(N, gx_1s * gy_1s);
            if (split_k_1s > 1 || split_k_ext > 1) {
                SCAR_CUDA_CHECK(cudaMemsetAsync(d_tile_grad_eff, 0, (size_t)c_rows * (size_t)I * sizeof(float), stream));
            }
            dim3 grid_1s((unsigned)gx_1s, (unsigned)gy_1s, (unsigned)split_k_1s);
            dim3 grid_ext((unsigned)gx_g, (unsigned)gy_g, (unsigned)split_k_ext);
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_pp_any_ext + 1, 0, sizeof(uint32_t), stream));
            SCAR_CUDA_CHECK(launch_prepack_t(d_dy, d_pp_dy_hi, d_pp_dy_lo, d_pp_dy_exp, d_pp_dy_ext, d_pp_any_ext + 1, O, r0, c_rows));
            scar_uvv_tile_grad_prepack_1slice_kernel<<<grid_1s, 256, 0, stream>>>(
                d_pp_x_hi, d_pp_x_exp, d_pp_x_ext,
                d_pp_dy_hi, d_pp_dy_exp, d_pp_dy_ext,
                d_tile_grad_eff, N, I, c_rows, pp_lay.n_pad32, d_active_rows, dy_already_scaled
            );
            scar_uvv_tile_grad_gemm_kernel<<<grid_ext, 256, 0, stream>>>(
                d_x, d_dy, d_tile_grad_eff, N, O, I, r0, c_rows, d_active_rows, dy_already_scaled,
                d_pp_any_ext, d_pp_dy_ext, d_pp_x_ext, 1
            );
        } else {
            if (split_k_ext > 1) {
                SCAR_CUDA_CHECK(cudaMemsetAsync(d_tile_grad_eff, 0, (size_t)c_rows * (size_t)I * sizeof(float), stream));
            }
            dim3 grid_g((unsigned)gx_g, (unsigned)gy_g, (unsigned)split_k_ext);
            if (use_uvv_prepack) {
                SCAR_CUDA_CHECK(cudaMemsetAsync(d_pp_any_ext + 1, 0, sizeof(uint32_t), stream));
                SCAR_CUDA_CHECK(launch_prepack_t(d_dy, d_pp_dy_hi, d_pp_dy_lo, d_pp_dy_exp, d_pp_dy_ext, d_pp_any_ext + 1, O, r0, c_rows));
                scar_uvv_tile_grad_prepack_kernel<<<grid_g, 256, 0, stream>>>(
                    d_pp_x_hi, d_pp_x_lo, d_pp_x_exp, d_pp_x_ext,
                    d_pp_dy_hi, d_pp_dy_lo, d_pp_dy_exp, d_pp_dy_ext,
                    d_tile_grad_eff, N, I, c_rows, pp_lay.n_pad32, d_active_rows, dy_already_scaled
                );
                scar_uvv_tile_grad_gemm_kernel<<<grid_g, 256, 0, stream>>>(
                    d_x, d_dy, d_tile_grad_eff, N, O, I, r0, c_rows, d_active_rows, dy_already_scaled,
                    d_pp_any_ext, d_pp_dy_ext, d_pp_x_ext, 0
                );
            } else {
                scar_uvv_tile_grad_gemm_kernel<<<grid_g, 256, 0, stream>>>(
                    d_x, d_dy, d_tile_grad_eff, N, O, I, r0, c_rows, d_active_rows, dy_already_scaled
                );
            }
        }

        if (use_ga) {
            dim3 g_ga((unsigned)c_rows, (unsigned)(I >> 6), 1u);
            scar_uvv_grad_accum_fp16_2e_kernel<<<g_ga, 64, 0, stream>>>(
                d_tile_grad_eff,
                grad_accum->d_grad_h16 + (size_t)r0 * (size_t)I,
                grad_accum->d_grad_exp + (size_t)r0 * (size_t)(I >> 6),
                d_active_rows,
                grad_accum->d_active_micros,
                N, I, c_rows,
                is_reset ? 1 : 0,
                is_commit ? 1 : 0,
                grad_accum->avg_denom
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
        }

        if (do_commit_weights) {
            /* M5.5: Fused reconstruct + g_tau + 2^E grad prescale -> Tensor Core Block-64 Preconditioner -> Tangent Mom */
            scar_uvv_reconstruct_tile_w_kernel<<<c_rows, 64, 0, stream>>>(
                d_codes_u8, d_shells_u16, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma,
                d_tile_w_eff, O, I, r_s, r_fast, r0, c_rows, 1,
                d_tile_grad_eff, accum->d_scalars + 0, d_commit_active, accum->d_row_scales
            );

            dim3 grid_pc((unsigned)(I >> 6), (unsigned)n_ns_tiles, 1u);
            scar_uvv_precond_block64_wmma_kernel<<<grid_pc, 128, 0, stream>>>(
                d_tile_grad_eff, accum->d_prec_mats, d_tile_look_eff, I, c_rows, d_commit_active
            );

            SCAR_CUDA_CHECK(cudaMemsetAsync(accum->d_scalars + 8, 0, (size_t)n_ns_tiles * sizeof(float), stream));
            scar_uvv_whiten_and_mom_kernel<<<c_rows, 128, 0, stream>>>(
                d_tile_w_eff, d_mom_q, d_mom_sc_f16, d_row_act_ema_f16,
                d_tile_look_eff, accum->d_scalars + 8,
                vernier_bits, O, I, r0, c_rows, d_commit_active
            );

            /* Batched Multi-Tile 5-Step Quintic Newton-Schulz on Dekker-WMMA Tensor Cores (Split-K when n_tiles < 64) */
            float* d_ns_dir = d_tile_look_eff;
            float* d_w_new  = d_tile_grad_eff;
            if (c_rows >= 2) {
                scar_ns_tile_fro_norm_kernel<<<c_rows, 128, 0, stream>>>(
                    d_tile_look_eff, accum->d_scalars + 8, c_rows, I
                );
                SCAR_CUDA_CHECK(scar_cuda_launch_ns_tile32_steps(
                    d_tile_look_eff, d_tile_grad_eff, d_ns_bmat_eff, c_rows, I, SCAR_MUON_NS_DEFAULT_STEPS, stream, &d_ns_dir
                ));
                /* After 5 (odd) steps, orthogonalized update is in d_tile_grad_eff; use d_tile_look_eff for d_w_new! */
                d_w_new = (d_ns_dir == d_tile_grad_eff) ? d_tile_look_eff : d_tile_grad_eff;
            }

            /* Wave 7A-4: Zero-copy out-of-place retract (eliminates D2D cudaMemcpyAsync!) + 256T 8-warp commit! */
            if (vernier_bits == 0u) {
                float lr_l8_vel = scar_l8_vel_lr_f32(lr);
                scar_l8_velocity_retract_kernel<<<c_rows, 64, 0, stream>>>(
                    d_w_new, d_ns_dir, null_mats_ptr, d_mom_q, d_mom_sc_f16,
                    O, I, r0, c_rows, lr_l8_vel, d_commit_active, d_tile_w_eff, d_step_ctrl, ctrl_lr_scale
                );
            } else {
                scar_muon_geodesic_retract_kernel<<<c_rows, 128, 0, stream>>>(
                    d_w_new, d_ns_dir, null_mats_ptr, c_rows, I, lr, d_commit_active, 1, nullptr, d_tile_w_eff, d_step_ctrl, ctrl_lr_scale, 0
                );
            }

            float fast_blend = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? 0.25f : 0.0f;
            float* d_free_tile = (d_w_new == d_tile_look_eff) ? d_tile_grad_eff : d_tile_look_eff;
            scar_uvv_commit_vernier_crystal_kernel<<<c_rows, 256, 0, stream>>>(
                d_tile_w_eff, d_w_new,
                d_codes_u8, d_shells_u16, d_vor, d_bp_f16, d_ap_f16, d_signs_in,
                d_e8_flips_counter, vernier_bits, O, I, r_fast, r0, c_rows,
                step_count, fast_blend, d_commit_active,
                d_mom_q, d_mom_sc_f16, d_free_tile, lr, accum->d_row_scales, d_step_ctrl, ctrl_lr_scale
            );
        }
        r0 += c_rows;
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

        int sk_ga = scar_uvv_compute_split_k(N, (int)gx_ga_tern);
        if (sk_ga > 8) sk_ga = 8;

        /* Single-source ternary A/B kernel launch loops shared across use_ga (Zero-d_a_snap) & !use_ga */
        auto launch_tern_a_chunk = [&](const uint8_t* d_a_src, float* d_gam_dst, int r0_s, int r_chunk) -> int {
            scar_uvv_tern_proj_xa_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                d_x_rot_tern, d_a_src, d_xa_tern_buf, N, I, r0_s, r_chunk, d_active_rows
            );
            scar_uvv_tern_proj_dyb_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                d_dy, d_b_tern_2bit, d_dyb_tern_buf, N, O, r_s, r0_s, r_chunk, d_active_rows
            );
            uint64_t tot_gd = (uint64_t)(unsigned)N * (uint64_t)(unsigned)r_chunk;
            uint32_t gx_gd = (tot_gd > 65536ULL) ? SCAR_GPU_1D_BLOCK_256 : (uint32_t)scar_core_ceil_div_256_u64(tot_gd);
            if (gx_gd < 1u) gx_gd = 1u;
            scar_uvv_tern_gamma_dot_kernel<<<gx_gd, SCAR_GPU_1D_BLOCK_256, 0, stream>>>(
                d_xa_tern_buf, d_dyb_tern_buf, d_gam_dst,
                N, I, r_s, r_chunk, d_active_rows, dy_already_scaled
            );
            if (sk_ga > 1) {
                cudaError_t me = cudaMemsetAsync(d_tile_grad_eff, 0, (size_t)r_chunk * (size_t)I * sizeof(float), stream);
                if (me != cudaSuccess) return -((int)me);
            }
            dim3 grid_ga(gx_ga_tern, (unsigned)sk_ga, 1u);
            scar_uvv_tern_ga_wmma_kernel<<<grid_ga, 128, 0, stream>>>(
                d_dyb_tern_buf, d_x_rot_tern, d_tau_gamma, d_tile_grad_eff,
                N, I, r_s, r_chunk, d_active_rows, dy_already_scaled
            );
            cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) return -((int)ke);
            if (use_ga) {
                return cuda_grad_accum_add_f32(
                    grad_accum->d_ga_acc + (size_t)r0_s * (size_t)I,
                    d_tile_grad_eff, (size_t)r_chunk * (size_t)I, d_active_rows, stream
                );
            }
            scar_uvv_apply_rational_c1_ternary_rows_kernel<<<r_chunk, 64, 0, stream>>>(
                d_a_tern_2bit + (size_t)r0_s * i_q,
                d_tile_grad_eff, r_chunk, I, I, r0_s,
                step_count + 0xA17EULL, lr, SCAR_C1_TAU_E8_SCAR, d_active_rows,
                d_step_ctrl, ctrl_lr_scale, 0xA17EULL
            );
            ke = cudaGetLastError();
            return (ke != cudaSuccess) ? -((int)ke) : 0;
        };

        if (use_ga && is_reset) {
            te = cudaMemsetAsync(grad_accum->d_ga_acc, 0, (size_t)r_s * (size_t)I * sizeof(float), stream);
            if (te != cudaSuccess) return cleanup_tern(te);
            te = cudaMemsetAsync(grad_accum->d_gb_acc, 0, (size_t)O * (size_t)r_s * sizeof(float), stream);
            if (te != cudaSuccess) return cleanup_tern(te);
            te = cudaMemsetAsync(grad_accum->d_gam_acc, 0, sizeof(float), stream);
            if (te != cudaSuccess) return cleanup_tern(te);
        }

        const uint8_t* d_a_src_t1 = d_a_tern_2bit;
        const uint8_t* d_a_for_b  = nullptr;
        if (!use_ga && r_s > max_r_chunk) {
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
            d_a_src_t1 = d_a_snap;
            d_a_for_b  = d_a_snap;
        } else if (use_ga && r_s > max_r_chunk) {
            d_a_for_b = d_a_tern_2bit;
        }

        float* d_gam_dst = use_ga ? grad_accum->d_gam_acc : (accum->d_scalars + 1);
        for (int r0_s = 0; r0_s < r_s; ) {
            int rem_r = r_s - r0_s;
            int r_chunk = (rem_r < max_r_chunk) ? rem_r : max_r_chunk;
            int a_rc = launch_tern_a_chunk(d_a_src_t1, d_gam_dst, r0_s, r_chunk);
            if (a_rc != 0) {
                int crc = cleanup_tern(cudaSuccess);
                return (crc != 0) ? crc : a_rc;
            }
            r0_s += r_chunk;
        }

        for (int o0 = 0; o0 < O; ) {
            int rem_o = O - o0;
            int o_cnt = (rem_o < b_tile_rows) ? rem_o : b_tile_rows;
            unsigned gx_gb = (unsigned)(((uint64_t)(unsigned)o_cnt + 31ULL) / 32ULL);
            int sk_gb = scar_uvv_compute_split_k(N, (int)gx_gb);
            if (sk_gb > 8) sk_gb = 8;
            if (sk_gb > 1) {
                te = cudaMemsetAsync(gb_buf, 0, (size_t)o_cnt * (size_t)r_s * sizeof(float), stream);
                if (te != cudaSuccess) return cleanup_tern(te);
            }
            dim3 grid_gb(gx_gb, (unsigned)sk_gb, 1u);
            for (int r0_s = 0; r0_s < r_s; ) {
                int rem_r = r_s - r0_s;
                int r_chunk = (rem_r < max_r_chunk) ? rem_r : max_r_chunk;
                if (d_a_for_b != nullptr) {
                    scar_uvv_tern_proj_xa_wmma_kernel<<<grid_m_tern, 128, 0, stream>>>(
                        d_x_rot_tern, d_a_for_b, d_xa_tern_buf, N, I, r0_s, r_chunk, d_active_rows
                    );
                }
                scar_uvv_tern_gb_wmma_kernel<<<grid_gb, 128, 0, stream>>>(
                    d_dy, d_xa_tern_buf, d_tau_gamma, gb_buf,
                    N, O, I, r_s, r0_s, r_chunk, o0, o_cnt, d_active_rows, dy_already_scaled
                );
                r0_s += r_chunk;
            }
            if (use_ga) {
                te = cudaGetLastError();
                if (te != cudaSuccess) return cleanup_tern(te);
                int b_rc = cuda_grad_accum_add_f32(
                    grad_accum->d_gb_acc + (size_t)o0 * (size_t)r_s,
                    gb_buf, (size_t)o_cnt * (size_t)r_s, d_active_rows, stream
                );
                if (b_rc != 0) {
                    int crc = cleanup_tern(cudaSuccess);
                    return (crc != 0) ? crc : b_rc;
                }
            } else {
                scar_uvv_apply_rational_c1_ternary_rows_kernel<<<o_cnt, 64, 0, stream>>>(
                    d_b_tern_2bit + (size_t)o0 * r_q,
                    gb_buf, o_cnt, r_s, r_s, o0,
                    step_count + 0xB28FULL, lr, SCAR_C1_TAU_E8_SCAR, d_active_rows,
                    d_step_ctrl, ctrl_lr_scale, 0xB28FULL
                );
            }
            o0 += o_cnt;
        }

        if (use_ga && do_commit_weights) {
            const bool use_explicit_denom = (grad_accum->avg_denom > 0.0f && scar_isfinite_f32(grad_accum->avg_denom));
            const double inv_denom = use_explicit_denom ? (1.0 / (double)grad_accum->avg_denom) : 0.0;
            const uint32_t* d_dyn_denom = use_explicit_denom ? nullptr : grad_accum->d_active_micros;
            if (cuda_grad_accum_scale_f32(grad_accum->d_ga_acc, (size_t)r_s * (size_t)I, inv_denom, d_commit_active, stream, d_dyn_denom) != 0 ||
                cuda_grad_accum_scale_f32(grad_accum->d_gb_acc, (size_t)O * (size_t)r_s, inv_denom, d_commit_active, stream, d_dyn_denom) != 0 ||
                cuda_grad_accum_scale_f32(grad_accum->d_gam_acc, 1u, inv_denom, d_commit_active, stream, d_dyn_denom) != 0) {
                int crc = cleanup_tern(cudaSuccess);
                return (crc != 0) ? crc : -2;
            }
            te = cudaMemcpyAsync(accum->d_scalars + 1, grad_accum->d_gam_acc, sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (te != cudaSuccess) return cleanup_tern(te);
            scar_uvv_apply_rational_c1_ternary_rows_kernel<<<r_s, 64, 0, stream>>>(
                d_a_tern_2bit, grad_accum->d_ga_acc, r_s, I, I, 0,
                step_count + 0xA17EULL, lr, SCAR_C1_TAU_E8_SCAR, d_commit_active,
                d_step_ctrl, ctrl_lr_scale, 0xA17EULL
            );
            scar_uvv_apply_rational_c1_ternary_rows_kernel<<<O, 64, 0, stream>>>(
                d_b_tern_2bit, grad_accum->d_gb_acc, O, r_s, r_s, 0,
                step_count + 0xB28FULL, lr, SCAR_C1_TAU_E8_SCAR, d_commit_active,
                d_step_ctrl, ctrl_lr_scale, 0xB28FULL
            );
        }
        te = cudaGetLastError();
        int crc = cleanup_tern(te);
        if (crc != 0) return crc;
    }

    if (do_commit_weights && d_tau_gamma != nullptr) {
        scar_uvv_update_tau_gamma_saddle_kernel<<<1, 1, 0, stream>>>(
            d_tau_gamma, accum->d_scalars + 0, has_gam_grad ? (accum->d_scalars + 1) : nullptr,
            lr, has_gam_grad, d_commit_active, d_step_ctrl, ctrl_lr_scale
        );
    }

    if (do_commit_weights && do_heal_atls && vernier_bits != 0u) {
        rc = scar_run_atls_pass_internal(
            accum, d_codes_u8, d_shells_u16, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
            d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma, d_e8_flips_counter,
            O, I, r_s, r_fast, 1, 0, stream, d_ext_work, ext_work_floats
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
    const uint16_t* __restrict__ d_shells_u16,  /* [O, I/64] or NULL */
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

    float sqrt_i = sqrtf((float)I);
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    const __half* bp_row = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? (d_bp_f16 + (size_t)go * (size_t)r_fast) : nullptr;
    double row_sq = 0.0;
    double row_act = 0.0;

    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        float mu_old = (old_c != 0u) ? scar_dev_e8_ms_shell_mul(d_shells_u16, (size_t)go, col, I) : 0.0f;
        float old_vor = scar_dev_decode_vernier_elem(d_src_vor, src_vernier_bits, (size_t)go, col, I);
        double f_add = 0.0;
        if (bp_row) {
            for (int rf = 0; rf < r_fast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_row[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
        }
        double w_val = (double)mu_old * (double)c_lut_e8[old_c][col & 7] + (double)old_vor + f_add * (double)sqrt_i;
        double sq_elem = w_val * w_val;
        double blk8_sq = sq_elem;
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 1);
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 2);
        blk8_sq += __shfl_xor_sync(SCAR_FULL_WARP_MASK, blk8_sq, 4);
        if (blk8_sq > SCAR_E8_RADIAL_BLK8_ACT_EPS) {
            row_sq += sq_elem;
            row_act += 1.0;
        }
    }

    double sq_tot  = scar_dev_coop64_reduce_sum_f64(row_sq, warp, lane);
    double act_tot = scar_dev_coop64_reduce_sum_f64(row_act, warp, lane);
    if (tid == 0) {
        double tot_elems = (double)O * (double)I;
        float part_sq = scar_dev_clamp_f64_to_f32(sq_tot / tot_elems);
        float part_act = scar_dev_clamp_f64_to_f32(act_tot / tot_elems);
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
    if (d_tau_gamma != nullptr && rms_act > SCAR_E8_RADIAL_RMS_CEIL) {
        float tau = scar_dev_sanitize(d_tau_gamma[0]);
        if (fabsf(tau) > 1e-6f) {
            double a_d = SCAR_E8_MS_RADIAL_RMS_TARGET / rms_act; /* strictly < 1.0, preserves Shell-2/3 range */
            double min_a = fmax(0.25, fabs((double)tau) / (double)SCAR_TAU_SHELL_ABS_MAX);
            if (min_a < 1.0) {
                if (a_d < min_a) a_d = min_a;
                if (a_d > 1.0)   a_d = 1.0;
                float tau_new = scar_dev_clamp_finite((float)((double)tau / a_d), -SCAR_TAU_SHELL_ABS_MAX, SCAR_TAU_SHELL_ABS_MAX);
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
    uint16_t* __restrict__ d_shells_u16,        /* [O, I/64] or NULL */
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
    __shared__ uint8_t s_new_sh[8];
    __shared__ int8_t s_qnew[64];
    const bool has_shells = (d_shells_u16 != nullptr);

    float alpha = d_alpha_ptr ? scar_dev_sanitize(d_alpha_ptr[0]) : 1.0f;
    if (!(alpha > 0.0f)) alpha = 1.0f;
    float sqrt_i = sqrtf((float)I);
    float v_del = SCAR_VORONOI_DELTA_8BIT;
    int q_lo = SCAR_UVV_Q8_LO, q_hi = SCAR_UVV_Q8_HI_FULL;
    /* Preserve full int8 [+127] envelope for fast-scar fold (Gate 10.9k contract) */
    scar_uvv_vernier_bounds(dst_vernier_bits, 0, &v_del, &q_lo, &q_hi);
    int n_blk64 = I >> 6;
    int i_bytes = I >> 3;
    const __half* bp_row = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? (d_bp_f16 + (size_t)go * (size_t)r_fast) : nullptr;
    uint32_t row_flips = 0u;
    bool identity_pass = (bp_row == nullptr && d_src_vor == d_dst_vor &&
                          src_vernier_bits == dst_vernier_bits && fabsf(alpha - 1.0f) <= 1e-6f);
    bool use_joint_4bit = (dst_vernier_bits == 4u && !identity_pass);

    #pragma unroll 1
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        int col = (b64 << 6) + tid;
        uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
        uint16_t old_sh16 = has_shells ? d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] : 0u;
        uint8_t old_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)(tid >> 3)) : 0u;
        float mu_old = (old_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)old_sh) : 1.0f) : 0.0f;
        float old_vor = scar_dev_decode_vernier_elem(d_src_vor, src_vernier_bits, (size_t)go, col, I);
        double f_add = 0.0;
        if (bp_row) {
            for (int rf = 0; rf < r_fast; ++rf) {
                f_add += (double)scar_dev_sanitize(__half2float(bp_row[rf])) *
                         (double)scar_dev_sanitize(__half2float(d_ap_f16[(size_t)rf * (size_t)I + (size_t)col]));
            }
        }
        float w_target = scar_dev_clamp_f64_to_f32((double)alpha * ((double)mu_old * (double)c_lut_e8[old_c][col & 7] + (double)old_vor + f_add * (double)sqrt_i));
        s_wrot[tid] = w_target;
        __syncthreads();

        if (tid < 8) {
            int g_byte = (b64 << 3) + tid;
            uint8_t prev_code = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
            uint8_t prev_sh   = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)tid) : 0u;
            uint8_t best_code = prev_code;
            uint8_t best_sh   = prev_sh;
            if (!identity_pass) {
                if (use_joint_4bit) {
                    if (has_shells) {
                        best_code = scar_dev_uvv_joint_e8_ms_vernier4_min_mse(&s_wrot[tid << 3], prev_code, prev_sh, c_lut_e8, &best_sh);
                    } else {
                        best_code = scar_dev_uvv_joint_e8_vernier4_min_mse(&s_wrot[tid << 3], prev_code, c_lut_e8);
                        best_sh = 0u;
                    }
                } else {
                    best_code = scar_dev_encode_e8_ms_smem_octad(s_wrot, tid, has_shells, prev_code, &best_sh);
                }
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_code;
                if (best_code != prev_code || (has_shells && best_code != 0u && best_sh != prev_sh)) row_flips += 1u;
            }
            s_new_c[tid]  = best_code;
            s_new_sh[tid] = best_sh;
        }
        __syncthreads();
        if (tid == 0 && has_shells && !identity_pass) {
            uint8_t sh8_loc[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[k];
            d_shells_u16[(size_t)go * (size_t)n_blk64 + (size_t)b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
        }

        uint8_t new_c  = s_new_c[tid >> 3];
        uint8_t new_sh = s_new_sh[tid >> 3];
        if (!identity_pass && d_dst_vor && (dst_vernier_bits == 4u || dst_vernier_bits == 8u)) {
            float mu_new = (new_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)new_sh) : 1.0f) : 0.0f;
            float rem = w_target - mu_new * c_lut_e8[new_c][col & 7];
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

    scar_dev_warp0_accum_flips(row_flips, tid, d_flips_counter);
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
    uint32_t src_vernier_bits,
    uint16_t* d_shells_u16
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
            d_codes_u8, d_shells_u16, eff_src_vor, eff_src_bits, d_bp_f16, d_ap_f16,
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
        d_codes_u8, d_shells_u16, eff_src_vor, eff_src_bits, d_vor, vernier_bits, d_bp_f16, d_ap_f16,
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
    cudaStream_t stream,
    uint16_t* d_shells_u16
) {
    (void)d_row_act_ema_f16;
    if (!accum || O <= 0 || I <= 0) return 0;
    if ((I & 63) != 0 || (uint32_t)I > accum->max_in_features) return -2;
    int rc = scar_cuda_ensure_e8_lut_initialized_on_stream(stream);
    if (rc != 0) return rc;

    int eff_rs = (r_s > 0 && d_a_tern_2bit && d_b_tern_2bit) ? r_s : 0;
    int eff_rf = (r_fast > 0 && d_bp_f16 && d_ap_f16) ? r_fast : 0;

    /* Absorb unclipped (d_vor + bp_f16 @ ap_f16) directly into (A_tern, B_tern, gamma_scar) + Gosset E8-MultiShell
     * over 2 true-W_tot ATLS passes without premature 8-bit clipping or tau_base distortion! */
    if (eff_rs > 0 && atls_iters > 0) {
        int n_it = (atls_iters < 4) ? 4 : atls_iters;
        rc = scar_run_atls_pass_internal(
            accum, d_codes_u8, d_shells_u16, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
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
                d_codes_u8, d_shells_u16, d_vor, vernier_bits, d_a_tern_2bit, d_b_tern_2bit,
                d_bp_f16, d_ap_f16, d_signs_in, d_tau_gamma,
                accum->d_tile_w, O, I, eff_rs, eff_rf, r0, c_rows, 0
            );
            scar_atls_recenter_vernier_or_crystal_kernel<<<c_rows, 64, 0, stream>>>(
                accum->d_tile_w, d_codes_u8, d_shells_u16, d_vor, d_a_tern_2bit, d_b_tern_2bit,
                d_signs_in, d_tau_gamma, d_e8_flips_counter,
                vernier_bits, O, I, eff_rs, r0, c_rows, 1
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
    int old_rfast = 0,
    uint16_t* __restrict__ d_shells_u16 = nullptr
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
    __shared__ uint8_t s_new_sh[8];
    __shared__ int8_t s_vor64[64];
    __shared__ int8_t s_mom64[64];
    const bool has_shells = (d_shells_u16 != nullptr);

    float new_del = SCAR_VORONOI_DELTA_8BIT;
    int v_lo = SCAR_UVV_Q8_LO, v_hi = SCAR_UVV_Q8_HI_HOMOTHETIC;
    scar_uvv_vernier_bounds(new_bits, (d_codes_u8 == nullptr) ? 1 : 0, &new_del, &v_lo, &v_hi);
    float m_q_div = 0.0f;
    int m_lo = 0, m_hi = 0;
    scar_uvv_mom_bounds(new_bits, &m_q_div, &m_lo, &m_hi);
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
            /* Snap old_vor into Gosset E8-MultiShell crystal if d_codes_u8 != nullptr; otherwise pure-phase carry into L8 momentum! */
            if ((old_bits != 0u || bp_row != nullptr) && d_codes_u8 != nullptr) {
                uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
                uint16_t old_sh16 = has_shells ? d_shells_u16[(size_t)go * (size_t)n_blk + (size_t)b] : 0u;
                uint8_t old_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)(tid >> 3)) : 0u;
                float mu_old = (old_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)old_sh) : 1.0f) : 0.0f;
                float w_target = mu_old * c_lut_e8[old_c][col & 7] + r_rot;
                s_wrot[tid] = w_target;
                __syncthreads();
                if (tid < 8) {
                    int g_byte = (b << 3) + tid;
                    uint8_t prev_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                    uint8_t prev_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)tid) : 0u;
                    uint8_t best_sh = 0u;
                    uint8_t best_c = scar_dev_encode_e8_ms_smem_octad(s_wrot, tid, has_shells, prev_c, &best_sh);
                    s_new_c[tid]  = best_c;
                    s_new_sh[tid] = best_sh;
                    d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
                    if (best_c != prev_c || (has_shells && best_c != 0u && best_sh != prev_sh)) row_flips += 1u;
                }
                __syncthreads();
                if (tid == 0 && has_shells) {
                    uint8_t sh8_loc[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[k];
                    d_shells_u16[(size_t)go * (size_t)n_blk + (size_t)b] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
                }
                uint8_t nc = s_new_c[tid >> 3];
                uint8_t nsh = s_new_sh[tid >> 3];
                float mu_new = (nc != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)nsh) : 1.0f) : 0.0f;
                float sgn = d_signs_in ? d_signs_in[col] : scar_rademacher_sign(0ULL, col & 63);
                rem_std = scar_dev_fwht64_2stage_smem((w_target - mu_new * c_lut_e8[nc][col & 7]) * inv_sqrt_i, sgn, tid, smem64, 1);
            } else if (old_bits != 0u || bp_row != nullptr) {
                float sgn = d_signs_in ? d_signs_in[col] : scar_rademacher_sign(0ULL, col & 63);
                rem_std = scar_dev_fwht64_2stage_smem(r_rot * inv_sqrt_i, sgn, tid, smem64, 1);
            }
            s_vor64[tid] = 0;
        } else if (old_bits > new_bits && new_bits == 4u && d_codes_u8 != nullptr) {
            /* Exact Joint (Gosset E8-MultiShell + 4-bit Vernier) Minkowskian Lattice Min-MSE Projection!
             * Evaluates (prev_c, prev_sh) first so 4->8->4 roundtrips stay 0-ULP bit-exact with 0 flips! */
            uint8_t old_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)(col >> 3)];
            uint16_t old_sh16 = has_shells ? d_shells_u16[(size_t)go * (size_t)n_blk + (size_t)b] : 0u;
            uint8_t old_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)(tid >> 3)) : 0u;
            float mu_old = (old_c != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)old_sh) : 1.0f) : 0.0f;
            float w_target = mu_old * c_lut_e8[old_c][col & 7] + r_rot;
            s_wrot[tid] = w_target;
            __syncthreads();
            if (tid < 8) {
                int g_byte = (b << 3) + tid;
                uint8_t prev_c = d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte];
                uint8_t prev_sh = has_shells ? (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)old_sh16, (uint32_t)tid) : 0u;
                uint8_t best_sh = 0u;
                uint8_t best_c = has_shells
                    ? scar_dev_uvv_joint_e8_ms_vernier4_min_mse(&s_wrot[tid << 3], prev_c, prev_sh, c_lut_e8, &best_sh)
                    : scar_dev_uvv_joint_e8_vernier4_min_mse(&s_wrot[tid << 3], prev_c, c_lut_e8);
                s_new_c[tid]  = best_c;
                s_new_sh[tid] = best_sh;
                d_codes_u8[(size_t)go * (size_t)i_bytes + (size_t)g_byte] = best_c;
                if (best_c != prev_c || (has_shells && best_c != 0u && best_sh != prev_sh)) row_flips += 1u;
            }
            __syncthreads();
            if (tid == 0 && has_shells) {
                uint8_t sh8_loc[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) sh8_loc[k] = s_new_sh[k];
                d_shells_u16[(size_t)go * (size_t)n_blk + (size_t)b] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_loc);
            }
            uint8_t nc = s_new_c[tid >> 3];
            uint8_t nsh = s_new_sh[tid >> 3];
            float mu_new = (nc != 0u) ? (has_shells ? scar_core_e8_ms_shell_mul_f32((uint32_t)nsh) : 1.0f) : 0.0f;
            int q_v = scar_dev_quant_clamped_rn((w_target - mu_new * c_lut_e8[nc][col & 7]) / new_del, v_lo, v_hi);
            s_vor64[tid] = (int8_t)q_v;
        } else {
            /* Euclidean minimum-MSE lattice projection (0-ULP on 0->4/8 and 4->8) */
            int q_v = scar_dev_quant_clamped_rn(r_rot / new_del, v_lo, v_hi);
            s_vor64[tid] = (int8_t)q_v;
        }

        /* 2. Convert Momentum Block-64 */
        float m_val = scar_dev_unpack_mom_elem(d_old_mom_q, d_old_mom_sc, old_bits, (size_t)go, b, n_blk, col, I);
        if ((old_bits != 0u || bp_row != nullptr) && new_bits == 0u) {
            float carry_m = (old_bits == 0u) ? m_val : (-0.10f * m_val);
            m_val = scar_dev_clamp_finite(rem_std + carry_m, -2.0f, 2.0f);
        } else if (old_bits == 0u && new_bits != 0u) {
            m_val = -m_val;
        }

        float bmax = scar_dev_coop64_reduce_amax_f32(fabsf(m_val), warp, lane);
        float sc_n = (bmax > SCAR_UNIT_NORM_EPS_F32) ? fminf(bmax / m_q_div, SCAR_FP16_MAX_F32) : 0.0f;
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

    scar_dev_warp0_accum_flips(row_flips, tid, d_flips_counter);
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
    int old_rfast,
    uint16_t* d_shells_u16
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
        d_old_bp_f16, d_old_ap_f16, old_rfast, d_shells_u16
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

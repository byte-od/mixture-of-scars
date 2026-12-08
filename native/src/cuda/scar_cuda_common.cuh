/*
 * native/src/cuda/scar_cuda_common.cuh
 *
 * Sovereign C++20 / CUDA Primitives, IEEE-754 2^E Device Intrinsics,
 * Warp-Shuffle + 2-Stage SMEM FWHT-64 Rademacher, and Internal Cross-TU
 * Kernel Declarations for libscar_titan_cuda.
 *
 * Strictly Zero-PyTorch, Zero-Python, Zero-Autograd, Zero-Gaussian, Zero-Sync.
 */

#ifndef SCAR_CUDA_COMMON_CUH
#define SCAR_CUDA_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <mma.h>
#endif
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "scar_api.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

static inline int scar_cuda_verbose_err_enabled(void) {
    static int s_cached = -1;
    int v = __atomic_load_n(&s_cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char* env = getenv("SCAR_CUDA_VERBOSE_ERR");
    v = (env != nullptr && env[0] != '\0' && env[0] != '0') ? 1 : 0;
    __atomic_store_n(&s_cached, v, __ATOMIC_RELAXED);
    return v;
}

#define SCAR_CUDA_CHECK(expr)                                                  \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            if (scar_cuda_verbose_err_enabled()) {                             \
                fprintf(stderr, "[SCAR_CUDA_ERR] %s:%d: %s (%d): %s\n",        \
                        __FILE__, __LINE__,                                    \
                        cudaGetErrorName(_err), (int)_err,                     \
                        cudaGetErrorString(_err));                             \
                fflush(stderr);                                                \
            }                                                                  \
            return -((int)_err);                                               \
        }                                                                      \
    } while (0)

static inline cudaError_t scar_cuda_malloc_async(void** ptr, size_t bytes, cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
    return cudaMallocAsync(ptr, bytes, stream);
#else
    (void)stream;
    return cudaMalloc(ptr, bytes);
#endif
}

static inline cudaError_t scar_cuda_free_async(void* ptr, cudaStream_t stream) {
    if (!ptr) return cudaSuccess;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11020)
    return cudaFreeAsync(ptr, stream);
#else
    (void)stream;
    return cudaFree(ptr);
#endif
}

#define SCAR_FULL_WARP_MASK 0xffffffffu

/* Canonical UVV Sub-Voronoi Vernier Radii & Nested 16:1 Dyadic Step Sizes (0.0-ULP 4->8 Upshift!)
 * Exact IEEE-754 binary powers of two: delta_4bit = 2^{-4} = 0.0625f spans [-0.50, +0.4375]
 * inside the Gosset E8 Voronoi cell with 39% lower quantization MSE than 0.08f and 0-ULP 4<->8 nesting! */
#define SCAR_VORONOI_DELTA_4BIT 0.0625f
#define SCAR_VORONOI_DELTA_8BIT (SCAR_VORONOI_DELTA_4BIT / 16.0f)

/* Strict < 4.5 MiB Streaming Tile Cap (64 rows * max I <= 4096 -> 1.0 MiB/buf) */
#define SCAR_STREAM_TILE_ROWS 64
#define SCAR_MAX_STREAM_WORKSPACE_BYTES (4ULL * 1024ULL * 1024ULL + 512ULL * 1024ULL)

/* ============================================================================
 * 1. Device-Side Bit-Exact IEEE-754 2^E & Warp Reductions
 * ============================================================================ */

SCAR_DEV uint32_t scar_dev_abs_bits_finite(float x) {
    return scar_f32_to_bits(scar_core_sanitize_f32(x)) & 0x7FFFFFFFu;
}

SCAR_DEV float scar_dev_sanitize(float x) {
    return scar_core_sanitize_f32(x);
}

SCAR_DEV float scar_dev_clamp_finite(float x, float lo, float hi) {
    float s = scar_core_sanitize_f32(x);
    return fminf(fmaxf(s, lo), hi);
}

SCAR_DEV float scar_dev_clamp_f64_to_f32(double v) {
    return scar_clamp_f64_to_f32(v);
}

SCAR_DEV float scar_dev_scale_2step(float x, int total_exp) {
    float s = scar_dev_sanitize(x);
    if (s == 0.0f) return 0.0f;
    int ec = (total_exp > 300) ? 300 : ((total_exp < -300) ? -300 : total_exp);
    return scar_dev_clamp_f64_to_f32((double)s * scar_pow2_exact_f64(ec));
}

SCAR_DEV float scar_warp_reduce_sum(float val) {
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
    }
    return val;
}

SCAR_DEV double scar_warp_reduce_sum_f64(double val) {
    for (int mask = 16; mask >= 1; mask >>= 1) {
        int hi = __double2hiint(val);
        int lo = __double2loint(val);
        hi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, hi, mask);
        lo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, lo, mask);
        val += __hiloint2double(hi, lo);
    }
    return val;
}

SCAR_DEV float scar_warp_reduce_max(float val) {
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        val = fmaxf(val, other);
    }
    return val;
}

SCAR_DEV double scar_warp_reduce_max_f64(double val) {
    for (int mask = 16; mask >= 1; mask >>= 1) {
        int hi = __double2hiint(val);
        int lo = __double2loint(val);
        hi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, hi, mask);
        lo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, lo, mask);
        double other = __hiloint2double(hi, lo);
        if (other > val) val = other;
    }
    return val;
}

SCAR_DEV uint32_t scar_warp_reduce_u32_max(uint32_t val) {
    for (int mask = 16; mask >= 1; mask >>= 1) {
        uint32_t other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        if (other > val) val = other;
    }
    return val;
}

/* Sign-safe IEEE-754 atomicMax for arbitrary finite positive/negative float32 */
SCAR_DEV void scar_dev_atomic_max_f32(float* addr, float val) {
    float s_val = scar_dev_sanitize(val);
    uint32_t* addr_u = (uint32_t*)addr;
    uint32_t old_u = *addr_u;
    while (__uint_as_float(old_u) < s_val) {
        uint32_t assumed = old_u;
        old_u = atomicCAS(addr_u, assumed, __float_as_uint(s_val));
        if (old_u == assumed) break;
    }
}

/* ============================================================================
 * 1B. 2-Slice FP16 Dekker-WMMA + Per-Tile 2^E Tensor Core Engine (128 threads = 4 warps)
 *     Computes C[32, 32] += A[32, 64] @ B[32, 64]^T in full 24-bit FP32 / FP64-accum
 *     precision across [1e-42, +-FLT_MAX] with 22.69 KiB SMEM (< 48 KiB, 16B-aligned).
 * ============================================================================ */

/* 100% trivially-constructible POD union (avoids ISO C++ deleted union ctor when __half has user ctor) */
union alignas(16) ScarDekkerSlice32x64 {
    struct {
        uint16_t hi[32][72];
        uint16_t lo[32][72];
    } h;
    float f_stage[32][65];
};

struct alignas(16) ScarDekkerWmmaSmem32x32K64 {
    ScarDekkerSlice32x64 a;
    ScarDekkerSlice32x64 b;
    float                 c_tmp[32][36];
    int16_t               exp_a[32];
    int16_t               exp_b[32];
    uint8_t               zero_a[32];
    uint8_t               zero_b[32];
};

/* Reads 16 staged floats per thread from u_slot.f_stage[r][0..63] into registers BEFORE
 * __syncthreads(), then writes 2^E-equilibrated 2-slice FP16 into u_slot.h.{hi,lo}[r][0..63]. */
SCAR_DEV void scar_dev_dekker_load_reg16(
    const ScarDekkerSlice32x64& u_slot,
    float vals16[16],
    int tid
) {
    int r = tid >> 2;
    int sub = tid & 3;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        vals16[j] = scar_dev_sanitize(u_slot.f_stage[r][j * 4 + sub]);
    }
}

SCAR_DEV void scar_dev_dekker_pack_reg16(
    ScarDekkerSlice32x64& u_slot,
    const float vals16[16],
    int16_t s_exp[32],
    uint8_t s_zero[32],
    int tid
) {
    int r = tid >> 2;
    int sub = tid & 3;
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float av = fabsf(vals16[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_r = 0, is_z = (amax == 0.0f) ? 1 : 0;
    if (!is_z) {
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_r, &is_z);
    }
    if (sub == 0) {
        s_exp[r]  = (int16_t)(is_z ? 0 : e_r);
        s_zero[r] = (uint8_t)is_z;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float vs = is_z ? 0.0f : ((vals16[j] * s1) * s2);
        __half hi = __float2half_rn(vs);
        float rem = vs - __half2float(hi);
        __half lo = __float2half_rn(rem * 2048.0f);
        int col = j * 4 + sub;
        u_slot.h.hi[r][col] = __half_as_ushort(hi);
        u_slot.h.lo[r][col] = __half_as_ushort(lo);
    }
}

/* Executes 1 K-tile (BK=64) after caller writes sm.a.f_stage[32][64] & sm.b.f_stage[32][64]
 * (or sm.b.h.hi[32][64] when b_is_exact_half != 0, e.g. 0.0-ULP Gosset E8 + Vernier!).
 * All __syncthreads() barriers inside are 100% CTA-uniform across 128 threads. */
SCAR_DEV void scar_dev_dekker_wmma_step_32x32_k64(
    ScarDekkerWmmaSmem32x32K64& sm,
    double acc8[8],
    int tid,
    int b_is_exact_half
) {
    __syncthreads();
    float va[16], vb[16];
    scar_dev_dekker_load_reg16(sm.a, va, tid);
    if (!b_is_exact_half) {
        scar_dev_dekker_load_reg16(sm.b, vb, tid);
    }
    __syncthreads();
    scar_dev_dekker_pack_reg16(sm.a, va, sm.exp_a, sm.zero_a, tid);
    if (!b_is_exact_half) {
        scar_dev_dekker_pack_reg16(sm.b, vb, sm.exp_b, sm.zero_b, tid);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int warp = tid >> 5;
        int wm = (warp >> 1) * 16;
        int wn = (warp & 1) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_hh, c_lh, c_hl, c_ll;
        wmma::fill_fragment(c_hh, 0.0f);
        wmma::fill_fragment(c_lh, 0.0f);
        if (!b_is_exact_half) {
            wmma::fill_fragment(c_hl, 0.0f);
            wmma::fill_fragment(c_ll, 0.0f);
        }
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi;
            wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&sm.a.h.hi[wm][ks]), 72);
            wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&sm.a.h.lo[wm][ks]), 72);
            wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&sm.b.h.hi[wn][ks]), 72);
            wmma::mma_sync(c_hh, fa_hi, fb_hi, c_hh);
            wmma::mma_sync(c_lh, fa_lo, fb_hi, c_lh);
            if (!b_is_exact_half) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_lo;
                wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.b.h.lo[wn][ks]), 72);
                wmma::mma_sync(c_hl, fa_hi, fb_lo, c_hl);
                wmma::mma_sync(c_ll, fa_lo, fb_lo, c_ll);
            }
        }
        if (b_is_exact_half) {
            #pragma unroll
            for (int t = 0; t < c_hh.num_elements; ++t) {
                c_hh.x[t] = c_hh.x[t] + c_lh.x[t] * (1.0f / 2048.0f);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < c_hh.num_elements; ++t) {
                c_hh.x[t] = c_hh.x[t]
                          + (c_lh.x[t] + c_hl.x[t]) * (1.0f / 2048.0f)
                          + c_ll.x[t] * (1.0f / 4194304.0f);
            }
        }
        wmma::store_matrix_sync(&sm.c_tmp[wm][wn], c_hh, 36, wmma::mem_row_major);
    }
#else
    {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int rm = idx >> 5;
            int cn = idx & 31;
            float sum = 0.0f;
            for (int k = 0; k < 64; ++k) {
                float a_f = __half2float(__ushort_as_half(sm.a.h.hi[rm][k]))
                          + __half2float(__ushort_as_half(sm.a.h.lo[rm][k])) * (1.0f / 2048.0f);
                float b_f = b_is_exact_half
                                ? __half2float(__ushort_as_half(sm.b.h.hi[cn][k]))
                                : (__half2float(__ushort_as_half(sm.b.h.hi[cn][k]))
                                 + __half2float(__ushort_as_half(sm.b.h.lo[cn][k])) * (1.0f / 2048.0f));
                sum += a_f * b_f;
            }
            sm.c_tmp[rm][cn] = sum;
        }
    }
#endif
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        if (!sm.zero_a[rm] && (b_is_exact_half || !sm.zero_b[cn])) {
            int e_tot = (int)sm.exp_a[rm] + (b_is_exact_half ? 0 : (int)sm.exp_b[cn]);
            acc8[u] += (double)scar_dev_sanitize(sm.c_tmp[rm][cn]) * scar_pow2_exact_f64(e_tot);
        }
    }
    __syncthreads();
}

/* ============================================================================
 * 2. Deterministic Layer Rademacher Sign & Signed INT4/INT8 Block-64 Helpers
 * ============================================================================ */

SCAR_HD float scar_layer_rademacher_sign(uint32_t layer_id, int col_idx) {
    uint64_t seed = 0x5CA8F1E1D0000000ULL ^ ((uint64_t)layer_id * 0x9E3779B97F4A7C15ULL);
    return scar_rademacher_sign(seed, col_idx);
}

/* Device-safe Noble-8 Kronecker QMC irrational dither in (-0.5, +0.5) (single source in scar_math_2e.h) */
SCAR_DEV float scar_dev_noble8_kronecker_dither(uint64_t step, int row, int col) {
    return scar_noble8_kronecker_dither(step, row, col);
}

/* Biased signed 4-bit Vernier nibble in [-8 .. +7], 0x88 = (0, 0) */
SCAR_HD int8_t scar_unpack_s4_nibble(uint8_t byte_val, int odd_lane) {
    uint8_t nib = odd_lane ? ((byte_val >> 4) & 0x0Fu) : (byte_val & 0x0Fu);
    return (int8_t)((int)nib - 8);
}

SCAR_HD uint8_t scar_pack_s4_pair(int8_t q_even, int8_t q_odd) {
    int e = (int)q_even;
    int o = (int)q_odd;
    if (e < -8) e = -8;
    if (e > 7)  e = 7;
    if (o < -8) o = -8;
    if (o > 7)  o = 7;
    uint8_t u0 = (uint8_t)(e + 8) & 0x0Fu;
    uint8_t u1 = (uint8_t)(o + 8) & 0x0Fu;
    return (uint8_t)(u0 | (u1 << 4));
}

/*
 * 2-Stage FWHT-64 Rademacher on 64 threads (2 warps, tid64 = 0..63):
 *   Stage 1 (len = 1, 2, 4, 8, 16): intra-warp __shfl_xor_sync(0xffffffffu, val, lane_mask)
 *   Stage 2 (len = 32): shared-memory cross-warp butterfly + (1/8.0f) scale
 *   inverse == 0: (1/8.0f) * H_64 * (x * sign)
 *   inverse == 1: ((1/8.0f) * H_64 * x) * sign
 */
SCAR_DEV float scar_dev_fwht64_2stage_smem(
    float x_val,
    float rademacher_sign,
    int tid64,
    float smem64[64],
    int inverse
) {
    float val = scar_dev_sanitize(x_val);
    if (!inverse) {
        val = scar_dev_sanitize(val * scar_dev_sanitize(rademacher_sign));
    }
    int lane = tid64 & 31;
    unsigned hi_mask = __ballot_sync(SCAR_FULL_WARP_MASK, fabsf(val) > 5.31691198e36f);
    if (lane == 0) smem64[tid64 >> 5] = (hi_mask != 0u) ? 1.0f : 0.0f;
    __syncthreads();
    bool prescale = (smem64[0] != 0.0f) || (smem64[1] != 0.0f);
    __syncthreads();
    if (prescale) {
        val *= 0.015625f; /* exact 2^{-6}: prevents sum overflow across 6 butterfly stages at +-FLT_MAX */
    }
    #pragma unroll
    for (int lane_mask = 1; lane_mask <= 16; lane_mask <<= 1) {
        float partner = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, lane_mask);
        val = (lane & lane_mask) ? (partner - val) : (partner + val);
    }
    smem64[tid64] = val;
    __syncthreads();
    float partner32 = smem64[tid64 ^ 32];
    val = (tid64 & 32) ? (partner32 - val) : (val + partner32);
    __syncthreads();
    if (prescale) {
        const float kMaxPre8 = 4.25352958651173079329e37f; /* FLT_MAX * 0.125f */
        val = fminf(fmaxf(val, -kMaxPre8), kMaxPre8) * 8.0f; /* exact 2^{+3}, net 0.125f */
    } else {
        val *= 0.125f;
    }
    if (inverse) {
        val *= scar_dev_sanitize(rademacher_sign);
    }
    return scar_dev_sanitize(val);
}

/* Single-warp 2-element FWHT-64 (32 lanes hold v0=x[lane], v1=x[lane+32]; zero __syncthreads!) */
SCAR_DEV void scar_dev_fwht64_warp_pair(
    float& v0,
    float& v1,
    float s0,
    float s1,
    int lane,
    int inverse
) {
    v0 = scar_dev_sanitize(v0);
    v1 = scar_dev_sanitize(v1);
    if (!inverse) {
        v0 = scar_dev_sanitize(v0 * scar_dev_sanitize(s0));
        v1 = scar_dev_sanitize(v1 * scar_dev_sanitize(s1));
    }
    bool prescale = (__ballot_sync(SCAR_FULL_WARP_MASK, fabsf(v0) > 5.31691198e36f || fabsf(v1) > 5.31691198e36f) != 0u);
    if (prescale) {
        v0 *= 0.015625f;
        v1 *= 0.015625f;
    }
    #pragma unroll
    for (int lane_mask = 1; lane_mask <= 16; lane_mask <<= 1) {
        float p0 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v0, lane_mask);
        float p1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v1, lane_mask);
        v0 = (lane & lane_mask) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & lane_mask) ? (p1 - v1) : (v1 + p1);
    }
    float a = v0;
    float b = v1;
    if (prescale) {
        const float kMaxPre8 = 4.25352958651173079329e37f;
        float sum_ab = fminf(fmaxf(a + b, -kMaxPre8), kMaxPre8);
        float dif_ab = fminf(fmaxf(a - b, -kMaxPre8), kMaxPre8);
        v0 = sum_ab * 8.0f;
        v1 = dif_ab * 8.0f;
    } else {
        v0 = (a + b) * 0.125f;
        v1 = (a - b) * 0.125f;
    }
    if (inverse) {
        v0 *= scar_dev_sanitize(s0);
        v1 *= scar_dev_sanitize(s1);
    }
    v0 = scar_dev_sanitize(v0);
    v1 = scar_dev_sanitize(v1);
}

/* ============================================================================
 * 3. Internal Cross-TU Entrypoints Exported by libscar_titan_cuda
 * ============================================================================ */

/* --- e8_substrate.cu --- */

/* Pre-allocated Streaming Tile Workspace: < 4.5 MiB for max_I <= 6144 (d_model <= 2048),
 * scaling proportionally above 4.5 MiB for d_model > 2048 (max_I <= 0x3FFFFFFF) on CUDA 80GB (BUG-03). */
struct ScarStreamingE8Accum {
    float*    d_tile_grad;      /* [tile_rows, max_I] */
    float*    d_tile_w;         /* [tile_rows, max_I] */
    float*    d_tile_look;      /* [tile_rows, max_I] */
    float*    d_prec_mats;      /* [max_n_blk, 64, 64] */
    float*    d_null_mats;      /* [max_n_blk, 64, 64] */
    float*    d_ns_bmat;        /* [2 * 1024] Newton-Schulz 32x32 Gram scratch */
    float*    d_scalars;        /* [64] device scratch scalars (amax_x, amax_dy, g_tau, g_gam, ...) */
    uint32_t  tile_rows;
    uint32_t  max_in_features;
    size_t    workspace_bytes;  /* < 4.5 MiB for max_I <= 6144; scales proportionally for larger d_model */
    void*     d_atls_ws;        /* Pre-allocated ATLS heal scratch (0 cudaMallocAsync on do_heal_atls!) */
    size_t    atls_ws_bytes;    /* Tracked separately from workspace_bytes to preserve < 4.5 MiB tile gate */
};

int  scar_cuda_ensure_e8_lut_initialized(void);
int  cuda_uscar_route_e8_top_buckets(
    const float* d_h_world,             /* [N_p_max, row_stride_floats] */
    const uint32_t* d_N_p_ptr,          /* [1] device count or NULL */
    const uint8_t* d_bucket_cents_e8,   /* [num_buckets, d_world / 8] */
    const uint32_t* d_bucket_counts,    /* [num_buckets] or NULL */
    uint32_t max_leaf_cap,
    int require_room,                   /* 1 when routing new RRR cartridge, 0 on query */
    int32_t* d_top_buckets_out,         /* [N_p_max, 2] */
    int N_p_max,
    uint32_t d_world,
    uint32_t num_buckets,
    uint32_t top_m,
    cudaStream_t stream = 0,
    uint32_t row_stride_floats = 0u,
    const uint32_t* d_total_minted = nullptr,
    const uint32_t* d_gate_nonzero = nullptr
);
int    scar_streaming_e8_accum_init(ScarStreamingE8Accum* acc, uint32_t max_in_features);
size_t scar_streaming_e8_accum_atls_ws_bytes(uint32_t O, uint32_t I, uint32_t r_s, uint32_t r_fast);
int    scar_streaming_e8_accum_ensure_atls_ws(ScarStreamingE8Accum* acc, uint32_t O, uint32_t I, uint32_t r_s, uint32_t r_fast);
void   scar_streaming_e8_accum_free(ScarStreamingE8Accum* acc);

int cuda_fwht64_rademacher_batch(
    const float* d_x,
    const float* d_signs,
    float* d_y,
    int N,
    int I,
    int inverse,
    cudaStream_t stream = 0
);

int cuda_e8_encode_rows(
    const float* d_w_rot_scaled,    /* [O, I] */
    uint8_t* d_codes_u8,            /* [O, I/8] */
    int O,
    int I,
    cudaStream_t stream = 0
);

int cuda_e8_fwht64_vernier_ternary_gemm_fwd(
    const float* d_x,               /* [N, I] */
    const uint8_t* d_codes_u8,      /* [O, I/8] */
    const void* d_vor,              /* NULL, uint8 [O, I/2] (4-bit), or int8 [O, I] (8-bit) */
    uint32_t vernier_bits,          /* 0, 4, or 8 */
    const uint8_t* d_a_tern_2bit,   /* [r_s, I/4] or NULL */
    const uint8_t* d_b_tern_2bit,   /* [O, r_s/4] or NULL */
    const __half* d_bp_f16,         /* [O, r_fast] or NULL */
    const __half* d_ap_f16,         /* [r_fast, I] or NULL */
    const float* d_signs_in,        /* [I] */
    const float* d_tau_gamma,       /* [2] device {tau_base, gamma_scar} or NULL */
    float host_tau_base,
    float host_gamma_scar,
    float* d_y_out,                 /* [N, O] */
    float* d_x_rot_scratch,         /* [N, I] reusable workspace (NOT [O, I]!) */
    float* d_xa_scratch,            /* [N, r_s + r_fast + 2] reusable workspace (d_xa_proj [N, r_tot] + d_row_exp [N] + d_row_zero [N]) */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream = 0,
    const uint32_t* d_N_active = nullptr
);

int cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
    const float* d_dy,              /* [N, O] */
    const uint8_t* d_codes_u8,      /* [O, I/8] */
    const void* d_vor,
    uint32_t vernier_bits,
    const uint8_t* d_a_tern_2bit,   /* [r_s, I/4] or NULL */
    const uint8_t* d_b_tern_2bit,   /* [O, r_s/4] or NULL */
    const __half* d_bp_f16,         /* [O, r_fast] or NULL */
    const __half* d_ap_f16,         /* [r_fast, I] or NULL */
    const float* d_signs_in,        /* [I] */
    const float* d_tau_gamma,       /* [2] device {tau_base, gamma_scar} or NULL */
    float host_tau_base,
    float host_gamma_scar,
    float* d_dx_out,                /* [N, I] */
    float* d_dx_rot_scratch,        /* [N, I] reusable workspace */
    float* d_dyb_scratch,           /* [N, r_s + r_fast + 2] reusable workspace (d_xa_proj [N, r_tot] + d_row_exp [N] + d_row_zero [N]) */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream = 0,
    const uint32_t* d_N_active = nullptr
);

int cuda_block64_cholesky_solve_k64(
    const float* d_cov_blocks,      /* [n_blk, 64, 64] */
    float* d_out_inv_blocks,        /* [n_blk, 64, 64] */
    int n_blk,
    float ridge_min,
    float scale_num,                /* 1.0f for precision, eps_n for V1 nullspace */
    cudaStream_t stream = 0
);

int cuda_block64_nullspace_projector_from_cov(
    const float* d_cum_cov_blocks,  /* [n_blk, 64, 64] */
    float* d_out_null_blocks,       /* [n_blk, 64, 64] = I_64 - C_cum / max(tr, 1e-6) */
    int n_blk,
    cudaStream_t stream = 0
);

int cuda_riemannian_muon_2d_step(
    float* d_poles,                 /* [R, D] unit-sphere rows */
    const float* d_grad,            /* [R, D] raw Euclidean gradient */
    float* d_vel,                   /* [R, D] tangent momentum */
    const float* d_null_mats,       /* [D/64, 64, 64] V1 nullspace projector or nullptr */
    int R,
    int D,
    float lr,
    float momentum,
    int ns_steps,
    cudaStream_t stream = 0,
    float* d_work_scratch = nullptr, /* Pre-allocated device scratch (>= 2*R*D + ((R+31)/32)*1025 + 16 floats) */
    size_t work_scratch_floats = 0   /* Must satisfy >= 2*R*D + ((R+31)/32)*1025 + 16 for zero cudaMalloc */
);

int cuda_uvv_step_local_tiled(
    ScarStreamingE8Accum* accum,
    const float* d_x,               /* [N, I] */
    const float* d_dy,              /* [N, O] */
    uint8_t* d_codes_u8,            /* [O, I/8] */
    void* d_vor,                    /* [O, I/2] or [O, I] */
    void* d_mom_q,                  /* [O, I/2] or [O, I] */
    __half* d_mom_sc_f16,           /* [O, I/64] */
    float* d_cov_blocks,            /* [I/64, 64, 64] */
    const float* d_cum_cov_blocks,  /* [I/64, 64, 64] or NULL (V1 nullspace) */
    __half* d_row_act_ema_f16,      /* [O] */
    uint8_t* d_a_tern_2bit,         /* [r_s, I/4] or NULL */
    uint8_t* d_b_tern_2bit,         /* [O, r_s/4] or NULL */
    __half* d_bp_f16,               /* [O, r_fast] or NULL */
    __half* d_ap_f16,               /* [r_fast, I] or NULL (live aligned during ATLS when bp==0) */
    const float* d_signs_in,        /* [I] */
    float* d_tau_gamma,             /* [2] {tau_base, gamma_scar} */
    uint32_t* d_e8_flips_counter,   /* [1] device atomic counter */
    uint32_t vernier_bits,
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    uint64_t step_count,
    float lr,
    int do_heal_atls,
    cudaStream_t stream = 0,
    const uint32_t* d_active_rows = nullptr,
    int dy_already_scaled = 0,
    float* d_ext_work = nullptr,
    size_t ext_work_floats = 0,
    float* d_ext_x_rot = nullptr,
    size_t ext_x_rot_floats = 0
);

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
    cudaStream_t stream = 0,
    float* d_tau_gamma = nullptr,
    const void* d_src_vor = nullptr,
    uint32_t src_vernier_bits = 0xFFFFFFFFu
);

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
    cudaStream_t stream = 0
);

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
    cudaStream_t stream = 0,
    uint8_t* d_codes_u8 = nullptr,
    const float* d_signs_in = nullptr,
    uint32_t* d_e8_flips_counter = nullptr,
    const __half* d_old_bp_f16 = nullptr,
    const __half* d_old_ap_f16 = nullptr,
    int old_rfast = 0
);

/* --- frontend_f2_scouts.cu --- */

int cuda_tsallis15_cap_fwd_bwd(
    const float* d_scores,          /* [N, V] arbitrary V (256 .. 16384+!) */
    const int32_t* d_targets,       /* [N] or NULL (inference only); < 0 skips loss */
    const uint8_t* d_ooc_mask,      /* [N] or NULL (1 = 0x00 out-of-cone target) */
    float vacuum_kappa,
    float* d_probs_out,             /* [N, V] or NULL */
    uint8_t* d_actions_out,         /* [N] or NULL (argmax or 0x00 abstain) */
    float* d_grad_scores_out,       /* [N, V] or NULL */
    float* d_loss_accum,            /* [4] device {loss_fy_sum, loss_vac_sum, in_cone_cnt, ooc_cnt} or NULL */
    int N,
    int V,
    cudaStream_t stream = 0
);

int cuda_tsallis15_cap_fwd_bwd_i32(
    const float* d_scores,          /* [N, V] arbitrary V (256 .. 16384+!) */
    const int32_t* d_targets,       /* [N] or NULL (inference only); < 0 skips loss */
    const uint8_t* d_ooc_mask,      /* [N] or NULL (1 = 0x00 out-of-cone target) */
    float vacuum_kappa,
    float* d_probs_out,             /* [N, V] or NULL */
    int32_t* d_actions_i32_out,     /* [N] or NULL (unwrapped int32 argmax or 0 abstain) */
    float* d_grad_scores_out,       /* [N, V] or NULL */
    float* d_loss_accum,            /* [4] device {loss_fy_sum, loss_vac_sum, in_cone_cnt, ooc_cnt} or NULL */
    int N,
    int V,
    cudaStream_t stream = 0
);

int cuda_frontend_f2_csr_fwd(
    const uint8_t* d_batch_bytes,   /* [B, T] */
    uint8_t* d_recent_bytes,        /* [B, 64] updated in-place after causal read! */
    uint32_t* d_recent_len,         /* [B] updated in-place */
    const float* d_byte_form_poles, /* [256, d_form] */
    const float* d_byte_world_poles,/* [256, d_world] */
    const float* d_reflex_poles,    /* [256, d_form] */
    const float* d_head_scalars,    /* [16] */
    float f2_coalesce_theta,
    uint32_t f2_max_patch_bytes,
    int update_state_ring,
    float* d_hf_bytes_out,          /* [B * T, d_form] byte-level local stem */
    float* d_hw_bytes_out,          /* [B * T, d_world] */
    float* d_surprise_bytes_out,    /* [B * T] */
    uint8_t* d_is_break_out,        /* [B * T] */
    int32_t* d_pulse_offsets_out,   /* [B + 1] CSR offsets */
    uint32_t* d_T_pulsos_out,       /* [1] device total compacted pulses (= pulse_offsets[B]) */
    int32_t* d_byte_to_pulse_out,   /* [B * T] */
    int32_t* d_pulse_end_idx_out,   /* [B * T] (first d_T_pulsos valid) */
    float* d_pulse_hf_out,          /* [B * T, d_form] (first d_T_pulsos compacted!) */
    float* d_pulse_hw_out,          /* [B * T, d_world] */
    float* d_pulse_surprise_out,    /* [B * T] */
    float* d_reflex_grad_hf,        /* [B * T, d_form] or NULL (training reflex loss pullback) */
    float* d_reflex_grad_poles,     /* [256, d_form] or NULL */
    float* d_loss_reflex_accum,     /* [1] device scalar or NULL */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream = 0,
    uint8_t* d_pulse_ctrl_out = nullptr, /* [B * T] optional pulse start byte for 0x02/0x03 STX/ETX */
    float* d_f2_prev_s_raw = nullptr,    /* [B] causal FIR surprise carry across windows */
    uint32_t* d_f2_patch_len = nullptr,  /* [B] causal F2 patch length carry across windows */
    int32_t* d_f2_work_i32 = nullptr,    /* [B + B * T] pre-allocated scratch (0 static alloc!) */
    uint32_t vocab_size = 256u,          /* [V >= 2] pole/reflex vocabulary size (fixes V4-01!) */
    float* d_grad_reflex_temp = nullptr, /* [1] analytical grad wrt head_scalars[5] (fixes V4-04!) */
    float* d_reflex_z_ws = nullptr,      /* [B * T, V] optional reflex cosine/dz scratch */
    double* d_reflex_invn_ws = nullptr,  /* [V] optional pre-allocated pole inv-norm f64 scratch */
    float* d_reflex_gpoles_ws = nullptr  /* [V, d_form] optional unprojected reflex pole grad scratch */
);

int cuda_frontend_f2_csr_bwd(
    const uint8_t* d_batch_bytes,       /* [B, T] */
    const uint8_t* d_prev_recent_bytes, /* [B, 64] snapshot before fwd update */
    const uint32_t* d_prev_recent_len,  /* [B] */
    const float* d_byte_form_poles,     /* [V, d_form] */
    const float* d_byte_world_poles,    /* [V, d_world] */
    const float* d_head_scalars,        /* [16] */
    const float* d_hf_bytes,            /* [B * T, d_form] */
    const float* d_hw_bytes,            /* [B * T, d_world] */
    const uint8_t* d_is_break,          /* [B * T] */
    const int32_t* d_byte_to_pulse,     /* [B * T] */
    const uint32_t* d_T_pulsos,         /* [1] */
    const float* d_grad_pulse_hf,       /* [max_P, d_form] */
    const float* d_grad_pulse_hw,       /* [max_P, d_world] */
    const float* d_grad_hf_bytes_head,  /* [B * T, d_form] direct local readout + reflex grad */
    const float* d_grad_hw_bytes_head,  /* [B * T, d_world] or NULL */
    float* d_grad_form_poles_out,       /* [V, d_form] */
    float* d_grad_world_poles_out,      /* [V, d_world] */
    float* d_grad_ngram_w_out,          /* [7] or NULL */
    float* d_scratch_byte_ghf,          /* [B * T, d_form] */
    float* d_scratch_byte_ghw,          /* [B * T, d_world] */
    uint32_t B,
    uint32_t T,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t f2_max_patch_bytes,
    cudaStream_t stream = 0,
    const float* d_prev_f2_s_raw = nullptr,
    const uint32_t* d_prev_f2_patch_len = nullptr,
    uint32_t vocab_size = 256u,         /* [V >= 2] pole vocabulary size (fixes V4-01!) */
    float* d_scratch_byte_gms = nullptr /* [B * T, d_world] optional SMEM-privatized pullback scratch */
);

int cuda_s1_g0_partition_3way(
    const float* d_pulse_surprise,  /* [max_P] */
    const uint32_t* d_T_pulsos,     /* [1] device scalar */
    float s1_g0_theta,
    float s2_surprise_theta,
    int32_t* d_idx_s2_out,          /* [max_P] active S2 pulse indices */
    int32_t* d_idx_s12_out,         /* [max_P] active S1+S2 pulse indices (non-G0) */
    uint32_t* d_counts_out,         /* [4] device {n_s2, n_s12, n_g0, total_pulses} */
    uint32_t max_P,
    cudaStream_t stream = 0
);

int cuda_s1_frontier_scout_score_windows(
    const float* d_pulse_surprise,  /* [max_P] */
    const float* d_pulse_hw,        /* [max_P, d_world] */
    const float* d_value_pole,      /* [1, d_world] */
    const int32_t* d_pulse_offsets, /* [B + 1] */
    float* d_window_salience_out,   /* [B] */
    uint32_t B,
    uint32_t d_world,
    int record_curriculum,          /* Must be 0 (False) for Frontier Scouts! */
    cudaStream_t stream = 0,
    float* d_grad_value_pole_out = nullptr
);

/* --- cayley_mos_grouped.cu --- */

int cuda_cayley_woodbury_schur_strang_fwd(
    const float* d_x,               /* [N, D] */
    const float* d_u,               /* [N, r_tot, D] */
    const float* d_v,               /* [N, r_tot, D] */
    float* d_y_out,                 /* [N, D] */
    int N,
    int D,
    int r_tot,                      /* Unrestricted rank: 4, 8, 16, 32, 64+! */
    float dt,
    int reverse_strang,
    cudaStream_t stream = 0,
    const float* d_topk_gates = nullptr,
    int rb = 0,
    int K = 0,
    int rm = 0,
    const uint32_t* d_N_active = nullptr
);

int cuda_cayley_adjoint_halfstep(
    const float* d_y_cur,           /* [N, D] output of forward step */
    const float* d_u,               /* [N, r_tot, D] */
    const float* d_v,               /* [N, r_tot, D] */
    const float* d_grad_y,          /* [N, D] */
    float* d_x_prev_out,            /* [N, D] exact O(1) algebraic reconstruction! */
    float* d_grad_x_out,            /* [N, D] */
    float* d_grad_u_out,            /* [N, r_tot, D] */
    float* d_grad_v_out,            /* [N, r_tot, D] */
    int N,
    int D,
    int r_tot,
    float dt,
    cudaStream_t stream = 0,
    const float* d_topk_gates = nullptr,
    int rb = 0,
    int K = 0,
    int rm = 0
);

int cuda_mos_grouped_2bit_fwd(
    const float* d_h_cond,          /* [M_act, d_cond] */
    const float* d_bus_ctx,         /* [M_act, d_bus] */
    const float* d_mos_poles,       /* [E, d_cond] */
    const float* d_mos_kg,          /* [2, E] row0=kappa, row1=gamma */
    const uint8_t* d_mos_u_2bit,    /* [E * r_m, d_target / 4] */
    const uint8_t* d_mos_a_2bit,    /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* d_mos_b_2bit,    /* [E * r_m, d_target / 4] */
    int32_t* d_topk_ids,            /* [M_act, K] */
    float* d_topk_gates,            /* [M_act, K] */
    int32_t* d_expert_counts,       /* [E] */
    int32_t* d_expert_offsets,      /* [E + 1] */
    int32_t* d_expert_write_cur,    /* [E] */
    int32_t* d_sorted_pair_idx,     /* [M_act * K] encodes (m * K + k_slot) */
    float* d_u_mos_out,             /* [M_act, K * r_m, d_target] */
    float* d_v_mos_out,             /* [M_act, K * r_m, d_target] */
    float* d_mos_inv_r_out,         /* [M_act, K * r_m] optional */
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream = 0,
    const float* d_mos_c1_u = nullptr,  /* Optional continuous unit rows for Gate 3 FD check */
    const float* d_mos_c1_a = nullptr,
    const float* d_mos_c1_b = nullptr,
    float c1_tau = 0.35f,
    const uint32_t* d_N_active = nullptr
);

int cuda_mos_grouped_2bit_bwd(
    const float* d_h_cond,          /* [M_act, d_cond] */
    const float* d_bus_ctx,         /* [M_act, d_bus] */
    const float* d_mos_poles,       /* [E, d_cond] */
    const float* d_mos_kg,          /* [2, E] */
    const uint8_t* d_mos_u_2bit,    /* [E * r_m, d_target / 4] */
    const uint8_t* d_mos_a_2bit,    /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* d_mos_b_2bit,    /* [E * r_m, d_target / 4] */
    const int32_t* d_topk_ids,      /* [M_act, K] */
    const float* d_topk_gates,      /* [M_act, K] */
    const int32_t* d_expert_counts, /* [E] */
    const int32_t* d_expert_offsets,/* [E + 1] */
    const int32_t* d_sorted_pair_idx,/* [M_act * K] */
    const float* d_u_mos,           /* [M_act, K * r_m, d_target] */
    const float* d_v_mos,           /* [M_act, K * r_m, d_target] */
    const float* d_mos_inv_r,       /* [M_act, K * r_m] */
    const float* d_gu_mos,          /* [M_act, K * r_m, d_target] */
    const float* d_gv_mos,          /* [M_act, K * r_m, d_target] */
    float* d_gh_cond_out,           /* [M_act, d_cond] accumulated (+=) */
    float* d_gbus_ctx_out,          /* [M_act, d_bus] accumulated (+=) */
    float* d_gpoles_out,            /* [E, d_cond] or NULL */
    float* d_gkg_out,               /* [2, E] or NULL */
    uint8_t* d_mos_u_upd_2bit,      /* In-place Rational C^1 Zero-STE ternary update or NULL */
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,          /* Optional [E * r_m, d_target] or NULL (Zero-STE C^1 pullback!) */
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream = 0,
    float* d_gtan_u_out = nullptr,  /* Optional Riemannian tangent grad (<g, w> == 0) for Gate 3 */
    float* d_gtan_a_out = nullptr,
    float* d_gtan_b_out = nullptr
);

/* 39-arg deterministic step_seed overload (BUG-15; M4A updates cayley_mos_grouped.cu to implement & merge) */
int cuda_mos_grouped_2bit_bwd(
    const float* d_h_cond,          /* [M_act, d_cond] */
    const float* d_bus_ctx,         /* [M_act, d_bus] */
    const float* d_mos_poles,       /* [E, d_cond] */
    const float* d_mos_kg,          /* [2, E] */
    const uint8_t* d_mos_u_2bit,    /* [E * r_m, d_target / 4] */
    const uint8_t* d_mos_a_2bit,    /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* d_mos_b_2bit,    /* [E * r_m, d_target / 4] */
    const int32_t* d_topk_ids,      /* [M_act, K] */
    const float* d_topk_gates,      /* [M_act, K] */
    const int32_t* d_expert_counts, /* [E] */
    const int32_t* d_expert_offsets,/* [E + 1] */
    const int32_t* d_sorted_pair_idx,/* [M_act * K] */
    const float* d_u_mos,           /* [M_act, K * r_m, d_target] */
    const float* d_v_mos,           /* [M_act, K * r_m, d_target] */
    const float* d_mos_inv_r,       /* [M_act, K * r_m] */
    const float* d_gu_mos,          /* [M_act, K * r_m, d_target] */
    const float* d_gv_mos,          /* [M_act, K * r_m, d_target] */
    float* d_gh_cond_out,           /* [M_act, d_cond] accumulated (+=) */
    float* d_gbus_ctx_out,          /* [M_act, d_bus] accumulated (+=) */
    float* d_gpoles_out,            /* [E, d_cond] or NULL */
    float* d_gkg_out,               /* [2, E] or NULL */
    uint8_t* d_mos_u_upd_2bit,      /* In-place Rational C^1 Zero-STE ternary update or NULL */
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,          /* Optional [E * r_m, d_target] or NULL (Zero-STE C^1 pullback!) */
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream,
    float* d_gtan_u_out,
    float* d_gtan_a_out,
    float* d_gtan_b_out,
    uint64_t step_seed,
    float* d_mos_gq_ws = nullptr
);

int cuda_harmonic_block_cayley_mixer_step(
    const float* d_h_target,        /* [M_act, d_target] */
    const float* d_h_cond,          /* [M_act, d_cond] */
    const float* d_bus_ctx,         /* [M_act, d_bus] */
    const uint8_t* d_mix_codes_u8,  /* [d_target, (d_cond + d_bus)/8] */
    const void* d_mix_vor,
    uint32_t vernier_bits,
    const float* d_signs_in,        /* [d_cond + d_bus] */
    const float* d_signs_target,    /* [d_target] */
    const float* d_tau_gamma,
    float host_tau,
    float dt_mix,                   /* +dt_mix fwd, -dt_mix exact inverse! */
    int reverse_mode,
    float* d_h_target_out,          /* [M_act, d_target] */
    float* d_scratch_cat,           /* [M_act, d_cond + d_bus] */
    float* d_scratch_gen,           /* [M_act, d_target] */
    int M_act,
    int d_target,
    int d_cond,
    int d_bus,
    cudaStream_t stream = 0,
    float* d_gemm_rot_scratch = nullptr,
    float* d_gemm_xa_scratch = nullptr,
    const uint32_t* d_N_active = nullptr,
    const uint8_t* d_ta_2bit = nullptr,
    const uint8_t* d_tb_2bit = nullptr,
    float host_gamma = 0.0f,
    int r_s = 0
);

int cuda_harmonic_block_cayley_mixer_bwd(
    const float* d_h_target_cur,        /* [M_act, d_target] post-mix state */
    const float* d_grad_h_target,       /* [M_act, d_target] post-mix gradient */
    const float* d_h_cond,              /* [M_act, d_cond] */
    const float* d_bus_ctx,             /* [M_act, d_bus] */
    const uint8_t* d_mix_codes_u8,      /* [d_target, (d_cond + d_bus)/8] */
    const void* d_mix_vor,
    uint32_t vernier_bits,
    const float* d_signs_in,            /* [d_cond + d_bus] */
    const float* d_signs_target,        /* [d_target] or nullptr */
    const float* d_tau_gamma,
    float host_tau,
    float dt_mix,                       /* +dt_mix used in forward! */
    float* d_h_target_prev_out,         /* [M_act, d_target] exact O(1) inverse state */
    float* d_grad_h_target_prev_out,    /* [M_act, d_target] pulled-back target grad */
    float* d_grad_h_cond_accum,         /* [M_act, d_cond] accumulated (+=) or nullptr */
    float* d_grad_bus_accum,            /* [M_act, d_bus] accumulated (+=) or nullptr */
    float* d_out_x_cat,                 /* [M_act, d_cond + d_bus] saved input for UVV! */
    float* d_out_grad_gen,              /* [M_act, d_target] generator grad for UVV! */
    float* d_scratch_gen,               /* [M_act, d_target] */
    float* d_scratch_dx_cat,            /* [M_act, d_cond + d_bus] */
    int M_act,
    int d_target,
    int d_cond,
    int d_bus,
    cudaStream_t stream = 0,
    float* d_gemm_rot_scratch = nullptr,
    float* d_gemm_xa_scratch = nullptr,
    const uint32_t* d_N_active = nullptr,
    const uint8_t* d_ta_2bit = nullptr,
    const uint8_t* d_tb_2bit = nullptr,
    float host_gamma = 0.0f,
    int r_s = 0
);

/* --- scache_uscar_rrr.cu --- */

int cuda_wy_fwd_scan(
    const float* d_q,               /* [B_tot, L_max, d_key] or ragged via pulse_offsets */
    const float* d_k,               /* [B_tot, L_max, d_key] */
    const float* d_v,               /* [B_tot, L_max, d_bus] */
    const float* d_beta,            /* [B_tot, L_max, G] */
    const int32_t* d_pulse_offsets, /* [B + 1] or NULL (dense [B, L, ...]) */
    float* d_w_fast_inout,          /* [B, G, d_sub, d_key] updated in-place (or cloned) */
    float* d_wy_out,                /* [total_P, d_bus] */
    uint32_t B,
    uint32_t L_dense,               /* Used when d_pulse_offsets == NULL */
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,         /* 64 (unclamped!) */
    int enable_gamma_decay,         /* 1 -> gamma_i = 1.0f - 0.02f * beta */
    cudaStream_t stream = 0
);

int cuda_wy_bwd_scan(
    const float* d_q,               /* [B, L, d_key] or ragged via pulse_offsets */
    const float* d_k,               /* [B, L, d_key] */
    const float* d_v,               /* [B, L, d_bus] */
    const float* d_beta,            /* [B, L, G] */
    const float* d_w_init,          /* [B, G, d_sub, d_key] snapshot before fwd */
    const float* d_grad_wy_out,     /* [total_P, d_bus] */
    const int32_t* d_pulse_offsets, /* [B + 1] or NULL */
    float* d_dq_out,                /* [total_P, d_key] */
    float* d_dk_out,                /* [total_P, d_key] */
    float* d_dv_out,                /* [total_P, d_bus] */
    float* d_dbeta_out,             /* [total_P, G] */
    float* d_ckpt_arena,            /* 2-level sqrt(N_chunks) checkpoint arena */
    uint32_t max_ckpt_slots,
    uint32_t B,
    uint32_t L_dense,
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,         /* 64 (unclamped!) */
    int enable_gamma_decay,
    cudaStream_t stream = 0
);

/* Device-resident mirror of USCARv2 store for Zero-Sync O(1) GPU query + Online RRR minting */
struct ScarCudaUscarMirror {
    uint32_t  d_world;
    uint32_t  d_bus;
    uint32_t  num_buckets;
    uint32_t  max_leaf_cap;
    uint16_t  max_rank;
    uint16_t  top_m_buckets;
    float     biorth_lambda;
    uint32_t* d_bucket_counts;      /* [num_buckets] */
    uint8_t*  d_bucket_centroids_e8;/* [num_buckets, d_world / 8] */
    float*    d_bucket_poles;       /* [num_buckets, max_leaf_cap, d_world] */
    float*    d_bucket_dual_poles;  /* [num_buckets, max_leaf_cap, d_world] CACHED dual poles! */
    float*    d_bucket_self_gain;   /* [num_buckets, max_leaf_cap] */
    float*    d_bucket_kappa;       /* [num_buckets, max_leaf_cap] */
    uint32_t* d_bucket_flags;       /* [num_buckets, max_leaf_cap] */
    uint16_t* d_bucket_r_eff;       /* [num_buckets, max_leaf_cap] */
    uint64_t* d_bucket_cart_hash;   /* [num_buckets, max_leaf_cap] preserves GDPR 0x00 cartridge_hash! */
    uint64_t* d_bucket_doc_hash;    /* [num_buckets, max_leaf_cap] preserves doc_hash! */
    float*    d_cart_a;             /* [num_buckets * max_leaf_cap, max_rank, d_world] */
    float*    d_cart_b;             /* [num_buckets * max_leaf_cap, d_bus, max_rank] */
    uint32_t* d_total_minted;       /* [1] device counter */
    size_t    vram_bytes;
};

int  scar_cuda_uscar_mirror_init(ScarCudaUscarMirror* m, uint32_t d_world, uint32_t d_bus, uint32_t num_buckets, uint32_t max_leaf_cap, uint16_t max_rank, const ScarMmapView* init_mmap);
void scar_cuda_uscar_mirror_free(ScarCudaUscarMirror* m);
int  scar_cuda_uscar_sync_to_mmap(const ScarCudaUscarMirror* m, ScarMmapView* dst_mmap, cudaStream_t stream = 0);

int cuda_uscar_query_o1(
    const ScarCudaUscarMirror* m,
    const float* d_h_world,         /* [N_p, d_world] */
    const uint32_t* d_N_p_ptr,      /* [1] device count or NULL (uses host N_p) */
    int N_p_max,
    float* d_out_bus_delta,         /* [N_p_max, d_bus] */
    cudaStream_t stream = 0,
    int32_t* d_top_bkts_scratch = nullptr,
    const uint32_t* d_gate_nonzero = nullptr,
    uint32_t* d_uscar_hits = nullptr
);

size_t cuda_scache_bus_workspace_floats(
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t d_key,
    uint32_t G,
    int r_s,
    int r_fast,
    int need_bwd,
    uint32_t ring_len = 0u,
    uint32_t biorth_slots = 0u,
    uint32_t biorth_buckets = 0u
);

int cuda_proper_time_so2_rotate_pulses(
    float* d_pulse_hf,              /* [max_P, d_form] rotated in-place or nullptr */
    float* d_grad_pulse_hf,         /* [max_P, d_form] rotated in-place or nullptr */
    const float* d_prop_t_pulse,    /* [max_P] proper_time per compacted pulse */
    const uint32_t* d_T_pulsos,     /* [1] device count or nullptr */
    uint32_t max_P,
    uint32_t d_form,
    float sign_dir,                 /* +1.0f forward SO(2), -1.0f exact O(1) inverse/pullback */
    cudaStream_t stream = 0
);

int cuda_scache_bus_full_fwd_bwd(
    ScarBusStateO1* state,
    ScarCudaUscarMirror* uscar,
    ScarStreamingE8Accum* e8_accum,
    const float* d_pulse_hf,        /* [max_P, d_form] */
    const float* d_pulse_hw,        /* [max_P, d_world] */
    const float* d_pulse_surprise,  /* [max_P] */
    const int32_t* d_pulse_offsets, /* [B + 1] */
    const uint32_t* d_T_pulsos,     /* [1] */
    const uint8_t* d_qkv_codes_u8,
    const void* d_qkv_vor,
    uint32_t vernier_bits,
    const uint8_t* d_qkv_ta,
    const uint8_t* d_qkv_tb,
    const __half* d_qkv_bp,
    const __half* d_qkv_ap,
    const float* d_qkv_signs,
    const float* d_qkv_tau_gamma,
    float host_qkv_tau,
    float host_qkv_gamma,
    const uint8_t* d_tc_codes_u8,   /* Tri-Compass E8 [d_bus, 3*d_world] or NULL in lean_mode */
    const void* d_tc_vor,
    const uint8_t* d_tc_ta,
    const uint8_t* d_tc_tb,
    const __half* d_tc_bp,
    const __half* d_tc_ap,
    const float* d_tc_signs,
    const float* d_tc_tau_gamma,
    float host_tc_tau,
    float host_tc_gamma,
    const float* d_golden_u_lang,   /* [8, d_world] or NULL in lean_mode */
    const float* d_behrens_scharf,  /* [16, d_key] or NULL in lean_mode */
    const float* d_head_scalars,    /* [16] */
    float rrr_rho_thresh,
    uint32_t wy_chunk_size,
    int r_s,
    int r_fast,
    int update_state,
    float* d_bus_ctx_out,           /* [max_P, d_bus] */
    /* Optional backward pass inputs/outputs (when d_grad_bus_ctx != NULL): */
    const float* d_grad_bus_ctx,    /* [max_P, d_bus] or NULL */
    float* d_grad_pulse_hf_out,     /* [max_P, d_form] accumulated (+=) */
    float* d_grad_pulse_hw_out,     /* [max_P, d_world] accumulated (+=) including connected Tri-Compass adjoint! */
    float* d_bus_work_arena,        /* Pre-allocated scratch arena (0 cudaMalloc!) */
    size_t bus_work_floats,
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream = 0,
    const uint8_t* d_pulse_ctrl = nullptr,
    float s1_g0_theta = 0.18f,
    float s2_surprise_theta = 0.45f,
    float* d_out_x_qkv = nullptr,
    float* d_out_dy_qkv = nullptr,
    float* d_out_tri_in = nullptr,
    float* d_out_g_tri = nullptr,
    float* d_grad_hscalars_accum = nullptr,
    int enable_proper_time_phase = 0,
    float* d_pulse_hf_phase_inout = nullptr,
    float* d_out_prop_t_pulse = nullptr,
    int tc_r_s = -1,
    int tc_r_fast = -1,
    float* d_grad_behrens_scharf = nullptr, /* [16, d_key] optional analytical Behrens-Scharf grad */
    uint32_t* d_uscar_hits = nullptr        /* [1] optional atomic .uscar v2 hit counter */
);

/* Stage-7 Online RRR Minting + W_fast Deflation decoupled from Forward (run post-Step 8 Backward, BUG-10) */
int cuda_scache_online_rrr_mint_and_deflate(
    ScarBusStateO1* state,
    ScarCudaUscarMirror* uscar,
    const float* d_pulse_hw,        /* [max_P, d_world] */
    const float* d_k_all,           /* [max_P, d_key] or NULL to read from d_bus_work_arena */
    const int32_t* d_pulse_offsets, /* [B + 1] */
    float rrr_rho_thresh,
    float* d_bus_work_arena,
    size_t bus_work_floats,
    uint32_t B,
    uint32_t max_P,
    uint32_t d_form,
    uint32_t d_world,
    cudaStream_t stream = 0
);

/* Conflict-free geodesic tangent merge on S^{D-1} without 1/M dilution */
int cuda_biorthogonal_conflict_free_tangent_merge(
    const float* d_base_poles,      /* [R, D] */
    const float* d_worker_deltas,   /* [M_workers, R, D] tangent vectors */
    float* d_merged_poles_out,      /* [R, D] */
    int M_workers,
    int R,
    int D,
    float ridge_gram,
    cudaStream_t stream = 0
);

/* Internal diagnostic for verifying O(1) macro-cycle transient sequence workspace in tests */
size_t scar_titan_cuda_seq_arena_bytes(const ScarTitanCudaEngine* eng);

#endif /* SCAR_CUDA_COMMON_CUH */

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

/* Thread-safe relaxed-cached boolean environment flag probe (zero repeated getenv in hot paths) */
static inline int scar_cuda_env_flag_cached(const char* name, int* cache_slot) {
    int v = __atomic_load_n(cache_slot, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char* env = name ? getenv(name) : nullptr;
    v = (env != nullptr && env[0] != '\0' && env[0] != '0') ? 1 : 0;
    __atomic_store_n(cache_slot, v, __ATOMIC_RELAXED);
    return v;
}

static inline int scar_cuda_verbose_err_enabled(void) {
    static int s_cached = -1;
    return scar_cuda_env_flag_cached("SCAR_CUDA_VERBOSE_ERR", &s_cached);
}

/* Overflow-safe 64B-aligned linear device-arena offset builder (shared across forward/train/GJ/Sinkhorn) */
struct ScarCudaArenaBuilder {
    size_t off;
    bool   ovf;

    ScarCudaArenaBuilder() : off(0u), ovf(false) {}

    inline size_t mul_sz(size_t a, size_t b) {
        size_t res = 0u;
        if (scar_checked_mul_sz(a, b, &res) != 0) {
            ovf = true;
            return 0u;
        }
        return res;
    }

    inline size_t add_sz(size_t a, size_t b) {
        if (b > SIZE_MAX - a) {
            ovf = true;
            return 0u;
        }
        return a + b;
    }

    inline size_t push_bytes(size_t nb) {
        size_t req = (nb > 0u) ? nb : 64u;
        if (req > SIZE_MAX - 63u) {
            ovf = true;
            return 0u;
        }
        size_t aligned = SCAR_ALIGN64(req);
        if (aligned > SIZE_MAX - off) {
            ovf = true;
            return 0u;
        }
        size_t o = off;
        off += aligned;
        return o;
    }
};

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
#define SCAR_VORONOI_DELTA_4BIT         0.0625f
#define SCAR_VORONOI_DELTA_8BIT         (SCAR_VORONOI_DELTA_4BIT / 16.0f)

/* Dekker 2-slice FP16 split, E8 radial/subunit & Riemannian Muon compile-time constants */
#define SCAR_DEKKER_FP16_SPLIT_SCALE        2048.0f             /* 2^11 */
#define SCAR_DEKKER_FP16_INV_SCALE          (1.0f / 2048.0f)    /* 2^-11 */
#define SCAR_DEKKER_FP16_INV_SCALE_SQ       (1.0f / 4194304.0f) /* 2^-22 */
#define SCAR_DEKKER_FAST_AMAX_HI_F32        16.0f               /* Normal-range upper bound: 0-overflow persistent FP32 WMMA */
#define SCAR_DEKKER_FAST_AMAX_LO_F32        1.0e-3f             /* Normal-range lower bound: > 2^-14 FP16 subnormal floor */
#define SCAR_FAST_SCAR_AP_SEED              0xA9F16000ULL       /* Deterministic harmonic seed for UVV(8,16) ap_f16 frame */
#define SCAR_UVV_SPLITK_MIN_TOKENS          4096                /* Split-K activation threshold for tall-K gradient GEMMs */
#define SCAR_UVV_SPLITK_MAX_PARTS           16                  /* Maximum Split-K gridDim.z partitions */
#define SCAR_UVV_SPLITK_TARGET_CTAS         512                 /* Target total CTAs across A100/H100 SMs for Split-K */
#define SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART 1024                /* Minimum tokens per Split-K partition */
#define SCAR_E8_SUBUNIT_NORM_SQ_THRESH      0.25
#define SCAR_E8_RADIAL_BLK8_ACT_EPS     1e-10
#define SCAR_E8_RADIAL_RMS_CEIL         1.15
#define SCAR_MUON_NS_A                  3.4445f
#define SCAR_MUON_NS_B                  (-4.7750f)
#define SCAR_MUON_NS_C                  2.0315f
#define SCAR_MUON_NS_DEFAULT_STEPS      5
#define SCAR_MUON_DEFAULT_MOMENTUM      0.90f
#define SCAR_UVV_GRAD_PRESCALE_AMAX_F32 1.0e8f

SCAR_HD void scar_uvv_vernier_bounds(
    uint32_t vernier_bits,
    int homothetic_16_to_1,
    float* out_delta,
    int* out_lo,
    int* out_hi
) {
    if (vernier_bits == 4u) {
        if (out_delta) *out_delta = SCAR_VORONOI_DELTA_4BIT;
        if (out_lo)    *out_lo    = SCAR_UVV_Q4_LO;
        if (out_hi)    *out_hi    = SCAR_UVV_Q4_HI;
    } else if (vernier_bits == 8u) {
        if (out_delta) *out_delta = SCAR_VORONOI_DELTA_8BIT;
        if (out_lo)    *out_lo    = SCAR_UVV_Q8_LO;
        if (out_hi)    *out_hi    = homothetic_16_to_1 ? SCAR_UVV_Q8_HI_HOMOTHETIC : SCAR_UVV_Q8_HI_FULL;
    } else {
        if (out_delta) *out_delta = 0.0f;
        if (out_lo)    *out_lo    = 0;
        if (out_hi)    *out_hi    = 0;
    }
}

SCAR_HD void scar_uvv_mom_bounds(
    uint32_t bits,
    float* out_q_div,
    int* out_lo,
    int* out_hi
) {
    if (bits == 4u) {
        if (out_q_div) *out_q_div = (float)SCAR_UVV_Q4_HI;
        if (out_lo)    *out_lo    = SCAR_UVV_Q4_LO;
        if (out_hi)    *out_hi    = SCAR_UVV_Q4_HI;
    } else {
        if (out_q_div) *out_q_div = (float)SCAR_UVV_Q8_HI_FULL;
        if (out_lo)    *out_lo    = -SCAR_UVV_Q8_HI_FULL;
        if (out_hi)    *out_hi    = SCAR_UVV_Q8_HI_FULL;
    }
}

/* Strict < 4.5 MiB Streaming Tile Cap (rows * max I <= 4096 -> <= 1.0 MiB/buf) */
#define SCAR_MAX_STREAM_WORKSPACE_BYTES (4ULL * 1024ULL * 1024ULL + 512ULL * 1024ULL)

/* Single-source CUDA atomicAdd gradient overflow guard fractions (frac * FLT_MAX / denom) */
#define SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_F64     0.02
#define SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64 0.05
#define SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_HI_F64  0.25

SCAR_DEV double scar_dev_atomic_grad_cap_f64(double denom, double frac = 0.0) {
    const double safe_frac = (scar_isfinite_f64(frac) && frac > 0.0)
        ? fmin(frac, 0.5)
        : SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_F64;
    const double base_cap = safe_frac * (double)FLT_MAX;
    if (!scar_isfinite_f64(denom)) return (denom > 0.0) ? 0.0 : base_cap;
    if (!(denom > 1.0)) return base_cap;
    double cap = base_cap / denom;
    return scar_isfinite_f64(cap) ? cap : base_cap;
}

/* ============================================================================
 * 1. Device-Side Bit-Exact IEEE-754 2^E & Warp Reductions
 * ============================================================================ */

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

SCAR_DEV double scar_dev_pow2_clamped_f64(int exp2) {
    return (exp2 == 0) ? 1.0 : scar_pow2_clamped_f64(exp2);
}

SCAR_DEV float scar_dev_scale_2step(float x, int total_exp) {
    float s = scar_dev_sanitize(x);
    if (s == 0.0f) return 0.0f;
    return scar_dev_clamp_f64_to_f32((double)s * scar_dev_pow2_clamped_f64(total_exp));
}

/* Zero-Sync UVA host validator accepting only device or managed pointers (clears sticky CUDA error). */
static inline bool scar_cuda_ptr_is_device_or_managed(const void* ptr) {
    if (ptr == nullptr) return false;
    cudaPointerAttributes attr;
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged);
}

/* Zero-Sync UVA + power-of-2 alignment validator preventing sticky cudaErrorMisalignedAddress GPU traps. */
static inline bool scar_cuda_ptr_is_device_aligned(const void* ptr, size_t align) {
    if (align == 0u || (align & (align - 1u)) != 0u) return false;
    if (!scar_cuda_ptr_is_device_or_managed(ptr)) return false;
    return (((uintptr_t)ptr & (align - 1u)) == 0u);
}

/* Capped 1D CUDA grid-stride launch count (<= 65535 CTAs, portable across all compute capabilities). */
static inline uint32_t scar_cuda_grid1d_cap(size_t n) {
    if (n == 0u) return 0u;
    return (n < 65535u) ? static_cast<uint32_t>(n) : 65535u;
}

static inline int scar_uvv_compute_split_k(int N, int tiles_xy) {
    if (N < SCAR_UVV_SPLITK_MIN_TOKENS || tiles_xy <= 0 || tiles_xy >= SCAR_UVV_SPLITK_TARGET_CTAS) {
        return 1;
    }
    int want = (SCAR_UVV_SPLITK_TARGET_CTAS + tiles_xy - 1) / tiles_xy;
    int max_by_n = N / SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART;
    if (max_by_n < 1) max_by_n = 1;
    int split_k = (want < max_by_n) ? want : max_by_n;
    if (split_k > SCAR_UVV_SPLITK_MAX_PARTS) split_k = SCAR_UVV_SPLITK_MAX_PARTS;
    return (split_k < 1) ? 1 : split_k;
}

/* Single-source inverse ternary RMS threshold denominator: 1 / max(0.7 * dim^(-1/2), 1e-8) */
SCAR_DEV float scar_dev_ternary_inv_sigma_f32(uint32_t dim) {
    float sigma = (dim > 0u) ? (SCAR_TERNARY_THRESH_RMS_COEFF * rsqrtf((float)dim)) : 0.0f;
    return 1.0f / fmaxf(sigma, 1e-8f);
}

SCAR_DEV uint32_t scar_warp_reduce_sum_u32(uint32_t val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
    }
    return val;
}

SCAR_DEV float scar_warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
    }
    return val;
}

SCAR_DEV double scar_warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
    }
    return val;
}

SCAR_DEV float scar_warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        val = fmaxf(val, other);
    }
    return val;
}

SCAR_DEV double scar_warp_reduce_max_f64(double val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        double other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        val = fmax(val, other);
    }
    return val;
}

/* Exact IEEE-754 binary64 finiteness & unbiased exponent device wrappers (delegating to scar_math_2e.h) */
SCAR_DEV bool scar_dev_isfinite_f64(double x) {
    return scar_isfinite_f64(x) != 0;
}

SCAR_DEV int scar_dev_f64_exponent(double x) {
    return scar_f64_exponent(x);
}

/* Pure .shared state-space 128-thread (4-warp) cooperative FP64 reductions (0 generic SMEM pointers,
 * 0 tid==0 write-after-read hazards). Caller MUST invoke CTA-uniformly with blockDim.x == 128. */
SCAR_DEV double scar_dev_coop128_reduce_sum_f64(double val, int warp, int lane) {
    __shared__ double s_coop_sum_f64[4];
    val = scar_warp_reduce_sum_f64(val);
    if (lane == 0) s_coop_sum_f64[warp] = val;
    __syncthreads();
    double total = s_coop_sum_f64[0] + s_coop_sum_f64[1] + s_coop_sum_f64[2] + s_coop_sum_f64[3];
    __syncthreads();
    return scar_isfinite_f64(total) ? total : 0.0;
}

SCAR_DEV double scar_dev_coop128_reduce_amax_f64(double val, int warp, int lane) {
    __shared__ double s_coop_amax_f64[4];
    if (!scar_isfinite_f64(val) || val < 0.0) val = 0.0;
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop_amax_f64[warp] = val;
    __syncthreads();
    double m01 = fmax(s_coop_amax_f64[0], s_coop_amax_f64[1]);
    double m23 = fmax(s_coop_amax_f64[2], s_coop_amax_f64[3]);
    double gm  = fmax(m01, m23);
    __syncthreads();
    return (scar_isfinite_f64(gm) && gm > 0.0) ? gm : 0.0;
}

/* Signed 128-thread (4-warp) FP64 max for Sinkhorn / Tsallis (does NOT clamp negative values to 0.0!) */
SCAR_DEV double scar_dev_coop128_reduce_max_f64(double val, int warp, int lane) {
    __shared__ double s_coop_smax_f64[4];
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop_smax_f64[warp] = val;
    __syncthreads();
    double m01 = fmax(s_coop_smax_f64[0], s_coop_smax_f64[1]);
    double m23 = fmax(s_coop_smax_f64[2], s_coop_smax_f64[3]);
    double gm  = fmax(m01, m23);
    __syncthreads();
    return gm;
}

SCAR_DEV float scar_dev_coop128_reduce_sum_f32(float val, int warp, int lane) {
    __shared__ float s_coop128_sum_f32[4];
    val = scar_warp_reduce_sum(val);
    if (lane == 0) s_coop128_sum_f32[warp] = val;
    __syncthreads();
    float total = (s_coop128_sum_f32[0] + s_coop128_sum_f32[1])
                + (s_coop128_sum_f32[2] + s_coop128_sum_f32[3]);
    __syncthreads();
    return scar_dev_sanitize(total);
}

SCAR_DEV float scar_dev_coop128_reduce_max_f32(float val, int warp, int lane) {
    __shared__ float s_coop128_smax_f32[4];
    val = scar_warp_reduce_max(val);
    if (lane == 0) s_coop128_smax_f32[warp] = val;
    __syncthreads();
    float m01 = fmaxf(s_coop128_smax_f32[0], s_coop128_smax_f32[1]);
    float m23 = fmaxf(s_coop128_smax_f32[2], s_coop128_smax_f32[3]);
    float gm  = fmaxf(m01, m23);
    __syncthreads();
    return gm;
}

SCAR_DEV float scar_dev_coop128_reduce_amax_f32(float val, int warp, int lane) {
    __shared__ float s_coop_amax_f32[4];
    float s = scar_dev_sanitize(val);
    if (s < 0.0f) s = 0.0f;
    s = scar_warp_reduce_max(s);
    if (lane == 0) s_coop_amax_f32[warp] = s;
    __syncthreads();
    float m01 = fmaxf(s_coop_amax_f32[0], s_coop_amax_f32[1]);
    float m23 = fmaxf(s_coop_amax_f32[2], s_coop_amax_f32[3]);
    float gm  = fmaxf(m01, m23);
    __syncthreads();
    return gm;
}

/* Pure .shared 64-thread (2-warp) cooperative reductions */
SCAR_DEV double scar_dev_coop64_reduce_sum_f64(double val, int warp, int lane) {
    __shared__ double s_coop64_sum_f64[2];
    val = scar_warp_reduce_sum_f64(val);
    if (lane == 0) s_coop64_sum_f64[warp] = val;
    __syncthreads();
    double total = s_coop64_sum_f64[0] + s_coop64_sum_f64[1];
    __syncthreads();
    return scar_isfinite_f64(total) ? total : 0.0;
}

SCAR_DEV double scar_dev_coop64_reduce_amax_f64(double val, int warp, int lane) {
    __shared__ double s_coop64_amax_f64[2];
    if (!scar_isfinite_f64(val) || val < 0.0) val = 0.0;
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop64_amax_f64[warp] = val;
    __syncthreads();
    double gm = fmax(s_coop64_amax_f64[0], s_coop64_amax_f64[1]);
    __syncthreads();
    return (scar_isfinite_f64(gm) && gm > 0.0) ? gm : 0.0;
}

SCAR_DEV double scar_dev_coop64_reduce_max_f64(double val, int warp, int lane) {
    __shared__ double s_coop64_smax_f64[2];
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop64_smax_f64[warp] = val;
    __syncthreads();
    double gm = fmax(s_coop64_smax_f64[0], s_coop64_smax_f64[1]);
    __syncthreads();
    return gm;
}

SCAR_DEV float scar_dev_coop64_reduce_sum_f32(float val, int warp, int lane) {
    __shared__ float s_coop64_sum_f32[2];
    val = scar_warp_reduce_sum(val);
    if (lane == 0) s_coop64_sum_f32[warp] = val;
    __syncthreads();
    float total = s_coop64_sum_f32[0] + s_coop64_sum_f32[1];
    __syncthreads();
    return scar_dev_sanitize(total);
}

SCAR_DEV float scar_dev_coop64_reduce_amax_f32(float val, int warp, int lane) {
    __shared__ float s_coop64_amax_f32[2];
    float s = scar_dev_sanitize(val);
    if (s < 0.0f) s = 0.0f;
    s = scar_warp_reduce_max(s);
    if (lane == 0) s_coop64_amax_f32[warp] = s;
    __syncthreads();
    float gm = fmaxf(s_coop64_amax_f32[0], s_coop64_amax_f32[1]);
    __syncthreads();
    return gm;
}

/* Pure .shared 256-thread (8-warp) cooperative reductions */
SCAR_DEV double scar_dev_coop256_reduce_sum_f64(double val, int warp, int lane) {
    __shared__ double s_coop256_sum_f64[8];
    val = scar_warp_reduce_sum_f64(val);
    if (lane == 0) s_coop256_sum_f64[warp] = val;
    __syncthreads();
    double total = (s_coop256_sum_f64[0] + s_coop256_sum_f64[1])
                 + (s_coop256_sum_f64[2] + s_coop256_sum_f64[3])
                 + (s_coop256_sum_f64[4] + s_coop256_sum_f64[5])
                 + (s_coop256_sum_f64[6] + s_coop256_sum_f64[7]);
    __syncthreads();
    return scar_isfinite_f64(total) ? total : 0.0;
}

SCAR_DEV double scar_dev_coop256_reduce_max_f64(double val, int warp, int lane) {
    __shared__ double s_coop256_smax_f64[8];
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop256_smax_f64[warp] = val;
    __syncthreads();
    double m0 = fmax(s_coop256_smax_f64[0], s_coop256_smax_f64[1]);
    double m1 = fmax(s_coop256_smax_f64[2], s_coop256_smax_f64[3]);
    double m2 = fmax(s_coop256_smax_f64[4], s_coop256_smax_f64[5]);
    double m3 = fmax(s_coop256_smax_f64[6], s_coop256_smax_f64[7]);
    double m01 = fmax(m0, m1);
    double m23 = fmax(m2, m3);
    double gm  = fmax(m01, m23);
    __syncthreads();
    return gm;
}

SCAR_DEV double scar_dev_coop256_reduce_amax_f64(double val, int warp, int lane) {
    __shared__ double s_coop256_amax_f64[8];
    if (!scar_isfinite_f64(val) || val < 0.0) val = 0.0;
    val = scar_warp_reduce_max_f64(val);
    if (lane == 0) s_coop256_amax_f64[warp] = val;
    __syncthreads();
    double m0 = fmax(s_coop256_amax_f64[0], s_coop256_amax_f64[1]);
    double m1 = fmax(s_coop256_amax_f64[2], s_coop256_amax_f64[3]);
    double m2 = fmax(s_coop256_amax_f64[4], s_coop256_amax_f64[5]);
    double m3 = fmax(s_coop256_amax_f64[6], s_coop256_amax_f64[7]);
    double m01 = fmax(m0, m1);
    double m23 = fmax(m2, m3);
    double gm  = fmax(m01, m23);
    __syncthreads();
    return (scar_isfinite_f64(gm) && gm > 0.0) ? gm : 0.0;
}

SCAR_DEV float scar_dev_coop256_reduce_sum_f32(float val, int warp, int lane) {
    __shared__ float s_coop256_sum_f32[8];
    val = scar_warp_reduce_sum(val);
    if (lane == 0) s_coop256_sum_f32[warp] = val;
    __syncthreads();
    float total = (s_coop256_sum_f32[0] + s_coop256_sum_f32[1])
                + (s_coop256_sum_f32[2] + s_coop256_sum_f32[3])
                + (s_coop256_sum_f32[4] + s_coop256_sum_f32[5])
                + (s_coop256_sum_f32[6] + s_coop256_sum_f32[7]);
    __syncthreads();
    return scar_dev_sanitize(total);
}

SCAR_DEV float scar_dev_coop256_reduce_max_f32(float val, int warp, int lane) {
    __shared__ float s_coop256_smax_f32[8];
    val = scar_warp_reduce_max(val);
    if (lane == 0) s_coop256_smax_f32[warp] = val;
    __syncthreads();
    float m0 = fmaxf(fmaxf(s_coop256_smax_f32[0], s_coop256_smax_f32[1]),
                     fmaxf(s_coop256_smax_f32[2], s_coop256_smax_f32[3]));
    float m1 = fmaxf(fmaxf(s_coop256_smax_f32[4], s_coop256_smax_f32[5]),
                     fmaxf(s_coop256_smax_f32[6], s_coop256_smax_f32[7]));
    float gm = fmaxf(m0, m1);
    __syncthreads();
    return gm;
}

SCAR_DEV float scar_dev_coop256_reduce_amax_f32(float val, int warp, int lane) {
    __shared__ float s_coop256_amax_f32[8];
    float s = scar_dev_sanitize(val);
    if (s < 0.0f) s = 0.0f;
    s = scar_warp_reduce_max(s);
    if (lane == 0) s_coop256_amax_f32[warp] = s;
    __syncthreads();
    float m0 = fmaxf(fmaxf(s_coop256_amax_f32[0], s_coop256_amax_f32[1]),
                     fmaxf(s_coop256_amax_f32[2], s_coop256_amax_f32[3]));
    float m1 = fmaxf(fmaxf(s_coop256_amax_f32[4], s_coop256_amax_f32[5]),
                     fmaxf(s_coop256_amax_f32[6], s_coop256_amax_f32[7]));
    float gm = fmaxf(m0, m1);
    __syncthreads();
    return gm;
}

/* Single-source safe cosine from <q_unit, k> and ||k||_2^2 (always divides by ||k||_2 — matches C99/Metal/GJ!) */
SCAR_DEV float scar_dev_safe_cos_from_dots_f64(double dp, double k_norm_sq) {
    double inv_n = scar_unit_inv_norm_f64(k_norm_sq);
    if (inv_n == 0.0) return 0.0f;
    double c = dp * inv_n;
    if (!scar_isfinite_f64(c)) return 0.0f;
    if (c < -1.0) c = -1.0;
    if (c >  1.0) c =  1.0;
    return (float)c;
}

/* UB-free clamped float-to-int quantizer (guards against |val| > INT_MAX / NaN PTX cvt UB) */
SCAR_DEV int scar_dev_quant_clamped_rn(float val, int lo, int hi) {
    float c = scar_dev_clamp_finite(val, (float)lo, (float)hi);
    int q = __float2int_rn(c);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

/* Single-source joint 4-bit E8 + Vernier Min-MSE search (exact FP64 remainder + 0-ULP prev_code hysteresis!) */
SCAR_DEV uint8_t scar_dev_uvv_joint_e8_vernier4_min_mse(
    const float w8[8],
    uint8_t cur_code,
    const float lut_e8_256x8[256][8]
) {
    const double inv_d4 = 1.0 / (double)SCAR_VORONOI_DELTA_4BIT;
    uint8_t best_code = cur_code;
    double best_d2 = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double rem_k = (double)w8[k] - (double)lut_e8_256x8[cur_code][k];
        int qk = scar_dev_quant_clamped_rn(
            scar_dev_clamp_f64_to_f32(rem_k * inv_d4), SCAR_UVV_Q4_LO, SCAR_UVV_Q4_HI
        );
        double err_k = rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
        best_d2 += err_k * err_k;
    }
    if (best_d2 > 1e-12) {
        #pragma unroll 1
        for (int cand = 0; cand < 256; ++cand) {
            double d2 = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                double rem_k = (double)w8[k] - (double)lut_e8_256x8[cand][k];
                int qk = scar_dev_quant_clamped_rn(
                    scar_dev_clamp_f64_to_f32(rem_k * inv_d4), SCAR_UVV_Q4_LO, SCAR_UVV_Q4_HI
                );
                double err_k = rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
                d2 += err_k * err_k;
            }
            if (d2 + 1e-12 < best_d2) {
                best_d2 = d2;
                best_code = (uint8_t)cand;
            }
        }
    }
    return best_code;
}

/* Cooperative 128-thread 2-pass FP64 MGS2 row orthonormalization + deterministic multi-candidate fallback.
 * Force-inlined with pure .shared reductions (0 generic SMEM pointers, non-__restrict__ mat_base) and
 * #pragma unroll 1 on every loop to guarantee exact sm_75..sm_120 -O3 SASS without aliasing or hoisting. */
SCAR_DEV void scar_dev_coop128_mgs2_row_orthonormalize_f32(
    float* mat_base,   /* [8, D] — intentionally non-__restrict__ because ul and up alias mat_base */
    int row_idx,       /* l in [0..7] */
    uint32_t D,
    int tid,
    int warp,
    int lane
) {
    if (D == 0u) return;
    float* ul = mat_base + (size_t)row_idx * (size_t)D;

    /* Per-row 2^E Sterbenz-Dekker pre-equilibration into [-2, +2] BEFORE 2-pass MGS2
     * (matches scar_lean_mgs2_orthonormalize_rows8_f64): prevents +-FLT_MAX orthogonality
     * breakdown and 1e-20f/1e-42f false collinearity wipe. */
    double amax_loc = 0.0;
    #pragma unroll 1
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double av = fabs((double)scar_dev_sanitize(ul[d]));
        if (av > amax_loc) amax_loc = av;
    }
    double amax_row = scar_dev_coop128_reduce_amax_f64(amax_loc, warp, lane);

    double init_n2_loc = 0.0;
    if (amax_row > 0.0) {
        int e_sc = scar_dev_f64_exponent(amax_row);
        double sc = scar_pow2_exact_f64(-e_sc);
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
            float v_eq = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(ul[d]) * sc);
            ul[d] = v_eq;
            init_n2_loc += (double)v_eq * (double)v_eq;
        }
    } else {
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
            ul[d] = 0.0f;
        }
    }
    double init_n2 = scar_dev_coop128_reduce_sum_f64(init_n2_loc, warp, lane);
    if (!(init_n2 > 0.0)) init_n2 = 0.0;

    /* 2-pass FP64 Modified Gram-Schmidt against prior rows 0 .. row_idx - 1 */
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll 1
        for (int prev = 0; prev < row_idx; ++prev) {
            const float* up = mat_base + (size_t)prev * (size_t)D;
            double dp = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                dp += (double)scar_dev_sanitize(ul[d]) * (double)scar_dev_sanitize(up[d]);
            }
            double proj = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                ul[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(ul[d]) - proj * (double)scar_dev_sanitize(up[d]));
            }
            __syncthreads();
        }
    }

    double n2 = 0.0;
    #pragma unroll 1
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double v = (double)scar_dev_sanitize(ul[d]);
        n2 += v * v;
    }
    double tot = scar_dev_coop128_reduce_sum_f64(n2, warp, lane);
    if (!(tot > 0.0)) tot = 0.0;

    /* Deterministic multi-candidate collinear fallback (at least one e_{(l+cand)%D} is non-collinear with l prior rows!). */
    double ortho_floor = (SCAR_MGS2_ORTHO_FLOOR_SQ_F64 * init_n2 > SCAR_MGS2_ORTHO_FLOOR_SQ_F64)
                       ? (SCAR_MGS2_ORTHO_FLOOR_SQ_F64 * init_n2)
                       : SCAR_MGS2_ORTHO_FLOOR_SQ_F64;
    if (!(tot > ortho_floor)) {
        #pragma unroll 1
        for (int cand = 0; cand <= row_idx; ++cand) {
            uint32_t seed_idx = (uint32_t)(row_idx + cand) % D;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                ul[d] = (d == seed_idx) ? 1.0f : 0.0f;
            }
            __syncthreads();
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                #pragma unroll 1
                for (int prev = 0; prev < row_idx; ++prev) {
                    const float* up = mat_base + (size_t)prev * (size_t)D;
                    double dp = 0.0;
                    #pragma unroll 1
                    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                        dp += (double)ul[d] * (double)scar_dev_sanitize(up[d]);
                    }
                    double proj = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
                    #pragma unroll 1
                    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                        ul[d] = scar_dev_clamp_f64_to_f32((double)ul[d] - proj * (double)scar_dev_sanitize(up[d]));
                    }
                    __syncthreads();
                }
            }
            n2 = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                double v = (double)ul[d];
                n2 += v * v;
            }
            tot = scar_dev_coop128_reduce_sum_f64(n2, warp, lane);
            if (!(tot > 0.0)) tot = 0.0;
            if (tot > SCAR_MGS2_ORTHO_FLOOR_SQ_F64) break;
        }
    }

    double inv_n = scar_unit_inv_norm_f64(tot);
    #pragma unroll 1
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        ul[d] = scar_dev_clamp_f64_to_f32((double)ul[d] * inv_n);
    }
    __syncthreads();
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
 *     precision across [1e-42, +-FLT_MAX] with 22.70 KiB SMEM (23,248 B < 48 KiB, 16B-aligned).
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
    uint32_t              ext_warp[4]; /* per-warp extreme flag (lane 0 writes via __ballot_sync, 0 WAW/WAR!) */
};

/* Single-source 2^E fast/extreme row scaling policy for Dekker-WMMA packers.
 * Returns 1 if amax fell outside [SCAR_DEKKER_FAST_AMAX_LO_F32, HI_F32], else 0. */
SCAR_DEV int scar_dev_dekker_row_scale_2e(
    float amax,
    float* out_s1,
    float* out_s2,
    int* out_e_r,
    int* out_is_z,
    int* out_is_fast
) {
    int is_z = (amax == 0.0f) ? 1 : 0;
    int is_fast = is_z || (amax >= SCAR_DEKKER_FAST_AMAX_LO_F32 && amax <= SCAR_DEKKER_FAST_AMAX_HI_F32);
    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_r = 0;
    if (!is_fast) {
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_r, &is_z);
    }
    *out_s1 = s1;
    *out_s2 = s2;
    *out_e_r = is_z ? 0 : e_r;
    *out_is_z = is_z;
    *out_is_fast = is_fast;
    return is_fast ? 0 : 1;
}

/* Single-source 2-slice FP16 Dekker split: vs ≈ hi + lo * 2^-11 (exact 22-bit mantissa) */
SCAR_DEV void scar_dev_dekker_split_f32_to_u16(float vs, uint16_t* out_hi, uint16_t* out_lo) {
    __half hi = __float2half_rn(vs);
    float rem = vs - __half2float(hi);
    __half lo = __float2half_rn(rem * SCAR_DEKKER_FP16_SPLIT_SCALE);
    *out_hi = __half_as_ushort(hi);
    *out_lo = __half_as_ushort(lo);
}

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

/* Returns 1 if row r required non-trivial 2^E scaling (outside [SCAR_DEKKER_FAST_AMAX_LO_F32, HI_F32]), else 0. */
SCAR_DEV int scar_dev_dekker_pack_reg16(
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

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1;
    int is_ext = scar_dev_dekker_row_scale_2e(amax, &s1, &s2, &e_r, &is_z, &is_fast);
    if (sub == 0) {
        s_exp[r]  = (int16_t)e_r;
        s_zero[r] = (uint8_t)is_z;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float vs = is_z ? 0.0f : (is_fast ? vals16[j] : ((vals16[j] * s1) * s2));
        uint16_t h_u = 0u, l_u = 0u;
        scar_dev_dekker_split_f32_to_u16(vs, &h_u, &l_u);
        int col = j * 4 + sub;
        u_slot.h.hi[r][col] = h_u;
        u_slot.h.lo[r][col] = l_u;
    }
    return is_ext;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* Single-source K=64 2-Slice FP16 Dekker-WMMA inner loop for 32x32 tiles
 * (SymmetricA=true computes A @ A^T reading sm.a for both operands with zero sm.b traffic!) */
template <bool IncludeLL, bool BExactHalf, bool SymmetricA = false>
SCAR_DEV void scar_dev_dekker_wmma_mma_32x32_k64(
    const ScarDekkerWmmaSmem32x32K64& sm,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_hh,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_mid,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_ll,
    int wm,
    int wn
) {
    using namespace nvcuda;
    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi;
        wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&sm.a.h.hi[wm][ks]), 72);
        wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&sm.a.h.lo[wm][ks]), 72);
        if constexpr (SymmetricA) {
            wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&sm.a.h.hi[wn][ks]), 72);
        } else {
            wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&sm.b.h.hi[wn][ks]), 72);
        }
        wmma::mma_sync(c_hh,  fa_hi, fb_hi, c_hh);
        wmma::mma_sync(c_mid, fa_lo, fb_hi, c_mid);
        if constexpr (!BExactHalf) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_lo;
            if constexpr (SymmetricA) {
                wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.a.h.lo[wn][ks]), 72);
            } else {
                wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.b.h.lo[wn][ks]), 72);
            }
            wmma::mma_sync(c_mid, fa_hi, fb_lo, c_mid);
            if constexpr (IncludeLL) {
                wmma::mma_sync(c_ll, fa_lo, fb_lo, c_ll);
            }
        }
    }
}
#endif

/* Single-source K=64 exact-2E tile flush into double acc8[8] (handles both WMMA & non-WMMA fallback) */
template <bool BExactHalf, bool SymmetricA = false>
SCAR_DEV void scar_dev_dekker_wmma_flush_32x32_k64_to_acc8(
    ScarDekkerWmmaSmem32x32K64& sm,
    double acc8[8],
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int warp = tid >> 5;
        int wm = (warp >> 1) * 16;
        int wn = (warp & 1) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_hh, c_mid, c_ll;
        wmma::fill_fragment(c_hh, 0.0f);
        wmma::fill_fragment(c_mid, 0.0f);
        if constexpr (!BExactHalf) {
            wmma::fill_fragment(c_ll, 0.0f);
        }
        scar_dev_dekker_wmma_mma_32x32_k64<!BExactHalf, BExactHalf, SymmetricA>(sm, c_hh, c_mid, c_ll, wm, wn);
        if constexpr (BExactHalf) {
            #pragma unroll
            for (int t = 0; t < c_hh.num_elements; ++t) {
                c_hh.x[t] = c_hh.x[t] + c_mid.x[t] * SCAR_DEKKER_FP16_INV_SCALE;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < c_hh.num_elements; ++t) {
                c_hh.x[t] = c_hh.x[t]
                          + c_mid.x[t] * SCAR_DEKKER_FP16_INV_SCALE
                          + c_ll.x[t] * SCAR_DEKKER_FP16_INV_SCALE_SQ;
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
                          + __half2float(__ushort_as_half(sm.a.h.lo[rm][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                float b_f = 0.0f;
                if constexpr (SymmetricA) {
                    b_f = __half2float(__ushort_as_half(sm.a.h.hi[cn][k]))
                        + __half2float(__ushort_as_half(sm.a.h.lo[cn][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                } else if constexpr (BExactHalf) {
                    b_f = __half2float(__ushort_as_half(sm.b.h.hi[cn][k]));
                } else {
                    b_f = __half2float(__ushort_as_half(sm.b.h.hi[cn][k]))
                        + __half2float(__ushort_as_half(sm.b.h.lo[cn][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                }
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
        int zb = SymmetricA ? (int)sm.zero_a[cn] : (BExactHalf ? 0 : (int)sm.zero_b[cn]);
        if (!sm.zero_a[rm] && !zb) {
            int eb = SymmetricA ? (int)sm.exp_a[cn] : (BExactHalf ? 0 : (int)sm.exp_b[cn]);
            int e_tot = (int)sm.exp_a[rm] + eb;
            acc8[u] += (double)scar_dev_sanitize(sm.c_tmp[rm][cn]) * scar_pow2_exact_f64(e_tot);
        }
    }
    __syncthreads();
}

/* Executes 1 K-tile (BK=64) after caller writes sm.a.f_stage[32][64] & sm.b.f_stage[32][64]
 * (or sm.b.h.hi[32][64] when b_is_exact_half != 0, e.g. 0.0-ULP Gosset E8 + Vernier;
 * SymmetricA=true computes A @ A^T reading only sm.a with full IncludeLL=true Dekker terms).
 * All __syncthreads() barriers inside are 100% CTA-uniform across 128 threads. */
template <bool SymmetricA = false>
SCAR_DEV void scar_dev_dekker_wmma_step_32x32_k64(
    ScarDekkerWmmaSmem32x32K64& sm,
    double acc8[8],
    int tid,
    int b_is_exact_half
) {
    if constexpr (SymmetricA) {
        (void)b_is_exact_half;
        __syncthreads();
        float va[16];
        scar_dev_dekker_load_reg16(sm.a, va, tid);
        __syncthreads();
        (void)scar_dev_dekker_pack_reg16(sm.a, va, sm.exp_a, sm.zero_a, tid);
        __syncthreads();
        scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<false, true>(sm, acc8, tid);
    } else {
        __syncthreads();
        float va[16], vb[16];
        scar_dev_dekker_load_reg16(sm.a, va, tid);
        if (!b_is_exact_half) {
            scar_dev_dekker_load_reg16(sm.b, vb, tid);
        }
        __syncthreads();
        (void)scar_dev_dekker_pack_reg16(sm.a, va, sm.exp_a, sm.zero_a, tid);
        if (!b_is_exact_half) {
            (void)scar_dev_dekker_pack_reg16(sm.b, vb, sm.exp_b, sm.zero_b, tid);
        }
        __syncthreads();

        if (b_is_exact_half) {
            scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<true, false>(sm, acc8, tid);
        } else {
            scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<false, false>(sm, acc8, tid);
        }
    }
}

/* ============================================================================
 * 1C. Persistent-Accumulator 32x32x64 Dekker-WMMA (Zero per-K store_matrix_sync
 *     and zero per-K FP64 flush on normal tiles; 100% exact 2^E FP64 fallback on
 *     extreme tiles outside [1e-3, 16]). Used by Split-K UVV tile-grad GEMM.
 * ============================================================================ */

struct ScarDekkerWmmaAcc32x32 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_mid;
#endif
    double acc8[8];
};

SCAR_DEV void scar_dev_dekker_wmma_acc32x32_init(
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fill_fragment(acc.c_hh, 0.0f);
    nvcuda::wmma::fill_fragment(acc.c_mid, 0.0f);
#endif
    #pragma unroll
    for (int u = 0; u < 8; ++u) acc.acc8[u] = 0.0;
    if (tid < 4) sm.ext_warp[tid] = 0u;
    __syncthreads();
}

template <bool BExactHalf = false, bool SymmetricA = false>
SCAR_DEV void scar_dev_dekker_wmma_step_32x32_k64_persist(
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    int tid
) {
    __syncthreads();
    float va[16];
    scar_dev_dekker_load_reg16(sm.a, va, tid);
    float vb[16];
    if constexpr (!BExactHalf && !SymmetricA) {
        scar_dev_dekker_load_reg16(sm.b, vb, tid);
    }
    __syncthreads();
    int ext_a = scar_dev_dekker_pack_reg16(sm.a, va, sm.exp_a, sm.zero_a, tid);
    int ext_b = 0;
    if constexpr (!BExactHalf && !SymmetricA) {
        ext_b = scar_dev_dekker_pack_reg16(sm.b, vb, sm.exp_b, sm.zero_b, tid);
    }
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, (ext_a | ext_b) != 0) != 0u) ? 1u : 0u;
    if ((tid & 31) == 0) sm.ext_warp[tid >> 5] = w_ext;
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int is_ext = (int)(sm.ext_warp[0] | sm.ext_warp[1] | sm.ext_warp[2] | sm.ext_warp[3]);
    if (!is_ext) {
        int warp = tid >> 5;
        int wm = (warp >> 1) * 16;
        int wn = (warp & 1) * 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> dummy_ll;
        scar_dev_dekker_wmma_mma_32x32_k64<false, BExactHalf, SymmetricA>(sm, acc.c_hh, acc.c_mid, dummy_ll, wm, wn);
        __syncthreads();
        return;
    }
#endif
    scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<BExactHalf, SymmetricA>(sm, acc.acc8, tid);
}

SCAR_DEV void scar_dev_dekker_wmma_acc32x32_finalize(
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int warp = tid >> 5;
        int wm = (warp >> 1) * 16;
        int wn = (warp & 1) * 16;
        #pragma unroll
        for (int t = 0; t < acc.c_hh.num_elements; ++t) {
            acc.c_hh.x[t] = acc.c_hh.x[t] + acc.c_mid.x[t] * SCAR_DEKKER_FP16_INV_SCALE;
        }
        wmma::store_matrix_sync(&sm.c_tmp[wm][wn], acc.c_hh, 36, wmma::mem_row_major);
    }
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        acc.acc8[u] += (double)scar_dev_sanitize(sm.c_tmp[rm][cn]);
    }
    __syncthreads();
#else
    (void)sm;
    (void)acc;
    (void)tid;
#endif
}

/* ============================================================================
 * 1D. High-Throughput 64x64x32 Persistent-WMMA Engine (32.22 KiB E8 / 37.41 KiB Full)
 *     Shared by E8 fwd/bwd_dxrot (BExactHalf=true) and UVV tile_grad GEMM (BExactHalf=false).
 *     - Direct register->SMEM packed half2 Dekker split (0 f_stage SMEM round-trip!)
 *     - 2 __syncthreads() per K=32 tile & 16-24 Tensor Core MMAs/warp/step on normal tiles
 *     - 100% exact 2^E fallback whenever any row in a tile falls outside [1e-3, 16]
 * ============================================================================ */

struct alignas(16) ScarDekkerWmmaSmem64x64K32E8 {
    union alignas(16) {
        struct {
            uint16_t a_hi[64][40];      /* 5,120 B (ldm=40, 16B aligned, bank-conflict-free) */
            uint16_t a_lo[64][40];      /* 5,120 B */
            uint16_t b_hi[64][40];      /* 5,120 B (0.0-ULP exact E8 + Vernier __half) */
        } ab;                           /* 15,360 B */
        float t_tmp[4][16][20];         /* 5,120 B (per-warp disjoint 16x16 scratch, ldm=20) */
    } u;
    float    c_acc[64][68];             /* 17,408 B (epilogue + rare exact-2E acc, ldm=68) */
    int16_t  exp_a[64];                 /* 128 B */
    uint8_t  zero_a[64];                /* 64 B */
    uint32_t ext_warp[4];               /* 16 B (per-warp extreme flag, 0 WAW/WAR race!) */
    int      has_exact;                 /* 4 B */
};

struct alignas(16) ScarDekkerWmmaSmem64x64K32Full {
    union alignas(16) {
        struct {
            uint16_t a_hi[64][40];      /* 5,120 B */
            uint16_t a_lo[64][40];      /* 5,120 B */
            uint16_t b_hi[64][40];      /* 5,120 B */
            uint16_t b_lo[64][40];      /* 5,120 B */
        } ab;                           /* 20,480 B */
        float t_tmp[4][16][20];         /* 5,120 B */
    } u;
    float    c_acc[64][68];             /* 17,408 B */
    int16_t  exp_a[64];                 /* 128 B */
    int16_t  exp_b[64];                 /* 128 B */
    uint8_t  zero_a[64];                /* 64 B */
    uint8_t  zero_b[64];                /* 64 B */
    uint32_t ext_warp[4];               /* 16 B */
    int      has_exact;                 /* 4 B */
};

struct ScarDekkerWmmaAcc64x64E8 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2][2];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2][2];
#endif
};

template <typename Smem64>
SCAR_DEV void scar_dev_dekker_wmma_64x64_init_common(
    Smem64& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            nvcuda::wmma::fill_fragment(acc.c_hh[mi][ni], 0.0f);
            nvcuda::wmma::fill_fragment(acc.c_lh[mi][ni], 0.0f);
        }
    }
#else
    (void)acc;
    #pragma unroll
    for (int u = 0; u < 32; ++u) {
        int idx = tid + u * 128;
        sm.c_acc[idx >> 6][idx & 63] = 0.0f;
    }
#endif
    if (tid < 4) sm.ext_warp[tid] = 0u;
    if (tid == 0) sm.has_exact = 0;
    __syncthreads();
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_e8_init(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    scar_dev_dekker_wmma_64x64_init_common(sm, acc, tid);
}

/* Single-source direct register->SMEM packed half2 64x32 Dekker packer (returns 1 if row needed 2^E scaling). */
SCAR_DEV int scar_dev_dekker_pack_64x32_slice_from_reg16(
    uint16_t dst_hi[64][40],
    uint16_t dst_lo[64][40],
    int16_t dst_exp[64],
    uint8_t dst_zero[64],
    const float vals16[16],
    int tid
) {
    int r = tid >> 1;
    int sub = tid & 1;
    int col0 = sub * 16;

    float sv[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sv[j] = scar_dev_sanitize(vals16[j]);
        float av = fabsf(sv[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1;
    int is_ext = scar_dev_dekker_row_scale_2e(amax, &s1, &s2, &e_r, &is_z, &is_fast);
    if (sub == 0) {
        dst_exp[r]  = (int16_t)e_r;
        dst_zero[r] = (uint8_t)is_z;
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v0 = is_z ? 0.0f : (is_fast ? sv[2 * j + 0] : ((sv[2 * j + 0] * s1) * s2));
        float v1 = is_z ? 0.0f : (is_fast ? sv[2 * j + 1] : ((sv[2 * j + 1] * s1) * s2));
        uint16_t h0 = 0u, l0 = 0u, h1 = 0u, l1 = 0u;
        scar_dev_dekker_split_f32_to_u16(v0, &h0, &l0);
        scar_dev_dekker_split_f32_to_u16(v1, &h1, &l1);
        *reinterpret_cast<uint32_t*>(&dst_hi[r][col0 + 2 * j]) = (uint32_t)h0 | ((uint32_t)h1 << 16);
        *reinterpret_cast<uint32_t*>(&dst_lo[r][col0 + 2 * j]) = (uint32_t)l0 | ((uint32_t)l1 << 16);
    }
    return is_ext;
}

/* Pack 16 contiguous sanitized floats of row r = (tid >> 1), half = (tid & 1)*16 directly
 * from registers into sm.u.ab.a_hi[r] & a_lo[r] via aligned uint32_t (__half2) stores. */
SCAR_DEV void scar_dev_dekker_pack_a64x32_from_reg16(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    const float vals16[16],
    int tid
) {
    int is_ext = scar_dev_dekker_pack_64x32_slice_from_reg16(
        sm.u.ab.a_hi, sm.u.ab.a_lo, sm.exp_a, sm.zero_a, vals16, tid
    );
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, is_ext != 0) != 0u) ? 1u : 0u;
    if ((tid & 31) == 0) sm.ext_warp[tid >> 5] = w_ext;
}

/* Pack BOTH A[64, 32] and B[64, 32] directly from registers into ScarDekkerWmmaSmem64x64K32Full. */
SCAR_DEV void scar_dev_dekker_pack_ab64x32_from_reg16(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    const float va16[16],
    const float vb16[16],
    int tid
) {
    int ext_a = scar_dev_dekker_pack_64x32_slice_from_reg16(
        sm.u.ab.a_hi, sm.u.ab.a_lo, sm.exp_a, sm.zero_a, va16, tid
    );
    int ext_b = scar_dev_dekker_pack_64x32_slice_from_reg16(
        sm.u.ab.b_hi, sm.u.ab.b_lo, sm.exp_b, sm.zero_b, vb16, tid
    );
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, (ext_a | ext_b) != 0) != 0u) ? 1u : 0u;
    if ((tid & 31) == 0) sm.ext_warp[tid >> 5] = w_ext;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* Single-source K=32 2x2 WMMA inner loop for 64x64 tiles (BExactHalf=true for E8, false for Full 2-slice Dekker) */
template <bool BExactHalf, typename Smem64>
SCAR_DEV void scar_dev_dekker_wmma_mma_64x64_k32(
    const Smem64& sm,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2][2],
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_mid[2][2],
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi[2], fa_lo[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            wmma::load_matrix_sync(fa_hi[mi], reinterpret_cast<const __half*>(&sm.u.ab.a_hi[wm_base + mi * 16][ks]), 40);
            wmma::load_matrix_sync(fa_lo[mi], reinterpret_cast<const __half*>(&sm.u.ab.a_lo[wm_base + mi * 16][ks]), 40);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::load_matrix_sync(fb_hi[ni], reinterpret_cast<const __half*>(&sm.u.ab.b_hi[wn_base + ni * 16][ks]), 40);
        }
        if constexpr (!BExactHalf) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_lo[2];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::load_matrix_sync(fb_lo[ni], reinterpret_cast<const __half*>(&sm.u.ab.b_lo[wn_base + ni * 16][ks]), 40);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    wmma::mma_sync(c_hh[mi][ni],  fa_hi[mi], fb_hi[ni], c_hh[mi][ni]);
                    wmma::mma_sync(c_mid[mi][ni], fa_lo[mi], fb_hi[ni], c_mid[mi][ni]);
                    wmma::mma_sync(c_mid[mi][ni], fa_hi[mi], fb_lo[ni], c_mid[mi][ni]);
                }
            }
        } else {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    wmma::mma_sync(c_hh[mi][ni],  fa_hi[mi], fb_hi[ni], c_hh[mi][ni]);
                    wmma::mma_sync(c_mid[mi][ni], fa_lo[mi], fb_hi[ni], c_mid[mi][ni]);
                }
            }
        }
    }
}

/* Single-source 2x2 fragment Dekker combine (c_hh + c_lh * 2^-11) + per-warp t_tmp merge into sm.c_acc
 * (shared by both 64x64 E8 exact-half and 64x64 Full 2-slice Dekker tiles!) */
template <bool ApplyRowExp, bool ApplyColExp, bool DirectStore, typename Smem64>
SCAR_DEV void scar_dev_dekker_wmma_merge_64x64_to_cacc(
    Smem64& sm,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2][2],
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2][2],
    int warp,
    int lane,
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int t = 0; t < c_hh[mi][ni].num_elements; ++t) {
                c_hh[mi][ni].x[t] = c_hh[mi][ni].x[t] + c_lh[mi][ni].x[t] * SCAR_DEKKER_FP16_INV_SCALE;
            }
            if constexpr (DirectStore) {
                wmma::store_matrix_sync(&sm.c_acc[wm_base + mi * 16][wn_base + ni * 16],
                                        c_hh[mi][ni], 68, wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync(&sm.u.t_tmp[warp][0][0], c_hh[mi][ni], 20, wmma::mem_row_major);
                __syncwarp(SCAR_FULL_WARP_MASK);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int idx = lane + u * 32;
                    int r = idx >> 4;
                    int c = idx & 15;
                    int rm = wm_base + mi * 16 + r;
                    int cn = wn_base + ni * 16 + c;
                    if constexpr (ApplyRowExp && ApplyColExp) {
                        if (!sm.zero_a[rm] && !sm.zero_b[cn]) {
                            double sc = scar_pow2_exact_f64((int)sm.exp_a[rm] + (int)sm.exp_b[cn]);
                            double add_d = (double)scar_dev_sanitize(sm.u.t_tmp[warp][r][c]) * sc;
                            sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + add_d);
                        }
                    } else if constexpr (ApplyRowExp) {
                        if (!sm.zero_a[rm]) {
                            double sc = scar_pow2_exact_f64((int)sm.exp_a[rm]);
                            double add_d = (double)scar_dev_sanitize(sm.u.t_tmp[warp][r][c]) * sc;
                            sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + add_d);
                        }
                    } else {
                        sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32(
                            (double)sm.c_acc[rm][cn] + (double)scar_dev_sanitize(sm.u.t_tmp[warp][r][c])
                        );
                    }
                }
                __syncwarp(SCAR_FULL_WARP_MASK);
            }
        }
    }
}
#endif

/* Single-source K=32 persistent 64x64 Dekker-WMMA step driver (shared by E8 exact-half & Full 2-slice tiles). */
template <bool BExactHalf, typename Smem64>
SCAR_DEV void scar_dev_dekker_wmma_step_64x64_k32_common(
    Smem64& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int is_ext = (int)(sm.ext_warp[0] | sm.ext_warp[1] | sm.ext_warp[2] | sm.ext_warp[3]);
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm_base = (warp >> 1) * 32;
        int wn_base = (warp & 1) * 32;

        if (!is_ext) {
            scar_dev_dekker_wmma_mma_64x64_k32<BExactHalf>(sm, acc.c_hh, acc.c_lh, wm_base, wn_base);
            __syncthreads();
            return;
        }

        if (!sm.has_exact) {
            #pragma unroll
            for (int u = 0; u < 32; ++u) {
                int idx = tid + u * 128;
                sm.c_acc[idx >> 6][idx & 63] = 0.0f;
            }
        }
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> t_hh[2][2], t_lh[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::fill_fragment(t_hh[mi][ni], 0.0f);
                wmma::fill_fragment(t_lh[mi][ni], 0.0f);
            }
        }
        scar_dev_dekker_wmma_mma_64x64_k32<BExactHalf>(sm, t_hh, t_lh, wm_base, wn_base);
        __syncthreads(); /* All 4 warps done reading sm.u.ab; safe to reuse union sm.u.t_tmp */

        scar_dev_dekker_wmma_merge_64x64_to_cacc<true, !BExactHalf, false>(sm, t_hh, t_lh, warp, lane, wm_base, wn_base);
        if (tid == 0) sm.has_exact = 1;
        __syncthreads();
    }
#else
    {
        (void)acc;
        #pragma unroll
        for (int u = 0; u < 32; ++u) {
            int idx = tid + u * 128;
            int rm = idx >> 6;
            int cn = idx & 63;
            bool skip = sm.zero_a[rm] != 0u;
            if constexpr (!BExactHalf) {
                if (sm.zero_b[cn] != 0u) skip = true;
            }
            if (!skip) {
                double sum = 0.0;
                for (int k = 0; k < 32; ++k) {
                    float a_f = __half2float(__ushort_as_half(sm.u.ab.a_hi[rm][k]))
                              + __half2float(__ushort_as_half(sm.u.ab.a_lo[rm][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                    float b_f = __half2float(__ushort_as_half(sm.u.ab.b_hi[cn][k]));
                    if constexpr (!BExactHalf) {
                        b_f += __half2float(__ushort_as_half(sm.u.ab.b_lo[cn][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                    }
                    sum += (double)a_f * (double)b_f;
                }
                int e_tot = (int)sm.exp_a[rm];
                if constexpr (!BExactHalf) e_tot += (int)sm.exp_b[cn];
                double sc = scar_pow2_exact_f64(e_tot);
                sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + sum * sc);
            }
        }
        if (tid == 0) sm.has_exact = 1;
        __syncthreads();
    }
#endif
}

/* Executes 1 K=32 step on 64x64 exact-half E8 tile after caller populates sm.u.ab.{a_hi,a_lo,b_hi}. */
SCAR_DEV void scar_dev_dekker_wmma_step_64x64_k32_e8(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    scar_dev_dekker_wmma_step_64x64_k32_common<true>(sm, acc, tid);
}

/* Single-source materialization of final 64x64 accumulated output matrix into sm.c_acc[64][64] (100% CTA-uniform). */
template <typename Smem64>
SCAR_DEV void scar_dev_dekker_wmma_64x64_finalize_common(
    Smem64& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm_base = (warp >> 1) * 32;
        int wn_base = (warp & 1) * 32;

        if (!sm.has_exact) {
            scar_dev_dekker_wmma_merge_64x64_to_cacc<false, false, true>(sm, acc.c_hh, acc.c_lh, warp, lane, wm_base, wn_base);
        } else {
            scar_dev_dekker_wmma_merge_64x64_to_cacc<false, false, false>(sm, acc.c_hh, acc.c_lh, warp, lane, wm_base, wn_base);
        }
        __syncthreads();
    }
#else
    (void)sm;
    (void)acc;
    (void)tid;
#endif
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_e8_finalize(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    scar_dev_dekker_wmma_64x64_finalize_common(sm, acc, tid);
}

/* Executes 1 K=32 step on 64x64 Full 2-Slice Dekker tile after caller packs A & B via scar_dev_dekker_pack_ab64x32_from_reg16. */
SCAR_DEV void scar_dev_dekker_wmma_step_64x64_k32_full(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    scar_dev_dekker_wmma_step_64x64_k32_common<false>(sm, acc, tid);
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_full_finalize(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
    scar_dev_dekker_wmma_64x64_finalize_common(sm, acc, tid);
}

/* ============================================================================
 * 1E. Reusable 32x64x32 Row-Major Dekker-WMMA Tile Engine (22.78 KiB SMEM < 48 KiB)
 *     Computes C[32, 64] = L[32, 32] @ R[32, 64] (no transpose of R; L packs once
 *     outside the column loop!). Shared by Newton-Schulz apply (B @ X) and
 *     Grouped 2-Bit MoS Backward (d_dot_a^T @ X and d_dot_a @ A_e).
 * ============================================================================ */

struct alignas(16) ScarDekkerWmmaSmem32x64K32 {
    uint16_t l_hi[32][40];      /* 2,560 B (L[32, 32] row-major, ldm=40) */
    uint16_t l_lo[32][40];      /* 2,560 B */
    uint16_t r_hi[32][72];      /* 4,608 B (R[32, 64] row-major, ldm=72) */
    uint16_t r_lo[32][72];      /* 4,608 B */
    float    c_out[32][68];     /* 8,704 B (output C[32, 64], ldm=68) */
    int16_t  exp_l[32];         /* 64 B */
    int16_t  exp_r[64];         /* 128 B */
    uint8_t  zero_l[32];        /* 32 B */
    uint8_t  zero_r[64];        /* 64 B */
};

/* Pack L[32, 32] row-major from caller's 8-float slice per thread (r = tid>>2, col = (tid&3) + j*4) into sm.l_{hi,lo}. */
SCAR_DEV void scar_dev_dekker_pack_l32x32_from_reg8(
    ScarDekkerWmmaSmem32x64K32& sm,
    const float vals8[8],
    int tid
) {
    int r = tid >> 2;
    int sub = tid & 3;
    float sv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sv[j] = scar_dev_sanitize(vals8[j]);
        float av = fabsf(sv[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1;
    (void)scar_dev_dekker_row_scale_2e(amax, &s1, &s2, &e_r, &is_z, &is_fast);
    if (sub == 0) {
        sm.exp_l[r]  = (int16_t)e_r;
        sm.zero_l[r] = (uint8_t)is_z;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vs = is_z ? 0.0f : (is_fast ? sv[j] : ((sv[j] * s1) * s2));
        uint16_t h_u = 0u, l_u = 0u;
        scar_dev_dekker_split_f32_to_u16(vs, &h_u, &l_u);
        int col = j * 4 + sub;
        sm.l_hi[r][col] = h_u;
        sm.l_lo[r][col] = l_u;
    }
    __syncthreads();
}

/* Pack R[32, 64] column-wise from caller's 16-float slice per thread (c = tid>>1, k = (tid&1)*16 + j) into sm.r_{hi,lo}. */
SCAR_DEV void scar_dev_dekker_pack_r32x64_from_reg16(
    ScarDekkerWmmaSmem32x64K32& sm,
    const float vals16[16],
    int tid
) {
    int c = tid >> 1;
    int sub = tid & 1;
    int k0 = sub * 16;
    float sv[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sv[j] = scar_dev_sanitize(vals16[j]);
        float av = fabsf(sv[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_c = 0, is_z = 1, is_fast = 1;
    (void)scar_dev_dekker_row_scale_2e(amax, &s1, &s2, &e_c, &is_z, &is_fast);
    if (sub == 0) {
        sm.exp_r[c]  = (int16_t)e_c;
        sm.zero_r[c] = (uint8_t)is_z;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float vs = is_z ? 0.0f : (is_fast ? sv[j] : ((sv[j] * s1) * s2));
        uint16_t h_u = 0u, l_u = 0u;
        scar_dev_dekker_split_f32_to_u16(vs, &h_u, &l_u);
        sm.r_hi[k0 + j][c] = h_u;
        sm.r_lo[k0 + j][c] = l_u;
    }
    __syncthreads();
}

/* Computes C[32, 64] = L[32, 32] @ R[32, 64] into sm.c_out[32][64] with exact 2^(exp_l+exp_r) unscale. */
template <bool RExactHalf = false>
SCAR_DEV void scar_dev_dekker_wmma_exec_32x64_k32(
    ScarDekkerWmmaSmem32x64K32& sm,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int warp = tid >> 5;
        int wm = (warp >> 1) * 16;
        int wn_base = (warp & 1) * 32;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_hh[2], c_mid[2];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::fill_fragment(c_hh[ni], 0.0f);
            wmma::fill_fragment(c_mid[ni], 0.0f);
        }
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
            wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&sm.l_hi[wm][ks]), 40);
            wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&sm.l_lo[wm][ks]), 40);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_hi;
                wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&sm.r_hi[ks][wn_base + ni * 16]), 72);
                wmma::mma_sync(c_hh[ni],  fa_hi, fb_hi, c_hh[ni]);
                wmma::mma_sync(c_mid[ni], fa_lo, fb_hi, c_mid[ni]);
                if constexpr (!RExactHalf) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_lo;
                    wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.r_lo[ks][wn_base + ni * 16]), 72);
                    wmma::mma_sync(c_mid[ni], fa_hi, fb_lo, c_mid[ni]);
                }
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int t = 0; t < c_hh[ni].num_elements; ++t) {
                c_hh[ni].x[t] = c_hh[ni].x[t] + c_mid[ni].x[t] * SCAR_DEKKER_FP16_INV_SCALE;
            }
            wmma::store_matrix_sync(&sm.c_out[wm][wn_base + ni * 16], c_hh[ni], 68, wmma::mem_row_major);
        }
    }
#else
    {
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 128;
            int rm = idx >> 6;
            int cn = idx & 63;
            double sum = 0.0;
            for (int k = 0; k < 32; ++k) {
                float a_f = __half2float(__ushort_as_half(sm.l_hi[rm][k]))
                          + __half2float(__ushort_as_half(sm.l_lo[rm][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                float b_f = RExactHalf
                                ? __half2float(__ushort_as_half(sm.r_hi[k][cn]))
                                : (__half2float(__ushort_as_half(sm.r_hi[k][cn]))
                                 + __half2float(__ushort_as_half(sm.r_lo[k][cn])) * SCAR_DEKKER_FP16_INV_SCALE);
                sum += (double)a_f * (double)b_f;
            }
            sm.c_out[rm][cn] = scar_dev_clamp_f64_to_f32(sum);
        }
    }
#endif
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 6;
        int cn = idx & 63;
        if (sm.zero_l[rm] || (!RExactHalf && sm.zero_r[cn])) {
            sm.c_out[rm][cn] = 0.0f;
        } else {
            int e_tot = (int)sm.exp_l[rm] + (RExactHalf ? 0 : (int)sm.exp_r[cn]);
            if (e_tot != 0) {
                sm.c_out[rm][cn] = scar_dev_clamp_f64_to_f32(
                    (double)scar_dev_sanitize(sm.c_out[rm][cn]) * scar_pow2_exact_f64(e_tot)
                );
            } else {
                sm.c_out[rm][cn] = scar_dev_sanitize(sm.c_out[rm][cn]);
            }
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

/* Single-source Rational C^1 Zero-STE Riemannian tangent pullback + Noble-8 QMC 2-bit ternary row updater.
 * Shared across MoS 2-bit experts (Threads=128) and E8 ternary scar rows (Threads=64) with pure .shared reductions. */
template <int Threads>
SCAR_DEV void scar_dev_apply_rational_c1_ternary_row_common(
    uint8_t* d_packed_row,          /* [(cols + 3) / 4] updated in-place or NULL */
    const uint8_t* d_packed_src,    /* [(cols + 3) / 4] read-only source (may alias d_packed_row) */
    float* d_latent_row,            /* [cols] optional continuous unit row or NULL */
    float* d_gtan_out,              /* [cols] optional Riemannian tangent grad (<g, w> == 0) or NULL */
    const float* d_grad_q,          /* [cols] exact gradient dL/d(psi_or_ternary) */
    int cols,
    float lr,
    float c1_tau,
    int tid,
    uint64_t qmc_seed,
    int qmc_row_id,
    int adaptive_step_cap
) {
    static_assert(Threads == 64 || Threads == 128, "Threads must be 64 or 128");
    if (cols <= 0) return;
    int warp = tid >> 5;
    int lane = tid & 31;

    auto coop_sum = [&](double v) -> double {
        if constexpr (Threads == 64) {
            return scar_dev_coop64_reduce_sum_f64(v, warp, lane);
        } else {
            return scar_dev_coop128_reduce_sum_f64(v, warp, lane);
        }
    };

    float inv_sigma = scar_dev_ternary_inv_sigma_f32((uint32_t)cols);

    double w_sq = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float wv = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        w_sq += (double)wv * (double)wv;
    }
    double inv_wn_d = scar_unit_inv_norm_f64(coop_sum(w_sq));
    double inv_wn_eff_d = (inv_wn_d > 0.0) ? inv_wn_d : 1.0;

    double dot_gw = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float w_raw = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)w_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (!d_latent_row && psi_p < SCAR_C1_PSI_PRIME_FLOOR) psi_p = SCAR_C1_PSI_PRIME_FLOOR;
        double gr_d = (double)scar_dev_sanitize(d_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        dot_gw += gr_d * (double)wc;
    }
    double f_dot_gw_d = coop_sum(dot_gw);

    double gtan_sq = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float w_raw = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)w_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (!d_latent_row && psi_p < SCAR_C1_PSI_PRIME_FLOOR) psi_p = SCAR_C1_PSI_PRIME_FLOOR;
        double gr_d = (double)scar_dev_sanitize(d_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        if (d_gtan_out) {
            d_gtan_out[c] = scar_dev_clamp_f64_to_f32(gt_d);
        }
        gtan_sq += gt_d * gt_d;
    }
    double gtan_sq_tot = coop_sum(gtan_sq);
    double g_nrm_d = (gtan_sq_tot > 0.0) ? sqrt(gtan_sq_tot) : 0.0;
    if (!(g_nrm_d > 1e-12) || !(scar_dev_sanitize(lr) > 0.0f) || !d_packed_row) {
        if (d_packed_row && d_packed_src && d_packed_row != d_packed_src) {
            int cols4 = (int)scar_ternary_row_bytes((uint32_t)cols);
            uint8_t trail_mask = scar_ternary_tail_mask((uint32_t)cols);
            for (int q = tid; q < cols4; q += Threads) {
                uint8_t b = d_packed_src[q];
                if (q == cols4 - 1) b &= trail_mask;
                d_packed_row[q] = b;
            }
        }
        __syncthreads();
        return;
    }

    float step_th = adaptive_step_cap
        ? (float)fmin(0.35 * (double)fminf(scar_dev_sanitize(lr), 2.0f),
                      2.5 * (double)fminf(scar_dev_sanitize(lr), 2.0f) * g_nrm_d)
        : fminf(scar_dev_sanitize(lr), 1.25f);
    float c_th = cosf(step_th);
    double s_th_d = (double)sinf(step_th) / g_nrm_d;

    double wnew_sq = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float w_raw = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)w_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
        if (!d_latent_row && psi_p < SCAR_C1_PSI_PRIME_FLOOR) psi_p = SCAR_C1_PSI_PRIME_FLOOR;
        double gr_d = (double)scar_dev_sanitize(d_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
        float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
        if (d_latent_row) d_latent_row[c] = wn;
        wnew_sq += (double)wn * (double)wn;
    }
    double wnew_sq_tot = coop_sum(wnew_sq);
    float rms = sqrtf(scar_dev_clamp_f64_to_f32(wnew_sq_tot / (double)cols));
    float thresh = SCAR_TERNARY_THRESH_RMS_COEFF * rms;

    int cols4 = (int)scar_ternary_row_bytes((uint32_t)cols);
    for (int q = tid; q < cols4; q += Threads) {
        int base = q << 2;
        int8_t t_q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base + j;
            if (c >= cols) {
                t_q[j] = 0;
                continue;
            }
            if (d_latent_row) {
                t_q[j] = scar_quantize_ternary_elem(d_latent_row[c], thresh);
            } else {
                float t_raw = scar_unpack_ternary_elem(d_packed_src, (size_t)c);
                float wc = (inv_wn_d > 0.0) ? (float)((double)t_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
                float psi_p = scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau);
                if (psi_p < SCAR_C1_PSI_PRIME_FLOOR) psi_p = SCAR_C1_PSI_PRIME_FLOOR;
                double gr_d = (double)scar_dev_sanitize(d_grad_q[c]) * (double)psi_p * (double)inv_sigma;
                double gt_d = (gr_d - f_dot_gw_d * (double)wc) * inv_wn_eff_d;
                float wn = scar_dev_clamp_f64_to_f32((double)c_th * (double)wc - s_th_d * gt_d);
                float delta = wn - wc;
                float u_qmc = fminf(fmaxf(scar_dev_noble8_kronecker_dither(qmc_seed, qmc_row_id, c) + 0.5f, SCAR_QMC_DITHER_LO), SCAR_QMC_DITHER_HI);
                if (t_raw == 0.0f) {
                    if (wn > thresh || (delta > 0.0f && delta > u_qmc * thresh)) {
                        t_q[j] = 1;
                    } else if (wn < -thresh || (delta < 0.0f && (-delta) > u_qmc * thresh)) {
                        t_q[j] = -1;
                    } else {
                        t_q[j] = 0;
                    }
                } else if (t_raw > 0.0f) {
                    float gap = fmaxf(wc - thresh, SCAR_TERNARY_GAP_MIN_RMS_COEFF * rms);
                    if (wn < -thresh) {
                        t_q[j] = -1;
                    } else if (wn < thresh || (delta < 0.0f && (-delta) > u_qmc * gap)) {
                        t_q[j] = 0;
                    } else {
                        t_q[j] = 1;
                    }
                } else {
                    float gap = fmaxf((-wc) - thresh, SCAR_TERNARY_GAP_MIN_RMS_COEFF * rms);
                    if (wn > thresh) {
                        t_q[j] = 1;
                    } else if (wn > -thresh || (delta > 0.0f && delta > u_qmc * gap)) {
                        t_q[j] = 0;
                    } else {
                        t_q[j] = -1;
                    }
                }
            }
        }
        d_packed_row[q] = scar_pack_ternary4(t_q[0], t_q[1], t_q[2], t_q[3]);
    }
    __syncthreads();
}

/* Biased signed 4-bit Vernier nibble in [-8 .. +7], 0x88 = (0, 0) */
SCAR_HD int8_t scar_unpack_s4_nibble(uint8_t byte_val, int odd_lane) {
    uint8_t nib = odd_lane ? ((byte_val >> 4) & 0x0Fu) : (byte_val & 0x0Fu);
    return (int8_t)((int)nib - 8);
}

SCAR_HD uint8_t scar_pack_s4_pair(int8_t q_even, int8_t q_odd) {
    int e = (int)q_even;
    int o = (int)q_odd;
    if (e < SCAR_UVV_Q4_LO) e = SCAR_UVV_Q4_LO;
    if (e > SCAR_UVV_Q4_HI) e = SCAR_UVV_Q4_HI;
    if (o < SCAR_UVV_Q4_LO) o = SCAR_UVV_Q4_LO;
    if (o > SCAR_UVV_Q4_HI) o = SCAR_UVV_Q4_HI;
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
    unsigned hi_mask = __ballot_sync(SCAR_FULL_WARP_MASK, fabsf(val) > SCAR_FWHT64_PRESCALE_THRESH_F32);
    if (lane == 0) smem64[tid64 >> 5] = (hi_mask != 0u) ? 1.0f : 0.0f;
    __syncthreads();
    bool prescale = (smem64[0] != 0.0f) || (smem64[1] != 0.0f);
    __syncthreads();
    if (prescale) {
        val *= SCAR_FWHT64_PRESCALE_DOWN; /* exact 2^{-6}: prevents sum overflow across 6 butterfly stages at +-FLT_MAX */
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
        val = fminf(fmaxf(val, -SCAR_FWHT64_CLAMP_PRE8_F32), SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP;
    } else {
        val *= SCAR_FWHT64_NORM_SCALE;
    }
    if (inverse) {
        val *= scar_dev_sanitize(rademacher_sign);
    }
    return scar_dev_sanitize(val);
}

/* Single-source 128T cooperative Behrens-Scharf oblique cleaner in pure .shared SMEM (Law 6 safe) */
SCAR_DEV void scar_dev_behrens_scharf_clean128_inplace(
    float* vec,
    const float* u_tilde,
    const float* u_jam,
    uint32_t dk,
    int tid,
    int warp,
    int lane
) {
    __shared__ double s_bs_proj8[SCAR_BEHRENS_RANK];
    #pragma unroll 1
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
        double dp = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            dp += (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d]) * (double)scar_dev_sanitize(vec[d]);
        }
        double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
        if (tid == 0) s_bs_proj8[k] = dp_tot;
        __syncthreads();
    }
    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        double vd = (double)scar_dev_sanitize(vec[d]);
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
            vd -= s_bs_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
        }
        n2 += vd * vd;
    }
    double inv_n = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        double vd = (double)scar_dev_sanitize(vec[d]);
        for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
            vd -= s_bs_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
        }
        vec[d] = scar_dev_clamp_f64_to_f32(vd * inv_n);
    }
    __syncthreads();
}

/* Single-source 128T cooperative GoldenSlice P_perp_lang = I - U_lang^T U_lang in pure .shared SMEM
 * (Law 6 safe; supports src == dst, NormalizeUnit=true/false, and optional unnormalized snapshot). */
template <bool NormalizeUnit = true>
SCAR_DEV void scar_dev_goldenslice_project128_f32(
    const float* src,
    float* dst,
    const float* u_lang,
    uint32_t dw,
    int tid,
    int warp,
    int lane,
    float* out_unnorm_opt = nullptr
) {
    if (src == nullptr || dst == nullptr || u_lang == nullptr) return;
    __shared__ double s_gs_proj8[SCAR_GOLDEN_SLICE_ROWS];
    #pragma unroll 1
    for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
        const float* ul = u_lang + (size_t)l * dw;
        double dp = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            dp += (double)scar_dev_sanitize(src[d]) * (double)scar_dev_sanitize(ul[d]);
        }
        double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
        if (tid == 0) s_gs_proj8[l] = dp_tot;
        __syncthreads();
    }
    if constexpr (NormalizeUnit) {
        double amax_loc = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = (double)scar_dev_sanitize(src[d]);
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                gs_d -= s_gs_proj8[l] * (double)scar_dev_sanitize(u_lang[(size_t)l * dw + d]);
            }
            double ag = scar_isfinite_f64(gs_d) ? fabs(gs_d) : 0.0;
            if (ag > amax_loc) amax_loc = ag;
        }
        double amax_tot = scar_dev_coop128_reduce_amax_f64(amax_loc, warp, lane);
        double sc = (scar_isfinite_f64(amax_tot) && amax_tot > 0.0) ? (1.0 / amax_tot) : 0.0;
        if (!scar_isfinite_f64(sc)) sc = 0.0;
        double n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = (double)scar_dev_sanitize(src[d]);
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                gs_d -= s_gs_proj8[l] * (double)scar_dev_sanitize(u_lang[(size_t)l * dw + d]);
            }
            double gs_s = (scar_isfinite_f64(gs_d) ? gs_d : 0.0) * sc;
            n2 += gs_s * gs_s;
        }
        double inv_n = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = (double)scar_dev_sanitize(src[d]);
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                gs_d -= s_gs_proj8[l] * (double)scar_dev_sanitize(u_lang[(size_t)l * dw + d]);
            }
            double gs_fin = scar_isfinite_f64(gs_d) ? gs_d : 0.0;
            if (out_unnorm_opt != nullptr) out_unnorm_opt[d] = scar_dev_clamp_f64_to_f32(gs_fin);
            dst[d] = scar_dev_clamp_f64_to_f32((gs_fin * sc) * inv_n);
        }
    } else {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = (double)scar_dev_sanitize(src[d]);
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                gs_d -= s_gs_proj8[l] * (double)scar_dev_sanitize(u_lang[(size_t)l * dw + d]);
            }
            float gs = scar_dev_clamp_f64_to_f32(gs_d);
            dst[d] = gs;
            if (out_unnorm_opt != nullptr) out_unnorm_opt[d] = gs;
        }
    }
    __syncthreads();
}

/* Single-source CUDA templated cooperative (max_val, min_idx) deterministic NaN-safe argmax in pure .shared.
 * Supports Threads in {128, 256}. Safe to invoke inside loops (ends with uniform __syncthreads()). */
template <int Threads>
SCAR_DEV void scar_dev_coop_argmax_tiebreak_f32(
    float val,
    int idx,
    int tid,
    int warp,
    int lane,
    float* out_val,
    int* out_idx
) {
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    constexpr int NumWarps = Threads / 32;
    __shared__ float s_fmax[NumWarps];
    __shared__ int   s_imax[NumWarps];
    auto argmax_better = [](float av, int ai, float bv, int bi) -> bool {
        int a_nan = scar_isnan_f32(av);
        int b_nan = scar_isnan_f32(bv);
        if (a_nan != b_nan) return !a_nan;
        if (a_nan) return ai < bi;
        return (av > bv) || (av == bv && ai < bi);
    };
    for (int m = 16; m >= 1; m >>= 1) {
        float ov = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, m);
        int   oi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, idx, m);
        if (argmax_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        s_fmax[warp] = val;
        s_imax[warp] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_fmax[0];
        int   gi = s_imax[0];
        for (int w = 1; w < NumWarps; ++w) {
            if (argmax_better(s_fmax[w], s_imax[w], gv, gi)) {
                gv = s_fmax[w];
                gi = s_imax[w];
            }
        }
        s_fmax[0] = gv;
        s_imax[0] = gi;
    }
    __syncthreads();
    float res_v = s_fmax[0];
    int   res_i = s_imax[0];
    __syncthreads();
    if (out_val != nullptr) *out_val = scar_isnan_f32(res_v) ? -FLT_MAX : scar_dev_sanitize(res_v);
    if (out_idx != nullptr) *out_idx = res_i;
}

SCAR_DEV void scar_dev_coop256_argmax_tiebreak_f32(
    float val,
    int idx,
    int tid,
    int warp,
    int lane,
    float* out_val,
    int* out_idx
) {
    scar_dev_coop_argmax_tiebreak_f32<256>(val, idx, tid, warp, lane, out_val, out_idx);
}

/* Single-source CUDA templated FP64 Tsallis-1.5 (Entmax-1.5) bisection + tie-uniform fallback in pure .shared.
 * Shared identically by frontend_f2_scouts.cu (256T) and uvv_titan_engine.cu (128T) with zero tie-tolerance drift. */
template <int Threads>
SCAR_DEV void scar_dev_coop_tsallis15_bisect_f64(
    const float* z_row,
    uint32_t V,
    double zmax,
    float score_scale,
    int tid,
    int warp,
    int lane,
    double* out_tau_star,
    double* out_p_sum_tot,
    double* out_u3_tot,
    bool* out_use_tie,
    double* out_inv_tie
) {
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    auto coop_sum = [&](double v) -> double {
        if constexpr (Threads == 128) {
            return scar_dev_coop128_reduce_sum_f64(v, warp, lane);
        } else {
            return scar_dev_coop256_reduce_sum_f64(v, warp, lane);
        }
    };
    auto load_zi = [&](uint32_t i) -> double {
        float zv = scar_dev_sanitize(z_row[i]);
        if (score_scale != 1.0f) {
            zv = scar_dev_sanitize((float)((double)score_scale * (double)zv));
        }
        return (double)zv - zmax;
    };

    double lo = SCAR_TSALLIS15_LO_F64;
    double hi = -2.0 / sqrt((double)V);
    #pragma unroll 1
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F64; ++it) {
        double mid = 0.5 * (lo + hi);
        double part = 0.0;
        #pragma unroll 1
        for (uint32_t i = (uint32_t)tid; i < V; i += (uint32_t)Threads) {
            double u = 0.5 * (load_zi(i) - mid);
            if (u > 0.0) part += u * u;
        }
        double tot_p = coop_sum(part);
        if (tot_p > 1.0) lo = mid; else hi = mid;
    }

    double tau_star = 0.5 * (lo + hi);
    double p_sum_loc = 0.0;
    double u3_sum_loc = 0.0;
    double tie_loc = 0.0;
    #pragma unroll 1
    for (uint32_t i = (uint32_t)tid; i < V; i += (uint32_t)Threads) {
        double zi = load_zi(i);
        if (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) tie_loc += 1.0;
        double u = 0.5 * (zi - tau_star);
        if (u > 0.0) {
            double p = u * u;
            p_sum_loc += p;
            u3_sum_loc += u * p;
        }
    }
    double p_sum_tot = coop_sum(p_sum_loc);
    double u3_tot    = coop_sum(u3_sum_loc);
    bool   use_tie   = !(p_sum_tot > SCAR_TSALLIS15_PSUM_EPS_F64);
    double inv_tie   = 0.0;
    if (use_tie) {
        double n_tie = coop_sum(tie_loc);
        inv_tie = (n_tie >= 1.0) ? (1.0 / n_tie) : (1.0 / (double)((V > 0u) ? V : 1u));
    }
    if (out_tau_star  != nullptr) *out_tau_star  = tau_star;
    if (out_p_sum_tot != nullptr) *out_p_sum_tot = p_sum_tot;
    if (out_u3_tot    != nullptr) *out_u3_tot    = u3_tot;
    if (out_use_tie   != nullptr) *out_use_tie   = use_tie;
    if (out_inv_tie   != nullptr) *out_inv_tie   = inv_tie;
}

/* Single-source CUDA Block-64 planar SO(2) proper-time rotation (FP64-sanitized, full-block guarded). */
SCAR_DEV void scar_dev_proper_time_so2_rotate_block64_f32(
    float* vec,
    uint32_t dim,
    float prop_t,
    uint32_t tid,
    uint32_t stride
) {
    if (vec == nullptr || dim < SCAR_PROPER_TIME_BLOCK_DIM) return;
    const uint32_t half_blk = SCAR_PROPER_TIME_BLOCK_DIM >> 1u;
    const uint32_t half_pairs = (dim & ~(SCAR_PROPER_TIME_BLOCK_DIM - 1u)) >> 1u;
    const float pt = scar_core_clamp_proper_time_f32(prop_t);
    for (uint32_t idx = tid; idx < half_pairs; idx += stride) {
        uint32_t b64 = (idx >> 5u) << 6u;
        uint32_t k   = idx & 31u;
        float ang = pt * scar_proper_time_inv_freq(k, SCAR_PROPER_TIME_BLOCK_DIM);
        double c  = (double)cosf(ang);
        double s  = (double)sinf(ang);
        double x0 = (double)scar_dev_sanitize(vec[b64 + k]);
        double x1 = (double)scar_dev_sanitize(vec[b64 + half_blk + k]);
        vec[b64 + k]            = scar_dev_clamp_f64_to_f32(x0 * c - x1 * s);
        vec[b64 + half_blk + k] = scar_dev_clamp_f64_to_f32(x0 * s + x1 * c);
    }
}

/* Single-source CUDA 128-thread Tri-Compass 3-segment builder [GoldenSlice | Delta-Origin | Velocity]. */
SCAR_DEV void scar_dev_tricompass_build128_f32(
    const float* hw,
    const float* u_lang,
    const float* h_orig,
    const float* h_prev_in,
    float* h_prev_out_opt,
    float* tri_out_3dw,
    uint32_t dw,
    int tid,
    int warp,
    int lane
) {
    scar_dev_goldenslice_project128_f32(hw, tri_out_3dw, u_lang, dw, tid, warp, lane, nullptr);
    double c2_n2 = 0.0, c3_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double hv = (double)scar_dev_sanitize(hw[d]);
        double c2 = hv - (double)scar_dev_sanitize(h_orig[d]);
        double c3 = hv - (double)scar_dev_sanitize(h_prev_in[d]);
        c2_n2 += c2 * c2;
        c3_n2 += c3 * c3;
    }
    double inv_c2 = scar_tricompass_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(c2_n2, warp, lane));
    double inv_c3 = scar_tricompass_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(c3_n2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double hv = (double)scar_dev_sanitize(hw[d]);
        double c2 = hv - (double)scar_dev_sanitize(h_orig[d]);
        double c3 = hv - (double)scar_dev_sanitize(h_prev_in[d]);
        tri_out_3dw[dw + d]      = scar_dev_clamp_f64_to_f32(c2 * inv_c2);
        tri_out_3dw[2u * dw + d] = scar_dev_clamp_f64_to_f32(c3 * inv_c3);
        if (h_prev_out_opt != nullptr) {
            h_prev_out_opt[d] = scar_dev_clamp_f64_to_f32(hv);
        }
    }
    __syncthreads();
}

/* Single-source CUDA ByteShockFrontEnd 7-tap causal wave + rep1..3 + delimiter-masked morpheme span
 * (shared across frontend_f2_scouts.cu and uvv_titan_engine.cu Ghost-Jump rollout). */
SCAR_DEV int scar_dev_rolled64_col(int c, int shift) {
    return (int)scar_core_rolled64_src_col((uint32_t)c, (uint32_t)shift);
}

SCAR_DEV int scar_dev_fetch_causal_byte(
    const uint8_t* row_batch,
    const uint8_t* row_recent,
    int r_len,
    int pos
) {
    if (pos >= 0) {
        return (int)row_batch[pos];
    }
    int h_idx = r_len + pos; /* pos < 0; valid if h_idx >= 0 */
    if (h_idx >= 0 && h_idx < r_len && row_recent != nullptr) {
        return (int)row_recent[h_idx];
    }
    return -1;
}

struct ScarDevCausalWindow {
    int  id0;
    int  lag_ids[SCAR_WAVE_NUM_TAPS - 1u];
    int  span_ids[SCAR_MORPHEME_MAX_SPAN];
    int  span_len;
    bool rep1;
    bool rep2;
    bool rep3;
};

SCAR_DEV void scar_dev_load_ngram_weights(const float* d_head_scalars, float nw[SCAR_WAVE_NUM_TAPS]) {
    #pragma unroll
    for (uint32_t i = 0u; i < SCAR_WAVE_NUM_TAPS; ++i) {
        nw[i] = d_head_scalars
            ? scar_dev_sanitize(d_head_scalars[SCAR_HS_NGRAM_BASE + i])
            : scar_core_default_head_scalar_f32(SCAR_HS_NGRAM_BASE + i, 0);
    }
}

SCAR_DEV void scar_dev_extract_causal_window(
    const uint8_t* row_b,
    const uint8_t* row_r,
    int r_len,
    int t_pos,
    int v_mod,
    int need_span,
    ScarDevCausalWindow* out
) {
    const int k_all_lags[SCAR_WAVE_NUM_TAPS] = SCAR_WAVE_LAGS_INIT;
    int raw_id0 = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos);
    int id_m1   = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos - 1);
    int id_m2   = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos - 2);
    int id_m3   = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos - 3);

    out->rep1 = (raw_id0 >= 0) && (id_m1 >= 0) && (raw_id0 == id_m1);
    out->rep2 = out->rep1 && (id_m2 >= 0) && (id_m1 == id_m2);
    out->rep3 = out->rep2 && (id_m3 >= 0) && (id_m2 == id_m3);
    out->id0  = (raw_id0 >= 0) ? (raw_id0 % v_mod) : -1;

    #pragma unroll
    for (int l = 0; l < (int)(SCAR_WAVE_NUM_TAPS - 1u); ++l) {
        int raw_lag = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos - k_all_lags[l + 1]);
        out->lag_ids[l] = (raw_lag >= 0) ? (raw_lag % v_mod) : -1;
    }

    out->span_len = 0;
    if (need_span && out->id0 >= 0) {
        out->span_ids[0] = out->id0;
        out->span_len = 1;
        for (int s = 1; s < (int)SCAR_MORPHEME_MAX_SPAN; ++s) {
            int pid = scar_dev_fetch_causal_byte(row_b, row_r, r_len, t_pos - s);
            if (pid < 0 || scar_is_delimiter_byte((uint8_t)pid)) break;
            out->span_ids[s] = pid % v_mod;
            out->span_len = s + 1;
        }
    }
}

SCAR_DEV double scar_dev_eval_byte_wave_col(
    const float* poles,
    int dim,
    const ScarDevCausalWindow* w,
    const float nw[SCAR_WAVE_NUM_TAPS],
    int c
) {
    double acc = (w->id0 >= 0)
        ? ((double)nw[0] * (double)scar_dev_sanitize(poles[(size_t)w->id0 * (size_t)dim + (size_t)c]))
        : 0.0;
    #pragma unroll
    for (int l = 0; l < (int)(SCAR_WAVE_NUM_TAPS - 1u); ++l) {
        int lid = w->lag_ids[l];
        if (lid >= 0) {
            int sc = scar_dev_rolled64_col(c, (l + 1) * (int)SCAR_WAVE_ROLL_STRIDE);
            acc += (double)nw[l + 1] * (double)scar_dev_sanitize(poles[(size_t)lid * (size_t)dim + (size_t)sc]);
        }
    }
    if (w->rep1) acc += (double)SCAR_WAVE_REP1_W_F32 * (double)scar_dev_sanitize(poles[(size_t)w->id0 * (size_t)dim + (size_t)scar_dev_rolled64_col(c, (int)SCAR_WAVE_REP1_SHIFT)]);
    if (w->rep2) acc += (double)SCAR_WAVE_REP2_W_F32 * (double)scar_dev_sanitize(poles[(size_t)w->id0 * (size_t)dim + (size_t)scar_dev_rolled64_col(c, (int)SCAR_WAVE_REP2_SHIFT)]);
    if (w->rep3) acc += (double)SCAR_WAVE_REP3_W_F32 * (double)scar_dev_sanitize(poles[(size_t)w->id0 * (size_t)dim + (size_t)scar_dev_rolled64_col(c, (int)SCAR_WAVE_REP3_SHIFT)]);
    return acc;
}

SCAR_DEV double scar_dev_eval_morpheme_span_col(
    const float* world_poles,
    int dw,
    const ScarDevCausalWindow* w,
    int c
) {
    double ms = 0.0;
    float dec = 1.0f;
    for (int s = 0; s < w->span_len; ++s) {
        int sc = scar_dev_rolled64_col(c, s * (int)SCAR_MORPHEME_ROLL_STRIDE);
        ms += (double)dec * (double)scar_dev_sanitize(world_poles[(size_t)w->span_ids[s] * (size_t)dw + (size_t)sc]);
        dec *= SCAR_MORPHEME_DECAY_F32;
    }
    return ms;
}

/* Single-source 128T cooperative SCache SlidingRing & BiorthogonalDualWheel weight helpers
 * (pure .shared SMEM, zero __restrict__, compile-time WriteOut avoids cvta.to.shared generic decay;
 *  shared by scache_uscar_rrr.cu & uvv_titan_engine.cu). */
template <bool WriteOut>
SCAR_DEV double scar_dev_scache_ring_weights128_f32(
    const float* qp,
    const float* r_keys,
    const uint8_t* r_val,
    uint32_t r_lim,
    uint32_t dk,
    float* out_rw,
    int tid,
    int warp,
    int lane
) {
    if constexpr (WriteOut) {
        if (out_rw == nullptr) return 0.0;
    }
    __shared__ double s_ring_wsum;
    if (tid == 0) s_ring_wsum = 0.0;
    if constexpr (WriteOut) {
        for (uint32_t r = (uint32_t)tid; r < r_lim; r += 128u) out_rw[r] = 0.0f;
    }
    __syncthreads();
    if (r_lim > 0u && qp != nullptr && r_keys != nullptr && r_val != nullptr) {
        double ws = 0.0;
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            if (!r_val[r]) continue;
            const float* rk = r_keys + (size_t)r * dk;
            double dp = 0.0, kn2 = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                double qv = (double)scar_dev_sanitize(qp[d]);
                double kv = (double)scar_dev_sanitize(rk[d]);
                dp  += qv * kv;
                kn2 += kv * kv;
            }
            double dp_t = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
            double n2_t = scar_dev_coop128_reduce_sum_f64(kn2, warp, lane);
            if (tid == 0) {
                float cs  = scar_dev_safe_cos_from_dots_f64(dp_t, n2_t);
                float w_r = scar_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                if constexpr (WriteOut) {
                    out_rw[r] = w_r;
                }
                ws += (double)w_r;
            }
        }
        if (tid == 0) s_ring_wsum = ws;
        __syncthreads();
    }
    double ret = s_ring_wsum;
    __syncthreads();
    return ret;
}

template <bool WriteOut, bool ApplyHgateToOut>
SCAR_DEV float scar_dev_scache_biorth_weights128_f32(
    const float* qp,
    const float* b_keys,
    const float* b_duals_opt,
    const uint8_t* b_val,
    uint32_t b_lim,
    uint32_t dk,
    float* out_bw,
    int tid,
    int warp,
    int lane
) {
    if constexpr (WriteOut) {
        if (out_bw == nullptr) return 0.0f;
    }
    __shared__ float s_bio_hgate;
    if (tid == 0) s_bio_hgate = 0.0f;
    if constexpr (WriteOut) {
        for (uint32_t s = (uint32_t)tid; s < b_lim; s += 128u) out_bw[s] = 0.0f;
    }
    __syncthreads();
    if (b_lim > 0u && qp != nullptr && b_keys != nullptr && b_val != nullptr) {
        const bool fused_duals = WriteOut && !ApplyHgateToOut && (b_duals_opt != nullptr);
        float mb = -2.0f;
        #pragma unroll 1
        for (uint32_t s = 0u; s < b_lim; ++s) {
            if (!b_val[s]) continue;
            const float* bk = b_keys + (size_t)s * dk;
            double d_raw = 0.0, kn2 = 0.0, d_dual = 0.0;
            if (fused_duals) {
                const float* bdk = b_duals_opt + (size_t)s * dk;
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                    double qv = (double)scar_dev_sanitize(qp[d]);
                    double kv = (double)scar_dev_sanitize(bk[d]);
                    d_raw  += qv * kv;
                    kn2    += kv * kv;
                    d_dual += qv * (double)scar_dev_sanitize(bdk[d]);
                }
            } else {
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                    double qv = (double)scar_dev_sanitize(qp[d]);
                    double kv = (double)scar_dev_sanitize(bk[d]);
                    d_raw += qv * kv;
                    kn2   += kv * kv;
                }
            }
            double dr_t  = scar_dev_coop128_reduce_sum_f64(d_raw, warp, lane);
            double n2_t  = scar_dev_coop128_reduce_sum_f64(kn2, warp, lane);
            float raw_cs = scar_dev_safe_cos_from_dots_f64(dr_t, n2_t);
            if (fused_duals) {
                double dc_d = scar_dev_coop128_reduce_sum_f64(d_dual, warp, lane);
                if (tid == 0) {
                    if constexpr (WriteOut) {
                        out_bw[s] = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_d));
                    }
                    if (raw_cs > mb) mb = raw_cs;
                }
            } else if (tid == 0) {
                if (raw_cs > mb) mb = raw_cs;
            }
        }
        if (tid == 0) s_bio_hgate = scar_core_biorth_hgate_f32(mb);
        __syncthreads();
        if constexpr (WriteOut && ApplyHgateToOut) {
            if (b_duals_opt != nullptr && s_bio_hgate > 0.0f) {
                float hg = s_bio_hgate;
                #pragma unroll 1
                for (uint32_t s = 0u; s < b_lim; ++s) {
                    if (!b_val[s]) continue;
                    const float* bdk = b_duals_opt + (size_t)s * dk;
                    double dp = 0.0;
                    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                        dp += (double)scar_dev_sanitize(qp[d]) * (double)scar_dev_sanitize(bdk[d]);
                    }
                    double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
                    if (tid == 0) {
                        float a = scar_dev_clamp_f64_to_f32(dp_tot);
                        out_bw[s] = scar_core_biorth_clamp_dual_f32(a) * hg;
                    }
                }
                __syncthreads();
            }
        }
    }
    float ret = s_bio_hgate;
    __syncthreads();
    return ret;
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
    float c1_tau = SCAR_C1_TAU_MOS_SCAR,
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
    float* d_gtan_b_out = nullptr,
    uint64_t step_seed = 0ULL,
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

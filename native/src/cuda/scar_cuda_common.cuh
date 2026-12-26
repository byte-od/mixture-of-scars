/*
 * native/src/cuda/scar_cuda_common.cuh
 *
 * Sovereign C++20 / CUDA Primitives, IEEE-754 2^E Device Intrinsics,
 * Warp-Shuffle + 2-Stage SMEM FWHT-64 Rademacher, and Shared Cross-TU
 * Declarations for Open-Core CUDA (scar_scientific_cuda.cu, scar_qw4_cuda.cu)
 * and the private byte-od/scar_b2b Titan CUDA training overlay.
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
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#include "scar_api.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

/* Single-source CUDA FP32 fast-path safe magnitude envelope (Wave 4, compile-time only):
 * Within [1e-6f, 1e6f], 64..65536-term inner products stay <= 6.5e16 << FLT_MAX (3.4e38)
 * and inverse norms stay >= 1e-9 >> FLT_MIN (zero FP32 overflow, zero subnormal precision loss,
 * zero coop reduction saturation); extremes outside this envelope route cleanly to exact FP64. */
#ifndef SCAR_CUDA_FP32_FAST_AMAX_F32
#define SCAR_CUDA_FP32_FAST_AMAX_F32 1.0e6f
#define SCAR_CUDA_FP32_FAST_AMIN_F32 1.0e-6f
#endif

/* Thread-safe relaxed-cached boolean environment flag probe (zero repeated getenv in hot paths) */
static inline int scar_cuda_env_flag_cached(const char* name, int* cache_slot) {
    int v = __atomic_load_n(cache_slot, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char* env = name ? getenv(name) : nullptr;
    v = (env != nullptr && env[0] == '1' && env[1] == '\0') ? 1 : 0;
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

/* Stateless async upload of SC2DSCAR / Route-1 LUTs (canonical E8 + scientific D4/signs64; zero VRAM globals). */
static inline cudaError_t scar_cuda_upload_sci_luts_async(
    float* d_e8_lut,
    float* d_d4_lut,
    float* d_signs64,
    cudaStream_t stream
) {
    if (!d_e8_lut || !d_d4_lut || !d_signs64) return cudaErrorInvalidValue;
    const float (*h_e8)[8] = scar_get_canonical_e8_lut();
    const float (*h_d4)[4] = scar_sci_get_default_d4_lut();
    const float*  h_sg     = scar_sci_get_default_signs64();
    cudaError_t err = cudaMemcpyAsync(d_e8_lut, h_e8, 256u * 8u * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemcpyAsync(d_d4_lut, h_d4, 256u * 4u * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    return cudaMemcpyAsync(d_signs64, h_sg, 64u * sizeof(float), cudaMemcpyHostToDevice, stream);
}

#define SCAR_FULL_WARP_MASK 0xffffffffu

/* Canonical UVV Sub-Voronoi Vernier Radii & Nested 16:1 Dyadic Step Sizes (0.0-ULP 4->8 Upshift!)
 * Wave 6C (SCARFD10 E8-MultiShell): Exact IEEE-754 power-of-2 dyadic floats:
 *   delta_4bit = 2^{-3} = 0.125f  (< 0.15625f Shell-0/1/2 half-width -> ZERO 0-gradient ping-pong!),
 *   delta_8bit = 2^{-7} = 0.0078125f (= delta_4 / 16.0f),
 *   max |mu * lut_e8 + q * delta| <= 3.25 + 1.00 = 4.25 < 8.0 -> 0.0-ULP exact in 1-slice binary16! */
#define SCAR_VORONOI_DELTA_4BIT         0.125f
#define SCAR_VORONOI_DELTA_8BIT         (SCAR_VORONOI_DELTA_4BIT / 16.0f)

/* Dekker 2-slice FP16 split, E8 radial/subunit & Riemannian Muon compile-time constants */
#define SCAR_DEKKER_FP16_SPLIT_SCALE        2048.0f             /* 2^11 */
#define SCAR_DEKKER_FP16_INV_SCALE          (1.0f / 2048.0f)    /* 2^-11 */
#define SCAR_DEKKER_FP16_INV_SCALE_SQ       (1.0f / 4194304.0f) /* 2^-22 */
#define SCAR_DEKKER_FAST_AMAX_HI_F32        16.0f               /* Normal-range upper bound: 0-overflow persistent FP32 WMMA */
#define SCAR_DEKKER_FAST_AMAX_LO_F32        1.0e-3f             /* Normal-range lower bound: > 2^-14 FP16 subnormal floor */
#define SCAR_DEKKER_FAST_EXP_LO             (-18)               /* Anchored persistent lower bound: 2^-18 FP16 subnormal 2-slice (<2.9e-5 3-term, <8e-6 E8) */
#define SCAR_DEKKER_FAST_EXP_HI             4                   /* Anchored persistent upper bound: 2^4 = 16.0f */
#define SCAR_DEKKER_EXP_EMPTY_SENTINEL      (-1000)             /* Sentinel unbiased exponent for all-zero rows/warps */
#define SCAR_DEKKER_EXP_VALID_FLOOR         (-500)              /* Lower guard distinguishing real FP32 exponents from sentinel */
#define SCAR_DEKKER_ANCHOR_ZERO_LO          (-4)                /* Snap anchor to 0 for normal exponents in [-4, +2] */
#define SCAR_DEKKER_ANCHOR_ZERO_HI          2                   /* Upper bound of zero-snap exponent band (avoids rescaling ~1.0) */
#define SCAR_DEKKER_MAX_REANCHORS           3u                  /* Max CTA-uniform upward re-anchors per GEMM K-loop */
#define SCAR_UVV_EXT_TILE_ROWS_MAX          4096u               /* Wave 7A-4: Max wide-arena UVV tile rows (128 NS tiles) */
#define SCAR_UVV_EXT_WIDE_I_THRESH          2048u               /* Max plastic_I using full 4096-row UVV arena (covers Titan-1024-MH4 I<=2048!) */
#define SCAR_UVV_EXT_MID_I_THRESH           6144u               /* Max plastic_I using 2048-row mid UVV arena (covers Giant I=4608!) */
#define SCAR_UVV_EXT_TILE_ROWS_MID_I        2048u               /* Mid-tier UVV tile rows when 2048 < max_plastic_I <= 6144 */
#define SCAR_UVV_EXT_TILE_ROWS_WIDE_I       512u                /* Fallback UVV tile rows when max_plastic_I > SCAR_UVV_EXT_MID_I_THRESH */
#define SCAR_UVV_SCALARS_COUNT              (8u + (SCAR_UVV_EXT_TILE_ROWS_MAX >> 5)) /* 136 floats: [0..7] grads + [8..135] NS frob slots */
#define SCAR_DEKKER_K32_SMEM_LDM            40                  /* 16B-aligned padded SMEM row stride for K=32 FP16 Dekker tiles */
static_assert(SCAR_UVV_SCALARS_COUNT >= 8u + ((SCAR_UVV_EXT_TILE_ROWS_MAX + 31u) / 32u),
              "SCAR_UVV_SCALARS_COUNT must fit all NS tile frob slots");
static_assert((SCAR_DEKKER_K32_SMEM_LDM & 1) == 0,
              "SCAR_DEKKER_K32_SMEM_LDM must be even for 4B-aligned paired STS.32");
#define SCAR_DEKKER_TILE_64                 64u                 /* 256-thread Dekker-WMMA 64x64 tile width (E8 fwd/bwd & UVV grad) */
#define SCAR_L2_SWIZZLE_GROUP_E8_FWD        8u                  /* L2 CTA swizzle X-group for e8_fwd (512 rows ~6.4 MiB << 40 MiB L2) */
#define SCAR_L2_SWIZZLE_GROUP_E8_BWD        4u                  /* L2 CTA swizzle X-group for e8_bwd_dxrot (256 rows ~25 MiB < 40 MiB L2) */
#define SCAR_L2_SWIZZLE_GROUP_UVV_GRAD      8u                  /* L2 CTA swizzle X-group for uvv_tile_grad (8 X-tiles + 16 Y-tiles < 40 MiB L2) */
#define SCAR_UVV_PREPACK_SLICE_RANGE_MAX    ((double)(1u << (-SCAR_DEKKER_FAST_EXP_LO))) /* 2^18 = 262144.0 per-K32-slice contrast ceiling (rel_err <= 2^-18) */
#define SCAR_FAST_SCAR_AP_SEED              0xA9F16000ULL       /* Deterministic harmonic seed for UVV(8,16) ap_f16 frame */
#define SCAR_UVV_SPLITK_MIN_TOKENS          4096                /* Split-K activation threshold for tall-K gradient GEMMs */
#define SCAR_UVV_SPLITK_MAX_PARTS           16                  /* Maximum Split-K gridDim.z partitions */
#define SCAR_UVV_SPLITK_TARGET_CTAS         512                 /* Target total CTAs across A100/H100 SMs for Split-K */
#define SCAR_UVV_SPLITK_MIN_TOKENS_PER_PART 1024                /* Minimum tokens per Split-K partition */
#define SCAR_NS_SPLITK_MIN_DIM              1024                /* Minimum D to enable Newton-Schulz Split-K Gram */
#define SCAR_NS_SPLITK_MAX_TILES            64                  /* Max 32-row NS tiles before disabling Split-K Gram */
#define SCAR_NS_SPLITK_TARGET_CTAS          128                 /* Target total CTAs across A100/H100 SMs for NS Split-K Gram */
#define SCAR_NS_SPLITK_MIN_DIM_PER_PART     256                 /* Minimum D per NS Split-K Gram partition */
#define SCAR_NS_SPLITK_MAX_PARTS            4                   /* Maximum NS Split-K Gram gridDim.y partitions */
#define SCAR_E8_SUBUNIT_NORM_SQ_THRESH      0.98
#define SCAR_E8_RADIAL_BLK8_ACT_EPS     1e-10
#define SCAR_E8_RADIAL_RMS_CEIL         SCAR_E8_MS_RADIAL_RMS_CEIL
#define SCAR_MUON_NS_A                  3.4445f
#define SCAR_MUON_NS_B                  (-4.7750f)
#define SCAR_MUON_NS_C                  2.0315f
#define SCAR_MUON_NS_DEFAULT_STEPS      5
#define SCAR_MUON_DEFAULT_MOMENTUM      0.90f
#define SCAR_MUON_TRUST_REGION_REF_F32  0.05f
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

/* Single-source Split-K safe store / part_cap-clamped atomicAdd helper (shared by NS Gram Split-K & UVV tile grad). */
SCAR_DEV void scar_dev_store_or_atomic_add_capped_f64_to_f32(
    float* dst,
    double v,
    int split_k,
    double part_cap
) {
    if (split_k <= 1) {
        *dst = scar_dev_clamp_f64_to_f32(v);
    } else {
        if (v > part_cap) v = part_cap;
        if (v < -part_cap) v = -part_cap;
        float vf = scar_dev_clamp_f64_to_f32(v);
        if (vf != 0.0f) {
            atomicAdd(dst, vf);
        }
    }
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

/* Single-source overflow-safe 64B-aligned workspace sizing & slicing for M5.12 1x pre-transposed 2^E Dekker UVV grad.
 * Shared by uvv_titan_engine.cu (arena reservation) and e8_substrate.cu (cuda_uvv_step_local_tiled). */
struct ScarUvvPrepackLayout {
    size_t n_pad32;
    size_t x_hi_off;
    size_t x_lo_off;
    size_t dy_hi_off;
    size_t dy_lo_off;
    size_t x_exp_off;
    size_t dy_exp_off;
    size_t x_ext_off;
    size_t dy_ext_off;
    size_t any_ext_off;
    size_t col_amax_off;    /* Wave 7A-4: uint32_t[max(max_I, tile_rows)] for 2-stage Split-N prepack */
    size_t col_inv_min_off; /* Wave 7A-4: uint32_t[max(max_I, tile_rows)] inverted float bits for atomicMax min_nz */
    size_t total_floats;
};

static inline bool scar_uvv_compute_prepack_layout(
    size_t N,
    size_t max_I,
    size_t tile_rows,
    ScarUvvPrepackLayout* out
) {
    if (out) {
        out->n_pad32 = 0u; out->x_hi_off = 0u; out->x_lo_off = 0u;
        out->dy_hi_off = 0u; out->dy_lo_off = 0u;
        out->x_exp_off = 0u; out->dy_exp_off = 0u;
        out->x_ext_off = 0u; out->dy_ext_off = 0u;
        out->any_ext_off = 0u; out->col_amax_off = 0u; out->col_inv_min_off = 0u;
        out->total_floats = 0u;
    }
    if (N == 0u || max_I == 0u || tile_rows == 0u) return false;
    size_t n_pad32 = 0u;
    if (scar_checked_align_pow2_sz(N, 32u, &n_pad32) != 0) return false;
    auto push_fl = [](size_t& cur, size_t n_fl, size_t* off_out) -> bool {
        size_t a_fl = 0u;
        if (scar_checked_align_pow2_sz(n_fl, 16u, &a_fl) != 0) return false; /* 64B = 16 floats alignment */
        if (cur > (SIZE_MAX / sizeof(float)) - a_fl) return false;
        if (off_out) *off_out = cur;
        cur += a_fl;
        return true;
    };
    if (max_I > (SIZE_MAX / 2u) / n_pad32) return false;
    if (tile_rows > (SIZE_MAX / 2u) / n_pad32) return false;
    size_t x_half_fl  = (max_I * n_pad32 + 1u) >> 1;      /* uint16_t[max_I * n_pad32] in float units */
    size_t dy_half_fl = (tile_rows * n_pad32 + 1u) >> 1;  /* uint16_t[tile_rows * n_pad32] in float units */
    size_t x_exp_fl   = (max_I + 1u) >> 1;                /* int16_t[max_I] in float units */
    size_t dy_exp_fl  = (tile_rows + 1u) >> 1;            /* int16_t[tile_rows] in float units */
    size_t x_ext_fl   = (max_I + (size_t)(SCAR_DEKKER_TILE_64 - 1u)) / (size_t)SCAR_DEKKER_TILE_64;
    size_t dy_ext_fl  = (tile_rows + (size_t)(SCAR_DEKKER_TILE_64 - 1u)) / (size_t)SCAR_DEKKER_TILE_64;
    size_t stats_fl   = (max_I > tile_rows) ? max_I : tile_rows;
    size_t cur = 0u;
    ScarUvvPrepackLayout lay;
    lay.n_pad32 = n_pad32;
    if (!push_fl(cur, x_half_fl,  &lay.x_hi_off))        return false;
    if (!push_fl(cur, x_half_fl,  &lay.x_lo_off))        return false;
    if (!push_fl(cur, dy_half_fl, &lay.dy_hi_off))       return false;
    if (!push_fl(cur, dy_half_fl, &lay.dy_lo_off))       return false;
    if (!push_fl(cur, x_exp_fl,   &lay.x_exp_off))       return false;
    if (!push_fl(cur, dy_exp_fl,  &lay.dy_exp_off))      return false;
    if (!push_fl(cur, x_ext_fl,   &lay.x_ext_off))       return false;
    if (!push_fl(cur, dy_ext_fl,  &lay.dy_ext_off))      return false;
    if (!push_fl(cur, 16u,        &lay.any_ext_off))     return false;
    if (!push_fl(cur, stats_fl,   &lay.col_amax_off))    return false;
    if (!push_fl(cur, stats_fl,   &lay.col_inv_min_off)) return false;
    lay.total_floats = cur;
    if (out) *out = lay;
    return true;
}

static inline size_t scar_uvv_prepack_workspace_floats(size_t N, size_t max_I, size_t tile_rows) {
    ScarUvvPrepackLayout lay;
    return scar_uvv_compute_prepack_layout(N, max_I, tile_rows, &lay) ? lay.total_floats : SIZE_MAX;
}

/* M5.14a / Wave 7B-3: Single-source pulse-chunking budget for Stages 4 & 7.
 * SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT (4096u) and scar_cuda_effective_cycle_chunk_pulses are preserved
 * for Gate 11.18 compatibility; scar_cuda_auto_cycle_chunk_pulses selects VRAM-adaptive 1K..16K chunks
 * deterministically from device totalGlobalMem and exact cycle-scratch cost per pulse. */
#ifndef SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT
#define SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT 4096u
#endif
#ifndef SCAR_CUDA_CYCLE_CHUNK_PULSES_MIN
#define SCAR_CUDA_CYCLE_CHUNK_PULSES_MIN     1024u
#endif
#ifndef SCAR_CUDA_CYCLE_CHUNK_PULSES_2K
#define SCAR_CUDA_CYCLE_CHUNK_PULSES_2K      2048u
#endif
#ifndef SCAR_CUDA_CYCLE_CHUNK_PULSES_8K
#define SCAR_CUDA_CYCLE_CHUNK_PULSES_8K      8192u
#endif
#ifndef SCAR_CUDA_CYCLE_CHUNK_PULSES_16K
#define SCAR_CUDA_CYCLE_CHUNK_PULSES_16K     16384u
#endif

static inline uint32_t scar_cuda_effective_cycle_chunk_pulses(uint32_t max_P, uint32_t req_chunk) {
    if (max_P == 0u) return 0u;
    uint32_t eff = (req_chunk == 0u) ? SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT : req_chunk;
    return (eff > max_P) ? max_P : eff;
}

static inline uint32_t scar_cuda_auto_cycle_chunk_pulses(
    size_t total_vram_bytes,
    uint32_t max_P,
    uint32_t max_d,
    uint32_t db,
    uint32_t rb,
    uint32_t r_tot_max
) {
    if (max_P == 0u) return 0u;
    if (total_vram_bytes == 0u || max_d == 0u) {
        return scar_cuda_effective_cycle_chunk_pulses(max_P, SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT);
    }
    /* Exact per-chunk-pulse byte cost of cycle-chunked scratch in Stages 4 & 7:
     * ~[4*(r_tot_max + 1) + 2*rb + 10] * max_d * 4 + 2 * db * 4 bytes/pulse. */
    const uint64_t coeff_d = 4ULL * ((uint64_t)r_tot_max + 1ULL) + 2ULL * (uint64_t)rb + 10ULL;
    const uint64_t b_per_p_d = (coeff_d <= (UINT64_MAX / 4ULL) / (uint64_t)max_d)
                                   ? (coeff_d * (uint64_t)max_d * 4ULL)
                                   : UINT64_MAX;
    const uint64_t b_per_p_b = ((uint64_t)db <= (UINT64_MAX / 8ULL)) ? ((uint64_t)db * 8ULL) : UINT64_MAX;
    const uint64_t b_per_p = (b_per_p_d <= UINT64_MAX - b_per_p_b) ? (b_per_p_d + b_per_p_b) : UINT64_MAX;
    if (b_per_p == 0ULL) {
        return scar_cuda_effective_cycle_chunk_pulses(max_P, SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT);
    }
    const uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    uint64_t budget_bytes = (3ULL * kGiB) / 2ULL; /* 1.5 GiB on <36 GiB GPUs */
    if ((uint64_t)total_vram_bytes >= 70ULL * kGiB) {
        budget_bytes = 4ULL * kGiB;               /* 4.0 GiB on 80GB+ A100/H100/Blackwell */
    } else if ((uint64_t)total_vram_bytes >= 36ULL * kGiB) {
        budget_bytes = (5ULL * kGiB) / 2ULL;      /* 2.5 GiB on 40GB/48GB GPUs */
    }
    uint32_t chosen = SCAR_CUDA_CYCLE_CHUNK_PULSES_MIN;
    const uint32_t cands[5] = {
        SCAR_CUDA_CYCLE_CHUNK_PULSES_16K,
        SCAR_CUDA_CYCLE_CHUNK_PULSES_8K,
        SCAR_CUDA_CYCLE_CHUNK_PULSES_DEFAULT,
        SCAR_CUDA_CYCLE_CHUNK_PULSES_2K,
        SCAR_CUDA_CYCLE_CHUNK_PULSES_MIN
    };
    for (int i = 0; i < 5; ++i) {
        uint64_t c = (uint64_t)cands[i];
        if (b_per_p <= budget_bytes / c) {
            chosen = cands[i];
            break;
        }
    }
    return (chosen > max_P) ? max_P : chosen;
}

/* Wave 7B-3: Single-source 64B device-resident per-step control block for opt-in CUDA Graphs.
 * Updated via by-value 1-thread kernel launch before cudaGraphLaunch (0 B pinned host buffer,
 * 0 CPU/DMA overwrite race, 0 host-device sync) so captured graphs dynamically consume lr_e8,
 * lr_pole, step_count (Noble-8 QMC), and Gate G0/S1/S2 thresholds across steps. */
struct alignas(64) ScarStepControlBlock {
    float    lr_e8;
    float    lr_pole;
    float    s1_g0_theta;
    float    s2_surprise_theta;
    uint64_t step_count;
    uint32_t flags;
    uint32_t reserved[9];
};
static_assert(sizeof(ScarStepControlBlock) == 64u, "ScarStepControlBlock must be 64B");

SCAR_DEV float scar_dev_ctrl_lr_e8(const ScarStepControlBlock* d_ctrl, float host_lr, float scale_mul = 1.0f) {
    return (d_ctrl != nullptr) ? (d_ctrl->lr_e8 * scale_mul) : host_lr;
}

SCAR_DEV float scar_dev_ctrl_lr_pole(const ScarStepControlBlock* d_ctrl, float host_lr, float scale_mul = 1.0f) {
    return (d_ctrl != nullptr) ? (d_ctrl->lr_pole * scale_mul) : host_lr;
}

SCAR_DEV uint64_t scar_dev_ctrl_step_add(const ScarStepControlBlock* d_ctrl, uint64_t host_step, uint64_t add_off) {
    return (d_ctrl != nullptr) ? (d_ctrl->step_count + add_off) : host_step;
}

SCAR_DEV uint64_t scar_dev_ctrl_step_xor(const ScarStepControlBlock* d_ctrl, uint64_t host_seed, uint64_t xor_tag) {
    return (d_ctrl != nullptr) ? (d_ctrl->step_count ^ xor_tag) : host_seed;
}

SCAR_DEV float scar_dev_ctrl_s1_theta(const ScarStepControlBlock* d_ctrl, float host_theta) {
    return (d_ctrl != nullptr) ? d_ctrl->s1_g0_theta : host_theta;
}

SCAR_DEV float scar_dev_ctrl_s2_theta(const ScarStepControlBlock* d_ctrl, float host_theta) {
    return (d_ctrl != nullptr) ? d_ctrl->s2_surprise_theta : host_theta;
}

SCAR_HD float scar_l8_vel_lr_f32(float lr) {
    float s = scar_core_sanitize_f32(lr);
    if (!(s > 0.0f)) return 0.0f;
    if (s >= 0.1f) return 0.35f;
    return 3.5f * s;
}

/* Single-source CUDA 11/12+ portable cudaGraphInstantiate wrapper */
static inline cudaError_t scar_cuda_graph_instantiate(cudaGraphExec_t* out_exec, cudaGraph_t graph) {
#if !defined(CUDART_VERSION) || (CUDART_VERSION >= 12000)
    return cudaGraphInstantiate(out_exec, graph, 0ULL);
#else
    return cudaGraphInstantiate(out_exec, graph, nullptr, nullptr, 0u);
#endif
}

/* Single-source unsigned-safe active row count clamp (guards d_N_active[0] >= 0x80000000u wrap-to-negative!) */
SCAR_DEV int scar_dev_clamp_active_rows(int N, const uint32_t* d_N_active) {
    if (N <= 0) return 0;
    if (d_N_active == nullptr) return N;
    uint32_t na = d_N_active[0];
    return (na < (uint32_t)N) ? (int)na : N;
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

/* Wave 6A (V2.4): Zero-SMEM, Zero-.local Warp-32 In-Register Block-64 FWHT-64 & Dense Skew-Orthogonal
 * R_mix = H64 * J_signed * H64! Lane i in 0..31 owns elements (2*i, 2*i + 1).
 * Bit-exact with scar_core_mos_rmix_block64_f32 (0 generic SMEM ptrs, Law-6 pure, prescale-safe!). */
SCAR_DEV void scar_dev_warp32_fwht64_norm_f32(float& v0, float& v1, int lane) {
    float a = v0, b = v1;
    v0 = a + b;
    v1 = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v0, mask);
        float o1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v1, mask);
        v0 = ((lane & mask) == 0) ? (v0 + o0) : (o0 - v0);
        v1 = ((lane & mask) == 0) ? (v1 + o1) : (o1 - v1);
    }
    v0 = scar_dev_sanitize(v0 * SCAR_FWHT64_NORM_SCALE);
    v1 = scar_dev_sanitize(v1 * SCAR_FWHT64_NORM_SCALE);
}

/* Wave 7A-4: Zero-SMEM warp-32 prescale-safe FWHT-64 with Rademacher sign (fwd or inv).
 * Lane i in 0..31 owns elements (2*i, 2*i + 1). Matches scar_dev_fwht64_2stage_smem bit-for-bit!
 * When prescaled by 2^-6, scar_dev_warp32_fwht64_norm_f32 applies 2^-3, so 2x *8.0f restores exact 2^-3! */
SCAR_DEV void scar_dev_warp32_fwht64_signed_prescaled_f32(
    float& v0,
    float& v1,
    float sgn0,
    float sgn1,
    int lane,
    int inverse
) {
    v0 = scar_dev_sanitize(v0);
    v1 = scar_dev_sanitize(v1);
    float s0 = scar_dev_sanitize(sgn0);
    float s1 = scar_dev_sanitize(sgn1);
    if (!inverse) {
        v0 = scar_dev_sanitize(v0 * s0);
        v1 = scar_dev_sanitize(v1 * s1);
    }
    unsigned hi_mask = __ballot_sync(
        SCAR_FULL_WARP_MASK,
        (fabsf(v0) > SCAR_FWHT64_PRESCALE_THRESH_F32 || fabsf(v1) > SCAR_FWHT64_PRESCALE_THRESH_F32) ? 1 : 0
    );
    if (hi_mask != 0u) {
        v0 *= SCAR_FWHT64_PRESCALE_DOWN;
        v1 *= SCAR_FWHT64_PRESCALE_DOWN;
        scar_dev_warp32_fwht64_norm_f32(v0, v1, lane);
        v0 = fminf(fmaxf(v0, -SCAR_FWHT64_CLAMP_PRE8_F32), SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP;
        v1 = fminf(fmaxf(v1, -SCAR_FWHT64_CLAMP_PRE8_F32), SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP;
        v0 = fminf(fmaxf(v0, -SCAR_FWHT64_CLAMP_PRE8_F32), SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP;
        v1 = fminf(fmaxf(v1, -SCAR_FWHT64_CLAMP_PRE8_F32), SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP;
    } else {
        scar_dev_warp32_fwht64_norm_f32(v0, v1, lane);
    }
    if (inverse) {
        v0 = scar_dev_sanitize(v0 * s0);
        v1 = scar_dev_sanitize(v1 * s1);
    }
}

SCAR_DEV void scar_dev_warp32_fwht64_norm_f64(double& v0, double& v1, int lane) {
    double a = v0, b = v1;
    v0 = a + b;
    v1 = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        double o0 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v0, mask);
        double o1 = __shfl_xor_sync(SCAR_FULL_WARP_MASK, v1, mask);
        v0 = ((lane & mask) == 0) ? (v0 + o0) : (o0 - v0);
        v1 = ((lane & mask) == 0) ? (v1 + o1) : (o1 - v1);
    }
    v0 *= (double)SCAR_FWHT64_NORM_SCALE;
    v1 *= (double)SCAR_FWHT64_NORM_SCALE;
}

SCAR_DEV void scar_dev_warp32_rmix64_f64(double& v0, double& v1, int lane) {
    scar_dev_warp32_fwht64_norm_f64(v0, v1, lane);
    double cp = (((uint32_t)SCAR_MOS_RMIX_PAIR_SIGN_MASK_U32 >> (uint32_t)lane) & 1u) ? -1.0 : 1.0;
    double t0 = v0;
    v0 = -cp * v1;
    v1 =  cp * t0;
    scar_dev_warp32_fwht64_norm_f64(v0, v1, lane);
}

SCAR_DEV double scar_warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
    }
    return val;
}

/* Single-source chunk-aligned Split-K [k_beg, k_end) partition for gridDim.z = split_k (align = 1ULL << chunk_shift) */
SCAR_DEV void scar_dev_splitk_chunk_range_u64(
    uint64_t total_k,
    uint32_t split_k,
    uint32_t kz,
    uint32_t chunk_shift,
    uint64_t* out_beg,
    uint64_t* out_end
) {
    if (total_k == 0ULL || split_k == 0u) {
        *out_beg = 0ULL;
        *out_end = 0ULL;
        return;
    }
    if (kz >= split_k) {
        *out_beg = total_k;
        *out_end = total_k;
        return;
    }
    if (chunk_shift >= 64u) {
        *out_beg = (kz == 0u) ? 0ULL : total_k;
        *out_end = total_k;
        return;
    }
    uint64_t total_chunks = ((total_k - 1ULL) >> chunk_shift) + 1ULL;
    uint64_t chunks_per   = ((total_chunks - 1ULL) / (uint64_t)split_k) + 1ULL;
    if ((uint64_t)kz > (total_chunks - 1ULL) / chunks_per) {
        *out_beg = total_k;
        *out_end = total_k;
        return;
    }
    uint64_t c_beg = (uint64_t)kz * chunks_per;
    uint64_t k_beg = c_beg << chunk_shift;
    uint64_t rem   = total_chunks - c_beg;
    uint64_t k_end = (rem <= chunks_per) ? total_k : ((c_beg + chunks_per) << chunk_shift);
    *out_beg = k_beg;
    *out_end = k_end;
}

SCAR_DEV float scar_warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        val = fmaxf(val, other);
    }
    return val;
}

SCAR_DEV int scar_warp_reduce_max_i32(int val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        int other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, mask);
        if (other > val) val = other;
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

/* Pure .shared 128-thread (4-warp) simultaneous 8-lane FP64 sum reduction (2 barriers vs 16 for 8 serial calls!).
 * Shared by Behrens-Scharf fwd/bwd and GoldenSlice fwd/bwd (SCAR_BEHRENS_RANK == SCAR_GOLDEN_SLICE_ROWS == 8). */
SCAR_DEV void scar_dev_coop128_reduce_sum8_f64(const double vals[8], double out[8], int warp, int lane) {
    __shared__ double s_coop_sum8_f64[4][8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double v = scar_warp_reduce_sum_f64(vals[k]);
        if (lane == 0) s_coop_sum8_f64[warp][k] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double tot = (s_coop_sum8_f64[0][k] + s_coop_sum8_f64[1][k])
                   + (s_coop_sum8_f64[2][k] + s_coop_sum8_f64[3][k]);
        out[k] = scar_isfinite_f64(tot) ? tot : 0.0;
    }
    __syncthreads();
}

/* Upper-bound binary search mapping global compacted pulse index p -> owning batch b in [0, B),
 * skipping empty batches (offsets[b] == offsets[b+1]) and failing closed to B if out of range or corrupt. */
SCAR_DEV uint32_t scar_dev_find_batch_for_pulse(const int32_t* d_pulse_offsets, uint32_t B, int32_t p) {
    if (d_pulse_offsets == nullptr || B == 0u || p < 0) return B;
    int32_t p_lo = d_pulse_offsets[0];
    int32_t p_hi = d_pulse_offsets[B];
    if (p_lo < 0 || p_hi <= p_lo || p < p_lo || p >= p_hi) return B;
    uint32_t lo = 0u, hi = B;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_pulse_offsets[mid + 1u] <= p) lo = mid + 1u;
        else hi = mid;
    }
    return (lo < B && d_pulse_offsets[lo] >= 0 && p >= d_pulse_offsets[lo] && p < d_pulse_offsets[lo + 1u]) ? lo : B;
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

SCAR_DEV uint32_t scar_dev_coop128_reduce_max_u32(uint32_t val, int warp, int lane) {
    __shared__ uint32_t s_coop128_max_u32[4];
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_coop128_max_u32[warp] = val;
    __syncthreads();
    uint32_t m0 = (s_coop128_max_u32[0] > s_coop128_max_u32[1]) ? s_coop128_max_u32[0] : s_coop128_max_u32[1];
    uint32_t m1 = (s_coop128_max_u32[2] > s_coop128_max_u32[3]) ? s_coop128_max_u32[2] : s_coop128_max_u32[3];
    uint32_t gm = (m0 > m1) ? m0 : m1;
    __syncthreads();
    return gm;
}

SCAR_DEV int scar_dev_coop128_reduce_max_i32(int val, int warp, int lane) {
    __shared__ int s_coop128_max_i32[4];
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_coop128_max_i32[warp] = val;
    __syncthreads();
    int m0 = (s_coop128_max_i32[0] > s_coop128_max_i32[1]) ? s_coop128_max_i32[0] : s_coop128_max_i32[1];
    int m1 = (s_coop128_max_i32[2] > s_coop128_max_i32[3]) ? s_coop128_max_i32[2] : s_coop128_max_i32[3];
    int gm = (m0 > m1) ? m0 : m1;
    __syncthreads();
    return gm;
}

SCAR_DEV uint32_t scar_dev_coop256_reduce_max_u32(uint32_t val, int warp, int lane) {
    __shared__ uint32_t s_coop256_max_u32[8];
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_coop256_max_u32[warp] = val;
    __syncthreads();
    uint32_t m0 = (s_coop256_max_u32[0] > s_coop256_max_u32[1]) ? s_coop256_max_u32[0] : s_coop256_max_u32[1];
    uint32_t m1 = (s_coop256_max_u32[2] > s_coop256_max_u32[3]) ? s_coop256_max_u32[2] : s_coop256_max_u32[3];
    uint32_t m2 = (s_coop256_max_u32[4] > s_coop256_max_u32[5]) ? s_coop256_max_u32[4] : s_coop256_max_u32[5];
    uint32_t m3 = (s_coop256_max_u32[6] > s_coop256_max_u32[7]) ? s_coop256_max_u32[6] : s_coop256_max_u32[7];
    uint32_t m01 = (m0 > m1) ? m0 : m1;
    uint32_t m23 = (m2 > m3) ? m2 : m3;
    uint32_t gm  = (m01 > m23) ? m01 : m23;
    __syncthreads();
    return gm;
}

SCAR_DEV int scar_dev_coop256_reduce_max_i32(int val, int warp, int lane) {
    __shared__ int s_coop256_max_i32[8];
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_xor_sync(SCAR_FULL_WARP_MASK, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_coop256_max_i32[warp] = val;
    __syncthreads();
    int m0 = (s_coop256_max_i32[0] > s_coop256_max_i32[1]) ? s_coop256_max_i32[0] : s_coop256_max_i32[1];
    int m1 = (s_coop256_max_i32[2] > s_coop256_max_i32[3]) ? s_coop256_max_i32[2] : s_coop256_max_i32[3];
    int m2 = (s_coop256_max_i32[4] > s_coop256_max_i32[5]) ? s_coop256_max_i32[4] : s_coop256_max_i32[5];
    int m3 = (s_coop256_max_i32[6] > s_coop256_max_i32[7]) ? s_coop256_max_i32[6] : s_coop256_max_i32[7];
    int m01 = (m0 > m1) ? m0 : m1;
    int m23 = (m2 > m3) ? m2 : m3;
    int gm  = (m01 > m23) ? m01 : m23;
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

/* Single-source E8-MultiShell shell multiplier lookup (d_shells_u16 == nullptr -> uniform 1.0f for legacy unit tests) */
SCAR_DEV float scar_dev_e8_ms_shell_mul(
    const uint16_t* d_shells_u16,
    size_t go,
    int col,
    int I
) {
    if (d_shells_u16 == nullptr) return 1.0f;
    uint16_t sh16 = d_shells_u16[go * (size_t)(I >> 6) + (size_t)(col >> 6)];
    uint32_t sh2  = scar_core_e8_ms_unpack_octad((uint32_t)sh16, (uint32_t)((col >> 3) & 7));
    return scar_core_e8_ms_shell_mul_f32(sh2);
}

/* Wave 7A-4: Exact O(32) separable algebraic decomposition of joint 4-bit E8-MultiShell + Vernier Min-MSE!
 * Explores ALL 961 candidates (vacuum + 112 D8 x 4 + 128 even-parity spinors x 4) EXACTLY in 8 ops/shell
 * using cancellation-free factored deltas + direct 8-term non-negative re-sum, preserving exact (cur_code, cur_sh)
 * 0-ULP hysteresis and identical O(32) FP64 precision above amax > 64.0f (100x+ speedup over 240x4 brute force!). */
template <typename Real>
SCAR_DEV uint8_t scar_dev_uvv_joint_e8_ms_vernier4_min_mse_impl(
    const float w_f[8],
    uint8_t best_code,
    uint8_t best_sh,
    const float lut_e8_256x8[256][8],
    Real eps_hyst,
    uint8_t* out_sh
) {
    const Real d4     = (Real)SCAR_VORONOI_DELTA_4BIT;
    const Real inv_d4 = (Real)1.0 / d4;
    auto eval_coord = [d4, inv_d4](Real w_k, Real u_k, int* out_q, Real* out_err) -> Real {
        Real rem = w_k - u_k;
        float r_f = (sizeof(Real) == sizeof(float)) ? (float)rem : scar_dev_clamp_f64_to_f32((double)(rem * inv_d4));
        int qk = scar_dev_quant_clamped_rn(
            (sizeof(Real) == sizeof(float)) ? ((float)rem * (float)inv_d4) : r_f,
            SCAR_UVV_Q4_LO, SCAR_UVV_Q4_HI
        );
        Real err = rem - (Real)qk * d4;
        *out_q = qk;
        *out_err = err;
        return err * err;
    };

    Real cur_mu = (best_code != 0u) ? (Real)scar_core_e8_ms_shell_mul_f32((uint32_t)best_sh) : (Real)0.0;
    Real best_d2 = (Real)0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int qk = 0;
        Real ek = (Real)0.0;
        best_d2 += eval_coord((Real)w_f[k], cur_mu * (Real)lut_e8_256x8[best_code][k], &qk, &ek);
    }
    if (best_d2 > eps_hyst) {
        /* Precompute vacuum 0x00 exact per-coordinate errors once */
        int  q0[8];
        Real err0[8];
        Real e0_sq[8];
        Real d2_vac = (Real)0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            e0_sq[k] = eval_coord((Real)w_f[k], (Real)0.0, &q0[k], &err0[k]);
            d2_vac += e0_sq[k];
        }
        if (d2_vac + eps_hyst < best_d2) {
            best_d2 = d2_vac;
            best_code = 0u;
            best_sh = 0u;
        }

        /* Exact global minimum over all 112 D8 + 128 Even-Parity Spinors for each of the 4 shells */
        #pragma unroll 1
        for (uint32_t sh = 0u; sh < SCAR_E8_MS_NUM_SHELLS; ++sh) {
            const Real mu  = (Real)scar_core_e8_ms_shell_mul_f32(sh);
            const Real mu2 = (Real)2.0 * mu;

            /* A. Exact D8 optimum (1..112): top-2 coordinates with largest cancellation-free gain */
            int  d8_neg[8];
            Real d8_sq[8];
            int  i1 = 0, i2 = 1;
            Real g1 = (Real)-1.0e30, g2 = (Real)-1.0e30;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                Real wk = (Real)w_f[k];
                int qp = 0, qm = 0;
                Real ep = (Real)0.0, em = (Real)0.0;
                Real sqp = eval_coord(wk,  mu2, &qp, &ep);
                Real sqm = eval_coord(wk, -mu2, &qm, &em);
                int is_neg = (sqm < sqp) ? 1 : 0;
                int qb     = is_neg ? qm : qp;
                Real eb    = is_neg ? em : ep;
                Real ub    = is_neg ? -mu2 : mu2;
                d8_neg[k]  = is_neg;
                d8_sq[k]   = is_neg ? sqm : sqp;
                /* Cancellation-free gain: e0^2 - eb^2 = (u + (qb - q0)*d4) * (err0 + eb) */
                Real gk = (ub + (Real)(qb - q0[k]) * d4) * (err0[k] + eb);
                if (k == 0) {
                    i1 = 0; g1 = gk;
                } else if (k == 1) {
                    if (gk > g1) { i2 = i1; g2 = g1; i1 = 1; g1 = gk; }
                    else         { i2 = 1;  g2 = gk; }
                } else if (gk > g1) {
                    i2 = i1; g2 = g1; i1 = k; g1 = gk;
                } else if (gk > g2) {
                    i2 = k; g2 = gk;
                }
            }
            int ia = (i1 < i2) ? i1 : i2;
            int ib = (i1 < i2) ? i2 : i1;
            Real d2_d8 = (Real)0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                d2_d8 += (k == ia || k == ib) ? d8_sq[k] : e0_sq[k];
            }
            if (d2_d8 + eps_hyst < best_d2) {
                int pair_idx = (ia * (15 - ia)) / 2 + (ib - ia - 1);
                int s_bits = (d8_neg[ia] ? 2 : 0) | (d8_neg[ib] ? 1 : 0);
                best_d2   = d2_d8;
                best_code = (uint8_t)(1 + 4 * pair_idx + s_bits);
                best_sh   = (uint8_t)sh;
            }

            /* B. Exact Even-Parity Spinor optimum (113..240): separable sign pick + min-cost parity flip */
            int  mask = 0, pop = 0, flip_idx = 0;
            Real min_flip = (Real)0.0;
            Real sp_best[8], sp_alt[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                Real wk = (Real)w_f[k];
                int qp = 0, qm = 0;
                Real ep = (Real)0.0, em = (Real)0.0;
                Real sqp = eval_coord(wk,  mu, &qp, &ep);
                Real sqm = eval_coord(wk, -mu, &qm, &em);
                int is_neg = (sqm < sqp) ? 1 : 0;
                if (is_neg) {
                    mask |= (1 << k);
                    pop ^= 1;
                    sp_best[k] = sqm;
                    sp_alt[k]  = sqp;
                } else {
                    sp_best[k] = sqp;
                    sp_alt[k]  = sqm;
                }
                /* Cancellation-free |ep^2 - em^2| = |(-2*mu + (qm - qp)*d4) * (ep + em)| */
                Real diff = (-mu2 + (Real)(qm - qp) * d4) * (ep + em);
                Real cost = (diff < (Real)0.0) ? -diff : diff;
                if (k == 0 || cost < min_flip) {
                    min_flip = cost;
                    flip_idx = k;
                }
            }
            if (pop) {
                mask ^= (1 << flip_idx);
                sp_best[flip_idx] = sp_alt[flip_idx];
            }
            Real d2_sp = (Real)0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d2_sp += sp_best[k];
            if (d2_sp + eps_hyst < best_d2) {
                best_d2   = d2_sp;
                best_code = (uint8_t)(113 + (mask >> 1));
                best_sh   = (uint8_t)sh;
            }
        }
    }
    if (out_sh != nullptr) *out_sh = (best_code != 0u) ? best_sh : 0u;
    return best_code;
}

/* Single-source joint 4-bit E8-MultiShell + Vernier Min-MSE search (exact O(32) FP32 fast path amax<=64 +
 * exact O(32) FP64 extreme fallback, 0-ULP (cur_code, cur_sh) hysteresis, canonical code<=240u & code==0->sh==0). */
SCAR_DEV uint8_t scar_dev_uvv_joint_e8_ms_vernier4_min_mse(
    const float w8[8],
    uint8_t cur_code,
    uint8_t cur_sh,
    const float lut_e8_256x8[256][8],
    uint8_t* out_sh
) {
    uint8_t best_code = (cur_code <= 240u) ? cur_code : 0u;
    uint8_t best_sh   = (best_code != 0u) ? (uint8_t)(cur_sh & 3u) : 0u;
    float w_f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wf = scar_dev_sanitize(w8[k]);
        w_f[k] = wf;
        float aw = fabsf(wf);
        if (aw > amax) amax = aw;
    }
    if (amax <= 64.0f) {
        return scar_dev_uvv_joint_e8_ms_vernier4_min_mse_impl<float>(w_f, best_code, best_sh, lut_e8_256x8, 1e-10f, out_sh);
    }
    return scar_dev_uvv_joint_e8_ms_vernier4_min_mse_impl<double>(w_f, best_code, best_sh, lut_e8_256x8, 1e-12, out_sh);
}

/* Single-source joint 4-bit E8 + Vernier Min-MSE search (legacy single-shell wrapper for unit tests) */
SCAR_DEV uint8_t scar_dev_uvv_joint_e8_vernier4_min_mse(
    const float w8[8],
    uint8_t cur_code,
    const float lut_e8_256x8[256][8],
    int sym_h8 = 1
) {
    const double inv_d4 = 1.0 / (double)SCAR_VORONOI_DELTA_4BIT;
    uint8_t best_code = cur_code;
    double best_d2 = 0.0;
    double w_s[8];
    int any_nonfinite = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (!scar_isfinite_f32(w8[k])) any_nonfinite = 1;
        w_s[k] = (double)scar_dev_sanitize(w8[k]);
        double rem_k = w_s[k] - (double)lut_e8_256x8[cur_code][k];
        int qk = scar_dev_quant_clamped_rn(
            scar_dev_clamp_f64_to_f32(rem_k * inv_d4), SCAR_UVV_Q4_LO, SCAR_UVV_Q4_HI
        );
        double err_k = rem_k - (double)qk * (double)SCAR_VORONOI_DELTA_4BIT;
        best_d2 += err_k * err_k;
    }
    if (best_d2 > 1e-12 || (any_nonfinite && sym_h8 != 0 && cur_code == 241u)) {
        if (sym_h8 != 0 && cur_code == 241u) {
            best_d2 = 1e300;
            best_code = 0u;
        }
        #pragma unroll 1
        for (int cand = 0; cand < 256; ++cand) {
            if (sym_h8 != 0 && cand == 241) continue;
            double d2 = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                double rem_k = w_s[k] - (double)lut_e8_256x8[cand][k];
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

/* Portable L2-coherent 64-bit unsigned atomicMax via atomicCAS (universal across sm_75..120 & CUDA stubs) */
SCAR_DEV void scar_dev_atomic_max_u64(uint64_t* addr, uint64_t val) {
    unsigned long long int* addr_u = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int val_u   = static_cast<unsigned long long int>(val);
    unsigned long long int old_u   = atomicCAS(addr_u, 0ULL, 0ULL);
    while (old_u < val_u) {
        unsigned long long int assumed = old_u;
        old_u = atomicCAS(addr_u, assumed, val_u);
        if (old_u == assumed) break;
    }
}

/* Saturating IEEE-754 FP64->FP32 atomicAdd: preserves exact full [-FLT_MAX, +FLT_MAX] range without +-Inf/NaN overflow.
 * Always commits via atomicCAS (never early-breaks on stale L1 *addr_u) so opposite-sign cross-SM updates stay L2-coherent! */
SCAR_DEV void scar_dev_atomic_add_sat_f64_to_f32(float* addr, double delta) {
    if (delta != delta || delta == 0.0) return;
    uint32_t* addr_u = (uint32_t*)addr;
    uint32_t old_u = *addr_u;
    for (;;) {
        uint32_t assumed = old_u;
        float next_f = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(__uint_as_float(assumed)) + delta);
        uint32_t next_u = __float_as_uint(next_f);
        old_u = atomicCAS(addr_u, assumed, next_u);
        if (old_u == assumed) break;
    }
}

/* ============================================================================
 * 1B. 2-Slice FP16 Dekker-WMMA + Per-Tile 2^E Tensor Core Engine (128 threads = 4 warps)
 *     Computes C[32, 32] += A[32, 64] @ B[32, 64]^T in full 24-bit FP32 / FP64-accum
 *     precision across [1e-42, +-FLT_MAX] with 22.73 KiB SMEM (23,280 B < 48 KiB, 16B-aligned).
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
    uint32_t              ext_warp[4];   /* per-warp extreme flag (lane 0 writes via __ballot_sync, 0 WAW/WAR!) */
    int                   max_e_warp_a[4];
    int                   max_e_warp_b[4];
};

/* Exact IEEE-754 binary32 unbiased exponent across all normals & subnormals [2^-149 .. FLT_MAX] (NaN->0, +-Inf->127) */
SCAR_DEV int scar_dev_f32_unbiased_exp(float amax) {
    uint32_t bits = scar_f32_to_bits(amax) & 0x7FFFFFFFu;
    if (bits == 0u || bits > 0x7F800000u) return 0; /* +-0 or NaN */
    if (bits == 0x7F800000u) return 127;            /* +-Inf -> FLT_MAX exponent */
    uint32_t exp_u = (bits >> 23) & 0xFFu;
    if (exp_u != 0u) return (int)exp_u - 127;
    int lz = __clz(bits); /* 9..31 for subnormals (mantissa in bits 22..0) */
    return -118 - lz;     /* 1<<22 -> -127; 1<<0 -> -149 */
}

/* Single-source zero-snap policy for dynamic Dekker tile-exponent anchors */
SCAR_DEV int scar_dev_dekker_snap_anchor_exp(int te) {
    return (te >= SCAR_DEKKER_ANCHOR_ZERO_LO && te <= SCAR_DEKKER_ANCHOR_ZERO_HI) ? 0 : te;
}

/* Single-source CTA-uniform upward re-anchor detector from 4 per-warp max exponents (pure registers, 0 SMEM ptr) */
SCAR_DEV bool scar_dev_dekker_check_upward_reanchor(
    int e0,
    int e1,
    int e2,
    int e3,
    int cur_exp,
    int* out_max_e
) {
    int m = e0;
    if (e1 > m) m = e1;
    if (e2 > m) m = e2;
    if (e3 > m) m = e3;
    *out_max_e = m;
    return (m > SCAR_DEKKER_EXP_VALID_FLOOR) && (m > cur_exp + SCAR_DEKKER_FAST_EXP_HI);
}

/* Single-source 8-warp CTA-uniform upward re-anchor detector (pure registers, delegates to 4-warp helper) */
SCAR_DEV bool scar_dev_dekker_check_upward_reanchor8(
    int e0, int e1, int e2, int e3,
    int e4, int e5, int e6, int e7,
    int cur_exp,
    int* out_max_e
) {
    int m0 = (e0 > e1) ? e0 : e1;
    int m1 = (e2 > e3) ? e2 : e3;
    int m2 = (e4 > e5) ? e4 : e5;
    int m3 = (e6 > e7) ? e6 : e7;
    return scar_dev_dekker_check_upward_reanchor(m0, m1, m2, m3, cur_exp, out_max_e);
}

/* Single-source one-time CTA-uniform dynamic exponent anchor initialization (128-thread or 256-thread cooperative amax) */
template <int N, int Threads = 128>
SCAR_DEV void scar_dev_dekker_init_anchor_from_reg(
    const float vals[N],
    int* acc_exp,
    uint8_t* exp_init,
    int warp,
    int lane
) {
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    if (*exp_init) return;
    float la = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float av = fabsf(scar_dev_sanitize(vals[j]));
        if (av > la) la = av;
    }
    float ta = 0.0f;
    if constexpr (Threads == 128) {
        ta = scar_dev_coop128_reduce_amax_f32(la, warp, lane);
    } else {
        ta = scar_dev_coop256_reduce_amax_f32(la, warp, lane);
    }
    if (ta > 0.0f) {
        *acc_exp  = scar_dev_dekker_snap_anchor_exp(scar_dev_f32_unbiased_exp(ta));
        *exp_init = 1u;
    }
}

/* Exact 0-ULP two-step normal FP32 power-of-two scale representing 2^(-base_exp) for base_exp in [-149, +127] */
SCAR_DEV void scar_dev_pow2_2step_neg_exp(int base_exp, float* out_s1, float* out_s2) {
    if (base_exp == 0) {
        *out_s1 = 1.0f;
        *out_s2 = 1.0f;
        return;
    }
    int neg_e = -base_exp;
    int e1 = neg_e / 2;
    int e2 = neg_e - e1;
    *out_s1 = scar_pow2_exact_f32(e1);
    *out_s2 = scar_pow2_exact_f32(e2);
}

/* Single-source anchored 2^E fast/extreme row scaling policy for persistent Dekker-WMMA packers.
 * Keeps every row within [2^-18, 16] * 2^base_exp on the persistent Tensor Core path (returns 0),
 * while falling back to exact per-row 2^E scaling (returns 1) on extreme outlier rows (e.g. 1e-20 vs FLT_MAX). */
SCAR_DEV int scar_dev_dekker_row_scale_2e_anchored(
    float amax,
    int base_exp,
    float* out_s1,
    float* out_s2,
    int* out_e_r,
    int* out_is_z,
    int* out_is_fast,
    int* out_e_raw
) {
    amax = fabsf(scar_dev_sanitize(amax));
    int is_z = (amax == 0.0f) ? 1 : 0;
    if (is_z) {
        *out_s1 = 1.0f; *out_s2 = 1.0f;
        *out_e_r = 0; *out_is_z = 1; *out_is_fast = 1;
        if (out_e_raw) *out_e_raw = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        return 0;
    }
    int e_raw = scar_dev_f32_unbiased_exp(amax);
    if (out_e_raw) *out_e_raw = e_raw;
    int rel_e = e_raw - base_exp;
    if (rel_e >= SCAR_DEKKER_FAST_EXP_LO && rel_e <= SCAR_DEKKER_FAST_EXP_HI) {
        scar_dev_pow2_2step_neg_exp(base_exp, out_s1, out_s2);
        *out_e_r = base_exp;
        *out_is_z = 0;
        *out_is_fast = (base_exp == 0) ? 1 : 0;
        return 0;
    }
    float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
    int e_r = 0;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_r, &is_z);
    *out_s1 = s1; *out_s2 = s2;
    *out_e_r = is_z ? 0 : e_r;
    *out_is_z = is_z;
    *out_is_fast = 0;
    return is_z ? 0 : 1;
}

/* Single-source 2^E fast/extreme row scaling policy for unanchored Dekker-WMMA packers.
 * Returns 1 if amax fell outside [SCAR_DEKKER_FAST_AMAX_LO_F32, HI_F32], else 0. */
SCAR_DEV int scar_dev_dekker_row_scale_2e(
    float amax,
    float* out_s1,
    float* out_s2,
    int* out_e_r,
    int* out_is_z,
    int* out_is_fast
) {
    amax = fabsf(scar_dev_sanitize(amax));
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

/* Single-source inverse of scar_dev_dekker_split_f32_to_u16: reconstruct float32 from (hi16, lo16). */
SCAR_DEV float scar_dev_dekker_join_u16_to_f32(uint16_t hi16, uint16_t lo16) {
    return __half2float(__ushort_as_half(hi16))
         + __half2float(__ushort_as_half(lo16)) * SCAR_DEKKER_FP16_INV_SCALE;
}

/* Single-source pure-register scaled 2-slice FP16 Dekker pair packer (2 contiguous floats -> packed half2 hi2/lo2).
 * Uses hardware F2FP.F16.F32.PACK_AB (__float22half2_rn) on NVCC sm_70+ for 2x packing throughput! */
SCAR_DEV void scar_dev_dekker_pack_pair_u32(
    float v0,
    float v1,
    int is_z,
    int is_fast,
    float s1,
    float s2,
    uint32_t* out_hi2,
    uint32_t* out_lo2
) {
    float x0 = is_z ? 0.0f : (is_fast ? v0 : ((v0 * s1) * s2));
    float x1 = is_z ? 0.0f : (is_fast ? v1 : ((v1 * s1) * s2));
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __half2 hi2 = __float22half2_rn(make_float2(x0, x1));
    float2 hf   = __half22float2(hi2);
    __half2 lo2 = __float22half2_rn(make_float2(
        (x0 - hf.x) * SCAR_DEKKER_FP16_SPLIT_SCALE,
        (x1 - hf.y) * SCAR_DEKKER_FP16_SPLIT_SCALE
    ));
    uint32_t hi_u = 0u, lo_u = 0u;
    memcpy(&hi_u, &hi2, sizeof(hi_u));
    memcpy(&lo_u, &lo2, sizeof(lo_u));
    *out_hi2 = hi_u;
    *out_lo2 = lo_u;
#else
    uint16_t h0 = 0u, l0 = 0u, h1 = 0u, l1 = 0u;
    scar_dev_dekker_split_f32_to_u16(x0, &h0, &l0);
    scar_dev_dekker_split_f32_to_u16(x1, &h1, &l1);
    *out_hi2 = (uint32_t)h0 | ((uint32_t)h1 << 16);
    *out_lo2 = (uint32_t)l0 | ((uint32_t)l1 << 16);
#endif
}

/* Single-source pure-register scaled 1-slice FP16 8-element packer (8 floats -> packed uint4 via F2FP on sm_70+). */
SCAR_DEV uint4 scar_dev_pack_1slice_f32_8_to_u4(
    const float v[8],
    int is_z,
    int is_fast,
    float s1,
    float s2
) {
    if (is_z) {
        uint4 z4 = {0u, 0u, 0u, 0u};
        return z4;
    }
    float x[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vj = scar_dev_sanitize(v[j]);
        x[j] = is_fast ? vj : ((vj * s1) * s2);
    }
    uint4 out;
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    auto pack2 = [](float a, float b) -> uint32_t {
        __half2 h2 = __float22half2_rn(make_float2(a, b));
        uint32_t u = 0u;
        memcpy(&u, &h2, sizeof(u));
        return u;
    };
#else
    auto pack2 = [](float a, float b) -> uint32_t {
        uint16_t h0 = __half_as_ushort(__float2half_rn(a));
        uint16_t h1 = __half_as_ushort(__float2half_rn(b));
        return (uint32_t)h0 | ((uint32_t)h1 << 16);
    };
#endif
    out.x = pack2(x[0], x[1]);
    out.y = pack2(x[2], x[3]);
    out.z = pack2(x[4], x[5]);
    out.w = pack2(x[6], x[7]);
    return out;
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

/* Single-source 32x64 Dekker register-to-SMEM packer (Anchored=true uses dynamic base_exp; Contig16=true uses half2 stores). */
template <bool Anchored, bool Contig16>
SCAR_DEV int scar_dev_dekker_pack_reg16_impl(
    ScarDekkerSlice32x64& u_slot,
    const float vals16[16],
    int16_t s_exp[32],
    uint8_t s_zero[32],
    int base_exp,
    int tid,
    int* out_e_raw
) {
    int r = tid >> 2;
    int sub = tid & 3;
    float sv[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sv[j] = scar_dev_sanitize(vals16[j]);
        float av = fabsf(sv[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1, e_raw = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int is_ext = 0;
    if constexpr (Anchored) {
        is_ext = scar_dev_dekker_row_scale_2e_anchored(amax, base_exp, &s1, &s2, &e_r, &is_z, &is_fast, &e_raw);
        if (out_e_raw) *out_e_raw = e_raw;
    } else {
        (void)base_exp;
        (void)out_e_raw;
        is_ext = scar_dev_dekker_row_scale_2e(amax, &s1, &s2, &e_r, &is_z, &is_fast);
    }
    if (sub == 0) {
        s_exp[r]  = (int16_t)e_r;
        s_zero[r] = (uint8_t)is_z;
    }
    if constexpr (Contig16) {
        int col0 = sub * 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t hi2 = 0u, lo2 = 0u;
            scar_dev_dekker_pack_pair_u32(sv[2 * j + 0], sv[2 * j + 1], is_z, is_fast, s1, s2, &hi2, &lo2);
            *reinterpret_cast<uint32_t*>(&u_slot.h.hi[r][col0 + 2 * j]) = hi2;
            *reinterpret_cast<uint32_t*>(&u_slot.h.lo[r][col0 + 2 * j]) = lo2;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float vs = is_z ? 0.0f : (is_fast ? sv[j] : ((sv[j] * s1) * s2));
            uint16_t h_u = 0u, l_u = 0u;
            scar_dev_dekker_split_f32_to_u16(vs, &h_u, &l_u);
            int col = j * 4 + sub;
            u_slot.h.hi[r][col] = h_u;
            u_slot.h.lo[r][col] = l_u;
        }
    }
    return is_ext;
}

/* Returns 1 if row r required non-trivial 2^E scaling outside anchored [2^-18, 16] * 2^base_exp, else 0. */
template <bool Contig16 = false>
SCAR_DEV int scar_dev_dekker_pack_reg16_anchored(
    ScarDekkerSlice32x64& u_slot,
    const float vals16[16],
    int16_t s_exp[32],
    uint8_t s_zero[32],
    int base_exp,
    int tid,
    int* out_e_raw
) {
    return scar_dev_dekker_pack_reg16_impl<true, Contig16>(u_slot, vals16, s_exp, s_zero, base_exp, tid, out_e_raw);
}

/* Returns 1 if row r required non-trivial 2^E scaling (outside [SCAR_DEKKER_FAST_AMAX_LO_F32, HI_F32]), else 0. */
SCAR_DEV int scar_dev_dekker_pack_reg16(
    ScarDekkerSlice32x64& u_slot,
    const float vals16[16],
    int16_t s_exp[32],
    uint8_t s_zero[32],
    int tid
) {
    return scar_dev_dekker_pack_reg16_impl<false, false>(u_slot, vals16, s_exp, s_zero, 0, tid, nullptr);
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

/* Single-source Dekker 2-slice WMMA accumulator fold: c_hh += c_mid * 2^-11 (shared across 32x32, 64x64 E8/Full, 32x64, 16x64). */
SCAR_DEV void scar_dev_dekker_wmma_fold_hl_frag(
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_hh,
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_mid
) {
    #pragma unroll
    for (int t = 0; t < c_hh.num_elements; ++t) {
        c_hh.x[t] = c_hh.x[t] + c_mid.x[t] * SCAR_DEKKER_FP16_INV_SCALE;
    }
}

/* Single-source Dekker 2-slice WMMA exact fold with ll term: c_hh += c_mid * 2^-11 + c_ll * 2^-22 (32x32 & 16x64). */
SCAR_DEV void scar_dev_dekker_wmma_fold_hll_frag(
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_hh,
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_mid,
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& c_ll
) {
    #pragma unroll
    for (int t = 0; t < c_hh.num_elements; ++t) {
        c_hh.x[t] = c_hh.x[t]
                  + c_mid.x[t] * SCAR_DEKKER_FP16_INV_SCALE
                  + c_ll.x[t]  * SCAR_DEKKER_FP16_INV_SCALE_SQ;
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
            scar_dev_dekker_wmma_fold_hl_frag(c_hh, c_mid);
        } else {
            scar_dev_dekker_wmma_fold_hll_frag(c_hh, c_mid, c_ll);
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
    double  acc8[8];
    int     acc_exp_a;
    int     acc_exp_b;
    uint8_t exp_init_a;
    uint8_t exp_init_b;
    uint8_t reanchors;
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
    acc.acc_exp_a  = 0;
    acc.acc_exp_b  = 0;
    acc.exp_init_a = 0u;
    acc.exp_init_b = 0u;
    acc.reanchors  = 0u;
    if (tid < 4) {
        sm.ext_warp[tid]     = 0u;
        sm.max_e_warp_a[tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        sm.max_e_warp_b[tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    }
    __syncthreads();
}

/* Flush persistent 32x32 WMMA fragments into acc.acc8 scaled by 2^(acc_exp_a + acc_exp_b) and optionally zero fragments. */
template <bool ResetFragments>
SCAR_DEV void scar_dev_dekker_wmma_acc32x32_flush_persist(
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
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh, acc.c_mid);
        wmma::store_matrix_sync(&sm.c_tmp[wm][wn], acc.c_hh, 36, wmma::mem_row_major);
        if constexpr (ResetFragments) {
            wmma::fill_fragment(acc.c_hh, 0.0f);
            wmma::fill_fragment(acc.c_mid, 0.0f);
        }
    }
    __syncthreads();
    double sc = scar_pow2_exact_f64(acc.acc_exp_a + acc.acc_exp_b);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int rm = idx >> 5;
        int cn = idx & 31;
        acc.acc8[u] += (double)scar_dev_sanitize(sm.c_tmp[rm][cn]) * sc;
    }
    __syncthreads();
#else
    (void)sm;
    (void)acc;
    (void)tid;
#endif
}

/* Direct-register anchored 32x32x64 persistent Dekker-WMMA step (0 f_stage SMEM round-trip for SymmetricA direct callers!) */
template <bool BExactHalf = false, bool SymmetricA = false, bool Contig16 = false>
SCAR_DEV void scar_dev_dekker_wmma_step_32x32_k64_persist_reg(
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    const float va[16],
    const float vb[16],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;

    /* One-time CTA-uniform dynamic exponent anchoring on first non-zero K-tile (0 overhead on subsequent tiles!) */
    scar_dev_dekker_init_anchor_from_reg<16, 128>(va, &acc.acc_exp_a, &acc.exp_init_a, warp, lane);
    if constexpr (SymmetricA) {
        acc.acc_exp_b  = acc.acc_exp_a;
        acc.exp_init_b = acc.exp_init_a;
    } else if constexpr (!BExactHalf) {
        scar_dev_dekker_init_anchor_from_reg<16, 128>(vb, &acc.acc_exp_b, &acc.exp_init_b, warp, lane);
    }

    int e_raw_a = SCAR_DEKKER_EXP_EMPTY_SENTINEL, e_raw_b = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int ext_a = scar_dev_dekker_pack_reg16_anchored<Contig16>(sm.a, va, sm.exp_a, sm.zero_a, acc.acc_exp_a, tid, &e_raw_a);
    int ext_b = 0;
    if constexpr (!BExactHalf && !SymmetricA) {
        ext_b = scar_dev_dekker_pack_reg16_anchored<Contig16>(sm.b, vb, sm.exp_b, sm.zero_b, acc.acc_exp_b, tid, &e_raw_b);
    }
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, (ext_a | ext_b) != 0) != 0u) ? 1u : 0u;
    int w_ea = scar_warp_reduce_max_i32(e_raw_a);
    if (lane == 0) {
        sm.ext_warp[warp]     = w_ext;
        sm.max_e_warp_a[warp] = w_ea;
    }
    if constexpr (!BExactHalf && !SymmetricA) {
        int w_eb = scar_warp_reduce_max_i32(e_raw_b);
        if (lane == 0) sm.max_e_warp_b[warp] = w_eb;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int is_ext = (int)(sm.ext_warp[0] | sm.ext_warp[1] | sm.ext_warp[2] | sm.ext_warp[3]);
    if (!is_ext) {
        int wm = (warp >> 1) * 16;
        int wn = (warp & 1) * 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> dummy_ll;
        scar_dev_dekker_wmma_mma_32x32_k64<false, BExactHalf, SymmetricA>(sm, acc.c_hh, acc.c_mid, dummy_ll, wm, wn);
        __syncthreads();
        return;
    }
    /* Read sm.max_e_warp_{a,b} BEFORE flush_32x32_k64_to_acc8's trailing __syncthreads() (0 WAR race, 0 extra barriers!) */
    int max_ea = SCAR_DEKKER_EXP_EMPTY_SENTINEL, max_eb = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    bool up_a = false, up_b = false;
    if (acc.reanchors < SCAR_DEKKER_MAX_REANCHORS) {
        up_a = scar_dev_dekker_check_upward_reanchor(
            sm.max_e_warp_a[0], sm.max_e_warp_a[1], sm.max_e_warp_a[2], sm.max_e_warp_a[3],
            acc.acc_exp_a, &max_ea
        );
        if constexpr (!BExactHalf && !SymmetricA) {
            up_b = scar_dev_dekker_check_upward_reanchor(
                sm.max_e_warp_b[0], sm.max_e_warp_b[1], sm.max_e_warp_b[2], sm.max_e_warp_b[3],
                acc.acc_exp_b, &max_eb
            );
        }
    }
#endif
    scar_dev_dekker_wmma_flush_32x32_k64_to_acc8<BExactHalf, SymmetricA>(sm, acc.acc8, tid);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    /* Upward re-anchor (at most SCAR_DEKKER_MAX_REANCHORS per CTA) if a later K-tile jumps > 16x above anchor */
    if (up_a || up_b) {
        scar_dev_dekker_wmma_acc32x32_flush_persist<true>(sm, acc, tid);
        if (up_a) {
            acc.acc_exp_a = max_ea;
            acc.exp_init_a = 1u;
            if constexpr (SymmetricA) {
                acc.acc_exp_b = max_ea;
                acc.exp_init_b = 1u;
            }
        }
        if constexpr (!BExactHalf && !SymmetricA) {
            if (up_b) {
                acc.acc_exp_b = max_eb;
                acc.exp_init_b = 1u;
            }
        }
        acc.reanchors += 1u;
    }
#endif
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
    scar_dev_dekker_wmma_step_32x32_k64_persist_reg<BExactHalf, SymmetricA>(sm, acc, va, vb, tid);
}

SCAR_DEV void scar_dev_dekker_wmma_acc32x32_finalize(
    ScarDekkerWmmaSmem32x32K64& sm,
    ScarDekkerWmmaAcc32x32& acc,
    int tid
) {
    scar_dev_dekker_wmma_acc32x32_flush_persist<false>(sm, acc, tid);
}

/* ============================================================================
 * 1C-bis. M5.13 128-Thread (4-Warp, 1x4 WMMA) Persistent 16x64x16 Dekker-WMMA
 *         Engine for Chunkwise WY (7.78 KiB SMEM, 0 B stack, 2^E dynamic anchor
 *         + exact per-row 2^E FP64 fallback on extreme tiles).
 *         Computes C[16, 64] += A[16, 16] @ B[64, 16]^T (1 or 2 B tiles sharing A).
 * ============================================================================ */

#define SCAR_WY_WMMA_K16_LDM 24u /* 16 + 8 halfs = 48 B -> 16B WMMA-aligned & 0 bank conflicts */

struct alignas(16) ScarDekkerWmma16x64K16 {
    uint16_t a_hi[16][SCAR_WY_WMMA_K16_LDM]; /* 768 B */
    uint16_t a_lo[16][SCAR_WY_WMMA_K16_LDM]; /* 768 B */
    uint16_t b_hi[64][SCAR_WY_WMMA_K16_LDM]; /* 3,072 B */
    uint16_t b_lo[64][SCAR_WY_WMMA_K16_LDM]; /* 3,072 B */
    int16_t  exp_a[16];                      /* 32 B */
    int16_t  exp_b[64];                      /* 128 B */
    uint8_t  zero_a[16];                     /* 16 B */
    uint8_t  zero_b[64];                     /* 64 B */
    uint32_t ext_warp[4];                    /* 16 B */
    int      max_e_warp_a[4];                /* 16 B */
    int      max_e_warp_b[4];                /* 16 B */
};                                           /* Total = 7,968 B */

struct ScarDekkerWmmaAcc16x64 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_mid;
#endif
    double  acc8[8]; /* thread (s_loc=tid>>3 in 0..15, c_sub=tid&7) owns cols c_sub + u*8 in 0..63 */
    int     acc_exp_a;
    int     acc_exp_b;
    uint8_t exp_init_a;
    uint8_t exp_init_b;
    uint8_t reanchors;
};

/* Reset persistent WMMA fragments & dynamic anchors between disjoint operand phases while preserving acc.acc8. */
SCAR_DEV void scar_dev_dekker_wmma_acc16x64_reset_phase(
    ScarDekkerWmmaAcc16x64& acc
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fill_fragment(acc.c_hh, 0.0f);
    nvcuda::wmma::fill_fragment(acc.c_mid, 0.0f);
#endif
    acc.acc_exp_a  = 0;
    acc.acc_exp_b  = 0;
    acc.exp_init_a = 0u;
    acc.exp_init_b = 0u;
    acc.reanchors  = 0u;
}

SCAR_DEV void scar_dev_dekker_wmma_acc16x64_init(
    ScarDekkerWmmaAcc16x64& acc
) {
    scar_dev_dekker_wmma_acc16x64_reset_phase(acc);
    #pragma unroll
    for (int u = 0; u < 8; ++u) acc.acc8[u] = 0.0;
}

/* Pack A[16, 16] from thread-owned pair va[2] (row r = tid>>3 in 0..15, cols 2*(tid&7)+{0,1}) into wm.a_{hi,lo}. */
SCAR_DEV int scar_dev_dekker_pack_16x16_anchored(
    ScarDekkerWmma16x64K16& wm,
    const float va[2],
    int base_exp,
    int tid,
    int* out_e_raw
) {
    int r   = tid >> 3;
    int sub = tid & 7;
    float v0 = scar_dev_sanitize(va[0]);
    float v1 = scar_dev_sanitize(va[1]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1, e_raw = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int is_ext = scar_dev_dekker_row_scale_2e_anchored(amax, base_exp, &s1, &s2, &e_r, &is_z, &is_fast, &e_raw);
    if (out_e_raw) *out_e_raw = e_raw;
    if (sub == 0) {
        wm.exp_a[r]  = (int16_t)e_r;
        wm.zero_a[r] = (uint8_t)is_z;
    }
    uint32_t hi2 = 0u, lo2 = 0u;
    scar_dev_dekker_pack_pair_u32(v0, v1, is_z, is_fast, s1, s2, &hi2, &lo2);
    *reinterpret_cast<uint32_t*>(&wm.a_hi[r][2 * sub]) = hi2;
    *reinterpret_cast<uint32_t*>(&wm.a_lo[r][2 * sub]) = lo2;
    return is_ext;
}

/* Pack B[64, 16] from thread-owned 8 floats vb[8] (row r = tid>>1 in 0..63, cols (tid&1)*8 + 0..7) into wm.b_{hi,lo}. */
SCAR_DEV int scar_dev_dekker_pack_64x16_anchored(
    ScarDekkerWmma16x64K16& wm,
    const float vb[8],
    int base_exp,
    int tid,
    int* out_e_raw
) {
    int r   = tid >> 1;
    int sub = tid & 1;
    float sv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sv[j] = scar_dev_sanitize(vb[j]);
        float av = fabsf(sv[j]);
        if (av > amax) amax = av;
    }
    amax = fmaxf(amax, __shfl_xor_sync(SCAR_FULL_WARP_MASK, amax, 1));

    float s1 = 1.0f, s2 = 1.0f;
    int e_r = 0, is_z = 1, is_fast = 1, e_raw = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int is_ext = scar_dev_dekker_row_scale_2e_anchored(amax, base_exp, &s1, &s2, &e_r, &is_z, &is_fast, &e_raw);
    if (out_e_raw) *out_e_raw = e_raw;
    if (sub == 0) {
        wm.exp_b[r]  = (int16_t)e_r;
        wm.zero_b[r] = (uint8_t)is_z;
    }
    int col0 = sub * 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t hi2 = 0u, lo2 = 0u;
        scar_dev_dekker_pack_pair_u32(sv[2 * j + 0], sv[2 * j + 1], is_z, is_fast, s1, s2, &hi2, &lo2);
        *reinterpret_cast<uint32_t*>(&wm.b_hi[r][col0 + 2 * j]) = hi2;
        *reinterpret_cast<uint32_t*>(&wm.b_lo[r][col0 + 2 * j]) = lo2;
    }
    return is_ext;
}

/* Flush persistent 16x64 WMMA fragments into acc.acc8 scaled by 2^(acc_exp_a + acc_exp_b). */
template <bool ResetFragments>
SCAR_DEV void scar_dev_dekker_wmma_acc16x64_flush_persist(
    ScarDekkerWmmaAcc16x64& acc,
    float s_c_tmp[16][64],
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int wn = (tid >> 5) * 16;
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh, acc.c_mid);
        wmma::store_matrix_sync(&s_c_tmp[0][wn], acc.c_hh, 64, wmma::mem_row_major);
        if constexpr (ResetFragments) {
            wmma::fill_fragment(acc.c_hh, 0.0f);
            wmma::fill_fragment(acc.c_mid, 0.0f);
        }
    }
    __syncthreads();
    int s_loc = tid >> 3;
    int c_sub = tid & 7;
    double sc = scar_pow2_exact_f64(acc.acc_exp_a + acc.acc_exp_b);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int c = c_sub + u * 8;
        acc.acc8[u] += (double)scar_dev_sanitize(s_c_tmp[s_loc][c]) * sc;
    }
    __syncthreads();
#else
    (void)acc;
    (void)s_c_tmp;
    (void)tid;
#endif
}

/* Single K=16 exact per-row 2^E tile flush into acc.acc8 (extreme-tile & non-WMMA fallback). */
SCAR_DEV void scar_dev_dekker_wmma_flush_16x64_k16_exact(
    const ScarDekkerWmma16x64K16& wm,
    double acc8[8],
    float s_c_tmp[16][64],
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        using namespace nvcuda;
        int wn = (tid >> 5) * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi, fb_lo;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_hh, c_mid, c_ll;
        wmma::fill_fragment(c_hh,  0.0f);
        wmma::fill_fragment(c_mid, 0.0f);
        wmma::fill_fragment(c_ll,  0.0f);
        wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&wm.a_hi[0][0]),  SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&wm.a_lo[0][0]),  SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&wm.b_hi[wn][0]), SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&wm.b_lo[wn][0]), SCAR_WY_WMMA_K16_LDM);
        wmma::mma_sync(c_hh,  fa_hi, fb_hi, c_hh);
        wmma::mma_sync(c_mid, fa_lo, fb_hi, c_mid);
        wmma::mma_sync(c_mid, fa_hi, fb_lo, c_mid);
        wmma::mma_sync(c_ll,  fa_lo, fb_lo, c_ll);
        scar_dev_dekker_wmma_fold_hll_frag(c_hh, c_mid, c_ll);
        wmma::store_matrix_sync(&s_c_tmp[0][wn], c_hh, 64, wmma::mem_row_major);
    }
#else
    {
        int s_loc = tid >> 3;
        int c_sub = tid & 7;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = c_sub + u * 8;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float af = scar_dev_dekker_join_u16_to_f32(wm.a_hi[s_loc][k], wm.a_lo[s_loc][k]);
                float bf = scar_dev_dekker_join_u16_to_f32(wm.b_hi[c][k],     wm.b_lo[c][k]);
                sum += af * bf;
            }
            s_c_tmp[s_loc][c] = sum;
        }
    }
#endif
    __syncthreads();
    int s_loc = tid >> 3;
    int c_sub = tid & 7;
    if (!wm.zero_a[s_loc]) {
        int ea = (int)wm.exp_a[s_loc];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = c_sub + u * 8;
            if (!wm.zero_b[c]) {
                acc8[u] += (double)scar_dev_sanitize(s_c_tmp[s_loc][c]) * scar_pow2_exact_f64(ea + (int)wm.exp_b[c]);
            }
        }
    }
    __syncthreads();
}

/* Consume already-packed A in wm.a_{hi,lo} with newly-packed B (vb[8]) into persistent acc (single B step). */
SCAR_DEV void scar_dev_dekker_wmma_step_16x64_k16_with_packed_a(
    ScarDekkerWmma16x64K16& wm,
    ScarDekkerWmmaAcc16x64& acc,
    const float vb[8],
    int ext_a,
    int max_ea_tile,
    bool allow_reanchor_a,
    float s_c_tmp[16][64],
    int tid,
    bool* out_want_reanchor_a = nullptr
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    scar_dev_dekker_init_anchor_from_reg<8, 128>(vb, &acc.acc_exp_b, &acc.exp_init_b, warp, lane);

    int e_raw_b = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int ext_b = scar_dev_dekker_pack_64x16_anchored(wm, vb, acc.acc_exp_b, tid, &e_raw_b);
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, (ext_a | ext_b) != 0) != 0u) ? 1u : 0u;
    int w_eb = scar_warp_reduce_max_i32(e_raw_b);
    if (lane == 0) {
        wm.ext_warp[warp]     = w_ext;
        wm.max_e_warp_b[warp] = w_eb;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int is_ext = (int)(wm.ext_warp[0] | wm.ext_warp[1] | wm.ext_warp[2] | wm.ext_warp[3]);
    if (!is_ext) {
        using namespace nvcuda;
        int wn = warp * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa_hi, fa_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_hi, fb_lo;
        wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&wm.a_hi[0][0]),  SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&wm.a_lo[0][0]),  SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fb_hi, reinterpret_cast<const __half*>(&wm.b_hi[wn][0]), SCAR_WY_WMMA_K16_LDM);
        wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&wm.b_lo[wn][0]), SCAR_WY_WMMA_K16_LDM);
        wmma::mma_sync(acc.c_hh,  fa_hi, fb_hi, acc.c_hh);
        wmma::mma_sync(acc.c_mid, fa_lo, fb_hi, acc.c_mid);
        wmma::mma_sync(acc.c_mid, fa_hi, fb_lo, acc.c_mid);
        __syncthreads();
        if (out_want_reanchor_a) *out_want_reanchor_a = false;
        return;
    }
    int max_ea_chk = SCAR_DEKKER_EXP_EMPTY_SENTINEL, max_eb = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    bool up_a = false, up_b = false;
    if (acc.reanchors < SCAR_DEKKER_MAX_REANCHORS) {
        up_a = scar_dev_dekker_check_upward_reanchor(
            max_ea_tile, max_ea_tile, max_ea_tile, max_ea_tile, acc.acc_exp_a, &max_ea_chk
        );
        up_b = scar_dev_dekker_check_upward_reanchor(
            wm.max_e_warp_b[0], wm.max_e_warp_b[1], wm.max_e_warp_b[2], wm.max_e_warp_b[3],
            acc.acc_exp_b, &max_eb
        );
    }
#else
    (void)max_ea_tile;
    (void)allow_reanchor_a;
#endif
    scar_dev_dekker_wmma_flush_16x64_k16_exact(wm, acc.acc8, s_c_tmp, tid);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (out_want_reanchor_a) *out_want_reanchor_a = up_a;
    if ((allow_reanchor_a && up_a) || up_b) {
        scar_dev_dekker_wmma_acc16x64_flush_persist<true>(acc, s_c_tmp, tid);
        if (allow_reanchor_a && up_a) {
            acc.acc_exp_a  = max_ea_tile;
            acc.exp_init_a = 1u;
        }
        if (up_b) {
            acc.acc_exp_b  = max_eb;
            acc.exp_init_b = 1u;
        }
        acc.reanchors += 1u;
    }
#else
    if (out_want_reanchor_a) *out_want_reanchor_a = false;
#endif
}

/* Pack A[16,16] once and compute C1 += A @ B1^T (and optional C2 += A @ B2^T reusing packed A!). */
template <bool DualB = false>
SCAR_DEV void scar_dev_dekker_wmma_step_16x64_k16_persist(
    ScarDekkerWmma16x64K16& wm,
    ScarDekkerWmmaAcc16x64& acc1,
    ScarDekkerWmmaAcc16x64* acc2_opt,
    const float va[2],
    const float vb1[8],
    const float vb2[8],
    float s_c_tmp[16][64],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;

    scar_dev_dekker_init_anchor_from_reg<2, 128>(va, &acc1.acc_exp_a, &acc1.exp_init_a, warp, lane);
    if constexpr (DualB) {
        acc2_opt->acc_exp_a  = acc1.acc_exp_a;
        acc2_opt->exp_init_a = acc1.exp_init_a;
    }

    int e_raw_a = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int ext_a = scar_dev_dekker_pack_16x16_anchored(wm, va, acc1.acc_exp_a, tid, &e_raw_a);
    int w_ea = scar_warp_reduce_max_i32(e_raw_a);
    if (lane == 0) wm.max_e_warp_a[warp] = w_ea;
    __syncthreads();
    int max_ea = wm.max_e_warp_a[0];
    if (wm.max_e_warp_a[1] > max_ea) max_ea = wm.max_e_warp_a[1];
    if (wm.max_e_warp_a[2] > max_ea) max_ea = wm.max_e_warp_a[2];
    if (wm.max_e_warp_a[3] > max_ea) max_ea = wm.max_e_warp_a[3];
    __syncthreads();

    if constexpr (!DualB) {
        (void)acc2_opt;
        (void)vb2;
        scar_dev_dekker_wmma_step_16x64_k16_with_packed_a(
            wm, acc1, vb1, ext_a, max_ea, true, s_c_tmp, tid, nullptr
        );
    } else {
        bool want_a1 = false, want_a2 = false;
        scar_dev_dekker_wmma_step_16x64_k16_with_packed_a(
            wm, acc1, vb1, ext_a, max_ea, false, s_c_tmp, tid, &want_a1
        );
        scar_dev_dekker_wmma_step_16x64_k16_with_packed_a(
            wm, *acc2_opt, vb2, ext_a, max_ea, false, s_c_tmp, tid, &want_a2
        );
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if ((want_a1 || want_a2) && acc1.reanchors < SCAR_DEKKER_MAX_REANCHORS &&
            acc2_opt->reanchors < SCAR_DEKKER_MAX_REANCHORS) {
            scar_dev_dekker_wmma_acc16x64_flush_persist<true>(acc1, s_c_tmp, tid);
            scar_dev_dekker_wmma_acc16x64_flush_persist<true>(*acc2_opt, s_c_tmp, tid);
            acc1.acc_exp_a      = max_ea;
            acc1.exp_init_a     = 1u;
            acc1.reanchors     += 1u;
            acc2_opt->acc_exp_a = max_ea;
            acc2_opt->exp_init_a = 1u;
            acc2_opt->reanchors += 1u;
        }
#endif
    }
}

SCAR_DEV void scar_dev_dekker_wmma_acc16x64_finalize(
    ScarDekkerWmmaAcc16x64& acc,
    float s_c_tmp[16][64],
    int tid
) {
    scar_dev_dekker_wmma_acc16x64_flush_persist<false>(acc, s_c_tmp, tid);
}

/* ============================================================================
 * 1D. High-Throughput M5.10 256-Thread (8-Warp, 1x2 WMMA/Warp, 2 CTAs/SM) Anchored
 *     Persistent-WMMA Engines
 *     - Bijective 64-bit 2D CTA Grid Swizzle (L2 Cache Reuse across M/X-tiles!)
 *     - 64x64x32 Full 2-Slice Engine (44.48 KiB < 48 KiB, 32 acc regs, 2 CTAs/SM,
 *       overlapped non-blocking LDG.128 prefetch + XOR-swizzled STS.128 for UVV tile_grad)
 *     - 2-Stage Double-Buffered 64x64x32 E8 Engines:
 *         * 1D-bis Exact Mixed-Scale Fallback (30.52 KiB < 48 KiB, __launch_bounds__(256, 1) 0 B spill)
 *         * 1D-ter M5.11 Zero-Spill Fast/Pre-Packed (30.00 KiB < 48 KiB, 2 CTAs/SM, 0 B spill)
 * ============================================================================ */

/* Exact 64-bit bijective 2D CTA grid swizzle: groups `group_x` consecutive X-tiles across all Y-tiles
 * so large shared X-operand slabs stay L2-resident (eliminating 10x-30x HBM thrashing on A100 40MB L2). */
SCAR_DEV void scar_dev_swizzle_grid2d_group_x(
    uint32_t bx,
    uint32_t by,
    uint32_t gx,
    uint32_t gy,
    uint32_t group_x,
    uint32_t* out_x,
    uint32_t* out_y
) {
    if (group_x <= 1u || gx <= 1u || gy <= 1u) {
        *out_x = bx;
        *out_y = by;
        return;
    }
    const uint64_t linear   = (uint64_t)by * (uint64_t)gx + (uint64_t)bx;
    const uint64_t group_sz = (uint64_t)group_x * (uint64_t)gy;
    const uint64_t group_id = linear / group_sz;
    const uint64_t rem      = linear - group_id * group_sz;
    const uint32_t first_x  = (uint32_t)(group_id * (uint64_t)group_x);
    const uint32_t rem_x    = gx - first_x;
    const uint32_t width    = (rem_x < group_x) ? rem_x : group_x;
    *out_y = (uint32_t)(rem / (uint64_t)width);
    *out_x = first_x + (uint32_t)(rem % (uint64_t)width);
}

/* Cooperative 256-thread zero-fill of a global TileM x TileN output patch [m0..m0+TileM, n0..n0+TileN) (bounds-guarded). */
template <int TileM, int TileN>
SCAR_DEV void scar_dev_zero_tile_256t(
    float* d_out,
    size_t m0,
    size_t n0,
    size_t row_lim,
    size_t col_lim,
    size_t out_stride,
    int tid
) {
    static_assert(((TileM * TileN) & 255) == 0 && (TileN == 64 || TileN == 128), "TileM*TileN must be mult-256 and TileN in {64, 128}");
    constexpr int kIters = (TileM * TileN) >> 8;
    constexpr int kShift = (TileN == 128) ? 7 : 6;
    constexpr int kMask  = TileN - 1;
    #pragma unroll
    for (int u = 0; u < kIters; ++u) {
        int idx = tid + u * 256;
        size_t gm = m0 + (size_t)(idx >> kShift);
        size_t gn = n0 + (size_t)(idx & kMask);
        if (gm < row_lim && gn < col_lim) {
            d_out[gm * out_stride + gn] = 0.0f;
        }
    }
}

/* Cooperative 256-thread zero-fill of a global 64x64 output patch [m0..m0+63, n0..n0+63] (bounds-guarded). */
SCAR_DEV void scar_dev_zero_tile_64x64_256t(
    float* d_out,
    size_t m0,
    size_t n0,
    size_t row_lim,
    size_t col_lim,
    size_t out_stride,
    int tid
) {
    scar_dev_zero_tile_256t<64, 64>(d_out, m0, n0, row_lim, col_lim, out_stride, tid);
}

struct alignas(16) ScarDekkerStage64x64Full {
    uint16_t a_hi[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B */
    uint16_t a_lo[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B */
    uint16_t b_hi[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B */
    uint16_t b_lo[64][SCAR_DEKKER_K32_SMEM_LDM]; /* 5,120 B */
};                                               /* 20,480 B */

struct alignas(16) ScarDekkerWmmaSmem64x64K32Full {
    union {
        ScarDekkerStage64x64Full ab;    /* 20,480 B */
        struct {
            float a[32][64];            /* 8,192 B (XOR-swizzled c^((k>>3)<<3), 0 bank conflicts!) */
            float b[32][64];            /* 8,192 B (XOR-swizzled c^((k>>3)<<3), 0 bank conflicts!) */
        } tr;                           /* 16,384 B <= 20,480 B (0 extra SMEM!) */
    } u;
    float    t_tmp[8][16][16];          /* 8,192 B (disjoint per-warp 16x16 scratch, 8 warps, ldm=16) */
    float    c_acc[64][64];             /* 16,384 B (epilogue + rare exact-2E acc, ldm=64) */
    int16_t  exp_a[64];                 /* 128 B */
    int16_t  exp_b[64];                 /* 128 B */
    uint8_t  zero_a[64];                /* 64 B */
    uint8_t  zero_b[64];                /* 64 B */
    uint32_t ext_warp[8];               /* 32 B */
    int      max_e_warp_a[8];           /* 32 B */
    int      max_e_warp_b[8];           /* 32 B */
    int      has_exact;                 /* 4 B */
};

/* M5.12 2-Stage Double-Buffered 64x64x32 Pre-Packed Full Dekker SMEM (41,216 B = 40.25 KiB < 48 KiB!) */
struct alignas(16) ScarDekkerWmmaSmem64x64K32FullPrepack {
    union {
        ScarDekkerStage64x64Full st[2]; /* 40,960 B = 40.00 KiB (2-stage overlapped LDG.128 + 12x HMMA) */
        float t_tmp[8][16][16];         /* 8,192 B (reused only in epilogue after __syncthreads) */
    } u;
    int16_t exp_a[64];                  /* 128 B */
    int16_t exp_b[64];                  /* 128 B */
};

struct ScarDekkerWmmaAcc64x64Full {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2];
#endif
    int     acc_exp_a;
    int     acc_exp_b;
    uint8_t exp_init_a;
    uint8_t exp_init_b;
    uint8_t reanchors;
};

SCAR_DEV void scar_dev_dekker_wmma_64x64_full_init(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64Full& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::fill_fragment(acc.c_hh[ni], 0.0f);
        nvcuda::wmma::fill_fragment(acc.c_lh[ni], 0.0f);
    }
#else
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        sm.c_acc[idx >> 6][idx & 63] = 0.0f;
    }
#endif
    acc.acc_exp_a  = 0;
    acc.acc_exp_b  = 0;
    acc.exp_init_a = 0u;
    acc.exp_init_b = 0u;
    acc.reanchors  = 0u;
    if (tid < 8) {
        sm.ext_warp[tid]     = 0u;
        sm.max_e_warp_a[tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        sm.max_e_warp_b[tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    }
    if (tid == 0) sm.has_exact = 0;
    __syncthreads();
}

/* Single-source 16B-alignment + full-64-col bounds predicate for vectorized float4 (LDG.128) tile staging. */
SCAR_DEV bool scar_dev_tile64_vec4_aligned(
    const float* src,
    size_t stride,
    size_t col_start,
    size_t col_lim
) {
    return (col_lim > col_start) && ((col_lim - col_start) >= 64u) &&
           ((stride & 3u) == 0u) && (((uintptr_t)(src + col_start) & 15u) == 0u);
}

/* Non-blocking 256-thread coalesced LDG.128 (float4) prefetch of a 32x64 tile [t0..t0+31][col0..col0+63].
 * Deliberately performs ZERO ALU on loaded lanes so LDG.128 overlaps with Tensor Core HMMA!
 * Clamping/sanitization happens on consumption in scar_dev_store_32x64_swizzled_256t. */
SCAR_DEV void scar_dev_prefetch_32x64_swizzled_256t(
    const float* src,
    size_t t0,
    size_t t_end,
    size_t stride,
    size_t col_start,
    size_t col_lim,
    int tid,
    float4 out_v4[2]
) {
    const bool vec4_aligned = scar_dev_tile64_vec4_aligned(src, stride, col_start, col_lim);
    const int row0 = tid >> 4;          /* 0..15 (16 rows/pass, 16 threads = 64 floats/row = 2x128B cache lines!) */
    const int c4   = (tid & 15) << 2;   /* 0, 4, ..., 60 */
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int k = row0 + (u << 4);  /* 0..31 */
        const size_t gn = t0 + (size_t)k;
        float4 v4 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (gn < t_end) {
            const size_t row_off = gn * stride + col_start + (size_t)c4;
            if (vec4_aligned) {
                v4 = *reinterpret_cast<const float4*>(src + row_off);
            } else {
                const size_t c_base = col_start + (size_t)c4;
                if (c_base + 0u < col_lim) v4.x = src[row_off + 0u];
                if (c_base + 1u < col_lim) v4.y = src[row_off + 1u];
                if (c_base + 2u < col_lim) v4.z = src[row_off + 2u];
                if (c_base + 3u < col_lim) v4.w = src[row_off + 3u];
            }
        }
        out_v4[u] = v4;
    }
}

/* Sanitizes prefetched float4 lanes and commits via 128-bit STS.128 into XOR-swizzled 32x64 SMEM (0 bank conflicts!). */
SCAR_DEV void scar_dev_store_32x64_swizzled_256t(
    float dst_tr[32][64],
    const float4 in_v4[2],
    int tid
) {
    const int row0 = tid >> 4;
    const int c4   = (tid & 15) << 2;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int k = row0 + (u << 4);
        const int c_swz = c4 ^ ((k >> 3) << 3);
        float4 v4;
        v4.x = scar_dev_clamp_finite(in_v4[u].x, -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32);
        v4.y = scar_dev_clamp_finite(in_v4[u].y, -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32);
        v4.z = scar_dev_clamp_finite(in_v4[u].z, -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32);
        v4.w = scar_dev_clamp_finite(in_v4[u].w, -SCAR_SAT_FP32_AMAX_FALLBACK_F32, SCAR_SAT_FP32_AMAX_FALLBACK_F32);
        *reinterpret_cast<float4*>(&dst_tr[k][c_swz]) = v4;
    }
}

/* Bank-conflict-free 256-thread transpose read from XOR-swizzled 32x64 SMEM into row-major reg8 (r=tid>>2, k=(tid&3)*8+j). */
SCAR_DEV void scar_dev_load_reg8_from_swizzled_32x64_256t(
    const float src_tr[32][64],
    float out8[8],
    int tid
) {
    const int r      = tid >> 2;        /* 0..63 */
    const int sub    = tid & 3;         /* 0..3  */
    const int k_base = sub << 3;        /* 0, 8, 16, 24 */
    const int c_swz  = r ^ (sub << 3);  /* constant across j=0..7; all 32 warp lanes hit 32 distinct banks! */
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out8[j] = src_tr[k_base + j][c_swz];
    }
}

/* Single-source direct register->SMEM 128-bit (uint4 STS.128) 64x32 anchored Dekker packer for 256 threads
 * (row-major 4 threads/row: r = tid>>2, sub = tid&3, col0 = sub*8). Shared by 64x64 E8 and 64x64 Full UVV! */
SCAR_DEV int scar_dev_dekker_pack_64x32_slice_from_reg8(
    uint16_t dst_hi[64][SCAR_DEKKER_K32_SMEM_LDM],
    uint16_t dst_lo[64][SCAR_DEKKER_K32_SMEM_LDM],
    int16_t dst_exp[64],
    uint8_t dst_zero[64],
    const float vals8[8],
    int base_exp,
    int tid,
    int* out_e_raw
) {
    int r    = tid >> 2;
    int sub  = tid & 3;
    int col0 = sub << 3; /* 0, 8, 16, 24 -> 16B aligned inside [64][40] (row stride = 80B) */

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
    int e_r = 0, is_z = 1, is_fast = 1, e_raw = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int is_ext = scar_dev_dekker_row_scale_2e_anchored(amax, base_exp, &s1, &s2, &e_r, &is_z, &is_fast, &e_raw);
    if (out_e_raw) *out_e_raw = e_raw;
    if (sub == 0) {
        dst_exp[r]  = (int16_t)e_r;
        dst_zero[r] = (uint8_t)is_z;
    }

    uint4 hi4, lo4;
    scar_dev_dekker_pack_pair_u32(sv[0], sv[1], is_z, is_fast, s1, s2, &hi4.x, &lo4.x);
    scar_dev_dekker_pack_pair_u32(sv[2], sv[3], is_z, is_fast, s1, s2, &hi4.y, &lo4.y);
    scar_dev_dekker_pack_pair_u32(sv[4], sv[5], is_z, is_fast, s1, s2, &hi4.z, &lo4.z);
    scar_dev_dekker_pack_pair_u32(sv[6], sv[7], is_z, is_fast, s1, s2, &hi4.w, &lo4.w);
    *reinterpret_cast<uint4*>(&dst_hi[r][col0]) = hi4;
    *reinterpret_cast<uint4*>(&dst_lo[r][col0]) = lo4;
    return is_ext;
}

/* Direct register packer for BOTH A[64, 32] and B[64, 32] (row-major reg8 from coalesced swizzled SMEM) into ScarDekkerWmmaSmem64x64K32Full. */
SCAR_DEV void scar_dev_dekker_pack_ab64x32_from_reg8(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64Full& acc,
    const float va8[8],
    const float vb8[8],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    scar_dev_dekker_init_anchor_from_reg<8, 256>(va8, &acc.acc_exp_a, &acc.exp_init_a, warp, lane);
    scar_dev_dekker_init_anchor_from_reg<8, 256>(vb8, &acc.acc_exp_b, &acc.exp_init_b, warp, lane);
    int e_raw_a = SCAR_DEKKER_EXP_EMPTY_SENTINEL, e_raw_b = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int ext_a = scar_dev_dekker_pack_64x32_slice_from_reg8(
        sm.u.ab.a_hi, sm.u.ab.a_lo, sm.exp_a, sm.zero_a, va8, acc.acc_exp_a, tid, &e_raw_a
    );
    int ext_b = scar_dev_dekker_pack_64x32_slice_from_reg8(
        sm.u.ab.b_hi, sm.u.ab.b_lo, sm.exp_b, sm.zero_b, vb8, acc.acc_exp_b, tid, &e_raw_b
    );
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, (ext_a | ext_b) != 0) != 0u) ? 1u : 0u;
    int w_ea = scar_warp_reduce_max_i32(e_raw_a);
    int w_eb = scar_warp_reduce_max_i32(e_raw_b);
    if (lane == 0) {
        sm.ext_warp[warp]     = w_ext;
        sm.max_e_warp_a[warp] = w_ea;
        sm.max_e_warp_b[warp] = w_eb;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* K=32 1x2 WMMA inner loop for 8-warp 64x64 Full 2-slice tiles (32 live acc regs -> 0 spills!).
 * Shared by both ScarDekkerWmmaSmem64x64K32Full (fallback) and ScarDekkerWmmaSmem64x64K32FullPrepack (2-stage fast)! */
SCAR_DEV void scar_dev_dekker_wmma_mma_64x64_k32_full(
    const ScarDekkerStage64x64Full& ab,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2],
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_mid[2],
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
        wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&ab.a_hi[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::load_matrix_sync(fb[ni], reinterpret_cast<const __half*>(&ab.b_hi[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::mma_sync(c_hh[ni], fa, fb[ni], c_hh[ni]);
        }
        {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_lo[2];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::load_matrix_sync(fb_lo[ni], reinterpret_cast<const __half*>(&ab.b_lo[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                wmma::mma_sync(c_mid[ni], fa, fb_lo[ni], c_mid[ni]);
            }
        }
        wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&ab.a_lo[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::mma_sync(c_mid[ni], fa, fb[ni], c_mid[ni]);
        }
    }
}

/* Low-register 1x1 subtile K=32 exact-2E fallback for 8-warp 64x64 Full tiles */
SCAR_DEV void scar_dev_dekker_wmma_ext_64x64_k32_full_1x1(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    int warp,
    int lane,
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll 1
    for (int ni = 0; ni < 2; ++ni) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> t_hh, t_lh;
        wmma::fill_fragment(t_hh, 0.0f);
        wmma::fill_fragment(t_lh, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&sm.u.ab.a_hi[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::load_matrix_sync(fb, reinterpret_cast<const __half*>(&sm.u.ab.b_hi[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::mma_sync(t_hh, fa, fb, t_hh);
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_lo;
                wmma::load_matrix_sync(fb_lo, reinterpret_cast<const __half*>(&sm.u.ab.b_lo[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
                wmma::mma_sync(t_lh, fa, fb_lo, t_lh);
            }
            wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&sm.u.ab.a_lo[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::mma_sync(t_lh, fa, fb, t_lh);
        }
        scar_dev_dekker_wmma_fold_hl_frag(t_hh, t_lh);
        wmma::store_matrix_sync(&sm.t_tmp[warp][0][0], t_hh, 16, wmma::mem_row_major);
        __syncwarp(SCAR_FULL_WARP_MASK);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = lane + u * 32;
            int r = idx >> 4;
            int c = idx & 15;
            int rm = wm_base + r;
            int cn = wn_base + ni * 16 + c;
            if (!sm.zero_a[rm] && !sm.zero_b[cn]) {
                double sc = scar_pow2_exact_f64((int)sm.exp_a[rm] + (int)sm.exp_b[cn]);
                double add_d = (double)scar_dev_sanitize(sm.t_tmp[warp][r][c]) * sc;
                sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + add_d);
            }
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
    }
}

/* 1x2 persistent fragment flush into sm.c_acc scaled by 2^acc_e_tot (DirectStore vs additive FP64 merge) */
template <bool DirectStore, bool ResetFragments>
SCAR_DEV void scar_dev_dekker_wmma_merge_64x64_to_cacc(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64Full& acc,
    double acc_scale_d,
    int warp,
    int lane,
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh[ni], acc.c_lh[ni]);
        if constexpr (DirectStore) {
            wmma::store_matrix_sync(&sm.c_acc[wm_base][wn_base + ni * 16],
                                    acc.c_hh[ni], 64, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(&sm.t_tmp[warp][0][0], acc.c_hh[ni], 16, wmma::mem_row_major);
            __syncwarp(SCAR_FULL_WARP_MASK);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = lane + u * 32;
                int r = idx >> 4;
                int c = idx & 15;
                int rm = wm_base + r;
                int cn = wn_base + ni * 16 + c;
                double add_d = (double)scar_dev_sanitize(sm.t_tmp[warp][r][c]) * acc_scale_d;
                sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + add_d);
            }
            __syncwarp(SCAR_FULL_WARP_MASK);
        }
        if constexpr (ResetFragments) {
            wmma::fill_fragment(acc.c_hh[ni], 0.0f);
            wmma::fill_fragment(acc.c_lh[ni], 0.0f);
        }
    }
}
#endif

/* Executes 1 K=32 step on 64x64 Full 2-Slice Dekker tile after caller packs A & B and issues __syncthreads()
 * (+ optional non-blocking prefetch of next tile's LDG.128 right before calling!). */
SCAR_DEV void scar_dev_dekker_wmma_step_64x64_k32_full_presynced(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64Full& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        uint32_t ext_or = (sm.ext_warp[0] | sm.ext_warp[1] | sm.ext_warp[2] | sm.ext_warp[3]) |
                          (sm.ext_warp[4] | sm.ext_warp[5] | sm.ext_warp[6] | sm.ext_warp[7]);
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm_base = (warp >> 1) * 16;
        int wn_base = (warp & 1) * 32;

        if (!ext_or) {
            scar_dev_dekker_wmma_mma_64x64_k32_full(sm.u.ab, acc.c_hh, acc.c_lh, wm_base, wn_base);
            __syncthreads();
            return;
        }

        const bool had_exact = (sm.has_exact != 0);
        int max_ea = SCAR_DEKKER_EXP_EMPTY_SENTINEL, max_eb = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        bool up_a = false, up_b = false;
        if (acc.reanchors < SCAR_DEKKER_MAX_REANCHORS) {
            up_a = scar_dev_dekker_check_upward_reanchor8(
                sm.max_e_warp_a[0], sm.max_e_warp_a[1], sm.max_e_warp_a[2], sm.max_e_warp_a[3],
                sm.max_e_warp_a[4], sm.max_e_warp_a[5], sm.max_e_warp_a[6], sm.max_e_warp_a[7],
                acc.acc_exp_a, &max_ea
            );
            up_b = scar_dev_dekker_check_upward_reanchor8(
                sm.max_e_warp_b[0], sm.max_e_warp_b[1], sm.max_e_warp_b[2], sm.max_e_warp_b[3],
                sm.max_e_warp_b[4], sm.max_e_warp_b[5], sm.max_e_warp_b[6], sm.max_e_warp_b[7],
                acc.acc_exp_b, &max_eb
            );
        }
        if (!had_exact) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                int idx = tid + u * 256;
                sm.c_acc[idx >> 6][idx & 63] = 0.0f;
            }
            __syncthreads();
            if (tid == 0) sm.has_exact = 1;
        }
        scar_dev_dekker_wmma_ext_64x64_k32_full_1x1(sm, warp, lane, wm_base, wn_base);
        __syncthreads();

        if (up_a || up_b) {
            double old_sc = scar_pow2_exact_f64(acc.acc_exp_a + acc.acc_exp_b);
            scar_dev_dekker_wmma_merge_64x64_to_cacc<false, true>(sm, acc, old_sc, warp, lane, wm_base, wn_base);
            if (up_a) { acc.acc_exp_a = max_ea; acc.exp_init_a = 1u; }
            if (up_b) { acc.acc_exp_b = max_eb; acc.exp_init_b = 1u; }
            acc.reanchors += 1u;
            __syncthreads();
        }
    }
#else
    {
        (void)acc;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int rm = idx >> 6;
            int cn = idx & 63;
            if (!sm.zero_a[rm] && !sm.zero_b[cn]) {
                double sum = 0.0;
                for (int k = 0; k < 32; ++k) {
                    float a_f = __half2float(__ushort_as_half(sm.u.ab.a_hi[rm][k]))
                              + __half2float(__ushort_as_half(sm.u.ab.a_lo[rm][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                    float b_f = __half2float(__ushort_as_half(sm.u.ab.b_hi[cn][k]))
                              + __half2float(__ushort_as_half(sm.u.ab.b_lo[cn][k])) * SCAR_DEKKER_FP16_INV_SCALE;
                    sum += (double)a_f * (double)b_f;
                }
                double sc = scar_pow2_exact_f64((int)sm.exp_a[rm] + (int)sm.exp_b[cn]);
                sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)sm.c_acc[rm][cn] + sum * sc);
            }
        }
        if (tid == 0) sm.has_exact = 1;
        __syncthreads();
    }
#endif
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_full_finalize(
    ScarDekkerWmmaSmem64x64K32Full& sm,
    ScarDekkerWmmaAcc64x64Full& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm_base = (warp >> 1) * 16;
        int wn_base = (warp & 1) * 32;
        int acc_e_tot = acc.acc_exp_a + acc.acc_exp_b;
        double acc_sc = scar_pow2_exact_f64(acc_e_tot);

        if (!sm.has_exact) {
            scar_dev_dekker_wmma_merge_64x64_to_cacc<true, false>(sm, acc, 1.0, warp, lane, wm_base, wn_base);
            __syncthreads();
            if (acc_e_tot != 0) {
                #pragma unroll
                for (int u = 0; u < 16; ++u) {
                    int idx = tid + u * 256;
                    int rm = idx >> 6;
                    int cn = idx & 63;
                    sm.c_acc[rm][cn] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(sm.c_acc[rm][cn]) * acc_sc);
                }
                __syncthreads();
            }
        } else {
            scar_dev_dekker_wmma_merge_64x64_to_cacc<false, false>(sm, acc, acc_sc, warp, lane, wm_base, wn_base);
            __syncthreads();
        }
    }
#else
    (void)sm;
    (void)acc;
    (void)tid;
#endif
}

/* ============================================================================
 * 1D-bis. 2-Stage Double-Buffered 256-Thread (8-Warp, 1x2 WMMA/Warp)
 *         64x64x32 Exact Mixed-Scale Fallback E8 Engine (30.52 KiB SMEM < 48 KiB, 32 acc regs)
 *         Shared by scar_e8_vernier_ternary_gemm_fwd_kernel & scar_e8_vernier_bwd_dxrot_kernel.
 * ============================================================================ */

union alignas(16) ScarDekkerStage64x64E8 {
    struct {
        uint16_t a_hi[64][SCAR_DEKKER_K32_SMEM_LDM];  /* 5,120 B (ldm=40, 16B aligned) */
        uint16_t a_lo[64][SCAR_DEKKER_K32_SMEM_LDM];  /* 5,120 B */
        uint16_t b_hi[64][SCAR_DEKKER_K32_SMEM_LDM];  /* 5,120 B (0.0-ULP exact E8 + Vernier __half) */
    } ab;                                             /* 15,360 B */
    float t_tmp[8][16][16];                           /*  8,192 B (disjoint per-warp scratch on idle stage!) */
};

struct alignas(16) ScarDekkerWmmaSmem64x64K32E8 {
    union {
        ScarDekkerStage64x64E8 st[2];                 /* 30,720 B (2 stages -> 1-barrier double buffering!) */
        float c_acc[64][64];                          /* 16,384 B (epilogue single-shot flush <= 30,720 B!) */
    } u;
    int16_t  exp_a[2][64];                            /*    256 B */
    uint8_t  zero_a[2][64];                           /*    128 B */
    uint32_t ext_warp[2][8];                          /*     64 B */
    int      max_e_warp_a[2][8];                      /*     64 B */
    int      has_exact;                               /*      4 B */
};

struct ScarDekkerWmmaAcc64x64E8 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2];
#endif
    int     acc_exp_a;
    uint8_t exp_init_a;
    uint8_t reanchors;
};

SCAR_DEV void scar_dev_dekker_wmma_64x64_e8_init(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::fill_fragment(acc.c_hh[ni], 0.0f);
        nvcuda::wmma::fill_fragment(acc.c_lh[ni], 0.0f);
    }
#endif
    acc.acc_exp_a  = 0;
    acc.exp_init_a = 0u;
    acc.reanchors  = 0u;
    if (tid < 8) {
        sm.ext_warp[0][tid]     = 0u;
        sm.ext_warp[1][tid]     = 0u;
        sm.max_e_warp_a[0][tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        sm.max_e_warp_a[1][tid] = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    }
    if (tid == 0) sm.has_exact = 0;
    __syncthreads();
}

/* Pack 8 sanitized floats of row r=(tid>>2), quarter=(tid&3)*8 directly into sm.u.st[stage].ab.a_{hi,lo}. */
SCAR_DEV void scar_dev_dekker_pack_a64x32_stage_from_reg8(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int stage,
    const float vals8[8],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    scar_dev_dekker_init_anchor_from_reg<8, 256>(vals8, &acc.acc_exp_a, &acc.exp_init_a, warp, lane);
    int e_raw_a = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
    int is_ext = scar_dev_dekker_pack_64x32_slice_from_reg8(
        sm.u.st[stage].ab.a_hi, sm.u.st[stage].ab.a_lo,
        sm.exp_a[stage], sm.zero_a[stage],
        vals8, acc.acc_exp_a, tid, &e_raw_a
    );
    uint32_t w_ext = (__ballot_sync(SCAR_FULL_WARP_MASK, is_ext != 0) != 0u) ? 1u : 0u;
    int w_ea = scar_warp_reduce_max_i32(e_raw_a);
    if (lane == 0) {
        sm.ext_warp[stage][warp]     = w_ext;
        sm.max_e_warp_a[stage][warp] = w_ea;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* K=32 1x2 WMMA inner loop for 8-warp 64x64 E8 tiles (32 acc regs + 16 frag regs -> <= 128 regs, 2 CTAs/SM!) */
SCAR_DEV void scar_dev_dekker_wmma_mma_64x64_k32_e8(
    const ScarDekkerStage64x64E8& st,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2],
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2],
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
        wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&st.ab.a_hi[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::load_matrix_sync(fb[ni], reinterpret_cast<const __half*>(&st.ab.b_hi[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::mma_sync(c_hh[ni], fa, fb[ni], c_hh[ni]);
        }
        wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&st.ab.a_lo[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::mma_sync(c_lh[ni], fa, fb[ni], c_lh[ni]);
        }
    }
}

/* Rare exact-2E 1x1 subtile fallback for 64x64 E8: uses idle sm.u.st[cur^1].t_tmp[warp] and accumulates
 * exact FP64 sums into the CTA's disjoint global output patch d_out[m0..m0+63, n0..n0+63]. */
SCAR_DEV void scar_dev_dekker_wmma_ext_64x64_k32_e8_1x1(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    int cur,
    float* d_out,
    size_t m0,
    size_t n0,
    size_t n_lim,
    size_t out_cols,
    size_t out_stride,
    int warp,
    int lane,
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    const int scratch = cur ^ 1;
    #pragma unroll 1
    for (int ni = 0; ni < 2; ++ni) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> t_hh, t_lh;
        wmma::fill_fragment(t_hh, 0.0f);
        wmma::fill_fragment(t_lh, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&sm.u.st[cur].ab.a_hi[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::load_matrix_sync(fb, reinterpret_cast<const __half*>(&sm.u.st[cur].ab.b_hi[wn_base + ni * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::mma_sync(t_hh, fa, fb, t_hh);
            wmma::load_matrix_sync(fa, reinterpret_cast<const __half*>(&sm.u.st[cur].ab.a_lo[wm_base][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::mma_sync(t_lh, fa, fb, t_lh);
        }
        scar_dev_dekker_wmma_fold_hl_frag(t_hh, t_lh);
        wmma::store_matrix_sync(&sm.u.st[scratch].t_tmp[warp][0][0], t_hh, 16, wmma::mem_row_major);
        __syncwarp(SCAR_FULL_WARP_MASK);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = lane + u * 32;
            int r = idx >> 4;
            int c = idx & 15;
            int rm = wm_base + r;
            int cn = wn_base + ni * 16 + c;
            size_t gm = m0 + (size_t)rm;
            size_t gn = n0 + (size_t)cn;
            if (gm < n_lim && gn < out_cols && !sm.zero_a[cur][rm]) {
                double sc = scar_pow2_exact_f64((int)sm.exp_a[cur][rm]);
                double add_d = (double)scar_dev_sanitize(sm.u.st[scratch].t_tmp[warp][r][c]) * sc;
                size_t oi = gm * out_stride + gn;
                d_out[oi] = scar_dev_clamp_f64_to_f32((double)d_out[oi] + add_d);
            }
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
    }
}

/* Flush & reset 1x2 persistent fragments into disjoint global d_out patch during rare upward re-anchor. */
SCAR_DEV void scar_dev_dekker_wmma_merge_64x64_e8_to_global(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int scratch_stage,
    double acc_scale_d,
    float* d_out,
    size_t m0,
    size_t n0,
    size_t n_lim,
    size_t out_cols,
    size_t out_stride,
    int warp,
    int lane,
    int wm_base,
    int wn_base
) {
    using namespace nvcuda;
    /* MUST be fully unrolled so acc.c_hh[0..1]/c_lh[0..1] stay 100% in registers (0 B .local stack)! */
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh[ni], acc.c_lh[ni]);
        wmma::store_matrix_sync(&sm.u.st[scratch_stage].t_tmp[warp][0][0], acc.c_hh[ni], 16, wmma::mem_row_major);
        __syncwarp(SCAR_FULL_WARP_MASK);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = lane + u * 32;
            int r = idx >> 4;
            int c = idx & 15;
            size_t gm = m0 + (size_t)(wm_base + r);
            size_t gn = n0 + (size_t)(wn_base + ni * 16 + c);
            if (gm < n_lim && gn < out_cols) {
                double add_d = (double)scar_dev_sanitize(sm.u.st[scratch_stage].t_tmp[warp][r][c]) * acc_scale_d;
                size_t oi = gm * out_stride + gn;
                d_out[oi] = scar_dev_clamp_f64_to_f32((double)d_out[oi] + add_d);
            }
        }
        __syncwarp(SCAR_FULL_WARP_MASK);
        wmma::fill_fragment(acc.c_hh[ni], 0.0f);
        wmma::fill_fragment(acc.c_lh[ni], 0.0f);
    }
}
#endif

/* Executes 1 K=32 step on pre-synced stage `cur` of 2-stage 64x64x32 E8 engine:
 * - Fast path (!ext_or, >99.999%): executes 8 HMMA with ZERO internal barriers; caller immediately
 *   packs prefetched tile k+1 into idle stage cur^1 and executes the single trailing __syncthreads().
 * - Rare extreme path (ext_or != 0): uses idle stage cur^1 t_tmp + disjoint d_out patch, handles upward
 *   re-anchor, and calls __syncthreads() before returning so stage cur^1 is completely free for tile k+1! */
SCAR_DEV void scar_dev_dekker_wmma_step_64x64_k32_e8(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int cur,
    float* d_out,
    size_t m0,
    size_t n0,
    size_t n_lim,
    size_t out_cols,
    size_t out_stride,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        uint32_t ext_or = (sm.ext_warp[cur][0] | sm.ext_warp[cur][1] | sm.ext_warp[cur][2] | sm.ext_warp[cur][3]) |
                          (sm.ext_warp[cur][4] | sm.ext_warp[cur][5] | sm.ext_warp[cur][6] | sm.ext_warp[cur][7]);
        int warp = tid >> 5;
        int lane = tid & 31;
        int wm_base = (warp >> 1) * 16;
        int wn_base = (warp & 1) * 32;

        if (!ext_or) {
            scar_dev_dekker_wmma_mma_64x64_k32_e8(sm.u.st[cur], acc.c_hh, acc.c_lh, wm_base, wn_base);
            return;
        }

        const bool had_exact = (sm.has_exact != 0);
        int max_ea = SCAR_DEKKER_EXP_EMPTY_SENTINEL;
        bool up_a = false;
        if (acc.reanchors < SCAR_DEKKER_MAX_REANCHORS) {
            up_a = scar_dev_dekker_check_upward_reanchor8(
                sm.max_e_warp_a[cur][0], sm.max_e_warp_a[cur][1], sm.max_e_warp_a[cur][2], sm.max_e_warp_a[cur][3],
                sm.max_e_warp_a[cur][4], sm.max_e_warp_a[cur][5], sm.max_e_warp_a[cur][6], sm.max_e_warp_a[cur][7],
                acc.acc_exp_a, &max_ea
            );
        }
        if (!had_exact) {
            scar_dev_zero_tile_64x64_256t(d_out, m0, n0, n_lim, out_cols, out_stride, tid);
            __syncthreads();
            if (tid == 0) sm.has_exact = 1;
        }
        scar_dev_dekker_wmma_ext_64x64_k32_e8_1x1(
            sm, cur, d_out, m0, n0, n_lim, out_cols, out_stride, warp, lane, wm_base, wn_base
        );
        if (up_a) {
            double old_sc = scar_pow2_exact_f64(acc.acc_exp_a);
            scar_dev_dekker_wmma_merge_64x64_e8_to_global(
                sm, acc, cur ^ 1, old_sc, d_out, m0, n0, n_lim, out_cols, out_stride, warp, lane, wm_base, wn_base
            );
            acc.acc_exp_a  = max_ea;
            acc.exp_init_a = 1u;
            acc.reanchors += 1u;
        }
        /* Release idle stage cur^1 (t_tmp) before caller packs tile k+1 into sm.u.st[cur^1].ab */
        __syncthreads();
    }
#else
    {
        (void)acc;
        const bool had_exact = (sm.has_exact != 0);
        if (!had_exact) {
            scar_dev_zero_tile_64x64_256t(d_out, m0, n0, n_lim, out_cols, out_stride, tid);
            __syncthreads();
            if (tid == 0) sm.has_exact = 1;
        }
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int idx = tid + u * 256;
            int rm = idx >> 6;
            int cn = idx & 63;
            size_t gm = m0 + (size_t)rm;
            size_t gn = n0 + (size_t)cn;
            if (gm < n_lim && gn < out_cols && !sm.zero_a[cur][rm]) {
                double sum = 0.0;
                for (int k = 0; k < 32; ++k) {
                    float a_f = scar_dev_dekker_join_u16_to_f32(sm.u.st[cur].ab.a_hi[rm][k], sm.u.st[cur].ab.a_lo[rm][k]);
                    float b_f = __half2float(__ushort_as_half(sm.u.st[cur].ab.b_hi[cn][k]));
                    sum += (double)a_f * (double)b_f;
                }
                double sc = scar_pow2_exact_f64((int)sm.exp_a[cur][rm]);
                size_t oi = gm * out_stride + gn;
                d_out[oi] = scar_dev_clamp_f64_to_f32((double)d_out[oi] + sum * sc);
            }
        }
        __syncthreads();
    }
#endif
}

/* Single-shot 8-warp flush of 64x64 persistent WMMA accumulators into unioned sm.u.c_acc[64][64] (1 barrier!).
 * Returns 2^acc.acc_exp_a for exact FP64 epilogue scaling via scar_dev_dekker_wmma_64x64_e8_read_elem_f64. */
SCAR_DEV double scar_dev_dekker_wmma_64x64_e8_finalize(
    ScarDekkerWmmaSmem64x64K32E8& sm,
    ScarDekkerWmmaAcc64x64E8& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    const int warp = tid >> 5;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh[ni], acc.c_lh[ni]);
        wmma::store_matrix_sync(&sm.u.c_acc[wm_base][wn_base + ni * 16], acc.c_hh[ni], 64, wmma::mem_row_major);
    }
    __syncthreads();
    return scar_pow2_exact_f64(acc.acc_exp_a);
#else
    (void)sm; (void)acc; (void)tid;
    return 1.0;
#endif
}

/* Reads exact FP64 accumulated element (rm, cn) merging persistent sm.u.c_acc * acc_scale_d + rare d_out[out_idx]. */
SCAR_DEV double scar_dev_dekker_wmma_64x64_e8_read_elem_f64(
    const ScarDekkerWmmaSmem64x64K32E8& sm,
    double acc_scale_d,
    const float* d_out,
    int rm,
    int cn,
    size_t out_idx
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    double v = (double)scar_dev_sanitize(sm.u.c_acc[rm][cn]) * acc_scale_d;
    if (sm.has_exact) {
        v += (double)scar_dev_sanitize(d_out[out_idx]);
    }
    return v;
#else
    (void)acc_scale_d; (void)rm; (void)cn;
    return sm.has_exact ? (double)scar_dev_sanitize(d_out[out_idx]) : 0.0;
#endif
}

/* ============================================================================
 * 1D-ter. M5.11 Zero-Spill Pre-Packed / Fast 2-Stage 64x64x32 E8 Engine
 *         (30.00 KiB SMEM union, 32 acc regs, 0 ext/reanchor regs -> 0 B spill at 2 CTAs/SM!)
 *         Shared by scar_e8_vernier_ternary_gemm_fwd_prepack_kernel &
 *         scar_e8_vernier_bwd_dxrot_fast_kernel.
 * ============================================================================ */

#define SCAR_E8_ROW_FLAG_ZERO              0x01u
#define SCAR_E8_ROW_FLAG_PREPACKED         0x02u
#define SCAR_E8_ROW_FLAG_PREPACKED_1SLICE  0x04u
#define SCAR_FP16_1SLICE_RANGE_MAX         2048.0  /* 2^11: strict normal binary16 (>= 2^-11 > 2^-14), auto-fallback to 2-Slice Dekker above */

SCAR_DEV bool scar_dev_e8_row_is_zero(uint8_t flags) {
    return (flags & SCAR_E8_ROW_FLAG_ZERO) != 0u;
}

SCAR_DEV bool scar_dev_e8_row_is_prepacked(uint8_t flags) {
    return (flags & SCAR_E8_ROW_FLAG_PREPACKED) != 0u;
}

SCAR_DEV bool scar_dev_e8_row_is_prepacked_1slice(uint8_t flags) {
    return (flags & SCAR_E8_ROW_FLAG_PREPACKED_1SLICE) != 0u;
}

/* CTA-uniform (256-thread) check whether any active row in [m0..min(m0+TileM, n_lim)) requires exact fallback (TileM in {64, 128}). */
template <int TileM>
SCAR_DEV bool scar_dev_e8_tile_has_ext(
    const uint8_t* d_row_flags,
    size_t m0,
    size_t n_lim,
    int tid
) {
    static_assert(TileM == 64 || TileM == 128, "TileM must be 64 or 128");
    constexpr int kWords = TileM >> 5;
    __shared__ uint32_t s_ext_w[kWords];
    if (tid < TileM) {
        size_t gm = m0 + (size_t)tid;
        bool is_ext = (gm < n_lim) &&
            ((d_row_flags[gm] & (SCAR_E8_ROW_FLAG_ZERO | SCAR_E8_ROW_FLAG_PREPACKED | SCAR_E8_ROW_FLAG_PREPACKED_1SLICE)) == 0u);
        uint32_t mask = __ballot_sync(SCAR_FULL_WARP_MASK, is_ext);
        if ((tid & 31) == 0) {
            s_ext_w[tid >> 5] = (mask != 0u) ? 1u : 0u;
        }
    }
    __syncthreads();
    uint32_t any_e = s_ext_w[0] | s_ext_w[1];
    if constexpr (kWords == 4) {
        any_e |= (s_ext_w[2] | s_ext_w[3]);
    }
    __syncthreads();
    return (any_e != 0u);
}

/* CTA-uniform (256-thread) check whether any active row in [m0..min(m0+64, n_lim)) requires exact fallback. */
SCAR_DEV bool scar_dev_e8_tile64_has_ext(
    const uint8_t* d_row_flags,
    size_t m0,
    size_t n_lim,
    int tid
) {
    return scar_dev_e8_tile_has_ext<64>(d_row_flags, m0, n_lim, tid);
}

/* Exact disjoint XOR partition predicate (TileSize in {64, 128}) for UVV tile_grad 1-slice vs 64x64 exact fallback. */
template <int TileSize>
SCAR_DEV bool scar_dev_uvv_tile_is_ext(
    const uint32_t* d_dy_ext,
    const uint32_t* d_x_ext,
    uint32_t ty64,
    uint32_t tx64,
    uint32_t n_dy64,
    uint32_t n_x64
) {
    static_assert(TileSize == 64 || TileSize == 128, "TileSize must be 64 or 128");
    if constexpr (TileSize == 64) {
        uint32_t e_dy = (ty64 < n_dy64) ? d_dy_ext[ty64] : 0u;
        uint32_t e_x  = (tx64 < n_x64)  ? d_x_ext[tx64]  : 0u;
        return ((e_dy | e_x) != 0u);
    } else {
        uint32_t ty0 = ty64 & ~1u;
        uint32_t tx0 = tx64 & ~1u;
        uint32_t e_dy = ((ty0 < n_dy64) ? d_dy_ext[ty0] : 0u)
                      | (((ty0 + 1u) < n_dy64) ? d_dy_ext[ty0 + 1u] : 0u);
        uint32_t e_x  = ((tx0 < n_x64) ? d_x_ext[tx0] : 0u)
                      | (((tx0 + 1u) < n_x64) ? d_x_ext[tx0 + 1u] : 0u);
        return ((e_dy | e_x) != 0u);
    }
}

#define SCAR_E8_EPI_MAX_RS    32
#define SCAR_E8_EPI_MAX_RFAST 16
#define SCAR_E8_EPI_MAX_RTOT  32
#define SCAR_E8_EPI_XA_LDM    (SCAR_E8_EPI_MAX_RTOT + 1)
#define SCAR_E8_EPI_B_U8_MAX  (SCAR_E8_EPI_MAX_RS / 4)

struct alignas(16) ScarDekkerWmmaSmem64x64K32Fast {
    union {
        ScarDekkerStage64x64E8 st[2];                              /* 30,720 B (2 stages -> 1-barrier double buffering!) */
        struct {
            float    c_acc[64][64];                                /* 16,384 B (epilogue single-shot flush) */
            float    xa_ep[64][SCAR_E8_EPI_XA_LDM];                /*  8,448 B (r_tot <= 32 SMEM staging!) */
            uint8_t  b_u8[64][SCAR_E8_EPI_B_U8_MAX];               /*    512 B (r_s   <= 32 2-bit staging!) */
            uint16_t bp_h[64][SCAR_E8_EPI_MAX_RFAST];              /*  2,048 B (r_fast <= 16 FP16 staging!) */
        } epi;                                                     /* 27,392 B <= 30,720 B (+0 B SMEM!) */
    } u;
};
static_assert(sizeof(ScarDekkerWmmaSmem64x64K32Fast) == 2u * sizeof(ScarDekkerStage64x64E8),
              "Wave 7A-4 epi overlay must add +0 B SMEM");

struct ScarDekkerWmmaAcc64x64Fast {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_hh[2];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_lh[2];
#else
    double c_f64[16];
#endif
};

SCAR_DEV void scar_dev_dekker_wmma_64x64_fast_init(
    ScarDekkerWmmaAcc64x64Fast& acc
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::fill_fragment(acc.c_hh[ni], 0.0f);
        nvcuda::wmma::fill_fragment(acc.c_lh[ni], 0.0f);
    }
#else
    #pragma unroll
    for (int u = 0; u < 16; ++u) acc.c_f64[u] = 0.0;
#endif
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_fast_step_k32(
    const ScarDekkerWmmaSmem64x64K32Fast& sm,
    ScarDekkerWmmaAcc64x64Fast& acc,
    int cur,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const int warp = tid >> 5;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
    scar_dev_dekker_wmma_mma_64x64_k32_e8(sm.u.st[cur], acc.c_hh, acc.c_lh, wm_base, wn_base);
#else
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        int rm = idx >> 6;
        int cn = idx & 63;
        double sum = 0.0;
        for (int k = 0; k < 32; ++k) {
            float a_f = scar_dev_dekker_join_u16_to_f32(sm.u.st[cur].ab.a_hi[rm][k], sm.u.st[cur].ab.a_lo[rm][k]);
            float b_f = __half2float(__ushort_as_half(sm.u.st[cur].ab.b_hi[cn][k]));
            sum += (double)a_f * (double)b_f;
        }
        acc.c_f64[u] += sum;
    }
#endif
}

SCAR_DEV void scar_dev_dekker_wmma_64x64_fast_finalize(
    ScarDekkerWmmaSmem64x64K32Fast& sm,
    ScarDekkerWmmaAcc64x64Fast& acc,
    int tid
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    const int warp = tid >> 5;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        scar_dev_dekker_wmma_fold_hl_frag(acc.c_hh[ni], acc.c_lh[ni]);
        wmma::store_matrix_sync(&sm.u.epi.c_acc[wm_base][wn_base + ni * 16], acc.c_hh[ni], 64, wmma::mem_row_major);
    }
#else
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        int idx = tid + u * 256;
        sm.u.epi.c_acc[idx >> 6][idx & 63] = scar_dev_clamp_f64_to_f32(acc.c_f64[u]);
    }
#endif
    __syncthreads();
}

/* ============================================================================
 * 1D-quat. Wave 7B-1 Opt-In 1-Slice FP16 + 2^E Engine (cp.async + ldmatrix + mma.sync.m16n8k16)
 *          - Strictly guarded by #if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
 *            so Clang Gate 2 LLVM IR stays 100% Law-6 pure and sm_75 compiles clean wmma fallback!
 *          - Zero BF16: pure IEEE binary16 (11-bit) + 2^E with Zero-Sync fallback to 2-Slice Dekker.
 * ============================================================================ */

/* Predicated 16B async copy into pure-.shared tile [Rows][LDM] (zero-fills SMEM on !valid without touching gmem_src). */
template <int Rows>
SCAR_DEV void scar_dev_cp_async_cg_16b_zero(
    uint16_t (&dst_smem)[Rows][SCAR_DEKKER_K32_SMEM_LDM],
    int r,
    int k_col0,
    const void* gmem_src,
    bool valid
) {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (valid) {
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst_smem[r][k_col0]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
    } else {
        uint4 z4 = {0u, 0u, 0u, 0u};
        *reinterpret_cast<uint4*>(&dst_smem[r][k_col0]) = z4;
    }
#else
    uint4 v4 = {0u, 0u, 0u, 0u};
    if (valid) {
        v4 = *reinterpret_cast<const uint4*>(gmem_src);
    }
    *reinterpret_cast<uint4*>(&dst_smem[r][k_col0]) = v4;
#endif
}

SCAR_DEV void scar_dev_cp_async_commit_group() {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
SCAR_DEV void scar_dev_cp_async_wait_group() {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
SCAR_DEV void scar_ptx_ldmatrix_x4_a16x16(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint16_t* base_row_ptr, int ldm, int lane
) {
    int r = lane & 15;
    int c = (lane >> 4) << 3;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base_row_ptr + r * ldm + c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

SCAR_DEV void scar_ptx_ldmatrix_x4_b16x16(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
    const uint16_t* base_row_ptr, int ldm, int lane
) {
    int r = ((lane >> 4) << 3) | (lane & 7);
    int c = ((lane >> 3) & 1) << 3;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base_row_ptr + r * ldm + c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
}

SCAR_DEV void scar_ptx_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

template <int TileN>
struct alignas(16) ScarFp16Stage128xNK32 {
    static_assert(TileN == 64 || TileN == 128, "TileN must be 64 or 128");
    uint16_t a_hi[128][SCAR_DEKKER_K32_SMEM_LDM];     /* 10,240 B (16B-aligned per row!) */
    uint16_t b_hi[TileN][SCAR_DEKKER_K32_SMEM_LDM];   /*  5,120 B (64) or 10,240 B (128) */
};

struct alignas(16) ScarFp16MmaSmem128x128K32 {
    union {
        ScarFp16Stage128xNK32<128> st[2];                          /* 40,960 B (40.00 KiB, 2-stage cp.async!) */
        struct {
            float    xa_ep[128][SCAR_E8_EPI_XA_LDM];               /* 16,896 B (r_tot <= 32 SMEM staging) */
            uint8_t  b_u8[128][SCAR_E8_EPI_B_U8_MAX];              /*  1,024 B (r_s   <= 32 2-bit staging) */
            uint16_t bp_h[128][SCAR_E8_EPI_MAX_RFAST];             /*  4,096 B (r_fast <= 16 FP16 staging) */
            float    t_tmp[8][16][16];                             /*  8,192 B (disjoint sm_70..75 wmma staging) */
        } epi;                                                     /* 30,208 B <= 40,960 B (+0 B SMEM!) */
    } u;
};
static_assert(sizeof(ScarFp16MmaSmem128x128K32) == 2u * sizeof(ScarFp16Stage128xNK32<128>),
              "Wave 7B-1 128x128 epi overlay must add +0 B SMEM");

struct alignas(16) ScarFp16MmaSmem128x64K32 {
    union {
        ScarFp16Stage128xNK32<64> st[2];              /* 30,720 B (30.00 KiB, 2-stage cp.async!) */
        float c_acc[64][64];                          /* 16,384 B (2-half flush for fused warp-32 FWHT!) */
    } u;
};
static_assert(sizeof(ScarFp16MmaSmem128x64K32) == 2u * sizeof(ScarFp16Stage128xNK32<64>),
              "Wave 7B-1 128x64 c_acc overlay must add +0 B SMEM");

template <int WarpN>
struct ScarFp16MmaAcc32xN {
    static_assert(WarpN == 32 || WarpN == 64, "WarpN must be 32 or 64");
    static constexpr int kNM   = 2;
    static constexpr int kNN16 = WarpN / 16;
    static constexpr int kNN8  = WarpN / 8;
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 800)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wf[kNM][kNN16];
#else
    float c[kNM][kNN8][4]; /* 32 regs (WarpN=32) or 64 regs (WarpN=64) in exact mma.m16n8k16 layout! */
#endif
};

template <int WarpN>
SCAR_DEV void scar_dev_fp16_mma_acc_init(ScarFp16MmaAcc32xN<WarpN>& acc) {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 800)
    #pragma unroll
    for (int mi = 0; mi < ScarFp16MmaAcc32xN<WarpN>::kNM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < ScarFp16MmaAcc32xN<WarpN>::kNN16; ++ni) {
            nvcuda::wmma::fill_fragment(acc.wf[mi][ni], 0.0f);
        }
    }
#else
    #pragma unroll
    for (int mi = 0; mi < ScarFp16MmaAcc32xN<WarpN>::kNM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < ScarFp16MmaAcc32xN<WarpN>::kNN8; ++ni) {
            acc.c[mi][ni][0] = 0.0f; acc.c[mi][ni][1] = 0.0f;
            acc.c[mi][ni][2] = 0.0f; acc.c[mi][ni][3] = 0.0f;
        }
    }
#endif
}

/* Single-source 32xWarpN x K=32 1-Slice FP16 step (4x2 warp grid covering 128x(2*WarpN)):
 * - NVCC sm_80+: streaming ldmatrix.x4 + mma.sync.m16n8k16 (8 A + 4 B regs -> 0 B spill!)
 * - NVCC sm_70..75: wmma::mma_sync fallback
 * - Clang Gate 2 / < sm_70: exact FP64 dot matching mma.m16n8k16 (g=lane>>2, t=lane&3) register layout */
template <int TileN, int WarpN>
SCAR_DEV void scar_dev_fp16_mma_step_32xN_k32(
    const ScarFp16Stage128xNK32<TileN>& stage,
    ScarFp16MmaAcc32xN<WarpN>& acc,
    int wm_base,
    int wn_base,
    int lane
) {
    static_assert(TileN == 2 * WarpN, "4x2 warp grid requires TileN == 2 * WarpN");
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        uint32_t a_reg[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            scar_ptx_ldmatrix_x4_a16x16(
                a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                &stage.a_hi[wm_base + mi * 16][ks], SCAR_DEKKER_K32_SMEM_LDM, lane
            );
        }
        #pragma unroll
        for (int ni16 = 0; ni16 < ScarFp16MmaAcc32xN<WarpN>::kNN16; ++ni16) {
            uint32_t b0, b1, b2, b3;
            scar_ptx_ldmatrix_x4_b16x16(
                b0, b1, b2, b3,
                &stage.b_hi[wn_base + ni16 * 16][ks], SCAR_DEKKER_K32_SMEM_LDM, lane
            );
            const int n8_0 = ni16 * 2;
            const int n8_1 = n8_0 + 1;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                scar_ptx_mma_m16n8k16_f32_f16(
                    acc.c[mi][n8_0][0], acc.c[mi][n8_0][1], acc.c[mi][n8_0][2], acc.c[mi][n8_0][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1
                );
                scar_ptx_mma_m16n8k16_f32_f16(
                    acc.c[mi][n8_1][0], acc.c[mi][n8_1][1], acc.c[mi][n8_1][2], acc.c[mi][n8_1][3],
                    a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3
                );
            }
        }
    }
#elif defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    (void)lane;
    using namespace nvcuda;
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            wmma::load_matrix_sync(fa[mi], reinterpret_cast<const __half*>(&stage.a_hi[wm_base + mi * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
        }
        #pragma unroll
        for (int ni16 = 0; ni16 < ScarFp16MmaAcc32xN<WarpN>::kNN16; ++ni16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, reinterpret_cast<const __half*>(&stage.b_hi[wn_base + ni16 * 16][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                wmma::mma_sync(acc.wf[mi][ni16], fa[mi], fb, acc.wf[mi][ni16]);
            }
        }
    }
#else
    const int grp = lane >> 2;        /* 0..7 */
    const int c2  = (lane & 3) << 1;  /* 0, 2, 4, 6 */
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm_base + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni8 = 0; ni8 < ScarFp16MmaAcc32xN<WarpN>::kNN8; ++ni8) {
            const int cn0 = wn_base + ni8 * 8 + c2;
            const int cn1 = cn0 + 1;
            double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
            for (int k = 0; k < 32; ++k) {
                double a0d = (double)__half2float(__ushort_as_half(stage.a_hi[r0][k]));
                double a1d = (double)__half2float(__ushort_as_half(stage.a_hi[r1][k]));
                double b0d = (double)__half2float(__ushort_as_half(stage.b_hi[cn0][k]));
                double b1d = (double)__half2float(__ushort_as_half(stage.b_hi[cn1][k]));
                s00 += a0d * b0d; s01 += a0d * b1d;
                s10 += a1d * b0d; s11 += a1d * b1d;
            }
            acc.c[mi][ni8][0] += (float)s00;
            acc.c[mi][ni8][1] += (float)s01;
            acc.c[mi][ni8][2] += (float)s10;
            acc.c[mi][ni8][3] += (float)s11;
        }
    }
#endif
}

/* Single-source epilogue visitor over warp's 32xWarpN accumulator (register-direct on sm_80+ & Clang, t_tmp on sm_70..75). */
template <int WarpN, typename ElemFn>
SCAR_DEV void scar_dev_fp16_mma_for_each_elem_32xN(
    const ScarFp16MmaAcc32xN<WarpN>& acc,
    float (&t_tmp)[8][16][16],
    int wm_base,
    int wn_base,
    int warp,
    int lane,
    ElemFn&& fn
) {
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 800)
    #pragma unroll
    for (int mi = 0; mi < ScarFp16MmaAcc32xN<WarpN>::kNM; ++mi) {
        #pragma unroll
        for (int ni16 = 0; ni16 < ScarFp16MmaAcc32xN<WarpN>::kNN16; ++ni16) {
            nvcuda::wmma::store_matrix_sync(&t_tmp[warp][0][0], acc.wf[mi][ni16], 16, nvcuda::wmma::mem_row_major);
            __syncwarp(SCAR_FULL_WARP_MASK);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = lane + u * 32;
                int r = idx >> 4;
                int c = idx & 15;
                fn(wm_base + mi * 16 + r, wn_base + ni16 * 16 + c, t_tmp[warp][r][c]);
            }
            __syncwarp(SCAR_FULL_WARP_MASK);
        }
    }
#else
    (void)t_tmp; (void)warp;
    const int grp = lane >> 2;
    const int c2  = (lane & 3) << 1;
    #pragma unroll
    for (int mi = 0; mi < ScarFp16MmaAcc32xN<WarpN>::kNM; ++mi) {
        const int r0 = wm_base + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni8 = 0; ni8 < ScarFp16MmaAcc32xN<WarpN>::kNN8; ++ni8) {
            const int cn0 = wn_base + ni8 * 8 + c2;
            const int cn1 = cn0 + 1;
            fn(r0, cn0, acc.c[mi][ni8][0]);
            fn(r0, cn1, acc.c[mi][ni8][1]);
            fn(r1, cn0, acc.c[mi][ni8][2]);
            fn(r1, cn1, acc.c[mi][ni8][3]);
        }
    }
#endif
}

/* Flush one 64x64 half (half_idx=0 -> warps 0..3 rows 0..63; half_idx=1 -> warps 4..7 rows 64..127) into c_acc[64][64]. */
SCAR_DEV void scar_dev_fp16_mma_store_half64x64(
    const ScarFp16MmaAcc32xN<32>& acc,
    float (&c_acc)[64][64],
    int half_idx,
    int warp,
    int lane
) {
    const int w_lo = half_idx * 4;
    if (warp >= w_lo && warp < w_lo + 4) {
        const int loc_m = ((warp - w_lo) >> 1) * 32;
        const int loc_n = (warp & 1) * 32;
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 800)
        (void)lane;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni16 = 0; ni16 < 2; ++ni16) {
                nvcuda::wmma::store_matrix_sync(
                    &c_acc[loc_m + mi * 16][loc_n + ni16 * 16], acc.wf[mi][ni16], 64, nvcuda::wmma::mem_row_major
                );
            }
        }
#else
        const int grp = lane >> 2;
        const int c2  = (lane & 3) << 1;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = loc_m + mi * 16 + grp;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni8 = 0; ni8 < 4; ++ni8) {
                const int cn0 = loc_n + ni8 * 8 + c2;
                c_acc[r0][cn0]     = acc.c[mi][ni8][0];
                c_acc[r0][cn0 + 1] = acc.c[mi][ni8][1];
                c_acc[r1][cn0]     = acc.c[mi][ni8][2];
                c_acc[r1][cn0 + 1] = acc.c[mi][ni8][3];
            }
        }
#endif
    }
    __syncthreads();
}

/* ============================================================================
 * 1E. Reusable 32x64x32 Row-Major Dekker-WMMA Tile Engine (22.78 KiB SMEM < 48 KiB)
 *     Computes C[32, 64] = L[32, 32] @ R[32, 64] (no transpose of R; L packs once
 *     outside the column loop!). Shared by Newton-Schulz apply (B @ X) and
 *     Grouped 2-Bit MoS Backward (d_dot_a^T @ X and d_dot_a @ A_e).
 * ============================================================================ */

struct alignas(16) ScarDekkerWmmaSmem32x64K32 {
    uint16_t l_hi[32][SCAR_DEKKER_K32_SMEM_LDM]; /* 2,560 B (L[32, 32] row-major, ldm=40) */
    uint16_t l_lo[32][SCAR_DEKKER_K32_SMEM_LDM]; /* 2,560 B */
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
    for (int j = 0; j < 4; ++j) {
        uint32_t hi2 = 0u, lo2 = 0u;
        scar_dev_dekker_pack_pair_u32(sv[2 * j + 0], sv[2 * j + 1], is_z, is_fast, s1, s2, &hi2, &lo2);
        int c0 = (2 * j + 0) * 4 + sub;
        int c1 = (2 * j + 1) * 4 + sub;
        sm.l_hi[r][c0] = (uint16_t)(hi2 & 0xFFFFu);
        sm.l_lo[r][c0] = (uint16_t)(lo2 & 0xFFFFu);
        sm.l_hi[r][c1] = (uint16_t)(hi2 >> 16);
        sm.l_lo[r][c1] = (uint16_t)(lo2 >> 16);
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
    for (int j = 0; j < 8; ++j) {
        uint32_t hi2 = 0u, lo2 = 0u;
        scar_dev_dekker_pack_pair_u32(sv[2 * j + 0], sv[2 * j + 1], is_z, is_fast, s1, s2, &hi2, &lo2);
        sm.r_hi[k0 + 2 * j + 0][c] = (uint16_t)(hi2 & 0xFFFFu);
        sm.r_lo[k0 + 2 * j + 0][c] = (uint16_t)(lo2 & 0xFFFFu);
        sm.r_hi[k0 + 2 * j + 1][c] = (uint16_t)(hi2 >> 16);
        sm.r_lo[k0 + 2 * j + 1][c] = (uint16_t)(lo2 >> 16);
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
            wmma::load_matrix_sync(fa_hi, reinterpret_cast<const __half*>(&sm.l_hi[wm][ks]), SCAR_DEKKER_K32_SMEM_LDM);
            wmma::load_matrix_sync(fa_lo, reinterpret_cast<const __half*>(&sm.l_lo[wm][ks]), SCAR_DEKKER_K32_SMEM_LDM);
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
            scar_dev_dekker_wmma_fold_hl_frag(c_hh[ni], c_mid[ni]);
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
    double w_sq_tot = coop_sum(w_sq);
    double inv_wn_d = scar_unit_inv_norm_f64(w_sq_tot);
    double inv_wn_eff_d = (inv_wn_d > 0.0) ? inv_wn_d : 1.0;
    /* Discrete 2-bit path scales z by active nnz (instead of full cols) so sparse rows do not collapse into tail floor */
    float inv_sigma_disc = (!d_latent_row && w_sq_tot > 0.0)
        ? (float)(sqrt(w_sq_tot) / (double)SCAR_TERNARY_THRESH_RMS_COEFF)
        : inv_sigma;
    auto eval_psi_p = [&](float wc) -> float {
        return d_latent_row
            ? scar_rational_c1_ternary_psi_prime(wc * inv_sigma, c1_tau)
            : scar_rational_c1_ternary_psi_prime_hardened(wc * inv_sigma_disc, c1_tau, SCAR_C1_PSI_PRIME_FLOOR);
    };

    double dot_gw = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float w_raw = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)w_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = eval_psi_p(wc);
        double gr_d = (double)scar_dev_sanitize(d_grad_q[c]) * (double)psi_p * (double)inv_sigma;
        dot_gw += gr_d * (double)wc;
    }
    double f_dot_gw_d = coop_sum(dot_gw);

    double gtan_sq = 0.0;
    for (int c = tid; c < cols; c += Threads) {
        float w_raw = d_latent_row ? scar_dev_sanitize(d_latent_row[c]) : scar_unpack_ternary_elem(d_packed_src, (size_t)c);
        float wc = (inv_wn_d > 0.0) ? (float)((double)w_raw * inv_wn_d) : ((c == 0) ? 1.0f : 0.0f);
        float psi_p = eval_psi_p(wc);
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
        float psi_p = eval_psi_p(wc);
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
                float psi_p = eval_psi_p(wc);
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

/* Single-source unit-vector tangent pullback: ((g - dot_gu * u) * inv_n) clamped FP64->FP32
 * (shared by Behrens-Scharf bwd, 1-hop key bwd, Tri-Compass bwd, and h_origin bwd). */
SCAR_DEV float scar_dev_unit_proj_grad_f32(float g, float u, double dot_gu, double inv_n) {
    return scar_dev_clamp_f64_to_f32(
        ((double)scar_dev_sanitize(g) - dot_gu * (double)scar_dev_sanitize(u)) * inv_n
    );
}

/* Single-source register-only warp-level 64-dim unit_2e forward (0 SMEM, 0 pointers, Law-6 pure):
 * Mirrors Metal MSL msl_unit64_simd_pair: each warp lane holds (lane, lane + 32) of a 64-dim head. */
SCAR_DEV void scar_dev_warp_unit64_f32(float& v0, float& v1) {
    double x0 = (double)scar_dev_sanitize(v0);
    double x1 = (double)scar_dev_sanitize(v1);
    double inv_n = scar_unit_inv_norm_f64(scar_warp_reduce_sum_f64(x0 * x0 + x1 * x1));
    v0 = scar_dev_clamp_f64_to_f32(x0 * inv_n);
    v1 = scar_dev_clamp_f64_to_f32(x1 * inv_n);
}

/* Single-source register-only warp-level 64-dim unit_2e analytical pullback (0 SMEM, 0 pointers, Law-6 pure):
 * Inputs: raw pre-norm (x0_raw, x1_raw), post-norm (u0, u1), upstream grad (g0, g1); outputs pullback in (g0, g1). */
SCAR_DEV void scar_dev_warp_unit64_bwd_f32(
    float x0_raw, float x1_raw,
    float u0, float u1,
    float& g0, float& g1
) {
    double x0 = (double)scar_dev_sanitize(x0_raw);
    double x1 = (double)scar_dev_sanitize(x1_raw);
    double inv_n = scar_unit_inv_norm_f64(scar_warp_reduce_sum_f64(x0 * x0 + x1 * x1));
    double dot_gu = scar_warp_reduce_sum_f64(
        (double)scar_dev_sanitize(g0) * (double)scar_dev_sanitize(u0) +
        (double)scar_dev_sanitize(g1) * (double)scar_dev_sanitize(u1)
    );
    g0 = scar_dev_unit_proj_grad_f32(g0, u0, dot_gu, inv_n);
    g1 = scar_dev_unit_proj_grad_f32(g1, u1, dot_gu, inv_n);
}

static_assert(SCAR_BEHRENS_RANK == 8u && SCAR_GOLDEN_SLICE_ROWS == 8u,
              "scar_dev_mat8_* requires rank-8 Behrens-Scharf and GoldenSlice rows");

/* Single-source 128T cooperative 8-row matrix-vector dot: out8[k] = <mat8[k, :], vec[:]> in pure .shared SMEM
 * (1 call = 2 barriers vs 16; shared by Behrens-Scharf fwd & GoldenSlice fwd/bwd). */
SCAR_DEV void scar_dev_mat8_dot128_f64(
    const float* mat8,
    const float* vec,
    uint32_t dim,
    double out8[8],
    int tid,
    int warp,
    int lane
) {
    double dp_loc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) dp_loc[k] = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dim; d += 128u) {
        double vd = (double)scar_dev_sanitize(vec[d]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dp_loc[k] += (double)scar_dev_sanitize(mat8[(size_t)k * dim + d]) * vd;
        }
    }
    scar_dev_coop128_reduce_sum8_f64(dp_loc, out8, warp, lane);
}

/* Single-source element-wise 8-row projection subtraction: base - sum_{k=0..7} coeff8[k] * mat8[k, d]. */
SCAR_DEV double scar_dev_mat8_sub_elem_f64(
    double base,
    const float* mat8,
    const double coeff8[8],
    uint32_t dim,
    uint32_t d
) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        base -= coeff8[k] * (double)scar_dev_sanitize(mat8[(size_t)k * dim + d]);
    }
    return base;
}

/* Single-source 128T cooperative Behrens-Scharf oblique cleaner in pure .shared SMEM (Law 6 safe;
 * 1-pass 8-dot reduction cuts 16 barriers -> 2 barriers and reads vec[d] once!). */
SCAR_DEV void scar_dev_behrens_scharf_clean128_inplace(
    float* vec,
    const float* u_tilde,
    const float* u_jam,
    uint32_t dk,
    int tid,
    int warp,
    int lane
) {
    double proj8[SCAR_BEHRENS_RANK];
    scar_dev_mat8_dot128_f64(u_tilde, vec, dk, proj8, tid, warp, lane);

    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        double vd = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(vec[d]), u_jam, proj8, dk, d);
        n2 += vd * vd;
    }
    double inv_n = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
        double vd = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(vec[d]), u_jam, proj8, dk, d);
        vec[d] = scar_dev_clamp_f64_to_f32(vd * inv_n);
    }
    __syncthreads();
}

/* Single-source 128T cooperative GoldenSlice P_perp_lang = I - U_lang^T U_lang in pure .shared SMEM
 * (Law 6 safe; 1-pass 8-dot reduction cuts 16 barriers -> 2 barriers; supports src == dst, NormalizeUnit=true/false). */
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
    double proj8[SCAR_GOLDEN_SLICE_ROWS];
    scar_dev_mat8_dot128_f64(u_lang, src, dw, proj8, tid, warp, lane);

    if constexpr (NormalizeUnit) {
        double amax_loc = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(src[d]), u_lang, proj8, dw, d);
            double ag = scar_isfinite_f64(gs_d) ? fabs(gs_d) : 0.0;
            if (ag > amax_loc) amax_loc = ag;
        }
        double amax_tot = scar_dev_coop128_reduce_amax_f64(amax_loc, warp, lane);
        double sc = (scar_isfinite_f64(amax_tot) && amax_tot > 0.0) ? (1.0 / amax_tot) : 0.0;
        if (!scar_isfinite_f64(sc)) sc = 0.0;
        double n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(src[d]), u_lang, proj8, dw, d);
            double gs_s = (scar_isfinite_f64(gs_d) ? gs_d : 0.0) * sc;
            n2 += gs_s * gs_s;
        }
        double inv_n = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(src[d]), u_lang, proj8, dw, d);
            double gs_fin = scar_isfinite_f64(gs_d) ? gs_d : 0.0;
            if (out_unnorm_opt != nullptr) out_unnorm_opt[d] = scar_dev_clamp_f64_to_f32(gs_fin);
            dst[d] = scar_dev_clamp_f64_to_f32((gs_fin * sc) * inv_n);
        }
    } else {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs_d = scar_dev_mat8_sub_elem_f64((double)scar_dev_sanitize(src[d]), u_lang, proj8, dw, d);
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

/* Single-source CUDA templated FP64 Tsallis-1.5 (Entmax-1.5) cooperative bisection + tie-uniform fallback in pure .shared
 * over [0, V) with arbitrary ScoreFn(i) -> double zi. Shared by frontend_f2_scouts.cu (256T) and uvv_titan_engine.cu (128T). */
template <int Threads, typename ScoreFn>
SCAR_DEV void scar_dev_coop_tsallis15_bisect_fn_f64(
    uint32_t V,
    int tid,
    int warp,
    int lane,
    ScoreFn load_zi,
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
    const uint32_t v_eff = (V > 0u) ? V : 1u;
    double lo = SCAR_TSALLIS15_LO_F64;
    double hi = -2.0 / sqrt((double)v_eff);
    #pragma unroll 1
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F64; ++it) {
        double mid = 0.5 * (lo + hi);
        double part = 0.0;
        #pragma unroll 1
        for (uint64_t i = (uint64_t)tid; i < (uint64_t)V; i += (uint64_t)Threads) {
            double u = 0.5 * (load_zi((uint32_t)i) - mid);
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
    for (uint64_t i = (uint64_t)tid; i < (uint64_t)V; i += (uint64_t)Threads) {
        double zi = load_zi((uint32_t)i);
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
        inv_tie = (n_tie >= 1.0) ? (1.0 / n_tie) : (1.0 / (double)v_eff);
    }
    if (out_tau_star  != nullptr) *out_tau_star  = tau_star;
    if (out_p_sum_tot != nullptr) *out_p_sum_tot = p_sum_tot;
    if (out_u3_tot    != nullptr) *out_u3_tot    = u3_tot;
    if (out_use_tie   != nullptr) *out_use_tie   = use_tie;
    if (out_inv_tie   != nullptr) *out_inv_tie   = inv_tie;
}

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
    scar_dev_coop_tsallis15_bisect_fn_f64<Threads>(
        V, tid, warp, lane,
        [&](uint32_t i) -> double {
            float zv = scar_dev_sanitize(z_row[i]);
            if (score_scale != 1.0f) {
                zv = scar_dev_sanitize((float)((double)score_scale * (double)zv));
            }
            return (double)zv - zmax;
        },
        out_tau_star, out_p_sum_tot, out_u3_tot, out_use_tie, out_inv_tie
    );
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

/* Post-Transformer cooperative Tsallis-1.5 + Noble-8 QMC 128-bit sparse-cap selector (pure .shared SMEM, Law 6 clean).
 * Computes exact FP64 inclusive prefix-sum CDF over tiles of Threads in {128, 256} and returns the first v in [v_lo, V)
 * whose sparse probability CDF >= u_qmc (or last non-zero v / v_lo fallback). Zero greedy argmax. */
template <int Threads, typename ProbFn>
SCAR_DEV uint32_t scar_dev_coop_tsallis15_select_qmc_u32(
    uint32_t v_lo,
    uint32_t V,
    float u_qmc,
    int tid,
    int warp,
    int lane,
    ProbFn prob_fn
) {
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    constexpr int kWarps = Threads / 32;
    __shared__ double   s_w[kWarps + 1];
    __shared__ uint32_t s_u[kWarps];

    if (V <= v_lo) return 0u;
    const double u_d = (double)scar_core_clamp_qmc_u01_f32(u_qmc);

    double   run_cdf  = 0.0;
    uint32_t chosen_v = 0xFFFFFFFFu;
    uint32_t last_nz  = v_lo;
    uint32_t have_nz  = 0u;
    const uint32_t span = V - v_lo;
    const uint32_t n_tiles = ((span - 1u) / (uint32_t)Threads) + 1u;

    #pragma unroll 1
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        uint64_t off64 = (uint64_t)t * (uint64_t)Threads + (uint64_t)tid;
        bool in_rng = (off64 < (uint64_t)span);
        uint32_t v = in_rng ? (v_lo + (uint32_t)off64) : V;
        double pv = in_rng ? prob_fn(v) : 0.0;
        if (!scar_isfinite_f64(pv) || !(pv > 0.0)) pv = 0.0;

        /* 1. Warp-level FP64 inclusive prefix sum */
        double w_inc = pv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            double up = __shfl_up_sync(SCAR_FULL_WARP_MASK, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_w[warp] = w_inc;
        __syncthreads();

        /* 2. Exclusive prefix sum across warps + tile total in tid == 0 */
        if (tid == 0) {
            double acc = 0.0;
            for (int w = 0; w < kWarps; ++w) {
                double cur = s_w[w];
                s_w[w] = acc;
                acc += cur;
            }
            s_w[kWarps] = acc;
        }
        __syncthreads();

        double my_cdf   = run_cdf + s_w[warp] + w_inc;
        double tile_tot = s_w[kWarps];

        /* 3. Block min-reduce for first v with CDF >= u_qmc */
        uint32_t cand = (chosen_v == 0xFFFFFFFFu && in_rng && pv > 0.0 && my_cdf >= u_d) ? v : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, cand, off);
            if (other < cand) cand = other;
        }
        if (lane == 0) s_u[warp] = cand;
        __syncthreads();
        if (tid == 0) {
            uint32_t bmin = s_u[0];
            for (int w = 1; w < kWarps; ++w) {
                if (s_u[w] < bmin) bmin = s_u[w];
            }
            s_u[0] = bmin;
        }
        __syncthreads();
        uint32_t first_hit = s_u[0];
        if (chosen_v == 0xFFFFFFFFu && first_hit != 0xFFFFFFFFu) {
            chosen_v = first_hit;
        }
        __syncthreads();

        /* 4. Block max-reduce for last non-zero v in tile */
        uint32_t nz_cand = (in_rng && pv > 0.0) ? (v + 1u) : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t other = __shfl_xor_sync(SCAR_FULL_WARP_MASK, nz_cand, off);
            if (other > nz_cand) nz_cand = other;
        }
        if (lane == 0) s_u[warp] = nz_cand;
        __syncthreads();
        if (tid == 0) {
            uint32_t bmax = s_u[0];
            for (int w = 1; w < kWarps; ++w) {
                if (s_u[w] > bmax) bmax = s_u[w];
            }
            s_u[0] = bmax;
        }
        __syncthreads();
        uint32_t nz_max = s_u[0];
        if (nz_max > 0u) {
            last_nz = nz_max - 1u;
            have_nz = 1u;
        }
        run_cdf += tile_tot;
        __syncthreads();
    }

    if (chosen_v != 0xFFFFFFFFu) return chosen_v;
    return (have_nz != 0u) ? last_nz : v_lo;
}

/* Post-Transformer 128T Ghost-Jump penalized Tsallis-1.5 + Noble-8 QMC next-byte selector (zero argmax, zero l_dst mutation) */
SCAR_DEV uint32_t scar_dev_coop128_ghost_select_qmc_u32(
    const float* l_dst,
    const uint8_t* ctx_row,
    uint32_t clen,
    float pen_w,
    float eff_temp_pen,
    uint32_t v_lo,
    uint32_t V,
    float u_qmc,
    int tid,
    int warp,
    int lane
) {
    if (V <= v_lo) return 0u;
    const uint32_t V_nv = V - v_lo;
    auto eval_pen_score = [&](uint32_t v) -> float {
        return scar_core_ghost_penalized_score_f32(l_dst[v], ctx_row, clen, pen_w, eff_temp_pen, v);
    };

    float my_max = -FLT_MAX;
    #pragma unroll 1
    for (uint64_t v64 = (uint64_t)v_lo + (uint64_t)tid; v64 < (uint64_t)V; v64 += 128ull) {
        float sc = eval_pen_score((uint32_t)v64);
        if (sc > my_max) my_max = sc;
    }
    float gmax_f = -FLT_MAX;
    scar_dev_coop_argmax_tiebreak_f32<128>(my_max, tid, tid, warp, lane, &gmax_f, nullptr);
    const double zmax = (double)gmax_f;

    double tau_star = 0.0, p_sum_tot = 0.0, inv_tie = 0.0;
    bool   use_tie  = false;
    scar_dev_coop_tsallis15_bisect_fn_f64<128>(
        V_nv, tid, warp, lane,
        [&](uint32_t rel_i) -> double {
            return (double)eval_pen_score(v_lo + rel_i) - zmax;
        },
        &tau_star, &p_sum_tot, nullptr, &use_tie, &inv_tie
    );

    return scar_dev_coop_tsallis15_select_qmc_u32<128>(
        v_lo, V, u_qmc, tid, warp, lane,
        [&](uint32_t v) -> double {
            double zi = (double)eval_pen_score(v) - zmax;
            if (use_tie) {
                return (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) ? inv_tie : 0.0;
            }
            double u = 0.5 * (zi - tau_star);
            return (u > 0.0) ? ((u * u) / p_sum_tot) : 0.0;
        }
    );
}

/* Single-source warp-per-slot cooperative SCache SlidingRing & BiorthogonalDualWheel weight helpers
 * (Threads in {128, 256}, 0 __syncthreads() inside slot loop, pure .shared SMEM, zero __restrict__;
 *  shared by scache_uscar_rrr.cu & uvv_titan_engine.cu Ghost-Jump; SCAR_SCACHE_COS_INIT_F32 in scar_math_2e_core.inc). */

/* Single-source per-thread Top-8 descending insertion-sort & 256T cooperative Top-8 extraction
 * (shared by scar_simplex_head_m8_scale_kernel fwd & scar_simplex_head_prep_mteff_kernel bwd). */
SCAR_DEV void scar_dev_top8_insert_f32(
    float my_top[SCAR_CAP_MARGIN_TOP_K],
    int* my_cnt,
    float val
) {
    if (val > my_top[SCAR_CAP_MARGIN_TOP_K - 1u]) {
        int pos = (int)(SCAR_CAP_MARGIN_TOP_K - 1u);
        while (pos > 0 && val > my_top[pos - 1]) {
            my_top[pos] = my_top[pos - 1];
            --pos;
        }
        my_top[pos] = val;
    }
    if (*my_cnt < (int)SCAR_CAP_MARGIN_TOP_K) ++(*my_cnt);
}

SCAR_DEV void scar_dev_coop256_extract_top8_f64(
    const float my_top[SCAR_CAP_MARGIN_TOP_K],
    int my_cnt,
    uint32_t k_cap,
    int tid,
    int warp,
    int lane,
    double* out_top1,
    double* out_topk,
    double* out_sum_topk
) {
    if (k_cap > SCAR_CAP_MARGIN_TOP_K) k_cap = SCAR_CAP_MARGIN_TOP_K;
    int safe_cnt = (my_cnt < 0) ? 0 : ((my_cnt > (int)SCAR_CAP_MARGIN_TOP_K) ? (int)SCAR_CAP_MARGIN_TOP_K : my_cnt);
    int cur_ptr = 0;
    double top1_d = 0.0;
    double topk_d = 0.0;
    double sum_d  = 0.0;
    #pragma unroll 1
    for (uint32_t k = 0u; k < k_cap; ++k) {
        float cand     = (cur_ptr < safe_cnt) ? my_top[cur_ptr] : -SCAR_FLT_MAX_F32;
        int   cand_idx = (cur_ptr < safe_cnt) ? tid : INT_MAX;
        float gc = -SCAR_FLT_MAX_F32;
        int   go = INT_MAX;
        scar_dev_coop256_argmax_tiebreak_f32(cand, cand_idx, tid, warp, lane, &gc, &go);
        if (go == INT_MAX) { top1_d = 0.0; topk_d = 0.0; sum_d = 0.0; break; }
        if (k == 0u) top1_d = (double)gc;
        if (k == k_cap - 1u) topk_d = (double)gc;
        sum_d += (double)gc;
        if (tid == go) ++cur_ptr;
    }
    if (out_top1 != nullptr) *out_top1 = top1_d;
    if (out_topk != nullptr) *out_topk = topk_d;
    if (out_sum_topk != nullptr) *out_sum_topk = sum_d;
}

/* Overflow-safe triangular number n*(n+1)/2 for all n <= 6074000999ULL (tri <= UINT64_MAX). */
SCAR_DEV uint64_t scar_dev_tri_half_u64(uint64_t n) {
    return (n & 1ULL) ? (n * ((n + 1ULL) >> 1)) : ((n >> 1) * (n + 1ULL));
}

/* Single-source triangular pair decoder (overflow-free across full [0, UINT64_MAX] & negative-safe):
 *   StrictLower=true:  0 <= out_col < out_row  (idx = row*(row-1)/2 + col)
 *   StrictLower=false: 0 <= out_lo <= out_hi   (idx = hi*(hi+1)/2 + lo)
 *   Note: for UpperTri (WY), (row, col) = (out_lo, out_hi); for LowerTri (Biorth), (i, j) = (out_hi, out_lo). */
template <bool StrictLower, typename IdxT, typename OutT>
SCAR_DEV void scar_dev_decode_tri_pair(IdxT idx, OutT* out_hi, OutT* out_lo) {
    if (out_hi == nullptr || out_lo == nullptr) return;
    if constexpr (std::is_signed<IdxT>::value) {
        if (idx < (IdxT)0) {
            *out_hi = (OutT)0;
            *out_lo = (OutT)0;
            return;
        }
    }
    const uint64_t u = (uint64_t)idx;
    const uint64_t kMaxTriN = 6074000999ULL; /* largest n with n*(n+1)/2 <= UINT64_MAX (T(n)=18446744070963499500) */
    if constexpr (StrictLower) {
        double est = floor(0.5 + sqrt(0.25 + 2.0 * (double)u));
        uint64_t i = (est < 1.0) ? 1ULL
                   : ((est > (double)(kMaxTriN + 1ULL)) ? (kMaxTriN + 1ULL) : (uint64_t)est);
        while (i > 1ULL && scar_dev_tri_half_u64(i - 1ULL) > u) --i;
        while (i <= kMaxTriN && scar_dev_tri_half_u64(i) <= u) ++i;
        *out_hi = (OutT)i;
        *out_lo = (OutT)(u - scar_dev_tri_half_u64(i - 1ULL));
    } else {
        double est = floor((-1.0 + sqrt(1.0 + 8.0 * (double)u)) * 0.5);
        uint64_t j = (est < 0.0) ? 0ULL
                   : ((est > (double)kMaxTriN) ? kMaxTriN : (uint64_t)est);
        while (j > 0ULL && scar_dev_tri_half_u64(j) > u) --j;
        while (j < kMaxTriN && scar_dev_tri_half_u64(j + 1ULL) <= u) ++j;
        *out_hi = (OutT)j;
        *out_lo = (OutT)(u - scar_dev_tri_half_u64(j));
    }
}

template <int Threads, bool WriteOut>
SCAR_DEV double scar_dev_scache_ring_weights_warp_f32(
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
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    constexpr uint32_t NumWarps = (uint32_t)(Threads / 32);
    if constexpr (WriteOut) {
        if (out_rw == nullptr) return 0.0;
    }
    __shared__ double s_ring_wsum_w[NumWarps];
    if constexpr (WriteOut) {
        for (uint32_t r = (uint32_t)tid; r < r_lim; r += (uint32_t)Threads) out_rw[r] = 0.0f;
    }
    __syncthreads();
    double ws_warp = 0.0;
    if (r_lim > 0u && qp != nullptr && r_keys != nullptr && r_val != nullptr) {
        #pragma unroll 1
        for (uint32_t r = (uint32_t)warp; r < r_lim; r += NumWarps) {
            if (!r_val[r]) continue;
            const float* rk = r_keys + (size_t)r * dk;
            double dp = 0.0, kn2 = 0.0;
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                double qv = (double)scar_dev_sanitize(qp[d]);
                double kv = (double)scar_dev_sanitize(rk[d]);
                dp  += qv * kv;
                kn2 += kv * kv;
            }
            double dp_t = scar_warp_reduce_sum_f64(dp);
            double n2_t = scar_warp_reduce_sum_f64(kn2);
            if (lane == 0) {
                float cs  = scar_dev_safe_cos_from_dots_f64(dp_t, n2_t);
                float w_r = scar_c1_cap_resonance(cs, SCAR_RING_KAPPA_F32);
                if constexpr (WriteOut) {
                    out_rw[r] = w_r;
                }
                ws_warp += (double)w_r;
            }
        }
    }
    if (lane == 0) s_ring_wsum_w[warp] = ws_warp;
    __syncthreads();
    double ret = 0.0;
    #pragma unroll
    for (uint32_t w = 0u; w < NumWarps; ++w) ret += s_ring_wsum_w[w];
    __syncthreads();
    return scar_isfinite_f64(ret) ? ret : 0.0;
}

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
    return scar_dev_scache_ring_weights_warp_f32<128, WriteOut>(
        qp, r_keys, r_val, r_lim, dk, out_rw, tid, warp, lane
    );
}

template <int Threads, bool WriteOut, bool ApplyHgateToOut>
SCAR_DEV float scar_dev_scache_biorth_weights_warp_f32(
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
    static_assert(Threads == 128 || Threads == 256, "Threads must be 128 or 256");
    constexpr uint32_t NumWarps = (uint32_t)(Threads / 32);
    if constexpr (WriteOut) {
        if (out_bw == nullptr) return 0.0f;
    }
    __shared__ float s_bio_mb_w[NumWarps];
    if constexpr (WriteOut) {
        for (uint32_t s = (uint32_t)tid; s < b_lim; s += (uint32_t)Threads) out_bw[s] = 0.0f;
    }
    __syncthreads();
    float mb_warp = SCAR_SCACHE_COS_INIT_F32;
    if (b_lim > 0u && qp != nullptr && b_keys != nullptr && b_val != nullptr) {
        const bool fused_duals = WriteOut && !ApplyHgateToOut && (b_duals_opt != nullptr);
        #pragma unroll 1
        for (uint32_t s = (uint32_t)warp; s < b_lim; s += NumWarps) {
            if (!b_val[s]) continue;
            const float* bk = b_keys + (size_t)s * dk;
            double d_raw = 0.0, kn2 = 0.0, d_dual = 0.0;
            if (fused_duals) {
                const float* bdk = b_duals_opt + (size_t)s * dk;
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    double qv = (double)scar_dev_sanitize(qp[d]);
                    double kv = (double)scar_dev_sanitize(bk[d]);
                    d_raw  += qv * kv;
                    kn2    += kv * kv;
                    d_dual += qv * (double)scar_dev_sanitize(bdk[d]);
                }
            } else {
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    double qv = (double)scar_dev_sanitize(qp[d]);
                    double kv = (double)scar_dev_sanitize(bk[d]);
                    d_raw += qv * kv;
                    kn2   += kv * kv;
                }
            }
            double dr_t = scar_warp_reduce_sum_f64(d_raw);
            double n2_t = scar_warp_reduce_sum_f64(kn2);
            double dc_d = fused_duals ? scar_warp_reduce_sum_f64(d_dual) : 0.0;
            if (lane == 0) {
                float raw_cs = scar_dev_safe_cos_from_dots_f64(dr_t, n2_t);
                if (raw_cs > mb_warp) mb_warp = raw_cs;
                if (fused_duals) {
                    if constexpr (WriteOut) {
                        out_bw[s] = scar_core_biorth_clamp_dual_f32(scar_dev_clamp_f64_to_f32(dc_d));
                    }
                }
            }
        }
    }
    if (lane == 0) s_bio_mb_w[warp] = mb_warp;
    __syncthreads();
    float mb = SCAR_SCACHE_COS_INIT_F32;
    #pragma unroll
    for (uint32_t w = 0u; w < NumWarps; ++w) {
        if (s_bio_mb_w[w] > mb) mb = s_bio_mb_w[w];
    }
    float hg = (b_lim > 0u && qp != nullptr && b_keys != nullptr && b_val != nullptr)
        ? scar_core_biorth_hgate_f32(mb) : 0.0f;
    __syncthreads();
    if constexpr (WriteOut && ApplyHgateToOut) {
        if (b_lim > 0u && qp != nullptr && b_duals_opt != nullptr && b_val != nullptr && hg > 0.0f) {
            #pragma unroll 1
            for (uint32_t s = (uint32_t)warp; s < b_lim; s += NumWarps) {
                if (!b_val[s]) continue;
                const float* bdk = b_duals_opt + (size_t)s * dk;
                double dp = 0.0;
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    dp += (double)scar_dev_sanitize(qp[d]) * (double)scar_dev_sanitize(bdk[d]);
                }
                double dp_tot = scar_warp_reduce_sum_f64(dp);
                if (lane == 0) {
                    float a = scar_dev_clamp_f64_to_f32(dp_tot);
                    out_bw[s] = scar_core_biorth_clamp_dual_f32(a) * hg;
                }
            }
            __syncthreads();
        }
    }
    return hg;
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
    return scar_dev_scache_biorth_weights_warp_f32<128, WriteOut, ApplyHgateToOut>(
        qp, b_keys, b_duals_opt, b_val, b_lim, dk, out_bw, tid, warp, lane
    );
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
    float*    d_scalars;        /* [SCAR_UVV_SCALARS_COUNT] (136) device scratch scalars (g_tau, g_gam, [8..135] NS frob) */
    float*    d_row_scales;     /* [SCAR_UVV_EXT_TILE_ROWS_MAX] per-row radial scale [0.5, 1.80] for MultiShell UVV equivariance */
    uint32_t  tile_rows;
    uint32_t  max_in_features;
    size_t    workspace_bytes;  /* < 4.5 MiB for max_I <= 6144; scales proportionally for larger d_model */
    void*     d_atls_ws;        /* Pre-allocated ATLS heal scratch (0 cudaMallocAsync on do_heal_atls!) */
    size_t    atls_ws_bytes;    /* Tracked separately from workspace_bytes to preserve < 4.5 MiB tile gate */
};

int  scar_cuda_ensure_e8_lut_initialized(void);
int  scar_cuda_ensure_e8_lut_ready_for_capture(cudaStream_t stream);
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
    float* d_xa_scratch,            /* [N, r_s + r_fast + 2] reusable workspace (d_xa_proj [N, r_tot] + d_row_exp [N] + d_row_flags [N] + d_any_ext [1] when N>=2) */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream = 0,
    const uint32_t* d_N_active = nullptr,
    const uint16_t* d_shells_u16 = nullptr,
    int fast_1slice = 0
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
    float* d_dyb_scratch,           /* [N, r_s + r_fast + 2] reusable workspace (d_dyb_proj [N, r_tot] + d_row_exp [N] + d_row_flags [N] + d_any_ext [1] when N>=2) */
    int N,
    int O,
    int I,
    int r_s,
    int r_fast,
    cudaStream_t stream = 0,
    const uint32_t* d_N_active = nullptr,
    const uint16_t* d_shells_u16 = nullptr,
    int fast_1slice = 0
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
    size_t work_scratch_floats = 0,  /* Must satisfy >= 2*R*D + ((R+31)/32)*1025 + 16 for zero cudaMalloc */
    const ScarStepControlBlock* d_step_ctrl = nullptr
);

/* Wave 7B-2: Transient Zero-Shadow Block-64 FP16 + 2^E UVV Gradient Accumulation View
 * (strictly transient across micro_idx = 0..accum_k-1, cleared to EMPTY on commit; 0 B when k_accum == 1). */
struct ScarUvvGradAccum {
    uint16_t* d_grad_h16;      /* [O, I] transient FP16 mantissa (2 B/elem) */
    int16_t*  d_grad_exp;      /* [O, I/64] Block-64 2^E exponent (SCAR_DEKKER_EXP_EMPTY_SENTINEL when zero) */
    float*    d_ga_acc;        /* [r_s, I] FP32 ternary A grad accum (NULL when r_s == 0) */
    float*    d_gb_acc;        /* [O, r_s] FP32 ternary B grad accum (NULL when r_s == 0) */
    float*    d_gam_acc;       /* [1] FP32 gamma_scar grad accum (NULL when r_s == 0) */
    uint32_t* d_active_micros; /* [1] Zero-Sync count of active micro-batches in window */
    uint32_t  accum_k;         /* total micro-steps in window (>= 2 when active) */
    uint32_t  micro_idx;       /* 0 .. accum_k - 1 (0=reset, accum_k-1=commit) */
    float     avg_denom;       /* explicit averaging divisor (> 0, e.g. K_acc; <= 0 -> d_active_micros[0]) */
};

/* Single-source 1D Zero-Sync gradient accumulation helpers (defined in e8_substrate.cu) */
int cuda_grad_accum_add_f32(
    float* d_dst,
    const float* d_src,
    size_t count,
    const uint32_t* d_active_guard,
    cudaStream_t stream = 0
);

int cuda_grad_accum_scale_f32(
    float* d_buf,
    size_t count,
    double scale,
    const uint32_t* d_active_guard,
    cudaStream_t stream = 0,
    const uint32_t* d_denom_u32 = nullptr
);

int cuda_grad_accum_fill_i16(
    int16_t* d_buf,
    size_t count,
    int16_t val,
    cudaStream_t stream = 0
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
    size_t ext_x_rot_floats = 0,
    uint16_t* d_shells_u16 = nullptr,
    int fast_1slice = 0,
    const ScarUvvGradAccum* grad_accum = nullptr,
    const ScarStepControlBlock* d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f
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
    uint32_t src_vernier_bits = 0xFFFFFFFFu,
    uint16_t* d_shells_u16 = nullptr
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
    cudaStream_t stream = 0,
    uint16_t* d_shells_u16 = nullptr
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
    int old_rfast = 0,
    uint16_t* d_shells_u16 = nullptr
);

/* --- frontend_f2_scouts.cu --- */

int cuda_tsallis15_cap_fwd_bwd(
    const float* d_scores,          /* [N, V] arbitrary V (256 .. 16384+!) */
    const int32_t* d_targets,       /* [N] or NULL (inference only); < 0 skips loss */
    const uint8_t* d_ooc_mask,      /* [N] or NULL (1 = 0x00 out-of-cone target) */
    float vacuum_kappa,
    float* d_probs_out,             /* [N, V] or NULL */
    uint8_t* d_actions_out,         /* [N] or NULL (Tsallis-1.5 + Noble-8 QMC 128-bit or 0x00 abstain) */
    float* d_grad_scores_out,       /* [N, V] or NULL */
    float* d_loss_accum,            /* [4] device {loss_fy_sum, loss_vac_sum, in_cone_cnt, ooc_cnt} or NULL */
    int N,
    int V,
    cudaStream_t stream = 0,
    const float* d_max_world_sup = nullptr /* [N] or NULL (canonical 0.70*cw+0.30*cb support) */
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
    cudaStream_t stream = 0,
    const ScarStepControlBlock* d_step_ctrl = nullptr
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
    int rm = 0,
    const uint32_t* d_N_active = nullptr
);

/* Single-source overflow-safe MoS gq workspace byte-size calculator (shared by cayley_mos_grouped & uvv_titan_engine) */
static inline int scar_mos_compute_gq_bytes(
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int r_m,
    size_t* out_bytes
) {
    if (d_cond <= 0 || d_bus <= 0 || d_target <= 0 || E <= 0 || r_m <= 0) return -2;
    size_t d_in = 0u, dt2 = 0u, gq_floats = 0u, er_tot = 0u, total_gq_floats = 0u, total_gq_bytes = 0u;
    if (scar_checked_add_sz((size_t)d_cond, (size_t)d_bus, &d_in) != 0 ||
        scar_checked_mul_sz((size_t)d_target, 2u, &dt2) != 0 ||
        scar_checked_add_sz(dt2, d_in, &gq_floats) != 0 ||
        scar_checked_mul_sz((size_t)E, (size_t)r_m, &er_tot) != 0 ||
        scar_checked_mul_sz(er_tot, gq_floats, &total_gq_floats) != 0 ||
        scar_checked_mul_sz(total_gq_floats, sizeof(float), &total_gq_bytes) != 0) {
        return -2;
    }
    if (out_bytes) *out_bytes = total_gq_bytes;
    return 0;
}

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
    const uint32_t* d_N_active = nullptr,
    int dual_cone = 0,
    int uv_stride_ranks = 0,        /* 0 => contiguous K * r_m; >0 => strided [M_act, uv_stride_ranks, d_target] */
    int uv_rank_off = 0,            /* rank offset within uv_stride_ranks (must be 0 when uv_stride_ranks == 0) */
    int uv_skip_memset = 0          /* 1 => caller manages inactive slots via r_eff / d_N_active (Zero-Copy fast path) */
);

int cuda_mos_grouped_2bit_bwd_accum(
    const float* d_h_cond,          /* [M_act, d_cond] */
    const float* d_bus_ctx,         /* [M_act, d_bus] */
    const float* d_mos_poles,       /* [E, d_cond] */
    const float* d_mos_kg,          /* [2, E] */
    const uint8_t* d_mos_u_2bit,    /* [E * r_m, d_target / 4] */
    const uint8_t* d_mos_a_2bit,    /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* d_mos_b_2bit,    /* [E * r_m, d_target / 4] */
    const float* d_topk_gates,      /* [M_act, K] */
    const int32_t* d_expert_counts, /* [E] */
    const int32_t* d_expert_offsets,/* [E + 1] */
    const int32_t* d_sorted_pair_idx,/* [M_act * K] */
    const float* d_gu_mos,          /* [M_act, K * r_m, d_target] */
    const float* d_gv_mos,          /* [M_act, K * r_m, d_target] */
    float* d_gh_cond_out,           /* [M_act, d_cond] accumulated (+=) */
    float* d_gbus_ctx_out,          /* [M_act, d_bus] accumulated (+=) */
    float* d_gpoles_out,            /* [E, d_cond] or NULL */
    float* d_gkg_out,               /* [2, E] or NULL */
    const float* d_mos_latent_u,    /* Optional [E * r_m, d_target] or NULL */
    const float* d_mos_latent_a,
    const float* d_mos_latent_b,
    float* d_mos_gq_ws,             /* REQUIRED non-NULL [E * r_m, 2 * d_target + d_cond + d_bus] */
    int zero_gq,                    /* 1 = memset d_mos_gq_ws to 0 first, 0 = accumulate across pulse chunks */
    uint32_t cap_denom_mult,        /* >= 1: total pulse chunks sharing d_mos_gq_ws/d_gpoles/d_gkg */
    float c1_tau,
    int M_act,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int K,
    int r_m,
    cudaStream_t stream = 0,
    int dual_cone = 0,
    const uint32_t* d_N_active = nullptr,
    int uv_stride_ranks = 0,        /* 0 => contiguous K * r_m; >0 => strided [M_act, uv_stride_ranks, d_target] */
    int uv_rank_off = 0             /* rank offset within uv_stride_ranks (must be 0 when uv_stride_ranks == 0) */
);

int cuda_mos_grouped_2bit_bwd_commit(
    const uint8_t* d_mos_u_2bit,    /* [E * r_m, d_target / 4] */
    const uint8_t* d_mos_a_2bit,    /* [E * r_m, (d_cond + d_bus) / 4] */
    const uint8_t* d_mos_b_2bit,    /* [E * r_m, d_target / 4] */
    const int32_t* d_expert_counts, /* REQUIRED non-NULL [E] total counts across all pulse chunks */
    const float* d_mos_gq_ws,       /* REQUIRED non-NULL [E * r_m, 2 * d_target + d_cond + d_bus] */
    uint8_t* d_mos_u_upd_2bit,      /* In-place Rational C^1 Zero-STE ternary update or NULL */
    uint8_t* d_mos_a_upd_2bit,
    uint8_t* d_mos_b_upd_2bit,
    float* d_mos_latent_u,          /* Optional [E * r_m, d_target] or NULL */
    float* d_mos_latent_a,
    float* d_mos_latent_b,
    float lr_mos,
    float c1_tau,
    int d_cond,
    int d_bus,
    int d_target,
    int E,
    int r_m,
    cudaStream_t stream = 0,
    float* d_gtan_u_out = nullptr,
    float* d_gtan_a_out = nullptr,
    float* d_gtan_b_out = nullptr,
    uint64_t step_seed = 0ULL,
    const ScarStepControlBlock* d_step_ctrl = nullptr,
    float ctrl_lr_scale = 0.25f,
    uint64_t ctrl_step_xor_tag = 0ULL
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
    float* d_mos_gq_ws = nullptr,
    int dual_cone = 0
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
    int r_s = 0,
    const uint16_t* d_mix_shells_u16 = nullptr,
    int fast_1slice = 0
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
    int r_s = 0,
    const uint16_t* d_mix_shells_u16 = nullptr,
    int fast_1slice = 0
);

/* --- scache_uscar_rrr.cu --- */

#define SCAR_WY_CKPT_SLOTS_LEGACY       12u
#define SCAR_WY_CKPT_SLOTS_DEFAULT      36u   /* 4 reserved + 32 direct O(1) checkpoints (0 replay for T<=2048 @ C=64) */
#define SCAR_WY_CKPT_RSV_SLOTS          4u
#define SCAR_WY_CKPT_SLOTS_MIN          8u
#define SCAR_RRR_PER_BATCH_META_FLOATS  8ULL  /* obs_cnt[1] + rt_bkts[2] + assign_bkt[1] + assign_slot[1] + owner[1] + pad */
#define SCAR_BEHRENS_BWD_MAX_CTAS       256u
#define SCAR_RING_BANDED_TILE_Q         64u   /* Query/Key tile width for Wave 7A-1b 768-CTA Banded Dekker-WMMA Ring */
#define SCAR_RING_BANDED_MAX_RL         512u  /* Max ring_len eligible for Banded Dekker-WMMA Ring fast path */
#define SCAR_BIORTH_BUCKET_SMEM_MAX     64u   /* Max slots_per_bkt for pure-.shared 256T Cholesky+TRSM */

static_assert(sizeof(int32_t) == sizeof(float), "RRR/USCAR workspace relies on 32-bit int/float parity");

SCAR_HD bool scar_scache_can_ring_banded(int is_mh, uint32_t rl, uint32_t dk, uint32_t db) {
    return (is_mh != 0) && (rl > 0u) && (rl <= SCAR_RING_BANDED_MAX_RL) && (dk >= 16u) && (db >= 16u);
}

SCAR_HD bool scar_scache_can_biorth_bucket(uint32_t bslots, uint32_t bbuckets) {
    return (bslots > 0u) && (bbuckets >= 2u) && (bbuckets <= SCAR_BIORTH_MAX_BUCKETS) &&
           ((bslots % bbuckets) == 0u) && ((bslots / bbuckets) <= SCAR_BIORTH_BUCKET_SMEM_MAX);
}

SCAR_HD bool scar_scache_use_split_rb_fast(
    int is_mh,
    int update_state,
    uint32_t rl,
    uint32_t bslots,
    uint32_t bbuckets,
    uint32_t dk,
    uint32_t db
) {
    if (rl == 0u && bslots == 0u) return false;
    bool ring_ok = (rl == 0u) || ((update_state != 0) && scar_scache_can_ring_banded(is_mh, rl, dk, db));
    bool bio_ok  = (bslots == 0u) || scar_scache_can_biorth_bucket(bslots, bbuckets);
    return ring_ok && bio_ok;
}

/* Single-source BiorthogonalDualWheel sign-bit bucket hash (raw >= 0.0f preserves NaN->0 bit parity with CPU/Metal) */
SCAR_DEV uint32_t scar_dev_biorth_hash_bucket(const float* kp, uint32_t dk, uint32_t n_bkts) {
    if (kp == nullptr || n_bkts <= 1u) return 0u;
    uint32_t hbits = 0u;
    for (uint32_t bit = 0u; bit < SCAR_BIORTH_HASH_BITS && (bit * SCAR_BIORTH_HASH_STRIDE) < dk; ++bit) {
        if (kp[bit * SCAR_BIORTH_HASH_STRIDE] >= 0.0f) hbits |= (1u << bit);
    }
    return hbits % n_bkts;
}

/* Deterministic lowest-slot cosine tie-break comparator shared across Biorth fwd/bwd reductions */
SCAR_DEV bool scar_dev_biorth_cos_better(float cand_cos, int cand_s, float best_cos, int best_s) {
    return (cand_s >= 0) &&
           (cand_cos > best_cos || (cand_cos == best_cos && (best_s < 0 || cand_s < best_s)));
}

/* Pack finite (max_bcos, s_star >= 0) into sortable uint64_t for atomicMax (0ULL == no valid slot, lowest s_star tie-break!) */
SCAR_DEV uint64_t scar_dev_biorth_pack_max_u64(float max_bcos, int s_star) {
    if (s_star < 0) return 0ULL;
    float mb = scar_dev_sanitize(max_bcos);
    if (mb == 0.0f) mb = 0.0f; /* canonicalize -0.0f -> +0.0f */
    uint32_t bits = __float_as_uint(mb);
    uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((uint64_t)ordered << 32) | (uint64_t)(~(uint32_t)s_star);
}

/* Unpack (max_bcos, s_star) and return h_gate = scar_core_biorth_hgate_f32(max_bcos) (0.0f when pack == 0ULL). */
SCAR_DEV float scar_dev_biorth_unpack_max_u64(uint64_t pack, float* out_max_bcos, int* out_s_star) {
    if (pack == 0ULL) {
        if (out_max_bcos) *out_max_bcos = SCAR_SCACHE_COS_INIT_F32;
        if (out_s_star)   *out_s_star   = -1;
        return 0.0f;
    }
    uint32_t ordered = (uint32_t)(pack >> 32);
    uint32_t bits = (ordered & 0x80000000u) ? (ordered & 0x7FFFFFFFu) : ~ordered;
    float mb = scar_dev_sanitize(__uint_as_float(bits));
    int ss = (int)(~(uint32_t)(pack & 0xFFFFFFFFULL));
    if (out_max_bcos) *out_max_bcos = mb;
    if (out_s_star)   *out_s_star   = ss;
    return scar_core_biorth_hgate_f32(mb);
}

SCAR_HD uint32_t scar_wy_clamp_chunk_size(uint32_t wy_chunk_size) {
    return (wy_chunk_size > 0u && wy_chunk_size <= 64u) ? wy_chunk_size : 64u;
}

SCAR_HD uint32_t scar_wy_default_ckpt_slots(uint32_t d_k_head, int is_mh) {
    return (is_mh != 0 || d_k_head <= SCAR_MH_HEAD_DIM) ? SCAR_WY_CKPT_SLOTS_DEFAULT : SCAR_WY_CKPT_SLOTS_LEGACY;
}

SCAR_HD uint32_t scar_wy_effective_bwd_chunk_size(uint32_t wy_chunk_size, uint32_t d_k_head) {
    uint32_t c_max = scar_wy_clamp_chunk_size(wy_chunk_size);
    uint32_t c_eff = (d_k_head < c_max) ? d_k_head : c_max;
    return (c_eff > 0u) ? c_eff : 1u;
}

SCAR_HD void scar_wy_ckpt_plan(
    int n_chunks,
    int avail_ckpt,
    int* out_seg_len,
    int* out_n_macro,
    int* out_k_local
) {
    int eff_avail = (avail_ckpt > 0) ? avail_ckpt : 1;
    bool direct_ckpt = (n_chunks <= eff_avail);
    int k_macro = direct_ckpt ? ((n_chunks > 0) ? n_chunks : 1) : ((eff_avail >= 4) ? (eff_avail / 2) : 1);
    int seg_len = direct_ckpt ? 1 : ((n_chunks + k_macro - 1) / k_macro);
    if (seg_len < 1) seg_len = 1;
    int n_macro = (n_chunks > 0) ? ((n_chunks + seg_len - 1) / seg_len) : 0;
    int k_local = eff_avail - n_macro;
    if (k_local < 0) k_local = 0;
    if (out_seg_len) *out_seg_len = seg_len;
    if (out_n_macro) *out_n_macro = n_macro;
    if (out_k_local) *out_k_local = k_local;
}

SCAR_HD bool scar_wy_use_tiled16(uint32_t d_k_head, int C) {
    return (d_k_head > SCAR_MH_HEAD_DIM) || (d_k_head >= 16u && C >= 16);
}

static inline size_t scar_rrr_per_batch_work_floats(uint32_t dw, uint32_t dk, uint32_t db) {
    return 32ULL * ((size_t)dw + (size_t)dk + 2ULL * (size_t)db)
         + (size_t)db * 16ULL
         + SCAR_RRR_PER_BATCH_META_FLOATS;
}

int cuda_wy_fwd_scan(
    const float* d_q,               /* [B_tot, L_max, d_key] or ragged via pulse_offsets */
    const float* d_k,               /* [B_tot, L_max, d_key] */
    const float* d_v,               /* [B_tot, L_max, d_bus] */
    const float* d_beta,            /* [B_tot, L_max, G] */
    const int32_t* d_pulse_offsets, /* [B + 1] or NULL (dense [B, L, ...]) */
    float* d_w_fast_inout,          /* [B, G, d_sub, d_k_head] updated in-place (or cloned) */
    float* d_wy_out,                /* [total_P, d_bus] */
    uint32_t B,
    uint32_t L_dense,               /* Used when d_pulse_offsets == NULL */
    uint32_t G,
    uint32_t d_sub,
    uint32_t d_key,
    uint32_t wy_chunk_size,         /* 64 (unclamped!) */
    int enable_gamma_decay,         /* 1 -> gamma_i retention */
    cudaStream_t stream = 0,
    uint32_t max_P_opt = 0u,        /* Optional upper bound clamping ragged d_pulse_offsets */
    int is_mh = 0,                  /* 1 -> Multi-Head Block-Diagonal (d_k_head=64, k_off=g*64, MH slope LUT) */
    float* d_wy_ckpt_out = nullptr, /* Optional [B*G, ckpt_slots_per_bg, d_sub*d_k_head] pre-populated for bwd */
    uint32_t ckpt_slots_per_bg = 0u /* >= SCAR_WY_CKPT_SLOTS_MIN to populate Level-1 checkpoints during fwd */
);

int cuda_wy_bwd_scan(
    const float* d_q,               /* [B, L, d_key] or ragged via pulse_offsets */
    const float* d_k,               /* [B, L, d_key] */
    const float* d_v,               /* [B, L, d_bus] */
    const float* d_beta,            /* [B, L, G] */
    const float* d_w_init,          /* [B, G, d_sub, d_k_head] snapshot before fwd */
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
    cudaStream_t stream = 0,
    uint32_t max_P_opt = 0u,        /* Optional upper bound clamping ragged d_pulse_offsets */
    int is_mh = 0,                  /* 1 -> Multi-Head Block-Diagonal (d_k_head=64, k_off=g*64, zero atomic contention) */
    int ckpts_prepopulated = 0      /* 1 -> skip Level-1 fwd replay (fail-closed if arena null / slots < 8 / mode != 1) */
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
    uint32_t biorth_buckets = 0u,
    int enable_scache_mh = 0
);

/* Reusable [hf | hw] -> x_qkv concatenation + Interleaved Pure-MH-WY inner stage helpers */
int cuda_bus_concat_hf_hw(
    const float* d_hf,
    const float* d_hw,
    const uint32_t* d_T_pulsos,
    float* d_x_qkv_out,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw,
    cudaStream_t stream = 0
);

int cuda_scache_mh_inner_prep_qkv_fwd(
    const float* d_y_qkv,
    const float* d_pulse_surprise,
    const uint32_t* d_T_pulsos,
    float* d_q_out,
    float* d_k_out,
    float* d_v_out,
    float* d_beta_out,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G,
    cudaStream_t stream = 0
);

int cuda_scache_mh_inner_bus_inject_fwd(
    const float* d_wy_out,
    const uint32_t* d_T_pulsos,
    float* d_pbus_inout,
    uint32_t max_P,
    uint32_t db,
    cudaStream_t stream = 0
);

int cuda_scache_mh_inner_bus_uninject_and_sat_bwd(
    const float* d_wy_out,
    const float* d_g_pbus,
    const uint32_t* d_T_pulsos,
    float* d_pbus_inout,
    float* d_g_wy_out,
    uint32_t max_P,
    uint32_t db,
    cudaStream_t stream = 0
);

int cuda_scache_mh_inner_prep_qkv_bwd(
    const float* d_y_qkv,
    const float* d_pulse_surprise,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_dq,
    const float* d_dk,
    const float* d_dv,
    const float* d_dbeta,
    const uint32_t* d_T_pulsos,
    float* d_dy_qkv_out,
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t G,
    cudaStream_t stream = 0
);

int cuda_scache_mh_inner_accum_dx_hf_hw(
    const float* d_dx_qkv,
    const uint32_t* d_T_pulsos,
    float* d_g_phf_inout,
    float* d_g_phw_inout,
    uint32_t max_P,
    uint32_t df,
    uint32_t dw,
    cudaStream_t stream = 0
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
    uint32_t* d_uscar_hits = nullptr,       /* [1] optional atomic .uscar v2 hit counter */
    const uint16_t* d_qkv_shells_u16 = nullptr, /* [out_qkv, (df+dw)/64] SCARFD10 E8-MultiShell */
    const uint16_t* d_tc_shells_u16 = nullptr,  /* [d_bus, (3*dw)/64] SCARFD10 E8-MultiShell */
    float* d_sat_inv_inout = nullptr,           /* Optional [max_P] persistent saturation scale (Stage 3 write -> Stage 8 read) */
    int skip_uscar_recompute_bwd = 0,           /* 1 -> Stage 8 skips redundant USCAR + preserves restored d_bus_ctx_out/d_sat_inv_inout */
    int fast_1slice = 0,                        /* 1 -> opt-in Wave 7B-1 1-Slice FP16 + 2^E training path (0 = exact 2-Slice Dekker) */
    const ScarStepControlBlock* d_step_ctrl = nullptr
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
#endif /* SCAR_CUDA_COMMON_CUH */

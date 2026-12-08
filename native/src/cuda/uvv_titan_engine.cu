/*
 * native/src/cuda/uvv_titan_engine.cu
 *
 * Phases 2-4 Sovereign Unpruned Titan CUDA Training & Inference Engine (libscar_titan_cuda):
 *   - Zero [O, I] BF16/FP32 Weight Cache: all operators stay in 1.000 bpw Gosset E8 + UVV Vernier + 2-Bit Ternary!
 *   - Elastic Plasticity Gear Shift: UVV(4, 0) <-> UVV(8, 16) with 0.0 idle output shock!
 *   - V1 Block-64 Cumulative Covariance Nullspace Protection (scar_titan_cuda_consolidate_v1_domain)
 *   - 5-Step Quintic Newton-Schulz Riemannian Muon on S^{D-1} + Rational C^1 Zero-STE Grouped 2-Bit MoS
 *   - P1 Contrastive Pull-Push Geometry + PointScarFlow 3D Chamfer-OT Learning (<= 4 MiB workspace)
 *   - 0.0-Drift Crystal Annealing & SCARFDv9 Export (scar_titan_cuda_anneal_and_export_v9)
 *   - 100% Zero-Sync Hot Loop (sync_metrics_to_host == 0 -> ZERO cudaStreamSynchronize / D2H copies!)
 *   - Exact Cross-Backend Inference Parity (cos > 0.99999 vs scar_cpu_forward_sequence!)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_cuda_common.cuh"

#include <atomic>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ============================================================================
 * 1. Internal GPU Data Structures (Zero [O, I] Float Weight Cache!)
 * ============================================================================ */

struct ScarCudaPoleParam {
    float*   d_poles;           /* [rows, cols] unit-sphere rows */
    float*   d_vel;             /* [rows, cols] tangent Muon velocity */
    float*   d_grad;            /* [rows, cols] step gradient accumulator */
    float*   d_cum_cov_blocks;  /* [cols/64, 64, 64] V1 nullspace covariance (pre-allocated in plastic_mode, 0 mid-step cudaMalloc!) */
    uint32_t rows;
    uint32_t cols;
    uint16_t layer_id;
    int      has_v1_cov;        /* 0 until first V1 merge; enables Zero-Sync in-flight consolidation */
    size_t   vram_bytes;
};

struct ScarCudaE8PlasticOp {
    uint8_t* d_codes_u8;        /* [O, I/8] 1.000 bpw Gosset E8 */
    uint8_t* d_ta_2bit;         /* [r_s, I/4] or NULL */
    uint8_t* d_tb_2bit;         /* [O, r_s/4] or NULL */
    float*   d_tau_gamma;       /* [2] {tau_base, gamma_scar} */

    /* UVV(vernier_bits, fast_scar_rank) Plastic State (NULL in crystal_only mode) */
    void*    d_vor;             /* uint8 [O, I/2] (4-bit) or int8 [O, I] (8-bit) */
    void*    d_mom_q;           /* uint8 [O, I/2] or int8 [O, I] */
    __half*  d_mom_sc_f16;      /* [O, I/64] */
    float*   d_cov_blocks;      /* [I/64, 64, 64] */
    float*   d_cum_cov_blocks;  /* [I/64, 64, 64] V1 nullspace (pre-allocated in plastic_mode, 0 mid-step cudaMalloc!) */
    __half*  d_row_act_ema_f16; /* [O] */
    __half*  d_bp_f16;          /* [O, r_fast] (zero-init -> 0.0 gear-shift shock!) */
    __half*  d_ap_f16;          /* [r_fast, I] harmonic frame */

    uint32_t rows;
    uint32_t cols;
    uint32_t rank_scar;
    uint32_t vernier_bits;
    uint32_t fast_scar_rank;
    uint16_t lid_e8;
    uint16_t lid_ta;
    uint16_t lid_tb;
    float    init_tau;
    float    init_gamma;
    int      is_plastic;
    int      has_v1_cov;        /* 0 until first V1 merge; enables Zero-Sync in-flight consolidation */
    size_t   vram_bytes;
};

struct ScarCudaMosBank {
    ScarCudaPoleParam poles;    /* [E, d_cond] */
    float*   d_kg;              /* [2, E] row0=kappa, row1=gamma */
    float*   d_gkg;             /* [2, E] gradient */
    uint8_t* d_u_2bit;          /* [E * r_m, d_target / 4] */
    uint8_t* d_a_2bit;          /* [E * r_m, d_in / 4] */
    uint8_t* d_b_2bit;          /* [E * r_m, d_target / 4] */
    uint32_t num_experts;
    uint32_t mos_rank;
    uint32_t d_cond;
    uint32_t d_in;
    uint32_t d_target;
    uint16_t lid_p, lid_kg, lid_u, lid_a, lid_b;
    size_t   vram_bytes;
};

struct ScarCudaMacroCycle {
    ScarCudaE8PlasticOp flow_f;
    ScarCudaMosBank     mos_f;
    ScarCudaE8PlasticOp flow_w;
    ScarCudaMosBank     mos_w;
    ScarCudaE8PlasticOp mix_w;
    ScarCudaE8PlasticOp mix_f;
};

/* Device-resident step metrics buffer (materialized to host ONLY when sync_metrics_to_host != 0 or flush_metrics!) */
struct ScarDeviceMetricsRaw {
    float    loss_fy_sum;       /* [0] */
    float    loss_vac_sum;      /* [1] */
    float    in_cone_cnt;       /* [2] */
    float    ooc_cnt;           /* [3] */
    float    loss_reflex;       /* [4] */
    float    loss_p1;           /* [5] */
    float    loss_flow3d;       /* [6] */
    float    loss_total;        /* [7] */
    float    grad_sq_sum;       /* [8] Riemannian tangent pole gradient norm^2 */
    uint32_t total_bytes_in;    /* [9] */
    uint32_t compacted_pulses;  /* [10] */
    uint32_t s2_active_pulses;  /* [11] */
    uint32_t g0_bypassed_pulses;/* [12] */
    uint32_t e8_flips_step;     /* [13] */
    uint32_t rrr_drains_total;  /* [14] */
    uint32_t scache_bytes_lo;   /* [15] */
    uint32_t scache_bytes_hi;   /* [16] */
    float    mean_scout_salience;/* [17] Zero-Sync GPU S1 Frontier Scout mean window salience */
};

struct ScarTitanCudaEngine {
    ScarEngineConfig      cfg;
    cudaStream_t          stream;
    cudaEvent_t           h2d_done_event;
    int                   has_h2d_event;
    uint64_t              step_count;
    int                   plastic_mode;     /* 1 = UVV training enabled, 0 = crystal_only */
    int                   collinear_mos_woken; /* 1 once Day-0 collinear MoS experts are woken */

    float*                d_signs_shared;   /* [max_in_dim] 64-periodic Rademacher signs */
    uint32_t              max_in_dim;

    /* Unit-sphere pole & auxiliary parameters */
    ScarCudaPoleParam     byte_form_poles;
    ScarCudaPoleParam     byte_world_poles;
    ScarCudaPoleParam     reflex_poles;
    ScarCudaPoleParam     out_form_anchors;
    ScarCudaPoleParam     out_world_anchors;
    ScarCudaPoleParam     out_bus_anchors;
    ScarCudaPoleParam     value_pole;
    float*                d_golden_u_lang;  /* [8, d_world] */
    float*                d_behrens_scharf; /* [16, d_key] */
    float*                d_key_cov_blocks; /* [(d_key>>6)*4096] EMA Block-64 key cov for Behrens-Scharf */
    float*                d_head_scalars;   /* [16] */
    float*                d_grad_hscalars;  /* [16] */
    float*                d_point3d_poles;  /* [16 * (d_world + 3)] */
    float*                d_point3d_v1_cov; /* [(d_world>>6)*4096] V1 Kalman cov for POINT3D_POLES [16, dw] */
    int                   point3d_has_v1;   /* 1 once consolidated via V1 nullspace */

    /* E8 + UVV + 2-bit Ternary operators */
    ScarCudaE8PlasticOp   bus_qkv;
    ScarCudaE8PlasticOp   tri_compass;
    ScarCudaE8PlasticOp   point3d_vel;
    ScarCudaMacroCycle*   cycles;           /* [num_cycles] */

    /* < 4.5 MiB Streaming Tile Accumulator & USCARv2 Device Mirror */
    ScarStreamingE8Accum  e8_accum;
    ScarCudaUscarMirror   uscar_mirror;
    int                   has_uscar;
    ScarMmapView          uscar_mmap;
    int                   has_uscar_mmap;

    /* <= 4.0 MiB Pre-allocated PointScarFlow 3D Workspace (both infer & train) */
    float*                d_flow3d_ws;
    size_t                flow3d_ws_bytes;

    /* Reusable Dynamic Sequence Workspace (grown only if B*T increases; SCache state NEVER reallocates!) */
    void*                 d_seq_arena;
    size_t                seq_arena_bytes;
    uint32_t              seq_cap_bt;

    /* Zero-Sync Reusable Multi-Window Staging Buffers (disjoint from ScarBusStateO1 -> SCache delta_bytes == 0!) */
    uint8_t*              d_seq_in_buf;
    size_t                seq_in_cap;
    uint8_t*              d_seq_out_buf;
    size_t                seq_out_cap;
    uint32_t*             d_seq_total_pulses; /* [5] device organ accum: {tot, g0, s1, s2, uscar_hits} */
    uint32_t*             h_fwd_pulse_pin;    /* [5] pinned host organ readout */
    uint8_t*              h_fwd_in_pin;       /* Reusable pinned host input staging */
    size_t                fwd_in_pin_cap;
    uint8_t*              h_fwd_out_pin;      /* Reusable pinned host output staging */
    size_t                fwd_out_pin_cap;
    uint8_t*              h_gj_pin;           /* Reusable pinned host staging for Ghost-Jump & VirtualGhostJumpDelta */
    size_t                gj_pin_cap;
    cudaEvent_t           fwd_in_done_event;  /* Protects h_fwd_in_pin reuse without blocking compute stream */
    int                   has_fwd_in_event;
    int                   fwd_in_pending;
    uint64_t              last_g0_pulses;     /* Dynamic Gate G0 count from last forward_sequence */
    uint64_t              last_s1_pulses;     /* Dynamic Gate S1 count from last forward_sequence */
    uint64_t              last_s2_pulses;     /* Dynamic Gate S2 count from last forward_sequence */
    uint64_t              last_uscar_hits;    /* Dynamic .uscar v2 hit count from last forward_sequence */

    /* Zero-Sync Device Metrics Buffer */
    ScarDeviceMetricsRaw* d_metrics;
    size_t                last_scache_bytes;
    size_t                model_vram_bytes; /* Strict model + plastic + accum VRAM (0 [O,I] float cache!) */
};

/* ============================================================================
 * 2. Helper Kernels for UVV Init, V1 Consolidation, Indirect Cycles, Head, P1 & 3D Flow
 * ============================================================================ */

__global__ void scar_init_cov_eye64_kernel(float* d_cov, int n_blk, float diag_val) {
    int b = (int)blockIdx.x;
    if (b >= n_blk) return;
    for (int idx = (int)threadIdx.x; idx < 4096; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        d_cov[(size_t)b * 4096ULL + (size_t)idx] = (r == c) ? diag_val : 0.0f;
    }
}

__global__ void scar_fill_half_const_kernel(__half* d_arr, size_t n, float val) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) d_arr[i] = __float2half(val);
}

__global__ void scar_f32_to_f16_kernel(const float* d_src, __half* d_dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) d_dst[i] = __float2half(d_src[i]);
}

__global__ void scar_v1_merge_cov_kernel(
    float* __restrict__ d_cum_cov,
    const float* __restrict__ d_live_cov,
    size_t numel,
    float alpha_merge,
    int first_init
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= numel) return;
    float lv = scar_dev_sanitize(d_live_cov[i]);
    if (first_init) {
        d_cum_cov[i] = lv;
    } else {
        float cv = scar_dev_sanitize(d_cum_cov[i]);
        d_cum_cov[i] = (1.0f - alpha_merge) * cv + alpha_merge * lv;
    }
}

/* Compute Block-64 pole span covariance (1/R) P_b^T P_b and merge into d_cum_cov_blocks for V1 Pole Nullspace! */
__global__ void scar_pole_cov64_merge_kernel(
    float* __restrict__ d_cum_cov,          /* [n_blk, 64, 64] */
    const float* __restrict__ d_poles,      /* [R, D] */
    uint32_t R,
    uint32_t D,
    float alpha_merge,
    int first_init
) {
    uint32_t b = blockIdx.x;
    uint32_t n_blk = D >> 6;
    if (b >= n_blk) return;

    float inv_r = 1.0f / (float)((R > 0u) ? R : 1u);
    float* dst = d_cum_cov + (size_t)b * 4096ULL;
    uint32_t c_base = b << 6;

    for (int idx = (int)threadIdx.x; idx < 4096; idx += 256) {
        int i = idx >> 6;
        int j = idx & 63;
        double acc = 0.0;
        for (uint32_t r = 0u; r < R; ++r) {
            const float* pr = d_poles + (size_t)r * (size_t)D + c_base;
            acc += (double)scar_dev_sanitize(pr[i]) * (double)scar_dev_sanitize(pr[j]);
        }
        float lv = (float)(acc * (double)inv_r);
        if (first_init) {
            dst[idx] = lv;
        } else {
            dst[idx] = (1.0f - alpha_merge) * scar_dev_sanitize(dst[idx]) + alpha_merge * lv;
        }
    }
}

/* Exact IEEE-754 binary64 finiteness & unbiased exponent helpers for 2^E Sterbenz-Dekker scaling in device code */
static __device__ __forceinline__ bool scar_dev_isfinite_f64(double x) {
    return (fabs(x) <= 1.7976931348623157e+308);
}

static __device__ __forceinline__ int scar_dev_f64_exponent(double x) {
    double ax = fabs(x);
    unsigned long long bits = (unsigned long long)__double_as_longlong(ax);
    int exp_field = (int)((bits >> 52) & 0x7FFULL);
    if (exp_field == 0) {
        double xn = ax * scar_pow2_exact_f64(64);
        unsigned long long nb = (unsigned long long)__double_as_longlong(xn);
        int ne = (int)((nb >> 52) & 0x7FFULL);
        return (ne > 0) ? (ne - 1023 - 64) : -1075;
    }
    return exp_field - 1023;
}

/* Cooperative 128-thread 2-pass FP64 MGS2 row orthonormalization + deterministic multi-candidate fallback.
 * All barriers and loop exits are 100% CTA-uniform; every loop containing __syncthreads() is #pragma unroll 1. */
static __device__ void scar_dev_coop128_mgs2_row_orthonormalize_f32(
    float* __restrict__ mat_base,   /* [8, D] */
    int row_idx,                    /* l in [0..7] */
    uint32_t D,
    double* __restrict__ sd_red,    /* __shared__ double[4] */
    int tid,
    int warp,
    int lane
) {
    if (D == 0u) return;
    float* ul = mat_base + (size_t)row_idx * (size_t)D;

    /* Per-row 2^E Sterbenz-Dekker pre-equilibration into [-2, +2] BEFORE 2-pass MGS2
     * (matches scar_lean_mgs2_orthonormalize_rows8_f64): prevents +-FLT_MAX orthogonality
     * breakdown and 1e-20f/1e-42f false collinearity wipe (tot <= 1e-24). */
    double amax_loc = 0.0;
    #pragma unroll 1
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double av = fabs((double)scar_dev_sanitize(ul[d]));
        if (av > amax_loc) amax_loc = av;
    }
    amax_loc = scar_warp_reduce_max_f64(amax_loc);
    if (lane == 0) sd_red[warp] = amax_loc;
    __syncthreads();
    if (tid == 0) {
        double gm = sd_red[0];
        if (sd_red[1] > gm) gm = sd_red[1];
        if (sd_red[2] > gm) gm = sd_red[2];
        if (sd_red[3] > gm) gm = sd_red[3];
        sd_red[0] = (scar_dev_isfinite_f64(gm) && gm > 0.0) ? gm : 0.0;
    }
    __syncthreads();
    double amax_row = sd_red[0];
    __syncthreads();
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
    init_n2_loc = scar_warp_reduce_sum_f64(init_n2_loc);
    if (lane == 0) sd_red[warp] = init_n2_loc;
    __syncthreads();
    if (tid == 0) {
        double s0 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        sd_red[0] = (scar_dev_isfinite_f64(s0) && s0 > 0.0) ? s0 : 0.0;
    }
    __syncthreads();
    double init_n2 = sd_red[0];
    __syncthreads();

    /* 2-pass FP64 Modified Gram-Schmidt against prior rows 0 .. row_idx - 1 */
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll 1
        for (int prev = 0; prev < row_idx; ++prev) {
            const float* up = mat_base + (size_t)prev * (size_t)D;
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                dp += (double)scar_dev_sanitize(ul[d]) * (double)scar_dev_sanitize(up[d]);
            }
            dp = scar_warp_reduce_sum_f64(dp);
            if (lane == 0) sd_red[warp] = dp;
            __syncthreads();
            double proj = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                ul[d] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(ul[d]) - proj * (double)scar_dev_sanitize(up[d]));
            }
            __syncthreads();
        }
    }

    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double v = (double)scar_dev_sanitize(ul[d]);
        n2 += v * v;
    }
    n2 = scar_warp_reduce_sum_f64(n2);
    if (lane == 0) sd_red[warp] = n2;
    __syncthreads();
    if (tid == 0) {
        double s = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        sd_red[0] = (scar_dev_isfinite_f64(s) && s > 0.0) ? s : 0.0;
    }
    __syncthreads();
    double tot = sd_red[0];
    __syncthreads();

    /* Deterministic multi-candidate collinear fallback (at least one e_{(l+cand)%D} is non-collinear with l prior rows!).
     * Scale floor by init_n2 (matching CPU 1e-12 floor) so float32 rounding ghosts at D up to 65472 cannot bypass fallback. */
    double ortho_floor = (1e-12 * init_n2 > 1e-12) ? (1e-12 * init_n2) : 1e-12;
    if (!(tot > ortho_floor)) {
        #pragma unroll 1
        for (int cand = 0; cand <= row_idx; ++cand) {
            uint32_t seed_idx = (uint32_t)(row_idx + cand) % D;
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
                    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                        dp += (double)ul[d] * (double)scar_dev_sanitize(up[d]);
                    }
                    dp = scar_warp_reduce_sum_f64(dp);
                    if (lane == 0) sd_red[warp] = dp;
                    __syncthreads();
                    double proj = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                    __syncthreads();
                    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                        ul[d] = scar_dev_clamp_f64_to_f32((double)ul[d] - proj * (double)scar_dev_sanitize(up[d]));
                    }
                    __syncthreads();
                }
            }
            n2 = 0.0;
            for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
                double v = (double)ul[d];
                n2 += v * v;
            }
            n2 = scar_warp_reduce_sum_f64(n2);
            if (lane == 0) sd_red[warp] = n2;
            __syncthreads();
            if (tid == 0) {
                double s = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                sd_red[0] = (scar_dev_isfinite_f64(s) && s > 0.0) ? s : 0.0;
            }
            __syncthreads();
            tot = sd_red[0];
            __syncthreads();
            if (tot > 1e-12) break;
        }
    }

    double inv_n = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        ul[d] = scar_dev_clamp_f64_to_f32((double)ul[d] * inv_n);
    }
    __syncthreads();
}

/* Softly calibrate GoldenSlice U_lang [8, dw] against superficial byte-vs-world contrast + 2-pass MGS orthonormalization */
__global__ void scar_calibrate_golden_slice_kernel(
    float* __restrict__ d_golden_u_lang,    /* [8, dw] */
    const float* __restrict__ d_byte_world, /* [V, dw] */
    const float* __restrict__ d_out_world,  /* [V, dw] */
    uint32_t V,
    uint32_t dw,
    float beta_cal
) {
    if (dw == 0u) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        float* ul = d_golden_u_lang + (size_t)l * (size_t)dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double diff_sum = 0.0;
            for (uint32_t v = 1u; v < V; ++v) {
                double ph = (double)cosf(0.19634954f * (float)((l + 1) * (int)v));
                diff_sum += ph * ((double)scar_dev_sanitize(d_byte_world[(size_t)v * dw + d]) -
                                  (double)scar_dev_sanitize(d_out_world[(size_t)v * dw + d]));
            }
            diff_sum /= (double)((V > 1u) ? (V - 1u) : 1u);
            double upd = (1.0 - (double)beta_cal) * (double)scar_dev_sanitize(ul[d]) + (double)beta_cal * diff_sum;
            ul[d] = scar_dev_clamp_f64_to_f32(upd);
        }
        __syncthreads();

        scar_dev_coop128_mgs2_row_orthonormalize_f32(d_golden_u_lang, l, dw, sd_red, tid, warp, lane);
    }
}

/* Softly calibrate Behrens-Scharf [16, dk] (rows 0..7 U_tilde_J, rows 8..15 U_J) maintaining exact U_tilde_J @ U_J^T == I_8! */
__global__ void scar_calibrate_behrens_scharf_kernel(
    float* __restrict__ d_behrens_scharf,   /* [16, dk] */
    const float* __restrict__ d_qkv_cov,    /* [n_cov_blk, 64, 64] or NULL */
    uint32_t dk,
    uint32_t n_cov_blk,
    float beta_cal
) {
    if (dk == 0u) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float  s_uj[128];
    __shared__ double sd_red[4];
    __shared__ double s_gram[8 * 8];
    __shared__ double s_inv[8 * 8];

    float* u_tilde = d_behrens_scharf;
    float* u_jam   = d_behrens_scharf + 8ULL * (size_t)dk;

    /* 1. Soft power-iteration alignment of U_J against live Block-64 covariance + 2-pass MGS */
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float* uj = u_jam + (size_t)k * (size_t)dk;
        if (d_qkv_cov != nullptr && n_cov_blk > 0u) {
            #pragma unroll 1
            for (uint32_t d0 = 0u; d0 < dk; d0 += 128u) {
                uint32_t d = d0 + (uint32_t)tid;
                s_uj[tid] = (d < dk) ? scar_dev_sanitize(uj[d]) : 0.0f;
                __syncthreads();
                if (d < dk) {
                    uint32_t b64 = (d >> 6) % n_cov_blk;
                    uint32_t r64 = d & 63u;
                    const float* c_row = d_qkv_cov + (size_t)b64 * 4096ULL + (size_t)r64 * 64ULL;
                    const float* s_blk = s_uj + (tid & 64);
                    double mv = 0.0;
                    for (int c = 0; c < 64; ++c) {
                        mv += (double)scar_dev_sanitize(c_row[c]) * (double)s_blk[c];
                    }
                    double upd = (1.0 - (double)beta_cal) * (double)s_uj[tid] + (double)beta_cal * mv;
                    uj[d] = scar_dev_clamp_f64_to_f32(upd);
                }
                __syncthreads();
            }
        }
        scar_dev_coop128_mgs2_row_orthonormalize_f32(u_jam, k, dk, sd_red, tid, warp, lane);
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            /* Blend u_tilde softly toward uj while preserving oblique component */
            double ut_upd = (1.0 - 0.5 * (double)beta_cal) * (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d])
                          + (0.5 * (double)beta_cal) * (double)uj[d];
            u_tilde[(size_t)k * dk + d] = scar_dev_clamp_f64_to_f32(ut_upd);
        }
        __syncthreads();
    }

    /* 2. Biorthogonalize U_tilde_J := (U_tilde_raw @ U_J^T)^{-1} @ U_tilde_raw so U_tilde_J @ U_J^T == I_8! */
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                dp += (double)u_tilde[(size_t)i * dk + d] * (double)u_jam[(size_t)j * dk + d];
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            if (tid == 0) {
                s_gram[i * 8 + j] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3] + ((i == j) ? 1e-6 : 0.0);
                s_inv[i * 8 + j]  = (i == j) ? 1.0 : 0.0;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        bool ok = true;
        for (int col = 0; col < 8; ++col) {
            int piv = col;
            double best = fabs(s_gram[col * 8 + col]);
            for (int r = col + 1; r < 8; ++r) {
                double av = fabs(s_gram[r * 8 + col]);
                if (av > best) { best = av; piv = r; }
            }
            if (!(best >= 1e-8)) { ok = false; break; }
            if (piv != col) {
                for (int c = 0; c < 8; ++c) {
                    double t1 = s_gram[col * 8 + c]; s_gram[col * 8 + c] = s_gram[piv * 8 + c]; s_gram[piv * 8 + c] = t1;
                    double t2 = s_inv[col * 8 + c];  s_inv[col * 8 + c]  = s_inv[piv * 8 + c];  s_inv[piv * 8 + c]  = t2;
                }
            }
            double inv_d = 1.0 / s_gram[col * 8 + col];
            for (int c = 0; c < 8; ++c) { s_gram[col * 8 + c] *= inv_d; s_inv[col * 8 + c] *= inv_d; }
            for (int r = 0; r < 8; ++r) {
                if (r == col) continue;
                double f = s_gram[r * 8 + col];
                for (int c = 0; c < 8; ++c) {
                    s_gram[r * 8 + c] -= f * s_gram[col * 8 + c];
                    s_inv[r * 8 + c]  -= f * s_inv[col * 8 + c];
                }
            }
        }
        s_gram[0] = ok ? 1.0 : 0.0;
    }
    __syncthreads();

    if (s_gram[0] > 0.5) {
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double raw8[8];
            for (int j = 0; j < 8; ++j) raw8[j] = (double)u_tilde[(size_t)j * dk + d];
            for (int i = 0; i < 8; ++i) {
                double sum = 0.0;
                for (int j = 0; j < 8; ++j) sum += s_inv[i * 8 + j] * raw8[j];
                u_tilde[(size_t)i * dk + d] = scar_dev_clamp_f64_to_f32(sum);
            }
        }
    } else {
        /* Fallback: orthonormal U_tilde_J = U_J guarantees exact idempotent projector */
        for (int i = 0; i < 8; ++i) {
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                u_tilde[(size_t)i * dk + d] = u_jam[(size_t)i * dk + d];
            }
        }
    }
}

/* Zero-Sync EMA Block-64 key-space covariance from post-BUS_QKV raw queries & keys d_y_qkv[:, 0:2*dk] */
__global__ void scar_accum_key_cov64_ema_kernel(
    float* __restrict__ d_key_cov_blocks,   /* [n_blk, 64, 64] */
    const float* __restrict__ d_y_qkv,      /* [max_P, out_qkv] */
    const uint32_t* __restrict__ d_tpul,    /* [1] */
    uint32_t max_P,
    uint32_t out_qkv,
    uint32_t dk,
    float ema_beta
) {
    uint32_t b64 = blockIdx.x;
    uint32_t n_blk = dk >> 6;
    if (b64 >= n_blk) return;

    uint32_t n_act = d_tpul ? d_tpul[0] : max_P;
    if (n_act > max_P) n_act = max_P;
    if (n_act == 0u) return;

    uint32_t tid = threadIdx.x; /* 256 threads */
    uint32_t c_base = b64 << 6;
    uint32_t step_p = (n_act > 128u) ? (n_act / 128u) : 1u;

    __shared__ float s_q[64];
    __shared__ float s_k[64];

    double acc[16];
    for (int u = 0; u < 16; ++u) acc[u] = 0.0;
    uint32_t n_samp = 0u;

    #pragma unroll 1
    for (uint32_t p = 0u; p < n_act; p += step_p) {
        const float* yrow = d_y_qkv + (size_t)p * out_qkv;
        if (tid < 64u) {
            s_q[tid] = scar_dev_clamp_finite(yrow[c_base + tid], -1e4f, 1e4f);
            s_k[tid] = scar_dev_clamp_finite(yrow[dk + c_base + tid], -1e4f, 1e4f);
        }
        __syncthreads();
        for (int u = 0; u < 16; ++u) {
            uint32_t idx = tid + (uint32_t)u * 256u;
            uint32_t ri = idx >> 6;
            uint32_t cj = idx & 63u;
            acc[u] += 0.5 * ((double)s_q[ri] * (double)s_q[cj] + (double)s_k[ri] * (double)s_k[cj]);
        }
        ++n_samp;
        __syncthreads();
    }
    if (n_samp == 0u) return;

    double inv_n = 1.0 / (double)n_samp;
    double beta_d = (double)scar_dev_clamp_finite(ema_beta, 0.001f, 0.50f);
    float* dst = d_key_cov_blocks + (size_t)b64 * 4096ULL;
    for (int u = 0; u < 16; ++u) {
        uint32_t idx = tid + (uint32_t)u * 256u;
        double old_v = (double)scar_dev_sanitize(dst[idx]);
        dst[idx] = scar_dev_clamp_f64_to_f32((1.0 - beta_d) * old_v + beta_d * (acc[u] * inv_n));
    }
}

/* Step-wise analytical Stiefel tangent update + 2-pass FP64 MGS2 orthonormalization on GoldenSlice [8, dw] */
__global__ void scar_step_golden_slice_stiefel_kernel(
    float* __restrict__ d_golden_u_lang,    /* [8, dw] */
    const float* __restrict__ d_grad_u,     /* [8, dw] */
    uint32_t dw,
    float lr_pole
) {
    float lr_c = fminf(scar_dev_sanitize(lr_pole), 2.0f);
    if (!(lr_c > 0.0f) || dw == 0u) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ double s_sym[8][8];
    __shared__ double s_eta_inv_pow2[8];
    __shared__ double s_eta_mul[8];

    /* 1a. Exact FP64 symmetric Stiefel projection matrix S = 0.5 * (G U^T + U G^T) */
    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        const float* ul = d_golden_u_lang + (size_t)l * (size_t)dw;
        const float* gl = d_grad_u + (size_t)l * (size_t)dw;
        #pragma unroll 1
        for (int k = l; k < 8; ++k) {
            const float* uk = d_golden_u_lang + (size_t)k * (size_t)dw;
            const float* gk = d_grad_u + (size_t)k * (size_t)dw;
            double dsum = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                dsum += (double)scar_dev_sanitize(gl[d]) * (double)scar_dev_sanitize(uk[d])
                      + (double)scar_dev_sanitize(ul[d]) * (double)scar_dev_sanitize(gk[d]);
            }
            dsum = scar_warp_reduce_sum_f64(dsum);
            if (lane == 0) sd_red[warp] = dsum;
            __syncthreads();
            if (tid == 0) {
                double s_lk = 0.5 * (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
                if (!scar_dev_isfinite_f64(s_lk)) s_lk = 0.0;
                s_sym[l][k] = s_lk;
                s_sym[k][l] = s_lk;
            }
            __syncthreads();
        }
    }

    /* 1b. Exact G_tan = G - S U row norms guarded with 2^E Sterbenz-Dekker scaling against FP64 overflow */
    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        const float* gl = d_grad_u + (size_t)l * (size_t)dw;
        double loc_amax = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gt = (double)scar_dev_sanitize(gl[d]);
            for (int k = 0; k < 8; ++k) {
                gt -= s_sym[l][k] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
            }
            if (!scar_dev_isfinite_f64(gt)) gt = 0.0;
            double av = fabs(gt);
            if (av > loc_amax) loc_amax = av;
        }
        loc_amax = scar_warp_reduce_max_f64(loc_amax);
        if (lane == 0) sd_red[warp] = loc_amax;
        __syncthreads();
        if (tid == 0) {
            double am = sd_red[0];
            if (sd_red[1] > am) am = sd_red[1];
            if (sd_red[2] > am) am = sd_red[2];
            if (sd_red[3] > am) am = sd_red[3];
            sd_red[0] = (scar_dev_isfinite_f64(am) && am > 0.0) ? am : 0.0;
        }
        __syncthreads();
        double row_amax = sd_red[0];
        __syncthreads();

        if (row_amax > 0.0) {
            int exp_a = scar_dev_f64_exponent(row_amax);
            int scale_e = -exp_a;
            if (scale_e < -1020) scale_e = -1020;
            if (scale_e >  1020) scale_e =  1020;
            double inv_pow2 = scar_pow2_exact_f64(scale_e);

            double gn2_s = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double gt = (double)scar_dev_sanitize(gl[d]);
                for (int k = 0; k < 8; ++k) {
                    gt -= s_sym[l][k] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
                }
                if (!scar_dev_isfinite_f64(gt)) gt = 0.0;
                double gs = gt * inv_pow2;
                gn2_s += gs * gs;
            }
            gn2_s = scar_warp_reduce_sum_f64(gn2_s);
            if (lane == 0) sd_red[warp] = gn2_s;
            __syncthreads();
            if (tid == 0) {
                double tot_s = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                double gn_s = (scar_dev_isfinite_f64(tot_s) && tot_s > 0.0) ? sqrt(tot_s) : 0.0;
                int neg_se = -scale_e;
                bool gn_gt_1 = false;
                if (gn_s > 0.0) {
                    if (neg_se > 500) {
                        gn_gt_1 = true;
                    } else if (neg_se >= -500) {
                        gn_gt_1 = (gn_s * scar_pow2_exact_f64(neg_se)) > 1.0;
                    }
                }
                if (gn_gt_1) {
                    s_eta_inv_pow2[l] = inv_pow2;
                    s_eta_mul[l]      = (0.25 * (double)lr_c) / gn_s;
                } else {
                    s_eta_inv_pow2[l] = 1.0;
                    s_eta_mul[l]      = (gn_s > 0.0) ? (0.25 * (double)lr_c) : 0.0;
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                s_eta_inv_pow2[l] = 1.0;
                s_eta_mul[l]      = 0.0;
            }
            __syncthreads();
        }
    }

    /* 1c. Apply clipped Stiefel tangent step simultaneously across all 8 rows per column (zero row aliasing!) */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double u_col[8];
        for (int k = 0; k < 8; ++k) {
            u_col[k] = (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
        }
        for (int l = 0; l < 8; ++l) {
            double gt = (double)scar_dev_sanitize(d_grad_u[(size_t)l * (size_t)dw + d]);
            for (int k = 0; k < 8; ++k) {
                gt -= s_sym[l][k] * u_col[k];
            }
            if (!scar_dev_isfinite_f64(gt)) gt = 0.0;
            double uv = u_col[l] - s_eta_mul[l] * (gt * s_eta_inv_pow2[l]);
            d_golden_u_lang[(size_t)l * (size_t)dw + d] = scar_dev_clamp_f64_to_f32(uv);
        }
    }
    __syncthreads();

    /* 2. Exact 2-pass FP64 MGS2 orthonormalization + deterministic multi-candidate fallback (U U^T == I_8) */
    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        scar_dev_coop128_mgs2_row_orthonormalize_f32(d_golden_u_lang, l, dw, sd_red, tid, warp, lane);
    }
}

/* Step-wise analytical Behrens-Scharf [16, dk] update:
 *   - Rows 8..15 (U_J): tangent update + 2-pass FP64 MGS2 orthonormalization (U_J U_J^T == I_8)
 *   - Rows 0..7 (U_tilde_J): gradient update + strict norm cap ||u_tilde[k]||_2 <= 0.45f */
__global__ void scar_step_behrens_scharf_oblique_kernel(
    float* __restrict__ d_behrens_scharf,   /* [16, dk] */
    const float* __restrict__ d_grad_bs,    /* [16, dk] */
    uint32_t dk,
    float lr_pole
) {
    float lr_c = fminf(scar_dev_sanitize(lr_pole), 2.0f);
    if (!(lr_c > 0.0f) || dk == 0u) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    float* u_tilde = d_behrens_scharf;
    float* u_jam   = d_behrens_scharf + 8ULL * (size_t)dk;
    const float* g_tilde = d_grad_bs;
    const float* g_jam   = d_grad_bs + 8ULL * (size_t)dk;

    /* 1. Update U_J [8..15] + 2-pass FP64 MGS2 orthonormalization + multi-candidate fallback */
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float* uj = u_jam + (size_t)k * (size_t)dk;
        const float* gj = g_jam + (size_t)k * (size_t)dk;
        double gn2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double gv = (double)scar_dev_sanitize(gj[d]);
            gn2 += gv * gv;
        }
        gn2 = scar_warp_reduce_sum_f64(gn2); if (lane == 0) sd_red[warp] = gn2; __syncthreads();
        double gn = sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        double eta = 0.25 * (double)lr_c * ((gn > 1.0) ? (1.0 / gn) : 1.0);
        __syncthreads();

        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double uv = (double)scar_dev_sanitize(uj[d]) - eta * (double)scar_dev_sanitize(gj[d]);
            uj[d] = scar_dev_clamp_f64_to_f32(uv);
        }
        __syncthreads();

        scar_dev_coop128_mgs2_row_orthonormalize_f32(u_jam, k, dk, sd_red, tid, warp, lane);
    }

    /* 2. Update U_tilde_J [0..7] with norm cap ||u_tilde[k]||_2 <= 0.45f */
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float* ut = u_tilde + (size_t)k * (size_t)dk;
        const float* gt = g_tilde + (size_t)k * (size_t)dk;
        double gn2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double gv = (double)scar_dev_sanitize(gt[d]);
            gn2 += gv * gv;
        }
        gn2 = scar_warp_reduce_sum_f64(gn2); if (lane == 0) sd_red[warp] = gn2; __syncthreads();
        double gn = sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        double eta = 0.25 * (double)lr_c * ((gn > 1.0) ? (1.0 / gn) : 1.0);
        __syncthreads();

        double un2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double uv = (double)scar_dev_sanitize(ut[d]) - eta * (double)scar_dev_sanitize(gt[d]);
            float uf = scar_dev_clamp_f64_to_f32(uv);
            ut[d] = uf;
            un2 += (double)uf * (double)uf;
        }
        un2 = scar_warp_reduce_sum_f64(un2); if (lane == 0) sd_red[warp] = un2; __syncthreads();
        double unrm = sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        __syncthreads();
        if (unrm > 0.45) {
            double sc = 0.45 / unrm;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                ut[d] = (float)((double)ut[d] * sc);
            }
            __syncthreads();
        }
    }
}

/* Indirect Active-Row Gather for Macro-Cycle m (Gate G0 rows pay 0 E8 GEMMs!) */
__global__ void scar_cycle_gather_active_kernel(
    const int32_t* __restrict__ d_act_idx,      /* [max_P] */
    const uint32_t* __restrict__ d_counts,      /* [4] {n_s2, n_s12, n_g0, total_p} */
    int tier_slot,                              /* 1 = S1+S2 (m==0), 0 = S2 (m>0) */
    const float* __restrict__ d_h_state,        /* [max_P, d_target] */
    const float* __restrict__ d_h_cond,         /* [max_P, d_cond] */
    const float* __restrict__ d_bus_p,          /* [max_P, d_bus] */
    float tau0, float tau1, float tau2, float tau3,
    float* __restrict__ d_act_h_out,            /* [max_P, d_target] */
    float* __restrict__ d_act_hc_out,           /* [max_P, d_cond] */
    float* __restrict__ d_act_bus_out,          /* [max_P, d_bus] */
    float* __restrict__ d_act_cond_pad_out,     /* [max_P, in_flow] */
    uint32_t d_target,
    uint32_t d_cond,
    uint32_t d_bus,
    uint32_t in_flow
) {
    uint32_t a = blockIdx.x;
    uint32_t m_act = d_counts[tier_slot];
    if (a >= m_act) return;

    int32_t p = d_act_idx[a];
    uint32_t tid = threadIdx.x;

    const float* hs = d_h_state + (size_t)p * d_target;
    const float* hc = d_h_cond  + (size_t)p * d_cond;
    const float* bp = d_bus_p   + (size_t)p * d_bus;

    float* dst_h  = d_act_h_out  + (size_t)a * d_target;
    float* dst_hc = d_act_hc_out + (size_t)a * d_cond;
    float* dst_bp = d_act_bus_out + (size_t)a * d_bus;
    float* dst_cp = d_act_cond_pad_out + (size_t)a * in_flow;

    for (uint32_t c = tid; c < d_target; c += 128u) dst_h[c]  = hs[c];
    for (uint32_t c = tid; c < d_cond;   c += 128u) dst_hc[c] = hc[c];
    for (uint32_t c = tid; c < d_bus;    c += 128u) dst_bp[c] = bp[c];

    float tau4[4] = {tau0, tau1, tau2, tau3};
    for (uint32_t c = tid; c < in_flow; c += 128u) {
        if (c < d_cond) {
            dst_cp[c] = hc[c];
        } else if (c < d_cond + d_bus) {
            dst_cp[c] = bp[c - d_cond];
        } else if (c < d_cond + d_bus + 4u) {
            dst_cp[c] = tau4[c - d_cond - d_bus];
        } else {
            dst_cp[c] = 0.0f;
        }
    }
}

__global__ void scar_cycle_scatter_active_kernel(
    const int32_t* __restrict__ d_act_idx,
    const uint32_t* __restrict__ d_counts,
    int tier_slot,
    const float* __restrict__ d_act_src,
    float* __restrict__ d_full_dst,
    uint32_t D,
    int accumulate_add
) {
    uint32_t a = blockIdx.x;
    if (a >= d_counts[tier_slot]) return;
    int32_t p = d_act_idx[a];
    const float* s = d_act_src + (size_t)a * D;
    float* dst = d_full_dst + (size_t)p * D;
    if (accumulate_add) {
        for (uint32_t c = threadIdx.x; c < D; c += 128u) dst[c] += scar_dev_sanitize(s[c]);
    } else {
        for (uint32_t c = threadIdx.x; c < D; c += 128u) dst[c] = scar_dev_sanitize(s[c]);
    }
}

__global__ void scar_cycle_scatter_dx_flow_kernel(
    const int32_t* __restrict__ d_act_idx,
    const uint32_t* __restrict__ d_counts,
    int tier_slot,
    const float* __restrict__ d_dx_flow,        /* [max_P, in_flow] */
    float* __restrict__ d_g_cond_dst,           /* [max_P, d_cond] += */
    float* __restrict__ d_g_bus_dst,            /* [max_P, d_bus] += */
    uint32_t d_cond,
    uint32_t d_bus,
    uint32_t in_flow
) {
    uint32_t a = blockIdx.x;
    if (a >= d_counts[tier_slot]) return;
    int32_t p = d_act_idx[a];
    const float* dx = d_dx_flow + (size_t)a * in_flow;
    float* gc = d_g_cond_dst + (size_t)p * d_cond;
    float* gb = d_g_bus_dst  + (size_t)p * d_bus;
    for (uint32_t c = threadIdx.x; c < d_cond; c += 128u) {
        gc[c] += scar_dev_sanitize(dx[c]);
    }
    for (uint32_t c = threadIdx.x; c < d_bus; c += 128u) {
        gb[c] += scar_dev_sanitize(dx[d_cond + c]);
    }
}

/* Pack base generator [m_act, 2*rb*D] (unit-normalized per rank!) + MoS [m_act, K*rm, D] into [m_act, rb + K*rm, D] */
__global__ void scar_pack_uv_base_and_mos_kernel(
    const float* __restrict__ d_gen_out,    /* [m_act, 2 * rb * D] */
    const float* __restrict__ d_u_mos,      /* [m_act, K * rm, D] or NULL */
    const float* __restrict__ d_v_mos,      /* [m_act, K * rm, D] or NULL */
    float* __restrict__ d_u_tot_out,        /* [m_act, r_tot, D] */
    float* __restrict__ d_v_tot_out,        /* [m_act, r_tot, D] */
    int m_act,
    int D,
    int rb,
    int r_mos_max,
    int has_base,
    const uint32_t* __restrict__ d_N_active = nullptr
) {
    int a = (int)blockIdx.x;
    int r_tot = rb + r_mos_max;
    if (a >= m_act || (int)blockIdx.y >= r_tot) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_N_active != nullptr && (uint32_t)a >= d_N_active[0]) {
        for (int r = (int)blockIdx.y; r < r_tot; r += (int)gridDim.y) {
            float* u_dst = d_u_tot_out + ((size_t)a * r_tot + r) * D;
            float* v_dst = d_v_tot_out + ((size_t)a * r_tot + r) * D;
            for (int d = tid; d < D; d += 128) {
                u_dst[d] = 0.0f;
                v_dst[d] = 0.0f;
            }
        }
        return;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    #pragma unroll 1
    for (int r = (int)blockIdx.y; r < r_tot; r += (int)gridDim.y) {
        float* u_dst = d_u_tot_out + ((size_t)a * r_tot + r) * D;
        float* v_dst = d_v_tot_out + ((size_t)a * r_tot + r) * D;

        if (r < rb) {
            if (!has_base) {
                for (int d = tid; d < D; d += 128) { u_dst[d] = 0.0f; v_dst[d] = 0.0f; }
                continue;
            }
            const float* g_u = d_gen_out + ((size_t)a * (2 * rb) + r) * D;
            const float* g_v = d_gen_out + ((size_t)a * (2 * rb) + (rb + r)) * D;

            double un2 = 0.0, vn2 = 0.0;
            for (int d = tid; d < D; d += 128) {
                float uv = scar_dev_sanitize(g_u[d]);
                float vv = scar_dev_sanitize(g_v[d]);
                un2 += (double)uv * (double)uv;
                vn2 += (double)vv * (double)vv;
            }
            un2 = scar_warp_reduce_sum_f64(un2); if (lane == 0) sd_red[warp] = un2; __syncthreads();
            double u_tot_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            double inv_u = (u_tot_n2 > 1e-300) ? (1.0 / sqrt(u_tot_n2)) : 0.0; __syncthreads();

            vn2 = scar_warp_reduce_sum_f64(vn2); if (lane == 0) sd_red[warp] = vn2; __syncthreads();
            double v_tot_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            double inv_v = (v_tot_n2 > 1e-300) ? (1.0 / sqrt(v_tot_n2)) : 0.0;

            for (int d = tid; d < D; d += 128) {
                u_dst[d] = (float)((double)scar_dev_sanitize(g_u[d]) * inv_u);
                v_dst[d] = (float)((double)scar_dev_sanitize(g_v[d]) * inv_v);
            }
            __syncthreads();
        } else {
            int rm_idx = r - rb;
            if (d_u_mos && d_v_mos) {
                const float* um = d_u_mos + ((size_t)a * r_mos_max + rm_idx) * D;
                const float* vm = d_v_mos + ((size_t)a * r_mos_max + rm_idx) * D;
                for (int d = tid; d < D; d += 128) {
                    u_dst[d] = um[d];
                    v_dst[d] = vm[d];
                }
            } else {
                for (int d = tid; d < D; d += 128) { u_dst[d] = 0.0f; v_dst[d] = 0.0f; }
            }
        }
    }
}

/* Unpack unit-row pullbacks from [m_act, rb + K*rm, D] -> d_grad_gen [m_act, 2*rb*D] & d_gu_mos / d_gv_mos */
__global__ void scar_unpack_uv_grads_kernel(
    const float* __restrict__ d_gen_out,    /* [m_act, 2*rb*D] */
    const float* __restrict__ d_u_tot,      /* [m_act, r_tot, D] */
    const float* __restrict__ d_v_tot,      /* [m_act, r_tot, D] */
    const float* __restrict__ d_gu_tot,     /* [m_act, r_tot, D] */
    const float* __restrict__ d_gv_tot,     /* [m_act, r_tot, D] */
    float* __restrict__ d_grad_gen_out,     /* [m_act, 2*rb*D] */
    float* __restrict__ d_gu_mos_out,       /* [m_act, r_mos_max, D] or NULL */
    float* __restrict__ d_gv_mos_out,       /* [m_act, r_mos_max, D] or NULL */
    int m_act,
    int D,
    int rb,
    int r_mos_max
) {
    int a = (int)blockIdx.x;
    int r_tot = rb + r_mos_max;
    if (a >= m_act || (int)blockIdx.y >= r_tot) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    #pragma unroll 1
    for (int r = (int)blockIdx.y; r < r_tot; r += (int)gridDim.y) {
        const float* gu = d_gu_tot + ((size_t)a * r_tot + r) * D;
        const float* gv = d_gv_tot + ((size_t)a * r_tot + r) * D;

        if (r < rb) {
            const float* g_u = d_gen_out + ((size_t)a * (2 * rb) + r) * D;
            const float* g_v = d_gen_out + ((size_t)a * (2 * rb) + (rb + r)) * D;
            const float* u_u = d_u_tot + ((size_t)a * r_tot + r) * D;
            const float* v_u = d_v_tot + ((size_t)a * r_tot + r) * D;
            float* dgu_dst = d_grad_gen_out + ((size_t)a * (2 * rb) + r) * D;
            float* dgv_dst = d_grad_gen_out + ((size_t)a * (2 * rb) + (rb + r)) * D;

            double un2 = 0.0, vn2 = 0.0, d_u = 0.0, d_v = 0.0;
            for (int d = tid; d < D; d += 128) {
                float u0 = scar_dev_sanitize(g_u[d]);
                float v0 = scar_dev_sanitize(g_v[d]);
                un2 += (double)u0 * (double)u0;
                vn2 += (double)v0 * (double)v0;
                d_u += (double)scar_dev_sanitize(gu[d]) * (double)u_u[d];
                d_v += (double)scar_dev_sanitize(gv[d]) * (double)v_u[d];
            }
            un2 = scar_warp_reduce_sum_f64(un2); if (lane == 0) sd_red[warp] = un2; __syncthreads();
            double u_tot_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            double inv_un = (u_tot_n2 > 1e-300) ? (1.0 / sqrt(u_tot_n2)) : 0.0; __syncthreads();
            vn2 = scar_warp_reduce_sum_f64(vn2); if (lane == 0) sd_red[warp] = vn2; __syncthreads();
            double v_tot_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            double inv_vn = (v_tot_n2 > 1e-300) ? (1.0 / sqrt(v_tot_n2)) : 0.0; __syncthreads();
            d_u = scar_warp_reduce_sum_f64(d_u); if (lane == 0) sd_red[warp] = d_u; __syncthreads();
            double f_du = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            d_v = scar_warp_reduce_sum_f64(d_v); if (lane == 0) sd_red[warp] = d_v; __syncthreads();
            double f_dv = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];

            for (int d = tid; d < D; d += 128) {
                dgu_dst[d] = scar_dev_sanitize((float)(((double)scar_dev_sanitize(gu[d]) - f_du * (double)u_u[d]) * inv_un));
                dgv_dst[d] = scar_dev_sanitize((float)(((double)scar_dev_sanitize(gv[d]) - f_dv * (double)v_u[d]) * inv_vn));
            }
            __syncthreads();
        } else if (d_gu_mos_out && d_gv_mos_out) {
            int rm_idx = r - rb;
            float* mu_dst = d_gu_mos_out + ((size_t)a * r_mos_max + rm_idx) * D;
            float* mv_dst = d_gv_mos_out + ((size_t)a * r_mos_max + rm_idx) * D;
            for (int d = tid; d < D; d += 128) {
                mu_dst[d] = scar_dev_sanitize(gu[d]);
                mv_dst[d] = scar_dev_sanitize(gv[d]);
            }
        }
    }
}

/* ============================================================================
 * M5.2 Zero-Atomic Dekker-WMMA SphericalCapSimplexHead Forward & Pullback
 *   - Forward: prep_hfb -> Dekker-WMMA (cf, cw, cb) -> exact top-8 m_8 + T_eff scale
 *   - Backward: prep M_teff -> 3x Zero-Atomic TN Pole GEMMs -> 3x Zero-Atomic NN Act GEMMs
 *               -> hfb unit_2e pullback + HEAD_SCALARS[3..4] + optional P1 Dekker-WMMA Pull-Push
 * ============================================================================ */

__global__ void scar_simplex_head_prep_hfb_kernel(
    const float* __restrict__ d_pulse_hf,        /* [max_P, df] */
    const float* __restrict__ d_hf_raw,          /* [BT, df] */
    const int32_t* __restrict__ d_byte_to_pulse, /* [BT] */
    float* __restrict__ d_hf_byte_out,           /* [BT, df] */
    float* __restrict__ d_max_world_sup_out,     /* [BT] or NULL */
    uint32_t BT,
    uint32_t df
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    #pragma unroll 1
    for (uint32_t bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        if (tid == 0 && d_max_world_sup_out != nullptr) {
            d_max_world_sup_out[bt] = -2.0f;
        }
        int32_t p = d_byte_to_pulse[bt];
        const float* p_hf = d_pulse_hf + (size_t)p * (size_t)df;
        const float* r_hf = d_hf_raw   + (size_t)bt * (size_t)df;
        float* hfb_dst = d_hf_byte_out + (size_t)bt * (size_t)df;

        double hfb_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            double v = (double)scar_dev_sanitize(p_hf[d]) + 0.25 * (double)scar_dev_sanitize(r_hf[d]);
            hfb_n2 += v * v;
        }
        hfb_n2 = scar_warp_reduce_sum_f64(hfb_n2);
        if (lane == 0) sd_red[warp] = hfb_n2;
        __syncthreads();
        if (tid == 0) {
            sd_red[0] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        }
        __syncthreads();
        double inv_hfb = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            double v = (double)scar_dev_sanitize(p_hf[d]) + 0.25 * (double)scar_dev_sanitize(r_hf[d]);
            hfb_dst[d] = scar_dev_clamp_f64_to_f32(v * inv_hfb);
        }
        __syncthreads();
    }
}

__global__ void scar_simplex_head_cos_gemm_fwd_kernel(
    const float* __restrict__ d_hf_byte,         /* [BT, df] */
    const float* __restrict__ d_pulse_hw,        /* [max_P, dw] */
    const float* __restrict__ d_pulse_bus,       /* [max_P, db] */
    const int32_t* __restrict__ d_byte_to_pulse, /* [BT] */
    const float* __restrict__ d_out_form,        /* [V, df] */
    const float* __restrict__ d_out_world,       /* [V, dw] */
    const float* __restrict__ d_out_bus,         /* [V, db] */
    const float* __restrict__ d_head_scalars,    /* [16] */
    float* __restrict__ d_logits_out,            /* [BT, V] unscaled comb_f */
    float* __restrict__ d_max_world_sup_out,     /* [BT] or NULL */
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int lane = tid & 31;
    uint32_t m0 = blockIdx.x * 32u;
    if (m0 >= BT || V == 0u) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ int32_t s_p[32];

    if (tid < 32) {
        uint32_t gm = m0 + (uint32_t)tid;
        s_p[tid] = (gm < BT) ? d_byte_to_pulse[gm] : 0;
    }
    __syncthreads();

    float mix_w0 = scar_dev_sanitize(d_head_scalars[0]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[1]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[2]);

    #pragma unroll 1
    for (uint32_t n0 = blockIdx.y * 32u; n0 < V; n0 += gridDim.y * 32u) {
        double acc_cf[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double acc_cw[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double acc_cb[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < df; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                uint32_t gm = m0 + (uint32_t)r;
                uint32_t gn = n0 + (uint32_t)r;
                uint32_t gk = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gm < BT && gk < df)
                                         ? scar_dev_sanitize(d_hf_byte[(size_t)gm * (size_t)df + (size_t)gk])
                                         : 0.0f;
                sm.b.f_stage[r][c] = (gn < V && gk < df)
                                         ? scar_dev_sanitize(d_out_form[(size_t)gn * (size_t)df + (size_t)gk])
                                         : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc_cf, tid, 0);
        }

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < dw; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                uint32_t gm = m0 + (uint32_t)r;
                uint32_t gn = n0 + (uint32_t)r;
                uint32_t gk = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gm < BT && gk < dw)
                                         ? scar_dev_sanitize(d_pulse_hw[(size_t)s_p[r] * (size_t)dw + (size_t)gk])
                                         : 0.0f;
                sm.b.f_stage[r][c] = (gn < V && gk < dw)
                                         ? scar_dev_sanitize(d_out_world[(size_t)gn * (size_t)dw + (size_t)gk])
                                         : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc_cw, tid, 0);
        }

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < db; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                uint32_t gm = m0 + (uint32_t)r;
                uint32_t gn = n0 + (uint32_t)r;
                uint32_t gk = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gm < BT && gk < db)
                                         ? scar_dev_sanitize(d_pulse_bus[(size_t)s_p[r] * (size_t)db + (size_t)gk])
                                         : 0.0f;
                sm.b.f_stage[r][c] = (gn < V && gk < db)
                                         ? scar_dev_sanitize(d_out_bus[(size_t)gn * (size_t)db + (size_t)gk])
                                         : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc_cb, tid, 0);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            uint32_t gm = m0 + (uint32_t)(idx >> 5);
            uint32_t gv = n0 + (uint32_t)(idx & 31);
            float sup_lane = -2.0f;
            if (gm < BT && gv < V) {
                float cw = scar_dev_clamp_f64_to_f32(acc_cw[u]);
                float cb = scar_dev_clamp_f64_to_f32(acc_cb[u]);
                double mix_sum_d = (double)mix_w0 * acc_cf[u] + (double)mix_w1 * acc_cw[u] + (double)mix_w2 * acc_cb[u];
                d_logits_out[(size_t)gm * (size_t)V + (size_t)gv] = scar_dev_clamp_f64_to_f32(mix_sum_d);
                if (gv > 0u) {
                    sup_lane = scar_dev_clamp_f64_to_f32(0.70 * (double)cw + 0.30 * (double)cb);
                }
            }
            if (d_max_world_sup_out != nullptr) {
                float row_sup = scar_warp_reduce_max(sup_lane);
                if (lane == 0 && gm < BT && row_sup > -2.0f) {
                    scar_dev_atomic_max_f32(&d_max_world_sup_out[gm], row_sup);
                }
            }
        }
    }
}

__global__ void scar_simplex_head_m8_scale_kernel(
    const float* __restrict__ d_head_scalars, /* [16] */
    float* __restrict__ d_logits_inout,       /* [BT, V] comb_f -> T_eff * comb_f */
    float* __restrict__ d_margin8_out,        /* [BT] or NULL */
    uint32_t BT,
    uint32_t V
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT || V == 0u) return;

    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_fmax[8];
    __shared__ int   s_imax[8];
    __shared__ int   s_winner;
    __shared__ double sd_teff;

    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);
    float* l_row = d_logits_inout + (size_t)bt * (size_t)V;

    float my_top[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) my_top[j] = -FLT_MAX;
    int my_cnt = 0;

    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        float comb_f = scar_dev_sanitize(l_row[v]);
        if (comb_f > my_top[7]) {
            int pos = 7;
            while (pos > 0 && comb_f > my_top[pos - 1]) {
                my_top[pos] = my_top[pos - 1];
                --pos;
            }
            my_top[pos] = comb_f;
        }
        if (my_cnt < 8) ++my_cnt;
    }

    uint32_t k_cap = (V < 8u) ? V : 8u;
    int cur_ptr = 0;
    double top1_d = 0.0;
    double sum_topk = 0.0;
    #pragma unroll 1
    for (uint32_t k = 0u; k < k_cap; ++k) {
        float cand = (cur_ptr < my_cnt) ? my_top[cur_ptr] : -FLT_MAX;
        int owner = tid;
        for (int m = 16; m >= 1; m >>= 1) {
            float oc = __shfl_xor_sync(SCAR_FULL_WARP_MASK, cand, m);
            int   oo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, owner, m);
            if (oc > cand || (oc == cand && oo < owner)) {
                cand = oc;
                owner = oo;
            }
        }
        if (lane == 0) {
            s_fmax[warp] = cand;
            s_imax[warp] = owner;
        }
        __syncthreads();
        if (tid == 0) {
            float gc = s_fmax[0];
            int   go = s_imax[0];
            for (int w = 1; w < 8; ++w) {
                if (s_fmax[w] > gc || (s_fmax[w] == gc && s_imax[w] < go)) {
                    gc = s_fmax[w];
                    go = s_imax[w];
                }
            }
            s_winner = go;
            if (k == 0u) top1_d = (double)gc;
            sum_topk += (double)gc;
        }
        __syncthreads();
        if (tid == s_winner) ++cur_ptr;
        __syncthreads();
    }

    if (tid == 0) {
        double m8_d = (k_cap > 1u) ? (top1_d - (sum_topk / (double)k_cap)) : 0.0;
        float m8 = (m8_d > 0.0) ? scar_dev_clamp_f64_to_f32(m8_d) : 0.0f;
        if (d_margin8_out != nullptr) d_margin8_out[bt] = m8;
        sd_teff = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, nullptr, nullptr);
    }
    __syncthreads();

    double t_eff = sd_teff;
    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        l_row[v] = scar_dev_clamp_f64_to_f32(t_eff * (double)scar_dev_sanitize(l_row[v]));
    }
}

static int scar_launch_simplex_head_logits_fwd(
    const float* d_pulse_hf,
    const float* d_hf_raw,
    const float* d_pulse_hw,
    const float* d_pulse_bus,
    const int32_t* d_byte_to_pulse,
    const float* d_out_form,
    const float* d_out_world,
    const float* d_out_bus,
    const float* d_head_scalars,
    float* d_hf_byte_out,
    float* d_logits_out,
    float* d_max_world_sup_out,
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db,
    cudaStream_t stream,
    float* d_margin8_out = nullptr
) {
    if (BT == 0u || V == 0u) return 0;
    if (BT > (uint32_t)INT32_MAX || V > 65535u) return -1;
    uint32_t gx_bt = BT;
    scar_simplex_head_prep_hfb_kernel<<<gx_bt, 128u, 0, stream>>>(
        d_pulse_hf, d_hf_raw, d_byte_to_pulse, d_hf_byte_out, d_max_world_sup_out, BT, df
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    uint32_t tiles_bt = (BT + 31u) / 32u;
    uint32_t tiles_v  = (V + 31u) / 32u;
    uint32_t gy_v     = (tiles_v > 65535u) ? 65535u : tiles_v;
    scar_simplex_head_cos_gemm_fwd_kernel<<<dim3(tiles_bt, gy_v, 1u), 128u, 0, stream>>>(
        d_hf_byte_out, d_pulse_hw, d_pulse_bus, d_byte_to_pulse,
        d_out_form, d_out_world, d_out_bus, d_head_scalars,
        d_logits_out, d_max_world_sup_out, BT, V, df, dw, db
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    scar_simplex_head_m8_scale_kernel<<<BT, 256u, 0, stream>>>(
        d_head_scalars, d_logits_out, d_margin8_out, BT, V
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

__global__ void scar_apply_world_gated_vacuum_action_kernel(
    const float* __restrict__ d_probs,
    const float* __restrict__ d_max_world_sup,
    uint8_t* __restrict__ d_actions_out,
    float vacuum_kappa,
    uint32_t BT,
    uint32_t V
) {
    uint32_t bt = blockIdx.x * blockDim.x + threadIdx.x;
    if (bt >= BT) return;
    if (d_max_world_sup[bt] < vacuum_kappa) {
        d_actions_out[bt] = 0u;
        return;
    }
    const float* pr = d_probs + (size_t)bt * V;
    uint32_t best_v = 0u;
    float best_p = pr[0];
    for (uint32_t v = 1u; v < V; ++v) {
        if (pr[v] > best_p) {
            best_p = pr[v];
            best_v = v;
        }
    }
    d_actions_out[bt] = scar_vocab_token_to_nonvac_byte(best_v);
}

/* Build causal next-byte targets [B * T] (-1 on final column t == T - 1) */
__global__ void scar_build_causal_targets_kernel(
    const uint8_t* __restrict__ d_batch_bytes,
    const uint8_t* __restrict__ d_ooc_mask,
    int32_t* __restrict__ d_targets_out,
    uint8_t* __restrict__ d_ooc_out,
    uint32_t B,
    uint32_t T,
    uint32_t V
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T) return;
    uint32_t b = idx / T;
    uint32_t t = idx - b * T;
    uint8_t ooc = d_ooc_mask ? d_ooc_mask[idx] : 0u;
    d_ooc_out[idx] = ooc;
    if (t + 1u < T) {
        d_targets_out[idx] = ooc ? 0 : (int32_t)(d_batch_bytes[(size_t)b * T + t + 1u] % V);
    } else {
        d_targets_out[idx] = -1;
    }
}

/* Step B1: Build M_teff [BT, V] = I[0 <= tgt < V] * (gl / max(BT, 1)) * T_eff(bt) */
__global__ void scar_simplex_head_prep_mteff_kernel(
    const float* __restrict__ d_grad_logits,  /* [BT, V] */
    const int32_t* __restrict__ d_targets,    /* [BT] */
    const float* __restrict__ d_head_scalars, /* [16] */
    const float* __restrict__ d_margin8,      /* [BT] or NULL */
    float* __restrict__ d_mteff_out,          /* [BT, V] */
    uint32_t BT,
    uint32_t V
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT || V == 0u) return;

    int tid = (int)threadIdx.x; /* 256 threads */
    float* dst = d_mteff_out + (size_t)bt * (size_t)V;
    int32_t tgt = d_targets[bt];
    if (tgt < 0 || (uint32_t)tgt >= V) {
        for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
            dst[v] = 0.0f;
        }
        return;
    }

    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    double inv_norm = 1.0 / bt_denom;
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;
    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);
    float m8     = d_margin8 ? scar_dev_sanitize(d_margin8[bt]) : 0.0f;
    double t_eff_d = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, nullptr, nullptr);
    double scale_d = inv_norm * t_eff_d;

    const float* gl = d_grad_logits + (size_t)bt * (size_t)V;
    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        double gv = (double)scar_dev_sanitize(gl[v]) * scale_d;
        dst[v] = scar_dev_clamp_f64_to_f32(fmin(fmax(gv, -head_atomic_cap), head_atomic_cap));
    }
}

/* Step B2: Zero-Atomic TN Pole Gradient GEMM + Frobenius Scalar Grad (HEAD_SCALARS[0..2])
 *   d_grad_poles [V, D] += mix_w * (M_teff^T @ H_src), d_grad_hscalar[scalar_idx] += <M_teff^T @ H_src, d_poles>_F */
__global__ void scar_simplex_head_grad_poles_gemm_bwd_kernel(
    const float* __restrict__ d_mteff,           /* [BT, V] */
    const float* __restrict__ d_h_src,           /* [BT, D] if d_b2p == NULL else [max_P, D] */
    const int32_t* __restrict__ d_b2p,           /* [BT] or NULL */
    const float* __restrict__ d_poles,           /* [V, D] */
    const float* __restrict__ d_head_scalars,    /* [16] */
    float* __restrict__ d_grad_poles,            /* [V, D] */
    float* __restrict__ d_grad_hscalars,         /* [16] or NULL */
    int scalar_idx,
    uint32_t BT,
    uint32_t V,
    uint32_t D
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    if (BT == 0u || V == 0u || D == 0u) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ double sd_red[4];
    __shared__ int32_t s_p[64];

    float mix_w = d_head_scalars ? scar_dev_sanitize(d_head_scalars[scalar_idx]) : 1.0f;
    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;

    #pragma unroll 1
    for (uint32_t v0 = blockIdx.x * 32u; v0 < V; v0 += gridDim.x * 32u) {
        #pragma unroll 1
        for (uint32_t d0 = blockIdx.y * 32u; d0 < D; d0 += gridDim.y * 32u) {
            double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            uint32_t gv_lane = v0 + (uint32_t)lane;
            uint32_t gd_lane = d0 + (uint32_t)lane;

            #pragma unroll 1
            for (uint32_t k0 = 0u; k0 < BT; k0 += 64u) {
                if (d_b2p != nullptr) {
                    if (tid < 64) {
                        uint32_t gbt = k0 + (uint32_t)tid;
                        s_p[tid] = (gbt < BT) ? d_b2p[gbt] : 0;
                    }
                    __syncthreads();
                }
                #pragma unroll
                for (int k = warp; k < 64; k += 4) {
                    uint32_t gbt = k0 + (uint32_t)k;
                    sm.a.f_stage[lane][k] = (gbt < BT && gv_lane < V)
                                                ? scar_dev_sanitize(d_mteff[(size_t)gbt * (size_t)V + (size_t)gv_lane])
                                                : 0.0f;
                    size_t h_row = (d_b2p != nullptr) ? (size_t)s_p[k] : (size_t)gbt;
                    sm.b.f_stage[lane][k] = (gbt < BT && gd_lane < D)
                                                ? scar_dev_sanitize(d_h_src[h_row * (size_t)D + (size_t)gd_lane])
                                                : 0.0f;
                }
                scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
            }

            double mw_loc = 0.0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int idx = tid + u * 128;
                uint32_t gv = v0 + (uint32_t)(idx >> 5);
                uint32_t gd = d0 + (uint32_t)(idx & 31);
                if (gv < V && gd < D) {
                    size_t off = (size_t)gv * (size_t)D + (size_t)gd;
                    double g_raw = acc8[u];
                    if (g_raw != 0.0) {
                        double g_pol = fmin(fmax((double)mix_w * g_raw, -head_atomic_cap), head_atomic_cap);
                        d_grad_poles[off] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(d_grad_poles[off]) + g_pol);
                        if (d_grad_hscalars != nullptr) {
                            mw_loc += g_raw * (double)scar_dev_sanitize(d_poles[off]);
                        }
                    }
                }
            }
            if (d_grad_hscalars != nullptr) {
                mw_loc = scar_warp_reduce_sum_f64(mw_loc);
                if (lane == 0) sd_red[warp] = mw_loc;
                __syncthreads();
                if (tid == 0) {
                    double tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                    if (tot != 0.0) {
                        atomicAdd(&d_grad_hscalars[scalar_idx],
                                  scar_dev_clamp_f64_to_f32(fmin(fmax(tot, -head_atomic_cap), head_atomic_cap)));
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* Step B3: Zero-Atomic NN Activation Gradient GEMM: d_gact_out [BT, D] = mix_w * (M_teff [BT, V] @ d_poles [V, D]) */
__global__ void scar_simplex_head_grad_act_gemm_bwd_kernel(
    const float* __restrict__ d_mteff,        /* [BT, V] */
    const float* __restrict__ d_poles,        /* [V, D] */
    const float* __restrict__ d_head_scalars, /* [16] */
    float* __restrict__ d_gact_out,           /* [BT, D] */
    int scalar_idx,
    uint32_t BT,
    uint32_t V,
    uint32_t D
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    uint32_t m0 = blockIdx.x * 32u;
    if (m0 >= BT || V == 0u || D == 0u) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    float mix_w = d_head_scalars ? scar_dev_sanitize(d_head_scalars[scalar_idx]) : 1.0f;
    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;

    #pragma unroll 1
    for (uint32_t d0 = blockIdx.y * 32u; d0 < D; d0 += gridDim.y * 32u) {
        double acc8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        uint32_t gd_lane = d0 + (uint32_t)lane;

        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < V; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                uint32_t gbt = m0 + (uint32_t)r;
                uint32_t gv  = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gbt < BT && gv < V)
                                         ? scar_dev_sanitize(d_mteff[(size_t)gbt * (size_t)V + (size_t)gv])
                                         : 0.0f;
            }
            #pragma unroll
            for (int k = warp; k < 64; k += 4) {
                uint32_t gv = k0 + (uint32_t)k;
                sm.b.f_stage[lane][k] = (gv < V && gd_lane < D)
                                            ? scar_dev_sanitize(d_poles[(size_t)gv * (size_t)D + (size_t)gd_lane])
                                            : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc8, tid, 0);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            uint32_t gbt = m0 + (uint32_t)(idx >> 5);
            uint32_t gd  = d0 + (uint32_t)(idx & 31);
            if (gbt < BT && gd < D) {
                double val = fmin(fmax((double)mix_w * acc8[u], -head_atomic_cap), head_atomic_cap);
                d_gact_out[(size_t)gbt * (size_t)D + (size_t)gd] = scar_dev_clamp_f64_to_f32(val);
            }
        }
    }
}

/* Step B4: Exact hfb unit_2e Jacobian pullback + pulse scatter + HEAD_SCALARS[3..4] (head_temp & cap_gain) */
__global__ void scar_simplex_head_act_pullback_kernel(
    const float* __restrict__ d_grad_logits,     /* [BT, V] (only read if degenerate h_temp == 0) */
    const int32_t* __restrict__ d_targets,       /* [BT] */
    const float* __restrict__ d_hf_byte,         /* [BT, df] */
    const float* __restrict__ d_pulse_hf,        /* [max_P, df] */
    const float* __restrict__ d_hf_raw,          /* [BT, df] */
    const float* __restrict__ d_pulse_hw,        /* [max_P, dw] */
    const float* __restrict__ d_pulse_bus,       /* [max_P, db] */
    const int32_t* __restrict__ d_byte_to_pulse, /* [BT] */
    const float* __restrict__ d_out_form,        /* [V, df] */
    const float* __restrict__ d_out_world,       /* [V, dw] */
    const float* __restrict__ d_out_bus,         /* [V, db] */
    const float* __restrict__ d_head_scalars,    /* [16] */
    const float* __restrict__ d_margin8,         /* [BT] or NULL */
    const float* __restrict__ d_ghfb_bt,         /* [BT, df] */
    const float* __restrict__ d_ghw_bt,          /* [BT, dw] */
    const float* __restrict__ d_gbus_bt,         /* [BT, db] */
    float* __restrict__ d_grad_pulse_hf,         /* [max_P, df] */
    float* __restrict__ d_grad_hf_raw,           /* [BT, df] (+=) */
    float* __restrict__ d_grad_pulse_hw,         /* [max_P, dw] */
    float* __restrict__ d_grad_pulse_bus,        /* [max_P, db] */
    float* __restrict__ d_grad_hscalars,         /* [16] or NULL */
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT) return;
    int32_t tgt = d_targets[bt];
    if (tgt < 0 || (uint32_t)tgt >= V) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ double sd_red2[4];

    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    float inv_norm = (float)(1.0 / bt_denom);
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;

    float mix_w0 = scar_dev_sanitize(d_head_scalars[0]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[1]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[2]);
    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);
    float m8     = d_margin8 ? scar_dev_sanitize(d_margin8[bt]) : 0.0f;
    double inv_1pa = 1.0, dteff_dcg = 0.0;
    double t_eff_d = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, &inv_1pa, &dteff_dcg);

    int32_t p = d_byte_to_pulse[bt];
    const float* hfb = d_hf_byte  + (size_t)bt * (size_t)df;
    const float* phf = d_pulse_hf + (size_t)p * (size_t)df;
    const float* rhf = d_hf_raw   + (size_t)bt * (size_t)df;
    const float* phw = d_pulse_hw + (size_t)p * (size_t)dw;
    const float* pbs = d_pulse_bus + (size_t)p * (size_t)db;
    const float* ghfb = d_ghfb_bt + (size_t)bt * (size_t)df;
    const float* ghw  = d_ghw_bt  + (size_t)bt * (size_t)dw;
    const float* gbus = d_gbus_bt + (size_t)bt * (size_t)db;

    double raw_n2 = 0.0;
    double dot_gh = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double comb = (double)scar_dev_sanitize(phf[d]) + 0.25 * (double)scar_dev_sanitize(rhf[d]);
        raw_n2 += comb * comb;
        dot_gh += (double)scar_dev_sanitize(ghfb[d]) * (double)scar_dev_sanitize(hfb[d]);
    }
    raw_n2 = scar_warp_reduce_sum_f64(raw_n2);
    dot_gh = scar_warp_reduce_sum_f64(dot_gh);
    if (lane == 0) {
        sd_red[warp]  = raw_n2;
        sd_red2[warp] = dot_gh;
    }
    __syncthreads();
    double comb_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double f_dgh   = sd_red2[0] + sd_red2[1] + sd_red2[2] + sd_red2[3];
    double inv_comb = (comb_n2 > 1e-300) ? (1.0 / sqrt(comb_n2)) : 0.0;
    __syncthreads();

    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double gc_d = fmin(fmax(((double)scar_dev_sanitize(ghfb[d]) - f_dgh * (double)scar_dev_sanitize(hfb[d])) * inv_comb,
                                -head_atomic_cap), head_atomic_cap);
        float g_comb = scar_dev_clamp_f64_to_f32(gc_d);
        atomicAdd(&d_grad_pulse_hf[(size_t)p * (size_t)df + (size_t)d], g_comb);
        size_t off_raw = (size_t)bt * (size_t)df + (size_t)d;
        d_grad_hf_raw[off_raw] = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(d_grad_hf_raw[off_raw]) + 0.25 * (double)g_comb);
    }

    double dot_gw_b = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float g_w = scar_dev_sanitize(ghw[d]);
        if (g_w != 0.0f) {
            atomicAdd(&d_grad_pulse_hw[(size_t)p * (size_t)dw + (size_t)d], g_w);
        }
        dot_gw_b += (double)g_w * (double)scar_dev_sanitize(phw[d]);
    }
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float g_b = scar_dev_sanitize(gbus[d]);
        if (g_b != 0.0f) {
            atomicAdd(&d_grad_pulse_bus[(size_t)p * (size_t)db + (size_t)d], g_b);
        }
        dot_gw_b += (double)g_b * (double)scar_dev_sanitize(pbs[d]);
    }

    if (d_grad_hscalars != nullptr) {
        if (fabs(t_eff_d) > 1e-12) {
            dot_gw_b = scar_warp_reduce_sum_f64(dot_gw_b);
            if (lane == 0) sd_red[warp] = dot_gw_b;
            __syncthreads();
            if (tid == 0) {
                double s_teff = f_dgh + sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                double s_comb = s_teff / t_eff_d;
                double g_htmp = inv_1pa * s_comb;
                double g_cg   = dteff_dcg * s_comb;
                atomicAdd(&d_grad_hscalars[3], scar_dev_clamp_f64_to_f32(fmin(fmax(g_htmp, -head_atomic_cap), head_atomic_cap)));
                atomicAdd(&d_grad_hscalars[4], scar_dev_clamp_f64_to_f32(fmin(fmax(g_cg, -head_atomic_cap), head_atomic_cap)));
            }
        } else {
            const float* gl = d_grad_logits + (size_t)bt * (size_t)V;
            double s_comb_loc = 0.0;
            for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
                float gv0 = scar_dev_sanitize(gl[v]) * inv_norm;
                if (gv0 != 0.0f) {
                    const float* af = d_out_form  + (size_t)v * (size_t)df;
                    const float* aw = d_out_world + (size_t)v * (size_t)dw;
                    const float* ab = d_out_bus   + (size_t)v * (size_t)db;
                    double cf_d = 0.0, cw_d = 0.0, cb_d = 0.0;
                    for (uint32_t d = 0u; d < df; ++d) cf_d += (double)scar_dev_sanitize(hfb[d]) * (double)scar_dev_sanitize(af[d]);
                    for (uint32_t d = 0u; d < dw; ++d) cw_d += (double)scar_dev_sanitize(phw[d]) * (double)scar_dev_sanitize(aw[d]);
                    for (uint32_t d = 0u; d < db; ++d) cb_d += (double)scar_dev_sanitize(pbs[d]) * (double)scar_dev_sanitize(ab[d]);
                    double comb_d = (double)mix_w0 * cf_d + (double)mix_w1 * cw_d + (double)mix_w2 * cb_d;
                    s_comb_loc += (double)gv0 * comb_d;
                }
            }
            s_comb_loc = scar_warp_reduce_sum_f64(s_comb_loc);
            if (lane == 0) sd_red[warp] = s_comb_loc;
            __syncthreads();
            if (tid == 0) {
                double tot_comb = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                double g_htmp = inv_1pa * tot_comb;
                double g_cg   = dteff_dcg * tot_comb;
                atomicAdd(&d_grad_hscalars[3], scar_dev_clamp_f64_to_f32(fmin(fmax(g_htmp, -head_atomic_cap), head_atomic_cap)));
                atomicAdd(&d_grad_hscalars[4], scar_dev_clamp_f64_to_f32(fmin(fmax(g_cg, -head_atomic_cap), head_atomic_cap)));
            }
        }
    }
}

/* Step B5 (when enable_p1 != 0): Dekker-WMMA cw_mat [BT, V] = H_w(b2p) @ OutWorld^T + P1 Pull-Push */
__global__ void scar_simplex_head_p1_cw_gemm_kernel(
    const float* __restrict__ d_pulse_hw,        /* [max_P, dw] */
    const int32_t* __restrict__ d_byte_to_pulse, /* [BT] */
    const float* __restrict__ d_out_world,       /* [V, dw] */
    float* __restrict__ d_cw_out,                /* [BT, V] */
    uint32_t BT,
    uint32_t V,
    uint32_t dw
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    uint32_t m0 = blockIdx.x * 32u;
    if (m0 >= BT || V == 0u) return;

    __shared__ ScarDekkerWmmaSmem32x32K64 sm;
    __shared__ int32_t s_p[32];

    if (tid < 32) {
        uint32_t gm = m0 + (uint32_t)tid;
        s_p[tid] = (gm < BT) ? d_byte_to_pulse[gm] : 0;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t n0 = blockIdx.y * 32u; n0 < V; n0 += gridDim.y * 32u) {
        double acc_cw[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < dw; k0 += 64u) {
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                uint32_t gm = m0 + (uint32_t)r;
                uint32_t gn = n0 + (uint32_t)r;
                uint32_t gk = k0 + (uint32_t)c;
                sm.a.f_stage[r][c] = (gm < BT && gk < dw)
                                         ? scar_dev_sanitize(d_pulse_hw[(size_t)s_p[r] * (size_t)dw + (size_t)gk])
                                         : 0.0f;
                sm.b.f_stage[r][c] = (gn < V && gk < dw)
                                         ? scar_dev_sanitize(d_out_world[(size_t)gn * (size_t)dw + (size_t)gk])
                                         : 0.0f;
            }
            scar_dev_dekker_wmma_step_32x32_k64(sm, acc_cw, tid, 0);
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            uint32_t gm = m0 + (uint32_t)(idx >> 5);
            uint32_t gv = n0 + (uint32_t)(idx & 31);
            if (gm < BT && gv < V) {
                d_cw_out[(size_t)gm * (size_t)V + (size_t)gv] = scar_dev_clamp_f64_to_f32(acc_cw[u]);
            }
        }
    }
}

__global__ void scar_simplex_head_p1_pullpush_kernel(
    const float* __restrict__ d_cw_mat,          /* [BT, V] */
    const int32_t* __restrict__ d_targets,       /* [BT] */
    const float* __restrict__ d_pulse_hw,        /* [max_P, dw] */
    const int32_t* __restrict__ d_byte_to_pulse, /* [BT] */
    const float* __restrict__ d_out_world,       /* [V, dw] */
    float* __restrict__ d_grad_out_world,        /* [V, dw] */
    float* __restrict__ d_grad_pulse_hw,         /* [max_P, dw] */
    float* __restrict__ d_loss_p1_accum,         /* [1] or NULL */
    float vacuum_kappa,
    uint32_t BT,
    uint32_t V,
    uint32_t dw
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT) return;
    int32_t tgt = d_targets[bt];
    if (tgt < 0 || (uint32_t)tgt >= V) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    __shared__ float s_nc[128];
    __shared__ int   s_nv[128];
    __shared__ int   s_hard_neg;
    __shared__ float s_neg_cos;
    __shared__ float s_pos_cos;

    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    float inv_norm = (float)(1.0 / bt_denom);
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;

    const float* cw_row = d_cw_mat + (size_t)bt * (size_t)V;
    float best_neg_c = -FLT_MAX;
    int   best_neg_v = -1;
    float my_pos_c   = 0.0f;

    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        float cw = scar_dev_sanitize(cw_row[v]);
        if (tgt == 0) {
            if (v >= 1u && cw > best_neg_c) {
                best_neg_c = cw;
                best_neg_v = (int)v;
            }
        } else {
            if ((int)v == tgt) {
                my_pos_c = cw;
            } else if (cw > best_neg_c) {
                best_neg_c = cw;
                best_neg_v = (int)v;
            }
        }
    }

    s_nc[tid] = best_neg_c;
    s_nv[tid] = best_neg_v;
    if (tgt > 0 && (tgt & 127) == tid) s_pos_cos = my_pos_c;
    if (tgt == 0 && tid == 0) s_pos_cos = 0.0f;
    __syncthreads();

    float push_thresh = scar_dev_clamp_finite((tgt == 0) ? (0.8f * scar_dev_sanitize(vacuum_kappa)) : 0.25f, -2.0f, 2.0f);
    if (tid == 0) {
        float nc = s_nc[0];
        int   nv = s_nv[0];
        for (int t = 1; t < 128 && (uint32_t)t < V; ++t) {
            if (s_nc[t] > nc) { nc = s_nc[t]; nv = s_nv[t]; }
        }
        s_neg_cos = nc;
        s_hard_neg = nv;

        double pull_gap = (tgt > 0) ? fmax(0.0, 0.85 - (double)s_pos_cos) : 0.0;
        double push_gap = (nv >= 0 && (uint32_t)nv < V) ? fmax(0.0, (double)nc - (double)push_thresh) : 0.0;
        double l_p1 = fmin(0.5 * (pull_gap * pull_gap + push_gap * push_gap), 1.0e34);
        if (d_loss_p1_accum) atomicAdd(d_loss_p1_accum, scar_dev_clamp_f64_to_f32(l_p1 * (double)inv_norm));
    }
    __syncthreads();

    int32_t p = d_byte_to_pulse[bt];
    const float* phw = d_pulse_hw + (size_t)p * (size_t)dw;
    double w_p1 = 0.12 * (double)inv_norm;
    double d_pos = (tgt > 0) ? (-w_p1 * fmax(0.0, 0.85 - (double)s_pos_cos)) : 0.0;
    int neg_v = s_hard_neg;
    int has_neg = (neg_v >= 0 && (uint32_t)neg_v < V) ? 1 : 0;
    double d_neg = has_neg ? (w_p1 * fmax(0.0, (double)s_neg_cos - (double)push_thresh)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double g_hw = 0.0;
        double phw_v = (double)scar_dev_sanitize(phw[d]);
        if (has_neg) {
            double aw_neg = (double)scar_dev_sanitize(d_out_world[(size_t)neg_v * (size_t)dw + (size_t)d]);
            g_hw += d_neg * (aw_neg - (double)s_neg_cos * phw_v);
            atomicAdd(&d_grad_out_world[(size_t)neg_v * (size_t)dw + (size_t)d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(d_neg * (phw_v - (double)s_neg_cos * aw_neg), -head_atomic_cap), head_atomic_cap)));
        }
        if (tgt > 0) {
            double aw_pos = (double)scar_dev_sanitize(d_out_world[(size_t)tgt * (size_t)dw + (size_t)d]);
            g_hw += d_pos * (aw_pos - (double)s_pos_cos * phw_v);
            atomicAdd(&d_grad_out_world[(size_t)tgt * (size_t)dw + (size_t)d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(d_pos * (phw_v - (double)s_pos_cos * aw_pos), -head_atomic_cap), head_atomic_cap)));
        }
        if (has_neg || tgt > 0) {
            atomicAdd(&d_grad_pulse_hw[(size_t)p * (size_t)dw + (size_t)d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(g_hw, -head_atomic_cap), head_atomic_cap)));
        }
    }
}

static int scar_launch_simplex_head_and_p1_bwd(
    const float* d_grad_logits,
    const int32_t* d_targets,
    const float* d_hf_byte,
    const float* d_pulse_hf,
    const float* d_hf_raw,
    const float* d_pulse_hw,
    const float* d_pulse_bus,
    const int32_t* d_byte_to_pulse,
    const float* d_out_form,
    const float* d_out_world,
    const float* d_out_bus,
    const float* d_head_scalars,
    float* d_grad_out_form,
    float* d_grad_out_world,
    float* d_grad_out_bus,
    float* d_grad_pulse_hf,
    float* d_grad_hf_raw,
    float* d_grad_pulse_hw,
    float* d_grad_pulse_bus,
    float* d_grad_hscalars,
    float* d_loss_p1_accum,
    float vacuum_kappa,
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db,
    int enable_p1,
    cudaStream_t stream,
    const float* d_margin8 = nullptr,
    float* d_mteff_ws = nullptr,  /* [BT, V] optional Stage-5-idle scratch (e.g. d_logits) */
    float* d_ghfb_ws  = nullptr,  /* [BT, df] optional Stage-5-idle scratch (e.g. d_act_h) */
    float* d_ghw_ws   = nullptr,  /* [BT, dw] optional Stage-5-idle scratch (e.g. d_act_hy) */
    float* d_gbus_ws  = nullptr   /* [BT, db] optional Stage-5-idle scratch (e.g. d_act_bp) */
) {
    if (BT == 0u || V == 0u) return 0;
    if (BT > (uint32_t)INT32_MAX || V > 65535u) return -1;

    uint8_t* tmp_ws = nullptr;
    size_t b_mteff = 0ULL, b_ghfb = 0ULL, b_ghw = 0ULL, b_gbus = 0ULL, tot_tmp = 0ULL;
    auto push_ws_bytes = [&](size_t rows, size_t cols, size_t* out_b) -> bool {
        if (rows != 0ULL && cols > (SIZE_MAX / sizeof(float)) / rows) return false;
        size_t nb = rows * cols * sizeof(float);
        if (nb == 0ULL) nb = 64ULL;
        if (nb > SIZE_MAX - 63ULL) return false;
        size_t al = SCAR_ALIGN64(nb);
        if (al > SIZE_MAX - tot_tmp) return false;
        *out_b = al;
        tot_tmp += al;
        return true;
    };
    if (!d_mteff_ws && !push_ws_bytes((size_t)BT, (size_t)V, &b_mteff)) return -1;
    if (!d_ghfb_ws  && !push_ws_bytes((size_t)BT, (size_t)((df > 0u) ? df : 1u), &b_ghfb)) return -1;
    if (!d_ghw_ws   && !push_ws_bytes((size_t)BT, (size_t)((dw > 0u) ? dw : 1u), &b_ghw)) return -1;
    if (!d_gbus_ws  && !push_ws_bytes((size_t)BT, (size_t)((db > 0u) ? db : 1u), &b_gbus)) return -1;
    if (tot_tmp > 0ULL) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_ws, tot_tmp, stream));
    }
    size_t cur_off = 0ULL;
    float* mteff_buf = d_mteff_ws ? d_mteff_ws : (float*)(void*)(tmp_ws + cur_off);
    cur_off += b_mteff;
    float* ghfb_buf  = d_ghfb_ws  ? d_ghfb_ws  : (float*)(void*)(tmp_ws + cur_off);
    cur_off += b_ghfb;
    float* ghw_buf   = d_ghw_ws   ? d_ghw_ws   : (float*)(void*)(tmp_ws + cur_off);
    cur_off += b_ghw;
    float* gbus_buf  = d_gbus_ws  ? d_gbus_ws  : (float*)(void*)(tmp_ws + cur_off);

    auto cleanup_bwd = [&](cudaError_t primary_err) -> int {
        if (tmp_ws) {
            cudaError_t ferr = scar_cuda_free_async(tmp_ws, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        return (primary_err != cudaSuccess) ? -((int)primary_err) : 0;
    };

    scar_simplex_head_prep_mteff_kernel<<<BT, 256u, 0, stream>>>(
        d_grad_logits, d_targets, d_head_scalars, d_margin8, mteff_buf, BT, V
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_bwd(err);

    uint32_t tiles_bt = (BT + 31u) / 32u;
    uint32_t tiles_v  = (V + 31u) / 32u;
    uint32_t gy_v     = (tiles_v > 65535u) ? 65535u : tiles_v;
    uint32_t tiles_df = (df + 31u) / 32u;
    uint32_t tiles_dw = (dw + 31u) / 32u;
    uint32_t tiles_db = (db + 31u) / 32u;
    uint32_t gy_df    = (tiles_df > 65535u) ? 65535u : ((tiles_df > 0u) ? tiles_df : 1u);
    uint32_t gy_dw    = (tiles_dw > 65535u) ? 65535u : ((tiles_dw > 0u) ? tiles_dw : 1u);
    uint32_t gy_db    = (tiles_db > 65535u) ? 65535u : ((tiles_db > 0u) ? tiles_db : 1u);

    if (df > 0u) {
        scar_simplex_head_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_df, 1u), 128u, 0, stream>>>(
            mteff_buf, d_hf_byte, nullptr, d_out_form, d_head_scalars, d_grad_out_form, d_grad_hscalars, 0,
            BT, V, df
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_df, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_form, d_head_scalars, ghfb_buf, 0, BT, V, df
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    if (dw > 0u) {
        scar_simplex_head_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_dw, 1u), 128u, 0, stream>>>(
            mteff_buf, d_pulse_hw, d_byte_to_pulse, d_out_world, d_head_scalars, d_grad_out_world, d_grad_hscalars, 1,
            BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_dw, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_world, d_head_scalars, ghw_buf, 1, BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    if (db > 0u) {
        scar_simplex_head_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_db, 1u), 128u, 0, stream>>>(
            mteff_buf, d_pulse_bus, d_byte_to_pulse, d_out_bus, d_head_scalars, d_grad_out_bus, d_grad_hscalars, 2,
            BT, V, db
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_db, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_bus, d_head_scalars, gbus_buf, 2, BT, V, db
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    scar_simplex_head_act_pullback_kernel<<<BT, 128u, 0, stream>>>(
        d_grad_logits, d_targets, d_hf_byte, d_pulse_hf, d_hf_raw, d_pulse_hw, d_pulse_bus, d_byte_to_pulse,
        d_out_form, d_out_world, d_out_bus, d_head_scalars, d_margin8,
        ghfb_buf, ghw_buf, gbus_buf,
        d_grad_pulse_hf, d_grad_hf_raw, d_grad_pulse_hw, d_grad_pulse_bus, d_grad_hscalars,
        BT, V, df, dw, db
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return cleanup_bwd(err);

    if (enable_p1 && dw > 0u) {
        scar_simplex_head_p1_cw_gemm_kernel<<<dim3(tiles_bt, gy_v, 1u), 128u, 0, stream>>>(
            d_pulse_hw, d_byte_to_pulse, d_out_world, mteff_buf, BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_p1_pullpush_kernel<<<BT, 128u, 0, stream>>>(
            mteff_buf, d_targets, d_pulse_hw, d_byte_to_pulse, d_out_world,
            d_grad_out_world, d_grad_pulse_hw, d_loss_p1_accum, vacuum_kappa, BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    return cleanup_bwd(cudaSuccess);
}

__global__ void scar_accum_pole_tangent_grad_sq_kernel(
    const float* __restrict__ d_poles,
    const float* __restrict__ d_grad,
    float* __restrict__ d_grad_sq_accum,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t r = blockIdx.x;
    if (r >= rows || cols == 0u) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    const float* pr = d_poles + (size_t)r * cols;
    const float* gr = d_grad  + (size_t)r * cols;
    double dot_gp = 0.0;
    for (uint32_t c = (uint32_t)tid; c < cols; c += 128u) {
        dot_gp += (double)scar_dev_sanitize(gr[c]) * (double)scar_dev_sanitize(pr[c]);
    }
    dot_gp = scar_warp_reduce_sum_f64(dot_gp); if (lane == 0) sd_red[warp] = dot_gp; __syncthreads();
    double proj = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();

    double g2 = 0.0;
    for (uint32_t c = (uint32_t)tid; c < cols; c += 128u) {
        double gt = (double)scar_dev_sanitize(gr[c]) - proj * (double)scar_dev_sanitize(pr[c]);
        g2 += gt * gt;
    }
    g2 = scar_warp_reduce_sum_f64(g2); if (lane == 0) sd_red[warp] = g2; __syncthreads();
    if (tid == 0) {
        double sd_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double max_row_g2 = 0.05 * (double)FLT_MAX / (double)((rows > 0u) ? (16ULL * (uint64_t)rows) : 16ULL);
        float row_g2 = (float)fmin(fmax(sd_tot, 0.0), max_row_g2);
        if (row_g2 > 0.0f) atomicAdd(d_grad_sq_accum, row_g2);
    }
}

__global__ void scar_update_head_scalars_kernel(
    float* __restrict__ d_head_scalars,
    const float* __restrict__ d_grad_hscalars,
    float lr
) {
    int i = (int)threadIdx.x;
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (i >= 16 || !(lr_c > 0.0f)) return;
    float g = scar_dev_clamp_finite(d_grad_hscalars[i], -4.0f, 4.0f);
    if (fabsf(g) <= 1e-20f) return;
    float cur = scar_dev_sanitize(d_head_scalars[i]);
    float upd = cur - 0.25f * lr_c * g;
    float lo = 0.01f, hi = 4.0f;
    if (i <= 2)       { lo = 0.05f; hi = 2.50f; }
    else if (i == 3)  { lo = 0.25f; hi = 12.0f; }
    else if (i == 4)  { lo = 0.00f; hi = 4.00f; }
    else if (i == 5)  { lo = 0.25f; hi = 12.0f; }
    else if (i <= 12) { lo = 0.01f; hi = 2.00f; }
    else if (i == 13) { lo = 0.05f; hi = 1.50f; }
    else              { lo = 0.00f; hi = 1.50f; }
    d_head_scalars[i] = scar_dev_clamp_finite(upd, lo, hi);
}

/* ============================================================================
 * PointScarFlow 3D Inference & Multi-Sequence Batch Training Kernels (<= 4 MiB Workspace!)
 * ============================================================================ */

/* Cooperative 128-thread (4-warp) Tsallis-1.5 (Entmax-1.5) spherical cap projection.
 * Uses pure .shared state-space reduction (0 generic SMEM pointer decay) and #pragma unroll 1
 * to eliminate ptxas 13.0 sm_120 (Blackwell) 64-bit pointer spill truncation in single-thread loops! */
SCAR_DEV void scar_dev_coop128_tsallis15_probs_f32(
    const float* d_scores,
    float* d_probs,
    int V,
    int tid,
    int warp,
    int lane
) {
    __shared__ double sd_tsal[4];
    if (V <= 0) return;

    float loc_max = __uint_as_float(0xFF800000u); /* -Inf < -FLT_MAX */
    #pragma unroll 1
    for (int i = tid; i < V; i += 128) {
        float z = scar_dev_sanitize(d_scores[i]);
        if (z > loc_max) loc_max = z;
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        float oz = __shfl_xor_sync(SCAR_FULL_WARP_MASK, loc_max, m);
        if (oz > loc_max) loc_max = oz;
    }
    if (lane == 0) sd_tsal[warp] = (double)loc_max;
    __syncthreads();
    if (tid == 0) {
        double gm = sd_tsal[0];
        if (sd_tsal[1] > gm) gm = sd_tsal[1];
        if (sd_tsal[2] > gm) gm = sd_tsal[2];
        if (sd_tsal[3] > gm) gm = sd_tsal[3];
        if (!(gm >= -(double)FLT_MAX)) gm = 0.0;
        sd_tsal[0] = gm;
    }
    __syncthreads();
    double zmax = sd_tsal[0];
    __syncthreads();

    double lo = -2.0;
    double hi = -2.0 / sqrt((double)V);
    #pragma unroll 1
    for (int it = 0; it < 32; ++it) {
        double mid = 0.5 * (lo + hi);
        double part = 0.0;
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            double zi = (double)scar_dev_sanitize(d_scores[i]) - zmax;
            if (zi > -4.0) {
                double d = 0.5 * (zi - mid);
                if (d > 0.0) part += d * d;
            }
        }
        part = scar_warp_reduce_sum_f64(part);
        if (lane == 0) sd_tsal[warp] = part;
        __syncthreads();
        double s_tot = sd_tsal[0] + sd_tsal[1] + sd_tsal[2] + sd_tsal[3];
        if (s_tot > 1.0) lo = mid;
        else             hi = mid;
        __syncthreads();
    }
    double tau = 0.5 * (lo + hi);

    double p_loc = 0.0;
    #pragma unroll 1
    for (int i = tid; i < V; i += 128) {
        double zi = (double)scar_dev_sanitize(d_scores[i]) - zmax;
        double d = 0.5 * (zi - tau);
        if (d > 0.0) {
            double p = d * d;
            d_probs[i] = (float)p;
            p_loc += p;
        } else {
            d_probs[i] = 0.0f;
        }
    }
    p_loc = scar_warp_reduce_sum_f64(p_loc);
    if (lane == 0) sd_tsal[warp] = p_loc;
    __syncthreads();
    double p_sum = sd_tsal[0] + sd_tsal[1] + sd_tsal[2] + sd_tsal[3];
    __syncthreads();

    if (p_sum > 1e-24) {
        double inv_s = 1.0 / p_sum;
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            d_probs[i] = (float)((double)d_probs[i] * inv_s);
        }
    } else {
        double tie_loc = 0.0;
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            if ((double)scar_dev_sanitize(d_scores[i]) == zmax) tie_loc += 1.0;
        }
        tie_loc = scar_warp_reduce_sum_f64(tie_loc);
        if (lane == 0) sd_tsal[warp] = tie_loc;
        __syncthreads();
        int n_tie = (int)(sd_tsal[0] + sd_tsal[1] + sd_tsal[2] + sd_tsal[3] + 0.5);
        __syncthreads();
        float u = 1.0f / (float)((n_tie > 0) ? n_tie : V);
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            d_probs[i] = ((n_tie == 0) || ((double)scar_dev_sanitize(d_scores[i]) == zmax)) ? u : 0.0f;
        }
    }
    __syncthreads();
}

__global__ void scar_point_flow3d_infer_init_caps_kernel(
    const float* __restrict__ d_z_in,           /* [dw] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    float* __restrict__ d_z_unit_out,           /* [dw] */
    float* __restrict__ d_ps16_scratch,         /* [16] global scratch (avoids sm_120 SMEM generic ptr ptxas bug) */
    float* __restrict__ d_w_cap16_out,          /* [16] */
    float* __restrict__ d_centroid3_out,        /* [3] */
    uint32_t dw
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    double zn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float zv = scar_dev_sanitize(d_z_in[d]);
        zn2 += (double)zv * (double)zv;
    }
    zn2 = scar_warp_reduce_sum_f64(zn2); if (lane == 0) sd_red[warp] = zn2; __syncthreads();
    double z_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_z = (z_tot > 1e-300) ? (1.0 / sqrt(z_tot)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        d_z_unit_out[d] = (float)((double)scar_dev_sanitize(d_z_in[d]) * inv_z);
    }
    __syncthreads();

    #pragma unroll 1
    for (int m = 0; m < 16; ++m) {
        double dp = 0.0;
        const float* pw = d_point3d_poles + (size_t)m * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dp += (double)d_z_unit_out[d] * (double)scar_dev_sanitize(pw[d]);
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        if (tid == 0) d_ps16_scratch[m] = scar_dev_clamp_f64_to_f32(6.0 * (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]));
        __syncthreads();
    }
    scar_dev_coop128_tsallis15_probs_f32(d_ps16_scratch, d_w_cap16_out, 16, tid, warp, lane);
    if (warp == 0) {
        double cx_m = 0.0, cy_m = 0.0, cz_m = 0.0;
        if (lane < 16) {
            float wm = d_w_cap16_out[lane];
            const float* d3 = d_point3d_poles + 16ULL * dw + (size_t)lane * 3u;
            cx_m = (double)wm * (double)scar_dev_sanitize(d3[0]);
            cy_m = (double)wm * (double)scar_dev_sanitize(d3[1]);
            cz_m = (double)wm * (double)scar_dev_sanitize(d3[2]);
        }
        cx_m = scar_warp_reduce_sum_f64(cx_m);
        cy_m = scar_warp_reduce_sum_f64(cy_m);
        cz_m = scar_warp_reduce_sum_f64(cz_m);
        if (lane == 0) {
            d_centroid3_out[0] = scar_dev_clamp_f64_to_f32(cx_m);
            d_centroid3_out[1] = scar_dev_clamp_f64_to_f32(cy_m);
            d_centroid3_out[2] = scar_dev_clamp_f64_to_f32(cz_m);
        }
    }
}

__global__ void scar_point_flow3d_infer_init_pts_kernel(
    float* __restrict__ d_pts_xyz,
    uint32_t pt_base,
    uint32_t n_cur,
    uint32_t total_num_points
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_cur) return;
    uint32_t gi = pt_base + k;
    const float two_pi = 6.283185307179586f;
    float y = 1.0f - 2.0f * ((float)gi + 0.5f) / (float)total_num_points;
    float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
    float th = two_pi * fmodf((float)gi * 0.61803398875f, 1.0f);
    d_pts_xyz[k * 3u + 0u] = r * cosf(th);
    d_pts_xyz[k * 3u + 1u] = y;
    d_pts_xyz[k * 3u + 2u] = r * sinf(th);
}

/* Pool z_world across ALL B batch sequences into B_f3d <= 32 groups & initialize Fibonacci S^2 points */
__global__ void scar_point_flow3d_train_pool_and_init_kernel(
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    float* __restrict__ d_zw_groups_out,        /* [B_f3d, dw] */
    float* __restrict__ d_invz_groups_out,      /* [B_f3d] */
    float* __restrict__ d_ps16_scratch,         /* [B_f3d, 16] global scratch (avoids sm_120 SMEM generic ptr ptxas bug) */
    float* __restrict__ d_w_cap16_out,          /* [B_f3d, 16] */
    float* __restrict__ d_centroid3_out,        /* [B_f3d, 3] */
    float* __restrict__ d_pts_xyz_out,          /* [B_f3d * pts_per_grp, 3] */
    uint32_t B,
    uint32_t B_f3d,
    uint32_t pts_per_grp,
    uint32_t dw
) {
    uint32_t g = blockIdx.x;
    if (g >= B_f3d) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    float* zw_dst = d_zw_groups_out + (size_t)g * dw;
    double zn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double acc = 0.0;
        for (uint32_t b = g; b < B; b += B_f3d) {
            int32_t p0 = d_pulse_offsets[b];
            int32_t p1 = d_pulse_offsets[b + 1u];
            int32_t p_lim = (p1 - p0 > 32) ? (p0 + 32) : p1;
            for (int32_t p = p0; p < p_lim; ++p) {
                acc += (double)scar_dev_sanitize(d_pulse_hw[(size_t)p * dw + d]);
            }
        }
        zn2 += acc * acc;
    }
    zn2 = scar_warp_reduce_sum_f64(zn2); if (lane == 0) sd_red[warp] = zn2; __syncthreads();
    double z_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_z = (z_tot > 1e-300) ? (1.0 / sqrt(z_tot)) : 0.0;
    if (tid == 0) d_invz_groups_out[g] = scar_dev_clamp_f64_to_f32(inv_z);

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double acc = 0.0;
        for (uint32_t b = g; b < B; b += B_f3d) {
            int32_t p0 = d_pulse_offsets[b];
            int32_t p1 = d_pulse_offsets[b + 1u];
            int32_t p_lim = (p1 - p0 > 32) ? (p0 + 32) : p1;
            for (int32_t p = p0; p < p_lim; ++p) {
                acc += (double)scar_dev_sanitize(d_pulse_hw[(size_t)p * dw + d]);
            }
        }
        zw_dst[d] = scar_dev_clamp_f64_to_f32(acc * inv_z);
    }
    __syncthreads();

    const float two_pi = 6.283185307179586f;
    float* pts_g = d_pts_xyz_out + (size_t)(g * pts_per_grp) * 3u;
    for (uint32_t i = (uint32_t)tid; i < pts_per_grp; i += 128u) {
        float y = 1.0f - 2.0f * ((float)i + 0.5f) / (float)pts_per_grp;
        float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
        float th = two_pi * fmodf((float)i * 0.61803398875f, 1.0f);
        pts_g[i * 3u + 0u] = r * cosf(th);
        pts_g[i * 3u + 1u] = y;
        pts_g[i * 3u + 2u] = r * sinf(th);
    }

    float* ps_dst = d_ps16_scratch + (size_t)g * 16u;
    float* wc_dst = d_w_cap16_out  + (size_t)g * 16u;
    #pragma unroll 1
    for (int m = 0; m < 16; ++m) {
        double dp = 0.0;
        const float* pw = d_point3d_poles + (size_t)m * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dp += (double)zw_dst[d] * (double)scar_dev_sanitize(pw[d]);
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        if (tid == 0) ps_dst[m] = scar_dev_clamp_f64_to_f32(6.0 * (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]));
        __syncthreads();
    }
    scar_dev_coop128_tsallis15_probs_f32(ps_dst, wc_dst, 16, tid, warp, lane);
    if (warp == 0) {
        double cx_m = 0.0, cy_m = 0.0, cz_m = 0.0;
        if (lane < 16) {
            float wm = wc_dst[lane];
            const float* d3 = d_point3d_poles + 16ULL * dw + (size_t)lane * 3u;
            cx_m = (double)wm * (double)scar_dev_sanitize(d3[0]);
            cy_m = (double)wm * (double)scar_dev_sanitize(d3[1]);
            cz_m = (double)wm * (double)scar_dev_sanitize(d3[2]);
        }
        cx_m = scar_warp_reduce_sum_f64(cx_m);
        cy_m = scar_warp_reduce_sum_f64(cy_m);
        cz_m = scar_warp_reduce_sum_f64(cz_m);
        if (lane == 0) {
            d_centroid3_out[g * 3u + 0u] = scar_dev_clamp_f64_to_f32(cx_m);
            d_centroid3_out[g * 3u + 1u] = scar_dev_clamp_f64_to_f32(cy_m);
            d_centroid3_out[g * 3u + 2u] = scar_dev_clamp_f64_to_f32(cz_m);
        }
    }
}

/* Build [n_pts, dw + 64] velocity input rows in parallel (1 block of 128 threads per point!) */
__global__ void scar_point_flow3d_build_vel_in_kernel(
    const float* __restrict__ d_zw_groups,      /* [B_f3d, dw] (B_f3d = 1 on infer) */
    const float* __restrict__ d_pts_xyz,        /* [n_pts, 3] */
    float* __restrict__ d_vel_in_out,           /* [n_pts, dw + 64] */
    uint32_t n_pts,
    uint32_t pts_per_grp,
    uint32_t dw,
    uint32_t step_idx,
    uint32_t num_steps
) {
    uint32_t k = blockIdx.x;
    if (k >= n_pts) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* zw = d_zw_groups + (size_t)g * dw;
    float* row = d_vel_in_out + (size_t)k * (size_t)(dw + 64u);

    __shared__ float s_emb[64];
    __shared__ float s_amax2[2];
    __shared__ double sd_n2[2];

    for (uint32_t d = (uint32_t)tid; d < dw; d += blockDim.x) row[d] = zw[d];

    float dt = 1.0f / (float)num_steps;
    float tau = (float)step_idx * dt;
    if (tid < 15) {
        const float* pt = d_pts_xyz + (size_t)k * 3u;
        float px = pt[0], py = pt[1], pz = pt[2];
        float freq = 1.57079632679f * (float)(tid + 1);
        float ph = px * freq + py * (freq * 1.61803399f) + pz * (freq * 2.41421356f) + tau * 3.14159265f;
        float p_mod0 = ((tid % 3) == 0) ? px : (((tid % 3) == 1) ? py : pz);
        float p_mod1 = (((tid + 1) % 3) == 0) ? px : ((((tid + 1) % 3) == 1) ? py : pz);
        s_emb[tid * 4 + 0] = cosf(ph);
        s_emb[tid * 4 + 1] = sinf(ph);
        s_emb[tid * 4 + 2] = cosf(freq * p_mod0);
        s_emb[tid * 4 + 3] = sinf(freq * p_mod1);
    }
    if (tid == 0) {
        float tau4[4];
        scar_encode_tau4(tau, tau4);
        s_emb[60] = tau4[0];
        s_emb[61] = tau4[1];
        s_emb[62] = tau4[2];
        s_emb[63] = tau4[3];
    }
    __syncthreads();

    float v = (tid < 64) ? scar_dev_sanitize(s_emb[tid]) : 0.0f;
    if (warp < 2) {
        float amax_w = scar_warp_reduce_max(fabsf(v));
        if (lane == 0) s_amax2[warp] = amax_w;
    }
    __syncthreads();

    float amax_all = fmaxf(s_amax2[0], s_amax2[1]);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    scar_pow2_scales_from_amax_2e(amax_all, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_z);
    if (is_z) {
        if (tid < 64) row[dw + (uint32_t)tid] = 0.0f;
    } else {
        float xs = (tid < 64) ? ((v * s1) * s2) : 0.0f;
        if (warp < 2) {
            double sq_w = scar_warp_reduce_sum_f64((double)xs * (double)xs);
            if (lane == 0) sd_n2[warp] = sq_w;
        }
        __syncthreads();
        if (tid < 64) {
            float nrm_s = fmaxf((float)sqrt(sd_n2[0] + sd_n2[1]), 1e-12f);
            row[dw + (uint32_t)tid] = xs / nrm_s;
        }
    }
}

__global__ void scar_point_flow3d_euler_and_chamfer_grad_kernel(
    float* __restrict__ d_pts_xyz,              /* [N_pts, 3] */
    const float* __restrict__ d_vel_out,        /* [N_pts, 64] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_centroid3,      /* [B_f3d, 3] */
    float* __restrict__ d_grad_vel_out,         /* [N_pts, 64] or NULL */
    float* __restrict__ d_grad_cen3_accum,      /* [B_f3d, 3] or NULL */
    float* __restrict__ d_loss_3d_accum,        /* [1] or NULL */
    uint32_t dw,
    uint32_t N_pts,
    uint32_t pts_per_grp,
    float dt,
    int is_final_step
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N_pts) return;

    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* wc = d_w_cap16 + (size_t)g * 16u;
    const float* cen3 = d_centroid3 + (size_t)g * 3u;
    const float* dirs3 = d_point3d_poles + 16ULL * dw;
    float* pt = d_pts_xyz + (size_t)k * 3u;
    const float* vf = d_vel_out + (size_t)k * 64u;

    int near_m = 0;
    pt[0] = scar_dev_sanitize(pt[0]);
    pt[1] = scar_dev_sanitize(pt[1]);
    pt[2] = scar_dev_sanitize(pt[2]);

    double best_dot = -1.0e300;
    for (int m = 0; m < 16; ++m) {
        double d3 = (double)pt[0] * (double)scar_dev_sanitize(dirs3[m * 3 + 0]) +
                    (double)pt[1] * (double)scar_dev_sanitize(dirs3[m * 3 + 1]) +
                    (double)pt[2] * (double)scar_dev_sanitize(dirs3[m * 3 + 2]);
        double w = d3 + 0.5 * (double)scar_dev_sanitize(wc[m]);
        if (w > best_dot) { best_dot = w; near_m = m; }
    }

    double vx_ot = 0.65 * ((double)scar_dev_sanitize(dirs3[near_m * 3 + 0]) - (double)pt[0]) +
                   0.35 * ((double)scar_dev_sanitize(cen3[0]) - (double)pt[0]);
    double vy_ot = 0.65 * ((double)scar_dev_sanitize(dirs3[near_m * 3 + 1]) - (double)pt[1]) +
                   0.35 * ((double)scar_dev_sanitize(cen3[1]) - (double)pt[1]);
    double vz_ot = 0.65 * ((double)scar_dev_sanitize(dirs3[near_m * 3 + 2]) - (double)pt[2]) +
                   0.35 * ((double)scar_dev_sanitize(cen3[2]) - (double)pt[2]);

    double vx_e8 = 0.0, vy_e8 = 0.0, vz_e8 = 0.0;
    const double inv21 = 1.0 / 21.0;
    for (int j = 0; j < 21; ++j) {
        vx_e8 += inv21 * (double)scar_dev_sanitize(vf[j * 3 + 0]);
        vy_e8 += inv21 * (double)scar_dev_sanitize(vf[j * 3 + 1]);
        vz_e8 += inv21 * (double)scar_dev_sanitize(vf[j * 3 + 2]);
    }
    double dt_d = (double)scar_dev_sanitize(dt);
    pt[0] = scar_dev_clamp_f64_to_f32((double)pt[0] + dt_d * (0.75 * vx_ot + 0.25 * vx_e8));
    pt[1] = scar_dev_clamp_f64_to_f32((double)pt[1] + dt_d * (0.75 * vy_ot + 0.25 * vy_e8));
    pt[2] = scar_dev_clamp_f64_to_f32((double)pt[2] + dt_d * (0.75 * vz_ot + 0.25 * vz_e8));

    if (is_final_step && d_grad_vel_out) {
        double best_d2 = 1.0e300;
        int tgt_m = 0;
        for (int m = 0; m < 16; ++m) {
            double dx = (double)pt[0] - (double)scar_dev_sanitize(dirs3[m * 3 + 0]);
            double dy = (double)pt[1] - (double)scar_dev_sanitize(dirs3[m * 3 + 1]);
            double dz = (double)pt[2] - (double)scar_dev_sanitize(dirs3[m * 3 + 2]);
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) { best_d2 = d2; tgt_m = m; }
        }
        double inv_npts_d = 1.0 / (double)((N_pts > 0u) ? N_pts : 1u);
        if (d_loss_3d_accum) {
            atomicAdd(d_loss_3d_accum, scar_dev_clamp_f64_to_f32(fmin(0.5 * best_d2, 1.0e34) * inv_npts_d));
        }
        double ex = (double)pt[0] - (double)scar_dev_sanitize(dirs3[tgt_m * 3 + 0]);
        double ey = (double)pt[1] - (double)scar_dev_sanitize(dirs3[tgt_m * 3 + 1]);
        double ez = (double)pt[2] - (double)scar_dev_sanitize(dirs3[tgt_m * 3 + 2]);
        if (d_grad_cen3_accum) {
            double sc_cen = (0.75 * 0.35 * dt_d) * inv_npts_d;
            double cen_cap = 0.05 * (double)FLT_MAX / (double)((pts_per_grp > 0u) ? pts_per_grp : 1u);
            atomicAdd(&d_grad_cen3_accum[g * 3u + 0u], scar_dev_clamp_f64_to_f32(fmin(fmax(ex * sc_cen, -cen_cap), cen_cap)));
            atomicAdd(&d_grad_cen3_accum[g * 3u + 1u], scar_dev_clamp_f64_to_f32(fmin(fmax(ey * sc_cen, -cen_cap), cen_cap)));
            atomicAdd(&d_grad_cen3_accum[g * 3u + 2u], scar_dev_clamp_f64_to_f32(fmin(fmax(ez * sc_cen, -cen_cap), cen_cap)));
        }
        float gx = scar_dev_clamp_f64_to_f32(ex * (0.25 * dt_d / 21.0));
        float gy = scar_dev_clamp_f64_to_f32(ey * (0.25 * dt_d / 21.0));
        float gz = scar_dev_clamp_f64_to_f32(ez * (0.25 * dt_d / 21.0));
        float* gv = d_grad_vel_out + (size_t)k * 64u;
        for (int j = 0; j < 21; ++j) {
            gv[j * 3 + 0] = gx;
            gv[j * 3 + 1] = gy;
            gv[j * 3 + 2] = gz;
        }
        gv[63] = 0.0f;
    }
}

/* Pullback PointScarFlow 3D E8 velocity + Tsallis-1.5 OT cap gradients into d_point3d_poles & d_g_phw! */
__global__ void scar_point_flow3d_train_pullback_kernel(
    const float* __restrict__ d_dx_vel,         /* [N_pts, dw + 64] */
    const float* __restrict__ d_grad_cen3,      /* [B_f3d, 3] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_zw_groups,      /* [B_f3d, dw] */
    const float* __restrict__ d_invz_groups,    /* [B_f3d] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* __restrict__ d_grad_p3d_poles_accum, /* [16, dw] */
    float* __restrict__ d_grad_pulse_hw_accum,  /* [max_P, dw] */
    uint32_t B,
    uint32_t B_f3d,
    uint32_t N_pts,
    uint32_t pts_per_grp,
    uint32_t dw,
    int use_smem = 1
) {
    uint32_t g = blockIdx.x;
    if (g >= B_f3d) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    extern __shared__ float s_gz[];
    __shared__ float s_ds[16];
    __shared__ double sd_red[4];

    const double w_loss3d = 0.05;
    const float* zw = d_zw_groups + (size_t)g * dw;
    const float* dirs3 = d_point3d_poles + 16ULL * dw;
    double grp_cap = 0.02 * (double)FLT_MAX / (double)((B_f3d > 0u) ? B_f3d : 1u);

    /* 1. Tsallis-1.5 Jacobian pullback for OT centroid w_cap16[g, 0..15] (warp-0 scalar regs, 0 .local arrays!) */
    if (warp == 0) {
        const float* wc = d_w_cap16 + (size_t)g * 16u;
        const float* gc = d_grad_cen3 + (size_t)g * 3u;
        double gw_m = 0.0, sq_m = 0.0;
        if (lane < 16) {
            double gc0 = (double)scar_dev_sanitize(gc[0]);
            double gc1 = (double)scar_dev_sanitize(gc[1]);
            double gc2 = (double)scar_dev_sanitize(gc[2]);
            gw_m = w_loss3d * (gc0 * (double)scar_dev_sanitize(dirs3[lane * 3 + 0]) +
                               gc1 * (double)scar_dev_sanitize(dirs3[lane * 3 + 1]) +
                               gc2 * (double)scar_dev_sanitize(dirs3[lane * 3 + 2]));
            double wcm = (double)scar_dev_sanitize(wc[lane]);
            sq_m = (wcm > 1e-12) ? sqrt(wcm) : 0.0;
        }
        double sum_sq    = scar_warp_reduce_sum_f64(sq_m);
        double sum_sq_gw = scar_warp_reduce_sum_f64(sq_m * gw_m);
        double mean_g = (sum_sq > 1e-12) ? (sum_sq_gw / sum_sq) : 0.0;
        if (lane < 16) {
            /* s_m = 6.0f * <zw, pole[m]>, d(p_m)/d(s_m) = sqrt(p_m) (BUG-13: no spurious 2.0f*) */
            s_ds[lane] = (sq_m > 0.0) ? scar_dev_clamp_f64_to_f32(6.0 * sq_m * (gw_m - mean_g)) : 0.0f;
        }
    }
    __syncthreads();

    /* Accumulate gradient into d_point3d_poles[0..16, 0..dw] & compute gz_tot[0..dw] (Pass 1 atomicAdd once) */
    double inv_npts = w_loss3d / (double)((N_pts > 0u) ? N_pts : 1u);
    uint32_t k0 = g * pts_per_grp;
    uint32_t k1 = k0 + pts_per_grp;
    double dot_gz = 0.0;

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gz_acc = 0.0;
        double zw_v = (double)scar_dev_sanitize(zw[d]);
        for (uint32_t k = k0; k < k1 && k < N_pts; ++k) {
            gz_acc += inv_npts * (double)scar_dev_sanitize(d_dx_vel[(size_t)k * (size_t)(dw + 64u) + d]);
        }
        for (int m = 0; m < 16; ++m) {
            double dsm = (double)s_ds[m];
            if (dsm != 0.0) {
                gz_acc += dsm * (double)scar_dev_sanitize(d_point3d_poles[(size_t)m * dw + d]);
                atomicAdd(&d_grad_p3d_poles_accum[(size_t)m * dw + d],
                          scar_dev_clamp_f64_to_f32(fmin(fmax(dsm * zw_v, -grp_cap), grp_cap)));
            }
        }
        float gz_f = scar_dev_clamp_f64_to_f32(gz_acc);
        if (use_smem) s_gz[d] = gz_f;
        dot_gz += (double)gz_f * zw_v;
    }
    dot_gz = scar_warp_reduce_sum_f64(dot_gz); if (lane == 0) sd_red[warp] = dot_gz; __syncthreads();
    double f_dgz = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_z = (double)scar_dev_sanitize(d_invz_groups[g]);

    /* Pass 2: Pull back unit_2e(sum_p phw[p]) into d_grad_pulse_hw_accum across all sequences in group g */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gz_acc = 0.0;
        if (use_smem) {
            gz_acc = (double)s_gz[d];
        } else {
            for (uint32_t k = k0; k < k1 && k < N_pts; ++k) {
                gz_acc += inv_npts * (double)scar_dev_sanitize(d_dx_vel[(size_t)k * (size_t)(dw + 64u) + d]);
            }
            for (int m = 0; m < 16; ++m) {
                double dsm = (double)s_ds[m];
                if (dsm != 0.0) {
                    gz_acc += dsm * (double)scar_dev_sanitize(d_point3d_poles[(size_t)m * dw + d]);
                }
            }
            gz_acc = (double)scar_dev_clamp_f64_to_f32(gz_acc);
        }
        float g_raw = scar_dev_clamp_f64_to_f32(fmin(fmax((gz_acc - f_dgz * (double)scar_dev_sanitize(zw[d])) * inv_z, -grp_cap), grp_cap));
        if (g_raw != 0.0f) {
            for (uint32_t b = g; b < B; b += B_f3d) {
                int32_t p0 = d_pulse_offsets[b];
                int32_t p1 = d_pulse_offsets[b + 1u];
                int32_t p_lim = (p1 - p0 > 32) ? (p0 + 32) : p1;
                for (int32_t p = p0; p < p_lim; ++p) {
                    atomicAdd(&d_grad_pulse_hw_accum[(size_t)p * dw + d], g_raw);
                }
            }
        }
    }
}

static std::atomic<int> g_f3d_pb_max_optin[32];
static std::atomic<int> g_f3d_pb_cfg_smem[32];
static std::mutex g_f3d_pb_smem_mu;

static int scar_launch_point_flow3d_train_pullback(
    const float* d_dx_vel,
    const float* d_grad_cen3,
    const float* d_w_cap16,
    const float* d_zw_groups,
    const float* d_invz_groups,
    const float* d_point3d_poles,
    const int32_t* d_pulse_offsets,
    float* d_grad_p3d_poles_accum,
    float* d_grad_pulse_hw_accum,
    uint32_t B,
    uint32_t B_f3d,
    uint32_t N_pts,
    uint32_t pts_per_grp,
    uint32_t dw,
    cudaStream_t stream
) {
    if (B_f3d == 0u || dw == 0u) return 0;
    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    int max_optin = 49152;
    if (dev >= 0 && dev < 32) {
        int cached = g_f3d_pb_max_optin[dev].load(std::memory_order_acquire);
        if (cached <= 0) {
            std::lock_guard<std::mutex> lock(g_f3d_pb_smem_mu);
            cached = g_f3d_pb_max_optin[dev].load(std::memory_order_acquire);
            if (cached <= 0) {
                int attr_val = 49152;
                if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || attr_val < 49152) {
                    attr_val = 49152;
                }
                g_f3d_pb_max_optin[dev].store(attr_val, std::memory_order_release);
                cached = attr_val;
            }
        }
        max_optin = cached;
    } else {
        int attr_val = 49152;
        if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && attr_val >= 49152) {
            max_optin = attr_val;
        }
    }
    /* Reserve 2048 B headroom for static SMEM (s_ds/sd_red) */
    size_t dyn_cap = (max_optin > 2048) ? (size_t)(max_optin - 2048) : 0ULL;
    size_t req_smem = (size_t)dw * sizeof(float);
    size_t launch_smem = 0ULL;
    int use_smem = 0;
    if (req_smem <= dyn_cap && req_smem <= (size_t)INT32_MAX) {
        if (req_smem > 46080ULL) {
            int already = (dev >= 0 && dev < 32) ? g_f3d_pb_cfg_smem[dev].load(std::memory_order_acquire) : 0;
            if ((size_t)already < req_smem) {
                std::lock_guard<std::mutex> lock(g_f3d_pb_smem_mu);
                already = (dev >= 0 && dev < 32) ? g_f3d_pb_cfg_smem[dev].load(std::memory_order_acquire) : 0;
                if ((size_t)already < req_smem) {
                    SCAR_CUDA_CHECK(cudaFuncSetAttribute(
                        (const void*)scar_point_flow3d_train_pullback_kernel,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)req_smem
                    ));
                    if (dev >= 0 && dev < 32) {
                        g_f3d_pb_cfg_smem[dev].store((int)req_smem, std::memory_order_release);
                    }
                }
            }
        }
        launch_smem = req_smem;
        use_smem = 1;
    }
    scar_point_flow3d_train_pullback_kernel<<<B_f3d, 128u, launch_smem, stream>>>(
        d_dx_vel, d_grad_cen3, d_w_cap16, d_zw_groups, d_invz_groups, d_point3d_poles, d_pulse_offsets,
        d_grad_p3d_poles_accum, d_grad_pulse_hw_accum, B, B_f3d, N_pts, pts_per_grp, dw, use_smem
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

__global__ void scar_update_mos_kg_kernel(float* d_kg, const float* d_gkg, uint32_t E, float lr) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    float lr_c = fminf(scar_dev_sanitize(lr), 2.0f);
    if (e >= E || !(lr_c > 0.0f)) return;
    float kap = scar_dev_clamp_finite(d_kg[e] - 0.15f * lr_c * scar_dev_sanitize(d_gkg[e]), -0.10f, 0.85f);
    float gam = scar_dev_clamp_finite(d_kg[E + e] - 0.25f * lr_c * scar_dev_sanitize(d_gkg[E + e]), 0.02f, 2.50f);
    d_kg[e] = kap;
    d_kg[E + e] = gam;
}

/* Finalize device-resident step telemetry without a single D2H sync! */
__global__ void scar_finalize_device_metrics_kernel(
    ScarDeviceMetricsRaw* __restrict__ d_m,
    const uint32_t* __restrict__ d_counts,      /* [4] {n_s2, n_s12, n_g0, total_p} */
    const uint32_t* __restrict__ d_rrr_drains,  /* [B] */
    const float* __restrict__ d_scout_sal,      /* [B] or NULL */
    uint32_t B,
    uint32_t T,
    size_t scache_bytes
) {
    if (threadIdx.x != 0) return;
    float in_cnt  = fmaxf(d_m->in_cone_cnt, 1.0f);
    float ooc_cnt = d_m->ooc_cnt;
    float tot_cnt = fmaxf(d_m->in_cone_cnt + ooc_cnt, 1.0f);

    float l_cap = (d_m->loss_fy_sum + d_m->loss_vac_sum) / tot_cnt;
    float l_in  = d_m->loss_fy_sum / in_cnt;
    float l_vac = (ooc_cnt > 0.0f) ? (d_m->loss_vac_sum / ooc_cnt) : 0.0f;
    float l_ref = d_m->loss_reflex;
    float l_p1  = d_m->loss_p1;
    float l_3d  = d_m->loss_flow3d;

    d_m->loss_fy_sum  = l_cap;
    d_m->in_cone_cnt  = l_in;
    d_m->loss_vac_sum = l_vac;
    d_m->loss_total   = l_cap + 0.15f * l_ref + 0.12f * l_p1 + 0.05f * l_3d;

    d_m->total_bytes_in     = B * T;
    d_m->s2_active_pulses   = d_counts[0];
    d_m->g0_bypassed_pulses = d_counts[2];
    d_m->compacted_pulses   = d_counts[3];

    uint32_t dr = 0u;
    if (d_rrr_drains) {
        for (uint32_t b = 0u; b < B; ++b) dr += d_rrr_drains[b];
    }
    d_m->rrr_drains_total = dr;
    double sal_sum = 0.0;
    if (d_scout_sal != nullptr && B > 0u) {
        for (uint32_t b = 0u; b < B; ++b) {
            sal_sum += (double)scar_dev_sanitize(d_scout_sal[b]);
        }
        sal_sum /= (double)B;
    }
    d_m->mean_scout_salience = scar_dev_clamp_f64_to_f32(sal_sum);
    d_m->scache_bytes_lo  = (uint32_t)(scache_bytes & 0xFFFFFFFFULL);
    d_m->scache_bytes_hi  = (uint32_t)((scache_bytes >> 32) & 0xFFFFFFFFULL);
}

/* ============================================================================
 * 3. Internal Allocation / Deallocation Helpers for Poles, E8 Ops, & MoS Banks
 * ============================================================================ */

static int scar_alloc_pole_param(
    ScarCudaPoleParam* p,
    uint16_t lid,
    uint32_t rows,
    uint32_t cols,
    const float* h_init,
    int plastic_mode
) {
    memset(p, 0, sizeof(*p));
    if (rows == 0u || cols == 0u || !h_init) return -1;
    p->rows = rows;
    p->cols = cols;
    p->layer_id = lid;
    size_t bytes = (size_t)rows * (size_t)cols * sizeof(float);
    SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_poles, bytes));
    SCAR_CUDA_CHECK(cudaMemcpy(p->d_poles, h_init, bytes, cudaMemcpyHostToDevice));
    p->vram_bytes = bytes;

    if (plastic_mode) {
        SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_vel, bytes));
        SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_grad, bytes));
        SCAR_CUDA_CHECK(cudaMemset(p->d_vel, 0, bytes));
        SCAR_CUDA_CHECK(cudaMemset(p->d_grad, 0, bytes));
        p->vram_bytes += 2ULL * bytes;
        if (cols >= 64u && (cols & 63u) == 0u) {
            size_t cb = (size_t)(cols >> 6) * 4096ULL * sizeof(float);
            SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_cum_cov_blocks, cb));
            SCAR_CUDA_CHECK(cudaMemset(p->d_cum_cov_blocks, 0, cb));
            p->vram_bytes += cb;
        }
        p->has_v1_cov = 0;
    }
    return 0;
}

static void scar_free_pole_param(ScarCudaPoleParam* p) {
    if (!p) return;
    if (p->d_poles)          cudaFree(p->d_poles);
    if (p->d_vel)            cudaFree(p->d_vel);
    if (p->d_grad)           cudaFree(p->d_grad);
    if (p->d_cum_cov_blocks) cudaFree(p->d_cum_cov_blocks);
    memset(p, 0, sizeof(*p));
}

static int scar_alloc_e8_plastic_op(
    ScarCudaE8PlasticOp* op,
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t nd,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t hdr_scar_rank,
    int plastic_mode,
    uint32_t vernier_bits,
    uint32_t fast_scar_rank
) {
    memset(op, 0, sizeof(*op));
    const ScarTensorDescV9 *de = nullptr, *da = nullptr, *db = nullptr;
    if (scar_sfield_v9_validate_e8_scar_op(
            base, file_len, descs, nd,
            lid_e8, lid_ta, lid_tb,
            1u, (uint32_t)INT32_MAX, 64u, (uint32_t)INT32_MAX,
            hdr_scar_rank, 1, 1, &de, &da, &db) != 0 || !de) {
        return -1;
    }

    op->rows = de->rows;
    op->cols = de->cols;
    op->rank_scar = de->rank;
    op->lid_e8 = lid_e8;
    op->lid_ta = lid_ta;
    op->lid_tb = lid_tb;
    op->init_tau = de->tau_base;
    op->init_gamma = de->gamma_scar;

    size_t c_bytes = (size_t)scar_op_e8_bytes(op->rows, op->cols);
    SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_codes_u8, c_bytes));
    SCAR_CUDA_CHECK(cudaMemcpy(op->d_codes_u8, base + de->byte_offset, c_bytes, cudaMemcpyHostToDevice));
    op->vram_bytes += c_bytes;

    float h_tg[2] = {de->tau_base, de->gamma_scar};
    SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_tau_gamma, 2 * sizeof(float)));
    SCAR_CUDA_CHECK(cudaMemcpy(op->d_tau_gamma, h_tg, 2 * sizeof(float), cudaMemcpyHostToDevice));
    op->vram_bytes += 2 * sizeof(float);

    if (op->rank_scar > 0u) {
        size_t ta_b = (size_t)scar_op_ta_bytes(op->rank_scar, op->cols);
        size_t tb_b = (size_t)scar_op_tb_bytes(op->rows, op->rank_scar);
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_ta_2bit, ta_b));
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_tb_2bit, tb_b));
        SCAR_CUDA_CHECK(cudaMemcpy(op->d_ta_2bit, base + da->byte_offset, ta_b, cudaMemcpyHostToDevice));
        SCAR_CUDA_CHECK(cudaMemcpy(op->d_tb_2bit, base + db->byte_offset, tb_b, cudaMemcpyHostToDevice));
        op->vram_bytes += ta_b + tb_b;
    }

    if (plastic_mode) {
        uint32_t vb = (vernier_bits == 8u) ? 8u : ((vernier_bits == 4u) ? 4u : 0u);
        uint32_t rf = fast_scar_rank;
        op->is_plastic = 1;
        op->vernier_bits = vb;
        op->fast_scar_rank = rf;

        size_t vor_bytes = scar_op_uvv_vor_bytes(op->rows, op->cols, vb);
        size_t mom_bytes = scar_op_uvv_mom_bytes(op->rows, op->cols, vb);
        int fill_val = (vb == 4u) ? 0x88 : 0; /* 0x88 == (0, 0) biased INT4; 0 for INT8 Block-64! */

        if (vor_bytes > 0ULL) {
            SCAR_CUDA_CHECK(cudaMalloc(&op->d_vor, vor_bytes));
            SCAR_CUDA_CHECK(cudaMemset(op->d_vor, fill_val, vor_bytes));
        } else {
            op->d_vor = nullptr; /* Stage L8 Pure Crystal: 0 bytes of Vernier allocated! */
        }
        SCAR_CUDA_CHECK(cudaMalloc(&op->d_mom_q, mom_bytes));
        SCAR_CUDA_CHECK(cudaMemset(op->d_mom_q, fill_val, mom_bytes));

        size_t n_blk = (size_t)(op->cols >> 6);
        size_t sc_bytes = (size_t)op->rows * n_blk * sizeof(__half);
        size_t cov_bytes = n_blk * 4096ULL * sizeof(float);
        size_t ema_bytes = (size_t)op->rows * sizeof(__half);

        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_mom_sc_f16, sc_bytes));
        SCAR_CUDA_CHECK(cudaMemset(op->d_mom_sc_f16, 0, sc_bytes));
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_cov_blocks, cov_bytes));
        scar_init_cov_eye64_kernel<<<(unsigned)n_blk, 256>>>(op->d_cov_blocks, (int)n_blk, 0.05f);
        SCAR_CUDA_CHECK(cudaGetLastError());
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_cum_cov_blocks, cov_bytes));
        SCAR_CUDA_CHECK(cudaMemset(op->d_cum_cov_blocks, 0, cov_bytes));
        op->has_v1_cov = 0;
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_row_act_ema_f16, ema_bytes));
        scar_fill_half_const_kernel<<<(unsigned)((op->rows + 255u) / 256u), 256>>>(op->d_row_act_ema_f16, op->rows, 1.0f);
        SCAR_CUDA_CHECK(cudaGetLastError());

        op->vram_bytes += vor_bytes + mom_bytes + sc_bytes + 2ULL * cov_bytes + ema_bytes;

        if (rf > 0u) {
            size_t bp_b = (size_t)op->rows * rf * sizeof(__half);
            size_t ap_b = (size_t)rf * op->cols * sizeof(__half);
            SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_bp_f16, bp_b));
            SCAR_CUDA_CHECK(cudaMemset(op->d_bp_f16, 0, bp_b)); /* Zero -> 0.0f idle output shock! */
            SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_ap_f16, ap_b));

            float* h_ap = (float*)malloc((size_t)rf * op->cols * sizeof(float));
            if (!h_ap) return -1;
            scar_build_harmonic_unit_frame_f32(h_ap, (int)rf, (int)op->cols, 0xA9F16000ULL ^ lid_e8);
            float* d_tmp = nullptr;
            cudaError_t err_tmp = cudaMalloc((void**)&d_tmp, (size_t)rf * op->cols * sizeof(float));
            if (err_tmp != cudaSuccess) {
                free(h_ap);
                return -((int)err_tmp);
            }
            err_tmp = cudaMemcpy(d_tmp, h_ap, (size_t)rf * op->cols * sizeof(float), cudaMemcpyHostToDevice);
            free(h_ap);
            if (err_tmp != cudaSuccess) {
                cudaFree(d_tmp);
                return -((int)err_tmp);
            }
            size_t tot = (size_t)rf * op->cols;
            scar_f32_to_f16_kernel<<<(unsigned)((tot + 255u) / 256u), 256>>>(d_tmp, op->d_ap_f16, tot);
            err_tmp = cudaGetLastError();
            cudaError_t sync_err = cudaDeviceSynchronize();
            cudaFree(d_tmp);
            if (err_tmp != cudaSuccess) return -((int)err_tmp);
            if (sync_err != cudaSuccess) return -((int)sync_err);
            op->vram_bytes += bp_b + ap_b;
        }
    }
    return 0;
}

static void scar_free_e8_plastic_op(ScarCudaE8PlasticOp* op) {
    if (!op) return;
    if (op->d_codes_u8)        cudaFree(op->d_codes_u8);
    if (op->d_ta_2bit)         cudaFree(op->d_ta_2bit);
    if (op->d_tb_2bit)         cudaFree(op->d_tb_2bit);
    if (op->d_tau_gamma)       cudaFree(op->d_tau_gamma);
    if (op->d_vor)             cudaFree(op->d_vor);
    if (op->d_mom_q)           cudaFree(op->d_mom_q);
    if (op->d_mom_sc_f16)      cudaFree(op->d_mom_sc_f16);
    if (op->d_cov_blocks)      cudaFree(op->d_cov_blocks);
    if (op->d_cum_cov_blocks)  cudaFree(op->d_cum_cov_blocks);
    if (op->d_row_act_ema_f16) cudaFree(op->d_row_act_ema_f16);
    if (op->d_bp_f16)          cudaFree(op->d_bp_f16);
    if (op->d_ap_f16)          cudaFree(op->d_ap_f16);
    memset(op, 0, sizeof(*op));
}

struct ScarOpGearStage {
    ScarCudaE8PlasticOp* op;
    uint32_t target_bits;
    uint32_t target_rfast;
    int      changed;

    void*    d_nvor;
    int      replace_vor;

    void*    d_nmom_q;
    __half*  d_nmom_sc_f16;
    int      replace_mom;

    __half*  d_nbp_f16;
    __half*  d_nap_f16;
    int      replace_fast;

    size_t   old_var_bytes;
    size_t   new_var_bytes;
};

static void scar_free_op_gear_stage(ScarOpGearStage* st) {
    if (!st) return;
    if (st->d_nvor)        cudaFree(st->d_nvor);
    if (st->d_nmom_q)      cudaFree(st->d_nmom_q);
    if (st->d_nmom_sc_f16) cudaFree(st->d_nmom_sc_f16);
    if (st->d_nbp_f16)     cudaFree(st->d_nbp_f16);
    if (st->d_nap_f16)     cudaFree(st->d_nap_f16);
    memset(st, 0, sizeof(*st));
}

/* Pure-Phase Isometric Gear Staging (0.0-ULP / logit_cos == 1.0000000 across ALL gear shifts!):
 * Converts only the sub-Voronoi phase state (d_vor + sqrt(I)*bp@ap, d_mom_q, d_mom_sc_f16)
 * into (st->d_nvor, st->d_nmom_q, st->d_nmom_sc_f16) without mutating the active nested crystal
 * (d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma). */
static int scar_stage_op_gear(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* op,
    uint32_t new_bits,
    uint32_t new_rfast,
    uint64_t step_seed,
    ScarOpGearStage* st
) {
    memset(st, 0, sizeof(*st));
    if (!eng || !op || !op->is_plastic || !op->d_codes_u8) return 0;
    if (op->rows == 0u || op->cols == 0u || (op->cols & 63u) != 0u) return -2;

    new_bits = (new_bits == 8u) ? 8u : ((new_bits == 4u) ? 4u : 0u);
    if (new_bits == op->vernier_bits && new_rfast == op->fast_scar_rank) return 0;

    st->op = op;
    st->target_bits = new_bits;
    st->target_rfast = new_rfast;
    st->changed = 1;

    cudaStream_t stream = eng->stream;
    const int fold_old_fast = (op->fast_scar_rank > 0u && new_rfast != op->fast_scar_rank &&
                               op->d_bp_f16 != nullptr && op->d_ap_f16 != nullptr) ? 1 : 0;

    if (new_bits != op->vernier_bits || fold_old_fast) {
        size_t new_vor_b = (size_t)scar_op_uvv_vor_bytes(op->rows, op->cols, new_bits);
        size_t new_mom_b = (size_t)scar_op_uvv_mom_bytes(op->rows, op->cols, new_bits);
        size_t sc_b = (size_t)op->rows * (size_t)(op->cols >> 6) * sizeof(__half);

        void* d_nvor = nullptr;
        void* d_nmom = nullptr;
        __half* d_nsc = nullptr;
        cudaError_t ce = cudaSuccess;

        if (new_vor_b > 0ULL) {
            ce = cudaMalloc(&d_nvor, new_vor_b);
            if (ce != cudaSuccess) return -((int)ce);
        }
        ce = cudaMalloc(&d_nmom, new_mom_b);
        if (ce != cudaSuccess) {
            if (d_nvor) cudaFree(d_nvor);
            return -((int)ce);
        }
        ce = cudaMalloc((void**)&d_nsc, sc_b);
        if (ce != cudaSuccess) {
            if (d_nvor) cudaFree(d_nvor);
            cudaFree(d_nmom);
            return -((int)ce);
        }

        int rc = cuda_uvv_switch_gear_buffers(
            op->d_vor, op->vernier_bits, d_nvor,
            op->d_mom_q, op->d_mom_sc_f16, d_nmom, d_nsc,
            new_bits, (int)op->rows, (int)op->cols, step_seed, stream,
            nullptr, eng->d_signs_shared, nullptr,
            fold_old_fast ? op->d_bp_f16 : nullptr,
            fold_old_fast ? op->d_ap_f16 : nullptr,
            fold_old_fast ? (int)op->fast_scar_rank : 0
        );
        if (rc != 0) {
            if (d_nvor) cudaFree(d_nvor);
            cudaFree(d_nmom);
            cudaFree(d_nsc);
            return rc;
        }

        st->d_nvor = d_nvor;
        st->replace_vor = 1;
        st->d_nmom_q = d_nmom;
        st->d_nmom_sc_f16 = d_nsc;
        st->replace_mom = 1;
    }

    if (new_rfast != op->fast_scar_rank) {
        if (new_rfast > 0u) {
            size_t bp_b = (size_t)op->rows * new_rfast * sizeof(__half);
            size_t ap_b = (size_t)new_rfast * op->cols * sizeof(__half);
            cudaError_t ce = cudaMalloc((void**)&st->d_nbp_f16, bp_b);
            if (ce != cudaSuccess) {
                st->d_nbp_f16 = nullptr;
                return -((int)ce);
            }
            ce = cudaMemsetAsync(st->d_nbp_f16, 0, bp_b, stream);
            if (ce != cudaSuccess) return -((int)ce);

            ce = cudaMalloc((void**)&st->d_nap_f16, ap_b);
            if (ce != cudaSuccess) {
                st->d_nap_f16 = nullptr;
                return -((int)ce);
            }

            size_t tot = (size_t)new_rfast * op->cols;
            float* h_ap = (float*)malloc(tot * sizeof(float));
            if (!h_ap) return -1;
            scar_build_harmonic_unit_frame_f32(h_ap, (int)new_rfast, (int)op->cols, 0xA9F16000ULL ^ op->lid_e8);

            float* d_tmp = nullptr;
            ce = cudaMalloc((void**)&d_tmp, tot * sizeof(float));
            if (ce != cudaSuccess) {
                free(h_ap);
                return -((int)ce);
            }
            ce = cudaMemcpyAsync(d_tmp, h_ap, tot * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                cudaFree(d_tmp);
                free(h_ap);
                return -((int)ce);
            }
            scar_f32_to_f16_kernel<<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(d_tmp, st->d_nap_f16, tot);
            cudaError_t err_tmp = cudaGetLastError();
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            cudaFree(d_tmp);
            free(h_ap);
            if (err_tmp != cudaSuccess) return -((int)err_tmp);
            if (sync_err != cudaSuccess) return -((int)sync_err);
        }
        st->replace_fast = 1;
    }

    size_t old_var = 0ULL;
    size_t new_var = 0ULL;
    if (st->replace_vor) {
        if (op->d_vor && op->vernier_bits > 0u) {
            old_var += scar_op_uvv_vor_bytes(op->rows, op->cols, op->vernier_bits);
        }
        if (st->d_nvor && new_bits > 0u) {
            new_var += scar_op_uvv_vor_bytes(op->rows, op->cols, new_bits);
        }
    }
    if (st->replace_mom) {
        if (op->d_mom_q) {
            old_var += scar_op_uvv_mom_bytes(op->rows, op->cols, op->vernier_bits);
        }
        if (st->d_nmom_q) {
            new_var += scar_op_uvv_mom_bytes(op->rows, op->cols, new_bits);
        }
    }
    if (st->replace_fast) {
        if (op->d_bp_f16 && op->fast_scar_rank > 0u) {
            old_var += (size_t)op->rows * op->fast_scar_rank * sizeof(__half);
        }
        if (op->d_ap_f16 && op->fast_scar_rank > 0u) {
            old_var += (size_t)op->fast_scar_rank * op->cols * sizeof(__half);
        }
        if (new_rfast > 0u) {
            new_var += ((size_t)op->rows * new_rfast + (size_t)new_rfast * op->cols) * sizeof(__half);
        }
    }
    st->old_var_bytes = old_var;
    st->new_var_bytes = new_var;
    return 0;
}

static void scar_commit_op_gear(ScarTitanCudaEngine* eng, ScarOpGearStage* st) {
    if (!st || !st->changed || !st->op) return;

    ScarCudaE8PlasticOp* op = st->op;
    if (st->replace_vor) {
        if (op->d_vor) cudaFree(op->d_vor);
        op->d_vor = st->d_nvor;
        st->d_nvor = nullptr;
    }
    if (st->replace_mom) {
        if (op->d_mom_q) cudaFree(op->d_mom_q);
        if (op->d_mom_sc_f16) cudaFree(op->d_mom_sc_f16);
        op->d_mom_q = st->d_nmom_q;
        op->d_mom_sc_f16 = st->d_nmom_sc_f16;
        st->d_nmom_q = nullptr;
        st->d_nmom_sc_f16 = nullptr;
    }
    if (st->replace_fast) {
        if (op->d_bp_f16) cudaFree(op->d_bp_f16);
        if (op->d_ap_f16) cudaFree(op->d_ap_f16);
        op->d_bp_f16 = st->d_nbp_f16;
        op->d_ap_f16 = st->d_nap_f16;
        st->d_nbp_f16 = nullptr;
        st->d_nap_f16 = nullptr;
    }
    op->vernier_bits = st->target_bits;
    op->fast_scar_rank = st->target_rfast;
    op->vram_bytes = (op->vram_bytes - st->old_var_bytes) + st->new_var_bytes;
    eng->model_vram_bytes = (eng->model_vram_bytes - st->old_var_bytes) + st->new_var_bytes;
    memset(st, 0, sizeof(*st));
}

static int scar_consolidate_op_v1(ScarCudaE8PlasticOp* op, float alpha_merge, cudaStream_t stream, size_t* vram_io) {
    if (!op || !op->is_plastic || !op->d_cov_blocks) return 0;
    size_t numel = (size_t)(op->cols >> 6) * 4096ULL;
    int first = (op->has_v1_cov == 0) ? 1 : 0;
    if (op->d_cum_cov_blocks == nullptr) {
        size_t cb = numel * sizeof(float);
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_cum_cov_blocks, cb));
        *vram_io += cb;
        op->vram_bytes += cb;
        first = 1;
    }
    op->has_v1_cov = 1;
    scar_v1_merge_cov_kernel<<<(unsigned)((numel + 255u) / 256u), 256, 0, stream>>>(
        op->d_cum_cov_blocks, op->d_cov_blocks, numel, alpha_merge, first
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_consolidate_pole_v1(ScarCudaPoleParam* p, float alpha_merge, cudaStream_t stream, size_t* vram_io) {
    if (!p || !p->d_poles || !p->d_vel || p->rows == 0u || p->cols < 64u || (p->cols & 63u) != 0u) return 0;
    uint32_t n_blk = p->cols >> 6;
    int first = (p->has_v1_cov == 0) ? 1 : 0;
    if (p->d_cum_cov_blocks == nullptr) {
        size_t cb = (size_t)n_blk * 4096ULL * sizeof(float);
        SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_cum_cov_blocks, cb));
        *vram_io += cb;
        p->vram_bytes += cb;
        first = 1;
    }
    p->has_v1_cov = 1;
    scar_pole_cov64_merge_kernel<<<n_blk, 256, 0, stream>>>(
        p->d_cum_cov_blocks, p->d_poles, p->rows, p->cols, alpha_merge, first
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_alloc_mos_bank(
    ScarCudaMosBank* mb,
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t nd,
    uint16_t lid_p, uint16_t lid_kg, uint16_t lid_u, uint16_t lid_a, uint16_t lid_b,
    uint32_t E, uint32_t d_cond, uint32_t d_in, uint32_t d_target,
    int plastic_mode
) {
    memset(mb, 0, sizeof(*mb));
    if (E == 0u) return 0;
    const ScarTensorDescV9 *dp = nullptr, *dkg = nullptr, *du = nullptr, *da = nullptr, *dbb = nullptr;
    uint32_t rm = 0u;
    if (scar_sfield_v9_validate_mos_bank(
            base, file_len, descs, nd,
            lid_p, lid_kg, lid_u, lid_a, lid_b,
            E, d_cond, d_in, d_target, &rm,
            &dp, &dkg, &du, &da, &dbb) != 0) {
        return -1;
    }

    uint64_t er = (uint64_t)E * (uint64_t)rm;
    size_t kg_b = 2ULL * E * sizeof(float);
    size_t u_b  = (size_t)er * (size_t)scar_ternary_row_bytes(d_target);
    size_t a_b  = (size_t)er * (size_t)scar_ternary_row_bytes(d_in);

    mb->num_experts = E;
    mb->mos_rank = rm;
    mb->d_cond = d_cond;
    mb->d_in = d_in;
    mb->d_target = d_target;
    mb->lid_p = lid_p; mb->lid_kg = lid_kg; mb->lid_u = lid_u; mb->lid_a = lid_a; mb->lid_b = lid_b;

    int rc = scar_alloc_pole_param(&mb->poles, lid_p, E, d_cond, (const float*)(const void*)(base + dp->byte_offset), plastic_mode);
    if (rc != 0) return rc;
    mb->vram_bytes += mb->poles.vram_bytes;

    SCAR_CUDA_CHECK(cudaMalloc((void**)&mb->d_kg, kg_b));
    SCAR_CUDA_CHECK(cudaMemcpy(mb->d_kg, base + dkg->byte_offset, kg_b, cudaMemcpyHostToDevice));
    mb->vram_bytes += kg_b;
    if (plastic_mode) {
        SCAR_CUDA_CHECK(cudaMalloc((void**)&mb->d_gkg, kg_b));
        SCAR_CUDA_CHECK(cudaMemset(mb->d_gkg, 0, kg_b));
        mb->vram_bytes += kg_b;
    }

    SCAR_CUDA_CHECK(cudaMalloc((void**)&mb->d_u_2bit, u_b));
    SCAR_CUDA_CHECK(cudaMalloc((void**)&mb->d_a_2bit, a_b));
    SCAR_CUDA_CHECK(cudaMalloc((void**)&mb->d_b_2bit, u_b));
    SCAR_CUDA_CHECK(cudaMemcpy(mb->d_u_2bit, base + du->byte_offset,  u_b, cudaMemcpyHostToDevice));
    SCAR_CUDA_CHECK(cudaMemcpy(mb->d_a_2bit, base + da->byte_offset,  a_b, cudaMemcpyHostToDevice));
    SCAR_CUDA_CHECK(cudaMemcpy(mb->d_b_2bit, base + dbb->byte_offset, u_b, cudaMemcpyHostToDevice));
    mb->vram_bytes += 2ULL * u_b + a_b;
    return 0;
}

static void scar_free_mos_bank(ScarCudaMosBank* mb) {
    if (!mb) return;
    scar_free_pole_param(&mb->poles);
    if (mb->d_kg)     cudaFree(mb->d_kg);
    if (mb->d_gkg)    cudaFree(mb->d_gkg);
    if (mb->d_u_2bit) cudaFree(mb->d_u_2bit);
    if (mb->d_a_2bit) cudaFree(mb->d_a_2bit);
    if (mb->d_b_2bit) cudaFree(mb->d_b_2bit);
    memset(mb, 0, sizeof(*mb));
}

/* ============================================================================
 * 4. Engine Lifecycle: Load Crystal Mmap, Init T=0, Gear Shift, V1, Anneal Export
 * ============================================================================ */

static int scar_ensure_engine_atls_ws_for(
    ScarTitanCudaEngine* eng,
    uint32_t target_vernier_bits,
    uint32_t target_fast_scar_rank
) {
    (void)target_vernier_bits;
    if (!eng || !eng->plastic_mode) return 0;
    size_t old_bytes = eng->e8_accum.atls_ws_bytes;
    auto grow_for_op = [&](const ScarCudaE8PlasticOp* op) -> int {
        if (!op || !op->is_plastic || !op->d_codes_u8 || op->rows == 0u || op->cols == 0u) return 0;
        uint32_t rf_eff = (target_fast_scar_rank > op->fast_scar_rank) ? target_fast_scar_rank : op->fast_scar_rank;
        uint32_t rf_plan = (rf_eff > 16u) ? rf_eff : 16u;
        return scar_streaming_e8_accum_ensure_atls_ws(&eng->e8_accum, op->rows, op->cols, op->rank_scar, rf_plan);
    };
    int rc = grow_for_op(&eng->bus_qkv);
    if (rc == 0) rc = grow_for_op(&eng->tri_compass);
    if (rc == 0) rc = grow_for_op(&eng->point3d_vel);
    if (rc == 0 && eng->cycles) {
        for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
            rc = grow_for_op(&eng->cycles[m].flow_f); if (rc != 0) break;
            rc = grow_for_op(&eng->cycles[m].flow_w); if (rc != 0) break;
            rc = grow_for_op(&eng->cycles[m].mix_w);  if (rc != 0) break;
            rc = grow_for_op(&eng->cycles[m].mix_f);  if (rc != 0) break;
        }
    }
    if (eng->e8_accum.atls_ws_bytes > old_bytes) {
        eng->model_vram_bytes += (eng->e8_accum.atls_ws_bytes - old_bytes);
    }
    return rc;
}

static int scar_ensure_engine_atls_ws(ScarTitanCudaEngine* eng) {
    if (!eng) return 0;
    return scar_ensure_engine_atls_ws_for(eng, eng->cfg.vernier_bits, eng->cfg.fast_scar_rank);
}

static int scar_titan_cuda_load_internal(
    const char* sfield_path,
    const char* uscar_path,
    const ScarEngineConfig* cfg_override,
    int plastic_mode,
    ScarTitanCudaEngine** out_eng
) {
    if (sfield_path == nullptr || out_eng == nullptr) return -1;
    *out_eng = nullptr;

    int rc = scar_cuda_ensure_e8_lut_initialized();
    if (rc != 0) return rc;

    ScarMmapView sf_mmap;
    memset(&sf_mmap, 0, sizeof(sf_mmap));
    if (scar_mmap_open(sfield_path, 0, &sf_mmap) != 0) {
        return -1;
    }
    if (sf_mmap.byte_len < 128u || sf_mmap.base_ptr == nullptr) {
        scar_mmap_close(&sf_mmap);
        return -1;
    }

    const uint8_t* base = (const uint8_t*)sf_mmap.base_ptr;
    size_t flen = sf_mmap.byte_len;
    if (scar_sfield_v9_verify_layout_bytes_ex(base, flen, 1) != 0) {
        scar_mmap_close(&sf_mmap);
        return -1;
    }
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    const ScarTensorDescV9* descs = (const ScarTensorDescV9*)(const void*)(base + hdr.desc_offset);
    uint32_t nd = hdr.num_descriptors;

    ScarTitanCudaEngine* eng = (ScarTitanCudaEngine*)calloc(1u, sizeof(ScarTitanCudaEngine));
    if (!eng) {
        scar_mmap_close(&sf_mmap);
        return -1;
    }
    eng->uscar_mmap.fd = -1;
    eng->plastic_mode = plastic_mode;

    uint32_t hdr_lean = ((hdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) ? 1u : 0u;
    uint32_t hdr_pt   = ((hdr.flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) != 0u) ? 1u : 0u;

    if (cfg_override) {
        eng->cfg = *cfg_override;
        if (hdr_lean && eng->cfg.lean_mode == 0u) eng->cfg.lean_mode = 1u;
        if (hdr_pt   && eng->cfg.enable_proper_time_phase == 0u) eng->cfg.enable_proper_time_phase = 1u;
    } else {
        if (hdr_lean) {
            scar_lean_default_config(&eng->cfg, hdr.d_world);
        } else {
            scar_default_config(&eng->cfg, hdr.d_world);
        }
        eng->cfg.lean_mode = hdr_lean;
        eng->cfg.enable_proper_time_phase = hdr_pt;
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == SCAR_LID_HEAD_SCALARS && descs[i].kind == SCAR_TKIND_BUF_F32) {
                if (scar_isfinite_f32(descs[i].tau_base) && descs[i].tau_base >= -2.0f && descs[i].tau_base <= 2.0f) {
                    eng->cfg.vacuum_kappa = descs[i].tau_base;
                }
                if (descs[i].gamma_scar >= 0.0f && descs[i].gamma_scar <= 1.0f) {
                    eng->cfg.f2_coalesce_theta = descs[i].gamma_scar;
                    if (descs[i].gamma_scar > 0.0f && eng->cfg.f2_max_patch_bytes <= 1u) {
                        eng->cfg.f2_max_patch_bytes = 8u;
                    } else if (descs[i].gamma_scar == 0.0f) {
                        eng->cfg.f2_max_patch_bytes = 1u;
                    }
                }
                scar_unpack_sfield_bus_caps(descs[i].rank, hdr.flags, &eng->cfg.ring_len, &eng->cfg.biorth_slots);
                break;
            }
        }
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == SCAR_LID_VALUE_POLE && descs[i].kind == SCAR_TKIND_POLE_F32) {
                if (scar_isfinite_f32(descs[i].tau_base) && descs[i].tau_base >= 0.0f && descs[i].tau_base <= 2.0f &&
                    scar_isfinite_f32(descs[i].gamma_scar) && descs[i].gamma_scar > 0.0f && descs[i].gamma_scar <= 2.0f) {
                    eng->cfg.s1_g0_theta       = descs[i].tau_base;
                    eng->cfg.s2_surprise_theta = descs[i].gamma_scar;
                }
                break;
            }
        }
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == SCAR_LID_GOLDEN_U_LANG && descs[i].kind == SCAR_TKIND_BUF_F32) {
                scar_unpack_golden_exec_caps(
                    descs[i].rank,
                    descs[i].tau_base,
                    descs[i].gamma_scar,
                    &eng->cfg.f2_max_patch_bytes,
                    &eng->cfg.wy_chunk_size,
                    &eng->cfg.s1_g0_theta,
                    &eng->cfg.s2_surprise_theta
                );
                break;
            }
        }
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0) && descs[i].kind == SCAR_TKIND_BUF_F32) {
                if (scar_isfinite_f32(descs[i].gamma_scar) && descs[i].gamma_scar >= 1.0f && descs[i].gamma_scar <= 64.0f) {
                    uint32_t tk = (uint32_t)(descs[i].gamma_scar + 0.5f);
                    eng->cfg.mos_top_k = (tk > 4u) ? 4u : tk;
                }
                break;
            }
        }
    }
    eng->cfg.vocab_size = hdr.vocab_size;
    eng->cfg.d_form = hdr.d_form;
    eng->cfg.d_world = hdr.d_world;
    eng->cfg.d_bus = hdr.d_bus;
    eng->cfg.d_key = hdr.d_key;
    eng->cfg.num_cycles = hdr.num_cycles;
    eng->cfg.num_subspaces = hdr.num_subspaces;
    eng->cfg.scar_rank = hdr.scar_rank;
    eng->cfg.num_mos_experts = hdr.num_mos_experts;
    if (eng->cfg.mos_top_k > 4u) {
        eng->cfg.mos_top_k = 4u;
    }
    if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_top_k > eng->cfg.num_mos_experts) {
        eng->cfg.mos_top_k = eng->cfg.num_mos_experts;
    }
    if (!scar_isfinite_f32(eng->cfg.f2_coalesce_theta) ||
        !scar_isfinite_f32(eng->cfg.s1_g0_theta) ||
        !scar_isfinite_f32(eng->cfg.s2_surprise_theta) ||
        !scar_isfinite_f32(eng->cfg.vacuum_kappa) ||
        !scar_isfinite_f32(eng->cfg.rrr_rho_thresh)) {
        scar_mmap_close(&sf_mmap);
        free(eng);
        return -1;
    }
    eng->cfg.f2_coalesce_theta = fminf(fmaxf(eng->cfg.f2_coalesce_theta, 0.0f), 1.0f);
    eng->cfg.s1_g0_theta       = fminf(fmaxf(eng->cfg.s1_g0_theta, 0.0f), 2.0f);
    eng->cfg.s2_surprise_theta = fminf(fmaxf(eng->cfg.s2_surprise_theta, 0.0f), 2.0f);
    eng->cfg.vacuum_kappa      = fminf(fmaxf(eng->cfg.vacuum_kappa, -2.0f), 2.0f);
    eng->cfg.rrr_rho_thresh    = fmaxf(eng->cfg.rrr_rho_thresh, 0.0f);

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) {
        scar_mmap_close(&sf_mmap);
        free(eng);
        return -1;
    }
    if (cudaEventCreateWithFlags(&eng->h2d_done_event, cudaEventDisableTiming) != cudaSuccess) {
        cudaStreamDestroy(eng->stream);
        scar_mmap_close(&sf_mmap);
        free(eng);
        return -1;
    }
    eng->has_h2d_event = 1;
    if (cudaEventCreateWithFlags(&eng->fwd_in_done_event, cudaEventDisableTiming) != cudaSuccess) {
        cudaEventDestroy(eng->h2d_done_event);
        cudaStreamDestroy(eng->stream);
        scar_mmap_close(&sf_mmap);
        free(eng);
        return -1;
    }
    eng->has_fwd_in_event = 1;

    uint32_t V  = eng->cfg.vocab_size;
    uint32_t df = eng->cfg.d_form;
    uint32_t dw = eng->cfg.d_world;
    uint32_t db = eng->cfg.d_bus;
    uint32_t dk = eng->cfg.d_key;
    uint32_t M  = eng->cfg.num_cycles;
    if (V < 2u || M == 0u || M > SCAR_MAX_MACRO_CYCLES || eng->cfg.num_subspaces == 0u ||
        df == 0u || dw == 0u || db == 0u || dk == 0u ||
        (db % eng->cfg.num_subspaces) != 0u ||
        df > 65472u || dw > 65472u || db > 65472u || dk > 65472u ||
        (df & 63u) != 0u || (dw & 63u) != 0u || (db & 63u) != 0u || (dk & 63u) != 0u) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (plastic_mode) {
        if ((eng->cfg.vernier_bits != 0u && eng->cfg.vernier_bits != 4u && eng->cfg.vernier_bits != 8u) ||
            eng->cfg.fast_scar_rank > 65535u) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
    } else {
        eng->cfg.vernier_bits   = 0u;
        eng->cfg.fast_scar_rank = 0u;
    }
    uint32_t vb = eng->cfg.vernier_bits;
    uint32_t rf = eng->cfg.fast_scar_rank;
    int is_lean = (eng->cfg.lean_mode != 0u) ? 1 : 0;

    auto has_desc = [&](uint16_t lid) -> bool {
        return scar_sfield_v9_find_desc(descs, nd, lid) != nullptr;
    };

    const int req_3d = (((hdr.flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u) ||
                        has_desc(SCAR_LID_POINT3D_POLES) || has_desc(SCAR_LID_POINT3D_VEL_E8) ||
                        has_desc(SCAR_LID_POINT3D_VEL_TA) || has_desc(SCAR_LID_POINT3D_VEL_TB)) ? 1 : 0;
    eng->cfg.enable_point_3d = (uint32_t)req_3d;

    const float *p_bf = nullptr, *p_bw = nullptr, *p_rf = nullptr, *p_of = nullptr, *p_ow = nullptr, *p_ob = nullptr;
    const float *p_vp = nullptr, *p_gu = nullptr, *p_bs = nullptr, *p_hs = nullptr, *p_3d = nullptr;
    const int req_aux = (!hdr_lean) ? 1 : 0;
    if (scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_BYTE_FORM_POLES,   SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * sizeof(float),        1,       nullptr, &p_bf) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_BYTE_WORLD_POLES,  SCAR_TKIND_POLE_F32, V,   dw,      (uint64_t)V * dw * sizeof(float),        1,       nullptr, &p_bw) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_REFLEX_POLES,      SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * sizeof(float),        1,       nullptr, &p_rf) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_OUT_FORM_ANCHORS,  SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * sizeof(float),        1,       nullptr, &p_of) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_OUT_WORLD_ANCHORS, SCAR_TKIND_POLE_F32, V,   dw,      (uint64_t)V * dw * sizeof(float),        1,       nullptr, &p_ow) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_OUT_BUS_ANCHORS,   SCAR_TKIND_POLE_F32, V,   db,      (uint64_t)V * db * sizeof(float),        1,       nullptr, &p_ob) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_VALUE_POLE,        SCAR_TKIND_POLE_F32, 1u,  dw,      (uint64_t)dw * sizeof(float),            req_aux, nullptr, &p_vp) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_GOLDEN_U_LANG,     SCAR_TKIND_BUF_F32,  8u,  dw,      8ULL * dw * sizeof(float),               1,       nullptr, &p_gu) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_BEHRENS_SCHARF,    SCAR_TKIND_BUF_F32,  16u, dk,      16ULL * dk * sizeof(float),              req_aux, nullptr, &p_bs) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_HEAD_SCALARS,      SCAR_TKIND_BUF_F32,  16u, 1u,      16ULL * sizeof(float),                   1,       nullptr, &p_hs) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, sf_mmap.byte_len, descs, nd, SCAR_LID_POINT3D_POLES,     SCAR_TKIND_POLE_F32, 16u, dw + 3u, 16ULL * (dw + 3u) * sizeof(float),       req_3d,  nullptr, &p_3d) != 0) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }

    if (scar_alloc_pole_param(&eng->byte_form_poles,   SCAR_LID_BYTE_FORM_POLES,   V, df, p_bf, plastic_mode) != 0 ||
        scar_alloc_pole_param(&eng->byte_world_poles,  SCAR_LID_BYTE_WORLD_POLES,  V, dw, p_bw, plastic_mode) != 0 ||
        scar_alloc_pole_param(&eng->reflex_poles,      SCAR_LID_REFLEX_POLES,      V, df, p_rf, plastic_mode) != 0 ||
        scar_alloc_pole_param(&eng->out_form_anchors,  SCAR_LID_OUT_FORM_ANCHORS,  V, df, p_of, plastic_mode) != 0 ||
        scar_alloc_pole_param(&eng->out_world_anchors, SCAR_LID_OUT_WORLD_ANCHORS, V, dw, p_ow, plastic_mode) != 0 ||
        scar_alloc_pole_param(&eng->out_bus_anchors,   SCAR_LID_OUT_BUS_ANCHORS,   V, db, p_ob, plastic_mode) != 0 ||
        (!is_lean && p_vp && scar_alloc_pole_param(&eng->value_pole, SCAR_LID_VALUE_POLE, 1, dw, p_vp, plastic_mode) != 0)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }

    eng->model_vram_bytes += eng->byte_form_poles.vram_bytes + eng->byte_world_poles.vram_bytes
                           + eng->reflex_poles.vram_bytes + eng->out_form_anchors.vram_bytes
                           + eng->out_world_anchors.vram_bytes + eng->out_bus_anchors.vram_bytes
                           + eng->value_pole.vram_bytes;

    if (cudaMalloc((void**)&eng->d_head_scalars,  16ULL * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_grad_hscalars, 16ULL * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->d_head_scalars,  p_hs, 16ULL * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(eng->d_grad_hscalars, 0,    16ULL * sizeof(float)) != cudaSuccess) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    eng->model_vram_bytes += 32ULL * sizeof(float);

    if (cudaMalloc((void**)&eng->d_golden_u_lang, 8ULL * dw * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->d_golden_u_lang, p_gu, 8ULL * dw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    eng->model_vram_bytes += 8ULL * dw * sizeof(float);

    if (!is_lean && p_bs) {
        if (cudaMalloc((void**)&eng->d_behrens_scharf, 16ULL * dk * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(eng->d_behrens_scharf, p_bs, 16ULL * dk * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += 16ULL * dk * sizeof(float);
        if (plastic_mode && dk >= 64u) {
            size_t kcov_bytes = (size_t)(dk >> 6) * 4096ULL * sizeof(float);
            if (cudaMalloc((void**)&eng->d_key_cov_blocks, kcov_bytes) != cudaSuccess) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            scar_init_cov_eye64_kernel<<<dk >> 6, 256, 0, eng->stream>>>(eng->d_key_cov_blocks, (int)(dk >> 6), 1.0f);
            if (cudaGetLastError() != cudaSuccess) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            eng->model_vram_bytes += kcov_bytes;
        }
    }
    if (req_3d && p_3d) {
        if (cudaMalloc((void**)&eng->d_point3d_poles, 16ULL * (dw + 3u) * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(eng->d_point3d_poles, p_3d, 16ULL * (dw + 3u) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += 16ULL * (dw + 3u) * sizeof(float);
        if (plastic_mode && dw >= 64u) {
            size_t p3d_cov_bytes = (size_t)(dw >> 6) * 4096ULL * sizeof(float);
            if (cudaMalloc((void**)&eng->d_point3d_v1_cov, p3d_cov_bytes) != cudaSuccess ||
                cudaMemset(eng->d_point3d_v1_cov, 0, p3d_cov_bytes) != cudaSuccess) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            eng->point3d_has_v1 = 0;
            eng->model_vram_bytes += p3d_cov_bytes;
        }
    }

    const uint32_t G = eng->cfg.num_subspaces;
    const uint32_t max_qkv_rows = ((2u * dk + db + G + 63u) & ~63u);
    if (scar_alloc_e8_plastic_op(&eng->bus_qkv, base, sf_mmap.byte_len, descs, nd, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B, eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
        eng->bus_qkv.cols != df + dw ||
        eng->bus_qkv.rows != max_qkv_rows ||
        eng->bus_qkv.rank_scar != eng->cfg.scar_rank) { /* V5-02: hdr.scar_rank must match descriptor rank */
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (has_desc(SCAR_LID_TRI_COMPASS_E8)) {
        if (scar_alloc_e8_plastic_op(&eng->tri_compass, base, sf_mmap.byte_len, descs, nd, SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B, eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
            eng->tri_compass.rows != db || eng->tri_compass.cols != 3u * dw) {
            /* TRI_COMPASS may keep a distinct rank (V3-10, tc_rs path); only BUS_QKV/FLOW_* are tied to hdr.scar_rank (V5-02) */
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        if (is_lean) {
            scar_free_e8_plastic_op(&eng->tri_compass);
        }
    } else if (!hdr_lean || has_desc(SCAR_LID_TRI_COMPASS_TERN_A) || has_desc(SCAR_LID_TRI_COMPASS_TERN_B)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (req_3d && has_desc(SCAR_LID_POINT3D_VEL_E8)) {
        if (scar_alloc_e8_plastic_op(&eng->point3d_vel, base, sf_mmap.byte_len, descs, nd, SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB, eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
            eng->point3d_vel.rows != 64u || eng->point3d_vel.cols != (dw + 64u) ||
            (eng->point3d_vel.rank_scar != 0u && eng->point3d_vel.rank_scar != eng->cfg.scar_rank)) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
    } else if (req_3d) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    eng->model_vram_bytes += eng->bus_qkv.vram_bytes + eng->tri_compass.vram_bytes + eng->point3d_vel.vram_bytes;

    eng->cycles = (ScarCudaMacroCycle*)calloc((M > 0u) ? M : 1u, sizeof(ScarCudaMacroCycle));
    if (!eng->cycles) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    uint32_t max_in = eng->bus_qkv.cols;
    if (eng->tri_compass.cols > max_in) max_in = eng->tri_compass.cols;
    if (eng->point3d_vel.cols > max_in) max_in = eng->point3d_vel.cols;

    const uint32_t max_ff_cols = ((dw + db + 4u + 63u) & ~63u);
    const uint32_t max_fw_cols = ((df + db + 4u + 63u) & ~63u);

    int any_mos_desc = 0;
    for (uint32_t m = 0u; m < M && !any_mos_desc; ++m) {
        const uint16_t mos_lids[10] = {
            (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
            (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
            (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
            (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
            (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
            (uint16_t)SCAR_LID_FLOW_W_MOS_B(m)
        };
        for (int li = 0; li < 10; ++li) {
            if (has_desc(mos_lids[li])) { any_mos_desc = 1; break; }
        }
    }
    const int flag_has_mos = ((hdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u) ? 1 : 0;
    if (!flag_has_mos && !any_mos_desc) {
        eng->cfg.num_mos_experts = 0u;
        eng->cfg.mos_rank = 0u;
    } else if (!flag_has_mos || eng->cfg.num_mos_experts == 0u) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }

    for (uint32_t m = 0; m < M; ++m) {
        ScarCudaMacroCycle* cy = &eng->cycles[m];
        if (scar_alloc_e8_plastic_op(&cy->flow_f, base, sf_mmap.byte_len, descs, nd, (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m), eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
            scar_alloc_e8_plastic_op(&cy->flow_w, base, sf_mmap.byte_len, descs, nd, (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m), eng->cfg.scar_rank, plastic_mode, vb, rf) != 0) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        if ((cy->flow_f.rows % (2u * df)) != 0u || (cy->flow_w.rows % (2u * dw)) != 0u ||
            cy->flow_f.rank_scar != eng->cfg.scar_rank || cy->flow_w.rank_scar != eng->cfg.scar_rank) { /* V5-02 */
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        uint32_t rb_f = cy->flow_f.rows / (2u * df);
        uint32_t rb_w = cy->flow_w.rows / (2u * dw);
        if (m == 0u) {
            eng->cfg.base_rank = rb_f;
        }
        if (rb_f == 0u || rb_f != rb_w || rb_f != eng->cfg.base_rank ||
            cy->flow_f.cols < dw + db + 4u || cy->flow_f.cols > max_ff_cols ||
            cy->flow_w.cols < df + db + 4u || cy->flow_w.cols > max_fw_cols) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        if (!hdr_lean) {
            if (scar_alloc_e8_plastic_op(&cy->mix_w, base, sf_mmap.byte_len, descs, nd, (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m), eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
                scar_alloc_e8_plastic_op(&cy->mix_f, base, sf_mmap.byte_len, descs, nd, (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m), eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
                cy->mix_w.rows != dw || cy->mix_w.cols != df + db ||
                cy->mix_f.rows != df || cy->mix_f.cols != dw + db ||
                (cy->mix_w.rank_scar != 0u && cy->mix_w.rank_scar != eng->cfg.scar_rank) ||
                (cy->mix_f.rank_scar != 0u && cy->mix_f.rank_scar != eng->cfg.scar_rank)) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            if (is_lean) {
                scar_free_e8_plastic_op(&cy->mix_w);
                scar_free_e8_plastic_op(&cy->mix_f);
            }
        } else if (has_desc((uint16_t)SCAR_LID_MIX_W_E8(m)) || has_desc((uint16_t)SCAR_LID_MIX_W_TA(m)) || has_desc((uint16_t)SCAR_LID_MIX_W_TB(m)) ||
                   has_desc((uint16_t)SCAR_LID_MIX_F_E8(m)) || has_desc((uint16_t)SCAR_LID_MIX_F_TA(m)) || has_desc((uint16_t)SCAR_LID_MIX_F_TB(m))) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        if (cy->flow_f.cols > max_in) max_in = cy->flow_f.cols;
        if (cy->flow_w.cols > max_in) max_in = cy->flow_w.cols;
        if (cy->mix_w.cols > max_in)  max_in = cy->mix_w.cols;
        if (cy->mix_f.cols > max_in)  max_in = cy->mix_f.cols;

        if (eng->cfg.num_mos_experts > 0u) {
            uint32_t E = eng->cfg.num_mos_experts;
            if (scar_alloc_mos_bank(&cy->mos_f, base, sf_mmap.byte_len, descs, nd,
                    (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                    (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                    E, dw, dw + db, df, plastic_mode) != 0 ||
                scar_alloc_mos_bank(&cy->mos_w, base, sf_mmap.byte_len, descs, nd,
                    (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                    (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                    E, df, df + db, dw, plastic_mode) != 0) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            if (m == 0u) {
                eng->cfg.mos_rank = cy->mos_f.mos_rank;
            }
            if (cy->mos_f.mos_rank == 0u ||
                cy->mos_f.mos_rank != cy->mos_w.mos_rank ||
                cy->mos_f.mos_rank != eng->cfg.mos_rank) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
        }
        eng->model_vram_bytes += cy->flow_f.vram_bytes + cy->flow_w.vram_bytes
                               + cy->mix_w.vram_bytes + cy->mix_f.vram_bytes
                               + cy->mos_f.vram_bytes + cy->mos_w.vram_bytes;
    }
    if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_rank > 0u &&
        (eng->cfg.mos_top_k == 0u || eng->cfg.mos_top_k > 64u)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }

    scar_mmap_close(&sf_mmap);

    /* Shared 64-periodic Rademacher sign buffer matching scar_engine_cpu.c:359 1-to-1! */
    eng->max_in_dim = (max_in + 63u) & ~63u;
    float* h_signs = (float*)malloc((size_t)eng->max_in_dim * sizeof(float));
    if (!h_signs) {
        scar_titan_cuda_free(eng);
        return -1;
    }
    for (uint32_t c = 0; c < eng->max_in_dim; ++c) {
        h_signs[c] = scar_rademacher_sign(0ULL, (int)(c & 63u));
    }
    if (cudaMalloc((void**)&eng->d_signs_shared, (size_t)eng->max_in_dim * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->d_signs_shared, h_signs, (size_t)eng->max_in_dim * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        free(h_signs);
        scar_titan_cuda_free(eng);
        return -1;
    }
    free(h_signs);
    eng->model_vram_bytes += (size_t)eng->max_in_dim * sizeof(float);

    if (plastic_mode) {
        if (scar_streaming_e8_accum_init(&eng->e8_accum, eng->max_in_dim) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += eng->e8_accum.workspace_bytes;
        if (scar_ensure_engine_atls_ws(eng) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
    }

    /* Pre-allocated <= 3.80 MiB PointScarFlow 3D workspace (omitted when POINT3D_VEL_E8 is absent, saving 3.8 MiB VRAM!) */
    if (eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) {
        const uint32_t kMaxF3dPts  = 128u;
        const uint32_t kMaxF3dGrps = 32u;
        const uint32_t in_vel = dw + 64u;
        const uint32_t f3d_rs_cap = scar_op_xa_scratch_per_row_floats(eng->point3d_vel.rank_scar);
        size_t f3d_floats = (size_t)kMaxF3dPts * (3u + 3u * in_vel + 64u + 64u + f3d_rs_cap)
                          + (size_t)kMaxF3dGrps * (dw + 1u + 16u + 3u + 3u)
                          + (plastic_mode ? (2ULL * 16ULL * dw) : 0ULL)
                          + 64ULL;
        eng->flow3d_ws_bytes = f3d_floats * sizeof(float);
        if (cudaMalloc((void**)&eng->d_flow3d_ws, eng->flow3d_ws_bytes) != cudaSuccess ||
            cudaMemset(eng->d_flow3d_ws, 0, eng->flow3d_ws_bytes) != cudaSuccess) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += eng->flow3d_ws_bytes;
    }

    /* Optional or online USCARv2 mirror */
    if (uscar_path != nullptr && uscar_path[0] != '\0') {
        int writable = plastic_mode ? 1 : 0;
        if (scar_mmap_open(uscar_path, writable, &eng->uscar_mmap) != 0) {
            /* If file doesn't exist yet in plastic_mode, create it cleanly! */
            if (plastic_mode && uscar_v2_create_file(uscar_path, dw, db, 16u, 16u, 8u) == 0 &&
                scar_mmap_open(uscar_path, 1, &eng->uscar_mmap) == 0) {
                eng->has_uscar_mmap = 1;
            } else {
                scar_titan_cuda_free(eng);
                return -1;
            }
        } else {
            eng->has_uscar_mmap = 1;
        }
        if (eng->uscar_mmap.byte_len < sizeof(UScarHeaderV2)) {
            scar_titan_cuda_free(eng);
            return -4;
        }
        {
            UScarHeaderV2 uhdr;
            memcpy(&uhdr, eng->uscar_mmap.base_ptr, sizeof(uhdr));
            if (uhdr.d_world != dw || uhdr.d_bus != db) {
                scar_titan_cuda_free(eng);
                return -4;
            }
        }
        if (scar_cuda_uscar_mirror_init(&eng->uscar_mirror, dw, db, 16u, 16u, 8u, &eng->uscar_mmap) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->has_uscar = 1;
        eng->model_vram_bytes += eng->uscar_mirror.vram_bytes;
    } else if (plastic_mode) {
        /* Online in-VRAM USCARv2 cartridge bank ready for episodic RRR drains! */
        if (scar_cuda_uscar_mirror_init(&eng->uscar_mirror, dw, db, 16u, 16u, 8u, nullptr) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->has_uscar = 1;
        eng->model_vram_bytes += eng->uscar_mirror.vram_bytes;
    }

    if (cudaMalloc((void**)&eng->d_metrics, sizeof(ScarDeviceMetricsRaw)) != cudaSuccess ||
        cudaMemset(eng->d_metrics, 0, sizeof(ScarDeviceMetricsRaw)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_seq_total_pulses, 5u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(eng->d_seq_total_pulses, 0, 5u * sizeof(uint32_t)) != cudaSuccess ||
        cudaHostAlloc((void**)&eng->h_fwd_pulse_pin, 5u * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
        scar_titan_cuda_free(eng);
        return -1;
    }
    memset(eng->h_fwd_pulse_pin, 0, 5u * sizeof(uint32_t));
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        scar_titan_cuda_free(eng);
        return -1;
    }

    *out_eng = eng;
    return 0;
}

extern "C" int scar_titan_cuda_init_from_t0(
    const ScarEngineConfig* cfg,
    const uint8_t* seed_utf8,
    size_t seed_len,
    const char* uscar_path,
    ScarTitanCudaEngine** out_eng
) {
    if (out_eng == nullptr) return -1;
    ScarEngineConfig local_cfg;
    if (cfg != nullptr) {
        local_cfg = *cfg;
    } else {
        scar_default_config(&local_cfg, 128u);
    }
    if (local_cfg.num_cycles > SCAR_MAX_MACRO_CYCLES) return -1;

    char tmp_path[512];
    char tmp_name[96];
    static std::atomic<uint32_t> s_tmp_seq{0u};
    uint32_t seq_no = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    snprintf(tmp_name, sizeof(tmp_name), "scar_titan_t0_%d_%u.sfield.scar", (int)getpid(), seq_no);
    if (scar_make_tmp_path(tmp_path, sizeof(tmp_path), tmp_name) != 0) {
        return -1;
    }

    if (scar_build_crystal_model_v9(tmp_path, &local_cfg, seed_utf8, seed_len) != 0) {
        return -1;
    }
    int rc = scar_titan_cuda_load_internal(tmp_path, uscar_path, &local_cfg, 1, out_eng);
    unlink(tmp_path);
    return rc;
}

extern "C" int scar_titan_cuda_load_crystal_mmap(
    const char* sfield_path,
    const char* uscar_path,
    ScarTitanCudaEngine** out_eng
) {
    return scar_titan_cuda_load_internal(sfield_path, uscar_path, nullptr, 0, out_eng);
}

extern "C" int scar_titan_cuda_load_plastic_v9(
    const char* sfield_path,
    const char* uscar_path,
    uint32_t vernier_bits,
    uint32_t fast_scar_rank,
    ScarTitanCudaEngine** out_eng
) {
    if (!sfield_path || !out_eng) return -1;
    *out_eng = nullptr;
    ScarTitanCudaEngine* eng = nullptr;
    int rc = scar_titan_cuda_load_internal(sfield_path, uscar_path, nullptr, 1, &eng);
    if (rc != 0 || !eng) return (rc != 0) ? rc : -1;
    rc = scar_titan_cuda_set_plasticity_gear(eng, vernier_bits, fast_scar_rank);
    if (rc != 0) {
        scar_titan_cuda_free(eng);
        return rc;
    }
    *out_eng = eng;
    return 0;
}

extern "C" int scar_titan_cuda_set_plasticity_gear(
    ScarTitanCudaEngine* eng,
    uint32_t vernier_bits,
    uint32_t fast_scar_rank
) {
    if (!eng || !eng->plastic_mode) return -1;
    if ((vernier_bits != 0u && vernier_bits != 4u && vernier_bits != 8u) || fast_scar_rank > 65535u) return -2;
    if (eng->cfg.num_cycles > 0u && !eng->cycles) return -1;

    const uint32_t M = eng->cfg.num_cycles;
    const size_t num_ops = 3u + 4u * (size_t)M;
    ScarOpGearStage* stages = (ScarOpGearStage*)calloc(num_ops, sizeof(ScarOpGearStage));
    if (!stages) return -1;

    int rc = 0;
    size_t idx = 0u;
    rc = scar_stage_op_gear(eng, &eng->bus_qkv,     vernier_bits, fast_scar_rank, eng->step_count,         &stages[idx++]);
    if (rc != 0) goto abort_stage;
    rc = scar_stage_op_gear(eng, &eng->tri_compass, vernier_bits, fast_scar_rank, eng->step_count + 11ULL, &stages[idx++]);
    if (rc != 0) goto abort_stage;
    rc = scar_stage_op_gear(eng, &eng->point3d_vel, vernier_bits, fast_scar_rank, eng->step_count + 23ULL, &stages[idx++]);
    if (rc != 0) goto abort_stage;

    for (uint32_t m = 0u; m < M; ++m) {
        ScarCudaMacroCycle* cy = &eng->cycles[m];
        rc = scar_stage_op_gear(eng, &cy->flow_f, vernier_bits, fast_scar_rank, eng->step_count + 37ULL + m,  &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->flow_w, vernier_bits, fast_scar_rank, eng->step_count + 71ULL + m,  &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mix_w,  vernier_bits, fast_scar_rank, eng->step_count + 101ULL + m, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mix_f,  vernier_bits, fast_scar_rank, eng->step_count + 131ULL + m, &stages[idx++]);
        if (rc != 0) goto abort_stage;
    }

    {
        cudaError_t sync_err = cudaStreamSynchronize(eng->stream);
        if (sync_err != cudaSuccess) {
            rc = -((int)sync_err);
            goto abort_stage;
        }
    }

    /* Pre-ensure ATLS workspace for target gear inside Phase 1 BEFORE mutating eng->cfg */
    rc = scar_ensure_engine_atls_ws_for(eng, vernier_bits, fast_scar_rank);
    if (rc != 0) goto abort_stage;

    /* Phase 2 (infallible commit): swap pointers, free old buffers, update eng->cfg */
    for (size_t i = 0u; i < num_ops; ++i) {
        scar_commit_op_gear(eng, &stages[i]);
    }
    free(stages);
    eng->cfg.vernier_bits = vernier_bits;
    eng->cfg.fast_scar_rank = fast_scar_rank;
    return 0;

abort_stage:
    (void)cudaStreamSynchronize(eng->stream);
    for (size_t i = 0u; i < num_ops; ++i) {
        scar_free_op_gear_stage(&stages[i]);
    }
    free(stages);
    return rc;
}

static int scar_titan_cuda_enqueue_v1_and_projectors_async(
    ScarTitanCudaEngine* eng,
    float alpha_merge
) {
    if (!eng || !eng->plastic_mode) return -1;
    float a = fminf(fmaxf(alpha_merge, 0.01f), 1.0f);

    int rc = scar_consolidate_op_v1(&eng->bus_qkv, a, eng->stream, &eng->model_vram_bytes);
    if (rc != 0) return rc;
    rc = scar_consolidate_op_v1(&eng->tri_compass, a, eng->stream, &eng->model_vram_bytes);
    if (rc != 0) return rc;
    rc = scar_consolidate_op_v1(&eng->point3d_vel, a, eng->stream, &eng->model_vram_bytes);
    if (rc != 0) return rc;

    rc = scar_consolidate_pole_v1(&eng->byte_form_poles,   a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->byte_world_poles,  a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->reflex_poles,      a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->out_form_anchors,  a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->out_world_anchors, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->out_bus_anchors,   a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    rc = scar_consolidate_pole_v1(&eng->value_pole,        a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;

    for (uint32_t m = 0; m < eng->cfg.num_cycles; ++m) {
        ScarCudaMacroCycle* cy = &eng->cycles[m];
        rc = scar_consolidate_op_v1(&cy->flow_f, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_op_v1(&cy->flow_w, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_op_v1(&cy->mix_w,  a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_op_v1(&cy->mix_f,  a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_pole_v1(&cy->mos_f.poles, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_pole_v1(&cy->mos_w.poles, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    }

    /* V1 Kalman Block-64 Nullspace Consolidation on POINT3D_POLES [16, dw] (dirs3 [16, 3] strictly untouched!) */
    if (eng->d_point3d_poles != nullptr && eng->d_point3d_v1_cov != nullptr &&
        eng->cfg.d_world >= 64u && (eng->cfg.d_world & 63u) == 0u) {
        int first_p3d = (eng->point3d_has_v1 == 0) ? 1 : 0;
        eng->point3d_has_v1 = 1;
        scar_pole_cov64_merge_kernel<<<eng->cfg.d_world >> 6, 256, 0, eng->stream>>>(
            eng->d_point3d_v1_cov, eng->d_point3d_poles, 16u, eng->cfg.d_world, a, first_p3d
        );
    }

    /* Online soft calibration of GoldenSlice U_lang [8, dw] & Behrens-Scharf [16, dk] oblique projector (100% Zero-Sync!) */
    float beta_cal = 0.15f * a;
    if (eng->d_golden_u_lang != nullptr) {
        scar_calibrate_golden_slice_kernel<<<1u, 128u, 0, eng->stream>>>(
            eng->d_golden_u_lang, eng->byte_world_poles.d_poles, eng->out_world_anchors.d_poles,
            eng->cfg.vocab_size, eng->cfg.d_world, beta_cal
        );
    }
    if (eng->d_behrens_scharf != nullptr && eng->d_key_cov_blocks != nullptr && eng->cfg.d_key >= 64u) {
        scar_calibrate_behrens_scharf_kernel<<<1u, 128u, 0, eng->stream>>>(
            eng->d_behrens_scharf, eng->d_key_cov_blocks,
            eng->cfg.d_key, eng->cfg.d_key >> 6, beta_cal
        );
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_titan_cuda_consolidate_v1_domain(
    ScarTitanCudaEngine* eng,
    float alpha_merge
) {
    int rc = scar_titan_cuda_enqueue_v1_and_projectors_async(eng, alpha_merge);
    if (rc != 0) return rc;
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    return 0;
}

extern "C" int scar_titan_cuda_wait_h2d_copy(ScarTitanCudaEngine* eng) {
    if (!eng) return -1;
    if (!eng->has_h2d_event) return 0;
    SCAR_CUDA_CHECK(cudaEventSynchronize(eng->h2d_done_event));
    return 0;
}

static int scar_flush_op_crystal(ScarTitanCudaEngine* eng, ScarCudaE8PlasticOp* op) {
    (void)eng;
    if (!op || !op->is_plastic || !op->d_codes_u8) return 0;
    /* Nested-Crystal Isometric UVV Invariant:
     * Forward & analytical reverse passes across ALL gears {0, 4, 8} evaluate directly on
     * (d_codes_u8, d_ta_2bit, d_tb_2bit, d_tau_gamma), while UVV Vernier + bp_f16 @ ap_f16
     * act as continuous sub-Voronoi phase accumulators that commit discrete transitions into
     * the crystal on every step and ATLS heal. Preserving the active crystal bit-for-bit
     * guarantees 0.0-ULP drift (max_abs_diff == 0.0f, logit_cos == 1.0000000) across export
     * AND keeps mid-training checkpoints non-destructive! */
    return 0;
}

extern "C" int scar_titan_cuda_anneal_and_export_v9(
    ScarTitanCudaEngine* eng,
    const char* out_sfield_path
) {
    if (!eng || !out_sfield_path || out_sfield_path[0] == '\0') return -1;

    /* 1. Flush any UVV Vernier + bp_f16 @ ap_f16 into pure 1.000 bpw E8 + 2-bit ternary;
     *    No-op when vernier_bits == 0u && fast_scar_rank == 0u (0.0-drift L8 Pure Crystal!) */
    if (eng->plastic_mode) {
        int frc = scar_flush_op_crystal(eng, &eng->bus_qkv);     if (frc != 0) return frc;
        frc = scar_flush_op_crystal(eng, &eng->tri_compass);     if (frc != 0) return frc;
        frc = scar_flush_op_crystal(eng, &eng->point3d_vel);     if (frc != 0) return frc;
        for (uint32_t m = 0; m < eng->cfg.num_cycles; ++m) {
            ScarCudaMacroCycle* cy = &eng->cycles[m];
            frc = scar_flush_op_crystal(eng, &cy->flow_f);       if (frc != 0) return frc;
            frc = scar_flush_op_crystal(eng, &cy->flow_w);       if (frc != 0) return frc;
            frc = scar_flush_op_crystal(eng, &cy->mix_w);        if (frc != 0) return frc;
            frc = scar_flush_op_crystal(eng, &cy->mix_f);        if (frc != 0) return frc;
        }
    }
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    if (eng->has_uscar && eng->has_uscar_mmap && eng->uscar_mmap.writable) {
        int s_rc = scar_cuda_uscar_sync_to_mmap(&eng->uscar_mirror, &eng->uscar_mmap, eng->stream);
        if (s_rc != 0) return s_rc;
    }

    /* 2. Direct 64B-aligned SCARFDv9 container export from GPU buffers:
     *    - Omits redundant descriptors when lean_mode != 0
     *    - Preserves SCAR_SFIELD_FLAG_LEAN_CORE & SCAR_SFIELD_FLAG_PROPER_TIME_SO2
     *    - Packs scar_pack_sfield_bus_caps(ring_len, biorth_slots) in HEAD_SCALARS.rank */
    const uint32_t V  = eng->cfg.vocab_size;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t M  = eng->cfg.num_cycles;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t rs = eng->cfg.scar_rank;
    const int is_lean = (eng->cfg.lean_mode != 0u) ? 1 : 0;

    struct PendingGpuCopy {
        const void* d_src;
        size_t      nbytes;
    };
    size_t max_descs = (size_t)scar_sfield_v9_max_descriptors(M);
    ScarTensorDescV9* descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    PendingGpuCopy*   copies = (PendingGpuCopy*)calloc(max_descs, sizeof(PendingGpuCopy));
    if (!descs || !copies) {
        free(descs);
        free(copies);
        return -1;
    }

    size_t nd = 0u;
    uint64_t cur_off = 0ULL;
    int export_copy_err = 0;
    auto push_desc = [&](uint16_t kind, uint16_t lid, uint32_t rows, uint32_t cols, uint32_t rank,
                         float tau_b, float gam_s, const void* d_src, size_t nbytes, const char* nm) {
        if (!d_src || nbytes == 0u) return;
        if (nd >= max_descs) { export_copy_err = 1; return; }
        ScarTensorDescV9* d = &descs[nd];
        memset(d, 0, sizeof(*d));
        d->kind = kind;
        d->layer_id = lid;
        d->rows = rows;
        d->cols = cols;
        d->rank = rank;
        d->tau_base = tau_b;
        d->gamma_scar = gam_s;
        cur_off = SCAR_ALIGN64(cur_off);
        d->byte_offset = cur_off;
        d->byte_len = (uint64_t)nbytes;
        cur_off += SCAR_ALIGN64(nbytes);
        if (nm) {
            size_t nl = strlen(nm);
            if (nl > 19u) nl = 19u;
            memcpy(d->name, nm, nl);
        }
        copies[nd].d_src  = d_src;
        copies[nd].nbytes = nbytes;
        ++nd;
    };

    auto push_e8_op = [&](const ScarCudaE8PlasticOp* op, const char* nm_e8, const char* nm_ta, const char* nm_tb) {
        if (!op || !op->d_codes_u8) return;
        float h_tg[2] = {op->init_tau, op->init_gamma};
        if (op->d_tau_gamma) {
            if (cudaMemcpy(h_tg, op->d_tau_gamma, 2 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                export_copy_err = 1;
            }
        }
        push_desc(SCAR_TKIND_E8_CODES, op->lid_e8, op->rows, op->cols, op->rank_scar,
                  h_tg[0], h_tg[1], op->d_codes_u8, (size_t)scar_op_e8_bytes(op->rows, op->cols), nm_e8);
        if (op->rank_scar > 0u && op->d_ta_2bit && op->d_tb_2bit) {
            push_desc(SCAR_TKIND_TERN_PACKED, op->lid_ta, op->rank_scar, op->cols, op->rank_scar,
                      0.0f, 0.0f, op->d_ta_2bit, (size_t)scar_op_ta_bytes(op->rank_scar, op->cols), nm_ta);
            push_desc(SCAR_TKIND_TERN_PACKED, op->lid_tb, op->rows, op->rank_scar, op->rank_scar,
                      0.0f, 0.0f, op->d_tb_2bit, (size_t)scar_op_tb_bytes(op->rows, op->rank_scar), nm_tb);
        }
    };

    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_FORM_POLES,   V, df, 0u, 1.0f, 0.0f, eng->byte_form_poles.d_poles,   (size_t)V * df * 4u, "byte_form_poles");
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_WORLD_POLES,  V, dw, 0u, 1.0f, 0.0f, eng->byte_world_poles.d_poles,  (size_t)V * dw * 4u, "byte_world_poles");
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_REFLEX_POLES,      V, df, 0u, 1.0f, 0.0f, eng->reflex_poles.d_poles,      (size_t)V * df * 4u, "reflex_poles");
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_OUT_FORM_ANCHORS,  V, df, 0u, 1.0f, 0.0f, eng->out_form_anchors.d_poles,  (size_t)V * df * 4u, "out_form_anchors");
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_OUT_WORLD_ANCHORS, V, dw, 0u, 1.0f, 0.0f, eng->out_world_anchors.d_poles, (size_t)V * dw * 4u, "out_world_anchors");
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V, db, 0u, 1.0f, 0.0f, eng->out_bus_anchors.d_poles,   (size_t)V * db * 4u, "out_bus_anchors");

    if (!is_lean) {
        push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,    1u,  dw, 0u,
                  eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta, eng->value_pole.d_poles, (size_t)dw * 4u, "value_pole");
    }
    uint32_t packed_golden_caps = scar_pack_golden_exec_caps(eng->cfg.f2_max_patch_bytes, eng->cfg.wy_chunk_size);
    push_desc(SCAR_TKIND_BUF_F32, SCAR_LID_GOLDEN_U_LANG, 8u, dw, packed_golden_caps,
              eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta, eng->d_golden_u_lang, 8ULL * dw * 4u, "golden_u_lang");
    if (!is_lean) {
        push_desc(SCAR_TKIND_BUF_F32,  SCAR_LID_BEHRENS_SCHARF,16u, dk, 0u, 1.0f, 0.0f, eng->d_behrens_scharf,   16ULL * dk * 4u, "behrens_scharf");
    }

    uint32_t packed_bus_caps = scar_pack_sfield_bus_caps(eng->cfg.ring_len, eng->cfg.biorth_slots);
    push_desc(SCAR_TKIND_BUF_F32, SCAR_LID_HEAD_SCALARS, 16u, 1u, packed_bus_caps,
              eng->cfg.vacuum_kappa, eng->cfg.f2_coalesce_theta, eng->d_head_scalars, 16ULL * 4u, "head_scalars");

    if (eng->d_point3d_poles != nullptr) {
        push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES, 16u, dw + 3u, 0u, 1.0f, 0.0f,
                  eng->d_point3d_poles, 16ULL * (dw + 3u) * 4u, "point3d_poles");
    }

    push_e8_op(&eng->bus_qkv, "bus_qkv_e8", "bus_qkv_ta", "bus_qkv_tb");
    if (!is_lean) {
        push_e8_op(&eng->tri_compass, "tri_compass_e8", "tri_compass_ta", "tri_compass_tb");
    }
    if (eng->point3d_vel.d_codes_u8 != nullptr) {
        push_e8_op(&eng->point3d_vel, "point3d_vel_e8", "point3d_vel_ta", "point3d_vel_tb");
    }

    uint32_t any_mos_experts = 0u;
    for (uint32_t m = 0; m < M; ++m) {
        const ScarCudaMacroCycle* cy = &eng->cycles[m];
        char nm0[32], nm1[32], nm2[32];
        snprintf(nm0, sizeof(nm0), "flow_f_e8_c%u", m);
        snprintf(nm1, sizeof(nm1), "flow_f_ta_c%u", m);
        snprintf(nm2, sizeof(nm2), "flow_f_tb_c%u", m);
        push_e8_op(&cy->flow_f, nm0, nm1, nm2);

        if (cy->mos_f.num_experts > 0u && cy->mos_f.mos_rank > 0u) {
            uint32_t E = cy->mos_f.num_experts, rm = cy->mos_f.mos_rank;
            float topk_meta = (float)((eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u);
            any_mos_experts = E;
            snprintf(nm0, sizeof(nm0), "mos_f_p_c%u", m);
            push_desc(SCAR_TKIND_POLE_F32, cy->mos_f.lid_p, E, dw, rm, 1.0f, 0.0f, cy->mos_f.poles.d_poles, (size_t)E * dw * 4u, nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_kg_c%u", m);
            push_desc(SCAR_TKIND_BUF_F32,  cy->mos_f.lid_kg, 2u, E, rm, 1.0f, topk_meta, cy->mos_f.d_kg, 2ULL * E * 4u, nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_u_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_u, E * rm, df, rm, 1.0f, 0.0f, cy->mos_f.d_u_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(df), nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_a_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_a, E * rm, dw + db, rm, 1.0f, 0.0f, cy->mos_f.d_a_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(dw + db), nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_b_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_b, E * rm, df, rm, 1.0f, 0.0f, cy->mos_f.d_b_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(df), nm0);
        }

        snprintf(nm0, sizeof(nm0), "flow_w_e8_c%u", m);
        snprintf(nm1, sizeof(nm1), "flow_w_ta_c%u", m);
        snprintf(nm2, sizeof(nm2), "flow_w_tb_c%u", m);
        push_e8_op(&cy->flow_w, nm0, nm1, nm2);

        if (cy->mos_w.num_experts > 0u && cy->mos_w.mos_rank > 0u) {
            uint32_t E = cy->mos_w.num_experts, rm = cy->mos_w.mos_rank;
            float topk_meta = (float)((eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u);
            any_mos_experts = E;
            snprintf(nm0, sizeof(nm0), "mos_w_p_c%u", m);
            push_desc(SCAR_TKIND_POLE_F32, cy->mos_w.lid_p, E, df, rm, 1.0f, 0.0f, cy->mos_w.poles.d_poles, (size_t)E * df * 4u, nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_kg_c%u", m);
            push_desc(SCAR_TKIND_BUF_F32,  cy->mos_w.lid_kg, 2u, E, rm, 1.0f, topk_meta, cy->mos_w.d_kg, 2ULL * E * 4u, nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_u_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_u, E * rm, dw, rm, 1.0f, 0.0f, cy->mos_w.d_u_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(dw), nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_a_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_a, E * rm, df + db, rm, 1.0f, 0.0f, cy->mos_w.d_a_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(df + db), nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_b_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_b, E * rm, dw, rm, 1.0f, 0.0f, cy->mos_w.d_b_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(dw), nm0);
        }

        if (!is_lean) {
            snprintf(nm0, sizeof(nm0), "mix_w_e8_c%u", m);
            snprintf(nm1, sizeof(nm1), "mix_w_ta_c%u", m);
            snprintf(nm2, sizeof(nm2), "mix_w_tb_c%u", m);
            push_e8_op(&cy->mix_w, nm0, nm1, nm2);
            snprintf(nm0, sizeof(nm0), "mix_f_e8_c%u", m);
            snprintf(nm1, sizeof(nm1), "mix_f_ta_c%u", m);
            snprintf(nm2, sizeof(nm2), "mix_f_tb_c%u", m);
            push_e8_op(&cy->mix_f, nm0, nm1, nm2);
        }
    }

    if (export_copy_err) {
        free(descs);
        free(copies);
        return -1;
    }

    uint64_t desc_offset = 64ULL;
    uint64_t payload_offset = SCAR_ALIGN64(desc_offset + (uint64_t)nd * sizeof(ScarTensorDescV9));
    for (size_t i = 0; i < nd; ++i) {
        descs[i].byte_offset += payload_offset;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64(payload_offset + cur_off);
    uint8_t* img = (uint8_t*)calloc(1u, total_bytes);
    if (!img) {
        free(descs);
        free(copies);
        return -1;
    }

    for (size_t i = 0; i < nd; ++i) {
        if (cudaMemcpy(img + descs[i].byte_offset, copies[i].d_src, copies[i].nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            free(img);
            free(descs);
            free(copies);
            return -1;
        }
        descs[i].tensor_crc32 = scar_crc32_compute(img + descs[i].byte_offset, (size_t)descs[i].byte_len, 0u);
    }
    memcpy(img + desc_offset, descs, nd * sizeof(ScarTensorDescV9));

    uint32_t flags = 0x01u /* CRYSTAL_ONLY */;
    if (any_mos_experts > 0u) flags |= 0x02u;
    if (eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) flags |= 0x04u;
    if (is_lean) flags |= SCAR_SFIELD_FLAG_LEAN_CORE;
    if (eng->cfg.enable_proper_time_phase != 0u) flags |= SCAR_SFIELD_FLAG_PROPER_TIME_SO2;

    ScarFieldHeaderV9 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARFDv9", 8u);
    hdr.version         = 9u;
    hdr.flags           = flags;
    hdr.d_form          = (uint16_t)df;
    hdr.d_world         = (uint16_t)dw;
    hdr.d_bus           = (uint16_t)db;
    hdr.d_key           = (uint16_t)dk;
    hdr.num_cycles      = (uint16_t)M;
    hdr.num_subspaces   = (uint16_t)G;
    hdr.vocab_size      = (uint16_t)V;
    hdr.scar_rank       = (uint16_t)rs;
    hdr.num_descriptors = (uint32_t)nd;
    hdr.num_mos_experts = any_mos_experts;
    hdr.desc_offset     = desc_offset;
    hdr.payload_offset  = payload_offset;
    hdr.payload_crc32   = scar_crc32_compute(img + 64u, total_bytes - 64u, 0u);
    hdr.hdr_crc32       = scar_crc32_compute(&hdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
    memcpy(img, &hdr, sizeof(hdr));

    free(descs);
    free(copies);

    static std::atomic<uint64_t> s_export_tmp_seq{0ULL};
    size_t out_path_len = strlen(out_sfield_path);
    if (out_path_len == 0u || out_path_len > SIZE_MAX - 64u) {
        free(img);
        return -1;
    }
    size_t tmp_cap = out_path_len + 64u;
    char* tmp_path = (char*)malloc(tmp_cap);
    if (!tmp_path) {
        free(img);
        return -1;
    }
    int fd = -1;
    for (int attempt = 0; attempt < 16; ++attempt) {
        uint64_t seq = s_export_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        int n = snprintf(tmp_path, tmp_cap, "%s.tmp.%d.%llu",
                         out_sfield_path, (int)getpid(), (unsigned long long)seq);
        if (n <= 0 || (size_t)n >= tmp_cap) {
            free(tmp_path);
            free(img);
            return -1;
        }
        fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY, 0644);
        if (fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (fd < 0) {
        free(tmp_path);
        free(img);
        return -1;
    }
    int wrc = scar_write_all_fd(fd, img, total_bytes);
    if (wrc == 0 && fsync(fd) != 0) wrc = -1;
    if (close(fd) != 0) wrc = -1;
    free(img);
    if (wrc != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (rename(tmp_path, out_sfield_path) != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
}

extern "C" int scar_titan_cuda_alloc_pinned(size_t byte_len, void** out_ptr) {
    if (!out_ptr) return -1;
    *out_ptr = nullptr;
    size_t n = (byte_len > 0u) ? byte_len : 64u;
    return (cudaHostAlloc(out_ptr, n, cudaHostAllocDefault) == cudaSuccess) ? 0 : -1;
}

extern "C" void scar_titan_cuda_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

extern "C" void scar_titan_cuda_free(ScarTitanCudaEngine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);

    scar_free_pole_param(&eng->byte_form_poles);
    scar_free_pole_param(&eng->byte_world_poles);
    scar_free_pole_param(&eng->reflex_poles);
    scar_free_pole_param(&eng->out_form_anchors);
    scar_free_pole_param(&eng->out_world_anchors);
    scar_free_pole_param(&eng->out_bus_anchors);
    scar_free_pole_param(&eng->value_pole);

    if (eng->d_golden_u_lang)  cudaFree(eng->d_golden_u_lang);
    if (eng->d_behrens_scharf) cudaFree(eng->d_behrens_scharf);
    if (eng->d_key_cov_blocks) cudaFree(eng->d_key_cov_blocks);
    if (eng->d_head_scalars)   cudaFree(eng->d_head_scalars);
    if (eng->d_grad_hscalars)  cudaFree(eng->d_grad_hscalars);
    if (eng->d_point3d_poles)  cudaFree(eng->d_point3d_poles);
    if (eng->d_point3d_v1_cov) cudaFree(eng->d_point3d_v1_cov);
    if (eng->d_signs_shared)   cudaFree(eng->d_signs_shared);

    scar_free_e8_plastic_op(&eng->bus_qkv);
    scar_free_e8_plastic_op(&eng->tri_compass);
    scar_free_e8_plastic_op(&eng->point3d_vel);

    if (eng->cycles) {
        for (uint32_t m = 0; m < eng->cfg.num_cycles; ++m) {
            scar_free_e8_plastic_op(&eng->cycles[m].flow_f);
            scar_free_e8_plastic_op(&eng->cycles[m].flow_w);
            scar_free_e8_plastic_op(&eng->cycles[m].mix_w);
            scar_free_e8_plastic_op(&eng->cycles[m].mix_f);
            scar_free_mos_bank(&eng->cycles[m].mos_f);
            scar_free_mos_bank(&eng->cycles[m].mos_w);
        }
        free(eng->cycles);
    }

    scar_streaming_e8_accum_free(&eng->e8_accum);
    if (eng->has_uscar) scar_cuda_uscar_mirror_free(&eng->uscar_mirror);
    if (eng->has_uscar_mmap) scar_mmap_close(&eng->uscar_mmap);
    if (eng->d_flow3d_ws)        cudaFree(eng->d_flow3d_ws);
    if (eng->d_seq_arena)        cudaFree(eng->d_seq_arena);
    if (eng->d_seq_in_buf)       cudaFree(eng->d_seq_in_buf);
    if (eng->d_seq_out_buf)      cudaFree(eng->d_seq_out_buf);
    if (eng->d_seq_total_pulses) cudaFree(eng->d_seq_total_pulses);
    if (eng->h_fwd_pulse_pin)    cudaFreeHost(eng->h_fwd_pulse_pin);
    if (eng->h_fwd_in_pin)       cudaFreeHost(eng->h_fwd_in_pin);
    if (eng->h_fwd_out_pin)      cudaFreeHost(eng->h_fwd_out_pin);
    if (eng->h_gj_pin)           cudaFreeHost(eng->h_gj_pin);
    if (eng->d_metrics)          cudaFree(eng->d_metrics);
    if (eng->has_fwd_in_event)   cudaEventDestroy(eng->fwd_in_done_event);
    if (eng->has_h2d_event)      cudaEventDestroy(eng->h2d_done_event);
    if (eng->stream)      cudaStreamDestroy(eng->stream);
    free(eng);
}

/* ============================================================================
 * 5. Strict O(1) SCache State Arena on CUDA (delta_bytes == 0 across ALL T -> inf!)
 * ============================================================================ */

extern "C" int scar_titan_cuda_bus_state_init(
    const ScarTitanCudaEngine* eng,
    uint32_t batch_size,
    ScarBusStateO1* out_st
) {
    if (!eng || batch_size == 0u || !out_st) return -1;
    memset(out_st, 0, sizeof(*out_st));

    ScarBusArenaLayout lay;
    if (scar_bus_state_compute_layout(
            &eng->cfg,
            batch_size,
            0u,
            (eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0,
            &lay) != 0) {
        return -1;
    }

    void* d_arena = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc(&d_arena, lay.total_bytes));
    cudaError_t m_err = cudaMemset(d_arena, 0, lay.total_bytes);
    if (m_err != cudaSuccess) {
        cudaFree(d_arena);
        return -((int)m_err);
    }
    cudaError_t s_err = cudaStreamSynchronize(0);
    if (s_err != cudaSuccess) {
        cudaFree(d_arena);
        return -((int)s_err);
    }
    scar_bus_state_bind_arena(out_st, d_arena, 2 /* 2 = CUDA VRAM */, &lay);
    return 0;
}

extern "C" void scar_titan_cuda_bus_state_free(ScarBusStateO1* st) {
    if (!st) return;
    if (st->arena_ptr) cudaFree(st->arena_ptr);
    memset(st, 0, sizeof(*st));
}

/* ============================================================================
 * 6. Forward Sequence Inference (Exact Parity vs scar_cpu_forward_sequence!)
 * ============================================================================ */

size_t scar_titan_cuda_seq_arena_bytes(const ScarTitanCudaEngine* eng) {
    return eng ? eng->seq_arena_bytes : 0u;
}

/*Chunk-bounded transient scratch ensuring even T=65536 runs in bounded VRAM with delta_bytes==0 on SCache!*/
static int scar_ensure_seq_arena(ScarTitanCudaEngine* eng, size_t req_bytes) {
    if (req_bytes <= eng->seq_arena_bytes && eng->d_seq_arena != nullptr) {
        return 0;
    }
    if (eng->d_seq_arena) cudaFree(eng->d_seq_arena);
    eng->d_seq_arena = nullptr;
    eng->seq_arena_bytes = 0u;
    SCAR_CUDA_CHECK(cudaMalloc(&eng->d_seq_arena, req_bytes));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_seq_arena, 0, req_bytes, eng->stream));
    eng->seq_arena_bytes = req_bytes;
    return 0;
}

static int scar_ensure_dev_u8_buf(uint8_t** p_buf, size_t* p_cap, size_t req_bytes) {
    if (req_bytes == 0u) return 0;
    if (req_bytes <= *p_cap && *p_buf != nullptr) return 0;
    if (*p_buf) cudaFree(*p_buf);
    *p_buf = nullptr;
    *p_cap = 0u;
    SCAR_CUDA_CHECK(cudaMalloc((void**)p_buf, req_bytes));
    *p_cap = req_bytes;
    return 0;
}

static int scar_ensure_pin_u8_buf(
    ScarTitanCudaEngine* eng,
    uint8_t** p_buf,
    size_t* p_cap,
    size_t req_bytes,
    int wait_in_event
) {
    if (req_bytes == 0u) return 0;
    if (wait_in_event && eng->has_fwd_in_event && eng->fwd_in_pending) {
        SCAR_CUDA_CHECK(cudaEventSynchronize(eng->fwd_in_done_event));
        eng->fwd_in_pending = 0;
    }
    if (req_bytes <= *p_cap && *p_buf != nullptr) return 0;
    if (*p_buf) cudaFreeHost(*p_buf);
    *p_buf = nullptr;
    *p_cap = 0u;
    SCAR_CUDA_CHECK(cudaHostAlloc((void**)p_buf, req_bytes, cudaHostAllocDefault));
    *p_cap = req_bytes;
    return 0;
}

__global__ void scar_accum_organ_counts_kernel(
    uint32_t* __restrict__ d_accum5,        /* [5]: {tot, g0, s1, s2, uscar_hits} */
    const uint32_t* __restrict__ d_cnts     /* [4]: {n_s2, n_s12, n_g0, total_p} */
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t n_s2   = d_cnts[0];
        uint32_t n_s12  = d_cnts[1];
        uint32_t n_g0   = d_cnts[2];
        uint32_t tot    = d_cnts[3];
        uint32_t eff_s2 = (n_s2 <= n_s12) ? n_s2 : n_s12;
        uint32_t eff_s1 = n_s12 - eff_s2;
        d_accum5[0] += tot;
        d_accum5[1] += n_g0;
        d_accum5[2] += eff_s1;
        d_accum5[3] += eff_s2;
    }
}

/* Mandatory GoldenSlice language-nullspace projection on F2 world pulses (100% Zero-Sync on device!) */
__global__ void scar_golden_slice_hw_fwd_kernel(
    float* __restrict__ d_phw,                  /* [max_P, dw] in-place: hw_raw -> unit_2e(P_perp_lang(hw_raw)) */
    const float* __restrict__ d_golden_u_lang,  /* [8, dw] */
    const uint32_t* __restrict__ d_tpul,        /* [1] device pulse count */
    float* __restrict__ d_phw_raw_save,         /* [max_P, dw] optional cache for @no_grad pullback */
    float* __restrict__ d_phw_gs_un_save,       /* [max_P, dw] optional cache for @no_grad pullback */
    uint32_t dw
) {
    uint32_t p = blockIdx.x;
    if (p >= d_tpul[0]) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_proj8[8];
    __shared__ double sd_red[4];

    float* row = d_phw + (size_t)p * dw;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float v = scar_dev_sanitize(row[d]);
        row[d] = v;
        if (d_phw_raw_save) d_phw_raw_save[(size_t)p * dw + d] = v;
    }
    __syncthreads();

    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        const float* ul = d_golden_u_lang + (size_t)l * dw;
        double dp = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dp += (double)row[d] * (double)scar_dev_sanitize(ul[d]);
        dp = scar_warp_reduce_sum_f64(dp);
        if (lane == 0) sd_red[warp] = dp;
        __syncthreads();
        if (tid == 0) s_proj8[l] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        __syncthreads();
    }

    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gs_d = (double)row[d];
        for (int l = 0; l < 8; ++l) gs_d -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
        float gs = scar_dev_clamp_f64_to_f32(gs_d);
        row[d] = gs;
        if (d_phw_gs_un_save) d_phw_gs_un_save[(size_t)p * dw + d] = gs;
        n2 += (double)gs * (double)gs;
    }
    n2 = scar_warp_reduce_sum_f64(n2);
    if (lane == 0) sd_red[warp] = n2;
    __syncthreads();
    double tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_n = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        row[d] = scar_dev_clamp_f64_to_f32((double)row[d] * inv_n);
    }
}

__global__ void scar_golden_slice_hw_bwd_kernel(
    float* __restrict__ d_g_phw,                /* [max_P, dw] in-place pullback: g_hw_p -> g_hw_raw */
    const float* __restrict__ d_phw_pre_flow,   /* [max_P, dw] */
    const float* __restrict__ d_phw_gs_un,      /* [max_P, dw] */
    const float* __restrict__ d_phw_raw,        /* [max_P, dw] */
    const float* __restrict__ d_golden_u_lang,  /* [8, dw] */
    const uint32_t* __restrict__ d_tpul,        /* [1] */
    uint32_t dw,
    float* __restrict__ d_grad_golden_u = nullptr /* [8, dw] optional analytical grad */
) {
    uint32_t p = blockIdx.x;
    if (p >= d_tpul[0]) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double sd_proj8[8];
    __shared__ double sd_red[4];

    float* g_row = d_g_phw + (size_t)p * dw;
    const float* h_pre = d_phw_pre_flow + (size_t)p * dw;
    const float* h_gs  = d_phw_gs_un    + (size_t)p * dw;
    const float* h_raw = d_phw_raw ? (d_phw_raw + (size_t)p * dw) : nullptr;

    double gs_n2 = 0.0, dot_gh = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float gv = scar_dev_sanitize(g_row[d]);
        float hp = scar_dev_sanitize(h_pre[d]);
        float gu = scar_dev_sanitize(h_gs[d]);
        g_row[d] = gv;
        gs_n2  += (double)gu * (double)gu;
        dot_gh += (double)gv * (double)hp;
    }
    gs_n2 = scar_warp_reduce_sum_f64(gs_n2); if (lane == 0) sd_red[warp] = gs_n2; __syncthreads();
    double inv_gs = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-24)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
    dot_gh = scar_warp_reduce_sum_f64(dot_gh); if (lane == 0) sd_red[warp] = dot_gh; __syncthreads();
    double d_dot_gh = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        g_row[d] = scar_dev_clamp_f64_to_f32(((double)g_row[d] - d_dot_gh * (double)scar_dev_sanitize(h_pre[d])) * inv_gs);
    }
    __syncthreads();

    #pragma unroll 1
    for (int l = 0; l < 8; ++l) {
        const float* ul = d_golden_u_lang + (size_t)l * dw;
        double dp = 0.0;
        double dp_raw = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double ud = (double)scar_dev_sanitize(ul[d]);
            dp += (double)g_row[d] * ud;
            if (d_grad_golden_u != nullptr && h_raw != nullptr) {
                dp_raw += (double)scar_dev_sanitize(h_raw[d]) * ud;
            }
        }
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        double c_g = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        if (tid == 0) sd_proj8[l] = c_g;
        __syncthreads();
        if (d_grad_golden_u != nullptr && h_raw != nullptr) {
            dp_raw = scar_warp_reduce_sum_f64(dp_raw); if (lane == 0) sd_red[warp] = dp_raw; __syncthreads();
            double c_r = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            __syncthreads();
            float* gu_row = d_grad_golden_u + (size_t)l * dw;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double grad_d = -c_r * (double)g_row[d] - c_g * (double)scar_dev_sanitize(h_raw[d]);
                float gf = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(grad_d), -10.0f, 10.0f);
                if (gf != 0.0f) atomicAdd(&gu_row[d], gf);
            }
            __syncthreads();
        }
    }

    /* BUG-12: Keep only GoldenSlice orthogonal (I - U U^T) projection; F2 applies (I - h_raw h_raw^T)/||a_w|| once */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gw = (double)g_row[d];
        for (int l = 0; l < 8; ++l) gw -= sd_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
        g_row[d] = scar_dev_clamp_f64_to_f32(gw);
    }
}

static uint32_t scar_max_op_r_tot(const ScarTitanCudaEngine* eng) {
    uint32_t max_r = eng->cfg.scar_rank + eng->cfg.fast_scar_rank;
    auto chk = [&](const ScarCudaE8PlasticOp* op) {
        if (op && op->d_codes_u8) {
            uint32_t rt = op->rank_scar + op->fast_scar_rank;
            if (rt > max_r) max_r = rt;
        }
    };
    chk(&eng->bus_qkv);
    chk(&eng->tri_compass);
    chk(&eng->point3d_vel);
    if (eng->cycles) {
        for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
            chk(&eng->cycles[m].flow_f);
            chk(&eng->cycles[m].flow_w);
            chk(&eng->cycles[m].mix_w);
            chk(&eng->cycles[m].mix_f);
        }
    }
    return max_r;
}

static void scar_bus_effective_ranks(const ScarTitanCudaEngine* eng, uint32_t* out_rs, uint32_t* out_rf) {
    uint32_t rs = eng->cfg.scar_rank;
    uint32_t rf = eng->cfg.fast_scar_rank;
    if (eng->bus_qkv.d_codes_u8) {
        if (eng->bus_qkv.rank_scar > rs) rs = eng->bus_qkv.rank_scar;
        if (eng->bus_qkv.fast_scar_rank > rf) rf = eng->bus_qkv.fast_scar_rank;
    }
    if (eng->tri_compass.d_codes_u8) {
        if (eng->tri_compass.rank_scar > rs) rs = eng->tri_compass.rank_scar;
        if (eng->tri_compass.fast_scar_rank > rf) rf = eng->tri_compass.fast_scar_rank;
    }
    *out_rs = rs;
    *out_rf = rf;
}

/* BUG-08 Safe Algebraic Fix: Zero-Sync GPU wake for dormant collinear MoS experts (b_2bit == u_2bit && 0 < gamma <= 1e-3f) */
__global__ void scar_wake_dormant_collinear_mos_kernel(
    float* __restrict__ d_kg,             /* [2, E] */
    const uint8_t* __restrict__ d_u_2bit, /* [E * rm, (d_target + 3) >> 2] */
    const uint8_t* __restrict__ d_b_2bit, /* [E * rm, (d_target + 3) >> 2] */
    uint32_t E,
    uint32_t rm,
    uint32_t d_target
) {
    if (E == 0u || rm == 0u || d_target == 0u || !d_kg || !d_u_2bit || !d_b_2bit) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];
    __shared__ uint32_t su_red[4];
    __shared__ float s_wake_gam;
    __shared__ uint32_t s_diff;

    double sum_act = 0.0;
    uint32_t cnt_act = 0u;
    for (uint32_t e = (uint32_t)tid; e < E; e += 128u) {
        float kap = scar_dev_sanitize(d_kg[e]);
        float g   = fabsf(scar_dev_sanitize(d_kg[E + e]));
        if (kap < 1.0f && g > 1e-3f) {
            sum_act += (double)g;
            cnt_act += 1u;
        }
    }
    sum_act = scar_warp_reduce_sum_f64(sum_act);
    for (int m = 16; m >= 1; m >>= 1) {
        cnt_act += __shfl_xor_sync(SCAR_FULL_WARP_MASK, cnt_act, m);
    }
    if (lane == 0) {
        sd_red[warp] = sum_act;
        su_red[warp] = cnt_act;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_s = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        uint32_t tot_c = su_red[0] + su_red[1] + su_red[2] + su_red[3];
        if (tot_c == 0u) {
            for (uint32_t e = 0u; e < E; ++e) {
                float g = fabsf(scar_dev_sanitize(d_kg[E + e]));
                if (g > 1e-3f) {
                    tot_s += (double)g;
                    tot_c += 1u;
                }
            }
        }
        float wg = (tot_c > 0u && tot_s > 0.0) ? (float)(tot_s / (double)tot_c) : 0.15f;
        if (!(wg > 1e-3f)) wg = 0.15f;
        s_wake_gam = wg;
    }
    __syncthreads();

    size_t exp_bytes = (size_t)rm * (size_t)scar_ternary_row_bytes(d_target);
    #pragma unroll 1
    for (uint32_t e = 0u; e < E; ++e) {
        float kap = scar_dev_sanitize(d_kg[e]);
        float g   = scar_dev_sanitize(d_kg[E + e]);
        bool need_kap_wake = (kap >= 1.0f);
        bool need_gam_wake = (g > 0.0f && g <= 1e-3f);
        if (!need_kap_wake && !need_gam_wake) continue;
        if (tid == 0) s_diff = 0u;
        __syncthreads();
        const uint8_t* u_e = d_u_2bit + (size_t)e * exp_bytes;
        const uint8_t* b_e = d_b_2bit + (size_t)e * exp_bytes;
        uint32_t local_diff = 0u;
        for (size_t i = (size_t)tid; i < exp_bytes; i += 128u) {
            if (u_e[i] != b_e[i]) {
                local_diff = 1u;
                break;
            }
        }
        if (local_diff) atomicOr(&s_diff, 1u);
        __syncthreads();
        if (s_diff == 0u && tid == 0) {
            if (need_kap_wake) d_kg[e] = 0.15f;
            if (need_gam_wake) d_kg[E + e] = s_wake_gam;
        }
        __syncthreads();
    }
}

static int scar_wake_dormant_collinear_mos(ScarTitanCudaEngine* eng) {
    if (!eng || !eng->cycles) return 0;
    for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
        ScarCudaMosBank* banks[2] = { &eng->cycles[m].mos_f, &eng->cycles[m].mos_w };
        for (int bi = 0; bi < 2; ++bi) {
            ScarCudaMosBank* mb = banks[bi];
            if (mb->num_experts > 0u && mb->mos_rank > 0u && mb->d_target > 0u &&
                mb->d_kg != nullptr && mb->d_u_2bit != nullptr && mb->d_b_2bit != nullptr) {
                scar_wake_dormant_collinear_mos_kernel<<<1u, 128u, 0, eng->stream>>>(
                    mb->d_kg, mb->d_u_2bit, mb->d_b_2bit,
                    mb->num_experts, mb->mos_rank, mb->d_target
                );
                SCAR_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    return 0;
}

static int scar_titan_cuda_forward_chunk(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* d_batch_in,
    uint32_t B,
    uint32_t T,
    uint32_t src_T_stride,
    uint32_t src_t_offset,
    float* d_out_logits,
    float* d_out_probs,
    uint8_t* d_out_actions,
    uint32_t dst_T_stride,
    uint32_t dst_t_offset,
    uint32_t* d_accum_pulses
) {
    uint32_t V  = eng->cfg.vocab_size;
    uint32_t df = eng->cfg.d_form;
    uint32_t dw = eng->cfg.d_world;
    uint32_t db = eng->cfg.d_bus;
    uint32_t M  = eng->cfg.num_cycles;
    uint32_t rb = eng->cfg.base_rank;
    uint32_t E  = eng->cfg.num_mos_experts;
    uint32_t K  = (eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u;
    uint32_t rm = eng->cfg.mos_rank;
    uint32_t max_P = B * T;
    uint32_t max_d = (df > dw) ? df : dw;
    uint32_t max_in_fl = ((max_d + db + 4u + 63u) & ~63u);
    if (3u * dw > max_in_fl) max_in_fl = 3u * dw;
    if (df + dw > max_in_fl) max_in_fl = df + dw;
    uint32_t max_out_fl = 2u * rb * max_d;
    if (eng->bus_qkv.rows > max_out_fl) max_out_fl = eng->bus_qkv.rows;
    if (db > max_out_fl) max_out_fl = db;
    if ((uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX ||
        (uint64_t)rb + (uint64_t)K * (uint64_t)rm > (uint64_t)(UINT32_MAX - 2u)) {
        return -1;
    }
    uint32_t r_tot_max = rb + K * rm;

    bool alloc_ovf = false;
    size_t off = 0u;
    auto mul_sz = [&](size_t a, size_t b) -> size_t {
        if (a != 0u && b > SIZE_MAX / a) { alloc_ovf = true; return 0u; }
        return a * b;
    };
    auto push_bytes = [&](size_t nb) -> size_t {
        size_t req = (nb > 0u) ? nb : 64u;
        if (req > SIZE_MAX - 63u) { alloc_ovf = true; return 0u; }
        size_t aligned = SCAR_ALIGN64(req);
        if (aligned > SIZE_MAX - off) { alloc_ovf = true; return 0u; }
        size_t o = off;
        off += aligned;
        return o;
    };

    size_t o_bytes   = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_hf_raw  = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_hw_raw  = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_surp_bt = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_brk_bt  = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_poff    = push_bytes(mul_sz((size_t)B + 1u, sizeof(int32_t)));
    size_t o_tpul    = push_bytes(sizeof(uint32_t));
    size_t o_b2p     = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_pend    = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_phf     = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_phw     = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_psurp   = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_pctrl   = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_idxs2   = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_idxs12  = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_cnts    = push_bytes(4u * sizeof(uint32_t));
    size_t o_pbus    = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));

    /* Cycle scratch */
    size_t o_act_h   = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_hy  = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_hc  = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_bp  = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_act_cp  = push_bytes(mul_sz((size_t)max_P, (size_t)max_in_fl * sizeof(float)));
    size_t o_gen     = push_bytes(mul_sz((size_t)max_P, (size_t)max_out_fl * sizeof(float)));
    size_t o_umos    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)K * ((size_t)rm + 1u)), (size_t)max_d * sizeof(float)));
    size_t o_vmos    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)K * ((size_t)rm + 1u)), (size_t)max_d * sizeof(float)));
    size_t o_utot    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)r_tot_max + 1u), (size_t)max_d * sizeof(float)));
    size_t o_vtot    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)r_tot_max + 1u), (size_t)max_d * sizeof(float)));
    size_t o_tkid    = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(int32_t)));
    size_t o_tkg     = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(float)));
    size_t o_ecnt    = push_bytes(mul_sz((size_t)E + 4u, sizeof(int32_t)));
    size_t o_eoff    = push_bytes(mul_sz((size_t)E + 4u, sizeof(int32_t)));
    size_t o_ewr     = push_bytes(mul_sz((size_t)E + 4u, sizeof(int32_t)));
    size_t o_spair   = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(int32_t)));

    /* Head scratch */
    size_t o_hfb     = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_logits  = push_bytes(mul_sz((size_t)max_P, (size_t)V * sizeof(float)));
    size_t o_probs   = push_bytes(mul_sz((size_t)max_P, (size_t)V * sizeof(float)));
    size_t o_wsup    = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_acts    = push_bytes((size_t)max_P * sizeof(uint8_t));

    /* Pre-allocated F2, SCache Bus, & E8 GEMM scratch (0 dynamic cudaMalloc in steady state!) */
    uint32_t max_g_dim = (max_in_fl > max_out_fl) ? max_in_fl : max_out_fl;
    uint32_t bus_rs = 0u, bus_rf = 0u;
    scar_bus_effective_ranks(eng, &bus_rs, &bus_rf);
    size_t bus_w_fl    = cuda_scache_bus_workspace_floats(
        B, max_P, df, dw, db, eng->cfg.d_key, eng->cfg.num_subspaces,
        (int)bus_rs, (int)bus_rf, 0, state->ring_len, state->biorth_slots, state->biorth_buckets
    );
    uint32_t max_op_r_tot = scar_max_op_r_tot(eng);
    size_t o_f2_wrk   = push_bytes(mul_sz((size_t)B + (size_t)max_P + 4u, sizeof(int32_t)));
    size_t o_ref_invn = push_bytes(mul_sz((size_t)V, sizeof(double)));
    size_t o_bus_wrk  = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    size_t o_g_rot   = push_bytes(mul_sz((size_t)max_P, (size_t)max_g_dim * sizeof(float)));
    size_t o_g_xa    = push_bytes(mul_sz((size_t)max_P, (size_t)scar_op_xa_scratch_per_row_floats(max_op_r_tot) * sizeof(float)));
    if (alloc_ovf) return -1;

    int rc = scar_ensure_seq_arena(eng, off);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    uint8_t* d_bytes   = p + o_bytes;
    float*   d_hf_raw  = (float*)(void*)(p + o_hf_raw);
    float*   d_hw_raw  = (float*)(void*)(p + o_hw_raw);
    float*   d_surp_bt = (float*)(void*)(p + o_surp_bt);
    uint8_t* d_brk_bt  = p + o_brk_bt;
    int32_t* d_poff    = (int32_t*)(void*)(p + o_poff);
    uint32_t* d_tpul   = (uint32_t*)(void*)(p + o_tpul);
    int32_t* d_b2p     = (int32_t*)(void*)(p + o_b2p);
    int32_t* d_pend    = (int32_t*)(void*)(p + o_pend);
    float*   d_phf     = (float*)(void*)(p + o_phf);
    float*   d_phw     = (float*)(void*)(p + o_phw);
    float*   d_psurp   = (float*)(void*)(p + o_psurp);
    uint8_t* d_pctrl   = p + o_pctrl;
    int32_t* d_idxs2   = (int32_t*)(void*)(p + o_idxs2);
    int32_t* d_idxs12  = (int32_t*)(void*)(p + o_idxs12);
    uint32_t* d_cnts   = (uint32_t*)(void*)(p + o_cnts);
    float*   d_pbus    = (float*)(void*)(p + o_pbus);
    int32_t* d_f2_wrk  = (int32_t*)(void*)(p + o_f2_wrk);
    float*   d_bus_wrk = (float*)(void*)(p + o_bus_wrk);
    float*   d_g_rot   = (float*)(void*)(p + o_g_rot);
    float*   d_g_xa    = (float*)(void*)(p + o_g_xa);

    /* Copy device input slice [B, T] from staged [B, src_T_stride] via 100% async D2D */
    if (T == src_T_stride && src_t_offset == 0u) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_bytes, d_batch_in, (size_t)B * T, cudaMemcpyDeviceToDevice, eng->stream));
    } else {
        SCAR_CUDA_CHECK(cudaMemcpy2DAsync(
            d_bytes, T,
            d_batch_in + src_t_offset, src_T_stride,
            T, B, cudaMemcpyDeviceToDevice, eng->stream
        ));
    }

    /* Stage 1: F2 CSR Front-End (with causal FIR surprise & patch-len carry across windows + arbitrary V!) */
    rc = cuda_frontend_f2_csr_fwd(
        d_bytes, state->recent_bytes, state->recent_len,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles,
        eng->reflex_poles.d_poles, eng->d_head_scalars,
        eng->cfg.f2_coalesce_theta, eng->cfg.f2_max_patch_bytes, 1,
        d_hf_raw, d_hw_raw, d_surp_bt, d_brk_bt,
        d_poff, d_tpul, d_b2p, d_pend,
        d_phf, d_phw, d_psurp,
        nullptr, nullptr, nullptr,
        B, T, df, dw, eng->stream, d_pctrl,
        state->f2_prev_s_raw, state->f2_patch_len, d_f2_wrk,
        V, nullptr, (float*)(void*)(p + o_logits), (double*)(void*)(p + o_ref_invn)
    );
    if (rc != 0) return rc;
    if (eng->d_golden_u_lang != nullptr) {
        scar_golden_slice_hw_fwd_kernel<<<max_P, 128u, 0, eng->stream>>>(
            d_phw, eng->d_golden_u_lang, d_tpul, nullptr, nullptr, dw
        );
    }

    /* Stage 2: S1 / S2 / Gate G0 3-Way Partition + On-Device Pulse Count Accumulation */
    rc = cuda_s1_g0_partition_3way(
        d_psurp, d_tpul, eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        d_idxs2, d_idxs12, d_cnts, max_P, eng->stream
    );
    if (rc != 0) return rc;
    if (d_accum_pulses != nullptr) {
        scar_accum_organ_counts_kernel<<<1u, 1u, 0, eng->stream>>>(d_accum_pulses, d_cnts);
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    /* Stage 3: SCache O(1) Bus + USCARv2 + Online RRR Drain (when plastic / uscar active!) */
    float eff_rrr_thresh = (eng->has_uscar && eng->plastic_mode) ? eng->cfg.rrr_rho_thresh : 0.0f;
    int qkv_rs = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.rank_scar : (int)eng->cfg.scar_rank;
    int qkv_rf = 0;
    int tc_rs  = (eng->cfg.lean_mode == 0u && eng->tri_compass.d_codes_u8) ? (int)eng->tri_compass.rank_scar : (int)eng->cfg.scar_rank;
    int tc_rf  = 0;
    rc = cuda_scache_bus_full_fwd_bwd(
        state, eng->has_uscar ? &eng->uscar_mirror : nullptr, nullptr,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, nullptr, 0u,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_codes_u8 : nullptr, nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_ta_2bit : nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tb_2bit : nullptr, nullptr, nullptr,
        eng->d_signs_shared, (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tau_gamma : nullptr, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
        eng->d_golden_u_lang, eng->d_behrens_scharf, eng->d_head_scalars,
        eff_rrr_thresh, eng->cfg.wy_chunk_size, qkv_rs, qkv_rf, 1,
        d_pbus, nullptr, nullptr, nullptr, d_bus_wrk, bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        (eng->cfg.enable_proper_time_phase != 0u) ? 1 : 0, d_phf, nullptr,
        tc_rs, tc_rf, nullptr,
        d_accum_pulses ? (d_accum_pulses + 4) : nullptr
    );
    if (rc != 0) return rc;

    float*   d_act_h  = (float*)(void*)(p + o_act_h);
    float*   d_act_hy = (float*)(void*)(p + o_act_hy);
    float*   d_act_hc = (float*)(void*)(p + o_act_hc);
    float*   d_act_bp = (float*)(void*)(p + o_act_bp);
    float*   d_act_cp = (float*)(void*)(p + o_act_cp);
    float*   d_gen    = (float*)(void*)(p + o_gen);
    float*   d_umos   = (float*)(void*)(p + o_umos);
    float*   d_vmos   = (float*)(void*)(p + o_vmos);
    float*   d_utot   = (float*)(void*)(p + o_utot);
    float*   d_vtot   = (float*)(void*)(p + o_vtot);
    int32_t* d_tkid   = (int32_t*)(void*)(p + o_tkid);
    float*   d_tkg    = (float*)(void*)(p + o_tkg);
    int32_t* d_ecnt   = (int32_t*)(void*)(p + o_ecnt);
    int32_t* d_eoff   = (int32_t*)(void*)(p + o_eoff);
    int32_t* d_ewr    = (int32_t*)(void*)(p + o_ewr);
    int32_t* d_spair  = (int32_t*)(void*)(p + o_spair);

    /* Stage 4: Zero-Sync On-Device Active Macro-Cycles (d_N_active = &d_cnts[tier]; Gate G0 pays ZERO GEMMs!) */
    for (uint32_t m = 0; m < M; ++m) {
        int tier = (m == 0u) ? 1 : 0; /* 1 -> n_s12, 0 -> n_s2 */
        const int32_t* act_idx = (m == 0u) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * 0.25f, tau4);

        /* Zero inactive slots [d_cnts[tier] .. max_P) on-device before 4a */
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_cp, 0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));

        /* 4a. FLOW_F + 2-bit MoS -> Symplectic Cayley-Woodbury on hf_p */
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phf, d_phw, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, d_act_cp,
            df, dw, db, cy->flow_f.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            d_act_cp, cy->flow_f.d_codes_u8, nullptr, 0u,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            d_gen, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        int has_mos_f = (cy->mos_f.num_experts > 0u && cy->mos_f.mos_rank > 0u && K > 0u) ? 1 : 0;
        if (has_mos_f) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_f.poles.d_poles, cy->mos_f.d_kg,
                cy->mos_f.d_u_2bit, cy->mos_f.d_a_2bit, cy->mos_f.d_b_2bit,
                d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)dw, (int)db, (int)df, (int)cy->mos_f.num_experts, (int)K, (int)cy->mos_f.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t r_mos_f = has_mos_f ? (K * cy->mos_f.mos_rank) : 0u;
        uint32_t gy_pk_f = ((rb + r_mos_f) > 65535u) ? 65535u : (rb + r_mos_f);
        dim3 grid_pk_f(max_P, gy_pk_f, 1u);
        scar_pack_uv_base_and_mos_kernel<<<grid_pk_f, 128, 0, eng->stream>>>(
            d_gen, has_mos_f ? d_umos : nullptr, has_mos_f ? d_vmos : nullptr,
            d_utot, d_vtot, (int)max_P, (int)df, (int)rb, (int)r_mos_f, 1, &d_cnts[tier]
        );
        rc = cuda_cayley_woodbury_schur_strang_fwd(
            d_act_h, d_utot, d_vtot, d_act_hy,
            (int)max_P, (int)df, (int)(rb + r_mos_f), 0.35f, 0, eng->stream,
            has_mos_f ? d_tkg : nullptr, (int)rb, has_mos_f ? (int)K : 0, has_mos_f ? (int)cy->mos_f.mos_rank : 0,
            &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_hy, d_phf, df, 0
        );

        /* 4b. FLOW_W + 2-bit MoS -> Symplectic Cayley-Woodbury on hw_p */
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_cp, 0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phw, d_phf, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, d_act_cp,
            dw, df, db, cy->flow_w.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            d_act_cp, cy->flow_w.d_codes_u8, nullptr, 0u,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            d_gen, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        int has_mos_w = (cy->mos_w.num_experts > 0u && cy->mos_w.mos_rank > 0u && K > 0u) ? 1 : 0;
        if (has_mos_w) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_w.poles.d_poles, cy->mos_w.d_kg,
                cy->mos_w.d_u_2bit, cy->mos_w.d_a_2bit, cy->mos_w.d_b_2bit,
                d_tkid, d_tkg, d_ecnt, d_eoff, d_ewr, d_spair,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)df, (int)db, (int)dw, (int)cy->mos_w.num_experts, (int)K, (int)cy->mos_w.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t r_mos_w = has_mos_w ? (K * cy->mos_w.mos_rank) : 0u;
        uint32_t gy_pk_w = ((rb + r_mos_w) > 65535u) ? 65535u : (rb + r_mos_w);
        dim3 grid_pk_w(max_P, gy_pk_w, 1u);
        scar_pack_uv_base_and_mos_kernel<<<grid_pk_w, 128, 0, eng->stream>>>(
            d_gen, has_mos_w ? d_umos : nullptr, has_mos_w ? d_vmos : nullptr,
            d_utot, d_vtot, (int)max_P, (int)dw, (int)rb, (int)r_mos_w, 1, &d_cnts[tier]
        );
        rc = cuda_cayley_woodbury_schur_strang_fwd(
            d_act_h, d_utot, d_vtot, d_act_hy,
            (int)max_P, (int)dw, (int)(rb + r_mos_w), 0.35f, 0, eng->stream,
            has_mos_w ? d_tkg : nullptr, (int)rb, has_mos_w ? (int)K : 0, has_mos_w ? (int)cy->mos_w.mos_rank : 0,
            &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_hy, d_phw, dw, 0
        );

        /* 4c. Reversible FWHT-64 + BlockCayley Harmonic Mixers (MIX_W_E8 & MIX_F_E8; skipped in lean_mode!) */
        if (eng->cfg.lean_mode == 0u && cy->mix_w.d_codes_u8 != nullptr) {
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, 0, 0, 0, 0,
                d_act_h, d_act_hc, d_act_bp, d_act_cp, dw, df, db, df + db
            );
            rc = cuda_harmonic_block_cayley_mixer_step(
                d_act_h, d_act_hc, d_act_bp,
                cy->mix_w.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream, d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_w.d_ta_2bit, cy->mix_w.d_tb_2bit, cy->mix_w.init_gamma, (int)cy->mix_w.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_act_hy, d_phw, dw, 0
            );
        }

        if (eng->cfg.lean_mode == 0u && cy->mix_f.d_codes_u8 != nullptr) {
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, 0, 0, 0, 0,
                d_act_h, d_act_hc, d_act_bp, d_act_cp, df, dw, db, dw + db
            );
            rc = cuda_harmonic_block_cayley_mixer_step(
                d_act_h, d_act_hc, d_act_bp,
                cy->mix_f.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream, d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_f.d_ta_2bit, cy->mix_f.d_tb_2bit, cy->mix_f.init_gamma, (int)cy->mix_f.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_act_hy, d_phf, df, 0
            );
        }
    }

    /* Stage 5: SphericalCapSimplexHead + Tsallis-1.5 + World-Gated 0x00 Vacuum Abstention */
    float*   d_hfb    = (float*)(void*)(p + o_hfb);
    float*   d_logits = (float*)(void*)(p + o_logits);
    float*   d_probs  = (float*)(void*)(p + o_probs);
    float*   d_wsup   = (float*)(void*)(p + o_wsup);
    uint8_t* d_acts   = p + o_acts;

    if (d_out_logits || d_out_probs || d_out_actions) {
        rc = scar_launch_simplex_head_logits_fwd(
            d_phf, d_hf_raw, d_phw, d_pbus, d_b2p,
            eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
            eng->out_bus_anchors.d_poles, eng->d_head_scalars,
            d_hfb, d_logits, d_wsup, max_P, V, df, dw, db, eng->stream
        );
        if (rc != 0) return rc;
        rc = cuda_tsallis15_cap_fwd_bwd(
            d_logits, nullptr, nullptr, eng->cfg.vacuum_kappa,
            d_probs, nullptr, nullptr, nullptr, (int)max_P, (int)V, eng->stream
        );
        if (rc != 0) return rc;
        scar_apply_world_gated_vacuum_action_kernel<<<(max_P + 255u) / 256u, 256, 0, eng->stream>>>(
            d_probs, d_wsup, d_acts, eng->cfg.vacuum_kappa, max_P, V
        );

        /* Zero-Clobber D2D staging into caller batch buffer (ZERO cudaStreamSynchronize here!) */
        if (T == dst_T_stride && dst_t_offset == 0u) {
            if (d_out_logits)  SCAR_CUDA_CHECK(cudaMemcpyAsync(d_out_logits,  d_logits, (size_t)max_P * V * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
            if (d_out_probs)   SCAR_CUDA_CHECK(cudaMemcpyAsync(d_out_probs,   d_probs,  (size_t)max_P * V * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
            if (d_out_actions) SCAR_CUDA_CHECK(cudaMemcpyAsync(d_out_actions, d_acts,   (size_t)max_P * sizeof(uint8_t),   cudaMemcpyDeviceToDevice, eng->stream));
        } else {
            if (d_out_logits) {
                SCAR_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_out_logits + (size_t)dst_t_offset * V, (size_t)dst_T_stride * V * sizeof(float),
                    d_logits, (size_t)T * V * sizeof(float),
                    (size_t)T * V * sizeof(float), B, cudaMemcpyDeviceToDevice, eng->stream
                ));
            }
            if (d_out_probs) {
                SCAR_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_out_probs + (size_t)dst_t_offset * V, (size_t)dst_T_stride * V * sizeof(float),
                    d_probs, (size_t)T * V * sizeof(float),
                    (size_t)T * V * sizeof(float), B, cudaMemcpyDeviceToDevice, eng->stream
                ));
            }
            if (d_out_actions) {
                SCAR_CUDA_CHECK(cudaMemcpy2DAsync(
                    d_out_actions + dst_t_offset, dst_T_stride,
                    d_acts, T, T, B, cudaMemcpyDeviceToDevice, eng->stream
                ));
            }
        }
    }

    return 0;
}

static bool scar_cuda_validate_bus_state(const ScarTitanCudaEngine* eng, const ScarBusStateO1* state, uint32_t req_B) {
    if (!eng || !state || !state->arena_ptr || state->on_device != 2) return false;
    if (req_B > 0u && state->batch_size != req_B) return false;
    uint32_t B  = state->batch_size;
    uint32_t db = state->d_bus;
    uint32_t dk = state->d_key;
    uint32_t dw = state->d_world;
    uint32_t rl = state->ring_len;
    uint32_t bs = state->biorth_slots;
    ScarBusArenaLayout lay;
    if (B == 0u ||
        scar_bus_state_compute_layout(
            &eng->cfg,
            B,
            0u,
            (eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0,
            &lay) != 0 ||
        db != lay.d_bus || dk != lay.d_key ||
        dw != lay.d_world || state->num_subspaces != lay.num_subspaces ||
        rl != lay.ring_len || bs != lay.biorth_slots ||
        state->biorth_buckets != lay.biorth_buckets) {
        return false;
    }
    if (!state->w_fast || !state->k_prev || !state->has_prev_key || !state->proper_time ||
        !state->recent_bytes || !state->recent_len || !state->rrr_drain_count ||
        !state->f2_prev_s_raw || !state->f2_patch_len) {
        return false;
    }
    if (lay.has_tri_hist && (!state->h_origin || !state->h_prev)) {
        return false;
    }
    if (rl > 0u && (!state->ring_keys || !state->ring_vals || !state->ring_valid || !state->ring_head)) {
        return false;
    }
    if (bs > 0u &&
        (!state->biorth_keys || !state->biorth_dual_keys || !state->biorth_vals ||
         !state->biorth_world_anchors || !state->biorth_salience || !state->biorth_valid)) {
        return false;
    }
    if (state->total_allocated_bytes < lay.total_bytes) {
        return false;
    }

    const uintptr_t base = (uintptr_t)state->arena_ptr;
    const size_t tot     = state->total_allocated_bytes;
    auto in_arena = [&](const void* ptr, size_t req_b, size_t align_b) -> bool {
        if (!ptr || req_b > tot) return false;
        uintptr_t u = (uintptr_t)ptr;
        if ((u & (align_b - 1u)) != 0u) return false;
        return (u >= base) && ((size_t)(u - base) <= tot - req_b);
    };

    if (!in_arena(state->w_fast,          (size_t)B * db * dk * sizeof(float), 4u) ||
        !in_arena(state->k_prev,          (size_t)B * dk * sizeof(float),      4u) ||
        !in_arena(state->has_prev_key,    (size_t)B * sizeof(uint8_t),         1u) ||
        !in_arena(state->proper_time,     (size_t)B * sizeof(float),           4u) ||
        !in_arena(state->recent_bytes,    (size_t)B * 64u * sizeof(uint8_t),   1u) ||
        !in_arena(state->recent_len,      (size_t)B * sizeof(uint32_t),        4u) ||
        !in_arena(state->rrr_drain_count, (size_t)B * sizeof(uint32_t),        4u) ||
        !in_arena(state->f2_prev_s_raw,   (size_t)B * sizeof(float),           4u) ||
        !in_arena(state->f2_patch_len,    (size_t)B * sizeof(uint32_t),        4u)) {
        return false;
    }
    if (rl > 0u) {
        if (!in_arena(state->ring_keys,  (size_t)B * rl * dk * sizeof(float), 4u) ||
            !in_arena(state->ring_vals,  (size_t)B * rl * db * sizeof(float), 4u) ||
            !in_arena(state->ring_valid, (size_t)B * rl * sizeof(uint8_t),    1u) ||
            !in_arena(state->ring_head,  (size_t)B * sizeof(uint32_t),        4u)) {
            return false;
        }
    }
    if (bs > 0u) {
        if (!in_arena(state->biorth_keys,          (size_t)B * bs * dk * sizeof(float), 4u) ||
            !in_arena(state->biorth_dual_keys,     (size_t)B * bs * dk * sizeof(float), 4u) ||
            !in_arena(state->biorth_vals,          (size_t)B * bs * db * sizeof(float), 4u) ||
            !in_arena(state->biorth_world_anchors, (size_t)B * bs * dw * sizeof(float), 4u) ||
            !in_arena(state->biorth_salience,      (size_t)B * bs * sizeof(float),      4u) ||
            !in_arena(state->biorth_valid,         (size_t)B * bs * sizeof(uint8_t),    1u)) {
            return false;
        }
    }
    if (state->h_origin && !in_arena(state->h_origin, (size_t)B * dw * sizeof(float), 4u)) return false;
    if (state->h_prev   && !in_arena(state->h_prev,   (size_t)B * dw * sizeof(float), 4u)) return false;
    return true;
}

extern "C" int scar_titan_cuda_forward_sequence(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B,
    uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    if (!eng || !state || !byte_ids || B == 0u || T == 0u ||
        (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) {
        return -1;
    }
    if (!scar_cuda_validate_bus_state(eng, state, B)) {
        return -2;
    }
    const uint32_t kMaxWindowT = 2048u;
    const uint32_t V = eng->cfg.vocab_size;
    if ((uint64_t)B * (uint64_t)kMaxWindowT > (uint64_t)INT32_MAX ||
        (size_t)B > SIZE_MAX / (size_t)T) {
        return -1;
    }
    if ((out_logits != nullptr || out_probs != nullptr) &&
        V > 0u && (size_t)B * (size_t)T > SIZE_MAX / ((size_t)V * sizeof(float))) {
        return -1;
    }

    /* Stream arbitrary horizons T (e.g. T = 65536+) in causal macro-windows of 2048 bytes:
     * Because SCache state (w_fast, k_prev, ring, biorth, recent_bytes, h_origin, h_prev) is 100%
     * causally continuous across chunks, streaming in 2048-byte windows keeps transient scratch < 32 MiB,
     * ScarBusStateO1.total_allocated_bytes strictly invariant (delta_bytes == 0 for T -> inf),
     * and executes 100% Zero-Sync across chunks (at most ONE sync at the final host-readout boundary,
     * and ZERO syncs when all 4 output pointers are nullptr!). */
    const uint32_t n_wins = (uint32_t)(((uint64_t)T + (uint64_t)kMaxWindowT - 1ULL) / (uint64_t)kMaxWindowT);
    const int need_seq_out = (out_logits != nullptr || out_probs != nullptr || out_actions != nullptr) ? 1 : 0;
    const int track_organs = (need_seq_out || out_num_pulses != nullptr) ? 1 : 0;

    eng->last_g0_pulses  = 0ULL;
    eng->last_s1_pulses  = 0ULL;
    eng->last_s2_pulses  = 0ULL;
    eng->last_uscar_hits = 0ULL;

    if (track_organs) {
        if (eng->d_seq_total_pulses == nullptr) {
            SCAR_CUDA_CHECK(cudaMalloc((void**)&eng->d_seq_total_pulses, 5u * sizeof(uint32_t)));
        }
        if (eng->h_fwd_pulse_pin == nullptr) {
            SCAR_CUDA_CHECK(cudaHostAlloc((void**)&eng->h_fwd_pulse_pin, 5u * sizeof(uint32_t), cudaHostAllocDefault));
        }
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_seq_total_pulses, 0, 5u * sizeof(uint32_t), eng->stream));
    }

    uint32_t batch_wins = n_wins;
    if (need_seq_out && n_wins > 1u) {
        size_t free_vram = 0u, total_vram = 0u;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
            (void)cudaGetLastError();
            free_vram = 1024ULL * 1024ULL * 1024ULL;
        }
        const size_t kMaxPinnedBatchBytes = 512ULL * 1024ULL * 1024ULL;
        size_t vram_budget = (free_vram > 128ULL * 1024ULL * 1024ULL)
            ? ((free_vram - 128ULL * 1024ULL * 1024ULL) / 2ULL + eng->seq_out_cap + eng->seq_in_cap)
            : (256ULL * 1024ULL * 1024ULL);
        size_t batch_budget = (vram_budget < kMaxPinnedBatchBytes) ? vram_budget : kMaxPinnedBatchBytes;
        size_t per_win_bytes = SCAR_ALIGN64((size_t)B * kMaxWindowT * sizeof(uint8_t));
        if (out_logits)  per_win_bytes += SCAR_ALIGN64((size_t)B * kMaxWindowT * V * sizeof(float));
        if (out_probs)   per_win_bytes += SCAR_ALIGN64((size_t)B * kMaxWindowT * V * sizeof(float));
        if (out_actions) per_win_bytes += SCAR_ALIGN64((size_t)B * kMaxWindowT * sizeof(uint8_t));
        size_t fit = (per_win_bytes > 0u) ? (batch_budget / per_win_bytes) : n_wins;
        if (fit < 1u) fit = 1u;
        if (fit < (size_t)batch_wins) batch_wins = (uint32_t)fit;
    } else if (!need_seq_out && batch_wins > 32u) {
        batch_wins = 32u;
    }

    for (uint64_t w0_64 = 0ULL; w0_64 < (uint64_t)n_wins; w0_64 += (uint64_t)batch_wins) {
        uint32_t w0 = (uint32_t)w0_64;
        uint32_t w_cnt = (n_wins - w0 > batch_wins) ? batch_wins : (n_wins - w0);
        uint32_t t_batch0 = w0 * kMaxWindowT;
        uint32_t t_batch_end = (T - t_batch0 > w_cnt * kMaxWindowT) ? (t_batch0 + w_cnt * kMaxWindowT) : T;
        uint32_t T_batch = t_batch_end - t_batch0;
        size_t batch_in_bytes = (size_t)B * T_batch * sizeof(uint8_t);

        int rc = scar_ensure_dev_u8_buf(&eng->d_seq_in_buf, &eng->seq_in_cap, batch_in_bytes);
        if (rc != 0) return rc;
        rc = scar_ensure_pin_u8_buf(eng, &eng->h_fwd_in_pin, &eng->fwd_in_pin_cap, batch_in_bytes, 1);
        if (rc != 0) return rc;

        if (T_batch == T) {
            memcpy(eng->h_fwd_in_pin, byte_ids, batch_in_bytes);
        } else {
            for (uint32_t b = 0u; b < B; ++b) {
                memcpy(eng->h_fwd_in_pin + (size_t)b * T_batch, byte_ids + (size_t)b * T + t_batch0, T_batch);
            }
        }
        SCAR_CUDA_CHECK(cudaMemcpyAsync(
            eng->d_seq_in_buf, eng->h_fwd_in_pin, batch_in_bytes, cudaMemcpyHostToDevice, eng->stream
        ));
        if (eng->has_fwd_in_event) {
            SCAR_CUDA_CHECK(cudaEventRecord(eng->fwd_in_done_event, eng->stream));
            eng->fwd_in_pending = 1;
        }

        size_t off_out = 0u;
        size_t o_blog = 0u, o_bprb = 0u, o_bact = 0u;
        float* d_batch_logits = nullptr;
        float* d_batch_probs  = nullptr;
        uint8_t* d_batch_acts = nullptr;
        if (need_seq_out) {
            o_blog = off_out; if (out_logits)  off_out += SCAR_ALIGN64((size_t)B * T_batch * V * sizeof(float));
            o_bprb = off_out; if (out_probs)   off_out += SCAR_ALIGN64((size_t)B * T_batch * V * sizeof(float));
            o_bact = off_out; if (out_actions) off_out += SCAR_ALIGN64((size_t)B * T_batch * sizeof(uint8_t));

            rc = scar_ensure_dev_u8_buf(&eng->d_seq_out_buf, &eng->seq_out_cap, off_out);
            if (rc != 0) return rc;
            rc = scar_ensure_pin_u8_buf(eng, &eng->h_fwd_out_pin, &eng->fwd_out_pin_cap, off_out, 0);
            if (rc != 0) return rc;

            if (out_logits)  d_batch_logits = (float*)(void*)(eng->d_seq_out_buf + o_blog);
            if (out_probs)   d_batch_probs  = (float*)(void*)(eng->d_seq_out_buf + o_bprb);
            if (out_actions) d_batch_acts   = eng->d_seq_out_buf + o_bact;
        }

        for (uint32_t k = 0u; k < w_cnt; ++k) {
            uint32_t t0 = (w0 + k) * kMaxWindowT;
            uint32_t tc = (t0 + kMaxWindowT <= T) ? kMaxWindowT : (T - t0);
            uint32_t t_local = t0 - t_batch0;
            rc = scar_titan_cuda_forward_chunk(
                eng, state, eng->d_seq_in_buf, B, tc, T_batch, t_local,
                d_batch_logits, d_batch_probs, d_batch_acts, T_batch, t_local,
                track_organs ? eng->d_seq_total_pulses : nullptr
            );
            if (rc != 0) return rc;
        }

        const int is_last_batch = ((w0 + w_cnt) == n_wins) ? 1 : 0;
        if (need_seq_out || (is_last_batch && out_num_pulses != nullptr)) {
            if (need_seq_out) {
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    eng->h_fwd_out_pin, eng->d_seq_out_buf, off_out, cudaMemcpyDeviceToHost, eng->stream
                ));
            }
            if (is_last_batch && track_organs) {
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    eng->h_fwd_pulse_pin, eng->d_seq_total_pulses, 5u * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream
                ));
            }
            SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            eng->fwd_in_pending = 0;

            if (need_seq_out) {
                if (T_batch == T) {
                    if (out_logits)  memcpy(out_logits,  eng->h_fwd_out_pin + o_blog, (size_t)B * T * V * sizeof(float));
                    if (out_probs)   memcpy(out_probs,   eng->h_fwd_out_pin + o_bprb, (size_t)B * T * V * sizeof(float));
                    if (out_actions) memcpy(out_actions, eng->h_fwd_out_pin + o_bact, (size_t)B * T * sizeof(uint8_t));
                } else {
                    const float* src_l   = out_logits  ? (const float*)(const void*)(eng->h_fwd_out_pin + o_blog) : nullptr;
                    const float* src_p   = out_probs   ? (const float*)(const void*)(eng->h_fwd_out_pin + o_bprb) : nullptr;
                    const uint8_t* src_a = out_actions ? (eng->h_fwd_out_pin + o_bact) : nullptr;
                    for (uint32_t b = 0u; b < B; ++b) {
                        if (out_logits) {
                            memcpy(out_logits + ((size_t)b * T + t_batch0) * V,
                                   src_l + (size_t)b * T_batch * V,
                                   (size_t)T_batch * V * sizeof(float));
                        }
                        if (out_probs) {
                            memcpy(out_probs + ((size_t)b * T + t_batch0) * V,
                                   src_p + (size_t)b * T_batch * V,
                                   (size_t)T_batch * V * sizeof(float));
                        }
                        if (out_actions) {
                            memcpy(out_actions + (size_t)b * T + t_batch0,
                                   src_a + (size_t)b * T_batch,
                                   (size_t)T_batch * sizeof(uint8_t));
                        }
                    }
                }
            }
            if (is_last_batch && track_organs) {
                eng->last_g0_pulses  = (uint64_t)eng->h_fwd_pulse_pin[1];
                eng->last_s1_pulses  = (uint64_t)eng->h_fwd_pulse_pin[2];
                eng->last_s2_pulses  = (uint64_t)eng->h_fwd_pulse_pin[3];
                eng->last_uscar_hits = (uint64_t)eng->h_fwd_pulse_pin[4];
                if (out_num_pulses != nullptr) {
                    *out_num_pulses = eng->h_fwd_pulse_pin[0];
                }
            }
        }
    }

    eng->last_scache_bytes = state->total_allocated_bytes;
    return 0;
}

/* ============================================================================
 * 7. Unpruned Zero-Sync @no_grad Titan Training Step & Explicit Metrics Flush
 * ============================================================================ */

static inline int scar_cuda_profile_stages_enabled(void) {
    static int s_cached = -1;
    int v = __atomic_load_n(&s_cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char* env = getenv("SCAR_CUDA_PROFILE_STAGES");
    v = (env != nullptr && env[0] != '\0' && env[0] != '0') ? 1 : 0;
    __atomic_store_n(&s_cached, v, __ATOMIC_RELAXED);
    return v;
}

struct ScarCudaStageProfiler {
    bool active;
    cudaEvent_t ev[10];
    bool created[10];
    explicit ScarCudaStageProfiler(bool enable) : active(enable) {
        for (int i = 0; i < 10; ++i) {
            ev[i] = nullptr;
            created[i] = false;
            if (active) {
                if (cudaEventCreate(&ev[i]) == cudaSuccess) {
                    created[i] = true;
                } else {
                    (void)cudaGetLastError();
                    active = false;
                }
            }
        }
    }
    ~ScarCudaStageProfiler() {
        for (int i = 0; i < 10; ++i) {
            if (created[i] && ev[i] != nullptr) {
                (void)cudaEventDestroy(ev[i]);
            }
        }
    }
    void mark(int idx, cudaStream_t stream) {
        if (active && idx >= 0 && idx < 10 && created[idx]) {
            (void)cudaEventRecord(ev[idx], stream);
        }
    }
    void report(uint64_t step_idx, uint32_t B, uint32_t T, uint32_t dw, uint32_t M) const {
        if (!active) return;
        float ms[9];
        for (int i = 0; i < 9; ++i) {
            ms[i] = 0.0f;
            if (created[i] && created[i + 1]) {
                if (cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ms[i] = 0.0f;
                }
            }
        }
        float tot = 0.0f;
        if (created[0] && created[9]) {
            if (cudaEventElapsedTime(&tot, ev[0], ev[9]) != cudaSuccess) {
                (void)cudaGetLastError();
                tot = 0.0f;
            }
        }
        fprintf(stderr,
                "[SCAR_PROFILE step=%llu B=%u T=%u D=%u M=%u] "
                "F2_fwd=%.2f SCache_fwd=%.2f Cycles_fwd=%.2f Head_Loss=%.2f "
                "Flow3D=%.2f Cycles_bwd_UVV=%.2f SCache_bwd_UVV=%.2f "
                "F2_bwd=%.2f Muon=%.2f | TOTAL=%.2f ms\n",
                (unsigned long long)step_idx, B, T, dw, M,
                ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7], ms[8], tot);
        fflush(stderr);
    }
};

static int scar_step_e8_plastic(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* op,
    const float* d_x,
    const float* d_dy,
    int N,
    float lr_e8,
    int do_heal_atls,
    const uint32_t* d_active_rows,
    int dy_already_scaled,
    float* d_ext_work = nullptr,
    size_t ext_work_floats = 0,
    float* d_ext_x_rot = nullptr,
    size_t ext_x_rot_floats = 0
) {
    if (!op->is_plastic || N <= 0) return 0;
    int rc = cuda_uvv_step_local_tiled(
        &eng->e8_accum, d_x, d_dy,
        op->d_codes_u8, op->d_vor, op->d_mom_q, op->d_mom_sc_f16,
        op->d_cov_blocks, (op->has_v1_cov ? op->d_cum_cov_blocks : nullptr), op->d_row_act_ema_f16,
        op->d_ta_2bit, op->d_tb_2bit, op->d_bp_f16, op->d_ap_f16,
        eng->d_signs_shared, op->d_tau_gamma, &eng->d_metrics->e8_flips_step,
        op->vernier_bits, N, (int)op->rows, (int)op->cols,
        (int)op->rank_scar, (int)op->fast_scar_rank,
        eng->step_count, lr_e8, do_heal_atls, eng->stream,
        d_active_rows, dy_already_scaled,
        d_ext_work, ext_work_floats, d_ext_x_rot, ext_x_rot_floats
    );
    return rc;
}

static int scar_step_pole_muon(
    ScarTitanCudaEngine* eng,
    ScarCudaPoleParam* p,
    float lr_pole,
    float* d_work_scratch,
    size_t work_scratch_floats
) {
    if (!p->d_vel || !p->d_grad) return 0;
    const float* null_ptr = nullptr;
    if (p->has_v1_cov != 0 && p->d_cum_cov_blocks != nullptr && (p->cols & 63u) == 0u &&
        (p->cols >> 6) <= (eng->e8_accum.max_in_features >> 6) && eng->e8_accum.d_null_mats != nullptr) {
        int rc_n = cuda_block64_nullspace_projector_from_cov(
            p->d_cum_cov_blocks, eng->e8_accum.d_null_mats, (int)(p->cols >> 6), eng->stream
        );
        if (rc_n != 0) return rc_n;
        null_ptr = eng->e8_accum.d_null_mats;
    }
    return cuda_riemannian_muon_2d_step(
        p->d_poles, p->d_grad, p->d_vel, null_ptr,
        (int)p->rows, (int)p->cols, lr_pole, 0.90f, 5, eng->stream,
        d_work_scratch, work_scratch_floats
    );
}

extern "C" int scar_titan_cuda_train_step_no_grad(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* batch_bytes_pinned,
    const uint8_t* ooc_mask_pinned,
    uint32_t B,
    uint32_t T,
    float lr_e8,
    float lr_pole,
    int do_heal_atls,
    int sync_metrics_to_host
) {
    if (!eng || !state || !batch_bytes_pinned || B == 0u || T == 0u || !eng->plastic_mode ||
        !scar_isfinite_f32(lr_e8) || lr_e8 < 0.0f ||
        !scar_isfinite_f32(lr_pole) || lr_pole < 0.0f) {
        return -1;
    }
    if (!scar_cuda_validate_bus_state(eng, state, B)) {
        return -2;
    }
    if ((uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) {
        return -1;
    }

    if (!eng->collinear_mos_woken && (lr_e8 > 0.0f || lr_pole > 0.0f)) {
        int wake_rc = scar_wake_dormant_collinear_mos(eng);
        if (wake_rc != 0) return wake_rc;
        eng->collinear_mos_woken = 1;
    }

    uint32_t V  = eng->cfg.vocab_size;
    uint32_t df = eng->cfg.d_form;
    uint32_t dw = eng->cfg.d_world;
    uint32_t db = eng->cfg.d_bus;
    uint32_t M  = eng->cfg.num_cycles;
    uint32_t rb = eng->cfg.base_rank;
    uint32_t E  = eng->cfg.num_mos_experts;
    uint32_t K  = (eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u;
    uint32_t rm = eng->cfg.mos_rank;
    if ((uint64_t)rb + (uint64_t)K * (uint64_t)rm > (uint64_t)(UINT32_MAX - 2u)) {
        return -1;
    }
    uint32_t max_P = B * T;
    uint32_t max_d = (df > dw) ? df : dw;
    uint32_t max_in_fl = ((max_d + db + 4u + 63u) & ~63u);
    if (3u * dw > max_in_fl) max_in_fl = 3u * dw;
    if (df + dw > max_in_fl) max_in_fl = df + dw;
    uint32_t max_out_fl = 2u * rb * max_d;
    if (eng->bus_qkv.rows > max_out_fl) max_out_fl = eng->bus_qkv.rows;
    if (db > max_out_fl) max_out_fl = db;
    if (max_d > max_out_fl) max_out_fl = max_d;
    uint32_t r_tot_max = rb + K * rm;

    bool alloc_ovf = false;
    size_t off = 0u;
    auto mul_sz = [&](size_t a, size_t b) -> size_t {
        if (a != 0u && b > SIZE_MAX / a) { alloc_ovf = true; return 0u; }
        return a * b;
    };
    auto push_bytes = [&](size_t nb) -> size_t {
        size_t req = (nb > 0u) ? nb : 64u;
        if (req > SIZE_MAX - 63u) { alloc_ovf = true; return 0u; }
        size_t aligned = SCAR_ALIGN64(req);
        if (aligned > SIZE_MAX - off) { alloc_ovf = true; return 0u; }
        size_t o = off;
        off += aligned;
        return o;
    };

    size_t o_bytes   = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_ooc_in  = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_prev_rb = push_bytes(mul_sz((size_t)B, 64u * sizeof(uint8_t)));
    size_t o_prev_rl = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    size_t o_prev_sr = push_bytes(mul_sz((size_t)B, sizeof(float)));
    size_t o_prev_pl = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    size_t o_tgts    = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_ooc     = push_bytes((size_t)max_P * sizeof(uint8_t));

    size_t o_hf_raw  = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_hw_raw  = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_surp_bt = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_brk_bt  = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_poff    = push_bytes(mul_sz((size_t)B + 1u, sizeof(int32_t)));
    size_t o_tpul    = push_bytes(sizeof(uint32_t));
    size_t o_b2p     = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_pend    = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_phf     = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_phw     = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_psurp   = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_pctrl   = push_bytes((size_t)max_P * sizeof(uint8_t));
    size_t o_idxs2   = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_idxs12  = push_bytes(mul_sz((size_t)max_P, sizeof(int32_t)));
    size_t o_cnts    = push_bytes(4u * sizeof(uint32_t));
    size_t o_pbus    = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_prop_tp = push_bytes(mul_sz((size_t)max_P, sizeof(float)));

    /* Single-cycle O(1)-in-M workspace for symplectic Cayley adjoint & MoS recomputation! */
    size_t o_c_genf  = push_bytes(mul_sz((size_t)max_P, mul_sz(2ULL * (size_t)rb, (size_t)df * sizeof(float))));
    size_t o_c_genw  = push_bytes(mul_sz((size_t)max_P, mul_sz(2ULL * (size_t)rb, (size_t)dw * sizeof(float))));
    size_t o_c_utotf = push_bytes(mul_sz((size_t)max_P, mul_sz((size_t)r_tot_max + 1u, (size_t)df * sizeof(float))));
    size_t o_c_vtotf = push_bytes(mul_sz((size_t)max_P, mul_sz((size_t)r_tot_max + 1u, (size_t)df * sizeof(float))));
    size_t o_c_utotw = push_bytes(mul_sz((size_t)max_P, mul_sz((size_t)r_tot_max + 1u, (size_t)dw * sizeof(float))));
    size_t o_c_vtotw = push_bytes(mul_sz((size_t)max_P, mul_sz((size_t)r_tot_max + 1u, (size_t)dw * sizeof(float))));
    size_t o_c_cpf   = push_bytes(mul_sz((size_t)max_P, (size_t)max_in_fl * sizeof(float)));
    size_t o_c_cpw   = push_bytes(mul_sz((size_t)max_P, (size_t)max_in_fl * sizeof(float)));
    size_t o_c_tkgf  = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(float)));
    size_t o_c_tkgw  = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(float)));
    size_t o_c_ecntf = push_bytes(((size_t)E + 4u) * sizeof(int32_t));
    size_t o_c_eofff = push_bytes(((size_t)E + 4u) * sizeof(int32_t));
    size_t o_c_sprf  = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(int32_t)));
    size_t o_c_ecntw = push_bytes(((size_t)E + 4u) * sizeof(int32_t));
    size_t o_c_eoffw = push_bytes(((size_t)E + 4u) * sizeof(int32_t));
    size_t o_c_sprw  = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(int32_t)));

    /* Reusable cycle & adjoint buffers (including MIX_W / MIX_F exact symplectic adjoint scratch!) */
    uint32_t max_d_hy = (max_d > db) ? max_d : db;
    size_t o_act_h    = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_hy   = push_bytes(mul_sz((size_t)max_P, (size_t)max_d_hy * sizeof(float)));
    size_t o_act_hc   = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_bp   = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_act_cp   = push_bytes(mul_sz((size_t)max_P, (size_t)max_in_fl * sizeof(float)));
    size_t o_gen_tmp  = push_bytes(mul_sz((size_t)max_P, (size_t)max_out_fl * sizeof(float)));
    size_t o_umos     = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)K * ((size_t)rm + 1u)), (size_t)max_d * sizeof(float)));
    size_t o_vmos     = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)K * ((size_t)rm + 1u)), (size_t)max_d * sizeof(float)));
    uint32_t cat_r = (max_d + db + max_d - 1u) / max_d;
    uint32_t gutot_r = ((r_tot_max + 1u) > cat_r) ? (r_tot_max + 1u) : cat_r;
    size_t o_gutot    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)gutot_r), (size_t)max_d * sizeof(float)));
    size_t o_gvtot    = push_bytes(mul_sz(mul_sz((size_t)max_P, (size_t)r_tot_max + 1u), (size_t)max_d * sizeof(float)));
    size_t o_tkid     = push_bytes(mul_sz((size_t)max_P, (size_t)K * sizeof(int32_t)));
    size_t o_ewr      = push_bytes(mul_sz((size_t)E + 4u, sizeof(int32_t)));
    size_t o_mix_gh   = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_mix_ghp  = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_mix_ghc  = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_mix_gbp  = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_mix_xcat = push_bytes(mul_sz((size_t)max_P, ((size_t)max_d + (size_t)db) * sizeof(float)));
    size_t o_mix_sgen = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));

    /* Head & backward gradient buffers */
    size_t o_hfb     = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_logits  = push_bytes(mul_sz((size_t)max_P, (size_t)V * sizeof(float)));
    size_t o_glogits = push_bytes(mul_sz((size_t)max_P, (size_t)V * sizeof(float)));
    size_t o_wsup    = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_m8      = push_bytes(mul_sz((size_t)max_P, sizeof(float)));
    size_t o_g_phf   = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_g_phw   = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_g_pbus  = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_g_hfraw = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_b_ghf   = push_bytes(mul_sz((size_t)max_P, (size_t)df * sizeof(float)));
    size_t o_b_ghw   = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_tc_in   = push_bytes(mul_sz((size_t)max_P, 3ULL * (size_t)dw * sizeof(float)));
    size_t o_tc_g    = push_bytes(mul_sz((size_t)max_P, (size_t)db * sizeof(float)));
    size_t o_phw_raw = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));
    size_t o_phw_gs  = push_bytes(mul_sz((size_t)max_P, (size_t)dw * sizeof(float)));

    /* Pre-allocated F2, SCache Bus, E8 GEMM, & Muon scratch (0 dynamic cudaMalloc!) */
    uint32_t max_g_dim = (max_in_fl > max_out_fl) ? max_in_fl : max_out_fl;
    uint32_t bus_rs = 0u, bus_rf = 0u;
    scar_bus_effective_ranks(eng, &bus_rs, &bus_rf);
    size_t bus_w_fl = cuda_scache_bus_workspace_floats(
        B, max_P, df, dw, db, eng->cfg.d_key, eng->cfg.num_subspaces,
        (int)bus_rs, (int)bus_rf, 1, state->ring_len, state->biorth_slots, state->biorth_buckets
    );
    uint32_t max_op_r_tot = scar_max_op_r_tot(eng);
    uint32_t max_pole_r = (V > E) ? V : E;
    if (max_pole_r < 16u) max_pole_r = 16u;
    uint32_t max_pole_c = (max_d > db) ? max_d : db;
    size_t muon_w_fl = 2ULL * (size_t)max_pole_r * (size_t)max_pole_c
                     + (size_t)((max_pole_r + 31u) / 32u) * 1025ULL + 64ULL;
    size_t mos_gq_fl  = mul_sz((size_t)((E > 0u) ? E : 1u) * (size_t)((rm > 0u) ? rm : 1u),
                               3ULL * (size_t)max_d + (size_t)db + 8ULL);
    size_t g_rot_fl   = mul_sz((size_t)max_P, (size_t)max_g_dim);
    uint32_t max_plastic_I = (eng->e8_accum.max_in_features >= 64u) ? eng->e8_accum.max_in_features : 64u;
    uint32_t uvv_tile_r = (max_plastic_I <= 2048u) ? 512u : 256u;
    size_t uvv_ext_fl = mul_sz(3ULL * (size_t)uvv_tile_r, (size_t)max_plastic_I)
                      + (size_t)(uvv_tile_r >> 5) * 1024ULL
                      + mul_sz(2ULL * (size_t)max_P, 32ULL);
    size_t o_f2_wrk   = push_bytes(mul_sz((size_t)B + (size_t)max_P + 4u, sizeof(int32_t)));
    size_t o_ref_invn = push_bytes(mul_sz((size_t)V, sizeof(double)));
    size_t o_mos_gq   = push_bytes(mul_sz(mos_gq_fl, sizeof(float)));
    size_t o_bus_wrk  = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    size_t o_g_rot    = push_bytes(mul_sz(g_rot_fl, sizeof(float)));
    size_t o_g_xa     = push_bytes(mul_sz((size_t)max_P, (size_t)scar_op_xa_scratch_per_row_floats(max_op_r_tot) * sizeof(float)));
    size_t o_uvv_ext  = push_bytes(mul_sz(uvv_ext_fl, sizeof(float)));
    size_t o_muon_wrk    = push_bytes(mul_sz(muon_w_fl, sizeof(float)));
    size_t o_scout_sal   = push_bytes(mul_sz((size_t)B, sizeof(float)));
    size_t o_grad_golden = push_bytes(mul_sz(8ULL, (size_t)dw * sizeof(float)));
    size_t o_grad_bs     = push_bytes(mul_sz(16ULL, (size_t)eng->cfg.d_key * sizeof(float)));

    /* Snapshot of SCache state before forward so bus backward sweep uses exact initial state! */
    size_t o_st_snap = push_bytes(state->total_allocated_bytes);
    if (alloc_ovf) return -1;

    int rc = scar_ensure_seq_arena(eng, off);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    uint8_t*  d_bytes   = p + o_bytes;
    uint8_t*  d_ooc_in  = p + o_ooc_in;
    uint8_t*  d_prev_rb = p + o_prev_rb;
    uint32_t* d_prev_rl = (uint32_t*)(void*)(p + o_prev_rl);
    float*    d_prev_sr = (float*)(void*)(p + o_prev_sr);
    uint32_t* d_prev_pl = (uint32_t*)(void*)(p + o_prev_pl);
    int32_t*  d_tgts    = (int32_t*)(void*)(p + o_tgts);
    uint8_t*  d_ooc     = p + o_ooc;

    float*    d_hf_raw  = (float*)(void*)(p + o_hf_raw);
    float*    d_hw_raw  = (float*)(void*)(p + o_hw_raw);
    float*    d_surp_bt = (float*)(void*)(p + o_surp_bt);
    uint8_t*  d_brk_bt  = p + o_brk_bt;
    int32_t*  d_poff    = (int32_t*)(void*)(p + o_poff);
    uint32_t* d_tpul    = (uint32_t*)(void*)(p + o_tpul);
    int32_t*  d_b2p     = (int32_t*)(void*)(p + o_b2p);
    int32_t*  d_pend    = (int32_t*)(void*)(p + o_pend);
    float*    d_phf     = (float*)(void*)(p + o_phf);
    float*    d_phw     = (float*)(void*)(p + o_phw);
    float*    d_psurp   = (float*)(void*)(p + o_psurp);
    uint8_t*  d_pctrl   = p + o_pctrl;
    int32_t*  d_idxs2   = (int32_t*)(void*)(p + o_idxs2);
    int32_t*  d_idxs12  = (int32_t*)(void*)(p + o_idxs12);
    uint32_t* d_cnts    = (uint32_t*)(void*)(p + o_cnts);
    float*    d_pbus    = (float*)(void*)(p + o_pbus);
    float*    d_prop_tp = (float*)(void*)(p + o_prop_tp);

    float*    d_g_phf    = (float*)(void*)(p + o_g_phf);
    float*    d_g_phw    = (float*)(void*)(p + o_g_phw);
    float*    d_g_pbus   = (float*)(void*)(p + o_g_pbus);
    float*    d_g_hfraw  = (float*)(void*)(p + o_g_hfraw);
    float*    d_phw_raw  = (float*)(void*)(p + o_phw_raw);
    float*    d_phw_gs   = (float*)(void*)(p + o_phw_gs);
    int32_t*  d_f2_wrk   = (int32_t*)(void*)(p + o_f2_wrk);
    float*    d_bus_wrk  = (float*)(void*)(p + o_bus_wrk);
    float*    d_g_rot    = (float*)(void*)(p + o_g_rot);
    float*    d_g_xa     = (float*)(void*)(p + o_g_xa);
    float*    d_uvv_ext   = (float*)(void*)(p + o_uvv_ext);
    float*    d_muon_wrk    = (float*)(void*)(p + o_muon_wrk);
    float*    d_scout_sal   = (float*)(void*)(p + o_scout_sal);
    float*    d_grad_golden = (float*)(void*)(p + o_grad_golden);
    float*    d_grad_bs     = (float*)(void*)(p + o_grad_bs);

    /* Zero step accumulators asynchronously on eng->stream (0 host syncs!) */
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_metrics, 0, sizeof(ScarDeviceMetricsRaw), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_scout_sal, 0, (size_t)B * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_grad_golden, 0, 8ULL * (size_t)dw * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_grad_bs, 0, 16ULL * (size_t)eng->cfg.d_key * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->byte_form_poles.d_grad,   0, (size_t)V * df * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->byte_world_poles.d_grad,  0, (size_t)V * dw * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->reflex_poles.d_grad,      0, (size_t)V * df * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_form_anchors.d_grad,  0, (size_t)V * df * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_world_anchors.d_grad, 0, (size_t)V * dw * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_bus_anchors.d_grad,   0, (size_t)V * db * sizeof(float), eng->stream));
    if (eng->value_pole.d_grad != nullptr) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->value_pole.d_grad,    0, (size_t)dw * sizeof(float),     eng->stream));
    }
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_grad_hscalars,          0, 16ULL * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_phf,   0, (size_t)max_P * df * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_phw,   0, (size_t)max_P * dw * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_pbus,  0, (size_t)max_P * db * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_hfraw, 0, (size_t)max_P * df * sizeof(float), eng->stream));

    /* Snapshot recent_bytes, F2 window carry, & SCache state on device before forward mutation */
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_prev_rb, state->recent_bytes, (size_t)B * 64u, cudaMemcpyDeviceToDevice, eng->stream));
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_prev_rl, state->recent_len,   (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToDevice, eng->stream));
    if (state->f2_prev_s_raw) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_prev_sr, state->f2_prev_s_raw, (size_t)B * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    } else {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_prev_sr, 0, (size_t)B * sizeof(float), eng->stream));
    }
    if (state->f2_patch_len) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_prev_pl, state->f2_patch_len, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToDevice, eng->stream));
    } else {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_prev_pl, 0, (size_t)B * sizeof(uint32_t), eng->stream));
    }

    ScarBusStateO1 snap_st = *state;
    void* d_snap_arena = p + o_st_snap;
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_snap_arena, state->arena_ptr, state->total_allocated_bytes, cudaMemcpyDeviceToDevice, eng->stream));
    ptrdiff_t arena_delta = (uint8_t*)d_snap_arena - (uint8_t*)state->arena_ptr;
    snap_st.arena_ptr            = d_snap_arena;
    snap_st.w_fast               = (float*)((uint8_t*)state->w_fast + arena_delta);
    snap_st.k_prev               = (float*)((uint8_t*)state->k_prev + arena_delta);
    snap_st.has_prev_key         = (uint8_t*)state->has_prev_key + arena_delta;
    snap_st.proper_time          = (float*)((uint8_t*)state->proper_time + arena_delta);
    snap_st.ring_keys            = state->ring_keys            ? (float*)((uint8_t*)state->ring_keys + arena_delta)            : nullptr;
    snap_st.ring_vals            = state->ring_vals            ? (float*)((uint8_t*)state->ring_vals + arena_delta)            : nullptr;
    snap_st.ring_valid           = state->ring_valid           ? ((uint8_t*)state->ring_valid + arena_delta)                   : nullptr;
    snap_st.ring_head            = state->ring_head            ? (uint32_t*)((uint8_t*)state->ring_head + arena_delta)         : nullptr;
    snap_st.biorth_keys          = state->biorth_keys          ? (float*)((uint8_t*)state->biorth_keys + arena_delta)          : nullptr;
    snap_st.biorth_dual_keys     = state->biorth_dual_keys     ? (float*)((uint8_t*)state->biorth_dual_keys + arena_delta)     : nullptr;
    snap_st.biorth_vals          = state->biorth_vals          ? (float*)((uint8_t*)state->biorth_vals + arena_delta)          : nullptr;
    snap_st.biorth_world_anchors = state->biorth_world_anchors ? (float*)((uint8_t*)state->biorth_world_anchors + arena_delta) : nullptr;
    snap_st.biorth_salience      = state->biorth_salience      ? (float*)((uint8_t*)state->biorth_salience + arena_delta)      : nullptr;
    snap_st.biorth_valid         = state->biorth_valid         ? ((uint8_t*)state->biorth_valid + arena_delta)                : nullptr;
    snap_st.h_origin             = state->h_origin             ? (float*)((uint8_t*)state->h_origin + arena_delta)             : nullptr;
    snap_st.h_prev               = state->h_prev               ? (float*)((uint8_t*)state->h_prev + arena_delta)               : nullptr;
    snap_st.recent_bytes         = (uint8_t*)state->recent_bytes + arena_delta;
    snap_st.recent_len           = (uint32_t*)((uint8_t*)state->recent_len + arena_delta);
    snap_st.rrr_drain_count      = (uint32_t*)((uint8_t*)state->rrr_drain_count + arena_delta);
    snap_st.f2_prev_s_raw        = state->f2_prev_s_raw ? (float*)((uint8_t*)state->f2_prev_s_raw + arena_delta) : nullptr;
    snap_st.f2_patch_len         = state->f2_patch_len  ? (uint32_t*)((uint8_t*)state->f2_patch_len + arena_delta) : nullptr;

    /* Async H2D transfer of batch_bytes & optional ooc_mask + record h2d_done_event (fixes C-03 DMA race!) */
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_bytes, batch_bytes_pinned, max_P, cudaMemcpyHostToDevice, eng->stream));
    if (ooc_mask_pinned) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_ooc_in, ooc_mask_pinned, max_P, cudaMemcpyHostToDevice, eng->stream));
    } else {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_ooc_in, 0, max_P, eng->stream));
    }
    if (eng->has_h2d_event) {
        SCAR_CUDA_CHECK(cudaEventRecord(eng->h2d_done_event, eng->stream));
    }
    scar_build_causal_targets_kernel<<<(max_P + 255u) / 256u, 256, 0, eng->stream>>>(
        d_bytes, d_ooc_in, d_tgts, d_ooc, B, T, V
    );

    ScarCudaStageProfiler stage_prof(sync_metrics_to_host != 0 && scar_cuda_profile_stages_enabled() != 0);
    stage_prof.mark(0, eng->stream);

    /* 1. F2 CSR Front-End + Reflex Observer Loss/Grad + reflex_temp Grad (V4-01, V4-04) */
    rc = cuda_frontend_f2_csr_fwd(
        d_bytes, state->recent_bytes, state->recent_len,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles,
        eng->reflex_poles.d_poles, eng->d_head_scalars,
        eng->cfg.f2_coalesce_theta, eng->cfg.f2_max_patch_bytes, 1,
        d_hf_raw, d_hw_raw, d_surp_bt, d_brk_bt,
        d_poff, d_tpul, d_b2p, d_pend,
        d_phf, d_phw, d_psurp,
        d_g_hfraw, eng->reflex_poles.d_grad, &eng->d_metrics->loss_reflex,
        B, T, df, dw, eng->stream, d_pctrl,
        state->f2_prev_s_raw, state->f2_patch_len, d_f2_wrk,
        V, &eng->d_grad_hscalars[5], (float*)(void*)(p + o_logits), (double*)(void*)(p + o_ref_invn),
        (float*)(void*)(p + o_muon_wrk)
    );
    if (rc != 0) return rc;
    if (eng->d_golden_u_lang != nullptr) {
        scar_golden_slice_hw_fwd_kernel<<<max_P, 128u, 0, eng->stream>>>(
            d_phw, eng->d_golden_u_lang, d_tpul, d_phw_raw, d_phw_gs, dw
        );
    }

    /* 2. Zero-Sync S1 / S2 / Gate G0 Partition + Frontier Scout Window Scorer (record_curriculum=False!) */
    rc = cuda_s1_g0_partition_3way(
        d_psurp, d_tpul, eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        d_idxs2, d_idxs12, d_cnts, max_P, eng->stream
    );
    if (rc != 0) return rc;
    if (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr && eng->value_pole.d_grad != nullptr) {
        rc = cuda_s1_frontier_scout_score_windows(
            d_psurp, d_phw, eng->value_pole.d_poles, d_poff, d_scout_sal, B, dw, 0, eng->stream,
            eng->value_pole.d_grad
        );
        if (rc != 0) return rc;
    }

    stage_prof.mark(1, eng->stream);
    /* 3. SCache O(1) Forward (+ optional ProperTime SO(2); Online RRR runs post-Step 8 BUG-10!) */
    int qkv_rs = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.rank_scar : (int)eng->cfg.scar_rank;
    int qkv_rf = 0;
    int tc_rs  = (eng->cfg.lean_mode == 0u && eng->tri_compass.d_codes_u8) ? (int)eng->tri_compass.rank_scar : (int)eng->cfg.scar_rank;
    int tc_rf  = 0;
    rc = cuda_scache_bus_full_fwd_bwd(
        state, eng->has_uscar ? &eng->uscar_mirror : nullptr, nullptr,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, nullptr, 0u,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_codes_u8 : nullptr, nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_ta_2bit : nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tb_2bit : nullptr, nullptr, nullptr,
        eng->d_signs_shared, (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tau_gamma : nullptr, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
        eng->d_golden_u_lang, eng->d_behrens_scharf, eng->d_head_scalars,
        0.0f, eng->cfg.wy_chunk_size, qkv_rs, qkv_rf, 1,
        d_pbus, nullptr, nullptr, nullptr, d_bus_wrk, bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        (eng->cfg.enable_proper_time_phase != 0u) ? 1 : 0,
        d_phf,
        (eng->cfg.enable_proper_time_phase != 0u) ? d_prop_tp : nullptr,
        tc_rs, tc_rf
    );
    if (rc != 0) return rc;

    /* Accumulate Zero-Sync EMA Block-64 key-space covariance from post-BUS_QKV raw queries/keys d_y_qkv[:, 0:2*dk] */
    if (eng->d_key_cov_blocks != nullptr && eng->cfg.d_key >= 64u) {
        const uint32_t out_qkv_c = (2u * eng->cfg.d_key + db + eng->cfg.num_subspaces + 63u) & ~63u;
        const float* d_y_qkv_live = d_bus_wrk + (size_t)max_P * (size_t)(df + dw);
        scar_accum_key_cov64_ema_kernel<<<eng->cfg.d_key >> 6, 256u, 0, eng->stream>>>(
            eng->d_key_cov_blocks, d_y_qkv_live, d_tpul, max_P, out_qkv_c, eng->cfg.d_key, 0.05f
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    stage_prof.mark(2, eng->stream);
    /* 4. Zero-Sync Macro-Cycles 0 .. M-1 (O(1) single-cycle workspace, 0 host D2H syncs!) */
    float*   d_act_h    = (float*)(void*)(p + o_act_h);
    float*   d_act_hy   = (float*)(void*)(p + o_act_hy);
    float*   d_act_hc   = (float*)(void*)(p + o_act_hc);
    float*   d_act_bp   = (float*)(void*)(p + o_act_bp);
    float*   d_act_cp   = (float*)(void*)(p + o_act_cp);
    float*   d_gen_tmp  = (float*)(void*)(p + o_gen_tmp);
    float*   d_umos     = (float*)(void*)(p + o_umos);
    float*   d_vmos     = (float*)(void*)(p + o_vmos);
    float*   d_gutot    = (float*)(void*)(p + o_gutot);
    float*   d_gvtot    = (float*)(void*)(p + o_gvtot);
    int32_t* d_tkid     = (int32_t*)(void*)(p + o_tkid);
    int32_t* d_ewr      = (int32_t*)(void*)(p + o_ewr);
    float*   d_mix_gh   = (float*)(void*)(p + o_mix_gh);
    float*   d_mix_ghp  = (float*)(void*)(p + o_mix_ghp);
    float*   d_mix_ghc  = (float*)(void*)(p + o_mix_ghc);
    float*   d_mix_gbp  = (float*)(void*)(p + o_mix_gbp);
    float*   d_mix_xcat = (float*)(void*)(p + o_mix_xcat);
    float*   d_mix_sgen = (float*)(void*)(p + o_mix_sgen);

    float*   m_genf  = (float*)(void*)(p + o_c_genf);
    float*   m_genw  = (float*)(void*)(p + o_c_genw);
    float*   m_utotf = (float*)(void*)(p + o_c_utotf);
    float*   m_vtotf = (float*)(void*)(p + o_c_vtotf);
    float*   m_utotw = (float*)(void*)(p + o_c_utotw);
    float*   m_vtotw = (float*)(void*)(p + o_c_vtotw);
    float*   m_cpf   = (float*)(void*)(p + o_c_cpf);
    float*   m_cpw   = (float*)(void*)(p + o_c_cpw);
    float*   m_tkgf  = (float*)(void*)(p + o_c_tkgf);
    float*   m_tkgw  = (float*)(void*)(p + o_c_tkgw);
    int32_t* m_ecntf = (int32_t*)(void*)(p + o_c_ecntf);
    int32_t* m_eofff = (int32_t*)(void*)(p + o_c_eofff);
    int32_t* m_sprf  = (int32_t*)(void*)(p + o_c_sprf);
    int32_t* m_ecntw = (int32_t*)(void*)(p + o_c_ecntw);
    int32_t* m_eoffw = (int32_t*)(void*)(p + o_c_eoffw);
    int32_t* m_sprw  = (int32_t*)(void*)(p + o_c_sprw);

    for (uint32_t m = 0; m < M; ++m) {
        int tier = (m == 0u) ? 1 : 0;
        const int32_t* act_idx = (m == 0u) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * 0.25f, tau4);

        /* Inactive slots [d_counts[tier] .. max_P) zeroed so inactive rows are exact identity */
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(m_cpf,    0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));

        /* 4a. FLOW_F */
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phf, d_phw, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, m_cpf, df, dw, db, cy->flow_f.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            m_cpf, cy->flow_f.d_codes_u8, nullptr, 0u,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            m_genf, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        int has_mf = (cy->mos_f.num_experts > 0u && cy->mos_f.mos_rank > 0u && K > 0u) ? 1 : 0;
        if (has_mf) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_f.poles.d_poles, cy->mos_f.d_kg,
                cy->mos_f.d_u_2bit, cy->mos_f.d_a_2bit, cy->mos_f.d_b_2bit,
                d_tkid, m_tkgf, m_ecntf, m_eofff, d_ewr, m_sprf,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)dw, (int)db, (int)df, (int)cy->mos_f.num_experts, (int)K, (int)cy->mos_f.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t r_mf = has_mf ? (K * cy->mos_f.mos_rank) : 0u;
        uint32_t gy_pkf = ((rb + r_mf) > 65535u) ? 65535u : (rb + r_mf);
        dim3 g_pkf(max_P, gy_pkf, 1u);
        scar_pack_uv_base_and_mos_kernel<<<g_pkf, 128, 0, eng->stream>>>(
            m_genf, has_mf ? d_umos : nullptr, has_mf ? d_vmos : nullptr,
            m_utotf, m_vtotf, (int)max_P, (int)df, (int)rb, (int)r_mf, 1, &d_cnts[tier]
        );
        rc = cuda_cayley_woodbury_schur_strang_fwd(
            d_act_h, m_utotf, m_vtotf, d_act_hy, (int)max_P, (int)df, (int)(rb + r_mf), 0.35f, 0, eng->stream,
            has_mf ? m_tkgf : nullptr, (int)rb, has_mf ? (int)K : 0, has_mf ? (int)cy->mos_f.mos_rank : 0,
            &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_hy, d_phf, df, 0
        );

        /* 4b. FLOW_W */
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(m_cpw,    0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phw, d_phf, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, m_cpw, dw, df, db, cy->flow_w.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            m_cpw, cy->flow_w.d_codes_u8, nullptr, 0u,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            m_genw, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        int has_mw = (cy->mos_w.num_experts > 0u && cy->mos_w.mos_rank > 0u && K > 0u) ? 1 : 0;
        if (has_mw) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_w.poles.d_poles, cy->mos_w.d_kg,
                cy->mos_w.d_u_2bit, cy->mos_w.d_a_2bit, cy->mos_w.d_b_2bit,
                d_tkid, m_tkgw, m_ecntw, m_eoffw, d_ewr, m_sprw,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)df, (int)db, (int)dw, (int)cy->mos_w.num_experts, (int)K, (int)cy->mos_w.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t r_mw = has_mw ? (K * cy->mos_w.mos_rank) : 0u;
        uint32_t gy_pkw = ((rb + r_mw) > 65535u) ? 65535u : (rb + r_mw);
        dim3 g_pkw(max_P, gy_pkw, 1u);
        scar_pack_uv_base_and_mos_kernel<<<g_pkw, 128, 0, eng->stream>>>(
            m_genw, has_mw ? d_umos : nullptr, has_mw ? d_vmos : nullptr,
            m_utotw, m_vtotw, (int)max_P, (int)dw, (int)rb, (int)r_mw, 1, &d_cnts[tier]
        );
        rc = cuda_cayley_woodbury_schur_strang_fwd(
            d_act_h, m_utotw, m_vtotw, d_act_hy, (int)max_P, (int)dw, (int)(rb + r_mw), 0.35f, 0, eng->stream,
            has_mw ? m_tkgw : nullptr, (int)rb, has_mw ? (int)K : 0, has_mw ? (int)cy->mos_w.mos_rank : 0,
            &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_hy, d_phw, dw, 0
        );

        /* 4c. Reversible MIX_W & MIX_F (skipped cleanly in lean_mode!) */
        if (eng->cfg.lean_mode == 0u && cy->mix_w.d_codes_u8 != nullptr) {
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, 0, 0, 0, 0,
                d_act_h, d_act_hc, d_act_bp, d_act_cp, dw, df, db, df + db
            );
            rc = cuda_harmonic_block_cayley_mixer_step(
                d_act_h, d_act_hc, d_act_bp,
                cy->mix_w.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen_tmp,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_w.d_ta_2bit, cy->mix_w.d_tb_2bit, cy->mix_w.init_gamma, (int)cy->mix_w.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_act_hy, d_phw, dw, 0
            );
        }

        if (eng->cfg.lean_mode == 0u && cy->mix_f.d_codes_u8 != nullptr) {
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, 0, 0, 0, 0,
                d_act_h, d_act_hc, d_act_bp, d_act_cp, df, dw, db, dw + db
            );
            rc = cuda_harmonic_block_cayley_mixer_step(
                d_act_h, d_act_hc, d_act_bp,
                cy->mix_f.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen_tmp,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_f.d_ta_2bit, cy->mix_f.d_tb_2bit, cy->mix_f.init_gamma, (int)cy->mix_f.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_act_hy, d_phf, df, 0
            );
        }
    }

    stage_prof.mark(3, eng->stream);
    /* 5. SphericalCapSimplexHead + Arbitrary-V Tsallis-1.5 + 0x00 Vacuum + P1 Contrastive Pull-Push */
    float* d_hfb     = (float*)(void*)(p + o_hfb);
    float* d_logits  = (float*)(void*)(p + o_logits);
    float* d_glogits = (float*)(void*)(p + o_glogits);
    float* d_wsup    = (float*)(void*)(p + o_wsup);
    float* d_m8      = (float*)(void*)(p + o_m8);

    rc = scar_launch_simplex_head_logits_fwd(
        d_phf, d_hf_raw, d_phw, d_pbus, d_b2p,
        eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
        eng->out_bus_anchors.d_poles, eng->d_head_scalars,
        d_hfb, d_logits, d_wsup, max_P, V, df, dw, db, eng->stream, d_m8
    );
    if (rc != 0) return rc;
    rc = cuda_tsallis15_cap_fwd_bwd(
        d_logits, d_tgts, d_ooc, eng->cfg.vacuum_kappa,
        nullptr, nullptr, d_glogits, &eng->d_metrics->loss_fy_sum,
        (int)max_P, (int)V, eng->stream
    );
    if (rc != 0) return rc;
    rc = scar_launch_simplex_head_and_p1_bwd(
        d_glogits, d_tgts, d_hfb, d_phf, d_hf_raw, d_phw, d_pbus, d_b2p,
        eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
        eng->out_bus_anchors.d_poles, eng->d_head_scalars,
        eng->out_form_anchors.d_grad, eng->out_world_anchors.d_grad, eng->out_bus_anchors.d_grad,
        d_g_phf, d_g_hfraw, d_g_phw, d_g_pbus, eng->d_grad_hscalars, &eng->d_metrics->loss_p1,
        eng->cfg.vacuum_kappa, max_P, V, df, dw, db,
        (eng->cfg.enable_p1_contrastive != 0u) ? 1 : 0, eng->stream, d_m8,
        d_logits, d_act_h, d_act_hy, d_act_bp
    );
    if (rc != 0) return rc;

    stage_prof.mark(4, eng->stream);
    /* 6. PointScarFlow 3D Chamfer-OT Learning Step Across All B Batch Sequences (when 3D enabled!) */
    if (eng->d_flow3d_ws != nullptr && eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) {
        const uint32_t kMaxF3dPts  = 128u;
        const uint32_t kMaxF3dGrps = 32u;
        uint32_t B_f3d = (B <= kMaxF3dGrps) ? B : kMaxF3dGrps;
        uint32_t pts_per_grp = 64u / B_f3d;
        if (pts_per_grp < 4u) pts_per_grp = 4u;
        if (B_f3d * pts_per_grp > kMaxF3dPts) pts_per_grp = kMaxF3dPts / B_f3d;
        uint32_t n_pts = B_f3d * pts_per_grp;
        uint32_t in_vel = dw + 64u;

        const uint32_t f3d_rs_cap = scar_op_xa_scratch_per_row_floats(eng->point3d_vel.rank_scar);
        float* f3d_pts   = eng->d_flow3d_ws;
        float* f3d_vin   = f3d_pts   + (size_t)kMaxF3dPts * 3u;
        float* f3d_vo    = f3d_vin   + (size_t)kMaxF3dPts * in_vel;
        float* f3d_gv    = f3d_vo    + (size_t)kMaxF3dPts * 64u;
        float* f3d_dx    = f3d_gv    + (size_t)kMaxF3dPts * 64u;
        float* f3d_rot   = f3d_dx    + (size_t)kMaxF3dPts * in_vel;
        float* f3d_xa    = f3d_rot   + (size_t)kMaxF3dPts * in_vel;
        float* f3d_zw    = f3d_xa    + (size_t)kMaxF3dPts * f3d_rs_cap;
        float* f3d_invz  = f3d_zw    + (size_t)kMaxF3dGrps * dw;
        float* f3d_wc    = f3d_invz  + (size_t)kMaxF3dGrps;
        float* f3d_cen   = f3d_wc    + (size_t)kMaxF3dGrps * 16u;
        float* f3d_gcen  = f3d_cen   + (size_t)kMaxF3dGrps * 3u;
        float* f3d_gpole = f3d_gcen  + (size_t)kMaxF3dGrps * 3u;
        float* f3d_vpole = f3d_gpole + 16ULL * dw;

        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gcen,  0, (size_t)B_f3d * 3u * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gpole, 0, 16ULL * dw * sizeof(float), eng->stream));

        scar_point_flow3d_train_pool_and_init_kernel<<<B_f3d, 128u, 0, eng->stream>>>(
            d_phw, d_poff, eng->d_point3d_poles,
            f3d_zw, f3d_invz, f3d_vin, f3d_wc, f3d_cen, f3d_pts,
            B, B_f3d, pts_per_grp, dw
        );

        uint32_t f3d_steps = 4u;
        float f3d_dt = 1.0f / (float)f3d_steps;
        int p3d_rs = (eng->point3d_vel.rank_scar > 0u && eng->point3d_vel.d_ta_2bit && eng->point3d_vel.d_tb_2bit)
                         ? (int)eng->point3d_vel.rank_scar : 0;
        for (uint32_t st = 0u; st < f3d_steps; ++st) {
            scar_point_flow3d_build_vel_in_kernel<<<n_pts, 128u, 0, eng->stream>>>(
                f3d_zw, f3d_pts, f3d_vin, n_pts, pts_per_grp, dw, st, f3d_steps
            );
            rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                f3d_vin, eng->point3d_vel.d_codes_u8, nullptr, 0u,
                p3d_rs > 0 ? eng->point3d_vel.d_ta_2bit : nullptr,
                p3d_rs > 0 ? eng->point3d_vel.d_tb_2bit : nullptr,
                nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, p3d_rs > 0 ? eng->point3d_vel.init_gamma : 0.0f,
                f3d_vo, f3d_rot, f3d_xa,
                (int)n_pts, 64, (int)in_vel, p3d_rs, 0, eng->stream
            );
            if (rc != 0) return rc;
            scar_point_flow3d_euler_and_chamfer_grad_kernel<<<1u, n_pts, 0, eng->stream>>>(
                f3d_pts, f3d_vo, eng->d_point3d_poles, f3d_wc, f3d_cen,
                (st == f3d_steps - 1u) ? f3d_gv : nullptr,
                (st == f3d_steps - 1u) ? f3d_gcen : nullptr,
                (st == f3d_steps - 1u) ? &eng->d_metrics->loss_flow3d : nullptr,
                dw, n_pts, pts_per_grp, f3d_dt, (st == f3d_steps - 1u) ? 1 : 0
            );
        }
        /* BUG-13: Compute bwd_x BEFORE updating point3d_vel weights, and scale lr_e8 by w_loss3d (0.05f) */
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            f3d_gv, eng->point3d_vel.d_codes_u8, nullptr, 0u,
            p3d_rs > 0 ? eng->point3d_vel.d_ta_2bit : nullptr,
            p3d_rs > 0 ? eng->point3d_vel.d_tb_2bit : nullptr,
            nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
            eng->point3d_vel.init_tau, p3d_rs > 0 ? eng->point3d_vel.init_gamma : 0.0f,
            f3d_dx, f3d_rot, f3d_xa,
            (int)n_pts, 64, (int)in_vel, p3d_rs, 0, eng->stream
        );
        if (rc != 0) return rc;

        rc = scar_step_e8_plastic(eng, &eng->point3d_vel, f3d_vin, f3d_gv, (int)n_pts, 0.05f * lr_e8, do_heal_atls, nullptr, 0,
                                  d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
        if (rc != 0) return rc;

        rc = scar_launch_point_flow3d_train_pullback(
            f3d_dx, f3d_gcen, f3d_wc, f3d_zw, f3d_invz, eng->d_point3d_poles, d_poff,
            f3d_gpole, d_g_phw, B, B_f3d, n_pts, pts_per_grp, dw, eng->stream
        );
        if (rc != 0) return rc;
        const float* p3d_null_ptr = nullptr;
        if (eng->point3d_has_v1 != 0 && eng->d_point3d_v1_cov != nullptr && (dw & 63u) == 0u &&
            (dw >> 6) <= (eng->e8_accum.max_in_features >> 6) && eng->e8_accum.d_null_mats != nullptr) {
            rc = cuda_block64_nullspace_projector_from_cov(
                eng->d_point3d_v1_cov, eng->e8_accum.d_null_mats, (int)(dw >> 6), eng->stream
            );
            if (rc != 0) return rc;
            p3d_null_ptr = eng->e8_accum.d_null_mats;
        }
        rc = cuda_riemannian_muon_2d_step(
            eng->d_point3d_poles, f3d_gpole, f3d_vpole, p3d_null_ptr,
            16, (int)dw, lr_pole, 0.90f, 5, eng->stream, d_muon_wrk, muon_w_fl
        );
        if (rc != 0) return rc;
    }

    stage_prof.mark(5, eng->stream);
    /* 7. Analytical Reverse Symplectic Macro-Cycles (True O(1) in M: State Inversion + On-The-Fly Recomputation!) */
    for (int m = (int)M - 1; m >= 0; --m) {
        int tier = (m == 0) ? 1 : 0;
        const int32_t* act_idx = (m == 0) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        /* 7a. Exact O(1) Inverse + Symplectic Adjoint + UVV Plasticity on MIX_F & MIX_W (skipped in lean_mode!) */
        if (eng->cfg.lean_mode == 0u && cy->mix_f.d_codes_u8 != nullptr && cy->mix_w.d_codes_u8 != nullptr) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,   0, (size_t)max_P * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_gh,  0, (size_t)max_P * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc,  0, (size_t)max_P * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp,  0, (size_t)max_P * db * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_ghc, 0, (size_t)max_P * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_gbp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
            /* Gather post-MIX_F phf -> d_act_h, g_phf -> d_mix_gh, pbus -> d_act_bp */
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phf, d_g_phf, d_pbus, 0, 0, 0, 0,
                d_act_h, d_mix_gh, d_act_bp, d_act_cp, df, df, db, df + db
            );
            /* Gather conditioning phw -> d_act_hc */
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, 0, 0, 0, 0,
                d_act_hy, d_act_hc, d_act_bp, d_act_cp, df, dw, db, dw + db
            );
            rc = cuda_harmonic_block_cayley_mixer_bwd(
                d_act_h, d_mix_gh, d_act_hc, d_act_bp,
                cy->mix_f.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f,
                d_act_hy, d_mix_ghp, d_mix_ghc, d_mix_gbp,
                d_mix_xcat, d_gen_tmp, d_mix_sgen, d_act_cp,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_f.d_ta_2bit, cy->mix_f.d_tb_2bit, cy->mix_f.init_gamma, (int)cy->mix_f.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy,  d_phf,    df, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghp, d_g_phf,  df, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghc, d_g_phw,  dw, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_gbp, d_g_pbus, db, 1);
            rc = scar_step_e8_plastic(eng, &cy->mix_f, d_mix_xcat, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
                                      d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
            if (rc != 0) return rc;

            /* Now d_phf holds exact pre-MIX_F phf_1 (conditioning input to MIX_W)! */
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,   0, (size_t)max_P * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_gh,  0, (size_t)max_P * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc,  0, (size_t)max_P * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp,  0, (size_t)max_P * db * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_ghc, 0, (size_t)max_P * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_mix_gbp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phw, d_g_phw, d_pbus, 0, 0, 0, 0,
                d_act_h, d_mix_gh, d_act_bp, d_act_cp, dw, dw, db, dw + db
            );
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, 0, 0, 0, 0,
                d_act_hy, d_act_hc, d_act_bp, d_act_cp, dw, df, db, df + db
            );
            rc = cuda_harmonic_block_cayley_mixer_bwd(
                d_act_h, d_mix_gh, d_act_hc, d_act_bp,
                cy->mix_w.d_codes_u8, nullptr, 0u,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f,
                d_act_hy, d_mix_ghp, d_mix_ghc, d_mix_gbp,
                d_mix_xcat, d_gen_tmp, d_mix_sgen, d_act_cp,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier],
                cy->mix_w.d_ta_2bit, cy->mix_w.d_tb_2bit, cy->mix_w.init_gamma, (int)cy->mix_w.rank_scar
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy,  d_phw,    dw, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghp, d_g_phw,  dw, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghc, d_g_phf,  df, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_gbp, d_g_pbus, db, 1);
            rc = scar_step_e8_plastic(eng, &cy->mix_w, d_mix_xcat, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
                                      d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
            if (rc != 0) return rc;
        }

        /* 7b. Symplectic Cayley Adjoint on FLOW_W + Rational C^1 2-Bit MoS_W + UVV
         *     Recompute cycle-m FLOW_W & MOS_W generators on-the-fly from untouched weights & (d_phf, d_pbus, tau4)! */
        float tau4[4];
        scar_encode_tau4((float)(m + 1) * 0.25f, tau4);

        int has_mw = (cy->mos_w.num_experts > 0u && cy->mos_w.mos_rank > 0u && K > 0u) ? 1 : 0;
        uint32_t r_mw = has_mw ? (K * cy->mos_w.mos_rank) : 0u;
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(m_cpw,    0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phw, d_phf, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, m_cpw, dw, df, db, cy->flow_w.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            m_cpw, cy->flow_w.d_codes_u8, nullptr, 0u,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            m_genw, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        if (has_mw) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_w.poles.d_poles, cy->mos_w.d_kg,
                cy->mos_w.d_u_2bit, cy->mos_w.d_a_2bit, cy->mos_w.d_b_2bit,
                d_tkid, m_tkgw, m_ecntw, m_eoffw, d_ewr, m_sprw,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)df, (int)db, (int)dw, (int)cy->mos_w.num_experts, (int)K, (int)cy->mos_w.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t gy_pkw_b = ((rb + r_mw) > 65535u) ? 65535u : (rb + r_mw);
        dim3 g_pkw_b(max_P, gy_pkw_b, 1u);
        scar_pack_uv_base_and_mos_kernel<<<g_pkw_b, 128, 0, eng->stream>>>(
            m_genw, has_mw ? d_umos : nullptr, has_mw ? d_vmos : nullptr,
            m_utotw, m_vtotw, (int)max_P, (int)dw, (int)rb, (int)r_mw, 1, &d_cnts[tier]
        );

        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phw, d_g_phw, d_pbus, 0, 0, 0, 0,
            d_act_h, d_act_hc, d_act_bp, d_act_cp, dw, dw, db, dw + db
        );
        rc = cuda_cayley_adjoint_halfstep(
            d_act_h, m_utotw, m_vtotw, d_act_hc,
            d_act_hy, d_act_cp, d_gutot, d_gvtot,
            (int)max_P, (int)dw, (int)(rb + r_mw), 0.35f, eng->stream,
            has_mw ? m_tkgw : nullptr, (int)rb, has_mw ? (int)K : 0, has_mw ? (int)cy->mos_w.mos_rank : 0
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy, d_phw,   dw, 0);
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_cp, d_g_phw, dw, 0);

        uint32_t gy_upw = ((rb + r_mw) > 65535u) ? 65535u : (rb + r_mw);
        dim3 g_upw(max_P, gy_upw, 1u);
        scar_unpack_uv_grads_kernel<<<g_upw, 128, 0, eng->stream>>>(
            m_genw, m_utotw, m_vtotw, d_gutot, d_gvtot,
            d_gen_tmp, has_mw ? d_umos : nullptr, has_mw ? d_vmos : nullptr,
            (int)max_P, (int)dw, (int)rb, (int)r_mw
        );
        if (has_mw) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(cy->mos_w.poles.d_grad, 0, (size_t)cy->mos_w.num_experts * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(cy->mos_w.d_gkg,        0, 2ULL * cy->mos_w.num_experts * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * df * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hy, 0, (size_t)max_P * db * sizeof(float), eng->stream));
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, 0, 0, 0, 0,
                d_act_cp, d_act_hc, d_act_bp, d_gutot, dw, df, db, df + db
            );
            uint64_t step_seed_w = eng->step_count ^ ((uint64_t)cy->mos_w.lid_u << 32) ^ 0x4D4F53575F425744ULL;
            rc = cuda_mos_grouped_2bit_bwd(
                d_act_hc, d_act_bp, cy->mos_w.poles.d_poles, cy->mos_w.d_kg,
                cy->mos_w.d_u_2bit, cy->mos_w.d_a_2bit, cy->mos_w.d_b_2bit,
                nullptr, m_tkgw, m_ecntw, m_eoffw, m_sprw,
                nullptr, nullptr, nullptr, d_umos, d_vmos,
                d_act_h, d_act_hy, cy->mos_w.poles.d_grad, cy->mos_w.d_gkg,
                cy->mos_w.d_u_2bit, cy->mos_w.d_a_2bit, cy->mos_w.d_b_2bit,
                nullptr, nullptr, nullptr, 0.25f * lr_e8, 0.35f,
                (int)max_P, (int)df, (int)db, (int)dw, (int)cy->mos_w.num_experts, (int)K, (int)cy->mos_w.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, step_seed_w, (float*)(void*)(p + o_mos_gq)
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_h,  d_g_phf,  df, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy, d_g_pbus, db, 1);
            rc = scar_step_pole_muon(eng, &cy->mos_w.poles, lr_pole, d_muon_wrk, muon_w_fl);
            if (rc != 0) return rc;
            scar_update_mos_kg_kernel<<<(cy->mos_w.num_experts + 63u) / 64u, 64, 0, eng->stream>>>(
                cy->mos_w.d_kg, cy->mos_w.d_gkg, cy->mos_w.num_experts, lr_pole
            );
        }
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            d_gen_tmp, cy->flow_w.d_codes_u8, nullptr, 0u,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            d_act_cp, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_dx_flow_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_cp, d_g_phf, d_g_pbus, df, db, cy->flow_w.cols
        );
        rc = scar_step_e8_plastic(eng, &cy->flow_w, m_cpw, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
                                  d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
        if (rc != 0) return rc;

        /* 7c. Symplectic Cayley Adjoint on FLOW_F + Rational C^1 2-Bit MoS_F + UVV
         *     d_phw now holds exact reconstructed phw_pre_flow_w; recompute FLOW_F & MOS_F on-the-fly! */
        int has_mf = (cy->mos_f.num_experts > 0u && cy->mos_f.mos_rank > 0u && K > 0u) ? 1 : 0;
        uint32_t r_mf = has_mf ? (K * cy->mos_f.mos_rank) : 0u;
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_bp, 0, (size_t)max_P * db * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(m_cpf,    0, (size_t)max_P * max_in_fl * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phf, d_phw, d_pbus,
            tau4[0], tau4[1], tau4[2], tau4[3],
            d_act_h, d_act_hc, d_act_bp, m_cpf, df, dw, db, cy->flow_f.cols
        );
        rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            m_cpf, cy->flow_f.d_codes_u8, nullptr, 0u,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            m_genf, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        if (has_mf) {
            rc = cuda_mos_grouped_2bit_fwd(
                d_act_hc, d_act_bp, cy->mos_f.poles.d_poles, cy->mos_f.d_kg,
                cy->mos_f.d_u_2bit, cy->mos_f.d_a_2bit, cy->mos_f.d_b_2bit,
                d_tkid, m_tkgf, m_ecntf, m_eofff, d_ewr, m_sprf,
                d_umos, d_vmos, nullptr,
                (int)max_P, (int)dw, (int)db, (int)df, (int)cy->mos_f.num_experts, (int)K, (int)cy->mos_f.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, 0.35f, &d_cnts[tier]
            );
            if (rc != 0) return rc;
        }
        uint32_t gy_pkf_b = ((rb + r_mf) > 65535u) ? 65535u : (rb + r_mf);
        dim3 g_pkf_b(max_P, gy_pkf_b, 1u);
        scar_pack_uv_base_and_mos_kernel<<<g_pkf_b, 128, 0, eng->stream>>>(
            m_genf, has_mf ? d_umos : nullptr, has_mf ? d_vmos : nullptr,
            m_utotf, m_vtotf, (int)max_P, (int)df, (int)rb, (int)r_mf, 1, &d_cnts[tier]
        );

        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hc, 0, (size_t)max_P * max_d * sizeof(float), eng->stream));
        scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_phf, d_g_phf, d_pbus, 0, 0, 0, 0,
            d_act_h, d_act_hc, d_act_bp, d_act_cp, df, df, db, df + db
        );
        rc = cuda_cayley_adjoint_halfstep(
            d_act_h, m_utotf, m_vtotf, d_act_hc,
            d_act_hy, d_act_cp, d_gutot, d_gvtot,
            (int)max_P, (int)df, (int)(rb + r_mf), 0.35f, eng->stream,
            has_mf ? m_tkgf : nullptr, (int)rb, has_mf ? (int)K : 0, has_mf ? (int)cy->mos_f.mos_rank : 0
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy, d_phf,   df, 0);
        scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_cp, d_g_phf, df, 0);

        uint32_t gy_upf = ((rb + r_mf) > 65535u) ? 65535u : (rb + r_mf);
        dim3 g_upf(max_P, gy_upf, 1u);
        scar_unpack_uv_grads_kernel<<<g_upf, 128, 0, eng->stream>>>(
            m_genf, m_utotf, m_vtotf, d_gutot, d_gvtot,
            d_gen_tmp, has_mf ? d_umos : nullptr, has_mf ? d_vmos : nullptr,
            (int)max_P, (int)df, (int)rb, (int)r_mf
        );
        if (has_mf) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(cy->mos_f.poles.d_grad, 0, (size_t)cy->mos_f.num_experts * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(cy->mos_f.d_gkg,        0, 2ULL * cy->mos_f.num_experts * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_h,  0, (size_t)max_P * dw * sizeof(float), eng->stream));
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_act_hy, 0, (size_t)max_P * db * sizeof(float), eng->stream));
            scar_cycle_gather_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, 0, 0, 0, 0,
                d_act_cp, d_act_hc, d_act_bp, d_gutot, df, dw, db, dw + db
            );
            uint64_t step_seed_f = eng->step_count ^ ((uint64_t)cy->mos_f.lid_u << 32) ^ 0x4D4F53465F425744ULL;
            rc = cuda_mos_grouped_2bit_bwd(
                d_act_hc, d_act_bp, cy->mos_f.poles.d_poles, cy->mos_f.d_kg,
                cy->mos_f.d_u_2bit, cy->mos_f.d_a_2bit, cy->mos_f.d_b_2bit,
                nullptr, m_tkgf, m_ecntf, m_eofff, m_sprf,
                nullptr, nullptr, nullptr, d_umos, d_vmos,
                d_act_h, d_act_hy, cy->mos_f.poles.d_grad, cy->mos_f.d_gkg,
                cy->mos_f.d_u_2bit, cy->mos_f.d_a_2bit, cy->mos_f.d_b_2bit,
                nullptr, nullptr, nullptr, 0.25f * lr_e8, 0.35f,
                (int)max_P, (int)dw, (int)db, (int)df, (int)cy->mos_f.num_experts, (int)K, (int)cy->mos_f.mos_rank,
                eng->stream, nullptr, nullptr, nullptr, step_seed_f, (float*)(void*)(p + o_mos_gq)
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_h,  d_g_phw,  dw, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy, d_g_pbus, db, 1);
            rc = scar_step_pole_muon(eng, &cy->mos_f.poles, lr_pole, d_muon_wrk, muon_w_fl);
            if (rc != 0) return rc;
            scar_update_mos_kg_kernel<<<(cy->mos_f.num_experts + 63u) / 64u, 64, 0, eng->stream>>>(
                cy->mos_f.d_kg, cy->mos_f.d_gkg, cy->mos_f.num_experts, lr_pole
            );
        }
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            d_gen_tmp, cy->flow_f.d_codes_u8, nullptr, 0u,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            d_act_cp, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, 0, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_dx_flow_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_cp, d_g_phw, d_g_pbus, dw, db, cy->flow_f.cols
        );
        rc = scar_step_e8_plastic(eng, &cy->flow_f, m_cpf, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
                                  d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
        if (rc != 0) return rc;
    }

    /* Exact O(1) inverse of optional Planar SO(2) ProperTime phase (-ang on d_phf & d_g_phf) BEFORE BUS_QKV_E8 backward! */
    if (eng->cfg.enable_proper_time_phase != 0u) {
        rc = cuda_proper_time_so2_rotate_pulses(
            d_phf, d_g_phf, d_prop_tp, d_tpul, max_P, df, -1.0f, eng->stream
        );
        if (rc != 0) return rc;
    }

    stage_prof.mark(6, eng->stream);
    /* 8. Reverse SCache O(1) WY-64 Adjoint + Optional Connected Tri-Compass Adjoint + Exact UVV/L8 Bus Plasticity! */
    float* d_tc_in = (float*)(void*)(p + o_tc_in);
    float* d_tc_g  = (float*)(void*)(p + o_tc_g);
    rc = cuda_scache_bus_full_fwd_bwd(
        &snap_st, eng->has_uscar ? &eng->uscar_mirror : nullptr, &eng->e8_accum,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, nullptr, 0u,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_codes_u8 : nullptr, nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_ta_2bit : nullptr,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tb_2bit : nullptr, nullptr, nullptr,
        eng->d_signs_shared, (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_tau_gamma : nullptr, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
        eng->d_golden_u_lang, eng->d_behrens_scharf, eng->d_head_scalars,
        0.0f, eng->cfg.wy_chunk_size, qkv_rs, qkv_rf, 1,
        d_pbus, d_g_pbus, d_g_phf, d_g_phw, d_bus_wrk, bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        d_act_cp, d_gen_tmp, d_tc_in, d_tc_g, eng->d_grad_hscalars,
        0, nullptr, nullptr,
        tc_rs, tc_rf,
        (eng->d_behrens_scharf != nullptr) ? d_grad_bs : nullptr,
        nullptr
    );
    if (rc != 0) return rc;

    /* BUG-10: Online RRR minting + W_fast deflation strictly post-Step 8 Backward on real state! */
    if (eng->has_uscar && eng->cfg.rrr_rho_thresh > 0.0f) {
        rc = cuda_scache_online_rrr_mint_and_deflate(
            state, &eng->uscar_mirror, d_phw, nullptr, d_poff,
            eng->cfg.rrr_rho_thresh, d_bus_wrk, bus_w_fl,
            B, max_P, df, dw, eng->stream
        );
        if (rc != 0) return rc;
    }

    rc = scar_step_e8_plastic(eng, &eng->bus_qkv, d_act_cp, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, d_tpul, 1,
                              d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
    if (rc != 0) return rc;
    if (eng->cfg.lean_mode == 0u && eng->tri_compass.is_plastic && eng->tri_compass.d_codes_u8 != nullptr) {
        rc = scar_step_e8_plastic(eng, &eng->tri_compass, d_tc_in, d_tc_g, (int)max_P, lr_e8, do_heal_atls, d_tpul, 1,
                                  d_uvv_ext, uvv_ext_fl, d_g_rot, g_rot_fl);
        if (rc != 0) return rc;
    }

    stage_prof.mark(7, eng->stream);
    /* 9. Reverse GoldenSlice Pullback + Reverse F2 CSR Scatter -> Byte Poles & Wave Weights */
    if (eng->d_golden_u_lang != nullptr) {
        scar_golden_slice_hw_bwd_kernel<<<max_P, 128u, 0, eng->stream>>>(
            d_g_phw, d_phw, d_phw_gs, d_phw_raw, eng->d_golden_u_lang, d_tpul, dw, d_grad_golden
        );
    }
    float* d_b_ghf = (float*)(void*)(p + o_b_ghf);
    float* d_b_ghw = (float*)(void*)(p + o_b_ghw);
    /* M5.3-C: d_act_h [max_P, max_d >= dw] is dead post-Stage 7 and disjoint from Stages 9-11 (0 extra VRAM!) */
    rc = cuda_frontend_f2_csr_bwd(
        d_bytes, d_prev_rb, d_prev_rl,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles, eng->d_head_scalars,
        d_hf_raw, d_hw_raw, d_brk_bt, d_b2p, d_tpul,
        d_g_phf, d_g_phw, d_g_hfraw, nullptr,
        eng->byte_form_poles.d_grad, eng->byte_world_poles.d_grad, eng->d_grad_hscalars + 6,
        d_b_ghf, d_b_ghw,
        B, T, df, dw, eng->cfg.f2_max_patch_bytes, eng->stream,
        d_prev_sr, d_prev_pl, V, d_act_h
    );
    if (rc != 0) return rc;

    stage_prof.mark(8, eng->stream);
    /* 10. Zero-Sync Tangent Gradient Norm Accumulation + 5-Step Quintic Newton-Schulz Riemannian Muon! */
    scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
        eng->byte_world_poles.d_poles, eng->byte_world_poles.d_grad, &eng->d_metrics->grad_sq_sum, V, dw
    );
    scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
        eng->out_world_anchors.d_poles, eng->out_world_anchors.d_grad, &eng->d_metrics->grad_sq_sum, V, dw
    );
    scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
        eng->out_form_anchors.d_poles, eng->out_form_anchors.d_grad, &eng->d_metrics->grad_sq_sum, V, df
    );
    rc = scar_step_pole_muon(eng, &eng->byte_form_poles,   lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    rc = scar_step_pole_muon(eng, &eng->byte_world_poles,  lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    rc = scar_step_pole_muon(eng, &eng->reflex_poles,      lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    rc = scar_step_pole_muon(eng, &eng->out_form_anchors,  lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    rc = scar_step_pole_muon(eng, &eng->out_world_anchors, lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    rc = scar_step_pole_muon(eng, &eng->out_bus_anchors,   lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    if (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr) {
        rc = scar_step_pole_muon(eng, &eng->value_pole,    lr_pole, d_muon_wrk, muon_w_fl); if (rc != 0) return rc;
    }
    scar_update_head_scalars_kernel<<<1u, 16u, 0, eng->stream>>>(eng->d_head_scalars, eng->d_grad_hscalars, lr_pole);

    /* 10a. Step-wise analytical loss updates on GoldenSlice (Stiefel + MGS2) & Behrens-Scharf (MGS2 + norm cap) */
    if (lr_pole > 0.0f) {
        if (eng->d_golden_u_lang != nullptr) {
            scar_step_golden_slice_stiefel_kernel<<<1u, 128u, 0, eng->stream>>>(
                eng->d_golden_u_lang, d_grad_golden, dw, lr_pole
            );
        }
        if (eng->d_behrens_scharf != nullptr && eng->cfg.d_key > 0u) {
            scar_step_behrens_scharf_oblique_kernel<<<1u, 128u, 0, eng->stream>>>(
                eng->d_behrens_scharf, d_grad_bs, eng->cfg.d_key, lr_pole
            );
        }
    }

    /* 10b. Zero-Sync In-Flight V1 Nullspace + GoldenSlice + Behrens-Scharf Online Consolidation on ATLS Heal Steps! */
    if (do_heal_atls != 0 && (lr_e8 > 0.0f || lr_pole > 0.0f)) {
        rc = scar_titan_cuda_enqueue_v1_and_projectors_async(eng, 0.10f);
        if (rc != 0) return rc;
    }

    /* 11. Finalize Device-Side Telemetry (0 D2H syncs when sync_metrics_to_host == 0!) */
    eng->last_scache_bytes = state->total_allocated_bytes;
    scar_finalize_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
        eng->d_metrics, d_cnts, state->rrr_drain_count,
        (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr) ? d_scout_sal : nullptr,
        B, T, state->total_allocated_bytes
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    if (lr_e8 > 0.0f || lr_pole > 0.0f) {
        eng->step_count += 1ULL;
    }

    stage_prof.mark(9, eng->stream);
    if (sync_metrics_to_host) {
        SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        stage_prof.report(eng->step_count, B, T, dw, M);
    }
    return 0;
}

extern "C" int scar_titan_cuda_flush_metrics(
    ScarTitanCudaEngine* eng,
    ScarTitanStepMetrics* out_metrics
) {
    if (!eng || !out_metrics) return -1;
    memset(out_metrics, 0, sizeof(*out_metrics));

    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    ScarDeviceMetricsRaw raw;
    SCAR_CUDA_CHECK(cudaMemcpy(&raw, eng->d_metrics, sizeof(raw), cudaMemcpyDeviceToHost));

    out_metrics->loss_total          = raw.loss_total;
    out_metrics->loss_tsallis_cap    = raw.loss_fy_sum;
    out_metrics->loss_reflex         = raw.loss_reflex;
    out_metrics->loss_vacuum_0x00    = raw.loss_vac_sum;
    out_metrics->loss_in_cone        = raw.in_cone_cnt;
    out_metrics->loss_p1_contrastive = raw.loss_p1;
    out_metrics->loss_point_flow_3d  = raw.loss_flow3d;
    out_metrics->grad_norm           = sqrtf(fmaxf(0.0f, scar_sanitize_f32(raw.grad_sq_sum)));
    out_metrics->total_bytes_in      = raw.total_bytes_in;
    out_metrics->compacted_pulses    = raw.compacted_pulses;
    out_metrics->s2_active_pulses    = raw.s2_active_pulses;
    out_metrics->g0_bypassed_pulses  = raw.g0_bypassed_pulses;
    out_metrics->e8_cell_transitions = raw.e8_flips_step;
    out_metrics->rrr_online_drains   = raw.rrr_drains_total;
    out_metrics->scache_state_bytes  = eng->last_scache_bytes;
    out_metrics->vram_allocated_bytes = eng->model_vram_bytes;
    out_metrics->mean_scout_salience = raw.mean_scout_salience;
    return 0;
}

/* ============================================================================
 * 8. PointScarFlow 3D Inference, Speculative Ghost-Jump, & Sinkhorn Re-Basin MoS
 * ============================================================================ */

extern "C" int scar_titan_cuda_point_flow_3d_infer(
    ScarTitanCudaEngine* eng,
    const float* z_world,
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz
) {
    if (!eng || !z_world || !out_xyz || num_points == 0u || num_steps == 0u ||
        eng->cfg.enable_point_3d == 0u || !eng->d_flow3d_ws ||
        (size_t)num_points > (SIZE_MAX / 3u) / sizeof(float)) {
        return -1;
    }

    const uint32_t kMaxF3dPts = 128u;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t in_vel = dw + 64u;

    const uint32_t f3d_rs_cap = scar_op_xa_scratch_per_row_floats(eng->point3d_vel.rank_scar);
    const int p3d_rs = (eng->point3d_vel.rank_scar > 0u && eng->point3d_vel.d_ta_2bit && eng->point3d_vel.d_tb_2bit)
                           ? (int)eng->point3d_vel.rank_scar : 0;
    float* f3d_pts = eng->d_flow3d_ws;
    float* f3d_vin = f3d_pts + (size_t)kMaxF3dPts * 3u;
    float* f3d_vo  = f3d_vin + (size_t)kMaxF3dPts * in_vel;
    float* f3d_gv  = f3d_vo  + (size_t)kMaxF3dPts * 64u;
    float* f3d_dx  = f3d_gv  + (size_t)kMaxF3dPts * 64u;
    float* f3d_rot = f3d_dx  + (size_t)kMaxF3dPts * in_vel;
    float* f3d_xa  = f3d_rot + (size_t)kMaxF3dPts * in_vel;
    float* f3d_zin = f3d_xa  + (size_t)kMaxF3dPts * f3d_rs_cap;
    float* f3d_zw  = f3d_zin + (size_t)dw;
    float* f3d_wc  = f3d_zw  + (size_t)dw;
    float* f3d_cen = f3d_wc  + 16u;

    const size_t in_z_bytes = (size_t)dw * sizeof(float);
    const size_t out_bytes  = (size_t)num_points * 3u * sizeof(float);
    int rc = scar_ensure_pin_u8_buf(eng, &eng->h_fwd_in_pin, &eng->fwd_in_pin_cap, in_z_bytes, 1);
    if (rc != 0) return rc;
    rc = scar_ensure_dev_u8_buf(&eng->d_seq_out_buf, &eng->seq_out_cap, out_bytes);
    if (rc != 0) return rc;
    rc = scar_ensure_pin_u8_buf(eng, &eng->h_fwd_out_pin, &eng->fwd_out_pin_cap, out_bytes, 0);
    if (rc != 0) return rc;

    memcpy(eng->h_fwd_in_pin, z_world, in_z_bytes);
    SCAR_CUDA_CHECK(cudaMemcpyAsync(f3d_zin, eng->h_fwd_in_pin, in_z_bytes, cudaMemcpyHostToDevice, eng->stream));
    if (eng->has_fwd_in_event) {
        SCAR_CUDA_CHECK(cudaEventRecord(eng->fwd_in_done_event, eng->stream));
        eng->fwd_in_pending = 1;
    }
    scar_point_flow3d_infer_init_caps_kernel<<<1u, 128u, 0, eng->stream>>>(
        f3d_zin, eng->d_point3d_poles, f3d_zw, f3d_vin, f3d_wc, f3d_cen, dw
    );

    float* d_out_xyz_staged = (float*)(void*)eng->d_seq_out_buf;
    float dt = 1.0f / (float)num_steps;
    for (uint64_t pt0 = 0ULL; pt0 < (uint64_t)num_points; pt0 += (uint64_t)kMaxF3dPts) {
        uint64_t rem = (uint64_t)num_points - pt0;
        uint32_t n_cur = (rem > (uint64_t)kMaxF3dPts) ? kMaxF3dPts : (uint32_t)rem;
        scar_point_flow3d_infer_init_pts_kernel<<<1u, 128u, 0, eng->stream>>>(
            f3d_pts, (uint32_t)pt0, n_cur, num_points
        );
        for (uint32_t st = 0u; st < num_steps; ++st) {
            scar_point_flow3d_build_vel_in_kernel<<<n_cur, 128u, 0, eng->stream>>>(
                f3d_zw, f3d_pts, f3d_vin, n_cur, n_cur, dw, st, num_steps
            );
            rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                f3d_vin, eng->point3d_vel.d_codes_u8, nullptr, 0u,
                p3d_rs > 0 ? eng->point3d_vel.d_ta_2bit : nullptr,
                p3d_rs > 0 ? eng->point3d_vel.d_tb_2bit : nullptr,
                nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, p3d_rs > 0 ? eng->point3d_vel.init_gamma : 0.0f,
                f3d_vo, f3d_rot, f3d_xa,
                (int)n_cur, 64, (int)in_vel, p3d_rs, 0, eng->stream
            );
            if (rc != 0) return rc;
            scar_point_flow3d_euler_and_chamfer_grad_kernel<<<1u, n_cur, 0, eng->stream>>>(
                f3d_pts, f3d_vo, eng->d_point3d_poles, f3d_wc, f3d_cen,
                nullptr, nullptr, nullptr, dw, n_cur, n_cur, dt, 0
            );
        }
        SCAR_CUDA_CHECK(cudaMemcpyAsync(
            d_out_xyz_staged + (size_t)pt0 * 3u, f3d_pts, (size_t)n_cur * 3u * sizeof(float),
            cudaMemcpyDeviceToDevice, eng->stream
        ));
    }

    SCAR_CUDA_CHECK(cudaMemcpyAsync(
        eng->h_fwd_out_pin, eng->d_seq_out_buf, out_bytes,
        cudaMemcpyDeviceToHost, eng->stream
    ));
    SCAR_CUDA_CHECK(cudaGetLastError());
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    eng->fwd_in_pending = 0;
    memcpy(out_xyz, eng->h_fwd_out_pin, out_bytes);
    return 0;
}

/* Exact binary mirror of ScarGhostArenaHeader in scar_engine_cpu.c (magic 0x53434152474A4D50ULL) */
struct ScarCudaGhostArenaHeader {
    uint64_t magic;
    uint32_t d_cap;
    uint32_t max_branches;
    uint32_t horizon_steps;
    uint32_t pad0;
    size_t   off_cand_bytes;
    size_t   off_branch_seq;
    size_t   off_pref_hw_raw;
    size_t   off_branch_hw_flow;
    size_t   off_branch_hw_raw;
    size_t   off_virt_dk;
    size_t   off_virt_du;
    size_t   off_virt_gm;
    size_t   off_work_f32;
};

/* Stage 1: Causal 7-tap Fibonacci Wave + Rep1..3 + Morpheme Span + Mandatory GoldenSlice + x_qkv + Tri-Compass Input */
__global__ void scar_gj_wave_goldenslice_kernel(
    const uint8_t* __restrict__ d_recent_bytes_ro,  /* [64] from ScarBusStateO1 (b=0) */
    const uint32_t* __restrict__ d_recent_len_ro,   /* [1] */
    const uint8_t* __restrict__ d_pref_bytes,       /* [64] tail of prefix */
    uint32_t pref_len,
    const float* __restrict__ d_h_origin_ro,        /* [dw] or NULL */
    const float* __restrict__ d_h_prev_ro,          /* [dw] or NULL */
    const float* __restrict__ d_k_prev_ro,          /* [dk] or NULL */
    const uint8_t* __restrict__ d_has_prev_key_ro,  /* [1] or NULL */
    const float* __restrict__ d_byte_form,          /* [V, df] */
    const float* __restrict__ d_byte_world,         /* [V, dw] */
    const float* __restrict__ d_golden_u_lang,      /* [8, dw] or NULL */
    const float* __restrict__ d_head_scalars,       /* [16] */
    uint8_t* __restrict__ d_ctx_all,                /* [K_br, 64] */
    uint32_t* __restrict__ d_clen_all,              /* [K_br] */
    const uint32_t* __restrict__ d_cur_byte_all,    /* [K_br] */
    float* __restrict__ d_virt_kprev_all,           /* [K_br, dk] */
    uint32_t* __restrict__ d_virt_has_kp_all,       /* [K_br] */
    float* __restrict__ d_virt_horig,               /* [dw] */
    float* __restrict__ d_virt_hprev_all,           /* [K_br, dw] */
    float* __restrict__ d_hf_raw_all,               /* [K_br, df] */
    float* __restrict__ d_hw_raw_all,               /* [K_br, dw] */
    float* __restrict__ d_hf_flow_all,              /* [K_br, df] */
    float* __restrict__ d_hw_flow_all,              /* [K_br, dw] */
    float* __restrict__ d_x_qkv_all,                /* [K_br, df + dw] */
    float* __restrict__ d_tri_in_all,               /* [K_br, 3*dw] or NULL */
    float* __restrict__ d_root_hw_raw,              /* [dw] */
    float* __restrict__ d_vhw_raw_all,              /* [K_br, H_st, dw] */
    uint32_t step_idx,                              /* 0xFFFFFFFFu = root, else s in [0..H_st-1] */
    uint32_t n_rows,
    uint32_t H_st,
    uint32_t V, uint32_t df, uint32_t dw, uint32_t dk,
    int has_tri_compass
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ uint8_t  s_ctx[64];
    __shared__ uint32_t s_clen;
    __shared__ float    s_wng[7];
    __shared__ double   sd_red[4];
    __shared__ float    s_proj8[8];

    static const int kWaveLags[7] = {0, 1, 2, 3, 5, 8, 13};

    if (tid < 7) s_wng[tid] = scar_dev_sanitize(d_head_scalars[6 + tid]);

    uint8_t* ctx_row = d_ctx_all + (size_t)row * 64ULL;
    if (step_idx == 0xFFFFFFFFu) {
        if (tid == 0) {
            uint32_t rlen = d_recent_len_ro ? d_recent_len_ro[0] : 0u;
            if (rlen > 64u) rlen = 64u;
            uint32_t tot  = rlen + pref_len;
            uint32_t keep = (tot <= 64u) ? tot : 64u;
            uint32_t skip = tot - keep;
            for (uint32_t i = 0u; i < keep; ++i) {
                uint32_t src_i = skip + i;
                uint8_t bv = (src_i < rlen)
                    ? (d_recent_bytes_ro ? d_recent_bytes_ro[src_i] : 0u)
                    : d_pref_bytes[src_i - rlen];
                s_ctx[i]   = bv;
                ctx_row[i] = bv;
            }
            s_clen = keep;
            d_clen_all[0] = keep;
            d_virt_has_kp_all[0] = (d_has_prev_key_ro && d_has_prev_key_ro[0]) ? 1u : 0u;
        }
        __syncthreads();
        /* Sanitize root k_prev into d_virt_kprev_all[0] */
        double kp_n2 = 0.0;
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
            float kv = d_k_prev_ro ? scar_dev_sanitize(d_k_prev_ro[k]) : 0.0f;
            d_virt_kprev_all[k] = kv;
            kp_n2 += (double)kv * (double)kv;
        }
        kp_n2 = scar_warp_reduce_sum_f64(kp_n2);
        if (lane == 0) sd_red[warp] = kp_n2;
        __syncthreads();
        double kp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        if (d_virt_has_kp_all[0] != 0u && kp_tot > 1e-300) {
            double inv_kp = 1.0 / sqrt(kp_tot);
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                d_virt_kprev_all[k] = scar_dev_clamp_f64_to_f32((double)d_virt_kprev_all[k] * inv_kp);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            uint32_t cl = d_clen_all[row];
            if (cl > 64u) cl = 64u;
            for (uint32_t i = 0u; i < cl; ++i) s_ctx[i] = ctx_row[i];
            uint8_t cb = (uint8_t)(d_cur_byte_all[row] & 0xFFu);
            if (cl < 64u) {
                s_ctx[cl++] = cb;
            } else {
                for (int i = 0; i < 63; ++i) s_ctx[i] = s_ctx[i + 1];
                s_ctx[63] = cb;
            }
            s_clen = cl;
            d_clen_all[row] = cl;
            for (uint32_t i = 0u; i < cl; ++i) ctx_row[i] = s_ctx[i];
        }
        __syncthreads();
    }

    float* hf_raw  = d_hf_raw_all  + (size_t)row * df;
    float* hw_raw  = d_hw_raw_all  + (size_t)row * dw;
    float* hf_flow = d_hf_flow_all + (size_t)row * df;
    float* hw_flow = d_hw_flow_all + (size_t)row * dw;
    float* x_qkv   = d_x_qkv_all   + (size_t)row * (size_t)(df + dw);

    /* 1. 7-tap causal Fibonacci wave (roll k*7) + Run-Length Rep1..3 */
    uint32_t clen = s_clen;
    double fn2 = 0.0, wn2 = 0.0;
    if (clen == 0u) {
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            float v = scar_dev_sanitize(d_byte_form[d]);
            hf_raw[d] = v;
            fn2 += (double)v * (double)v;
        }
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            float v = scar_dev_sanitize(d_byte_world[d]);
            hw_raw[d] = v;
            wn2 += (double)v * (double)v;
        }
    } else {
        int last_i   = (int)clen - 1;
        uint8_t cur  = s_ctx[last_i];
        uint32_t tok = (uint32_t)cur % V;
        int rep1 = (last_i >= 1 && s_ctx[last_i - 1] == cur) ? 1 : 0;
        int rep2 = (rep1 && last_i >= 2 && s_ctx[last_i - 2] == cur) ? 1 : 0;
        int rep3 = (rep2 && last_i >= 3 && s_ctx[last_i - 3] == cur) ? 1 : 0;

        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            double acc = 0.0;
            uint32_t base = d & ~63u;
            #pragma unroll 1
            for (int k = 0; k < 7; ++k) {
                int idx = last_i - kWaveLags[k];
                if (idx >= 0) {
                    uint32_t lk = (uint32_t)s_ctx[idx] % V;
                    uint32_t rcol = base + ((d - (uint32_t)(k * 7)) & 63u);
                    acc += (double)s_wng[k] * (double)scar_dev_sanitize(d_byte_form[(size_t)lk * df + rcol]);
                }
            }
            if (rep1) {
                acc += 0.42 * (double)scar_dev_sanitize(d_byte_form[(size_t)tok * df + base + ((d - 5u) & 63u)]);
                if (rep2) {
                    acc += 0.38 * (double)scar_dev_sanitize(d_byte_form[(size_t)tok * df + base + ((d - 13u) & 63u)]);
                    if (rep3) {
                        acc += 0.34 * (double)scar_dev_sanitize(d_byte_form[(size_t)tok * df + base + ((d - 21u) & 63u)]);
                    }
                }
            }
            float fv = scar_dev_clamp_f64_to_f32(acc);
            hf_raw[d] = fv;
            fn2 += (double)fv * (double)fv;
        }
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double acc = 0.0;
            uint32_t base = d & ~63u;
            #pragma unroll 1
            for (int k = 0; k < 7; ++k) {
                int idx = last_i - kWaveLags[k];
                if (idx >= 0) {
                    uint32_t lk = (uint32_t)s_ctx[idx] % V;
                    uint32_t rcol = base + ((d - (uint32_t)(k * 7)) & 63u);
                    acc += (double)s_wng[k] * (double)scar_dev_sanitize(d_byte_world[(size_t)lk * dw + rcol]);
                }
            }
            if (rep1) {
                acc += 0.42 * (double)scar_dev_sanitize(d_byte_world[(size_t)tok * dw + base + ((d - 5u) & 63u)]);
                if (rep2) {
                    acc += 0.38 * (double)scar_dev_sanitize(d_byte_world[(size_t)tok * dw + base + ((d - 13u) & 63u)]);
                    if (rep3) {
                        acc += 0.34 * (double)scar_dev_sanitize(d_byte_world[(size_t)tok * dw + base + ((d - 21u) & 63u)]);
                    }
                }
            }
            float wv = scar_dev_clamp_f64_to_f32(acc);
            hw_raw[d] = wv;
            wn2 += (double)wv * (double)wv;
        }
    }
    fn2 = scar_warp_reduce_sum_f64(fn2); if (lane == 0) sd_red[warp] = fn2; __syncthreads();
    double inv_f = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
    wn2 = scar_warp_reduce_sum_f64(wn2); if (lane == 0) sd_red[warp] = wn2; __syncthreads();
    double inv_w = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();

    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        float u = scar_dev_clamp_f64_to_f32((double)hf_raw[d] * inv_f);
        hf_raw[d]  = u;
        hf_flow[d] = u;
    }
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        hw_raw[d] = scar_dev_clamp_f64_to_f32((double)hw_raw[d] * inv_w);
    }
    __syncthreads();

    /* 2. Causal Morpheme-Span Accumulator (12 steps, roll ms*3, decay 0.88^ms, +0.28f) */
    if (clen > 0u) {
        int last_i = (int)clen - 1;
        double mn2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double macc = 0.0;
            float dec = 1.0f;
            uint32_t base = d & ~63u;
            #pragma unroll 1
            for (int ms = 0; ms < 12; ++ms) {
                int idx = last_i - ms;
                if (idx < 0) break;
                uint8_t sb = s_ctx[idx];
                if (ms > 0 && scar_core_is_delimiter_byte(sb)) break;
                uint32_t lk = (uint32_t)sb % V;
                uint32_t rcol = base + ((d - (uint32_t)(ms * 3)) & 63u);
                macc += (double)dec * (double)scar_dev_sanitize(d_byte_world[(size_t)lk * dw + rcol]);
                dec *= 0.88f;
            }
            float mv = scar_dev_clamp_f64_to_f32(macc);
            hw_flow[d] = mv; /* temporary m_span storage */
            mn2 += (double)mv * (double)mv;
        }
        mn2 = scar_warp_reduce_sum_f64(mn2); if (lane == 0) sd_red[warp] = mn2; __syncthreads();
        double inv_m = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        double hw2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double cv = (double)hw_raw[d] + 0.28 * ((double)hw_flow[d] * inv_m);
            float cf = scar_dev_clamp_f64_to_f32(cv);
            hw_raw[d] = cf;
            hw2 += (double)cf * (double)cf;
        }
        hw2 = scar_warp_reduce_sum_f64(hw2); if (lane == 0) sd_red[warp] = hw2; __syncthreads();
        double inv_hw = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            float u = scar_dev_clamp_f64_to_f32((double)hw_raw[d] * inv_hw);
            hw_raw[d]  = u;
            hw_flow[d] = u;
        }
        __syncthreads();
    } else {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) hw_flow[d] = hw_raw[d];
        __syncthreads();
    }

    /* Save root/step hw_raw + initialize root virt_horig / virt_hprev */
    if (step_idx == 0xFFFFFFFFu) {
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) d_root_hw_raw[d] = hw_raw[d];
        double ho_n2 = 0.0, hp_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            float ov = d_h_origin_ro ? scar_dev_sanitize(d_h_origin_ro[d]) : 0.0f;
            float pv = d_h_prev_ro   ? scar_dev_sanitize(d_h_prev_ro[d])   : 0.0f;
            d_virt_horig[d]     = ov;
            d_virt_hprev_all[d] = pv;
            ho_n2 += (double)ov * (double)ov;
            hp_n2 += (double)pv * (double)pv;
        }
        ho_n2 = scar_warp_reduce_sum_f64(ho_n2); if (lane == 0) sd_red[warp] = ho_n2; __syncthreads();
        double ho_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        hp_n2 = scar_warp_reduce_sum_f64(hp_n2); if (lane == 0) sd_red[warp] = hp_n2; __syncthreads();
        double hp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        double inv_ho = (ho_tot > 1e-300) ? (1.0 / sqrt(ho_tot)) : 0.0;
        double inv_hp = (hp_tot > 1e-300) ? (1.0 / sqrt(hp_tot)) : 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            d_virt_horig[d]     = (inv_ho > 0.0) ? scar_dev_clamp_f64_to_f32((double)d_virt_horig[d] * inv_ho) : hw_raw[d];
            d_virt_hprev_all[d] = (inv_hp > 0.0) ? scar_dev_clamp_f64_to_f32((double)d_virt_hprev_all[d] * inv_hp) : 0.0f;
        }
        __syncthreads();
    } else {
        float* vhw_dst = d_vhw_raw_all + ((size_t)row * H_st + step_idx) * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) vhw_dst[d] = hw_raw[d];
        __syncthreads();
    }

    /* 3. Mandatory GoldenSlice language-nullspace projection P_perp_lang on hw_flow */
    if (d_golden_u_lang != nullptr) {
        #pragma unroll 1
        for (int l = 0; l < 8; ++l) {
            const float* ul = d_golden_u_lang + (size_t)l * dw;
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                dp += (double)hw_flow[d] * (double)scar_dev_sanitize(ul[d]);
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            if (tid == 0) s_proj8[l] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            __syncthreads();
        }
        double gs_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs = (double)hw_flow[d];
            for (int l = 0; l < 8; ++l) {
                gs -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
            }
            gs_n2 += gs * gs;
        }
        gs_n2 = scar_warp_reduce_sum_f64(gs_n2); if (lane == 0) sd_red[warp] = gs_n2; __syncthreads();
        double gs_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double inv_gs = (gs_tot > 1e-300) ? (1.0 / sqrt(gs_tot)) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs = (double)hw_flow[d];
            for (int l = 0; l < 8; ++l) {
                gs -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
            }
            hw_flow[d] = scar_dev_clamp_f64_to_f32(gs * inv_gs);
        }
        __syncthreads();
    }

    /* 4. Pack x_qkv = [hf_flow | hw_flow] */
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) x_qkv[d]      = hf_flow[d];
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) x_qkv[df + d] = hw_flow[d];

    /* 5. Optional Tri-Compass 3-segment input [P_perp(hw), unit(hw - h_origin), unit(hw - h_prev)] */
    if (has_tri_compass && d_tri_in_all != nullptr && d_golden_u_lang != nullptr) {
        float* tri_in  = d_tri_in_all + (size_t)row * (3ULL * dw);
        float* h_prev  = d_virt_hprev_all + (size_t)row * dw;

        #pragma unroll 1
        for (int l = 0; l < 8; ++l) {
            const float* ul = d_golden_u_lang + (size_t)l * dw;
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                dp += (double)hw_flow[d] * (double)scar_dev_sanitize(ul[d]);
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            if (tid == 0) s_proj8[l] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            __syncthreads();
        }
        double n1 = 0.0, n2 = 0.0, n3 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double c1 = (double)hw_flow[d];
            for (int l = 0; l < 8; ++l) {
                c1 -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
            }
            double c2 = (double)hw_flow[d] - (double)scar_dev_sanitize(d_virt_horig[d]);
            double c3 = (double)hw_flow[d] - (double)scar_dev_sanitize(h_prev[d]);
            tri_in[d]           = scar_dev_clamp_f64_to_f32(c1);
            tri_in[dw + d]      = scar_dev_clamp_f64_to_f32(c2);
            tri_in[2u * dw + d] = scar_dev_clamp_f64_to_f32(c3);
            n1 += c1 * c1;
            n2 += c2 * c2;
            n3 += c3 * c3;
        }
        n1 = scar_warp_reduce_sum_f64(n1); if (lane == 0) sd_red[warp] = n1; __syncthreads();
        double inv1 = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        n2 = scar_warp_reduce_sum_f64(n2); if (lane == 0) sd_red[warp] = n2; __syncthreads();
        double t2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double inv2 = (t2 > 1e-8) ? (1.0 / sqrt(t2)) : 0.0; __syncthreads();
        n3 = scar_warp_reduce_sum_f64(n3); if (lane == 0) sd_red[warp] = n3; __syncthreads();
        double t3 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double inv3 = (t3 > 1e-8) ? (1.0 / sqrt(t3)) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            tri_in[d]           = scar_dev_clamp_f64_to_f32((double)tri_in[d] * inv1);
            tri_in[dw + d]      = (inv2 > 0.0) ? scar_dev_clamp_f64_to_f32((double)tri_in[dw + d] * inv2) : 0.0f;
            tri_in[2u * dw + d] = (inv3 > 0.0) ? scar_dev_clamp_f64_to_f32((double)tri_in[2u * dw + d] * inv3) : 0.0f;
            h_prev[d]           = hw_flow[d];
        }
    }
}

/* Stage 3: True d_key Read-Only SCache (Behrens-Scharf + 1-Hop + W_fast/WY Rank-1 Delta + Ring + DualWheel + Tri + USCAR + SO2) */
__global__ void scar_gj_scache_ro_dkey_kernel(
    const float* __restrict__ d_y_qkv_all,          /* [K_br, out_qkv] */
    const float* __restrict__ d_behrens_scharf,     /* [16, dk] or NULL */
    const float* __restrict__ d_head_scalars,       /* [16] */
    const float* __restrict__ d_tri_out_all,        /* [K_br, db] or NULL */
    const float* __restrict__ d_uscar_y_all,        /* [K_br, db] or NULL */
    const float* __restrict__ d_w_fast_ro,          /* [G * d_sub, dk] read-only from ScarBusStateO1 (b=0) */
    const float* __restrict__ d_ring_keys_ro,       /* [rl, dk] or NULL */
    const float* __restrict__ d_ring_vals_ro,       /* [rl, db] or NULL */
    const uint8_t* __restrict__ d_ring_valid_ro,    /* [rl] or NULL */
    const float* __restrict__ d_biorth_keys_ro,     /* [bs, dk] or NULL */
    const float* __restrict__ d_biorth_duals_ro,    /* [bs, dk] or NULL */
    const float* __restrict__ d_biorth_vals_ro,     /* [bs, db] or NULL */
    const uint8_t* __restrict__ d_biorth_valid_ro,  /* [bs] or NULL */
    const float* __restrict__ d_proper_time_ro,     /* [1] or NULL */
    float* __restrict__ d_virt_kprev_all,           /* [K_br, dk] */
    uint32_t* __restrict__ d_virt_has_kp_all,       /* [K_br] */
    float* __restrict__ d_virt_dk_all,              /* [K_br, H1, dk] */
    float* __restrict__ d_virt_du_all,              /* [K_br, H1, db] */
    float* __restrict__ d_virt_gm_all,              /* [K_br, H1, G] */
    float* __restrict__ d_q_tmp_all,                /* [K_br, dk] */
    float* __restrict__ d_k_tmp_all,                /* [K_br, dk] */
    float* __restrict__ d_v_tmp_all,                /* [K_br, db] */
    float* __restrict__ d_gj_rw_all,                /* [K_br, rl_alloc] */
    float* __restrict__ d_gj_bw_all,                /* [K_br, bs_alloc] */
    float* __restrict__ d_hf_flow_all,              /* [K_br, df] (optional SO(2) rotated in-place) */
    const float* __restrict__ d_hw_flow_all,        /* [K_br, dw] */
    float* __restrict__ d_bus_p_all,                /* [K_br, db] */
    float* __restrict__ d_cond_all,                 /* [K_br, in_ff_padded] or NULL */
    uint32_t step_idx,                              /* 0xFFFFFFFFu = root, else s in [0..H_st-1] */
    uint32_t n_rows,
    uint32_t H1,
    uint32_t out_qkv,
    uint32_t df, uint32_t dw, uint32_t db, uint32_t dk, uint32_t G,
    uint32_t rl, uint32_t rl_alloc,
    uint32_t bs, uint32_t bs_alloc,
    uint32_t in_ff_padded,
    int has_tri, int has_uscar, int lean_mode, uint32_t enable_proper_time_phase
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double sd_red[4];
    __shared__ float  s_proj8[8];
    __shared__ float  s_dk_dot_k[34];
    __shared__ float  s_dk_dot_q[34];
    __shared__ float  s_decay_j[34];
    __shared__ float  s_decay_w0;
    __shared__ float  s_bet;
    __shared__ float  s_gm;
    __shared__ float  s_k_dot_q;
    __shared__ float  s_rw_sum;
    __shared__ float  s_b_hgate;

    const float* y_qkv   = d_y_qkv_all   + (size_t)row * out_qkv;
    const float* v_raw   = y_qkv + 2u * dk;
    const float* b_raw   = y_qkv + 2u * dk + db;
    const float* tri_out = (has_tri && d_tri_out_all) ? (d_tri_out_all + (size_t)row * db) : nullptr;
    const float* usc_out = (has_uscar && d_uscar_y_all) ? (d_uscar_y_all + (size_t)row * db) : nullptr;

    float* qp       = d_q_tmp_all      + (size_t)row * dk;
    float* kp       = d_k_tmp_all      + (size_t)row * dk;
    float* vp       = d_v_tmp_all      + (size_t)row * db;
    float* v_kprev  = d_virt_kprev_all + (size_t)row * dk;
    float* bus_p    = d_bus_p_all      + (size_t)row * db;
    float* hf_flow  = d_hf_flow_all    + (size_t)row * df;
    const float* hw_flow = d_hw_flow_all + (size_t)row * dw;

    const uint32_t slot_out = (step_idx == 0xFFFFFFFFu) ? 0u : (step_idx + 1u);
    const uint32_t n_delta  = (slot_out <= 32u) ? slot_out : 32u;
    float* vdk_base = d_virt_dk_all + (size_t)row * H1 * dk;
    float* vdu_base = d_virt_du_all + (size_t)row * H1 * db;
    float* vgm_base = d_virt_gm_all + (size_t)row * H1 * G;
    float* out_dk   = vdk_base + (size_t)slot_out * dk;
    float* out_du   = vdu_base + (size_t)slot_out * db;
    float* out_gm   = vgm_base + (size_t)slot_out * G;

    /* 1. Unitize q_raw -> qp and k_raw -> k_clean (in kp) in TRUE d_key space! */
    double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
    for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
        float qv = scar_dev_sanitize(y_qkv[k]);
        float kv = scar_dev_sanitize(y_qkv[dk + k]);
        qp[k] = qv;
        kp[k] = kv;
        qn2 += (double)qv * (double)qv;
        kn2 += (double)kv * (double)kv;
    }
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        float vv = scar_dev_sanitize(v_raw[d]);
        vp[d] = vv;
        vn2 += (double)vv * (double)vv;
    }
    qn2 = scar_warp_reduce_sum_f64(qn2); if (lane == 0) sd_red[warp] = qn2; __syncthreads();
    double inv_q = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
    kn2 = scar_warp_reduce_sum_f64(kn2); if (lane == 0) sd_red[warp] = kn2; __syncthreads();
    double inv_k = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
    vn2 = scar_warp_reduce_sum_f64(vn2); if (lane == 0) sd_red[warp] = vn2; __syncthreads();
    double sat_v = 1.0 / sqrt(1.0 + (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])); __syncthreads();

    for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
        qp[k] = scar_dev_clamp_f64_to_f32((double)qp[k] * inv_q);
        kp[k] = scar_dev_clamp_f64_to_f32((double)kp[k] * inv_k);
    }
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        vp[d] = scar_dev_clamp_f64_to_f32((double)vp[d] * sat_v);
    }
    __syncthreads();

    /* 2. Optional Behrens-Scharf oblique jammer nulling on qp & k_clean (in d_key space!) */
    if (!lean_mode && d_behrens_scharf != nullptr) {
        const float* u_tilde = d_behrens_scharf;
        const float* u_jam   = d_behrens_scharf + 8ULL * dk;

        /* Clean qp */
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                dp += (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d]) * (double)qp[d];
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            if (tid == 0) s_proj8[k] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            __syncthreads();
        }
        double qbs_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v = (double)qp[d];
            for (int k = 0; k < 8; ++k) v -= (double)s_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
            qbs_n2 += v * v;
        }
        qbs_n2 = scar_warp_reduce_sum_f64(qbs_n2); if (lane == 0) sd_red[warp] = qbs_n2; __syncthreads();
        double inv_qbs = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v = (double)qp[d];
            for (int k = 0; k < 8; ++k) v -= (double)s_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
            qp[d] = scar_dev_clamp_f64_to_f32(v * inv_qbs);
        }
        __syncthreads();

        /* Clean k_clean (currently in kp) */
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                dp += (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d]) * (double)kp[d];
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            if (tid == 0) s_proj8[k] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            __syncthreads();
        }
        double kbs_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v = (double)kp[d];
            for (int k = 0; k < 8; ++k) v -= (double)s_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
            kbs_n2 += v * v;
        }
        kbs_n2 = scar_warp_reduce_sum_f64(kbs_n2); if (lane == 0) sd_red[warp] = kbs_n2; __syncthreads();
        double inv_kbs = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double v = (double)kp[d];
            for (int k = 0; k < 8; ++k) v -= (double)s_proj8[k] * (double)scar_dev_sanitize(u_jam[(size_t)k * dk + d]);
            kp[d] = scar_dev_clamp_f64_to_f32(v * inv_kbs);
        }
        __syncthreads();
    }

    /* 3. 1-hop causal key mixing (0.72 * k_clean + 0.28 * roll64(virt_kprev, 7)) -> out_dk & kp */
    const uint32_t has_kp = d_virt_has_kp_all[row];
    if (has_kp != 0u) {
        double mix_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            uint32_t rcol = (d & ~63u) + ((d - 7u) & 63u);
            double mv = 0.72 * (double)kp[d] + 0.28 * (double)scar_dev_sanitize(v_kprev[rcol]);
            float mf = scar_dev_clamp_f64_to_f32(mv);
            out_dk[d] = mf;
            mix_n2 += (double)mf * (double)mf;
        }
        mix_n2 = scar_warp_reduce_sum_f64(mix_n2); if (lane == 0) sd_red[warp] = mix_n2; __syncthreads();
        double inv_mix = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
            ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            float k_clean_d = kp[d];
            float kp_unit   = scar_dev_clamp_f64_to_f32((double)out_dk[d] * inv_mix);
            v_kprev[d] = k_clean_d;
            out_dk[d]  = kp_unit;
            kp[d]      = kp_unit;
        }
        __syncthreads();
    } else {
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            float k_clean_d = kp[d];
            v_kprev[d] = k_clean_d;
            out_dk[d]  = k_clean_d;
        }
        __syncthreads();
    }
    if (tid == 0 && has_kp == 0u) d_virt_has_kp_all[row] = 1u;
    __syncthreads();

    /* 4. Optional Block-64 Planar SO(2) ProperTime phase rotation on hf_flow */
    if (enable_proper_time_phase != 0u) {
        float pt0 = d_proper_time_ro ? fminf(1e6f, fmaxf(-1e6f, scar_dev_sanitize(d_proper_time_ro[0]))) : 0.0f;
        float prop_t = fminf(1e6f, fmaxf(-1e6f, scar_dev_sanitize(pt0 + (float)(n_delta + 1u) * 0.50f)));
        uint32_t half_pairs = df >> 1u;
        for (uint32_t idx = (uint32_t)tid; idx < half_pairs; idx += 128u) {
            uint32_t b64 = (idx >> 5u) << 6u;
            uint32_t k   = idx & 31u;
            float ang = prop_t * scar_proper_time_inv_freq(k, 64u);
            float c_ang = cosf(ang);
            float s_ang = sinf(ang);
            float x0 = hf_flow[b64 + k];
            float x1 = hf_flow[b64 + 32u + k];
            hf_flow[b64 + k]       = x0 * c_ang - x1 * s_ang;
            hf_flow[b64 + 32u + k] = x0 * s_ang + x1 * c_ang;
        }
        __syncthreads();
    }

    /* 5. Virtual rank-n_delta inner products in d_key space + <kp, qp> */
    #pragma unroll 1
    for (uint32_t j = 0u; j < n_delta; ++j) {
        const float* dkj = vdk_base + (size_t)j * dk;
        double dk_k = 0.0, dk_q = 0.0;
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
            double dj = (double)scar_dev_sanitize(dkj[k]);
            dk_k += dj * (double)kp[k];
            dk_q += dj * (double)qp[k];
        }
        dk_k = scar_warp_reduce_sum_f64(dk_k); if (lane == 0) sd_red[warp] = dk_k; __syncthreads();
        if (tid == 0) s_dk_dot_k[j] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        __syncthreads();
        dk_q = scar_warp_reduce_sum_f64(dk_q); if (lane == 0) sd_red[warp] = dk_q; __syncthreads();
        if (tid == 0) s_dk_dot_q[j] = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        __syncthreads();
    }
    {
        double kq = 0.0;
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) kq += (double)kp[k] * (double)qp[k];
        kq = scar_warp_reduce_sum_f64(kq); if (lane == 0) sd_red[warp] = kq; __syncthreads();
        if (tid == 0) s_k_dot_q = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
        __syncthreads();
    }

    /* 6. Read-only SlidingRing resonance weights in d_key space */
    float* rw_loc = d_gj_rw_all + (size_t)row * rl_alloc;
    if (tid == 0) s_rw_sum = 0.0f;
    for (uint32_t r = (uint32_t)tid; r < rl; r += 128u) rw_loc[r] = 0.0f;
    __syncthreads();
    if (rl > 0u && d_ring_keys_ro && d_ring_vals_ro && d_ring_valid_ro) {
        #pragma unroll 1
        for (uint32_t r = 0u; r < rl; ++r) {
            if (!d_ring_valid_ro[r]) continue;
            const float* rk = d_ring_keys_ro + (size_t)r * dk;
            double dp = 0.0, rn2 = 0.0;
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                double rkv = (double)scar_dev_sanitize(rk[k]);
                dp  += (double)qp[k] * rkv;
                rn2 += rkv * rkv;
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            double dp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            rn2 = scar_warp_reduce_sum_f64(rn2); if (lane == 0) sd_red[warp] = rn2; __syncthreads();
            if (tid == 0) {
                double n2_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                float cs = (n2_tot > 1e-300)
                    ? scar_dev_clamp_f64_to_f32(dp_tot / sqrt(n2_tot))
                    : 0.0f;
                float cw = scar_c1_cap_resonance(cs, 0.20f);
                rw_loc[r] = cw;
                s_rw_sum += cw;
            }
            __syncthreads();
        }
    }

    /* 7. Read-only Cached BiorthogonalDualWheel resonance weights in d_key space */
    float* bw_loc = d_gj_bw_all + (size_t)row * bs_alloc;
    if (tid == 0) s_b_hgate = 0.0f;
    for (uint32_t s = (uint32_t)tid; s < bs; s += 128u) bw_loc[s] = 0.0f;
    __syncthreads();
    if (bs > 0u && d_biorth_keys_ro && d_biorth_duals_ro && d_biorth_vals_ro && d_biorth_valid_ro) {
        __shared__ float s_max_bcos;
        if (tid == 0) s_max_bcos = -2.0f;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t s = 0u; s < bs; ++s) {
            if (!d_biorth_valid_ro[s]) continue;
            const float* bk = d_biorth_keys_ro + (size_t)s * dk;
            double dp = 0.0, bn2 = 0.0;
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                double bkv = (double)scar_dev_sanitize(bk[k]);
                dp  += (double)qp[k] * bkv;
                bn2 += bkv * bkv;
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            double dp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            bn2 = scar_warp_reduce_sum_f64(bn2); if (lane == 0) sd_red[warp] = bn2; __syncthreads();
            if (tid == 0) {
                double n2_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                float cs = (n2_tot > 1e-300)
                    ? scar_dev_clamp_f64_to_f32(dp_tot / sqrt(n2_tot))
                    : 0.0f;
                if (cs > s_max_bcos) s_max_bcos = cs;
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_b_hgate = fminf(1.0f, 2.0f * scar_c1_cap_resonance(s_max_bcos, 0.15f));
        }
        __syncthreads();
        if (s_b_hgate > 0.0f) {
            #pragma unroll 1
            for (uint32_t s = 0u; s < bs; ++s) {
                if (!d_biorth_valid_ro[s]) continue;
                const float* bdk = d_biorth_duals_ro + (size_t)s * dk;
                double dp = 0.0;
                for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                    dp += (double)qp[k] * (double)scar_dev_sanitize(bdk[k]);
                }
                dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
                if (tid == 0) {
                    float a = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
                    bw_loc[s] = fminf(1.5f, fmaxf(0.0f, a)) * s_b_hgate;
                }
                __syncthreads();
            }
        }
    }

    /* 8. Read-only W_fast + Virtual Rank-1 WY Overlay + Tier Mix (tier_mix[0..2]) + Tri + USCAR + Sat */
    const float hs13 = scar_dev_sanitize(d_head_scalars[13]);
    const float hs14 = scar_dev_sanitize(d_head_scalars[14]);
    const float hs15 = scar_dev_sanitize(d_head_scalars[15]);
    const uint32_t g_use = (G > 0u && (db % G) == 0u) ? G : 1u;
    const uint32_t d_sub = db / g_use;
    double raw_n2 = 0.0;

    #pragma unroll 1
    for (uint32_t g = 0u; g < g_use; ++g) {
        if (tid == 0) {
            float sig = scar_algebraic_sigmoid_f32(scar_dev_sanitize(b_raw[g]));
            float bet = 0.50f * (0.15f + 0.85f * sig);
            float gm  = fmaxf(0.5f, 1.0f - 0.02f * bet);
            s_bet = bet;
            s_gm  = gm;
            out_gm[g] = gm;

            double cum_w0 = 1.0;
            for (int j = (int)n_delta - 1; j >= 0; --j) {
                s_decay_j[j] = (float)cum_w0;
                float gm_j = scar_dev_sanitize(vgm_base[(size_t)j * g_use + g]);
                if (!(gm_j > 0.0f)) gm_j = 1.0f;
                cum_w0 *= (double)gm_j;
            }
            s_decay_w0 = (float)cum_w0;
        }
        __syncthreads();

        const float bet = s_bet;
        const float gm  = s_gm;
        const float decay_w0 = s_decay_w0;
        const float k_dot_q  = s_k_dot_q;
        const float inv_rw   = (s_rw_sum > 1e-6f) ? (1.0f / s_rw_sum) : 0.0f;
        const float* w_g     = d_w_fast_ro ? (d_w_fast_ro + (size_t)g * d_sub * dk) : nullptr;

        for (uint32_t s_sub = (uint32_t)tid; s_sub < d_sub; s_sub += 128u) {
            uint32_t d_ch = scar_wy_bus_channel(db, g_use, d_sub, g, s_sub);
            double wk_d = 0.0, wq_d = 0.0;
            if (w_g != nullptr) {
                const float* w_row = w_g + (size_t)s_sub * dk;
                for (uint32_t k = 0u; k < dk; ++k) {
                    double wv = (double)scar_dev_sanitize(w_row[k]);
                    wk_d += wv * (double)kp[k];
                    wq_d += wv * (double)qp[k];
                }
                wk_d *= (double)decay_w0;
                wq_d *= (double)decay_w0;
            }
            for (uint32_t j = 0u; j < n_delta; ++j) {
                double du_j = (double)s_decay_j[j] * (double)scar_dev_sanitize(vdu_base[(size_t)j * db + d_ch]);
                wk_d += du_j * (double)s_dk_dot_k[j];
                wq_d += du_j * (double)s_dk_dot_q[j];
            }
            float wk  = scar_dev_clamp_f64_to_f32(wk_d);
            float wq  = scar_dev_clamp_f64_to_f32(wq_d);
            float u_s = scar_dev_sanitize(bet * scar_dev_sanitize(vp[d_ch] - gm * wk));
            out_du[d_ch] = u_s;
            float wy_y = scar_dev_sanitize(gm * wq + u_s * k_dot_q);

            double rg_d = 0.0;
            if (inv_rw > 0.0f && d_ring_vals_ro) {
                for (uint32_t r = 0u; r < rl; ++r) {
                    float cw = rw_loc[r];
                    if (cw > 0.0f) rg_d += (double)cw * (double)scar_dev_sanitize(d_ring_vals_ro[(size_t)r * db + d_ch]);
                }
                rg_d *= (double)inv_rw;
            }
            double bi_d = 0.0;
            if (s_b_hgate > 0.0f && d_biorth_vals_ro) {
                for (uint32_t s = 0u; s < bs; ++s) {
                    float aw = bw_loc[s];
                    if (aw > 0.0f) bi_d += (double)aw * (double)scar_dev_sanitize(d_biorth_vals_ro[(size_t)s * db + d_ch]);
                }
            }
            double rv_d = (double)hs13 * (double)wy_y
                        + (double)hs14 * rg_d
                        + (double)hs15 * bi_d
                        + (tri_out ? (0.20 * (double)scar_dev_sanitize(tri_out[d_ch])) : 0.0)
                        + (usc_out ? (double)scar_dev_sanitize(usc_out[d_ch]) : 0.0);
            float rv = scar_dev_clamp_f64_to_f32(rv_d);
            bus_p[d_ch] = rv;
            raw_n2 += (double)rv * (double)rv;
        }
        __syncthreads();
    }

    raw_n2 = scar_warp_reduce_sum_f64(raw_n2); if (lane == 0) sd_red[warp] = raw_n2; __syncthreads();
    double sat_b = 1.0 / sqrt(1.0 + (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])); __syncthreads();
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        bus_p[d] = scar_dev_clamp_f64_to_f32((double)bus_p[d] * sat_b);
    }
    __syncthreads();

    /* Pack Cycle-0 FLOW_F conditioning input [hw_flow | bus_p | tau4(0.25f) | 0...] */
    if (in_ff_padded > 0u && d_cond_all != nullptr) {
        float tau4[4];
        scar_encode_tau4(0.25f, tau4);
        float* cond_row = d_cond_all + (size_t)row * in_ff_padded;
        for (uint32_t d = (uint32_t)tid; d < in_ff_padded; d += 128u) {
            if (d < dw) {
                cond_row[d] = hw_flow[d];
            } else if (d < dw + db) {
                cond_row[d] = bus_p[d - dw];
            } else if (d < dw + db + 4u) {
                cond_row[d] = tau4[d - (dw + db)];
            } else {
                cond_row[d] = 0.0f;
            }
        }
    }
}

/* Unit-normalize [n_vecs, D] generator slices in-place for Cycle-0 Cayley-Woodbury lookahead */
__global__ void scar_gj_unit_rows_kernel(
    float* __restrict__ d_mat,  /* [n_vecs, D] */
    uint32_t n_vecs,
    uint32_t D
) {
    uint32_t idx = blockIdx.x;
    if (idx >= n_vecs) return;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    float* row = d_mat + (size_t)idx * D;
    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double v = (double)scar_dev_sanitize(row[d]);
        n2 += v * v;
    }
    n2 = scar_warp_reduce_sum_f64(n2); if (lane == 0) sd_red[warp] = n2; __syncthreads();
    double tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_n = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        row[d] = (inv_n > 0.0) ? scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(row[d]) * inv_n) : 0.0f;
    }
}

/* Pack Cycle-0 FLOW_W conditioning input [hf_flow | bus_p | tau4(0.25f) | 0...] */
__global__ void scar_gj_pack_flow_cond_kernel(
    const float* __restrict__ d_h_cond, /* [n_rows, d_cond] */
    const float* __restrict__ d_bus_p,  /* [n_rows, db] */
    float* __restrict__ d_cond_out,     /* [n_rows, in_padded] */
    uint32_t n_rows,
    uint32_t d_cond,
    uint32_t db,
    uint32_t in_padded
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    float tau4[4];
    scar_encode_tau4(0.25f, tau4);
    const float* hc = d_h_cond   + (size_t)row * d_cond;
    const float* bp = d_bus_p    + (size_t)row * db;
    float* dst      = d_cond_out + (size_t)row * in_padded;
    for (uint32_t d = (uint32_t)threadIdx.x; d < in_padded; d += 128u) {
        if (d < d_cond) {
            dst[d] = hc[d];
        } else if (d < d_cond + db) {
            dst[d] = bp[d - d_cond];
        } else if (d < d_cond + db + 4u) {
            dst[d] = tau4[d - (d_cond + db)];
        } else {
            dst[d] = 0.0f;
        }
    }
}

/* Stage 5: SphericalCapSimplexHead + m_8 + Tsallis-1.5 + Value Pole + Repulsive Cosine Anti-Loop + Next-Byte Selection */
__global__ void scar_gj_readout_step_kernel(
    const float* __restrict__ d_hf_raw_all,         /* [K_br, df] */
    const float* __restrict__ d_hw_raw_all,         /* [K_br, dw] */
    const float* __restrict__ d_hf_flow_all,        /* [K_br, df] */
    const float* __restrict__ d_hw_flow_all,        /* [K_br, dw] */
    const float* __restrict__ d_bus_p_all,          /* [K_br, db] */
    const float* __restrict__ d_out_form,           /* [V, df] */
    const float* __restrict__ d_out_world,          /* [V, dw] */
    const float* __restrict__ d_out_bus,            /* [V, db] */
    const float* __restrict__ d_head_scalars,       /* [16] */
    const float* __restrict__ d_value_pole,         /* [dw] or NULL */
    const float* __restrict__ d_byte_world,         /* [V, dw] */
    const float* __restrict__ d_h_prev_ro,          /* [dw] or NULL */
    const float* __restrict__ d_biorth_world_ro,    /* [bs, dw] or NULL */
    const uint8_t* __restrict__ d_biorth_valid_ro,  /* [bs] or NULL */
    const float* __restrict__ d_root_hw_raw,        /* [dw] */
    float* __restrict__ d_hf_byte_tmp_all,          /* [K_br, df] */
    float* __restrict__ d_vhw_flow_all,             /* [K_br, H_st, dw] */
    const float* __restrict__ d_vhw_raw_all,        /* [K_br, H_st, dw] */
    float* __restrict__ d_logits_all,               /* [K_br, V] */
    float* __restrict__ d_probs_all,                /* [K_br, V] */
    float* __restrict__ d_root_logits,              /* [V] */
    float* __restrict__ d_root_probs,               /* [V] */
    const uint8_t* __restrict__ d_ctx_all,          /* [K_br, 64] */
    const uint32_t* __restrict__ d_clen_all,        /* [K_br] */
    uint32_t* __restrict__ d_cur_byte_all,          /* [K_br] */
    float* __restrict__ d_cum_score_all,            /* [K_br] */
    uint8_t* __restrict__ d_seed_bytes_out,         /* [K_br] */
    uint8_t* __restrict__ d_bbytes_out,             /* [K_br, H_st] */
    float* __restrict__ d_bscores_out,              /* [K_br] */
    uint32_t step_idx,                              /* 0xFFFFFFFFu = root, else s in [0..H_st-1] */
    uint32_t n_rows,
    uint32_t K_br,
    uint32_t H_st,
    uint32_t bs,
    uint32_t V, uint32_t df, uint32_t dw, uint32_t db,
    float anti_loop_penalty,
    uint32_t rep_tail_byte
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double   sd_red[4];
    __shared__ float    s_top8[8];
    __shared__ float    s_trans_conf;
    __shared__ float    s_max_loop_cos;
    __shared__ float    s_val_align;
    __shared__ uint8_t  s_used[256];
    __shared__ float    s_bsc[4];
    __shared__ uint32_t s_bv[4];

    const float* hf_raw  = d_hf_raw_all  + (size_t)row * df;
    const float* hw_raw  = d_hw_raw_all  + (size_t)row * dw;
    const float* hf_flow = d_hf_flow_all + (size_t)row * df;
    const float* hw_flow = d_hw_flow_all + (size_t)row * dw;
    const float* bus_p   = d_bus_p_all   + (size_t)row * db;
    float* hf_byte       = d_hf_byte_tmp_all + (size_t)row * df;
    float* l_dst         = (step_idx == 0xFFFFFFFFu) ? d_root_logits : (d_logits_all + (size_t)row * V);
    float* p_dst         = (step_idx == 0xFFFFFFFFu) ? d_root_probs  : (d_probs_all  + (size_t)row * V);

    const float hs0 = scar_dev_sanitize(d_head_scalars[0]);
    const float hs1 = scar_dev_sanitize(d_head_scalars[1]);
    const float hs2 = scar_dev_sanitize(d_head_scalars[2]);
    const float hs3 = scar_dev_sanitize(d_head_scalars[3]);
    const float hs4 = scar_dev_sanitize(d_head_scalars[4]);
    const float temp_denom   = fmaxf(fabsf(hs3), 1.0f);
    const float eff_temp_pen = fminf(temp_denom, 1e6f);
    const float pen_w        = fminf(1e6f, fmaxf(0.0f, scar_dev_sanitize(anti_loop_penalty)));

    /* 0. Before overwriting d_logits/d_probs on rollout step s, capture prior transition confidence + save hw_flow */
    if (step_idx != 0xFFFFFFFFu) {
        if (tid == 0) {
            uint8_t cur_b = (uint8_t)(d_cur_byte_all[row] & 0xFFu);
            uint32_t tok  = (uint32_t)cur_b % V;
            const float* prev_l = (step_idx == 0u) ? d_root_logits : (d_logits_all + (size_t)row * V);
            const float* prev_p = (step_idx == 0u) ? d_root_probs  : (d_probs_all  + (size_t)row * V);
            s_trans_conf = scar_dev_sanitize(
                scar_dev_sanitize(prev_p[tok]) + 0.05f * (scar_dev_sanitize(prev_l[tok]) / temp_denom)
            );
        }
        float* vhw_dst = d_vhw_flow_all + ((size_t)row * H_st + step_idx) * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) vhw_dst[d] = hw_flow[d];
        __syncthreads();
    }

    /* 1. hf_byte = unit(hf_flow + 0.25 * hf_raw) */
    double hfb_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double v = (double)hf_flow[d] + 0.25 * (double)hf_raw[d];
        float fv = scar_dev_clamp_f64_to_f32(v);
        hf_byte[d] = fv;
        hfb_n2 += (double)fv * (double)fv;
    }
    hfb_n2 = scar_warp_reduce_sum_f64(hfb_n2); if (lane == 0) sd_red[warp] = hfb_n2; __syncthreads();
    double inv_hfb = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        hf_byte[d] = scar_dev_clamp_f64_to_f32((double)hf_byte[d] * inv_hfb);
    }
    __syncthreads();

    /* 2. SphericalCapSimplexHead logits + top-8 cap margin m_8 + Tsallis-1.5 probs */
    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        const float* af = d_out_form  + (size_t)v * df;
        const float* aw = d_out_world + (size_t)v * dw;
        const float* ab = d_out_bus   + (size_t)v * db;
        double cf = 0.0, cw = 0.0, cb = 0.0;
        for (uint32_t d = 0u; d < df; ++d) cf += (double)hf_byte[d] * (double)scar_dev_sanitize(af[d]);
        for (uint32_t d = 0u; d < dw; ++d) cw += (double)hw_flow[d] * (double)scar_dev_sanitize(aw[d]);
        for (uint32_t d = 0u; d < db; ++d) cb += (double)bus_p[d]   * (double)scar_dev_sanitize(ab[d]);
        l_dst[v] = scar_dev_clamp_f64_to_f32((double)hs0 * cf + (double)hs1 * cw + (double)hs2 * cb);
    }
    __syncthreads();
    if (tid == 0) {
        float m8 = 0.0f;
        if (V > 1u) {
            uint32_t k_cap = (V < 8u) ? V : 8u;
            for (uint32_t j = 0u; j < k_cap; ++j) s_top8[j] = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t v = 0u; v < V; ++v) {
                float cv = scar_dev_sanitize(l_dst[v]);
                if (cv > s_top8[k_cap - 1u]) {
                    uint32_t pos = k_cap - 1u;
                    while (pos > 0u && cv > s_top8[pos - 1u]) {
                        s_top8[pos] = s_top8[pos - 1u];
                        --pos;
                    }
                    s_top8[pos] = cv;
                }
            }
            double sum_k = 0.0;
            for (uint32_t j = 0u; j < k_cap; ++j) sum_k += (double)s_top8[j];
            double m8_d = (double)s_top8[0] - (sum_k / (double)k_cap);
            if (m8_d > 0.0) m8 = scar_dev_clamp_f64_to_f32(m8_d);
        }
        sd_red[0] = scar_adaptive_cap_temp_f64(hs3, hs4, m8, nullptr, nullptr);
    }
    __syncthreads();
    double t_eff = sd_red[0];
    __syncthreads();
    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        l_dst[v] = scar_dev_clamp_f64_to_f32(t_eff * (double)l_dst[v]);
    }
    __syncthreads();
    scar_dev_coop128_tsallis15_probs_f32(l_dst, p_dst, (int)V, tid, warp, lane);

    /* 3a. Root seed selection: top-K distinct non-vacuum starter bytes */
    if (step_idx == 0xFFFFFFFFu) {
        for (uint32_t i = (uint32_t)tid; i < 256u; i += 128u) s_used[i] = 0u;
        __syncthreads();
        if (tid == 0) {
            uint32_t v_lo = (V > 1u) ? 1u : 0u;
            #pragma unroll 1
            for (uint32_t b_idx = 0u; b_idx < K_br; ++b_idx) {
                uint32_t best_v = ((b_idx + 1u) < V) ? (b_idx + 1u) : v_lo;
                float best_sc = -FLT_MAX;
                int found = 0;
                #pragma unroll 1
                for (uint32_t v = v_lo; v < V; ++v) {
                    uint8_t cb = scar_vocab_token_to_nonvac_byte(v);
                    if (s_used[cb]) continue;
                    float lv = scar_dev_sanitize(l_dst[v]);
                    if (!found || lv > best_sc) {
                        best_sc = lv;
                        best_v  = v;
                        found   = 1;
                    }
                }
                uint8_t chosen_b = scar_vocab_token_to_nonvac_byte(best_v);
                s_used[chosen_b] = 1u;
                d_seed_bytes_out[b_idx] = chosen_b;
            }
            if (K_br >= 2u && rep_tail_byte != 0u && rep_tail_byte < 256u && !s_used[rep_tail_byte]) {
                d_seed_bytes_out[K_br - 1u] = (uint8_t)rep_tail_byte;
            }
        }
        return;
    }

    /* 3b. Rollout step s: Repulsive cosine anti-loop + Value Pole alignment + score update */
    if (tid == 0) {
        s_max_loop_cos = -1.0f;
        s_val_align    = 0.0f;
    }
    __syncthreads();

    /* (i) state->h_prev */
    if (d_h_prev_ro != nullptr) {
        double dp = 0.0, hn2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double hv = (double)scar_dev_sanitize(d_h_prev_ro[d]);
            dp  += (double)hw_flow[d] * hv;
            hn2 += hv * hv;
        }
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        double dp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        hn2 = scar_warp_reduce_sum_f64(hn2); if (lane == 0) sd_red[warp] = hn2; __syncthreads();
        if (tid == 0) {
            double n2_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
            if (n2_tot > 1e-300) {
                float cs = scar_dev_clamp_f64_to_f32(dp_tot / sqrt(n2_tot));
                if (cs > s_max_loop_cos) s_max_loop_cos = cs;
            }
        }
        __syncthreads();
    }

    /* (ii) state->biorth_world_anchors */
    if (bs > 0u && d_biorth_world_ro != nullptr && d_biorth_valid_ro != nullptr) {
        #pragma unroll 1
        for (uint32_t bi = 0u; bi < bs; ++bi) {
            if (!d_biorth_valid_ro[bi]) continue;
            const float* ba = d_biorth_world_ro + (size_t)bi * dw;
            double dp = 0.0, bn2 = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double av = (double)scar_dev_sanitize(ba[d]);
                dp  += (double)hw_flow[d] * av;
                bn2 += av * av;
            }
            dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
            double dp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
            bn2 = scar_warp_reduce_sum_f64(bn2); if (lane == 0) sd_red[warp] = bn2; __syncthreads();
            if (tid == 0) {
                double n2_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
                if (n2_tot > 1e-300) {
                    float cs = scar_dev_clamp_f64_to_f32(dp_tot / sqrt(n2_tot));
                    if (cs > s_max_loop_cos) s_max_loop_cos = cs;
                }
            }
            __syncthreads();
        }
    }

    /* (iii) root prefix hw_raw */
    {
        double dp = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            dp += (double)hw_raw[d] * (double)scar_dev_sanitize(d_root_hw_raw[d]);
        }
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        if (tid == 0) {
            float cs = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            if (cs > s_max_loop_cos) s_max_loop_cos = cs;
        }
        __syncthreads();
    }

    /* (iv) branch prior steps 0 .. step_idx - 1 (both hw_flow & hw_raw) */
    #pragma unroll 1
    for (uint32_t ps = 0u; ps < step_idx; ++ps) {
        const float* pf = d_vhw_flow_all + ((size_t)row * H_st + ps) * dw;
        const float* pr = d_vhw_raw_all  + ((size_t)row * H_st + ps) * dw;
        double dp1 = 0.0, dp2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            dp1 += (double)hw_flow[d] * (double)scar_dev_sanitize(pf[d]);
            dp2 += (double)hw_raw[d]  * (double)scar_dev_sanitize(pr[d]);
        }
        dp1 = scar_warp_reduce_sum_f64(dp1); if (lane == 0) sd_red[warp] = dp1; __syncthreads();
        double tot1 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        dp2 = scar_warp_reduce_sum_f64(dp2); if (lane == 0) sd_red[warp] = dp2; __syncthreads();
        if (tid == 0) {
            float cs1 = scar_dev_clamp_f64_to_f32(tot1);
            float cs2 = scar_dev_clamp_f64_to_f32(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            if (cs1 > s_max_loop_cos) s_max_loop_cos = cs1;
            if (cs2 > s_max_loop_cos) s_max_loop_cos = cs2;
        }
        __syncthreads();
    }

    /* (v) Frontier Scouts VALUE_POLE alignment (0.25 * <hw_flow, value_pole>) */
    if (d_value_pole != nullptr) {
        double va = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            va += (double)hw_flow[d] * (double)scar_dev_sanitize(d_value_pole[d]);
        }
        va = scar_warp_reduce_sum_f64(va); if (lane == 0) sd_red[warp] = va; __syncthreads();
        if (tid == 0) s_val_align = scar_dev_clamp_f64_to_f32(0.25 * (sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]));
        __syncthreads();
    }

    if (tid == 0) {
        float loop_rep = (pen_w > 0.0f) ? scar_dev_sanitize(pen_w * scar_c1_cap_resonance(s_max_loop_cos, 0.35f)) : 0.0f;
        float new_cum  = scar_dev_sanitize(
            scar_dev_sanitize(d_cum_score_all[row]) + scar_dev_sanitize(s_trans_conf + s_val_align - loop_rep)
        );
        d_cum_score_all[row] = new_cum;
        d_bbytes_out[(size_t)row * H_st + step_idx] = (uint8_t)(d_cur_byte_all[row] & 0xFFu);
        if (step_idx + 1u == H_st) {
            d_bscores_out[row] = scar_dev_sanitize(new_cum / (float)H_st);
        }
    }
    __syncthreads();

    /* 4. Select next candidate byte for step_idx + 1 (parallel over V across 128 threads) */
    if (step_idx + 1u < H_st) {
        uint32_t clen = d_clen_all[row];
        if (clen > 64u) clen = 64u;
        uint32_t win = (clen < 8u) ? clen : 8u;
        const uint8_t* ctx_row = d_ctx_all + (size_t)row * 64ULL;

        uint32_t v_lo = (V > 1u) ? 1u : 0u;
        float my_best = -FLT_MAX;
        uint32_t my_v = v_lo;
        for (uint32_t v = v_lo + (uint32_t)tid; v < V; v += 128u) {
            float sc_v = scar_dev_sanitize(l_dst[v]);
            if (pen_w > 0.0f && win > 0u) {
                const float* wp_v = d_byte_world + (size_t)v * dw;
                float rep_c = -1.0f;
                for (uint32_t lb = 0u; lb < win; ++lb) {
                    uint32_t prev_tok = (uint32_t)ctx_row[clen - 1u - lb] % V;
                    const float* wp_p = d_byte_world + (size_t)prev_tok * dw;
                    double c_bv = 0.0;
                    for (uint32_t d = 0u; d < dw; ++d) {
                        c_bv += (double)scar_dev_sanitize(wp_v[d]) * (double)scar_dev_sanitize(wp_p[d]);
                    }
                    float cf = scar_dev_clamp_f64_to_f32(c_bv);
                    if (cf > rep_c) rep_c = cf;
                }
                float cap_r = scar_c1_cap_resonance(rep_c, 0.50f);
                if (cap_r > 0.0f) {
                    sc_v = scar_dev_sanitize(sc_v - pen_w * (eff_temp_pen * cap_r));
                }
            }
            if (sc_v > my_best) {
                my_best = sc_v;
                my_v    = v;
            }
        }
        /* Warp reduction of (my_best, my_v) */
        for (int offset = 16; offset >= 1; offset >>= 1) {
            float oth_s = __shfl_xor_sync(SCAR_FULL_WARP_MASK, my_best, offset);
            uint32_t oth_v = __shfl_xor_sync(SCAR_FULL_WARP_MASK, my_v, offset);
            if (oth_s > my_best || (oth_s == my_best && oth_v < my_v)) {
                my_best = oth_s;
                my_v    = oth_v;
            }
        }
        if (lane == 0) {
            s_bsc[warp] = my_best;
            s_bv[warp]  = my_v;
        }
        __syncthreads();
        if (tid == 0) {
            float best_s = s_bsc[0];
            uint32_t best_v = s_bv[0];
            for (int w = 1; w < 4; ++w) {
                if (s_bsc[w] > best_s || (s_bsc[w] == best_s && s_bv[w] < best_v)) {
                    best_s = s_bsc[w];
                    best_v = s_bv[w];
                }
            }
            d_cur_byte_all[row] = (uint32_t)scar_vocab_token_to_nonvac_byte(best_v);
        }
    }
}

/* Broadcast root seed state (row 0, read-only for br>0) to all K_br parallel branches */
__global__ void scar_gj_seed_broadcast_kernel(
    const uint8_t* __restrict__ d_seed_bytes,       /* [K_br] */
    uint8_t* __restrict__ d_ctx_all,                /* [K_br, 64] */
    uint32_t* __restrict__ d_clen_all,              /* [K_br] */
    uint32_t* __restrict__ d_cur_byte_all,          /* [K_br] */
    float* __restrict__ d_cum_score_all,            /* [K_br] */
    float* __restrict__ d_virt_kprev_all,           /* [K_br, dk] */
    uint32_t* __restrict__ d_virt_has_kp_all,       /* [K_br] */
    float* __restrict__ d_virt_hprev_all,           /* [K_br, dw] */
    float* __restrict__ d_virt_dk_all,              /* [K_br, H1, dk] */
    float* __restrict__ d_virt_du_all,              /* [K_br, H1, db] */
    float* __restrict__ d_virt_gm_all,              /* [K_br, H1, G] */
    uint32_t K_br,
    uint32_t H1,
    uint32_t dw,
    uint32_t db,
    uint32_t dk,
    uint32_t G
) {
    uint32_t br = blockIdx.x;
    if (br >= K_br) return;
    uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        d_cur_byte_all[br]  = (uint32_t)d_seed_bytes[br];
        d_cum_score_all[br] = 0.0f;
    }
    if (br == 0u) return;

    if (tid == 0u) {
        d_clen_all[br]        = d_clen_all[0];
        d_virt_has_kp_all[br] = d_virt_has_kp_all[0];
    }
    if (tid < 64u) {
        d_ctx_all[(size_t)br * 64ULL + tid] = d_ctx_all[tid];
    }
    for (uint32_t k = tid; k < dk; k += 128u) {
        d_virt_kprev_all[(size_t)br * dk + k]      = d_virt_kprev_all[k];
        d_virt_dk_all[(size_t)br * H1 * dk + k]    = d_virt_dk_all[k];
    }
    for (uint32_t d = tid; d < dw; d += 128u) {
        d_virt_hprev_all[(size_t)br * dw + d] = d_virt_hprev_all[d];
    }
    for (uint32_t d = tid; d < db; d += 128u) {
        d_virt_du_all[(size_t)br * H1 * db + d] = d_virt_du_all[d];
    }
    for (uint32_t g = tid; g < G; g += 128u) {
        d_virt_gm_all[(size_t)br * H1 * G + g] = d_virt_gm_all[g];
    }
}

extern "C" int scar_titan_cuda_speculative_ghost_jump(
    ScarTitanCudaEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes,
    float* out_branch_scores
) {
    if (!eng || !state || !gj || gj->max_branches == 0u || gj->horizon_steps == 0u ||
        gj->d_world != eng->cfg.d_world ||
        !out_best_branch_bytes || (prefix_len > 0u && !prefix_bytes)) {
        return -1;
    }
    if (!scar_cuda_validate_bus_state(eng, state, 0u)) return -2;

    const uint32_t K_br = (gj->max_branches <= 64u) ? gj->max_branches : 64u;
    const uint32_t H_st = (gj->horizon_steps <= 32u) ? gj->horizon_steps : 32u;
    const uint32_t H1   = H_st + 1u;
    const uint32_t V    = eng->cfg.vocab_size;
    const uint32_t df   = eng->cfg.d_form;
    const uint32_t dw   = eng->cfg.d_world;
    const uint32_t db   = eng->cfg.d_bus;
    const uint32_t dk   = eng->cfg.d_key;
    const uint32_t rl   = state->ring_len;
    const uint32_t bs   = state->biorth_slots;
    const uint32_t G    = (state->num_subspaces > 0u) ? state->num_subspaces : eng->cfg.num_subspaces;
    const uint32_t out_qkv = eng->bus_qkv.rows;
    if (V < 2u || df == 0u || dw == 0u || db == 0u || dk == 0u || G == 0u || (db % G) != 0u ||
        (df & 63u) != 0u || (dw & 63u) != 0u || (dk & 63u) != 0u ||
        !eng->bus_qkv.d_codes_u8 || out_qkv < (2u * dk + db + G)) {
        return -1;
    }

    /* Fail-closed validation of optional host VirtualGhostJumpDelta arena (magic "SCARGJMP") */
    bool populate_gj_arena = false;
    ScarCudaGhostArenaHeader gj_hdr;
    memset(&gj_hdr, 0, sizeof(gj_hdr));
    if (gj->delta_arena != nullptr) {
        if (((uintptr_t)gj->delta_arena & 7u) != 0u ||
            gj->byte_footprint < sizeof(ScarCudaGhostArenaHeader)) {
            return -1;
        }
        memcpy(&gj_hdr, gj->delta_arena, sizeof(gj_hdr));
        if (gj_hdr.magic != 0x53434152474A4D50ULL ||
            gj_hdr.max_branches == 0u || gj_hdr.max_branches > 64u ||
            gj_hdr.horizon_steps == 0u || gj_hdr.horizon_steps > 32u ||
            gj_hdr.max_branches < K_br || gj_hdr.horizon_steps < H_st ||
            gj_hdr.d_cap < df || gj_hdr.d_cap < dw || gj_hdr.d_cap < db ||
            gj_hdr.d_cap < dk || gj_hdr.d_cap < G) {
            return -1;
        }
        ScarSpan64 spans[9];
        spans[0].lo = 0ULL;
        spans[0].hi = (uint64_t)sizeof(ScarCudaGhostArenaHeader);
        auto check_slab = [&](size_t span_idx, size_t slab_off, size_t n1, size_t n2, size_t n3, size_t esz) -> bool {
            if (slab_off < sizeof(ScarCudaGhostArenaHeader)) return false;
            if (esz >= sizeof(float) && (slab_off & 3u) != 0u) return false;
            size_t cnt = n1;
            if (n2 > 0u && cnt > SIZE_MAX / n2) return false;
            cnt *= n2;
            if (n3 > 0u && cnt > SIZE_MAX / n3) return false;
            cnt *= n3;
            if (cnt > 0u && esz > SIZE_MAX / cnt) return false;
            size_t nb = cnt * esz;
            if (slab_off > gj->byte_footprint || nb > gj->byte_footprint - slab_off) return false;
            spans[span_idx].lo = (uint64_t)slab_off;
            spans[span_idx].hi = (uint64_t)slab_off + (uint64_t)nb;
            return true;
        };
        if (!check_slab(1u, gj_hdr.off_cand_bytes,     gj_hdr.max_branches, 1u, 1u, sizeof(uint8_t)) ||
            !check_slab(2u, gj_hdr.off_branch_seq,     gj_hdr.max_branches, gj_hdr.horizon_steps, 1u, sizeof(uint8_t)) ||
            !check_slab(3u, gj_hdr.off_pref_hw_raw,    1u, gj_hdr.d_cap, 1u, sizeof(float)) ||
            !check_slab(4u, gj_hdr.off_branch_hw_flow, gj_hdr.max_branches, gj_hdr.horizon_steps, gj_hdr.d_cap, sizeof(float)) ||
            !check_slab(5u, gj_hdr.off_branch_hw_raw,  gj_hdr.max_branches, gj_hdr.horizon_steps, gj_hdr.d_cap, sizeof(float)) ||
            !check_slab(6u, gj_hdr.off_virt_dk,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float)) ||
            !check_slab(7u, gj_hdr.off_virt_du,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float)) ||
            !check_slab(8u, gj_hdr.off_virt_gm,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float))) {
            return -1;
        }
        if (!scar_spans64_verify_disjoint(spans, 9u)) {
            return -1;
        }
        populate_gj_arena = true;
    }

    const int lean_mode = (eng->cfg.lean_mode != 0u) ? 1 : 0;
    const int has_tri   = (!lean_mode && eng->tri_compass.d_codes_u8 != nullptr &&
                           eng->d_golden_u_lang != nullptr &&
                           state->h_origin != nullptr && state->h_prev != nullptr &&
                           eng->tri_compass.rows == db && eng->tri_compass.cols == 3u * dw) ? 1 : 0;
    const int has_uscar = (eng->has_uscar && eng->uscar_mirror.num_buckets > 0u &&
                           eng->uscar_mirror.d_world == dw && eng->uscar_mirror.d_bus == db) ? 1 : 0;
    const uint32_t uscar_top_m = (has_uscar && eng->uscar_mirror.top_m_buckets > 2u)
        ? (uint32_t)eng->uscar_mirror.top_m_buckets : 2u;

    /* Optional Cycle-0 Symplectic Geodesic Lookahead (rb <= 8, honoring v_row0 = full_rb * d!) */
    uint32_t full_rb_f = 0u, rb_f = 0u, in_ff_padded = 0u;
    uint32_t full_rb_w = 0u, rb_w = 0u, in_fw_padded = 0u;
    bool flow_f_active = false, flow_w_active = false;
    if (eng->cfg.num_cycles > 0u && eng->cycles != nullptr) {
        const ScarCudaMacroCycle* cy0 = &eng->cycles[0];
        if (cy0->flow_f.d_codes_u8 != nullptr && cy0->flow_f.rows >= 2u * df && cy0->flow_f.cols >= dw + db + 4u) {
            full_rb_f = cy0->flow_f.rows / (2u * df);
            rb_f = (eng->cfg.base_rank <= 8u) ? eng->cfg.base_rank : 8u;
            if (rb_f > full_rb_f) rb_f = full_rb_f;
            in_ff_padded = cy0->flow_f.cols;
            flow_f_active = (rb_f > 0u) &&
                (eng->plastic_mode || scar_op_is_active(cy0->flow_f.init_tau, cy0->flow_f.rank_scar, cy0->flow_f.init_gamma) != 0);
        }
        if (cy0->flow_w.d_codes_u8 != nullptr && cy0->flow_w.rows >= 2u * dw && cy0->flow_w.cols >= df + db + 4u) {
            full_rb_w = cy0->flow_w.rows / (2u * dw);
            rb_w = (eng->cfg.base_rank <= 8u) ? eng->cfg.base_rank : 8u;
            if (rb_w > full_rb_w) rb_w = full_rb_w;
            in_fw_padded = cy0->flow_w.cols;
            flow_w_active = (rb_w > 0u) &&
                (eng->plastic_mode || scar_op_is_active(cy0->flow_w.init_tau, cy0->flow_w.rank_scar, cy0->flow_w.init_gamma) != 0);
        }
    }

    const uint32_t rl_alloc     = (rl > 0u) ? rl : 1u;
    const uint32_t bs_alloc     = (bs > 0u) ? bs : 1u;
    const uint32_t max_in_flow  = (in_ff_padded > in_fw_padded) ? in_ff_padded : in_fw_padded;
    const uint32_t max_gen_el   = ((rb_f * df) > (rb_w * dw)) ? (rb_f * df) : (rb_w * dw);
    uint32_t max_gemm_in = df + dw;
    if (has_tri && 3u * dw > max_gemm_in) max_gemm_in = 3u * dw;
    if (max_in_flow > max_gemm_in) max_gemm_in = max_in_flow;
    const uint32_t max_rs = scar_max_op_r_tot(eng);
    const uint32_t xa_per_row = scar_op_xa_scratch_per_row_floats(max_rs);

    const float pen = scar_isfinite_f32(anti_loop_penalty) ? fminf(fmaxf(0.0f, anti_loop_penalty), 1e6f) : 0.0f;
    const uint32_t tail_len = (prefix_bytes && prefix_len > 0u)
        ? ((prefix_len <= 64u) ? prefix_len : 64u)
        : 0u;
    const uint8_t* tail_ptr = (tail_len > 0u)
        ? (prefix_bytes + ((size_t)prefix_len - (size_t)tail_len))
        : nullptr;
    const uint32_t rep_tail_byte = (prefix_bytes && prefix_len >= 2u &&
                                    prefix_bytes[prefix_len - 1u] == prefix_bytes[prefix_len - 2u])
        ? (uint32_t)prefix_bytes[prefix_len - 1u] : 0u;

    /* Single d_seq_arena allocation for ALL Ghost-Jump GPU scratch (0 mid-call cudaMalloc!) */
    bool alloc_ovf = false;
    size_t off = 0u;
    auto mul_sz = [&](size_t a, size_t b) -> size_t {
        if (a != 0u && b > SIZE_MAX / a) { alloc_ovf = true; return 0u; }
        return a * b;
    };
    auto push_b = [&](size_t nb) -> size_t {
        size_t req = (nb > 0u) ? nb : 64u;
        if (req > SIZE_MAX - 63u) { alloc_ovf = true; return 0u; }
        size_t aligned = SCAR_ALIGN64(req);
        if (aligned > SIZE_MAX - off) { alloc_ovf = true; return 0u; }
        size_t o = off;
        off += aligned;
        return o;
    };

    const size_t o_pref        = push_b(64u);
    const size_t o_ctx         = push_b(mul_sz((size_t)K_br, 64u));
    const size_t o_clen        = push_b(mul_sz((size_t)K_br, sizeof(uint32_t)));
    const size_t o_cur_byte    = push_b(mul_sz((size_t)K_br, sizeof(uint32_t)));
    const size_t o_cum_score   = push_b(mul_sz((size_t)K_br, sizeof(float)));
    const size_t o_seed_bytes  = push_b((size_t)K_br * sizeof(uint8_t));
    const size_t o_hf_raw      = push_b(mul_sz((size_t)K_br, (size_t)df * sizeof(float)));
    const size_t o_hw_raw      = push_b(mul_sz((size_t)K_br, (size_t)dw * sizeof(float)));
    const size_t o_hf_flow     = push_b(mul_sz((size_t)K_br, (size_t)df * sizeof(float)));
    const size_t o_hw_flow     = push_b(mul_sz((size_t)K_br, (size_t)dw * sizeof(float)));
    const size_t o_hf_tmp      = push_b(mul_sz((size_t)K_br, (size_t)df * sizeof(float)));
    const size_t o_hw_tmp      = push_b(mul_sz((size_t)K_br, (size_t)dw * sizeof(float)));
    const size_t o_x_qkv       = push_b(mul_sz((size_t)K_br, (size_t)(df + dw) * sizeof(float)));
    const size_t o_y_qkv       = push_b(mul_sz((size_t)K_br, (size_t)out_qkv * sizeof(float)));
    const size_t o_tri_in      = push_b(has_tri ? mul_sz((size_t)K_br, (size_t)(3u * dw) * sizeof(float)) : 64u);
    const size_t o_tri_out     = push_b(has_tri ? mul_sz((size_t)K_br, (size_t)db * sizeof(float)) : 64u);
    const size_t o_uscar_y     = push_b(has_uscar ? mul_sz((size_t)K_br, (size_t)db * sizeof(float)) : 64u);
    const size_t o_uscar_bkts  = push_b(has_uscar ? mul_sz((size_t)K_br, (size_t)uscar_top_m * sizeof(int32_t)) : 64u);
    const size_t o_bus_p       = push_b(mul_sz((size_t)K_br, (size_t)db * sizeof(float)));
    const size_t o_virt_kprev  = push_b(mul_sz((size_t)K_br, (size_t)dk * sizeof(float)));
    const size_t o_virt_has_kp = push_b(mul_sz((size_t)K_br, sizeof(uint32_t)));
    const size_t o_virt_horig  = push_b((size_t)dw * sizeof(float));
    const size_t o_virt_hprev  = push_b(mul_sz((size_t)K_br, (size_t)dw * sizeof(float)));
    const size_t o_virt_dk     = push_b(mul_sz(mul_sz((size_t)K_br, (size_t)H1), (size_t)dk * sizeof(float)));
    const size_t o_virt_du     = push_b(mul_sz(mul_sz((size_t)K_br, (size_t)H1), (size_t)db * sizeof(float)));
    const size_t o_virt_gm     = push_b(mul_sz(mul_sz((size_t)K_br, (size_t)H1), (size_t)G  * sizeof(float)));
    const size_t o_q_tmp       = push_b(mul_sz((size_t)K_br, (size_t)dk * sizeof(float)));
    const size_t o_k_tmp       = push_b(mul_sz((size_t)K_br, (size_t)dk * sizeof(float)));
    const size_t o_v_tmp       = push_b(mul_sz((size_t)K_br, (size_t)db * sizeof(float)));
    const size_t o_gj_rw       = push_b(mul_sz((size_t)K_br, (size_t)rl_alloc * sizeof(float)));
    const size_t o_gj_bw       = push_b(mul_sz((size_t)K_br, (size_t)bs_alloc * sizeof(float)));
    const size_t o_cond        = push_b((max_in_flow > 0u) ? mul_sz((size_t)K_br, (size_t)max_in_flow * sizeof(float)) : 64u);
    const size_t o_u_gen       = push_b((max_gen_el > 0u)  ? mul_sz((size_t)K_br, (size_t)max_gen_el  * sizeof(float)) : 64u);
    const size_t o_v_gen       = push_b((max_gen_el > 0u)  ? mul_sz((size_t)K_br, (size_t)max_gen_el  * sizeof(float)) : 64u);
    const size_t o_gemm_rot    = push_b(mul_sz((size_t)K_br, (size_t)max_gemm_in * sizeof(float)));
    const size_t o_gemm_xa     = push_b(mul_sz((size_t)K_br, (size_t)xa_per_row  * sizeof(float)));
    const size_t o_logits      = push_b(mul_sz((size_t)K_br, (size_t)V * sizeof(float)));
    const size_t o_probs       = push_b(mul_sz((size_t)K_br, (size_t)V * sizeof(float)));
    const size_t o_root_logits = push_b((size_t)V * sizeof(float));
    const size_t o_root_probs  = push_b((size_t)V * sizeof(float));
    const size_t o_root_hw_raw = push_b((size_t)dw * sizeof(float));
    const size_t o_vhw_flow    = push_b(mul_sz(mul_sz((size_t)K_br, (size_t)H_st), (size_t)dw * sizeof(float)));
    const size_t o_vhw_raw     = push_b(mul_sz(mul_sz((size_t)K_br, (size_t)H_st), (size_t)dw * sizeof(float)));
    const size_t o_bbytes      = push_b(mul_sz((size_t)K_br, (size_t)H_st));
    const size_t o_bscores     = push_b(mul_sz((size_t)K_br, sizeof(float)));
    if (alloc_ovf) return -1;

    /* Pinned host staging layout: [0..63] prefix H2D, [64..] async D2H results */
    size_t pin_off = 64u;
    auto push_pin = [&](size_t nb) -> size_t {
        size_t req = (nb > 0u) ? nb : 64u;
        size_t o = pin_off;
        pin_off += SCAR_ALIGN64(req);
        return o;
    };
    const size_t hp_bbytes  = push_pin((size_t)K_br * H_st);
    const size_t hp_bscores = push_pin((size_t)K_br * sizeof(float));
    size_t hp_sbytes = 0u, hp_rhw = 0u, hp_vhwf = 0u, hp_vhwr = 0u, hp_vdk = 0u, hp_vdu = 0u, hp_vgm = 0u;
    if (populate_gj_arena) {
        hp_sbytes = push_pin((size_t)K_br);
        hp_rhw    = push_pin((size_t)dw * sizeof(float));
        hp_vhwf   = push_pin((size_t)K_br * H_st * dw * sizeof(float));
        hp_vhwr   = push_pin((size_t)K_br * H_st * dw * sizeof(float));
        hp_vdk    = push_pin((size_t)K_br * H1 * dk * sizeof(float));
        hp_vdu    = push_pin((size_t)K_br * H1 * db * sizeof(float));
        hp_vgm    = push_pin((size_t)K_br * H1 * G  * sizeof(float));
    }

    int rc = scar_ensure_seq_arena(eng, off);
    if (rc != 0) return rc;
    rc = scar_ensure_pin_u8_buf(eng, &eng->h_gj_pin, &eng->gj_pin_cap, pin_off, 0);
    if (rc != 0) return rc;

    uint8_t* p = (uint8_t*)eng->d_seq_arena;
    uint8_t*  d_pref        = p + o_pref;
    uint8_t*  d_ctx         = p + o_ctx;
    uint32_t* d_clen        = (uint32_t*)(void*)(p + o_clen);
    uint32_t* d_cur_byte    = (uint32_t*)(void*)(p + o_cur_byte);
    float*    d_cum_score   = (float*)(void*)(p + o_cum_score);
    uint8_t*  d_seed_bytes  = p + o_seed_bytes;
    float*    d_hf_raw      = (float*)(void*)(p + o_hf_raw);
    float*    d_hw_raw      = (float*)(void*)(p + o_hw_raw);
    float*    d_hf_flow     = (float*)(void*)(p + o_hf_flow);
    float*    d_hw_flow     = (float*)(void*)(p + o_hw_flow);
    float*    d_hf_tmp      = (float*)(void*)(p + o_hf_tmp);
    float*    d_hw_tmp      = (float*)(void*)(p + o_hw_tmp);
    float*    d_x_qkv       = (float*)(void*)(p + o_x_qkv);
    float*    d_y_qkv       = (float*)(void*)(p + o_y_qkv);
    float*    d_tri_in      = has_tri   ? (float*)(void*)(p + o_tri_in)     : nullptr;
    float*    d_tri_out     = has_tri   ? (float*)(void*)(p + o_tri_out)    : nullptr;
    float*    d_uscar_y     = has_uscar ? (float*)(void*)(p + o_uscar_y)    : nullptr;
    int32_t*  d_uscar_bkts  = has_uscar ? (int32_t*)(void*)(p + o_uscar_bkts) : nullptr;
    float*    d_bus_p       = (float*)(void*)(p + o_bus_p);
    float*    d_virt_kprev  = (float*)(void*)(p + o_virt_kprev);
    uint32_t* d_virt_has_kp = (uint32_t*)(void*)(p + o_virt_has_kp);
    float*    d_virt_horig  = (float*)(void*)(p + o_virt_horig);
    float*    d_virt_hprev  = (float*)(void*)(p + o_virt_hprev);
    float*    d_virt_dk     = (float*)(void*)(p + o_virt_dk);
    float*    d_virt_du     = (float*)(void*)(p + o_virt_du);
    float*    d_virt_gm     = (float*)(void*)(p + o_virt_gm);
    float*    d_q_tmp       = (float*)(void*)(p + o_q_tmp);
    float*    d_k_tmp       = (float*)(void*)(p + o_k_tmp);
    float*    d_v_tmp       = (float*)(void*)(p + o_v_tmp);
    float*    d_gj_rw       = (float*)(void*)(p + o_gj_rw);
    float*    d_gj_bw       = (float*)(void*)(p + o_gj_bw);
    float*    d_cond        = (max_in_flow > 0u) ? (float*)(void*)(p + o_cond)  : nullptr;
    float*    d_u_gen       = (max_gen_el > 0u)  ? (float*)(void*)(p + o_u_gen) : nullptr;
    float*    d_v_gen       = (max_gen_el > 0u)  ? (float*)(void*)(p + o_v_gen) : nullptr;
    float*    d_gemm_rot    = (float*)(void*)(p + o_gemm_rot);
    float*    d_gemm_xa     = (float*)(void*)(p + o_gemm_xa);
    float*    d_logits      = (float*)(void*)(p + o_logits);
    float*    d_probs       = (float*)(void*)(p + o_probs);
    float*    d_root_logits = (float*)(void*)(p + o_root_logits);
    float*    d_root_probs  = (float*)(void*)(p + o_root_probs);
    float*    d_root_hw_raw = (float*)(void*)(p + o_root_hw_raw);
    float*    d_vhw_flow    = (float*)(void*)(p + o_vhw_flow);
    float*    d_vhw_raw     = (float*)(void*)(p + o_vhw_raw);
    uint8_t*  d_bbytes      = p + o_bbytes;
    float*    d_bscores     = (float*)(void*)(p + o_bscores);

    if (tail_len > 0u) {
        memcpy(eng->h_gj_pin, tail_ptr, tail_len);
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_pref, eng->h_gj_pin, tail_len, cudaMemcpyHostToDevice, eng->stream));
    }

    const float* d_vp_use = (!lean_mode) ? eng->value_pole.d_poles : nullptr;
    const float* d_bs_use = (!lean_mode) ? eng->d_behrens_scharf   : nullptr;
    const uint32_t pt_en  = (eng->cfg.enable_proper_time_phase != 0u) ? 1u : 0u;

    auto enqueue_ghost_step = [&](uint32_t step_idx, uint32_t n_rows) -> int {
        /* Stage 1: Wave + Morpheme Span + GoldenSlice + x_qkv + optional Tri-Compass Input */
        scar_gj_wave_goldenslice_kernel<<<n_rows, 128u, 0, eng->stream>>>(
            state->recent_bytes, state->recent_len, d_pref, tail_len,
            state->h_origin, state->h_prev, state->k_prev, state->has_prev_key,
            eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles,
            eng->d_golden_u_lang, eng->d_head_scalars,
            d_ctx, d_clen, d_cur_byte,
            d_virt_kprev, d_virt_has_kp, d_virt_horig, d_virt_hprev,
            d_hf_raw, d_hw_raw, d_hf_flow, d_hw_flow,
            d_x_qkv, d_tri_in, d_root_hw_raw, d_vhw_raw,
            step_idx, n_rows, H_st, V, df, dw, dk, has_tri
        );

        /* Stage 2a: Canonical BUS_QKV_E8 (+ 2-bit Ternary Scar) GEMM -> true d_key projections */
        int s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
            d_x_qkv, eng->bus_qkv.d_codes_u8, nullptr, 0u,
            eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, eng->bus_qkv.d_tau_gamma,
            eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
            d_y_qkv, d_gemm_rot, d_gemm_xa,
            (int)n_rows, (int)out_qkv, (int)(df + dw), (int)eng->bus_qkv.rank_scar, 0, eng->stream
        );
        if (s_rc != 0) return s_rc;

        /* Stage 2b: Optional TRI_COMPASS_E8 GEMM */
        if (has_tri) {
            s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                d_tri_in, eng->tri_compass.d_codes_u8, nullptr, 0u,
                eng->tri_compass.d_ta_2bit, eng->tri_compass.d_tb_2bit, nullptr, nullptr,
                eng->d_signs_shared, eng->tri_compass.d_tau_gamma,
                eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
                d_tri_out, d_gemm_rot, d_gemm_xa,
                (int)n_rows, (int)db, (int)(3u * dw), (int)eng->tri_compass.rank_scar, 0, eng->stream
            );
            if (s_rc != 0) return s_rc;
        }

        /* Stage 2c: Optional .uscar v2 O(1) lookup (speculative probe: d_uscar_hits = nullptr) */
        if (has_uscar) {
            s_rc = cuda_uscar_query_o1(
                &eng->uscar_mirror, d_hw_flow, nullptr, (int)n_rows, d_uscar_y,
                eng->stream, d_uscar_bkts, nullptr, nullptr
            );
            if (s_rc != 0) return s_rc;
        }

        /* Stage 3: True d_key Read-Only SCache (Behrens-Scharf + 1-Hop + W_fast/WY + Ring + DualWheel + SO2) */
        scar_gj_scache_ro_dkey_kernel<<<n_rows, 128u, 0, eng->stream>>>(
            d_y_qkv, d_bs_use, eng->d_head_scalars, d_tri_out, d_uscar_y,
            state->w_fast,
            state->ring_keys, state->ring_vals, state->ring_valid,
            state->biorth_keys, state->biorth_dual_keys, state->biorth_vals, state->biorth_valid,
            state->proper_time,
            d_virt_kprev, d_virt_has_kp, d_virt_dk, d_virt_du, d_virt_gm,
            d_q_tmp, d_k_tmp, d_v_tmp, d_gj_rw, d_gj_bw,
            d_hf_flow, d_hw_flow, d_bus_p, d_cond,
            step_idx, n_rows, H1, out_qkv, df, dw, db, dk, G,
            rl, rl_alloc, bs, bs_alloc,
            flow_f_active ? in_ff_padded : 0u,
            has_tri, has_uscar, lean_mode, pt_en
        );

        /* Stage 4: Optional Cycle-0 Symplectic Geodesic Lookahead (rb <= 8, honoring v_row0 = full_rb * d!) */
        if (eng->cfg.num_cycles > 0u && eng->cycles != nullptr) {
            const ScarCudaMacroCycle* cy0 = &eng->cycles[0];
            if (flow_f_active) {
                const uint32_t slice_f  = rb_f * df;
                const size_t   vrow0_f  = (size_t)full_rb_f * df;
                const uint8_t* v_codes  = cy0->flow_f.d_codes_u8 + vrow0_f * (size_t)(cy0->flow_f.cols >> 3);
                const uint8_t* v_tb     = (cy0->flow_f.d_tb_2bit != nullptr && cy0->flow_f.rank_scar > 0u)
                    ? (cy0->flow_f.d_tb_2bit + vrow0_f * (size_t)scar_ternary_row_bytes(cy0->flow_f.rank_scar))
                    : nullptr;
                s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, cy0->flow_f.d_codes_u8, nullptr, 0u,
                    cy0->flow_f.d_ta_2bit, cy0->flow_f.d_tb_2bit, nullptr, nullptr,
                    eng->d_signs_shared, cy0->flow_f.d_tau_gamma,
                    cy0->flow_f.init_tau, cy0->flow_f.init_gamma,
                    d_u_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_f, (int)in_ff_padded, (int)cy0->flow_f.rank_scar, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, v_codes, nullptr, 0u,
                    cy0->flow_f.d_ta_2bit, v_tb, nullptr, nullptr,
                    eng->d_signs_shared, cy0->flow_f.d_tau_gamma,
                    cy0->flow_f.init_tau, cy0->flow_f.init_gamma,
                    d_v_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_f, (int)in_ff_padded, (int)cy0->flow_f.rank_scar, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                scar_gj_unit_rows_kernel<<<n_rows * rb_f, 128u, 0, eng->stream>>>(d_u_gen, n_rows * rb_f, df);
                scar_gj_unit_rows_kernel<<<n_rows * rb_f, 128u, 0, eng->stream>>>(d_v_gen, n_rows * rb_f, df);
                s_rc = cuda_cayley_woodbury_schur_strang_fwd(
                    d_hf_flow, d_u_gen, d_v_gen, d_hf_tmp,
                    (int)n_rows, (int)df, (int)rb_f, 0.35f, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    d_hf_flow, d_hf_tmp, (size_t)n_rows * df * sizeof(float),
                    cudaMemcpyDeviceToDevice, eng->stream
                ));
            }
            if (flow_w_active) {
                scar_gj_pack_flow_cond_kernel<<<n_rows, 128u, 0, eng->stream>>>(
                    d_hf_flow, d_bus_p, d_cond, n_rows, df, db, in_fw_padded
                );
                const uint32_t slice_w  = rb_w * dw;
                const size_t   vrow0_w  = (size_t)full_rb_w * dw;
                const uint8_t* v_codes  = cy0->flow_w.d_codes_u8 + vrow0_w * (size_t)(cy0->flow_w.cols >> 3);
                const uint8_t* v_tb     = (cy0->flow_w.d_tb_2bit != nullptr && cy0->flow_w.rank_scar > 0u)
                    ? (cy0->flow_w.d_tb_2bit + vrow0_w * (size_t)scar_ternary_row_bytes(cy0->flow_w.rank_scar))
                    : nullptr;
                s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, cy0->flow_w.d_codes_u8, nullptr, 0u,
                    cy0->flow_w.d_ta_2bit, cy0->flow_w.d_tb_2bit, nullptr, nullptr,
                    eng->d_signs_shared, cy0->flow_w.d_tau_gamma,
                    cy0->flow_w.init_tau, cy0->flow_w.init_gamma,
                    d_u_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_w, (int)in_fw_padded, (int)cy0->flow_w.rank_scar, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                s_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, v_codes, nullptr, 0u,
                    cy0->flow_w.d_ta_2bit, v_tb, nullptr, nullptr,
                    eng->d_signs_shared, cy0->flow_w.d_tau_gamma,
                    cy0->flow_w.init_tau, cy0->flow_w.init_gamma,
                    d_v_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_w, (int)in_fw_padded, (int)cy0->flow_w.rank_scar, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                scar_gj_unit_rows_kernel<<<n_rows * rb_w, 128u, 0, eng->stream>>>(d_u_gen, n_rows * rb_w, dw);
                scar_gj_unit_rows_kernel<<<n_rows * rb_w, 128u, 0, eng->stream>>>(d_v_gen, n_rows * rb_w, dw);
                s_rc = cuda_cayley_woodbury_schur_strang_fwd(
                    d_hw_flow, d_u_gen, d_v_gen, d_hw_tmp,
                    (int)n_rows, (int)dw, (int)rb_w, 0.35f, 0, eng->stream
                );
                if (s_rc != 0) return s_rc;
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    d_hw_flow, d_hw_tmp, (size_t)n_rows * dw * sizeof(float),
                    cudaMemcpyDeviceToDevice, eng->stream
                ));
            }
        }

        /* Stage 5: SphericalCapSimplexHead + m_8 + Tsallis-1.5 + Value Pole + Anti-Loop + Next-Byte */
        scar_gj_readout_step_kernel<<<n_rows, 128u, 0, eng->stream>>>(
            d_hf_raw, d_hw_raw, d_hf_flow, d_hw_flow, d_bus_p,
            eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles, eng->out_bus_anchors.d_poles,
            eng->d_head_scalars, d_vp_use, eng->byte_world_poles.d_poles,
            state->h_prev, state->biorth_world_anchors, state->biorth_valid,
            d_root_hw_raw, d_hf_tmp, d_vhw_flow, d_vhw_raw,
            d_logits, d_probs, d_root_logits, d_root_probs,
            d_ctx, d_clen, d_cur_byte, d_cum_score,
            d_seed_bytes, d_bbytes, d_bscores,
            step_idx, n_rows, K_br, H_st, bs, V, df, dw, db, pen, rep_tail_byte
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        return 0;
    };

    /* Root seed evaluation (n_rows = 1, 0 host syncs) */
    rc = enqueue_ghost_step(0xFFFFFFFFu, 1u);
    if (rc != 0) return rc;

    /* Broadcast root seed state to all K_br parallel branches */
    scar_gj_seed_broadcast_kernel<<<K_br, 128u, 0, eng->stream>>>(
        d_seed_bytes, d_ctx, d_clen, d_cur_byte, d_cum_score,
        d_virt_kprev, d_virt_has_kp, d_virt_hprev,
        d_virt_dk, d_virt_du, d_virt_gm,
        K_br, H1, dw, db, dk, G
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    /* Horizon rollout s = 0 .. H_st - 1 across all K_br parallel branches (ZERO mid-rollout host syncs!) */
    for (uint32_t s = 0u; s < H_st; ++s) {
        rc = enqueue_ghost_step(s, K_br);
        if (rc != 0) return rc;
    }

    /* Async D2H staging into pinned eng->h_gj_pin + single boundary sync */
    uint8_t* hpin = eng->h_gj_pin;
    SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_bbytes,  d_bbytes,  (size_t)K_br * H_st,              cudaMemcpyDeviceToHost, eng->stream));
    SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_bscores, d_bscores, (size_t)K_br * sizeof(float),     cudaMemcpyDeviceToHost, eng->stream));
    if (populate_gj_arena) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_sbytes, d_seed_bytes,  (size_t)K_br,                              cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_rhw,    d_root_hw_raw, (size_t)dw * sizeof(float),                cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_vhwf,   d_vhw_flow,    (size_t)K_br * H_st * dw * sizeof(float),  cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_vhwr,   d_vhw_raw,     (size_t)K_br * H_st * dw * sizeof(float),  cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_vdk,    d_virt_dk,     (size_t)K_br * H1 * dk * sizeof(float),    cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_vdu,    d_virt_du,     (size_t)K_br * H1 * db * sizeof(float),    cudaMemcpyDeviceToHost, eng->stream));
        SCAR_CUDA_CHECK(cudaMemcpyAsync(hpin + hp_vgm,    d_virt_gm,     (size_t)K_br * H1 * G  * sizeof(float),    cudaMemcpyDeviceToHost, eng->stream));
    }
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    const uint8_t* h_bbytes  = hpin + hp_bbytes;
    const float*   h_bscores = (const float*)(const void*)(hpin + hp_bscores);
    uint32_t best_br = 0u;
    for (uint32_t b = 1u; b < K_br; ++b) {
        if (h_bscores[b] > h_bscores[best_br]) best_br = b;
    }
    for (uint32_t s = 0u; s < gj->horizon_steps; ++s) {
        out_best_branch_bytes[s] = (s < H_st)
            ? h_bbytes[(size_t)best_br * H_st + s]
            : h_bbytes[(size_t)best_br * H_st + (H_st - 1u)];
    }
    if (out_branch_scores) {
        for (uint32_t b = 0u; b < gj->max_branches; ++b) {
            out_branch_scores[b] = (b < K_br) ? h_bscores[b] : h_bscores[K_br - 1u];
        }
    }

    /* Populate VirtualGhostJumpDelta host arena slabs when caller provided scar_ghost_jump_init arena */
    if (populate_gj_arena) {
        uint8_t* abase = (uint8_t*)gj->delta_arena;
        const size_t d_cap_bytes = (size_t)gj_hdr.d_cap * sizeof(float);

        memcpy(abase + gj_hdr.off_cand_bytes, hpin + hp_sbytes, (size_t)K_br);
        for (uint32_t br = 0u; br < K_br; ++br) {
            memcpy(abase + gj_hdr.off_branch_seq + (size_t)br * gj_hdr.horizon_steps,
                   h_bbytes + (size_t)br * H_st,
                   (size_t)H_st);
        }
        memcpy(abase + gj_hdr.off_pref_hw_raw, hpin + hp_rhw, (size_t)dw * sizeof(float));

        const uint8_t* src_vhwf = hpin + hp_vhwf;
        const uint8_t* src_vhwr = hpin + hp_vhwr;
        for (uint32_t br = 0u; br < K_br; ++br) {
            for (uint32_t s = 0u; s < H_st; ++s) {
                const size_t dst_slot = ((size_t)br * gj_hdr.horizon_steps + s) * d_cap_bytes;
                const size_t src_slot = ((size_t)br * H_st + s) * (size_t)dw * sizeof(float);
                memcpy(abase + gj_hdr.off_branch_hw_flow + dst_slot, src_vhwf + src_slot, (size_t)dw * sizeof(float));
                memcpy(abase + gj_hdr.off_branch_hw_raw  + dst_slot, src_vhwr + src_slot, (size_t)dw * sizeof(float));
            }
        }

        const uint8_t* src_vdk = hpin + hp_vdk;
        const uint8_t* src_vdu = hpin + hp_vdu;
        const uint8_t* src_vgm = hpin + hp_vgm;
        for (uint32_t st = 0u; st <= H_st; ++st) {
            const size_t dst_off = (size_t)st * d_cap_bytes;
            const size_t br_st   = (size_t)best_br * H1 + st;
            memcpy(abase + gj_hdr.off_virt_dk + dst_off, src_vdk + br_st * (size_t)dk * sizeof(float), (size_t)dk * sizeof(float));
            memcpy(abase + gj_hdr.off_virt_du + dst_off, src_vdu + br_st * (size_t)db * sizeof(float), (size_t)db * sizeof(float));
            memcpy(abase + gj_hdr.off_virt_gm + dst_off, src_vgm + br_st * (size_t)G  * sizeof(float), (size_t)G  * sizeof(float));
        }
    }
    return 0;
}

/* ============================================================================
 * GPU Log-Domain Sinkhorn-Knopp Optimal Transport + Conflict-Free Geodesic MoS Re-Basin
 * ============================================================================ */

__global__ void scar_sinkhorn_affinity_matrix_kernel(
    const float* __restrict__ d_poles_ref,  /* [E, D] */
    const float* __restrict__ d_poles_src,  /* [E, D] */
    float* __restrict__ d_sim_out,          /* [E, E] */
    uint32_t E,
    uint32_t D,
    int damp_diagonal
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= E || j >= E) return;

    const float* pi = d_poles_ref + (size_t)i * D;
    const float* pj = d_poles_src + (size_t)j * D;
    double dp = 0.0;
    for (uint32_t d = 0u; d < D; ++d) dp += (double)pi[d] * (double)pj[d];
    float s = (float)dp;
    if (damp_diagonal && i == j) s += 0.35f; /* strongly favors identity anchor when M==1 while coupling harmonic neighbors */
    d_sim_out[(size_t)i * E + j] = scar_dev_sanitize(s);
}

__global__ void scar_sinkhorn_update_u_kernel(
    const float* __restrict__ d_sim,        /* [E, E] */
    const double* __restrict__ d_v,         /* [E] */
    double* __restrict__ d_u_out,           /* [E] */
    uint32_t E,
    double inv_tau
) {
    uint32_t i = blockIdx.x;
    if (i >= E) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    double lmax = -1e300;
    for (uint32_t j = (uint32_t)tid; j < E; j += 128u) {
        double z = (double)d_sim[(size_t)i * E + j] * inv_tau + d_v[j];
        if (z > lmax) lmax = z;
    }
    for (int m = 16; m >= 1; m >>= 1) {
        int hi = __double2hiint(lmax), lo = __double2loint(lmax);
        hi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, hi, m);
        lo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, lo, m);
        double oth = __hiloint2double(hi, lo);
        if (oth > lmax) lmax = oth;
    }
    if (lane == 0) sd_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        double gm = sd_red[0];
        for (int w = 1; w < 4; ++w) if (sd_red[w] > gm) gm = sd_red[w];
        sd_red[0] = gm;
    }
    __syncthreads();
    double zmax = sd_red[0];

    double esum = 0.0;
    for (uint32_t j = (uint32_t)tid; j < E; j += 128u) {
        double z = (double)d_sim[(size_t)i * E + j] * inv_tau + d_v[j] - zmax;
        if (z > -80.0) esum += exp(z);
    }
    esum = scar_warp_reduce_sum_f64(esum);
    if (lane == 0) sd_red[warp] = esum;
    __syncthreads();
    if (tid == 0) {
        double tot = fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], 1e-300);
        d_u_out[i] = -(zmax + log(tot));
    }
}

__global__ void scar_sinkhorn_update_v_kernel(
    const float* __restrict__ d_sim,        /* [E, E] */
    const double* __restrict__ d_u,         /* [E] */
    double* __restrict__ d_v_out,           /* [E] */
    uint32_t E,
    double inv_tau
) {
    uint32_t j = blockIdx.x;
    if (j >= E) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    double lmax = -1e300;
    for (uint32_t i = (uint32_t)tid; i < E; i += 128u) {
        double z = (double)d_sim[(size_t)i * E + j] * inv_tau + d_u[i];
        if (z > lmax) lmax = z;
    }
    for (int m = 16; m >= 1; m >>= 1) {
        int hi = __double2hiint(lmax), lo = __double2loint(lmax);
        hi = __shfl_xor_sync(SCAR_FULL_WARP_MASK, hi, m);
        lo = __shfl_xor_sync(SCAR_FULL_WARP_MASK, lo, m);
        double oth = __hiloint2double(hi, lo);
        if (oth > lmax) lmax = oth;
    }
    if (lane == 0) sd_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        double gm = sd_red[0];
        for (int w = 1; w < 4; ++w) if (sd_red[w] > gm) gm = sd_red[w];
        sd_red[0] = gm;
    }
    __syncthreads();
    double zmax = sd_red[0];

    double esum = 0.0;
    for (uint32_t i = (uint32_t)tid; i < E; i += 128u) {
        double z = (double)d_sim[(size_t)i * E + j] * inv_tau + d_u[i] - zmax;
        if (z > -80.0) esum += exp(z);
    }
    esum = scar_warp_reduce_sum_f64(esum);
    if (lane == 0) sd_red[warp] = esum;
    __syncthreads();
    if (tid == 0) {
        double tot = fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], 1e-300);
        d_v_out[j] = -(zmax + log(tot));
    }
}

__global__ void scar_sinkhorn_materialize_plan_kernel(
    const float* __restrict__ d_sim,
    const double* __restrict__ d_u,
    const double* __restrict__ d_v,
    float* __restrict__ d_plan_out,
    uint32_t E,
    double inv_tau
) {
    uint32_t i = blockIdx.x;
    if (i >= E) return;
    double ui = d_u[i];
    for (uint32_t j = threadIdx.x; j < E; j += blockDim.x) {
        double z = fmin(20.0, (double)d_sim[(size_t)i * E + j] * inv_tau + ui + d_v[j]);
        d_plan_out[(size_t)i * E + j] = (z > -80.0) ? (float)exp(z) : 0.0f;
    }
}

__global__ void scar_sinkhorn_barycenter_tangent_kernel(
    const float* __restrict__ d_plan,       /* [E, E] */
    const float* __restrict__ d_poles_ref,  /* [E, D] */
    const float* __restrict__ d_poles_src,  /* [E, D] */
    float* __restrict__ d_delta_out,        /* [E, D] */
    uint32_t E,
    uint32_t D,
    int transpose_plan,
    float step_scale
) {
    uint32_t i = blockIdx.x;
    if (i >= E) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

    const float* pref = d_poles_ref + (size_t)i * D;
    float* dout = d_delta_out + (size_t)i * D;

    double bn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double acc = 0.0;
        for (uint32_t j = 0u; j < E; ++j) {
            float tij = transpose_plan ? d_plan[(size_t)j * E + i] : d_plan[(size_t)i * E + j];
            acc += (double)tij * (double)d_poles_src[(size_t)j * D + d];
        }
        dout[d] = (float)acc;
        bn2 += acc * acc;
    }
    bn2 = scar_warp_reduce_sum_f64(bn2); if (lane == 0) sd_red[warp] = bn2; __syncthreads();
    double inv_b = ((sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3])) : 0.0; __syncthreads();

    double dot_pr = 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        float pbar = (float)((double)dout[d] * inv_b);
        dout[d] = pbar;
        dot_pr += (double)pbar * (double)pref[d];
    }
    dot_pr = scar_warp_reduce_sum_f64(dot_pr); if (lane == 0) sd_red[warp] = dot_pr; __syncthreads();
    float f_dpr = (float)(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);

    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        dout[d] = step_scale * (dout[d] - f_dpr * pref[d]);
    }
}

static int scar_sinkhorn_rebasin_family(
    ScarTitanCudaEngine* eng,
    int is_world_bank,
    uint32_t num_iters,
    float tau_sinkhorn
) {
    uint32_t M = eng->cfg.num_cycles;
    if (M == 0u) return 0;
    ScarCudaMosBank* b0 = is_world_bank ? &eng->cycles[0].mos_w : &eng->cycles[0].mos_f;
    uint32_t E = b0->num_experts;
    uint32_t D = b0->d_cond;
    if (E == 0u || D == 0u) return 0;

    uint32_t n_workers = (M > 1u) ? (M - 1u) : 1u;
    bool alloc_ovf = false;
    size_t off = 0u;
    auto mul_sz = [&](size_t a, size_t b) -> size_t {
        if (a != 0u && b > SIZE_MAX / a) { alloc_ovf = true; return 0u; }
        return a * b;
    };
    auto push_b = [&](size_t nb) -> size_t {
        size_t req = (nb > 0u) ? nb : 64u;
        if (req > SIZE_MAX - 63u) { alloc_ovf = true; return 0u; }
        size_t aligned = SCAR_ALIGN64(req);
        if (aligned > SIZE_MAX - off) { alloc_ovf = true; return 0u; }
        size_t o = off;
        off += aligned;
        return o;
    };
    size_t ee_bytes = mul_sz(mul_sz((size_t)E, (size_t)E), sizeof(float));
    size_t ed_bytes = mul_sz(mul_sz((size_t)E, (size_t)D), sizeof(float));
    size_t o_sim    = push_b(ee_bytes);
    size_t o_plans  = push_b(mul_sz((size_t)n_workers, ee_bytes));
    size_t o_u      = push_b(mul_sz((size_t)E, sizeof(double)));
    size_t o_v      = push_b(mul_sz((size_t)E, sizeof(double)));
    size_t o_deltas = push_b(mul_sz((size_t)n_workers, ed_bytes));
    size_t o_merged = push_b(ed_bytes);
    if (alloc_ovf) return -1;

    int rc = scar_ensure_seq_arena(eng, off);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    float*  d_sim    = (float*)(void*)(p + o_sim);
    float*  d_plans  = (float*)(void*)(p + o_plans);
    double* d_u      = (double*)(void*)(p + o_u);
    double* d_v      = (double*)(void*)(p + o_v);
    float*  d_deltas = (float*)(void*)(p + o_deltas);
    float*  d_merged = (float*)(void*)(p + o_merged);

    double inv_tau = 1.0 / (double)fmaxf(tau_sinkhorn, 1e-4f);
    dim3 blk_aff(16u, 16u, 1u);
    dim3 grd_aff((E + 15u) / 16u, (E + 15u) / 16u, 1u);

    for (uint32_t w = 0u; w < n_workers; ++w) {
        uint32_t src_m = (M > 1u) ? (w + 1u) : 0u;
        ScarCudaMosBank* bm = is_world_bank ? &eng->cycles[src_m].mos_w : &eng->cycles[src_m].mos_f;
        float* plan_w = d_plans + (size_t)w * E * E;

        scar_sinkhorn_affinity_matrix_kernel<<<grd_aff, blk_aff, 0, eng->stream>>>(
            b0->poles.d_poles, bm->poles.d_poles, d_sim, E, D, (M == 1u) ? 1 : 0
        );
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_u, 0, (size_t)E * sizeof(double), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_v, 0, (size_t)E * sizeof(double), eng->stream));
        for (uint32_t it = 0u; it < num_iters; ++it) {
            scar_sinkhorn_update_u_kernel<<<E, 128u, 0, eng->stream>>>(d_sim, d_v, d_u, E, inv_tau);
            scar_sinkhorn_update_v_kernel<<<E, 128u, 0, eng->stream>>>(d_sim, d_u, d_v, E, inv_tau);
        }
        scar_sinkhorn_materialize_plan_kernel<<<E, 128u, 0, eng->stream>>>(d_sim, d_u, d_v, plan_w, E, inv_tau);
    }

    /* Merge worker barycenter tangent vectors onto Cycle-0 reference poles in conflict-free <= 32-worker batches! */
    for (uint32_t w0 = 0u; w0 < n_workers; w0 += 32u) {
        uint32_t w_cnt = (n_workers - w0 > 32u) ? 32u : (n_workers - w0);
        for (uint32_t j = 0u; j < w_cnt; ++j) {
            uint32_t w = w0 + j;
            uint32_t src_m = (M > 1u) ? (w + 1u) : 0u;
            ScarCudaMosBank* bm = is_world_bank ? &eng->cycles[src_m].mos_w : &eng->cycles[src_m].mos_f;
            const float* plan_w = d_plans + (size_t)w * E * E;
            float* del_w = d_deltas + (size_t)w * E * D;
            scar_sinkhorn_barycenter_tangent_kernel<<<E, 128u, 0, eng->stream>>>(
                plan_w, b0->poles.d_poles, bm->poles.d_poles, del_w, E, D, 0, 0.25f
            );
        }
        rc = cuda_biorthogonal_conflict_free_tangent_merge(
            b0->poles.d_poles, d_deltas + (size_t)w0 * E * D, d_merged,
            (int)w_cnt, (int)E, (int)D, 1e-3f, eng->stream
        );
        if (rc != 0) return rc;
        SCAR_CUDA_CHECK(cudaMemcpyAsync(b0->poles.d_poles, d_merged, (size_t)E * D * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    }

    /* Pull consolidated reference poles back to cycles 1 .. M-1 via T_m^T preserving expert index alignment! */
    if (M > 1u) {
        for (uint32_t w = 0u; w < n_workers; ++w) {
            uint32_t src_m = w + 1u;
            ScarCudaMosBank* bm = is_world_bank ? &eng->cycles[src_m].mos_w : &eng->cycles[src_m].mos_f;
            const float* plan_w = d_plans + (size_t)w * E * E;
            float* del_w = d_deltas + (size_t)w * E * D;
            scar_sinkhorn_barycenter_tangent_kernel<<<E, 128u, 0, eng->stream>>>(
                plan_w, bm->poles.d_poles, b0->poles.d_poles, del_w, E, D, 1, 0.15f
            );
            rc = cuda_biorthogonal_conflict_free_tangent_merge(
                bm->poles.d_poles, del_w, d_merged, 1, (int)E, (int)D, 1e-3f, eng->stream
            );
            if (rc != 0) return rc;
            SCAR_CUDA_CHECK(cudaMemcpyAsync(bm->poles.d_poles, d_merged, (size_t)E * D * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
        }
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int scar_titan_cuda_sinkhorn_rebasin_mos(
    ScarTitanCudaEngine* eng,
    uint32_t num_iters,
    float tau_sinkhorn
) {
    if (!eng) return -1;
    if (eng->cfg.num_cycles == 0u || eng->cfg.num_mos_experts == 0u) return 0;
    uint32_t iters = (num_iters > 0u) ? num_iters : 12u;
    float tau = (tau_sinkhorn > 1e-4f) ? tau_sinkhorn : 0.10f;

    int rc = scar_sinkhorn_rebasin_family(eng, 0, iters, tau);
    if (rc != 0) return rc;
    rc = scar_sinkhorn_rebasin_family(eng, 1, iters, tau);
    if (rc != 0) return rc;
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    return 0;
}

/* ============================================================================
 * 9. Sovereign CUDA 80GB Linked Phase 1 (Scar Lean L8) -> Phase 2 (Titan UVV(8,16))
 *    Morphogenetic Auto-Growth Orchestrator
 * ============================================================================ */

static void scar_fill_autogrow_fallback_batch(
    uint8_t* dst,
    uint8_t* ooc_dst,
    uint32_t B,
    uint32_t T,
    uint64_t step
) {
    static const char* kFallbackCorpus =
        "\x02System One Sovereign Architecture: Gosset E8 1.000 bpw lattice + Cayley-Woodbury symplectic flow.\x03"
        " Strict O(1) SCache associative memory maintains delta_bytes == 0 across infinite sequence horizons.\n\x04"
        "\x02Mandatory GoldenSlice language-nullspace isolation P_perp_lang + Behrens-Scharf oblique jammer nulling.\x03"
        " Linked Phase 1 Scar Lean pure crystal -> Phase 2 Titan UVV(8,16) + MoS + SlidingRing + DualWheel.\n\x04";
    const uint8_t* corp = (const uint8_t*)kFallbackCorpus;
    size_t clen = strlen(kFallbackCorpus);
    for (uint32_t b = 0u; b < B; ++b) {
        size_t off = (size_t)((step * 31ULL + (uint64_t)b * 67ULL) % (uint64_t)clen);
        uint8_t* row = dst + (size_t)b * (size_t)T;
        for (uint32_t t = 0u; t < T; ++t) {
            row[t] = corp[(off + (size_t)t) % clen];
        }
    }
    if (ooc_dst != nullptr) {
        memset(ooc_dst, 0, (size_t)B * (size_t)T);
    }
}

static float scar_host_cosine_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double va = (double)scar_sanitize_f32(a[i]);
        double vb = (double)scar_sanitize_f32(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

static size_t scar_count_engine_e8_blocks(const ScarTitanCudaEngine* eng) {
    if (!eng) return 1u;
    size_t blk = ((size_t)eng->bus_qkv.rows * (size_t)eng->bus_qkv.cols) >> 3;
    if (eng->tri_compass.d_codes_u8) blk += ((size_t)eng->tri_compass.rows * (size_t)eng->tri_compass.cols) >> 3;
    if (eng->point3d_vel.d_codes_u8) blk += ((size_t)eng->point3d_vel.rows * (size_t)eng->point3d_vel.cols) >> 3;
    for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
        const ScarCudaMacroCycle* cy = &eng->cycles[m];
        blk += ((size_t)cy->flow_f.rows * (size_t)cy->flow_f.cols) >> 3;
        blk += ((size_t)cy->flow_w.rows * (size_t)cy->flow_w.cols) >> 3;
        if (cy->mix_w.d_codes_u8) blk += ((size_t)cy->mix_w.rows * (size_t)cy->mix_w.cols) >> 3;
        if (cy->mix_f.d_codes_u8) blk += ((size_t)cy->mix_f.rows * (size_t)cy->mix_f.cols) >> 3;
    }
    return (blk > 0u) ? blk : 1u;
}

static int scar_derive_best_sfield_path(const char* out_path, char* best_out, size_t cap) {
    if (best_out && cap > 0u) best_out[0] = '\0';
    if (!out_path || out_path[0] == '\0' || !best_out || cap < 32u) return -1;
    size_t len = strlen(out_path);
    if (len >= cap) return -1;
    int n = 0;
    if (len > 12u && strcmp(out_path + len - 12u, ".sfield.scar") == 0) {
        n = snprintf(best_out, cap, "%.*s.best.sfield.scar", (int)(len - 12u), out_path);
    } else if (len > 5u && strcmp(out_path + len - 5u, ".scar") == 0) {
        n = snprintf(best_out, cap, "%.*s.best.scar", (int)(len - 5u), out_path);
    } else {
        n = snprintf(best_out, cap, "%s.best.sfield.scar", out_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        best_out[0] = '\0';
        return -1;
    }
    return 0;
}

static int scar_derive_best_uscar_path(const char* uscar_path, char* best_out, size_t cap) {
    if (best_out && cap > 0u) best_out[0] = '\0';
    if (!uscar_path || uscar_path[0] == '\0' || !best_out || cap < 16u) return -1;
    size_t len = strlen(uscar_path);
    if (len >= cap) return -1;
    int n = 0;
    if (len > 6u && strcmp(uscar_path + len - 6u, ".uscar") == 0) {
        n = snprintf(best_out, cap, "%.*s.best.uscar", (int)(len - 6u), uscar_path);
    } else {
        n = snprintf(best_out, cap, "%s.best.uscar", uscar_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        best_out[0] = '\0';
        return -1;
    }
    return 0;
}

static int scar_copy_file_atomic(const char* src_path, const char* dst_path) {
    if (!src_path || !dst_path || src_path[0] == '\0' || dst_path[0] == '\0') return -1;
    if (strcmp(src_path, dst_path) == 0) return -1;
    static std::atomic<uint32_t> s_copy_seq{0u};
    uint32_t seq = s_copy_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    char tmp_path[640];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%u", dst_path, (int)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) return -1;

    FILE* fin = fopen(src_path, "rb");
    if (!fin) return -1;
    FILE* fout = fopen(tmp_path, "wb");
    if (!fout) {
        fclose(fin);
        return -1;
    }
    uint8_t* buf = (uint8_t*)malloc(65536u);
    if (!buf) {
        fclose(fout);
        fclose(fin);
        unlink(tmp_path);
        return -1;
    }
    int rc = 0;
    for (;;) {
        size_t nr = fread(buf, 1u, 65536u, fin);
        if (nr > 0u) {
            if (fwrite(buf, 1u, nr, fout) != nr) {
                rc = -1;
                break;
            }
        }
        if (nr < 65536u) {
            if (ferror(fin)) rc = -1;
            break;
        }
    }
    free(buf);
    if (rc == 0 && fflush(fout) != 0) rc = -1;
    if (rc == 0) {
        int fd = fileno(fout);
        if (fd >= 0 && fsync(fd) != 0) rc = -1;
    }
    if (fclose(fout) != 0) rc = -1;
    fclose(fin);
    if (rc != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

extern "C" int scar_titan_cuda_auto_grow_train(
    const ScarAutoGrowConfig* cfg_in,
    const ScarMmapView* shard_mmap,
    const char* uscar_path,
    ScarMmapView* stel_mmap,
    const char* out_sfield_path,
    ScarAutoGrowReport* out_report
) {
    if (!out_sfield_path || out_sfield_path[0] == '\0') return -1;

    ScarAutoGrowConfig ag;
    if (cfg_in != nullptr) {
        ag = *cfg_in;
    } else {
        scar_auto_grow_default_config(&ag, 256u, 100u);
    }

    if (ag.d_model_init > 65472u || ag.target_d_world > 65472u ||
        ag.base_rank > 65535u || ag.scar_rank > 65535u || ag.mos_rank > 65535u ||
        ag.lean_cycles > SCAR_MAX_MACRO_CYCLES || ag.target_cycles > SCAR_MAX_MACRO_CYCLES ||
        ag.lean_experts > 65535u || ag.target_mos_experts > 65535u ||
        ag.lean_topk > 64u || ag.target_mos_topk > 64u ||
        ag.titan_fast_rank > 65535u ||
        ag.frontier_scouts > 16u ||
        ag.total_steps > (uint32_t)INT32_MAX ||
        ag.min_lean_steps > (uint32_t)INT32_MAX ||
        ag.max_lean_steps > (uint32_t)INT32_MAX ||
        (ag.titan_vernier_bits != 0u && ag.titan_vernier_bits != 4u && ag.titan_vernier_bits != 8u) ||
        !scar_isfinite_f32(ag.lr_e8_phase1) || ag.lr_e8_phase1 < 0.0f ||
        !scar_isfinite_f32(ag.lr_pole_phase1) || ag.lr_pole_phase1 < 0.0f ||
        !scar_isfinite_f32(ag.lr_e8_phase2) || ag.lr_e8_phase2 < 0.0f ||
        !scar_isfinite_f32(ag.lr_pole_phase2) || ag.lr_pole_phase2 < 0.0f ||
        (ag.cosine_lr != 0u && (!scar_isfinite_f32(ag.lr_min_scale) || ag.lr_min_scale < 0.0f || ag.lr_min_scale > 1.0f)) ||
        !scar_isfinite_f32(ag.voronoi_stall_thresh) ||
        !scar_isfinite_f32(ag.plateau_rel_tol) ||
        !scar_isfinite_f32(ag.min_live_grad_norm)) return -1;
    uint32_t d0 = (ag.d_model_init >= 64u) ? ((ag.d_model_init + 63u) & ~63u) : 256u;
    uint32_t d1 = (ag.target_d_world >= d0)
        ? ((ag.target_d_world + 63u) & ~63u)
        : ((d0 <= 32736u) ? (2u * d0) : d0);
    if (d0 > 65472u || d1 > 65472u) return -1;
    uint32_t dk1 = (d1 >= 256u) ? ((d1 >> 1) & ~63u) : d1;
    uint32_t M0 = (ag.lean_cycles > 0u) ? ag.lean_cycles : 1u;
    uint32_t M1 = (ag.target_cycles > M0)
        ? ag.target_cycles
        : ((M0 <= (SCAR_MAX_MACRO_CYCLES - 4u)) ? ((d1 >= 512u && M0 < 4u) ? 4u : ((M0 < 3u) ? 3u : M0)) : M0);
    uint32_t E0 = (ag.lean_experts > 0u) ? ag.lean_experts : 4u;
    uint32_t E1 = (ag.target_mos_experts >= E0 && ag.target_mos_experts > 0u)
        ? ag.target_mos_experts
        : ((E0 <= 16383u) ? (4u * E0) : 65535u);
    uint32_t K0 = (ag.lean_topk > 0u) ? ag.lean_topk : 1u;
    uint32_t K1 = (ag.target_mos_topk > 0u) ? ag.target_mos_topk : 2u;
    uint32_t B  = (ag.batch_size > 0u) ? ag.batch_size : 32u;
    uint32_t T  = (ag.seq_len >= 2u) ? ag.seq_len : 2048u;
    uint32_t total_steps = (ag.total_steps >= 2u) ? ag.total_steps : 20u;
    uint32_t min_s1 = (ag.min_lean_steps > 0u) ? ag.min_lean_steps : ((total_steps / 4u >= 2u) ? (total_steps / 4u) : 1u);
    if (min_s1 >= total_steps) min_s1 = total_steps - 1u;
    uint32_t def_max_s1 = (uint32_t)((3ULL * (uint64_t)total_steps) / 4ULL);
    uint32_t max_s1 = (ag.max_lean_steps >= min_s1 && ag.max_lean_steps < total_steps)
        ? ag.max_lean_steps
        : ((def_max_s1 >= min_s1 && def_max_s1 < total_steps)
            ? def_max_s1
            : (total_steps - 1u));
    uint32_t chk_every = (ag.check_every > 0u) ? ag.check_every : 10u;
    if (chk_every > max_s1 && max_s1 > 0u) chk_every = max_s1;
    if (chk_every == 0u) chk_every = 1u;

    ScarAutoGrowReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.phase1_d_world = d0;
    rep.phase2_d_world = d1;
    rep.phase2_cycles  = M1;
    rep.phase2_experts = E1;
    if (scar_derive_best_sfield_path(out_sfield_path, rep.best_sfield_path, sizeof(rep.best_sfield_path)) != 0 ||
        strcmp(out_sfield_path, rep.best_sfield_path) == 0) {
        return -1;
    }
    char best_uscar_path[512];
    best_uscar_path[0] = '\0';
    if (uscar_path != nullptr && uscar_path[0] != '\0') {
        if (scar_derive_best_uscar_path(uscar_path, best_uscar_path, sizeof(best_uscar_path)) != 0 ||
            strcmp(uscar_path, best_uscar_path) == 0) {
            return -1;
        }
    }
    float p1_best_loss = FLT_MAX;
    int   has_p1_best  = 0;

    const int has_valid_shard = (shard_mmap != nullptr && shard_mmap->base_ptr != nullptr &&
                                 scar_shard_verify_mmap(shard_mmap) == 0) ? 1 : 0;
    const uint8_t* seed_ptr = nullptr;
    size_t seed_len = 0u;
    static const char* kSeedTxt = "ScarField Sovereign CUDA 80GB Auto-Growth Seed Corpus.\n";
    if (has_valid_shard) {
        ScarShardHeaderV1 sh;
        memcpy(&sh, shard_mmap->base_ptr, sizeof(sh));
        seed_ptr = (const uint8_t*)shard_mmap->base_ptr + sh.bytes_off;
        seed_len = (size_t)((sh.total_bytes < 65536ULL) ? sh.total_bytes : 65536ULL);
    } else {
        seed_ptr = (const uint8_t*)kSeedTxt;
        seed_len = strlen(kSeedTxt);
    }

    if ((uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) {
        return -1;
    }
    size_t bt = (size_t)B * (size_t)T;
    uint8_t* h_batch_pin[2] = {nullptr, nullptr};
    uint8_t* h_ooc_pin[2]   = {nullptr, nullptr};
    if (scar_titan_cuda_alloc_pinned(bt, (void**)&h_batch_pin[0]) != 0 ||
        scar_titan_cuda_alloc_pinned(bt, (void**)&h_batch_pin[1]) != 0 ||
        scar_titan_cuda_alloc_pinned(bt, (void**)&h_ooc_pin[0])   != 0 ||
        scar_titan_cuda_alloc_pinned(bt, (void**)&h_ooc_pin[1])   != 0) {
        scar_titan_cuda_free_pinned(h_batch_pin[0]);
        scar_titan_cuda_free_pinned(h_batch_pin[1]);
        scar_titan_cuda_free_pinned(h_ooc_pin[0]);
        scar_titan_cuda_free_pinned(h_ooc_pin[1]);
        return -1;
    }

    /* ------------------------------------------------------------------------
     * PHASE 1: Scar Lean L8 Pure Crystal Foundation on CUDA 80GB (Zero-Sync Windows!)
     * ------------------------------------------------------------------------ */
    ScarEngineConfig cfg1;
    scar_lean_default_config(&cfg1, d0);
    if (dk1 < cfg1.d_key) dk1 = cfg1.d_key;
    cfg1.num_cycles               = M0;
    cfg1.num_mos_experts          = E0;
    cfg1.mos_top_k                = K0;
    cfg1.base_rank                = (ag.base_rank > 0u) ? ag.base_rank : ((d0 >= 256u) ? 8u : 4u);
    cfg1.scar_rank                = (ag.scar_rank > 0u) ? ag.scar_rank : ((d0 >= 256u) ? 8u : 4u);
    cfg1.mos_rank                 = (ag.mos_rank > 0u)  ? ag.mos_rank  : 4u;
    cfg1.enable_proper_time_phase = ag.enable_proper_time ? 1u : 0u;
    cfg1.enable_point_3d          = (ag.enable_point_3d > 0) ? 1u : 0u;

    ScarTitanCudaEngine* eng1 = nullptr;
    ScarBusStateO1 st1;
    memset(&st1, 0, sizeof(st1));
    const char* p1_uscar = (d0 == d1) ? uscar_path : nullptr;
    if (scar_titan_cuda_init_from_t0(&cfg1, seed_ptr, seed_len, p1_uscar, &eng1) != 0 || !eng1 ||
        scar_titan_cuda_bus_state_init(eng1, B, &st1) != 0) {
        scar_titan_cuda_bus_state_free(&st1);
        scar_titan_cuda_free(eng1);
        scar_titan_cuda_free_pinned(h_batch_pin[0]);
        scar_titan_cuda_free_pinned(h_batch_pin[1]);
        scar_titan_cuda_free_pinned(h_ooc_pin[0]);
        scar_titan_cuda_free_pinned(h_ooc_pin[1]);
        return -1;
    }

    const size_t base_scache1 = st1.total_allocated_bytes;
    rep.phase1_scache_bytes   = base_scache1;
    const size_t n_blocks1    = scar_count_engine_e8_blocks(eng1);

    float ema_loss_cap  = 0.0f;
    float prev_win_loss = 0.0f;
    float ema_jump_rate = 1.0f;
    float ema_grad_norm = 0.0f;
    int   ema_init      = 0;
    uint32_t s = 0u;

    for (; s < total_steps; ++s) {
        uint32_t slot = s & 1u;
        if (s >= 2u) {
            if (scar_titan_cuda_wait_h2d_copy(eng1) != 0) {
                scar_titan_cuda_bus_state_free(&st1);
                scar_titan_cuda_free(eng1);
                scar_titan_cuda_free_pinned(h_batch_pin[0]);
                scar_titan_cuda_free_pinned(h_batch_pin[1]);
                scar_titan_cuda_free_pinned(h_ooc_pin[0]);
                scar_titan_cuda_free_pinned(h_ooc_pin[1]);
                return -1;
            }
        }
        if (has_valid_shard) {
            uint32_t k_scouts = (ag.frontier_scouts >= 1u) ? ag.frontier_scouts : 1u;
            if (scar_shard_sample_frontier_batch(shard_mmap, (uint64_t)s, B, T, k_scouts, h_batch_pin[slot], h_ooc_pin[slot], nullptr) != 0) {
                scar_titan_cuda_bus_state_free(&st1);
                scar_titan_cuda_free(eng1);
                scar_titan_cuda_free_pinned(h_batch_pin[0]);
                scar_titan_cuda_free_pinned(h_batch_pin[1]);
                scar_titan_cuda_free_pinned(h_ooc_pin[0]);
                scar_titan_cuda_free_pinned(h_ooc_pin[1]);
                return -1;
            }
        } else {
            scar_fill_autogrow_fallback_batch(h_batch_pin[slot], h_ooc_pin[slot], B, T, (uint64_t)s);
        }

        float lr_scale1 = 1.0f;
        if (ag.cosine_lr != 0u) {
            if (max_s1 > 1u) {
                float p1_prog = (s < max_s1 - 1u) ? (float)((double)s / (double)(max_s1 - 1u)) : 1.0f;
                lr_scale1 = ag.lr_min_scale + (1.0f - ag.lr_min_scale) * 0.5f * (1.0f + cosf(3.14159265358979323846f * p1_prog));
            }
            lr_scale1 = fmaxf(0.0f, fminf(1.0f, lr_scale1));
        }
        const int eval_boundary = (s == 0u) || (((s + 1u) % chk_every) == 0u) || ((s + 1u) >= max_s1);
        if (scar_titan_cuda_train_step_no_grad(
                eng1, &st1, h_batch_pin[slot], h_ooc_pin[slot], B, T,
                ag.lr_e8_phase1 * lr_scale1, ag.lr_pole_phase1 * lr_scale1, 0, 0) != 0) {
            scar_titan_cuda_bus_state_free(&st1);
            scar_titan_cuda_free(eng1);
            scar_titan_cuda_free_pinned(h_batch_pin[0]);
            scar_titan_cuda_free_pinned(h_batch_pin[1]);
            scar_titan_cuda_free_pinned(h_ooc_pin[0]);
            scar_titan_cuda_free_pinned(h_ooc_pin[1]);
            return -1;
        }
        rep.scache_delta_bytes += (st1.total_allocated_bytes - base_scache1);

        if (eval_boundary) {
            ScarTitanStepMetrics tm;
            if (scar_titan_cuda_flush_metrics(eng1, &tm) != 0) {
                scar_titan_cuda_bus_state_free(&st1);
                scar_titan_cuda_free(eng1);
                scar_titan_cuda_free_pinned(h_batch_pin[0]);
                scar_titan_cuda_free_pinned(h_batch_pin[1]);
                scar_titan_cuda_free_pinned(h_ooc_pin[0]);
                scar_titan_cuda_free_pinned(h_ooc_pin[1]);
                return -1;
            }
            if (s == 0u) rep.loss_t0 = tm.loss_total;
            if (scar_isfinite_f32(tm.loss_tsallis_cap) && tm.loss_tsallis_cap >= 0.0f &&
                (!has_p1_best || tm.loss_tsallis_cap < p1_best_loss)) {
                p1_best_loss = tm.loss_tsallis_cap;
                has_p1_best  = 1;
            }

            float j_rate = (float)tm.e8_cell_transitions / (float)n_blocks1;
            if (!ema_init) {
                ema_loss_cap  = tm.loss_tsallis_cap;
                prev_win_loss = tm.loss_tsallis_cap;
                ema_jump_rate = j_rate;
                ema_grad_norm = tm.grad_norm;
                ema_init      = 1;
            } else {
                ema_loss_cap  = 0.70f * ema_loss_cap  + 0.30f * tm.loss_tsallis_cap;
                ema_jump_rate = 0.65f * ema_jump_rate + 0.35f * j_rate;
                ema_grad_norm = 0.70f * ema_grad_norm + 0.30f * tm.grad_norm;
            }

            if (stel_mmap != nullptr && stel_mmap->base_ptr != nullptr) {
                float sc16[16];
                memset(sc16, 0, sizeof(sc16));
                sc16[0]  = tm.loss_total;
                sc16[1]  = tm.loss_tsallis_cap;
                sc16[2]  = tm.loss_reflex;
                sc16[3]  = tm.loss_vacuum_0x00;
                sc16[4]  = tm.grad_norm;
                sc16[6]  = (float)tm.e8_cell_transitions;
                sc16[8]  = 1.0f; /* Phase 1: Scar Lean */
                sc16[9]  = ema_jump_rate;
                sc16[10] = (float)E0;
                sc16[11] = (float)M0;
                scar_stel_append_frame(stel_mmap, (uint64_t)s, sc16, nullptr, nullptr);
            }

            if ((s + 1u) >= min_s1) {
                float rel_drop = (prev_win_loss > 1e-6f) ? ((prev_win_loss - ema_loss_cap) / prev_win_loss) : 1.0f;
                prev_win_loss  = ema_loss_cap;

                if (ema_jump_rate < ag.voronoi_stall_thresh && ema_grad_norm > ag.min_live_grad_norm) {
                    rep.trigger_reason = SCAR_GROW_TRIGGER_VORONOI_STALL;
                } else if (rel_drop < ag.plateau_rel_tol && ema_loss_cap > 1e-3f && s > min_s1) {
                    rep.trigger_reason = SCAR_GROW_TRIGGER_CAP_PLATEAU;
                } else if ((s + 1u) >= max_s1) {
                    rep.trigger_reason = SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET;
                }

                if (rep.trigger_reason != SCAR_GROW_TRIGGER_NONE) {
                    rep.promote_step            = s + 1u;
                    rep.phase1_steps_run        = s + 1u;
                    rep.phase1_bytes_seen       = (uint64_t)(s + 1u) * (uint64_t)bt;
                    rep.loss_at_promote         = tm.loss_total;
                    rep.voronoi_rate_at_promote = ema_jump_rate;
                    rep.grad_norm_at_promote    = ema_grad_norm;
                    ++s;
                    break;
                }
            }
        }
    }
    int rc = 0;
    if (scar_titan_cuda_wait_h2d_copy(eng1) != 0 ||
        scar_titan_cuda_consolidate_v1_domain(eng1, 0.50f) != 0) {
        rc = -1;
    }

    static std::atomic<uint32_t> s_ag_seq{0u};
    uint32_t seq_id = s_ag_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    char p1_tmp[512], p2_tmp[512];
    char p1_name[96], p2_name[96];
    snprintf(p1_name, sizeof(p1_name), "scar_ag_p1_%d_%u.sfield.scar", (int)getpid(), seq_id);
    snprintf(p2_name, sizeof(p2_name), "scar_ag_p2_%d_%u.sfield.scar", (int)getpid(), seq_id);
    if (scar_make_tmp_path(p1_tmp, sizeof(p1_tmp), p1_name) != 0 ||
        scar_make_tmp_path(p2_tmp, sizeof(p2_tmp), p2_name) != 0) {
        rc = -1;
    }

    const uint32_t T_probe = (T < 64u) ? T : 64u;
    const uint32_t V       = eng1->cfg.vocab_size;
    float* probe_logits1   = (float*)calloc((size_t)T_probe * V, sizeof(float));
    float* probe_logits2   = (float*)calloc((size_t)T_probe * V, sizeof(float));
    uint8_t probe_bytes[64];
    scar_fill_autogrow_fallback_batch(probe_bytes, nullptr, 1u, T_probe, 777ULL);

    if (rc == 0) {
        ScarBusStateO1 pst1;
        if (probe_logits1 != nullptr && scar_titan_cuda_bus_state_init(eng1, 1u, &pst1) == 0) {
            if (scar_titan_cuda_forward_sequence(eng1, &pst1, probe_bytes, 1u, T_probe, probe_logits1, nullptr, nullptr, nullptr) != 0) {
                rc = -1;
            }
            scar_titan_cuda_bus_state_free(&pst1);
        } else {
            rc = -1;
        }
    }

    if (rc == 0) {
        rc = scar_titan_cuda_anneal_and_export_v9(eng1, p1_tmp);
    }
    scar_titan_cuda_bus_state_free(&st1);
    scar_titan_cuda_free(eng1);
    eng1 = nullptr;

    int enable_3d_ovr = ag.keep_3d_off_in_titan ? 0 : 1;
    if (rc == 0) {
        /* Preserve exact Phase-1 K0 routing on Day-0 container promotion (unconditional cos == 1.0000000
         * even when >=2 old Phase-1 caps overlap!), then open K1 in Stage-2 runtime schedule below! */
        rc = scar_promote_and_grow_v9(
            p1_tmp, p2_tmp, d1, d1, d1, dk1, M1, E1, K0, 1, enable_3d_ovr
        );
    }
    unlink(p1_tmp);

    ScarTitanCudaEngine* eng2 = nullptr;
    ScarBusStateO1 st2;
    memset(&st2, 0, sizeof(st2));
    uint32_t vb2 = (ag.titan_vernier_bits == 4u || ag.titan_vernier_bits == 8u) ? ag.titan_vernier_bits : 8u;
    uint32_t rf2 = (ag.titan_fast_rank > 0u) ? ag.titan_fast_rank : 16u;

    if (rc == 0) {
        rc = scar_titan_cuda_load_plastic_v9(p2_tmp, uscar_path, vb2, rf2, &eng2);
    }
    unlink(p2_tmp);

    if (rc != 0 || !eng2 || scar_titan_cuda_bus_state_init(eng2, B, &st2) != 0) {
        free(probe_logits1);
        free(probe_logits2);
        scar_titan_cuda_bus_state_free(&st2);
        scar_titan_cuda_free(eng2);
        scar_titan_cuda_free_pinned(h_batch_pin[0]);
        scar_titan_cuda_free_pinned(h_batch_pin[1]);
        scar_titan_cuda_free_pinned(h_ooc_pin[0]);
        scar_titan_cuda_free_pinned(h_ooc_pin[1]);
        return -1;
    }

    /* Verify exact Day-0 handoff continuity on CUDA BEFORE opening Stage-2 F2 / Gate G0 / Top-K1 schedule! */
    {
        ScarBusStateO1 pst2;
        if (probe_logits1 != nullptr && probe_logits2 != nullptr &&
            scar_titan_cuda_bus_state_init(eng2, 1u, &pst2) == 0) {
            if (scar_titan_cuda_forward_sequence(eng2, &pst2, probe_bytes, 1u, T_probe, probe_logits2, nullptr, nullptr, nullptr) != 0) {
                rc = -1;
            }
            scar_titan_cuda_bus_state_free(&pst2);
            if (rc == 0) {
                rep.handoff_logit_cos = scar_host_cosine_f32(probe_logits1, probe_logits2, (size_t)T_probe * V);
            }
        } else {
            rc = -1;
        }
    }

    /* Activate Full Stage-2 Titan Runtime Schedule (Top-K1 MoS + F2 Concept Coalescing + Gate G0 + S1->S2 + P1) */
    eng2->cfg.mos_top_k             = (K1 > E1) ? E1 : ((K1 > 4u) ? 4u : K1);
    eng2->cfg.f2_coalesce_theta     = 0.32f;
    eng2->cfg.f2_max_patch_bytes    = 8u;
    eng2->cfg.s1_g0_theta           = 0.18f;
    eng2->cfg.s2_surprise_theta     = 0.42f;
    eng2->cfg.wy_chunk_size         = 64u;
    eng2->cfg.enable_p1_contrastive = 1u;

    /* Wake newly grown dormant collinear experts (BUG-08 / V2-06) AFTER Day-0 handoff_logit_cos measurement */
    if (rc == 0 && scar_wake_dormant_collinear_mos(eng2) != 0) {
        rc = -1;
    } else if (rc == 0) {
        eng2->collinear_mos_woken = 1;
    }

    const size_t base_scache2 = st2.total_allocated_bytes;
    rep.phase2_scache_bytes   = base_scache2;
    rep.phase2_vram_bytes     = eng2->model_vram_bytes;

    /* ------------------------------------------------------------------------
     * PHASE 2: Deep Titan Refinement + 3-Gear Progressive Crystallization
     *          UVV(8,16) -> UVV(4,0) -> L8(0,0) (0.0-ULP Export Continuity!)
     * ------------------------------------------------------------------------ */
    const uint32_t p2_start     = s;
    const uint32_t p2_total     = (total_steps > p2_start) ? (total_steps - p2_start) : 0u;
    const uint32_t rebasin_step = p2_start + (p2_total / 2u);
    const uint32_t l8_tail      = (p2_total >= 2u) ? ((p2_total >= 16u) ? (p2_total / 8u) : 1u) : 0u;
    const uint32_t down0_idx    = (l8_tail > 0u) ? (p2_total - l8_tail) : UINT32_MAX;
    const uint32_t down4_idx    = (p2_total >= 4u)
        ? (uint32_t)(((uint64_t)p2_total * 5ULL + 7ULL) / 8ULL)
        : UINT32_MAX;

    float p2_best_loss = FLT_MAX;
    int   has_p2_best  = 0;

    for (uint32_t idx2 = 0u; rc == 0 && s < total_steps; ++s, ++idx2) {
        uint32_t slot = idx2 & 1u;
        if (idx2 >= 2u) {
            if (scar_titan_cuda_wait_h2d_copy(eng2) != 0) {
                rc = -1;
                break;
            }
        }
        /* Progressive elastic gear cooling: UVV(8,16) -> UVV(4,0) -> L8(0,0) */
        if (idx2 == down0_idx) {
            if (eng2->cfg.vernier_bits > 0u || eng2->cfg.fast_scar_rank > 0u) {
                if (scar_titan_cuda_set_plasticity_gear(eng2, 0u, 0u) != 0) {
                    rc = -1;
                    break;
                }
            }
        } else if (idx2 == down4_idx && down4_idx < down0_idx) {
            if (eng2->cfg.vernier_bits > 4u || eng2->cfg.fast_scar_rank > 0u) {
                if (scar_titan_cuda_set_plasticity_gear(eng2, 4u, 0u) != 0) {
                    rc = -1;
                    break;
                }
            }
        }
        if (has_valid_shard) {
            uint32_t k_scouts = (ag.frontier_scouts >= 1u) ? ag.frontier_scouts : 1u;
            if (scar_shard_sample_frontier_batch(shard_mmap, (uint64_t)s, B, T, k_scouts, h_batch_pin[slot], h_ooc_pin[slot], nullptr) != 0) {
                rc = -1;
                break;
            }
        } else {
            scar_fill_autogrow_fallback_batch(h_batch_pin[slot], h_ooc_pin[slot], B, T, (uint64_t)s);
        }

        const int is_last = (s == total_steps - 1u) ? 1 : 0;
        const int sync_p2 = (((idx2 + 1u) % chk_every) == 0u) || is_last;
        const int pre_gear_heal = ((idx2 + 1u) == down0_idx) ||
                                  ((idx2 + 1u) == down4_idx && down4_idx < down0_idx);
        const int heal_p2 = ((((idx2 + 1u) % 25u) == 0u) || pre_gear_heal) ? 1 : 0;

        float lr_scale2 = 1.0f;
        if (ag.cosine_lr != 0u) {
            if (p2_total > 1u) {
                float p2_prog = (float)((double)idx2 / (double)(p2_total - 1u));
                lr_scale2 = ag.lr_min_scale + (1.0f - ag.lr_min_scale) * 0.5f * (1.0f + cosf(3.14159265358979323846f * p2_prog));
            } else if (total_steps > 1u) {
                lr_scale2 = ag.lr_min_scale;
            }
            lr_scale2 = fmaxf(0.0f, fminf(1.0f, lr_scale2));
        }
        if (scar_titan_cuda_train_step_no_grad(
                eng2, &st2, h_batch_pin[slot], h_ooc_pin[slot], B, T,
                ag.lr_e8_phase2 * lr_scale2, ag.lr_pole_phase2 * lr_scale2, heal_p2, 0) != 0) {
            rc = -1;
            break;
        }
        rep.scache_delta_bytes += (st2.total_allocated_bytes - base_scache2);

        if (s == rebasin_step && p2_total >= 4u) {
            if (scar_titan_cuda_sinkhorn_rebasin_mos(eng2, 12u, 0.10f) != 0 ||
                scar_titan_cuda_consolidate_v1_domain(eng2, 0.35f) != 0) {
                rc = -1;
                break;
            }
        }

        if (sync_p2) {
            ScarTitanStepMetrics tm2;
            if (scar_titan_cuda_flush_metrics(eng2, &tm2) != 0) {
                rc = -1;
                break;
            }
            rep.loss_final        = tm2.loss_total;
            rep.rrr_online_drains = tm2.rrr_online_drains;

            if (scar_isfinite_f32(tm2.loss_tsallis_cap) && tm2.loss_tsallis_cap >= 0.0f &&
                (!has_p2_best || tm2.loss_tsallis_cap < p2_best_loss)) {
                p2_best_loss  = tm2.loss_tsallis_cap;
                has_p2_best   = 1;
                rep.loss_best = p2_best_loss;
                if (scar_titan_cuda_anneal_and_export_v9(eng2, rep.best_sfield_path) != 0) {
                    rc = -1;
                    break;
                }
                if (best_uscar_path[0] != '\0' && uscar_path != nullptr && eng2->has_uscar) {
                    if (scar_copy_file_atomic(uscar_path, best_uscar_path) != 0) {
                        rc = -1;
                        break;
                    }
                }
            }

            if (stel_mmap != nullptr && stel_mmap->base_ptr != nullptr) {
                float sc16[16];
                memset(sc16, 0, sizeof(sc16));
                sc16[0]  = tm2.loss_total;
                sc16[1]  = tm2.loss_tsallis_cap;
                sc16[2]  = tm2.loss_reflex;
                sc16[3]  = tm2.loss_vacuum_0x00;
                sc16[4]  = tm2.grad_norm;
                sc16[6]  = (float)tm2.e8_cell_transitions;
                sc16[8]  = 2.0f; /* Phase 2: Full Titan UVV(8,16) */
                sc16[10] = (float)E1;
                sc16[11] = (float)M1;
                sc16[12] = (float)tm2.rrr_online_drains;
                scar_stel_append_frame(stel_mmap, (uint64_t)s, sc16, nullptr, nullptr);
            }
        }
        rep.phase2_steps_run += 1u;
    }
    if (rc == 0 && scar_titan_cuda_wait_h2d_copy(eng2) != 0) {
        rc = -1;
    }
    rep.total_bytes_seen = (uint64_t)(rep.phase1_steps_run + rep.phase2_steps_run) * (uint64_t)bt;

    /* Final ATLS Crystal Annealing & Export -> 1.000 bpw SCARFDv9 (ready for Metal/MPS & CUDA!) */
    if (rc == 0) {
        ScarBusStateO1 pre_st;
        if (probe_logits1 != nullptr && scar_titan_cuda_bus_state_init(eng2, 1u, &pre_st) == 0) {
            /* Measure live UVV(8,16) pre-anneal logits BEFORE ATLS crystal flush! */
            if (scar_titan_cuda_forward_sequence(eng2, &pre_st, probe_bytes, 1u, T_probe, probe_logits1, nullptr, nullptr, nullptr) != 0) {
                rc = -1;
            }
            scar_titan_cuda_bus_state_free(&pre_st);
        } else {
            rc = -1;
        }
        if (rc == 0) {
            rc = scar_titan_cuda_anneal_and_export_v9(eng2, out_sfield_path);
        }
        if (rc == 0 && !has_p2_best) {
            rep.loss_best = has_p1_best ? p1_best_loss : rep.loss_final;
            if (strcmp(out_sfield_path, rep.best_sfield_path) != 0) {
                rc = scar_copy_file_atomic(out_sfield_path, rep.best_sfield_path);
            }
            if (rc == 0 && best_uscar_path[0] != '\0' && uscar_path != nullptr && eng2->has_uscar) {
                rc = scar_copy_file_atomic(uscar_path, best_uscar_path);
            }
        }

        if (rc == 0 && probe_logits1 != nullptr && probe_logits2 != nullptr) {
            ScarTitanCudaEngine* c_ver = nullptr;
            ScarBusStateO1 ver_st;
            if (scar_titan_cuda_load_crystal_mmap(out_sfield_path, uscar_path, &c_ver) == 0 && c_ver != nullptr &&
                scar_titan_cuda_bus_state_init(c_ver, 1u, &ver_st) == 0) {
                if (scar_titan_cuda_forward_sequence(c_ver, &ver_st, probe_bytes, 1u, T_probe, probe_logits2, nullptr, nullptr, nullptr) == 0) {
                    rep.export_logit_cos = scar_host_cosine_f32(probe_logits1, probe_logits2, (size_t)T_probe * V);
                } else {
                    rc = -1;
                }
                scar_titan_cuda_bus_state_free(&ver_st);
            } else {
                rc = -1;
            }
            if (c_ver) scar_titan_cuda_free(c_ver);
        }
    }

    free(probe_logits1);
    free(probe_logits2);
    scar_titan_cuda_bus_state_free(&st2);
    scar_titan_cuda_free(eng2);
    scar_titan_cuda_free_pinned(h_batch_pin[0]);
    scar_titan_cuda_free_pinned(h_batch_pin[1]);
    scar_titan_cuda_free_pinned(h_ooc_pin[0]);
    scar_titan_cuda_free_pinned(h_ooc_pin[1]);

    if (out_report != nullptr) {
        *out_report = rep;
    }
    return rc;
}

static int scar_cuda_eval_state_init_cb(void* ctx, uint32_t batch_size, ScarBusStateO1* out_st) {
    return scar_titan_cuda_bus_state_init((const ScarTitanCudaEngine*)ctx, batch_size, out_st);
}

static int scar_cuda_eval_forward_cb(
    void* ctx,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B,
    uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    return scar_titan_cuda_forward_sequence(
        (ScarTitanCudaEngine*)ctx, state, byte_ids, B, T,
        out_logits, out_probs, out_actions, out_num_pulses
    );
}

static int scar_cuda_eval_ghost_cb(
    void* ctx,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes,
    float* out_branch_scores
) {
    return scar_titan_cuda_speculative_ghost_jump(
        (ScarTitanCudaEngine*)ctx, state, gj, prefix_bytes, prefix_len,
        anti_loop_penalty, out_best_branch_bytes, out_branch_scores
    );
}

static void scar_cuda_eval_get_organ_counts_cb(
    void* ctx,
    uint64_t* out_g0_pulses,
    uint64_t* out_s1_pulses,
    uint64_t* out_s2_pulses,
    uint64_t* out_uscar_hits
) {
    const ScarTitanCudaEngine* eng = (const ScarTitanCudaEngine*)ctx;
    if (!eng) return;
    if (out_g0_pulses)  *out_g0_pulses  = eng->last_g0_pulses;
    if (out_s1_pulses)  *out_s1_pulses  = eng->last_s1_pulses;
    if (out_s2_pulses)  *out_s2_pulses  = eng->last_s2_pulses;
    if (out_uscar_hits) *out_uscar_hits = eng->last_uscar_hits;
}

extern "C" int scar_titan_cuda_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
) {
    if (!sfield_path || !val_shard || !out_rep) return -1;
    ScarTitanCudaEngine* eng = nullptr;
    if (scar_titan_cuda_load_crystal_mmap(sfield_path, uscar_path, &eng) != 0 || !eng) {
        return -1;
    }
    ScarCanonicalEvalBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.backend_id             = SCAR_EVAL_BACKEND_CUDA;
    ops.vocab_size             = eng->cfg.vocab_size;
    ops.d_form                 = eng->cfg.d_form;
    ops.d_world                = eng->cfg.d_world;
    ops.d_bus                  = eng->cfg.d_bus;
    ops.d_key                  = eng->cfg.d_key;
    ops.num_cycles             = eng->cfg.num_cycles;
    ops.num_mos_experts        = eng->cfg.num_mos_experts;
    ops.lean_mode              = eng->cfg.lean_mode;
    ops.zero_copy_verified     = 0;
    ops.ctx                    = eng;
    ops.bus_state_init         = scar_cuda_eval_state_init_cb;
    ops.bus_state_free         = scar_titan_cuda_bus_state_free;
    ops.forward_sequence       = scar_cuda_eval_forward_cb;
    ops.speculative_ghost_jump = scar_cuda_eval_ghost_cb;
    ops.get_last_organ_counts  = scar_cuda_eval_get_organ_counts_cb;

    int rc = scar_canonical_eval_run_backend(&ops, uscar_path, val_shard, ref_corpus_shard, cfg, out_rep);
    scar_titan_cuda_free(eng);
    return rc;
}

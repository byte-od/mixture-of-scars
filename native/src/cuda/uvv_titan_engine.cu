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
    float*   d_cum_cov_blocks;  /* [cols/64, 64, 64] V1 nullspace covariance (allocated on consolidate_v1) */
    uint32_t rows;
    uint32_t cols;
    uint16_t layer_id;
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
    float*   d_cum_cov_blocks;  /* [I/64, 64, 64] V1 nullspace (allocated on consolidate_v1) */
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
    int      fast_scar_dirty;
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
    float*                d_head_scalars;   /* [16] */
    float*                d_grad_hscalars;  /* [16] */
    float*                d_point3d_poles;  /* [16 * (d_world + 3)] */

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
    uint32_t*             d_seq_total_pulses; /* 4-byte device pulse accumulator */
    uint32_t*             h_fwd_pulse_pin;    /* 4-byte pinned host pulse readout */
    uint8_t*              h_fwd_in_pin;       /* Reusable pinned host input staging */
    size_t                fwd_in_pin_cap;
    uint8_t*              h_fwd_out_pin;      /* Reusable pinned host output staging */
    size_t                fwd_out_pin_cap;
    cudaEvent_t           fwd_in_done_event;  /* Protects h_fwd_in_pin reuse without blocking compute stream */
    int                   has_fwd_in_event;
    int                   fwd_in_pending;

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

/* Softly calibrate GoldenSlice U_lang [8, dw] against superficial byte-vs-world contrast + 2-pass MGS orthonormalization */
__global__ void scar_calibrate_golden_slice_kernel(
    float* __restrict__ d_golden_u_lang,    /* [8, dw] */
    const float* __restrict__ d_byte_world, /* [V, dw] */
    const float* __restrict__ d_out_world,  /* [V, dw] */
    uint32_t V,
    uint32_t dw,
    float beta_cal
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double sd_red[4];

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

        /* 2-pass Modified Gram-Schmidt against rows 0 .. l-1 */
        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < l; ++prev) {
                const float* up = d_golden_u_lang + (size_t)prev * (size_t)dw;
                double dp = 0.0;
                for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dp += (double)ul[d] * (double)up[d];
                dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
                double proj = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
                for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                    ul[d] = scar_dev_clamp_f64_to_f32((double)ul[d] - proj * (double)up[d]);
                }
                __syncthreads();
            }
        }

        double n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) n2 += (double)ul[d] * (double)ul[d];
        n2 = scar_warp_reduce_sum_f64(n2); if (lane == 0) sd_red[warp] = n2; __syncthreads();
        double tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double inv_n = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) ul[d] = (float)((double)ul[d] * inv_n);
        __syncthreads();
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
    for (int k = 0; k < 8; ++k) {
        float* uj = u_jam + (size_t)k * (size_t)dk;
        if (d_qkv_cov != nullptr && n_cov_blk > 0u) {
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
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < k; ++p) {
                const float* up = u_jam + (size_t)p * (size_t)dk;
                double dp = 0.0;
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) dp += (double)uj[d] * (double)up[d];
                dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
                double proj = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                    uj[d] = scar_dev_clamp_f64_to_f32((double)uj[d] - proj * (double)up[d]);
                }
                __syncthreads();
            }
        }
        double n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) n2 += (double)uj[d] * (double)uj[d];
        n2 = scar_warp_reduce_sum_f64(n2); if (lane == 0) sd_red[warp] = n2; __syncthreads();
        double tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        double inv_n = (tot > 1e-300) ? (1.0 / sqrt(tot)) : 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            uj[d] = (float)((double)uj[d] * inv_n);
            /* Blend u_tilde softly toward uj while preserving oblique component */
            double ut_upd = (1.0 - 0.5 * (double)beta_cal) * (double)scar_dev_sanitize(u_tilde[(size_t)k * dk + d])
                          + (0.5 * (double)beta_cal) * (double)uj[d];
            u_tilde[(size_t)k * dk + d] = scar_dev_clamp_f64_to_f32(ut_upd);
        }
        __syncthreads();
    }

    /* 2. Biorthogonalize U_tilde_J := (U_tilde_raw @ U_J^T)^{-1} @ U_tilde_raw so U_tilde_J @ U_J^T == I_8! */
    for (int i = 0; i < 8; ++i) {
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

/* SphericalCapSimplexHead Forward Logits + Epistemic Top-8 Cap Gain (V4-03) + World-Gated 0x00 Support Check */
__global__ void scar_simplex_head_logits_fwd_kernel(
    const float* __restrict__ d_pulse_hf,       /* [max_P, df] */
    const float* __restrict__ d_hf_raw,         /* [B * T, df] */
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const float* __restrict__ d_pulse_bus,      /* [max_P, db] */
    const int32_t* __restrict__ d_byte_to_pulse,/* [B * T] */
    const float* __restrict__ d_out_form,       /* [V, df] */
    const float* __restrict__ d_out_world,      /* [V, dw] */
    const float* __restrict__ d_out_bus,        /* [V, db] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* __restrict__ d_hf_byte_out,          /* [B * T, df] */
    float* __restrict__ d_logits_out,           /* [B * T, V] */
    float* __restrict__ d_max_world_sup_out,    /* [B * T] */
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db,
    float* __restrict__ d_margin8_out = nullptr /* [B * T] optional top-8 cap margin cache for @no_grad bwd */
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT || V == 0u) return;

    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_tile[512];
    __shared__ double sd_red[8];
    __shared__ float s_fmax[8];
    __shared__ int   s_imax[8];
    __shared__ int   s_winner;
    __shared__ double sd_teff;

    int32_t p = d_byte_to_pulse[bt];
    const float* p_hf = d_pulse_hf + (size_t)p * df;
    const float* r_hf = d_hf_raw   + (size_t)bt * df;
    const float* p_hw = d_pulse_hw + (size_t)p * dw;
    const float* p_bs = d_pulse_bus + (size_t)p * db;
    float* hfb_dst = d_hf_byte_out + (size_t)bt * df;

    double hfb_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 256u) {
        double v = (double)scar_dev_sanitize(p_hf[d]) + 0.25 * (double)scar_dev_sanitize(r_hf[d]);
        hfb_n2 += v * v;
    }
    hfb_n2 = scar_warp_reduce_sum_f64(hfb_n2);
    if (lane == 0) sd_red[warp] = hfb_n2;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sd_red[w];
        sd_red[0] = tot;
    }
    __syncthreads();
    double inv_hfb = (sd_red[0] > 1e-300) ? (1.0 / sqrt(sd_red[0])) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 256u) {
        double v = (double)scar_dev_sanitize(p_hf[d]) + 0.25 * (double)scar_dev_sanitize(r_hf[d]);
        hfb_dst[d] = scar_dev_clamp_f64_to_f32(v * inv_hfb);
    }
    __syncthreads();

    float mix_w0 = scar_dev_sanitize(d_head_scalars[0]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[1]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[2]);
    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);

    float* l_row = d_logits_out + (size_t)bt * V;
    float local_sup = -2.0f;

    float my_top[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) my_top[j] = -FLT_MAX;
    int my_cnt = 0;

    /* Lockstep 512-tile SMEM dot products across arbitrary df/dw/db (BUG-04 zero static 2048 arrays!) */
    for (uint32_t v_base = 0u; v_base < V; v_base += 256u) {
        uint32_t v = v_base + (uint32_t)tid;
        const float* af_row = (v < V) ? (d_out_form  + (size_t)v * df) : nullptr;
        const float* aw_row = (v < V) ? (d_out_world + (size_t)v * dw) : nullptr;
        const float* ab_row = (v < V) ? (d_out_bus   + (size_t)v * db) : nullptr;
        double cf_d = 0.0, cw_d = 0.0, cb_d = 0.0;

        for (uint32_t d0 = 0u; d0 < df; d0 += 512u) {
            uint32_t cnt = (d0 + 512u <= df) ? 512u : (df - d0);
            for (uint32_t i = (uint32_t)tid; i < cnt; i += 256u) {
                s_tile[i] = scar_dev_sanitize(hfb_dst[d0 + i]);
            }
            __syncthreads();
            if (v < V) {
                const float* af = af_row + d0;
                for (uint32_t i = 0u; i < cnt; ++i) cf_d += (double)s_tile[i] * (double)scar_dev_sanitize(af[i]);
            }
            __syncthreads();
        }
        for (uint32_t d0 = 0u; d0 < dw; d0 += 512u) {
            uint32_t cnt = (d0 + 512u <= dw) ? 512u : (dw - d0);
            for (uint32_t i = (uint32_t)tid; i < cnt; i += 256u) {
                s_tile[i] = scar_dev_sanitize(p_hw[d0 + i]);
            }
            __syncthreads();
            if (v < V) {
                const float* aw = aw_row + d0;
                for (uint32_t i = 0u; i < cnt; ++i) cw_d += (double)s_tile[i] * (double)scar_dev_sanitize(aw[i]);
            }
            __syncthreads();
        }
        for (uint32_t d0 = 0u; d0 < db; d0 += 512u) {
            uint32_t cnt = (d0 + 512u <= db) ? 512u : (db - d0);
            for (uint32_t i = (uint32_t)tid; i < cnt; i += 256u) {
                s_tile[i] = scar_dev_sanitize(p_bs[d0 + i]);
            }
            __syncthreads();
            if (v < V) {
                const float* ab = ab_row + d0;
                for (uint32_t i = 0u; i < cnt; ++i) cb_d += (double)s_tile[i] * (double)scar_dev_sanitize(ab[i]);
            }
            __syncthreads();
        }

        if (v < V) {
            float cw = scar_dev_clamp_f64_to_f32(cw_d);
            float cb = scar_dev_clamp_f64_to_f32(cb_d);
            double mix_sum_d = (double)mix_w0 * cf_d + (double)mix_w1 * cw_d + (double)mix_w2 * cb_d;
            float comb_f = scar_dev_clamp_f64_to_f32(mix_sum_d);
            l_row[v] = comb_f;
            if (comb_f > my_top[7]) {
                int pos = 7;
                while (pos > 0 && comb_f > my_top[pos - 1]) {
                    my_top[pos] = my_top[pos - 1];
                    --pos;
                }
                my_top[pos] = comb_f;
            }
            if (my_cnt < 8) ++my_cnt;
            if (v > 0u) {
                float sup = scar_dev_clamp_f64_to_f32(0.70 * (double)cw + 0.30 * (double)cb);
                if (sup > local_sup) local_sup = sup;
            }
        }
    }

    local_sup = scar_warp_reduce_max(local_sup);
    if (lane == 0) s_fmax[warp] = local_sup;
    __syncthreads();
    if (tid == 0) {
        float gm = s_fmax[0];
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_fmax[w]);
        d_max_world_sup_out[bt] = gm;
    }
    __syncthreads();

    /* Exact top-min(8,V) spherical-cap epistemic margin m_8 -> T_eff = h_temp / (1 + adapt) */
    uint32_t k_cap = (V < 8u) ? V : 8u;
    int cur_ptr = 0;
    double top1_d = 0.0;
    double sum_topk = 0.0;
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
        l_row[v] = scar_dev_clamp_f64_to_f32(t_eff * (double)l_row[v]);
    }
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
    d_actions_out[bt] = (best_v == 0u)
        ? 0u
        : ((best_v <= 255u) ? (uint8_t)best_v : (uint8_t)(1u + ((best_v - 1u) % 255u)));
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

/* SphericalCapSimplexHead Analytical Pullback + d_head_scalars[0..4] (V4-03 cap_gain!) + P1 Pull-Push + OOC 0x00 Repulsion! */
__global__ void scar_simplex_head_and_p1_bwd_kernel(
    const float* __restrict__ d_grad_logits,    /* [B * T, V] */
    const int32_t* __restrict__ d_targets,      /* [B * T] */
    const float* __restrict__ d_hf_byte,        /* [B * T, df] */
    const float* __restrict__ d_pulse_hf,       /* [max_P, df] */
    const float* __restrict__ d_hf_raw,         /* [B * T, df] */
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const float* __restrict__ d_pulse_bus,      /* [max_P, db] */
    const int32_t* __restrict__ d_byte_to_pulse,/* [B * T] */
    const float* __restrict__ d_out_form,       /* [V, df] */
    const float* __restrict__ d_out_world,      /* [V, dw] */
    const float* __restrict__ d_out_bus,        /* [V, db] */
    const float* __restrict__ d_head_scalars,   /* [16] */
    float* __restrict__ d_grad_out_form,        /* [V, df] */
    float* __restrict__ d_grad_out_world,       /* [V, dw] */
    float* __restrict__ d_grad_out_bus,         /* [V, db] */
    float* __restrict__ d_grad_pulse_hf,        /* [max_P, df] */
    float* __restrict__ d_grad_hf_raw,          /* [B * T, df] accumulated (+=) */
    float* __restrict__ d_grad_pulse_hw,        /* [max_P, dw] */
    float* __restrict__ d_grad_pulse_bus,       /* [max_P, db] */
    float* __restrict__ d_grad_hscalars,        /* [16] or NULL */
    float* __restrict__ d_loss_p1_accum,        /* [1] */
    float vacuum_kappa,
    uint32_t BT,
    uint32_t V,
    uint32_t df,
    uint32_t dw,
    uint32_t db,
    int enable_p1 = 1,
    int use_smem = 1,
    const float* __restrict__ d_margin8 = nullptr
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT) return;
    int32_t tgt = d_targets[bt];
    if (tgt < 0 || (uint32_t)tgt >= V) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    extern __shared__ float s_ghfb[];
    __shared__ double sd_red[4];
    __shared__ float s_nc[128];
    __shared__ int   s_nv[128];
    __shared__ int   s_hard_neg;
    __shared__ float s_neg_cos;
    __shared__ float s_pos_cos;

    float inv_norm = 1.0f / (float)((BT > 1u) ? BT : 1u);
    float mix_w0 = scar_dev_sanitize(d_head_scalars[0]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[1]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[2]);
    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);
    float m8     = d_margin8 ? scar_dev_sanitize(d_margin8[bt]) : 0.0f;
    double inv_1pa = 1.0, dteff_dcg = 0.0;
    double t_eff_d = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, &inv_1pa, &dteff_dcg);

    int32_t p = d_byte_to_pulse[bt];
    const float* hfb = d_hf_byte  + (size_t)bt * df;
    const float* phw = d_pulse_hw + (size_t)p * dw;
    const float* pbs = d_pulse_bus + (size_t)p * db;
    const float* gl  = d_grad_logits + (size_t)bt * V;

    /* 1. Accumulate readout gradients wrt hfb, phw, pbs AND anchor poles (Pass 1: atomicAdd once + raw_n2/dot_gh) */
    const float* phf = d_pulse_hf + (size_t)p * df;
    const float* rhf = d_hf_raw   + (size_t)bt * df;
    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    double head_atomic_cap = 0.02 * (double)FLT_MAX / bt_denom;
    double raw_n2 = 0.0, dot_gh = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double acc_f_d = 0.0;
        double hfb_v = (double)scar_dev_sanitize(hfb[d]);
        for (uint32_t v = 0u; v < V; ++v) {
            double gl_v = (double)scar_dev_sanitize(gl[v]);
            if (gl_v != 0.0) {
                double gv = gl_v * (double)inv_norm * t_eff_d * (double)mix_w0;
                if (gv != 0.0) {
                    acc_f_d += gv * (double)scar_dev_sanitize(d_out_form[(size_t)v * df + d]);
                    atomicAdd(&d_grad_out_form[(size_t)v * df + d],
                              scar_dev_clamp_f64_to_f32(fmin(fmax(gv * hfb_v, -head_atomic_cap), head_atomic_cap)));
                }
            }
        }
        float acc_f = scar_dev_clamp_f64_to_f32(fmin(fmax(acc_f_d, -head_atomic_cap), head_atomic_cap));
        if (use_smem) s_ghfb[d] = acc_f;
        double comb = (double)scar_dev_sanitize(phf[d]) + 0.25 * (double)scar_dev_sanitize(rhf[d]);
        raw_n2 += comb * comb;
        dot_gh += (double)acc_f * hfb_v;
    }
    raw_n2 = scar_warp_reduce_sum_f64(raw_n2); if (lane == 0) sd_red[warp] = raw_n2; __syncthreads();
    double comb_n2 = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
    double inv_comb = (comb_n2 > 1e-300) ? (1.0 / sqrt(comb_n2)) : 0.0; __syncthreads();
    dot_gh = scar_warp_reduce_sum_f64(dot_gh); if (lane == 0) sd_red[warp] = dot_gh; __syncthreads();
    double f_dgh = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];

    /* Pass 2: Pullback hfb = unit_2e(pulse_hf[p] + 0.25 * hf_raw[bt]) without clobbering d_grad_hf_raw */
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        float gh_d = 0.0f;
        if (use_smem) {
            gh_d = s_ghfb[d];
        } else {
            double acc_f_d = 0.0;
            for (uint32_t v = 0u; v < V; ++v) {
                double gl_v = (double)scar_dev_sanitize(gl[v]);
                if (gl_v != 0.0) {
                    double gv = gl_v * (double)inv_norm * t_eff_d * (double)mix_w0;
                    acc_f_d += gv * (double)scar_dev_sanitize(d_out_form[(size_t)v * df + d]);
                }
            }
            gh_d = scar_dev_clamp_f64_to_f32(fmin(fmax(acc_f_d, -head_atomic_cap), head_atomic_cap));
        }
        double gc_d = fmin(fmax(((double)gh_d - f_dgh * (double)scar_dev_sanitize(hfb[d])) * inv_comb, -head_atomic_cap), head_atomic_cap);
        float g_comb = scar_dev_clamp_f64_to_f32(gc_d);
        atomicAdd(&d_grad_pulse_hf[(size_t)p * df + d], g_comb);
        atomicAdd(&d_grad_hf_raw[(size_t)bt * df + d], 0.25f * g_comb);
    }

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double acc_w_d = 0.0;
        double phw_v = (double)scar_dev_sanitize(phw[d]);
        for (uint32_t v = 0u; v < V; ++v) {
            double gl_v = (double)scar_dev_sanitize(gl[v]);
            if (gl_v != 0.0) {
                double gv = gl_v * (double)inv_norm * t_eff_d * (double)mix_w1;
                if (gv != 0.0) {
                    acc_w_d += gv * (double)scar_dev_sanitize(d_out_world[(size_t)v * dw + d]);
                    atomicAdd(&d_grad_out_world[(size_t)v * dw + d],
                              scar_dev_clamp_f64_to_f32(fmin(fmax(gv * phw_v, -head_atomic_cap), head_atomic_cap)));
                }
            }
        }
        atomicAdd(&d_grad_pulse_hw[(size_t)p * dw + d],
                  scar_dev_clamp_f64_to_f32(fmin(fmax(acc_w_d, -head_atomic_cap), head_atomic_cap)));
    }

    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        double acc_b_d = 0.0;
        double pbs_v = (double)scar_dev_sanitize(pbs[d]);
        for (uint32_t v = 0u; v < V; ++v) {
            double gl_v = (double)scar_dev_sanitize(gl[v]);
            if (gl_v != 0.0) {
                double gv = gl_v * (double)inv_norm * t_eff_d * (double)mix_w2;
                if (gv != 0.0) {
                    acc_b_d += gv * (double)scar_dev_sanitize(d_out_bus[(size_t)v * db + d]);
                    atomicAdd(&d_grad_out_bus[(size_t)v * db + d],
                              scar_dev_clamp_f64_to_f32(fmin(fmax(gv * pbs_v, -head_atomic_cap), head_atomic_cap)));
                }
            }
        }
        atomicAdd(&d_grad_pulse_bus[(size_t)p * db + d],
                  scar_dev_clamp_f64_to_f32(fmin(fmax(acc_b_d, -head_atomic_cap), head_atomic_cap)));
    }
    __syncthreads();

    /* 2. Accumulate d_grad_hscalars[0..4] AND P1 Contrastive Pull-Push (with OOC 0x00 Repulsion m-04!) */
    float best_neg_c = -FLT_MAX;
    int   best_neg_v = -1;
    float my_pos_c   = 0.0f;
    double g_mw0 = 0.0, g_mw1 = 0.0, g_mw2 = 0.0, g_htmp = 0.0, g_cg = 0.0;

    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        const float* af = d_out_form  + (size_t)v * df;
        const float* aw = d_out_world + (size_t)v * dw;
        const float* ab = d_out_bus   + (size_t)v * db;
        double cw_d = 0.0;
        for (uint32_t d = 0u; d < dw; ++d) cw_d += (double)scar_dev_sanitize(phw[d]) * (double)scar_dev_sanitize(aw[d]);
        float cw = scar_dev_clamp_f64_to_f32(cw_d);

        float gv0 = scar_dev_sanitize(gl[v]) * inv_norm;
        if (gv0 != 0.0f && d_grad_hscalars != nullptr) {
            double cf_d = 0.0, cb_d = 0.0;
            for (uint32_t d = 0u; d < df; ++d) cf_d += (double)scar_dev_sanitize(hfb[d]) * (double)scar_dev_sanitize(af[d]);
            for (uint32_t d = 0u; d < db; ++d) cb_d += (double)scar_dev_sanitize(pbs[d]) * (double)scar_dev_sanitize(ab[d]);
            double comb_d = (double)mix_w0 * cf_d + (double)mix_w1 * cw_d + (double)mix_w2 * cb_d;
            g_mw0  += (double)gv0 * t_eff_d * cf_d;
            g_mw1  += (double)gv0 * t_eff_d * cw_d;
            g_mw2  += (double)gv0 * t_eff_d * cb_d;
            g_htmp += (double)gv0 * inv_1pa * comb_d;
            g_cg   += (double)gv0 * dteff_dcg * comb_d;
        }

        if (enable_p1) {
            if (tgt == 0) {
                /* Out-of-cone 0x00 vacuum target (m-04): skip v==0 pull, find hardest v >= 1 to push below 0.8*kappa! */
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
    }

    if (d_grad_hscalars != nullptr) {
        g_mw0 = scar_warp_reduce_sum_f64(g_mw0); if (lane == 0) sd_red[warp] = g_mw0; __syncthreads();
        if (tid == 0) atomicAdd(&d_grad_hscalars[0], scar_dev_clamp_f64_to_f32(fmin(fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], -head_atomic_cap), head_atomic_cap))); __syncthreads();
        g_mw1 = scar_warp_reduce_sum_f64(g_mw1); if (lane == 0) sd_red[warp] = g_mw1; __syncthreads();
        if (tid == 0) atomicAdd(&d_grad_hscalars[1], scar_dev_clamp_f64_to_f32(fmin(fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], -head_atomic_cap), head_atomic_cap))); __syncthreads();
        g_mw2 = scar_warp_reduce_sum_f64(g_mw2); if (lane == 0) sd_red[warp] = g_mw2; __syncthreads();
        if (tid == 0) atomicAdd(&d_grad_hscalars[2], scar_dev_clamp_f64_to_f32(fmin(fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], -head_atomic_cap), head_atomic_cap))); __syncthreads();
        g_htmp = scar_warp_reduce_sum_f64(g_htmp); if (lane == 0) sd_red[warp] = g_htmp; __syncthreads();
        if (tid == 0) atomicAdd(&d_grad_hscalars[3], scar_dev_clamp_f64_to_f32(fmin(fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], -head_atomic_cap), head_atomic_cap))); __syncthreads();
        g_cg = scar_warp_reduce_sum_f64(g_cg); if (lane == 0) sd_red[warp] = g_cg; __syncthreads();
        if (tid == 0) atomicAdd(&d_grad_hscalars[4], scar_dev_clamp_f64_to_f32(fmin(fmax(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3], -head_atomic_cap), head_atomic_cap))); __syncthreads();
    }

    if (!enable_p1) return;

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

    double w_p1 = 0.12 * (double)inv_norm;
    double d_pos = (tgt > 0) ? (-w_p1 * fmax(0.0, 0.85 - (double)s_pos_cos)) : 0.0;
    int neg_v = s_hard_neg;
    int has_neg = (neg_v >= 0 && (uint32_t)neg_v < V) ? 1 : 0;
    double d_neg = has_neg ? (w_p1 * fmax(0.0, (double)s_neg_cos - (double)push_thresh)) : 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double g_hw = 0.0;
        double phw_v = (double)scar_dev_sanitize(phw[d]);
        if (has_neg) {
            double aw_neg = (double)scar_dev_sanitize(d_out_world[(size_t)neg_v * dw + d]);
            g_hw += d_neg * (aw_neg - (double)s_neg_cos * phw_v);
            atomicAdd(&d_grad_out_world[(size_t)neg_v * dw + d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(d_neg * (phw_v - (double)s_neg_cos * aw_neg), -head_atomic_cap), head_atomic_cap)));
        }
        if (tgt > 0) {
            double aw_pos = (double)scar_dev_sanitize(d_out_world[(size_t)tgt * dw + d]);
            g_hw += d_pos * (aw_pos - (double)s_pos_cos * phw_v);
            atomicAdd(&d_grad_out_world[(size_t)tgt * dw + d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(d_pos * (phw_v - (double)s_pos_cos * aw_pos), -head_atomic_cap), head_atomic_cap)));
        }
        if (has_neg || tgt > 0) {
            atomicAdd(&d_grad_pulse_hw[(size_t)p * dw + d],
                      scar_dev_clamp_f64_to_f32(fmin(fmax(g_hw, -head_atomic_cap), head_atomic_cap)));
        }
    }
}

static std::atomic<int> g_head_p1_bwd_max_optin[32];
static std::atomic<int> g_head_p1_bwd_cfg_smem[32];
static std::mutex g_head_p1_bwd_smem_mu;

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
    const float* d_margin8 = nullptr
) {
    if (BT == 0u || V == 0u) return 0;
    int dev = 0;
    SCAR_CUDA_CHECK(cudaGetDevice(&dev));
    int max_optin = 49152;
    if (dev >= 0 && dev < 32) {
        int cached = g_head_p1_bwd_max_optin[dev].load(std::memory_order_acquire);
        if (cached <= 0) {
            std::lock_guard<std::mutex> lock(g_head_p1_bwd_smem_mu);
            cached = g_head_p1_bwd_max_optin[dev].load(std::memory_order_acquire);
            if (cached <= 0) {
                int attr_val = 49152;
                if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || attr_val < 49152) {
                    attr_val = 49152;
                }
                g_head_p1_bwd_max_optin[dev].store(attr_val, std::memory_order_release);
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
    /* Reserve 2048 B headroom for static SMEM (sd_red/s_nc/s_nv) */
    size_t dyn_cap = (max_optin > 2048) ? (size_t)(max_optin - 2048) : 0ULL;
    size_t req_smem = (size_t)df * sizeof(float);
    size_t launch_smem = 0ULL;
    int use_smem = 0;
    if (req_smem <= dyn_cap && req_smem <= (size_t)INT32_MAX) {
        if (req_smem > 46080ULL) {
            int already = (dev >= 0 && dev < 32) ? g_head_p1_bwd_cfg_smem[dev].load(std::memory_order_acquire) : 0;
            if ((size_t)already < req_smem) {
                std::lock_guard<std::mutex> lock(g_head_p1_bwd_smem_mu);
                already = (dev >= 0 && dev < 32) ? g_head_p1_bwd_cfg_smem[dev].load(std::memory_order_acquire) : 0;
                if ((size_t)already < req_smem) {
                    SCAR_CUDA_CHECK(cudaFuncSetAttribute(
                        (const void*)scar_simplex_head_and_p1_bwd_kernel,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)req_smem
                    ));
                    if (dev >= 0 && dev < 32) {
                        g_head_p1_bwd_cfg_smem[dev].store((int)req_smem, std::memory_order_release);
                    }
                }
            }
        }
        launch_smem = req_smem;
        use_smem = 1;
    }
    scar_simplex_head_and_p1_bwd_kernel<<<BT, 128u, launch_smem, stream>>>(
        d_grad_logits, d_targets, d_hf_byte, d_pulse_hf, d_hf_raw, d_pulse_hw, d_pulse_bus, d_byte_to_pulse,
        d_out_form, d_out_world, d_out_bus, d_head_scalars,
        d_grad_out_form, d_grad_out_world, d_grad_out_bus,
        d_grad_pulse_hf, d_grad_hf_raw, d_grad_pulse_hw, d_grad_pulse_bus, d_grad_hscalars, d_loss_p1_accum,
        vacuum_kappa, BT, V, df, dw, db, enable_p1, use_smem, d_margin8
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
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
    const ScarTensorDescV9* descs,
    uint32_t nd,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    int plastic_mode,
    uint32_t vernier_bits,
    uint32_t fast_scar_rank
) {
    memset(op, 0, sizeof(*op));
    const ScarTensorDescV9* de = nullptr;
    for (uint32_t i = 0; i < nd; ++i) {
        if (descs[i].layer_id == lid_e8) { de = &descs[i]; break; }
    }
    if (!de || de->rows == 0u || de->cols == 0u || (de->cols & 63u) != 0u ||
        de->rows > (uint32_t)INT32_MAX || de->cols > (uint32_t)INT32_MAX ||
        de->rank > 65535u ||
        !scar_isfinite_f32(de->tau_base) || !scar_isfinite_f32(de->gamma_scar)) return -1;

    op->rows = de->rows;
    op->cols = de->cols;
    op->rank_scar = de->rank;
    op->lid_e8 = lid_e8;
    op->lid_ta = lid_ta;
    op->lid_tb = lid_tb;
    op->init_tau = de->tau_base;
    op->init_gamma = de->gamma_scar;

    size_t c_bytes = (size_t)op->rows * (size_t)(op->cols >> 3);
    if ((uint64_t)c_bytes > de->byte_len) return -1;
    SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_codes_u8, c_bytes));
    SCAR_CUDA_CHECK(cudaMemcpy(op->d_codes_u8, base + de->byte_offset, c_bytes, cudaMemcpyHostToDevice));
    op->vram_bytes += c_bytes;

    float h_tg[2] = {de->tau_base, de->gamma_scar};
    SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_tau_gamma, 2 * sizeof(float)));
    SCAR_CUDA_CHECK(cudaMemcpy(op->d_tau_gamma, h_tg, 2 * sizeof(float), cudaMemcpyHostToDevice));
    op->vram_bytes += 2 * sizeof(float);

    if (op->rank_scar > 0u) {
        if (lid_ta == 0u || lid_tb == 0u) return -1;
        const ScarTensorDescV9 *da = nullptr, *db = nullptr;
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == lid_ta) da = &descs[i];
            if (descs[i].layer_id == lid_tb) db = &descs[i];
        }
        if (!da || !db ||
            da->rows < op->rank_scar || da->cols < op->cols ||
            db->rows < op->rows      || db->cols < op->rank_scar) {
            return -1;
        }
        size_t ta_b = (size_t)op->rank_scar * (size_t)((op->cols + 3u) >> 2);
        size_t tb_b = (size_t)op->rows * (size_t)((op->rank_scar + 3u) >> 2);
        if ((uint64_t)ta_b > da->byte_len || (uint64_t)tb_b > db->byte_len) return -1;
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

        size_t vor_bytes = (vb == 0u)
            ? 0ULL
            : ((vb == 4u) ? ((size_t)op->rows * (size_t)(op->cols >> 1)) : ((size_t)op->rows * (size_t)op->cols));
        size_t mom_bytes = (vb == 4u)
            ? ((size_t)op->rows * (size_t)(op->cols >> 1))
            : ((size_t)op->rows * (size_t)op->cols);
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
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_row_act_ema_f16, ema_bytes));
        scar_fill_half_const_kernel<<<(unsigned)((op->rows + 255u) / 256u), 256>>>(op->d_row_act_ema_f16, op->rows, 1.0f);
        SCAR_CUDA_CHECK(cudaGetLastError());

        op->vram_bytes += vor_bytes + mom_bytes + sc_bytes + cov_bytes + ema_bytes;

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

__global__ void scar_accum_u32_slot_kernel(
    uint32_t* __restrict__ d_accum,
    const uint32_t* __restrict__ d_src,
    uint32_t slot
);

struct ScarOpGearStage {
    ScarCudaE8PlasticOp* op;
    uint32_t target_bits;
    uint32_t target_rfast;
    int      changed;

    uint8_t* d_ncodes_u8;
    int      replace_codes;

    void*    d_nvor;
    int      replace_vor;

    void*    d_nmom_q;
    __half*  d_nmom_sc_f16;
    int      replace_mom;

    __half*  d_nbp_f16;
    __half*  d_nap_f16;
    int      replace_fast;

    float*   d_ntau_gamma;
    int      replace_tau_gamma;

    uint8_t* d_nta_2bit;
    uint8_t* d_ntb_2bit;
    int      replace_tern;

    void*    d_vor_work;
    __half*  d_bp_fold_tmp;

    size_t   old_var_bytes;
    size_t   new_var_bytes;
};

static void scar_free_op_gear_stage(ScarOpGearStage* st) {
    if (!st) return;
    if (st->d_ncodes_u8)   cudaFree(st->d_ncodes_u8);
    if (st->d_nvor)        cudaFree(st->d_nvor);
    if (st->d_nmom_q)      cudaFree(st->d_nmom_q);
    if (st->d_nmom_sc_f16) cudaFree(st->d_nmom_sc_f16);
    if (st->d_nbp_f16)     cudaFree(st->d_nbp_f16);
    if (st->d_nap_f16)     cudaFree(st->d_nap_f16);
    if (st->d_ntau_gamma)  cudaFree(st->d_ntau_gamma);
    if (st->d_nta_2bit)    cudaFree(st->d_nta_2bit);
    if (st->d_ntb_2bit)    cudaFree(st->d_ntb_2bit);
    if (st->d_vor_work)    cudaFree(st->d_vor_work);
    if (st->d_bp_fold_tmp) cudaFree(st->d_bp_fold_tmp);
    memset(st, 0, sizeof(*st));
}

static int scar_stage_clone_codes_if_needed(
    const ScarCudaE8PlasticOp* op,
    ScarOpGearStage* st,
    cudaStream_t stream
) {
    if (st->d_ncodes_u8 != nullptr) return 0;
    size_t c_bytes = (size_t)op->rows * (size_t)(op->cols >> 3);
    cudaError_t ce = cudaMalloc((void**)&st->d_ncodes_u8, c_bytes);
    if (ce != cudaSuccess) {
        st->d_ncodes_u8 = nullptr;
        return -((int)ce);
    }
    ce = cudaMemcpyAsync(st->d_ncodes_u8, op->d_codes_u8, c_bytes, cudaMemcpyDeviceToDevice, stream);
    if (ce != cudaSuccess) {
        cudaFree(st->d_ncodes_u8);
        st->d_ncodes_u8 = nullptr;
        return -((int)ce);
    }
    st->replace_codes = 1;
    return 0;
}

static int scar_switch_vernier_bits_only(
    ScarTitanCudaEngine* eng,
    ScarOpGearStage* st,
    uint64_t step_seed,
    cudaStream_t stream,
    uint32_t* d_flips_stage,
    int mom_and_alloc_only = 0
) {
    ScarCudaE8PlasticOp* op = st->op;
    uint32_t new_bits = st->target_bits;
    if (!op || !op->is_plastic || !op->d_codes_u8 || new_bits == op->vernier_bits) return 0;

    size_t new_vor_b = (new_bits == 0u)
        ? 0ULL
        : ((new_bits == 4u) ? ((size_t)op->rows * (op->cols >> 1)) : ((size_t)op->rows * op->cols));
    size_t new_mom_b = (new_bits == 4u)
        ? ((size_t)op->rows * (op->cols >> 1))
        : ((size_t)op->rows * op->cols);
    size_t sc_b = (size_t)op->rows * (size_t)(op->cols >> 6) * sizeof(__half);

    void* d_nvor = nullptr;
    void* d_nmom = nullptr;
    __half* d_nsc = nullptr;
    cudaError_t ce = cudaSuccess;

    if (new_vor_b > 0ULL) {
        ce = cudaMalloc(&d_nvor, new_vor_b);
        if (ce != cudaSuccess) {
            return -((int)ce);
        }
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

    uint8_t* codes_arg = nullptr;
    if (!mom_and_alloc_only && (new_bits == 0u || (op->vernier_bits > new_bits && new_bits == 4u))) {
        int crc = scar_stage_clone_codes_if_needed(op, st, stream);
        if (crc != 0) {
            if (d_nvor) cudaFree(d_nvor);
            cudaFree(d_nmom);
            cudaFree(d_nsc);
            return crc;
        }
        codes_arg = st->d_ncodes_u8;
    }

    const void* src_vor = (st->d_vor_work != nullptr) ? st->d_vor_work : op->d_vor;
    int rc = cuda_uvv_switch_gear_buffers(
        src_vor, op->vernier_bits, d_nvor,
        op->d_mom_q, op->d_mom_sc_f16, d_nmom, d_nsc,
        new_bits, (int)op->rows, (int)op->cols, step_seed, stream,
        codes_arg, eng ? eng->d_signs_shared : nullptr, d_flips_stage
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
    return 0;
}

static int scar_resize_and_fold_fast_scar(
    ScarTitanCudaEngine* eng,
    ScarOpGearStage* st,
    uint32_t fold_bits,
    uint64_t step_seed,
    uint32_t* d_flips_stage
) {
    ScarCudaE8PlasticOp* op = st->op;
    uint32_t new_rfast = st->target_rfast;
    if (new_rfast == op->fast_scar_rank) return 0;
    cudaStream_t stream = eng->stream;

    if (op->fast_scar_rank > 0u && op->d_bp_f16 && op->d_ap_f16) {
        int crc = scar_stage_clone_codes_if_needed(op, st, stream);
        if (crc != 0) return crc;

        size_t bp_old_b = (size_t)op->rows * op->fast_scar_rank * sizeof(__half);
        cudaError_t ce = cudaMalloc((void**)&st->d_bp_fold_tmp, bp_old_b);
        if (ce != cudaSuccess) {
            st->d_bp_fold_tmp = nullptr;
            return -((int)ce);
        }
        ce = cudaMemcpyAsync(st->d_bp_fold_tmp, op->d_bp_f16, bp_old_b, cudaMemcpyDeviceToDevice, stream);
        if (ce != cudaSuccess) return -((int)ce);

        void* fold_vor = nullptr;
        const void* src_vor_fold = op->d_vor;
        uint32_t src_bits_fold = op->vernier_bits;
        if (st->replace_vor) {
            /* Upshift or pre-staged target Vernier buffer already allocated at fold_bits */
            fold_vor = st->d_nvor;
        } else if (fold_bits > 0u && op->d_vor != nullptr) {
            size_t dst_vor_b = (fold_bits == 4u)
                ? ((size_t)op->rows * (op->cols >> 1))
                : ((size_t)op->rows * op->cols);
            ce = cudaMalloc(&st->d_vor_work, dst_vor_b);
            if (ce != cudaSuccess) {
                st->d_vor_work = nullptr;
                return -((int)ce);
            }
            fold_vor = st->d_vor_work;
        }

        if (op->d_tau_gamma != nullptr && st->d_ntau_gamma == nullptr) {
            ce = cudaMalloc((void**)&st->d_ntau_gamma, 2u * sizeof(float));
            if (ce != cudaSuccess) {
                st->d_ntau_gamma = nullptr;
                return -((int)ce);
            }
            ce = cudaMemcpyAsync(st->d_ntau_gamma, op->d_tau_gamma, 2u * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) {
                cudaFree(st->d_ntau_gamma);
                st->d_ntau_gamma = nullptr;
                return -((int)ce);
            }
            st->replace_tau_gamma = 1;
        }

        int frc = 0;
        if (new_rfast < op->fast_scar_rank && op->fast_scar_dirty != 0 &&
            op->rank_scar > 0u && op->d_ta_2bit != nullptr && op->d_tb_2bit != nullptr &&
            st->d_ntau_gamma != nullptr && op->cols <= eng->e8_accum.max_in_features) {
            size_t a_bytes = (size_t)op->rank_scar * (size_t)((op->cols + 3u) >> 2);
            size_t b_bytes = (size_t)op->rows * (size_t)((op->rank_scar + 3u) >> 2);
            ce = cudaMalloc((void**)&st->d_nta_2bit, a_bytes);
            if (ce != cudaSuccess) {
                st->d_nta_2bit = nullptr;
                return -((int)ce);
            }
            ce = cudaMalloc((void**)&st->d_ntb_2bit, b_bytes);
            if (ce != cudaSuccess) {
                st->d_ntb_2bit = nullptr;
                return -((int)ce);
            }
            ce = cudaMemcpyAsync(st->d_nta_2bit, op->d_ta_2bit, a_bytes, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) return -((int)ce);
            ce = cudaMemcpyAsync(st->d_ntb_2bit, op->d_tb_2bit, b_bytes, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) return -((int)ce);
            st->replace_tern = 1;

            frc = cuda_uvv_atls_fold_downshift(
                &eng->e8_accum, st->d_ncodes_u8,
                src_vor_fold, src_bits_fold, fold_vor, fold_bits,
                st->d_nta_2bit, st->d_ntb_2bit,
                st->d_bp_fold_tmp, op->d_ap_f16,
                eng->d_signs_shared, st->d_ntau_gamma, d_flips_stage,
                (int)op->rows, (int)op->cols, (int)op->rank_scar, (int)op->fast_scar_rank,
                4, stream
            );
        } else {
            frc = cuda_uvv_fold_fast_scar_into_vernier(
                &eng->e8_accum, st->d_ncodes_u8, fold_vor, fold_bits,
                st->d_bp_fold_tmp, op->d_ap_f16, d_flips_stage,
                (int)op->rows, (int)op->cols, (int)op->fast_scar_rank, step_seed, stream,
                st->d_ntau_gamma, src_vor_fold, src_bits_fold
            );
        }
        if (frc != 0) return frc;

        if (!st->replace_vor && st->d_vor_work != nullptr && st->target_bits == fold_bits) {
            st->d_nvor = st->d_vor_work;
            st->d_vor_work = nullptr;
            st->replace_vor = 1;
        }
    }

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
    return 0;
}

static int scar_stage_op_gear(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* op,
    uint32_t new_bits,
    uint32_t new_rfast,
    uint64_t step_seed,
    uint32_t* d_flips_stage,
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

    int rc = 0;
    if (new_bits > op->vernier_bits) {
        /* Upshift 0/4 -> 4/8 FIRST, then allocate/fold bp_f16 @ ap_f16 at higher precision! */
        rc = scar_switch_vernier_bits_only(eng, st, step_seed, eng->stream, nullptr);
        if (rc != 0) return rc;
        rc = scar_resize_and_fold_fast_scar(eng, st, new_bits, step_seed, d_flips_stage);
        if (rc != 0) return rc;
    } else if (new_bits == 4u && op->vernier_bits == 8u &&
               op->fast_scar_rank > 0u && new_rfast != op->fast_scar_rank &&
               op->d_bp_f16 != nullptr && op->d_ap_f16 != nullptr) {
        /* Direct 1-step Joint (Gosset E8 + 4-bit Vernier) Minkowskian Lattice Min-MSE downshift:
         * 1. Convert Block-64 momentum 8->4 and allocate st->d_nvor (skipping intermediate 8->4 code search)
         * 2. Clone op->d_codes_u8 once and fold (old_vor_8bit + bp@ap) directly into 4-bit! */
        rc = scar_switch_vernier_bits_only(eng, st, step_seed, eng->stream, nullptr, 1);
        if (rc != 0) return rc;
        rc = scar_resize_and_fold_fast_scar(eng, st, 4u, step_seed, d_flips_stage);
        if (rc != 0) return rc;
    } else {
        /* Fold bp_f16 @ ap_f16 at current precision FIRST, then downshift Vernier (including -> 0-bit Zero-Shadow)! */
        rc = scar_resize_and_fold_fast_scar(eng, st, op->vernier_bits, step_seed, d_flips_stage);
        if (rc != 0) return rc;
        rc = scar_switch_vernier_bits_only(eng, st, step_seed, eng->stream, d_flips_stage, 0);
        if (rc != 0) return rc;
    }

    size_t old_var = 0ULL;
    size_t new_var = 0ULL;
    if (st->replace_vor) {
        if (op->d_vor && op->vernier_bits > 0u) {
            old_var += (op->vernier_bits == 4u) ? ((size_t)op->rows * (op->cols >> 1)) : ((size_t)op->rows * op->cols);
        }
        if (st->d_nvor && new_bits > 0u) {
            new_var += (new_bits == 4u) ? ((size_t)op->rows * (op->cols >> 1)) : ((size_t)op->rows * op->cols);
        }
    }
    if (st->replace_mom) {
        if (op->d_mom_q) {
            old_var += (op->vernier_bits == 4u) ? ((size_t)op->rows * (op->cols >> 1)) : ((size_t)op->rows * op->cols);
        }
        if (st->d_nmom_q) {
            new_var += (new_bits == 4u) ? ((size_t)op->rows * (op->cols >> 1)) : ((size_t)op->rows * op->cols);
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
    if (!st) return;
    if (st->d_vor_work)    { cudaFree(st->d_vor_work);    st->d_vor_work = nullptr; }
    if (st->d_bp_fold_tmp) { cudaFree(st->d_bp_fold_tmp); st->d_bp_fold_tmp = nullptr; }
    if (!st->changed || !st->op) return;

    ScarCudaE8PlasticOp* op = st->op;
    if (st->replace_codes) {
        if (op->d_codes_u8) cudaFree(op->d_codes_u8);
        op->d_codes_u8 = st->d_ncodes_u8;
        st->d_ncodes_u8 = nullptr;
    }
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
        op->fast_scar_dirty = 0;
    }
    if (st->replace_tau_gamma) {
        if (op->d_tau_gamma) cudaFree(op->d_tau_gamma);
        op->d_tau_gamma = st->d_ntau_gamma;
        st->d_ntau_gamma = nullptr;
    }
    if (st->replace_tern) {
        if (op->d_ta_2bit) cudaFree(op->d_ta_2bit);
        if (op->d_tb_2bit) cudaFree(op->d_tb_2bit);
        op->d_ta_2bit = st->d_nta_2bit;
        op->d_tb_2bit = st->d_ntb_2bit;
        st->d_nta_2bit = nullptr;
        st->d_ntb_2bit = nullptr;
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
    int first = 0;
    if (op->d_cum_cov_blocks == nullptr) {
        size_t cb = numel * sizeof(float);
        SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_cum_cov_blocks, cb));
        *vram_io += cb;
        op->vram_bytes += cb;
        first = 1;
    }
    scar_v1_merge_cov_kernel<<<(unsigned)((numel + 255u) / 256u), 256, 0, stream>>>(
        op->d_cum_cov_blocks, op->d_cov_blocks, numel, alpha_merge, first
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_consolidate_pole_v1(ScarCudaPoleParam* p, float alpha_merge, cudaStream_t stream, size_t* vram_io) {
    if (!p || !p->d_poles || !p->d_vel || p->rows == 0u || p->cols < 64u || (p->cols & 63u) != 0u) return 0;
    uint32_t n_blk = p->cols >> 6;
    int first = 0;
    if (p->d_cum_cov_blocks == nullptr) {
        size_t cb = (size_t)n_blk * 4096ULL * sizeof(float);
        SCAR_CUDA_CHECK(cudaMalloc((void**)&p->d_cum_cov_blocks, cb));
        *vram_io += cb;
        p->vram_bytes += cb;
        first = 1;
    }
    scar_pole_cov64_merge_kernel<<<n_blk, 256, 0, stream>>>(
        p->d_cum_cov_blocks, p->d_poles, p->rows, p->cols, alpha_merge, first
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_alloc_mos_bank(
    ScarCudaMosBank* mb,
    const uint8_t* base,
    const ScarTensorDescV9* descs,
    uint32_t nd,
    uint16_t lid_p, uint16_t lid_kg, uint16_t lid_u, uint16_t lid_a, uint16_t lid_b,
    uint32_t E, uint32_t d_cond, uint32_t d_in, uint32_t d_target,
    int plastic_mode
) {
    memset(mb, 0, sizeof(*mb));
    if (E == 0u) return 0;
    const ScarTensorDescV9 *dp = nullptr, *dkg = nullptr, *du = nullptr, *da = nullptr, *dbb = nullptr;
    for (uint32_t i = 0; i < nd; ++i) {
        if (descs[i].layer_id == lid_p)  dp  = &descs[i];
        if (descs[i].layer_id == lid_kg) dkg = &descs[i];
        if (descs[i].layer_id == lid_u)  du  = &descs[i];
        if (descs[i].layer_id == lid_a)  da  = &descs[i];
        if (descs[i].layer_id == lid_b)  dbb = &descs[i];
    }
    if (!dp || !dkg || !du || !da || !dbb ||
        (dp->byte_offset & 3ULL) != 0ULL || (dkg->byte_offset & 3ULL) != 0ULL ||
        dp->rows < E || dp->cols != d_cond ||
        dkg->rows < 2u || dkg->cols < E ||
        du->rows < E || (du->rows % E) != 0u) {
        return -1;
    }

    uint32_t rm = du->rows / E;
    if (E > 65535u || rm == 0u || rm > 65535u ||
        (uint64_t)E * (uint64_t)rm > (uint64_t)INT32_MAX) {
        return -1;
    }
    uint64_t er = (uint64_t)E * (uint64_t)rm;
    size_t p_b  = (size_t)E * (size_t)d_cond * sizeof(float);
    size_t kg_b = 2ULL * E * sizeof(float);
    size_t u_b  = (size_t)er * (size_t)((d_target + 3u) >> 2);
    size_t a_b  = (size_t)er * (size_t)((d_in + 3u) >> 2);
    if (du->cols < d_target || da->rows != er || da->cols < d_in || dbb->rows != er || dbb->cols < d_target ||
        !scar_isfinite_f32(dkg->gamma_scar) || dkg->gamma_scar < 0.0f || dkg->gamma_scar > 64.0f ||
        (uint64_t)p_b > dp->byte_len || (uint64_t)kg_b > dkg->byte_len ||
        (uint64_t)u_b > du->byte_len || (uint64_t)a_b > da->byte_len || (uint64_t)u_b > dbb->byte_len) {
        return -1;
    }
    {
        const float* p_mos = (const float*)(const void*)(base + dp->byte_offset);
        for (size_t i = 0u; i < (size_t)E * (size_t)d_cond; ++i) {
            if (!scar_isfinite_f32(p_mos[i])) return -1;
        }
        const float* p_kg = (const float*)(const void*)(base + dkg->byte_offset);
        for (size_t i = 0u; i < 2ULL * (size_t)E; ++i) {
            if (!scar_isfinite_f32(p_kg[i])) return -1;
        }
    }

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
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARFDv9", 8u) != 0 || hdr.version != 9u ||
        scar_crc32_compute(&hdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u) != hdr.hdr_crc32 ||
        scar_crc32_compute(base + 64u, flen - 64u, 0u) != hdr.payload_crc32) {
        scar_mmap_close(&sf_mmap);
        return -1;
    }

    if (hdr.desc_offset < 64ULL || (hdr.desc_offset & 7ULL) != 0ULL || hdr.desc_offset > (uint64_t)flen ||
        (uint64_t)hdr.num_descriptors > (((uint64_t)flen - hdr.desc_offset) / sizeof(ScarTensorDescV9))) {
        scar_mmap_close(&sf_mmap);
        return -1;
    }
    const ScarTensorDescV9* descs = (const ScarTensorDescV9*)(const void*)(base + hdr.desc_offset);
    uint32_t nd = hdr.num_descriptors;
    {
        size_t max_spans = 2ULL + (size_t)nd;
        ScarSpan64* spans = (ScarSpan64*)calloc(max_spans, sizeof(ScarSpan64));
        if (!spans) {
            scar_mmap_close(&sf_mmap);
            return -1;
        }
        size_t n_spans = 0u;
        spans[n_spans++] = ScarSpan64{0ULL, 64ULL};
        spans[n_spans++] = ScarSpan64{hdr.desc_offset, hdr.desc_offset + (uint64_t)nd * sizeof(ScarTensorDescV9)};
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == 0u || descs[i].byte_offset < 64ULL ||
                (descs[i].byte_offset & 63ULL) != 0ULL || descs[i].byte_len == 0ULL ||
                descs[i].byte_offset > (uint64_t)flen ||
                descs[i].byte_len > ((uint64_t)flen - descs[i].byte_offset)) {
                free(spans);
                scar_mmap_close(&sf_mmap);
                return -1;
            }
            for (uint32_t j = 0; j < i; ++j) {
                if (descs[j].layer_id == descs[i].layer_id) {
                    free(spans);
                    scar_mmap_close(&sf_mmap);
                    return -1;
                }
            }
            spans[n_spans++] = ScarSpan64{descs[i].byte_offset, descs[i].byte_offset + descs[i].byte_len};
        }
        int disj_ok = scar_spans64_verify_disjoint(spans, n_spans);
        free(spans);
        if (!disj_ok) {
            scar_mmap_close(&sf_mmap);
            return -1;
        }
        for (uint32_t i = 0; i < nd; ++i) {
            uint32_t tcrc = scar_crc32_compute(base + (size_t)descs[i].byte_offset, (size_t)descs[i].byte_len, 0u);
            if (tcrc != descs[i].tensor_crc32) {
                scar_mmap_close(&sf_mmap);
                return -1;
            }
        }
    }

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
            if (descs[i].layer_id == SCAR_LID_HEAD_SCALARS) {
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
            if (descs[i].layer_id == SCAR_LID_VALUE_POLE) {
                if (scar_isfinite_f32(descs[i].tau_base) && descs[i].tau_base >= 0.0f && descs[i].tau_base <= 2.0f &&
                    scar_isfinite_f32(descs[i].gamma_scar) && descs[i].gamma_scar > 0.0f && descs[i].gamma_scar <= 2.0f) {
                    eng->cfg.s1_g0_theta       = descs[i].tau_base;
                    eng->cfg.s2_surprise_theta = descs[i].gamma_scar;
                }
                break;
            }
        }
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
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
            if (descs[i].layer_id == (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0)) {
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

    auto find_f32_checked = [&](uint16_t lid, size_t req_bytes) -> const float* {
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == lid) {
                if ((descs[i].byte_offset & 63ULL) != 0ULL || descs[i].byte_len < (uint64_t)req_bytes) return nullptr;
                const float* fptr = (const float*)(const void*)(base + descs[i].byte_offset);
                size_t nf = req_bytes / sizeof(float);
                for (size_t k = 0u; k < nf; ++k) {
                    if (!scar_isfinite_f32(fptr[k])) return nullptr;
                }
                return fptr;
            }
        }
        return nullptr;
    };
    auto has_desc = [&](uint16_t lid) -> bool {
        for (uint32_t i = 0; i < nd; ++i) {
            if (descs[i].layer_id == lid) return true;
        }
        return false;
    };

    const float *p_bf = find_f32_checked(SCAR_LID_BYTE_FORM_POLES,   (size_t)V * df * sizeof(float));
    const float *p_bw = find_f32_checked(SCAR_LID_BYTE_WORLD_POLES,  (size_t)V * dw * sizeof(float));
    const float *p_rf = find_f32_checked(SCAR_LID_REFLEX_POLES,      (size_t)V * df * sizeof(float));
    const float *p_of = find_f32_checked(SCAR_LID_OUT_FORM_ANCHORS,  (size_t)V * df * sizeof(float));
    const float *p_ow = find_f32_checked(SCAR_LID_OUT_WORLD_ANCHORS, (size_t)V * dw * sizeof(float));
    const float *p_ob = find_f32_checked(SCAR_LID_OUT_BUS_ANCHORS,   (size_t)V * db * sizeof(float));
    const float *p_vp = find_f32_checked(SCAR_LID_VALUE_POLE,        (size_t)dw * sizeof(float));
    const float *p_gu = find_f32_checked(SCAR_LID_GOLDEN_U_LANG,     8ULL * dw * sizeof(float));
    const float *p_bs = find_f32_checked(SCAR_LID_BEHRENS_SCHARF,    16ULL * dk * sizeof(float));
    const float *p_hs = find_f32_checked(SCAR_LID_HEAD_SCALARS,      16ULL * sizeof(float));
    const float *p_3d = find_f32_checked(SCAR_LID_POINT3D_POLES,     16ULL * (dw + 3u) * sizeof(float));

    const int req_3d = (((hdr.flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u) ||
                        has_desc(SCAR_LID_POINT3D_POLES) || has_desc(SCAR_LID_POINT3D_VEL_E8)) ? 1 : 0;
    eng->cfg.enable_point_3d = (uint32_t)req_3d;

    if (!p_bf || !p_bw || !p_rf || !p_of || !p_ow || !p_ob || !p_gu || !p_hs ||
        (!is_lean && (!p_vp || !p_bs)) ||
        (req_3d && !p_3d)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    for (int i = 0; i < 16; ++i) {
        if (!scar_isfinite_f32(p_hs[i])) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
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
    }
    if (req_3d && p_3d) {
        if (cudaMalloc((void**)&eng->d_point3d_poles, 16ULL * (dw + 3u) * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(eng->d_point3d_poles, p_3d, 16ULL * (dw + 3u) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += 16ULL * (dw + 3u) * sizeof(float);
    }

    const uint32_t G = eng->cfg.num_subspaces;
    const uint32_t max_qkv_rows = ((2u * dk + db + G + 63u) & ~63u);
    if (scar_alloc_e8_plastic_op(&eng->bus_qkv, base, descs, nd, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B, plastic_mode, vb, rf) != 0 ||
        eng->bus_qkv.cols != df + dw ||
        eng->bus_qkv.rows != max_qkv_rows ||
        eng->bus_qkv.rank_scar != eng->cfg.scar_rank) { /* V5-02: hdr.scar_rank must match descriptor rank */
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (has_desc(SCAR_LID_TRI_COMPASS_E8)) {
        if (scar_alloc_e8_plastic_op(&eng->tri_compass, base, descs, nd, SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B, plastic_mode, vb, rf) != 0 ||
            eng->tri_compass.rows != db || eng->tri_compass.cols != 3u * dw) {
            /* TRI_COMPASS may keep a distinct rank (V3-10, tc_rs path); only BUS_QKV/FLOW_* are tied to hdr.scar_rank (V5-02) */
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
    } else if (!is_lean) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (req_3d && has_desc(SCAR_LID_POINT3D_VEL_E8)) {
        if (scar_alloc_e8_plastic_op(&eng->point3d_vel, base, descs, nd, SCAR_LID_POINT3D_VEL_E8, 0u, 0u, plastic_mode, vb, 0u) != 0 ||
            eng->point3d_vel.rows != 64u || eng->point3d_vel.cols != (dw + 64u)) {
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
        if (scar_alloc_e8_plastic_op(&cy->flow_f, base, descs, nd, (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m), plastic_mode, vb, rf) != 0 ||
            scar_alloc_e8_plastic_op(&cy->flow_w, base, descs, nd, (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m), plastic_mode, vb, rf) != 0) {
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
        if (!is_lean) {
            if (scar_alloc_e8_plastic_op(&cy->mix_w, base, descs, nd, (uint16_t)SCAR_LID_MIX_W_E8(m), 0u, 0u, plastic_mode, vb, 0u) != 0 ||
                scar_alloc_e8_plastic_op(&cy->mix_f, base, descs, nd, (uint16_t)SCAR_LID_MIX_F_E8(m), 0u, 0u, plastic_mode, vb, 0u) != 0 ||
                cy->mix_w.rows != dw || cy->mix_w.cols != df + db ||
                cy->mix_f.rows != df || cy->mix_f.cols != dw + db) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
        }
        if (cy->flow_f.cols > max_in) max_in = cy->flow_f.cols;
        if (cy->flow_w.cols > max_in) max_in = cy->flow_w.cols;
        if (cy->mix_w.cols > max_in)  max_in = cy->mix_w.cols;
        if (cy->mix_f.cols > max_in)  max_in = cy->mix_f.cols;

        if (eng->cfg.num_mos_experts > 0u) {
            uint32_t E = eng->cfg.num_mos_experts;
            if (scar_alloc_mos_bank(&cy->mos_f, base, descs, nd,
                    (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                    (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                    E, dw, dw + db, df, plastic_mode) != 0 ||
                scar_alloc_mos_bank(&cy->mos_w, base, descs, nd,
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
    }

    /* Pre-allocated <= 3.80 MiB PointScarFlow 3D workspace (omitted when POINT3D_VEL_E8 is absent, saving 3.8 MiB VRAM!) */
    if (eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) {
        const uint32_t kMaxF3dPts  = 128u;
        const uint32_t kMaxF3dGrps = 32u;
        const uint32_t in_vel = dw + 64u;
        size_t f3d_floats = (size_t)kMaxF3dPts * (3u + 3u * in_vel + 64u + 64u + 4u)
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
        cudaMalloc((void**)&eng->d_seq_total_pulses, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(eng->d_seq_total_pulses, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaHostAlloc((void**)&eng->h_fwd_pulse_pin, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
        scar_titan_cuda_free(eng);
        return -1;
    }
    *eng->h_fwd_pulse_pin = 0u;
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

    uint32_t* d_flips_stage = nullptr;
    int rc = 0;
    if (eng->d_metrics != nullptr) {
        cudaError_t ce = cudaMalloc((void**)&d_flips_stage, sizeof(uint32_t));
        if (ce != cudaSuccess) {
            free(stages);
            return -((int)ce);
        }
        ce = cudaMemsetAsync(d_flips_stage, 0, sizeof(uint32_t), eng->stream);
        if (ce != cudaSuccess) {
            cudaFree(d_flips_stage);
            free(stages);
            return -((int)ce);
        }
    }

    size_t idx = 0u;
    rc = scar_stage_op_gear(eng, &eng->bus_qkv,     vernier_bits, fast_scar_rank, eng->step_count,         d_flips_stage, &stages[idx++]);
    if (rc != 0) goto abort_stage;
    rc = scar_stage_op_gear(eng, &eng->tri_compass, vernier_bits, fast_scar_rank, eng->step_count + 11ULL, d_flips_stage, &stages[idx++]);
    if (rc != 0) goto abort_stage;
    rc = scar_stage_op_gear(eng, &eng->point3d_vel, vernier_bits, 0u,             eng->step_count + 23ULL, d_flips_stage, &stages[idx++]);
    if (rc != 0) goto abort_stage;

    for (uint32_t m = 0u; m < M; ++m) {
        ScarCudaMacroCycle* cy = &eng->cycles[m];
        rc = scar_stage_op_gear(eng, &cy->flow_f, vernier_bits, fast_scar_rank, eng->step_count + 37ULL + m,  d_flips_stage, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->flow_w, vernier_bits, fast_scar_rank, eng->step_count + 71ULL + m,  d_flips_stage, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mix_w,  vernier_bits, 0u,             eng->step_count + 101ULL + m, d_flips_stage, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mix_f,  vernier_bits, 0u,             eng->step_count + 131ULL + m, d_flips_stage, &stages[idx++]);
        if (rc != 0) goto abort_stage;
    }

    {
        cudaError_t sync_err = cudaStreamSynchronize(eng->stream);
        if (sync_err != cudaSuccess) {
            rc = -((int)sync_err);
            goto abort_stage;
        }
        if (d_flips_stage != nullptr && eng->d_metrics != nullptr) {
            scar_accum_u32_slot_kernel<<<1u, 1u, 0, eng->stream>>>(&eng->d_metrics->e8_flips_step, d_flips_stage, 0u);
            cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                rc = -((int)ke);
                goto abort_stage;
            }
            sync_err = cudaStreamSynchronize(eng->stream);
            if (sync_err != cudaSuccess) {
                rc = -((int)sync_err);
                goto abort_stage;
            }
        }
    }

    /* Phase 2 (infallible commit): swap pointers, free old buffers, update eng->cfg */
    if (d_flips_stage) cudaFree(d_flips_stage);
    for (size_t i = 0u; i < num_ops; ++i) {
        scar_commit_op_gear(eng, &stages[i]);
    }
    free(stages);
    eng->cfg.vernier_bits = vernier_bits;
    eng->cfg.fast_scar_rank = fast_scar_rank;
    return 0;

abort_stage:
    (void)cudaStreamSynchronize(eng->stream);
    if (d_flips_stage) cudaFree(d_flips_stage);
    for (size_t i = 0u; i < num_ops; ++i) {
        scar_free_op_gear_stage(&stages[i]);
    }
    free(stages);
    return rc;
}

extern "C" int scar_titan_cuda_consolidate_v1_domain(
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

    /* Online soft calibration of GoldenSlice U_lang [8, dw] & Behrens-Scharf [16, dk] oblique projector! */
    float beta_cal = 0.15f * a;
    if (eng->d_golden_u_lang != nullptr) {
        scar_calibrate_golden_slice_kernel<<<1u, 128u, 0, eng->stream>>>(
            eng->d_golden_u_lang, eng->byte_world_poles.d_poles, eng->out_world_anchors.d_poles,
            eng->cfg.vocab_size, eng->cfg.d_world, beta_cal
        );
    }
    if (eng->d_behrens_scharf != nullptr) {
        scar_calibrate_behrens_scharf_kernel<<<1u, 128u, 0, eng->stream>>>(
            eng->d_behrens_scharf, eng->bus_qkv.d_cov_blocks,
            eng->cfg.d_key, eng->bus_qkv.cols >> 6, beta_cal
        );
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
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
    if (!op || !op->is_plastic || !op->d_codes_u8) return 0;
    /* Stage L8 Zero-Anneal-Shock: when vernier_bits == 0u && fast_scar_rank == 0u,
     * d_codes_u8, d_ta_2bit, d_tb_2bit, and d_tau_gamma ARE ALREADY the exact pure crystal!
     * Skipping ATLS/recenter guarantees 0-ULP drift (logit_cos == 1.0000000) across export! */
    if (op->vernier_bits == 0u && op->fast_scar_rank == 0u) {
        return 0;
    }
    int rc = cuda_uvv_flush_and_heal_crystal_only(
        &eng->e8_accum, op->d_codes_u8, op->d_vor, op->vernier_bits,
        op->d_ta_2bit, op->d_tb_2bit, op->d_bp_f16, op->d_ap_f16,
        op->d_row_act_ema_f16, eng->d_signs_shared, op->d_tau_gamma,
        &eng->d_metrics->e8_flips_step,
        (int)op->rows, (int)op->cols, (int)op->rank_scar, (int)op->fast_scar_rank,
        3, eng->stream
    );
    if (rc == 0) op->fast_scar_dirty = 0;
    return rc;
}

extern "C" int scar_titan_cuda_anneal_and_export_v9(
    ScarTitanCudaEngine* eng,
    const char* out_sfield_path
) {
    if (!eng || !out_sfield_path) return -1;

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
    size_t max_descs = 32u + (size_t)M * 20u;
    ScarTensorDescV9* descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    PendingGpuCopy*   copies = (PendingGpuCopy*)calloc(max_descs, sizeof(PendingGpuCopy));
    if (!descs || !copies) {
        free(descs);
        free(copies);
        return -1;
    }

    size_t nd = 0u;
    uint64_t cur_off = 0ULL;
    auto push_desc = [&](uint16_t kind, uint16_t lid, uint32_t rows, uint32_t cols, uint32_t rank,
                         float tau_b, float gam_s, const void* d_src, size_t nbytes, const char* nm) {
        if (!d_src || nbytes == 0u || nd >= max_descs) return;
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

    int export_copy_err = 0;
    auto push_e8_op = [&](const ScarCudaE8PlasticOp* op, const char* nm_e8, const char* nm_ta, const char* nm_tb) {
        if (!op || !op->d_codes_u8) return;
        float h_tg[2] = {op->init_tau, op->init_gamma};
        if (op->d_tau_gamma) {
            if (cudaMemcpy(h_tg, op->d_tau_gamma, 2 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                export_copy_err = 1;
            }
        }
        push_desc(SCAR_TKIND_E8_CODES, op->lid_e8, op->rows, op->cols, op->rank_scar,
                  h_tg[0], h_tg[1], op->d_codes_u8, (size_t)op->rows * (op->cols >> 3), nm_e8);
        if (op->rank_scar > 0u && op->d_ta_2bit && op->d_tb_2bit) {
            push_desc(SCAR_TKIND_TERN_PACKED, op->lid_ta, op->rank_scar, op->cols, op->rank_scar,
                      0.0f, 0.0f, op->d_ta_2bit, (size_t)op->rank_scar * (size_t)((op->cols + 3u) >> 2), nm_ta);
            push_desc(SCAR_TKIND_TERN_PACKED, op->lid_tb, op->rows, op->rank_scar, op->rank_scar,
                      0.0f, 0.0f, op->d_tb_2bit, (size_t)op->rows * (size_t)((op->rank_scar + 3u) >> 2), nm_tb);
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
        push_e8_op(&eng->point3d_vel, "point3d_vel_e8", nullptr, nullptr);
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
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_u, E * rm, df, rm, 1.0f, 0.0f, cy->mos_f.d_u_2bit, (size_t)(E * rm) * (size_t)((df + 3u) >> 2), nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_a_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_a, E * rm, dw + db, rm, 1.0f, 0.0f, cy->mos_f.d_a_2bit, (size_t)(E * rm) * (size_t)((dw + db + 3u) >> 2), nm0);
            snprintf(nm0, sizeof(nm0), "mos_f_b_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_f.lid_b, E * rm, df, rm, 1.0f, 0.0f, cy->mos_f.d_b_2bit, (size_t)(E * rm) * (size_t)((df + 3u) >> 2), nm0);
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
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_u, E * rm, dw, rm, 1.0f, 0.0f, cy->mos_w.d_u_2bit, (size_t)(E * rm) * (size_t)((dw + 3u) >> 2), nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_a_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_a, E * rm, df + db, rm, 1.0f, 0.0f, cy->mos_w.d_a_2bit, (size_t)(E * rm) * (size_t)((df + db + 3u) >> 2), nm0);
            snprintf(nm0, sizeof(nm0), "mos_w_b_c%u", m);
            push_desc(SCAR_TKIND_MOS_2BIT, cy->mos_w.lid_b, E * rm, dw, rm, 1.0f, 0.0f, cy->mos_w.d_b_2bit, (size_t)(E * rm) * (size_t)((dw + 3u) >> 2), nm0);
        }

        if (!is_lean) {
            snprintf(nm0, sizeof(nm0), "mix_w_e8_c%u", m);
            push_e8_op(&cy->mix_w, nm0, nullptr, nullptr);
            snprintf(nm0, sizeof(nm0), "mix_f_e8_c%u", m);
            push_e8_op(&cy->mix_f, nm0, nullptr, nullptr);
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

    int fd = open(out_sfield_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        free(img);
        return -1;
    }
    int wrc = 0;
    size_t written = 0u;
    while (written < total_bytes) {
        ssize_t wn = write(fd, img + written, total_bytes - written);
        if (wn <= 0) {
            wrc = -1;
            break;
        }
        written += (size_t)wn;
    }
    close(fd);
    free(img);
    return wrc;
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
    if (eng->d_head_scalars)   cudaFree(eng->d_head_scalars);
    if (eng->d_grad_hscalars)  cudaFree(eng->d_grad_hscalars);
    if (eng->d_point3d_poles)  cudaFree(eng->d_point3d_poles);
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

    uint32_t B   = batch_size;
    uint32_t db  = eng->cfg.d_bus;
    uint32_t dk  = eng->cfg.d_key;
    uint32_t dw  = eng->cfg.d_world;
    uint32_t G   = eng->cfg.num_subspaces;
    uint32_t rl  = eng->cfg.ring_len;
    uint32_t bs  = eng->cfg.biorth_slots;
    uint32_t bbk = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const int need_tri_hist = (eng->cfg.lean_mode == 0u && eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0;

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

    size_t o_wfast   = push_bytes(mul_sz(mul_sz((size_t)B, (size_t)db), (size_t)dk * sizeof(float)));
    size_t o_kprev   = push_bytes(mul_sz((size_t)B, (size_t)dk * sizeof(float)));
    size_t o_hasprev = push_bytes(mul_sz((size_t)B, sizeof(uint8_t)));
    size_t o_ptime   = push_bytes(mul_sz((size_t)B, sizeof(float)));
    size_t o_rkeys   = (rl > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)rl), (size_t)dk * sizeof(float))) : 0u;
    size_t o_rvals   = (rl > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)rl), (size_t)db * sizeof(float))) : 0u;
    size_t o_rvalid  = (rl > 0u) ? push_bytes(mul_sz((size_t)B, (size_t)rl * sizeof(uint8_t))) : 0u;
    size_t o_rhead   = (rl > 0u) ? push_bytes(mul_sz((size_t)B, sizeof(uint32_t))) : 0u;
    size_t o_bkeys   = (bs > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)bs), (size_t)dk * sizeof(float))) : 0u;
    size_t o_bduals  = (bs > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)bs), (size_t)dk * sizeof(float))) : 0u;
    size_t o_bvals   = (bs > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)bs), (size_t)db * sizeof(float))) : 0u;
    size_t o_bworld  = (bs > 0u) ? push_bytes(mul_sz(mul_sz((size_t)B, (size_t)bs), (size_t)dw * sizeof(float))) : 0u;
    size_t o_bsal    = (bs > 0u) ? push_bytes(mul_sz((size_t)B, (size_t)bs * sizeof(float))) : 0u;
    size_t o_bvalid  = (bs > 0u) ? push_bytes(mul_sz((size_t)B, (size_t)bs * sizeof(uint8_t))) : 0u;
    size_t o_horig   = need_tri_hist ? push_bytes(mul_sz((size_t)B, (size_t)dw * sizeof(float))) : 0u;
    size_t o_hprev   = need_tri_hist ? push_bytes(mul_sz((size_t)B, (size_t)dw * sizeof(float))) : 0u;
    size_t o_rbytes  = push_bytes(mul_sz((size_t)B, 64u * sizeof(uint8_t)));
    size_t o_rlen    = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    size_t o_rrr_cnt = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    size_t o_f2_sraw = push_bytes(mul_sz((size_t)B, sizeof(float)));
    size_t o_f2_plen = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    if (alloc_ovf) return -1;

    void* d_arena = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc(&d_arena, off));
    cudaError_t m_err = cudaMemset(d_arena, 0, off);
    if (m_err != cudaSuccess) {
        cudaFree(d_arena);
        return -((int)m_err);
    }
    cudaError_t s_err = cudaStreamSynchronize(0);
    if (s_err != cudaSuccess) {
        cudaFree(d_arena);
        return -((int)s_err);
    }
    uint8_t* p = (uint8_t*)d_arena;

    out_st->batch_size            = B;
    out_st->d_bus                 = db;
    out_st->d_key                 = dk;
    out_st->d_world               = dw;
    out_st->num_subspaces         = G;
    out_st->ring_len              = rl;
    out_st->biorth_slots          = bs;
    out_st->biorth_buckets        = bbk;
    out_st->total_allocated_bytes = off;
    out_st->arena_ptr             = d_arena;
    out_st->on_device             = 2; /* 2 = CUDA VRAM */

    out_st->w_fast               = (float*)(void*)(p + o_wfast);
    out_st->k_prev               = (float*)(void*)(p + o_kprev);
    out_st->has_prev_key         = (uint8_t*)(p + o_hasprev);
    out_st->proper_time          = (float*)(void*)(p + o_ptime);
    out_st->ring_keys            = (rl > 0u) ? (float*)(void*)(p + o_rkeys) : nullptr;
    out_st->ring_vals            = (rl > 0u) ? (float*)(void*)(p + o_rvals) : nullptr;
    out_st->ring_valid           = (rl > 0u) ? (uint8_t*)(p + o_rvalid) : nullptr;
    out_st->ring_head            = (rl > 0u) ? (uint32_t*)(void*)(p + o_rhead) : nullptr;
    out_st->biorth_keys          = (bs > 0u) ? (float*)(void*)(p + o_bkeys) : nullptr;
    out_st->biorth_dual_keys     = (bs > 0u) ? (float*)(void*)(p + o_bduals) : nullptr;
    out_st->biorth_vals          = (bs > 0u) ? (float*)(void*)(p + o_bvals) : nullptr;
    out_st->biorth_world_anchors = (bs > 0u) ? (float*)(void*)(p + o_bworld) : nullptr;
    out_st->biorth_salience      = (bs > 0u) ? (float*)(void*)(p + o_bsal) : nullptr;
    out_st->biorth_valid         = (bs > 0u) ? (uint8_t*)(p + o_bvalid) : nullptr;
    out_st->h_origin             = need_tri_hist ? (float*)(void*)(p + o_horig) : nullptr;
    out_st->h_prev               = need_tri_hist ? (float*)(void*)(p + o_hprev) : nullptr;
    out_st->recent_bytes         = (uint8_t*)(p + o_rbytes);
    out_st->recent_len           = (uint32_t*)(void*)(p + o_rlen);
    out_st->rrr_drain_count      = (uint32_t*)(void*)(p + o_rrr_cnt);
    out_st->f2_prev_s_raw        = (float*)(void*)(p + o_f2_sraw);
    out_st->f2_patch_len         = (uint32_t*)(void*)(p + o_f2_plen);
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

/*Chunk-bounded transient scratch ensuring even T=65536 runs in bounded VRAM with delta_bytes==0 on SCache!*/
static int scar_ensure_seq_arena(ScarTitanCudaEngine* eng, size_t req_bytes) {
    if (req_bytes <= eng->seq_arena_bytes && eng->d_seq_arena != nullptr) {
        return 0;
    }
    if (eng->d_seq_arena) cudaFree(eng->d_seq_arena);
    eng->d_seq_arena = nullptr;
    eng->seq_arena_bytes = 0u;
    SCAR_CUDA_CHECK(cudaMalloc(&eng->d_seq_arena, req_bytes));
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

__global__ void scar_accum_u32_slot_kernel(
    uint32_t* __restrict__ d_accum,
    const uint32_t* __restrict__ d_src,
    uint32_t slot
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_accum[0] += d_src[slot];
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
    double inv_n = (tot > 1e-24) ? (1.0 / sqrt(tot)) : 0.0;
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
    uint32_t dw
) {
    (void)d_phw_raw;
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
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) dp += (double)g_row[d] * (double)scar_dev_sanitize(ul[d]);
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_red[warp] = dp; __syncthreads();
        if (tid == 0) sd_proj8[l] = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        __syncthreads();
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

    size_t exp_bytes = (size_t)rm * (size_t)((d_target + 3u) >> 2);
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
        (int)bus_rs, (int)bus_rf, 0
    );
    uint32_t max_op_r_tot = scar_max_op_r_tot(eng);
    size_t o_f2_wrk  = push_bytes(mul_sz((size_t)B + (size_t)max_P + 4u, sizeof(int32_t)));
    size_t o_bus_wrk = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    size_t o_g_rot   = push_bytes(mul_sz((size_t)max_P, (size_t)max_g_dim * sizeof(float)));
    size_t o_g_xa    = push_bytes(mul_sz((size_t)max_P, ((size_t)max_op_r_tot + 2u) * sizeof(float)));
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
        V, nullptr, (float*)(void*)(p + o_logits)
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
        scar_accum_u32_slot_kernel<<<1u, 1u, 0, eng->stream>>>(d_accum_pulses, d_cnts, 3u);
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    /* Stage 3: SCache O(1) Bus + USCARv2 + Online RRR Drain (when plastic / uscar active!) */
    float eff_rrr_thresh = (eng->has_uscar && eng->plastic_mode) ? eng->cfg.rrr_rho_thresh : 0.0f;
    int qkv_rs = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.rank_scar : (int)eng->cfg.scar_rank;
    int qkv_rf = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.fast_scar_rank : (int)eng->cfg.fast_scar_rank;
    int tc_rs  = eng->tri_compass.d_codes_u8 ? (int)eng->tri_compass.rank_scar : (int)eng->cfg.scar_rank;
    int tc_rf  = eng->tri_compass.d_codes_u8 ? (int)eng->tri_compass.fast_scar_rank : (int)eng->cfg.fast_scar_rank;
    rc = cuda_scache_bus_full_fwd_bwd(
        state, eng->has_uscar ? &eng->uscar_mirror : nullptr, nullptr,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, eng->bus_qkv.d_vor, eng->bus_qkv.vernier_bits,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, eng->bus_qkv.d_bp_f16, eng->bus_qkv.d_ap_f16,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        eng->tri_compass.d_codes_u8, eng->tri_compass.d_vor,
        eng->tri_compass.d_ta_2bit, eng->tri_compass.d_tb_2bit, eng->tri_compass.d_bp_f16, eng->tri_compass.d_ap_f16,
        eng->d_signs_shared, eng->tri_compass.d_tau_gamma, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
        eng->d_golden_u_lang, eng->d_behrens_scharf, eng->d_head_scalars,
        eff_rrr_thresh, eng->cfg.wy_chunk_size, qkv_rs, qkv_rf, 1,
        d_pbus, nullptr, nullptr, nullptr, d_bus_wrk, bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        (eng->cfg.enable_proper_time_phase != 0u) ? 1 : 0, d_phf, nullptr,
        tc_rs, tc_rf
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
            d_act_cp, cy->flow_f.d_codes_u8, cy->flow_f.d_vor, cy->flow_f.vernier_bits,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, cy->flow_f.d_bp_f16, cy->flow_f.d_ap_f16,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            d_gen, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, (int)cy->flow_f.fast_scar_rank, eng->stream, &d_cnts[tier]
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
            d_act_cp, cy->flow_w.d_codes_u8, cy->flow_w.d_vor, cy->flow_w.vernier_bits,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, cy->flow_w.d_bp_f16, cy->flow_w.d_ap_f16,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            d_gen, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, (int)cy->flow_w.fast_scar_rank, eng->stream, &d_cnts[tier]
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
                cy->mix_w.d_codes_u8, cy->mix_w.d_vor, cy->mix_w.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream, d_g_rot, d_g_xa, &d_cnts[tier]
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
                cy->mix_f.d_codes_u8, cy->mix_f.d_vor, cy->mix_f.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream, d_g_rot, d_g_xa, &d_cnts[tier]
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
        scar_simplex_head_logits_fwd_kernel<<<max_P, 256, 0, eng->stream>>>(
            d_phf, d_hf_raw, d_phw, d_pbus, d_b2p,
            eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
            eng->out_bus_anchors.d_poles, eng->d_head_scalars,
            d_hfb, d_logits, d_wsup, max_P, V, df, dw, db
        );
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
    uint32_t exp_G = (eng->cfg.num_subspaces > 0u) ? eng->cfg.num_subspaces : 4u;
    uint32_t B  = state->batch_size;
    uint32_t db = state->d_bus;
    uint32_t dk = state->d_key;
    uint32_t dw = state->d_world;
    uint32_t rl = state->ring_len;
    uint32_t bs = state->biorth_slots;
    if (B == 0u || db != eng->cfg.d_bus || dk != eng->cfg.d_key ||
        dw != eng->cfg.d_world || state->num_subspaces != exp_G) {
        return false;
    }
    const bool need_tri_hist = (eng->cfg.lean_mode == 0u && eng->tri_compass.d_codes_u8 != nullptr);
    if (!state->w_fast || !state->k_prev || !state->has_prev_key || !state->proper_time ||
        !state->recent_bytes || !state->recent_len || !state->rrr_drain_count ||
        !state->f2_prev_s_raw || !state->f2_patch_len) {
        return false;
    }
    if (need_tri_hist && (!state->h_origin || !state->h_prev)) {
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

    size_t min_bytes = 0u;
    auto add_min = [&](size_t nb) -> bool {
        size_t al = SCAR_ALIGN64(nb);
        if (al > SIZE_MAX - min_bytes) return false;
        min_bytes += al;
        return true;
    };
    if (!add_min((size_t)B * db * dk * sizeof(float)) ||
        !add_min((size_t)B * dk * sizeof(float)) ||
        !add_min((size_t)B * sizeof(uint8_t)) ||
        !add_min((size_t)B * sizeof(float))) {
        return false;
    }
    if (rl > 0u) {
        if (!add_min((size_t)B * rl * dk * sizeof(float)) ||
            !add_min((size_t)B * rl * db * sizeof(float)) ||
            !add_min((size_t)B * rl * sizeof(uint8_t)) ||
            !add_min((size_t)B * sizeof(uint32_t))) {
            return false;
        }
    }
    if (bs > 0u) {
        if (!add_min((size_t)B * bs * dk * sizeof(float)) ||
            !add_min((size_t)B * bs * dk * sizeof(float)) ||
            !add_min((size_t)B * bs * db * sizeof(float)) ||
            !add_min((size_t)B * bs * dw * sizeof(float)) ||
            !add_min((size_t)B * bs * sizeof(float)) ||
            !add_min((size_t)B * bs * sizeof(uint8_t))) {
            return false;
        }
    }
    if (state->h_origin != nullptr) {
        if (!add_min((size_t)B * dw * sizeof(float))) return false;
    }
    if (state->h_prev != nullptr) {
        if (!add_min((size_t)B * dw * sizeof(float))) return false;
    }
    if (!add_min((size_t)B * 64u * sizeof(uint8_t)) ||
        !add_min((size_t)B * sizeof(uint32_t)) ||
        !add_min((size_t)B * sizeof(uint32_t)) ||
        !add_min((size_t)B * sizeof(float)) ||
        !add_min((size_t)B * sizeof(uint32_t))) {
        return false;
    }
    if (state->total_allocated_bytes < min_bytes) {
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

    if (out_num_pulses != nullptr) {
        if (eng->d_seq_total_pulses == nullptr) {
            SCAR_CUDA_CHECK(cudaMalloc((void**)&eng->d_seq_total_pulses, sizeof(uint32_t)));
        }
        if (eng->h_fwd_pulse_pin == nullptr) {
            SCAR_CUDA_CHECK(cudaHostAlloc((void**)&eng->h_fwd_pulse_pin, sizeof(uint32_t), cudaHostAllocDefault));
        }
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_seq_total_pulses, 0, sizeof(uint32_t), eng->stream));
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
                out_num_pulses ? eng->d_seq_total_pulses : nullptr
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
            if (is_last_batch && out_num_pulses != nullptr) {
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    eng->h_fwd_pulse_pin, eng->d_seq_total_pulses, sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream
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
            if (is_last_batch && out_num_pulses != nullptr) {
                *out_num_pulses = *eng->h_fwd_pulse_pin;
            }
        }
    }

    eng->last_scache_bytes = state->total_allocated_bytes;
    return 0;
}

/* ============================================================================
 * 7. Unpruned Zero-Sync @no_grad Titan Training Step & Explicit Metrics Flush
 * ============================================================================ */

static int scar_step_e8_plastic(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* op,
    const float* d_x,
    const float* d_dy,
    int N,
    float lr_e8,
    int do_heal_atls,
    const uint32_t* d_active_rows,
    int dy_already_scaled
) {
    if (!op->is_plastic || N <= 0) return 0;
    int rc = cuda_uvv_step_local_tiled(
        &eng->e8_accum, d_x, d_dy,
        op->d_codes_u8, op->d_vor, op->d_mom_q, op->d_mom_sc_f16,
        op->d_cov_blocks, op->d_cum_cov_blocks, op->d_row_act_ema_f16,
        op->d_ta_2bit, op->d_tb_2bit, op->d_bp_f16, op->d_ap_f16,
        eng->d_signs_shared, op->d_tau_gamma, &eng->d_metrics->e8_flips_step,
        op->vernier_bits, N, (int)op->rows, (int)op->cols,
        (int)op->rank_scar, (int)op->fast_scar_rank,
        eng->step_count, lr_e8, do_heal_atls, eng->stream,
        d_active_rows, dy_already_scaled
    );
    if (rc == 0 && lr_e8 > 0.0f && op->fast_scar_rank > 0u && op->d_bp_f16 != nullptr && op->d_ap_f16 != nullptr) {
        int healed_tern = (do_heal_atls && op->rank_scar > 0u && op->d_ta_2bit != nullptr &&
                           op->d_tb_2bit != nullptr && op->vernier_bits != 0u) ? 1 : 0;
        op->fast_scar_dirty = healed_tern ? 0 : 1;
    }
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
    if (p->d_cum_cov_blocks != nullptr && (p->cols & 63u) == 0u &&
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

    /* Per-cycle saved low-rank generators & MoS routing for O(1) symplectic Cayley adjoint! */
    size_t m_maxp    = mul_sz((size_t)M, (size_t)max_P);
    size_t o_c_genf  = push_bytes(mul_sz(m_maxp, mul_sz(2ULL * (size_t)rb, (size_t)df * sizeof(float))));
    size_t o_c_genw  = push_bytes(mul_sz(m_maxp, mul_sz(2ULL * (size_t)rb, (size_t)dw * sizeof(float))));
    size_t o_c_utotf = push_bytes(mul_sz(m_maxp, mul_sz((size_t)r_tot_max + 1u, (size_t)df * sizeof(float))));
    size_t o_c_vtotf = push_bytes(mul_sz(m_maxp, mul_sz((size_t)r_tot_max + 1u, (size_t)df * sizeof(float))));
    size_t o_c_utotw = push_bytes(mul_sz(m_maxp, mul_sz((size_t)r_tot_max + 1u, (size_t)dw * sizeof(float))));
    size_t o_c_vtotw = push_bytes(mul_sz(m_maxp, mul_sz((size_t)r_tot_max + 1u, (size_t)dw * sizeof(float))));
    size_t o_c_cpf   = push_bytes(mul_sz(m_maxp, (size_t)max_in_fl * sizeof(float)));
    size_t o_c_cpw   = push_bytes(mul_sz(m_maxp, (size_t)max_in_fl * sizeof(float)));
    size_t o_c_tkgf  = push_bytes(mul_sz(m_maxp, (size_t)K * sizeof(float)));
    size_t o_c_tkgw  = push_bytes(mul_sz(m_maxp, (size_t)K * sizeof(float)));
    size_t o_c_ecntf = push_bytes(mul_sz((size_t)M, ((size_t)E + 4u) * sizeof(int32_t)));
    size_t o_c_eofff = push_bytes(mul_sz((size_t)M, ((size_t)E + 4u) * sizeof(int32_t)));
    size_t o_c_sprf  = push_bytes(mul_sz(m_maxp, (size_t)K * sizeof(int32_t)));
    size_t o_c_ecntw = push_bytes(mul_sz((size_t)M, ((size_t)E + 4u) * sizeof(int32_t)));
    size_t o_c_eoffw = push_bytes(mul_sz((size_t)M, ((size_t)E + 4u) * sizeof(int32_t)));
    size_t o_c_sprw  = push_bytes(mul_sz(m_maxp, (size_t)K * sizeof(int32_t)));

    /* Reusable cycle & adjoint buffers (including MIX_W / MIX_F exact symplectic adjoint scratch!) */
    size_t o_act_h    = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
    size_t o_act_hy   = push_bytes(mul_sz((size_t)max_P, (size_t)max_d * sizeof(float)));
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
        (int)bus_rs, (int)bus_rf, 1
    );
    uint32_t max_op_r_tot = scar_max_op_r_tot(eng);
    uint32_t max_pole_r = (V > E) ? V : E;
    if (max_pole_r < 16u) max_pole_r = 16u;
    uint32_t max_pole_c = (max_d > db) ? max_d : db;
    size_t muon_w_fl = 2ULL * (size_t)max_pole_r * (size_t)max_pole_c
                     + (size_t)((max_pole_r + 31u) / 32u) * 1025ULL + 64ULL;
    size_t o_f2_wrk   = push_bytes(mul_sz((size_t)B + (size_t)max_P + 4u, sizeof(int32_t)));
    size_t o_bus_wrk  = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    size_t o_g_rot    = push_bytes(mul_sz((size_t)max_P, (size_t)max_g_dim * sizeof(float)));
    size_t o_g_xa     = push_bytes(mul_sz((size_t)max_P, ((size_t)max_op_r_tot + 2u) * sizeof(float)));
    size_t o_muon_wrk = push_bytes(mul_sz(muon_w_fl, sizeof(float)));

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
    float*    d_muon_wrk = (float*)(void*)(p + o_muon_wrk);

    /* Zero step accumulators asynchronously on eng->stream (0 host syncs!) */
    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_metrics, 0, sizeof(ScarDeviceMetricsRaw), eng->stream));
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
        V, &eng->d_grad_hscalars[5], (float*)(void*)(p + o_logits)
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
            d_psurp, d_phw, eng->value_pole.d_poles, d_poff, nullptr, B, dw, 0, eng->stream,
            eng->value_pole.d_grad
        );
        if (rc != 0) return rc;
    }

    /* 3. SCache O(1) Forward (+ optional ProperTime SO(2); Online RRR runs post-Step 8 BUG-10!) */
    int qkv_rs = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.rank_scar : (int)eng->cfg.scar_rank;
    int qkv_rf = eng->bus_qkv.d_codes_u8 ? (int)eng->bus_qkv.fast_scar_rank : (int)eng->cfg.fast_scar_rank;
    int tc_rs  = eng->tri_compass.d_codes_u8 ? (int)eng->tri_compass.rank_scar : (int)eng->cfg.scar_rank;
    int tc_rf  = eng->tri_compass.d_codes_u8 ? (int)eng->tri_compass.fast_scar_rank : (int)eng->cfg.fast_scar_rank;
    rc = cuda_scache_bus_full_fwd_bwd(
        state, eng->has_uscar ? &eng->uscar_mirror : nullptr, nullptr,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, eng->bus_qkv.d_vor, eng->bus_qkv.vernier_bits,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, eng->bus_qkv.d_bp_f16, eng->bus_qkv.d_ap_f16,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        eng->tri_compass.d_codes_u8, eng->tri_compass.d_vor,
        eng->tri_compass.d_ta_2bit, eng->tri_compass.d_tb_2bit, eng->tri_compass.d_bp_f16, eng->tri_compass.d_ap_f16,
        eng->d_signs_shared, eng->tri_compass.d_tau_gamma, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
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

    /* 4. Zero-Sync Macro-Cycles 0 .. M-1 (0 host D2H syncs!) */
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

    for (uint32_t m = 0; m < M; ++m) {
        int tier = (m == 0u) ? 1 : 0;
        const int32_t* act_idx = (m == 0u) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        float*   m_genf  = (float*)(void*)(p + o_c_genf)  + (size_t)m * max_P * (2u * rb * df);
        float*   m_genw  = (float*)(void*)(p + o_c_genw)  + (size_t)m * max_P * (2u * rb * dw);
        float*   m_utotf = (float*)(void*)(p + o_c_utotf) + (size_t)m * max_P * (r_tot_max + 1u) * df;
        float*   m_vtotf = (float*)(void*)(p + o_c_vtotf) + (size_t)m * max_P * (r_tot_max + 1u) * df;
        float*   m_utotw = (float*)(void*)(p + o_c_utotw) + (size_t)m * max_P * (r_tot_max + 1u) * dw;
        float*   m_vtotw = (float*)(void*)(p + o_c_vtotw) + (size_t)m * max_P * (r_tot_max + 1u) * dw;
        float*   m_cpf   = (float*)(void*)(p + o_c_cpf)   + (size_t)m * max_P * max_in_fl;
        float*   m_cpw   = (float*)(void*)(p + o_c_cpw)   + (size_t)m * max_P * max_in_fl;
        float*   m_tkgf  = (float*)(void*)(p + o_c_tkgf)  + (size_t)m * max_P * K;
        float*   m_tkgw  = (float*)(void*)(p + o_c_tkgw)  + (size_t)m * max_P * K;
        int32_t* m_ecntf = (int32_t*)(void*)(p + o_c_ecntf) + (size_t)m * (E + 4u);
        int32_t* m_eofff = (int32_t*)(void*)(p + o_c_eofff) + (size_t)m * (E + 4u);
        int32_t* m_sprf  = (int32_t*)(void*)(p + o_c_sprf)  + (size_t)m * max_P * K;
        int32_t* m_ecntw = (int32_t*)(void*)(p + o_c_ecntw) + (size_t)m * (E + 4u);
        int32_t* m_eoffw = (int32_t*)(void*)(p + o_c_eoffw) + (size_t)m * (E + 4u);
        int32_t* m_sprw  = (int32_t*)(void*)(p + o_c_sprw)  + (size_t)m * max_P * K;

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
            m_cpf, cy->flow_f.d_codes_u8, cy->flow_f.d_vor, cy->flow_f.vernier_bits,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, cy->flow_f.d_bp_f16, cy->flow_f.d_ap_f16,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            m_genf, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, (int)cy->flow_f.fast_scar_rank, eng->stream, &d_cnts[tier]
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
            m_cpw, cy->flow_w.d_codes_u8, cy->flow_w.d_vor, cy->flow_w.vernier_bits,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, cy->flow_w.d_bp_f16, cy->flow_w.d_ap_f16,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            m_genw, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, (int)cy->flow_w.fast_scar_rank, eng->stream, &d_cnts[tier]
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
                cy->mix_w.d_codes_u8, cy->mix_w.d_vor, cy->mix_w.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen_tmp,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier]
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
                cy->mix_f.d_codes_u8, cy->mix_f.d_vor, cy->mix_f.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f, 0, d_act_hy, d_act_cp, d_gen_tmp,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier]
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(
                act_idx, d_cnts, tier, d_act_hy, d_phf, df, 0
            );
        }
    }

    /* 5. SphericalCapSimplexHead + Arbitrary-V Tsallis-1.5 + 0x00 Vacuum + P1 Contrastive Pull-Push */
    float* d_hfb     = (float*)(void*)(p + o_hfb);
    float* d_logits  = (float*)(void*)(p + o_logits);
    float* d_glogits = (float*)(void*)(p + o_glogits);
    float* d_wsup    = (float*)(void*)(p + o_wsup);
    float* d_m8      = (float*)(void*)(p + o_m8);

    scar_simplex_head_logits_fwd_kernel<<<max_P, 256, 0, eng->stream>>>(
        d_phf, d_hf_raw, d_phw, d_pbus, d_b2p,
        eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
        eng->out_bus_anchors.d_poles, eng->d_head_scalars,
        d_hfb, d_logits, d_wsup, max_P, V, df, dw, db, d_m8
    );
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
        (eng->cfg.enable_p1_contrastive != 0u) ? 1 : 0, eng->stream, d_m8
    );
    if (rc != 0) return rc;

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

        float* f3d_pts   = eng->d_flow3d_ws;
        float* f3d_vin   = f3d_pts   + (size_t)kMaxF3dPts * 3u;
        float* f3d_vo    = f3d_vin   + (size_t)kMaxF3dPts * in_vel;
        float* f3d_gv    = f3d_vo    + (size_t)kMaxF3dPts * 64u;
        float* f3d_dx    = f3d_gv    + (size_t)kMaxF3dPts * 64u;
        float* f3d_rot   = f3d_dx    + (size_t)kMaxF3dPts * in_vel;
        float* f3d_xa    = f3d_rot   + (size_t)kMaxF3dPts * in_vel;
        float* f3d_zw    = f3d_xa    + (size_t)kMaxF3dPts * 4u;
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
        for (uint32_t st = 0u; st < f3d_steps; ++st) {
            scar_point_flow3d_build_vel_in_kernel<<<n_pts, 128u, 0, eng->stream>>>(
                f3d_zw, f3d_pts, f3d_vin, n_pts, pts_per_grp, dw, st, f3d_steps
            );
            rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                f3d_vin, eng->point3d_vel.d_codes_u8, eng->point3d_vel.d_vor, eng->point3d_vel.vernier_bits,
                nullptr, nullptr, nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, 0.0f, f3d_vo, f3d_rot, f3d_xa,
                (int)n_pts, 64, (int)in_vel, 0, 0, eng->stream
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
            f3d_gv, eng->point3d_vel.d_codes_u8, eng->point3d_vel.d_vor, eng->point3d_vel.vernier_bits,
            nullptr, nullptr, nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
            eng->point3d_vel.init_tau, 0.0f, f3d_dx, f3d_rot, f3d_xa,
            (int)n_pts, 64, (int)in_vel, 0, 0, eng->stream
        );
        if (rc != 0) return rc;

        rc = scar_step_e8_plastic(eng, &eng->point3d_vel, f3d_vin, f3d_gv, (int)n_pts, 0.05f * lr_e8, 0, nullptr, 0);
        if (rc != 0) return rc;

        rc = scar_launch_point_flow3d_train_pullback(
            f3d_dx, f3d_gcen, f3d_wc, f3d_zw, f3d_invz, eng->d_point3d_poles, d_poff,
            f3d_gpole, d_g_phw, B, B_f3d, n_pts, pts_per_grp, dw, eng->stream
        );
        if (rc != 0) return rc;
        rc = cuda_riemannian_muon_2d_step(
            eng->d_point3d_poles, f3d_gpole, f3d_vpole, nullptr,
            16, (int)dw, lr_pole, 0.90f, 5, eng->stream, d_muon_wrk, muon_w_fl
        );
        if (rc != 0) return rc;
    }

    /* 7. Analytical Reverse Symplectic Macro-Cycles (O(1) State Inversion + UVV + Rational C^1 MoS!) */
    for (int m = (int)M - 1; m >= 0; --m) {
        int tier = (m == 0) ? 1 : 0;
        const int32_t* act_idx = (m == 0) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        float*   m_genf  = (float*)(void*)(p + o_c_genf)  + (size_t)m * max_P * (2u * rb * df);
        float*   m_genw  = (float*)(void*)(p + o_c_genw)  + (size_t)m * max_P * (2u * rb * dw);
        float*   m_utotf = (float*)(void*)(p + o_c_utotf) + (size_t)m * max_P * (r_tot_max + 1u) * df;
        float*   m_vtotf = (float*)(void*)(p + o_c_vtotf) + (size_t)m * max_P * (r_tot_max + 1u) * df;
        float*   m_utotw = (float*)(void*)(p + o_c_utotw) + (size_t)m * max_P * (r_tot_max + 1u) * dw;
        float*   m_vtotw = (float*)(void*)(p + o_c_vtotw) + (size_t)m * max_P * (r_tot_max + 1u) * dw;
        float*   m_cpf   = (float*)(void*)(p + o_c_cpf)   + (size_t)m * max_P * max_in_fl;
        float*   m_cpw   = (float*)(void*)(p + o_c_cpw)   + (size_t)m * max_P * max_in_fl;
        float*   m_tkgf  = (float*)(void*)(p + o_c_tkgf)  + (size_t)m * max_P * K;
        float*   m_tkgw  = (float*)(void*)(p + o_c_tkgw)  + (size_t)m * max_P * K;
        int32_t* m_ecntf = (int32_t*)(void*)(p + o_c_ecntf) + (size_t)m * (E + 4u);
        int32_t* m_eofff = (int32_t*)(void*)(p + o_c_eofff) + (size_t)m * (E + 4u);
        int32_t* m_sprf  = (int32_t*)(void*)(p + o_c_sprf)  + (size_t)m * max_P * K;
        int32_t* m_ecntw = (int32_t*)(void*)(p + o_c_ecntw) + (size_t)m * (E + 4u);
        int32_t* m_eoffw = (int32_t*)(void*)(p + o_c_eoffw) + (size_t)m * (E + 4u);
        int32_t* m_sprw  = (int32_t*)(void*)(p + o_c_sprw)  + (size_t)m * max_P * K;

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
                cy->mix_f.d_codes_u8, cy->mix_f.d_vor, cy->mix_f.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_f.d_tau_gamma, cy->mix_f.init_tau,
                0.20f,
                d_act_hy, d_mix_ghp, d_mix_ghc, d_mix_gbp,
                d_mix_xcat, d_gen_tmp, d_mix_sgen, d_act_cp,
                (int)max_P, (int)df, (int)dw, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier]
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy,  d_phf,    df, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghp, d_g_phf,  df, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghc, d_g_phw,  dw, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_gbp, d_g_pbus, db, 1);
            rc = scar_step_e8_plastic(eng, &cy->mix_f, d_mix_xcat, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1);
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
                cy->mix_w.d_codes_u8, cy->mix_w.d_vor, cy->mix_w.vernier_bits,
                eng->d_signs_shared, nullptr, cy->mix_w.d_tau_gamma, cy->mix_w.init_tau,
                0.20f,
                d_act_hy, d_mix_ghp, d_mix_ghc, d_mix_gbp,
                d_mix_xcat, d_gen_tmp, d_mix_sgen, d_act_cp,
                (int)max_P, (int)dw, (int)df, (int)db, eng->stream,
                d_g_rot, d_g_xa, &d_cnts[tier]
            );
            if (rc != 0) return rc;
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_act_hy,  d_phw,    dw, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghp, d_g_phw,  dw, 0);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_ghc, d_g_phf,  df, 1);
            scar_cycle_scatter_active_kernel<<<max_P, 128, 0, eng->stream>>>(act_idx, d_cnts, tier, d_mix_gbp, d_g_pbus, db, 1);
            rc = scar_step_e8_plastic(eng, &cy->mix_w, d_mix_xcat, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1);
            if (rc != 0) return rc;
        }

        /* 7b. Symplectic Cayley Adjoint on FLOW_W + Rational C^1 2-Bit MoS_W + UVV */
        int has_mw = (cy->mos_w.num_experts > 0u && cy->mos_w.mos_rank > 0u && K > 0u) ? 1 : 0;
        uint32_t r_mw = has_mw ? (K * cy->mos_w.mos_rank) : 0u;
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
                eng->stream, nullptr, nullptr, nullptr, step_seed_w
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
            d_gen_tmp, cy->flow_w.d_codes_u8, cy->flow_w.d_vor, cy->flow_w.vernier_bits,
            cy->flow_w.d_ta_2bit, cy->flow_w.d_tb_2bit, cy->flow_w.d_bp_f16, cy->flow_w.d_ap_f16,
            eng->d_signs_shared, cy->flow_w.d_tau_gamma, cy->flow_w.init_tau, cy->flow_w.init_gamma,
            d_act_cp, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_w.rows, (int)cy->flow_w.cols,
            (int)cy->flow_w.rank_scar, (int)cy->flow_w.fast_scar_rank, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_dx_flow_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_cp, d_g_phf, d_g_pbus, df, db, cy->flow_w.cols
        );
        rc = scar_step_e8_plastic(eng, &cy->flow_w, m_cpw, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1);
        if (rc != 0) return rc;

        /* 7c. Symplectic Cayley Adjoint on FLOW_F + Rational C^1 2-Bit MoS_F + UVV */
        int has_mf = (cy->mos_f.num_experts > 0u && cy->mos_f.mos_rank > 0u && K > 0u) ? 1 : 0;
        uint32_t r_mf = has_mf ? (K * cy->mos_f.mos_rank) : 0u;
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
                eng->stream, nullptr, nullptr, nullptr, step_seed_f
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
            d_gen_tmp, cy->flow_f.d_codes_u8, cy->flow_f.d_vor, cy->flow_f.vernier_bits,
            cy->flow_f.d_ta_2bit, cy->flow_f.d_tb_2bit, cy->flow_f.d_bp_f16, cy->flow_f.d_ap_f16,
            eng->d_signs_shared, cy->flow_f.d_tau_gamma, cy->flow_f.init_tau, cy->flow_f.init_gamma,
            d_act_cp, d_g_rot, d_g_xa, (int)max_P, (int)cy->flow_f.rows, (int)cy->flow_f.cols,
            (int)cy->flow_f.rank_scar, (int)cy->flow_f.fast_scar_rank, eng->stream, &d_cnts[tier]
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_dx_flow_kernel<<<max_P, 128, 0, eng->stream>>>(
            act_idx, d_cnts, tier, d_act_cp, d_g_phw, d_g_pbus, dw, db, cy->flow_f.cols
        );
        rc = scar_step_e8_plastic(eng, &cy->flow_f, m_cpf, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1);
        if (rc != 0) return rc;
    }

    /* Exact O(1) inverse of optional Planar SO(2) ProperTime phase (-ang on d_phf & d_g_phf) BEFORE BUS_QKV_E8 backward! */
    if (eng->cfg.enable_proper_time_phase != 0u) {
        rc = cuda_proper_time_so2_rotate_pulses(
            d_phf, d_g_phf, d_prop_tp, d_tpul, max_P, df, -1.0f, eng->stream
        );
        if (rc != 0) return rc;
    }

    /* 8. Reverse SCache O(1) WY-64 Adjoint + Optional Connected Tri-Compass Adjoint + Exact UVV/L8 Bus Plasticity! */
    float* d_tc_in = (float*)(void*)(p + o_tc_in);
    float* d_tc_g  = (float*)(void*)(p + o_tc_g);
    rc = cuda_scache_bus_full_fwd_bwd(
        &snap_st, eng->has_uscar ? &eng->uscar_mirror : nullptr, &eng->e8_accum,
        d_phf, d_phw, d_psurp, d_poff, d_tpul,
        eng->bus_qkv.d_codes_u8, eng->bus_qkv.d_vor, eng->bus_qkv.vernier_bits,
        eng->bus_qkv.d_ta_2bit, eng->bus_qkv.d_tb_2bit, eng->bus_qkv.d_bp_f16, eng->bus_qkv.d_ap_f16,
        eng->d_signs_shared, eng->bus_qkv.d_tau_gamma, eng->bus_qkv.init_tau, eng->bus_qkv.init_gamma,
        eng->tri_compass.d_codes_u8, eng->tri_compass.d_vor,
        eng->tri_compass.d_ta_2bit, eng->tri_compass.d_tb_2bit, eng->tri_compass.d_bp_f16, eng->tri_compass.d_ap_f16,
        eng->d_signs_shared, eng->tri_compass.d_tau_gamma, eng->tri_compass.init_tau, eng->tri_compass.init_gamma,
        eng->d_golden_u_lang, eng->d_behrens_scharf, eng->d_head_scalars,
        0.0f, eng->cfg.wy_chunk_size, qkv_rs, qkv_rf, 1,
        d_pbus, d_g_pbus, d_g_phf, d_g_phw, d_bus_wrk, bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        d_act_cp, d_gen_tmp, d_tc_in, d_tc_g, eng->d_grad_hscalars,
        0, nullptr, nullptr,
        tc_rs, tc_rf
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

    rc = scar_step_e8_plastic(eng, &eng->bus_qkv, d_act_cp, d_gen_tmp, (int)max_P, lr_e8, do_heal_atls, d_tpul, 1);
    if (rc != 0) return rc;
    if (eng->cfg.lean_mode == 0u && eng->tri_compass.is_plastic && eng->tri_compass.d_codes_u8 != nullptr) {
        rc = scar_step_e8_plastic(eng, &eng->tri_compass, d_tc_in, d_tc_g, (int)max_P, lr_e8, do_heal_atls, d_tpul, 1);
        if (rc != 0) return rc;
    }

    /* 9. Reverse GoldenSlice Pullback + Reverse F2 CSR Scatter -> Byte Poles & Wave Weights */
    if (eng->d_golden_u_lang != nullptr) {
        scar_golden_slice_hw_bwd_kernel<<<max_P, 128u, 0, eng->stream>>>(
            d_g_phw, d_phw, d_phw_gs, d_phw_raw, eng->d_golden_u_lang, d_tpul, dw
        );
    }
    float* d_b_ghf = (float*)(void*)(p + o_b_ghf);
    float* d_b_ghw = (float*)(void*)(p + o_b_ghw);
    rc = cuda_frontend_f2_csr_bwd(
        d_bytes, d_prev_rb, d_prev_rl,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles, eng->d_head_scalars,
        d_hf_raw, d_hw_raw, d_brk_bt, d_b2p, d_tpul,
        d_g_phf, d_g_phw, d_g_hfraw, nullptr,
        eng->byte_form_poles.d_grad, eng->byte_world_poles.d_grad, eng->d_grad_hscalars + 6,
        d_b_ghf, d_b_ghw,
        B, T, df, dw, eng->cfg.f2_max_patch_bytes, eng->stream,
        d_prev_sr, d_prev_pl, V
    );
    if (rc != 0) return rc;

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

    /* 11. Finalize Device-Side Telemetry (0 D2H syncs when sync_metrics_to_host == 0!) */
    eng->last_scache_bytes = state->total_allocated_bytes;
    scar_finalize_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
        eng->d_metrics, d_cnts, state->rrr_drain_count, B, T, state->total_allocated_bytes
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    if (lr_e8 > 0.0f || lr_pole > 0.0f) {
        eng->step_count += 1ULL;
    }

    if (sync_metrics_to_host) {
        SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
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

    float* f3d_pts = eng->d_flow3d_ws;
    float* f3d_vin = f3d_pts + (size_t)kMaxF3dPts * 3u;
    float* f3d_vo  = f3d_vin + (size_t)kMaxF3dPts * in_vel;
    float* f3d_gv  = f3d_vo  + (size_t)kMaxF3dPts * 64u;
    float* f3d_dx  = f3d_gv  + (size_t)kMaxF3dPts * 64u;
    float* f3d_rot = f3d_dx  + (size_t)kMaxF3dPts * in_vel;
    float* f3d_xa  = f3d_rot + (size_t)kMaxF3dPts * in_vel;
    float* f3d_zin = f3d_xa  + (size_t)kMaxF3dPts * 4u;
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
                f3d_vin, eng->point3d_vel.d_codes_u8, eng->point3d_vel.d_vor, eng->point3d_vel.vernier_bits,
                nullptr, nullptr, nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, 0.0f, f3d_vo, f3d_rot, f3d_xa,
                (int)n_cur, 64, (int)in_vel, 0, 0, eng->stream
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

/* Device helper: evaluate causal 7-tap F2 wave + read-only SCache recall + readout logits
 * Zero generic __shared__ pointer arguments (last7_packed & max_ring_cos passed by value)! */
SCAR_DEV float scar_dev_ghost_step_eval(
    uint64_t last7_packed,              /* last up-to-7 context bytes packed in bytes 0..6 */
    uint32_t ctx_len,                   /* <= 64 */
    const float* d_byte_form,           /* [V, df] */
    const float* d_byte_world,          /* [V, dw] */
    const float* d_golden_u_lang,       /* [8, dw] or NULL */
    const float* d_out_form,            /* [V, df] */
    const float* d_out_world,           /* [V, dw] */
    const float* d_out_bus,             /* [V, db] */
    const float* d_head_scalars,        /* [16] */
    const float* d_w_fast_ro,           /* [db, dk] read-only from ScarBusStateO1! */
    const float* d_ring_keys_ro,        /* [rl, dk] read-only */
    const float* d_ring_vals_ro,        /* [rl, db] read-only */
    const uint8_t* d_ring_valid_ro,     /* [rl] read-only */
    const float* d_virt_k,              /* [s_cur, dk] virtual rank-s keys */
    const float* d_virt_v,              /* [s_cur, db] virtual rank-s vals */
    uint32_t s_cur,
    uint32_t rl,
    uint32_t G,
    uint32_t V, uint32_t df, uint32_t dw, uint32_t db, uint32_t dk,
    float* g_hf,                        /* [df] per-block global scratch */
    float* g_hw,                        /* [dw] per-block global scratch */
    float* g_bus,                       /* [db] per-block global scratch */
    float* g_rw_loc,                    /* [max(1, rl)] per-block global scratch */
    float* d_logits_row,                /* [V] global scratch */
    uint32_t enable_proper_time_phase,
    const float* d_proper_time_ro,
    uint32_t proper_time_step
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ double sd_gs_red[4];
    __shared__ float s_wng[7];
    if (tid < 7) s_wng[tid] = scar_dev_sanitize(d_head_scalars[6 + tid]);
    __syncthreads();

    /* 1. 7-tap causal F2 wave stem */
    double fn2 = 0.0, wn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double acc = 0.0;
        #pragma unroll 1
        for (int j = 0; j < 7; ++j) {
            if ((uint32_t)j < ctx_len) {
                uint32_t bv = ((uint32_t)((last7_packed >> (j * 8)) & 0xFFULL)) % V;
                uint32_t rcol = (d & ~63u) + ((d - (uint32_t)(j * 5)) & 63u);
                acc += (double)s_wng[j] * (double)scar_dev_sanitize(d_byte_form[(size_t)bv * df + rcol]);
            }
        }
        fn2 += acc * acc;
    }
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double acc = 0.0;
        #pragma unroll 1
        for (int j = 0; j < 7; ++j) {
            if ((uint32_t)j < ctx_len) {
                uint32_t bv = ((uint32_t)((last7_packed >> (j * 8)) & 0xFFULL)) % V;
                uint32_t rcol = (d & ~63u) + ((d - (uint32_t)(j * 7)) & 63u);
                acc += (double)s_wng[j] * (double)scar_dev_sanitize(d_byte_world[(size_t)bv * dw + rcol]);
            }
        }
        wn2 += acc * acc;
    }
    fn2 = scar_warp_reduce_sum_f64(fn2); if (lane == 0) sd_gs_red[warp] = fn2; __syncthreads();
    double inv_f = ((sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3])) : 0.0; __syncthreads();
    wn2 = scar_warp_reduce_sum_f64(wn2); if (lane == 0) sd_gs_red[warp] = wn2; __syncthreads();
    double inv_w = ((sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3]) > 1e-300)
        ? (1.0 / sqrt(sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3])) : 0.0; __syncthreads();

    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double acc = 0.0;
        #pragma unroll 1
        for (int j = 0; j < 7; ++j) {
            if ((uint32_t)j < ctx_len) {
                uint32_t bv = ((uint32_t)((last7_packed >> (j * 8)) & 0xFFULL)) % V;
                uint32_t rcol = (d & ~63u) + ((d - (uint32_t)(j * 5)) & 63u);
                acc += (double)s_wng[j] * (double)scar_dev_sanitize(d_byte_form[(size_t)bv * df + rcol]);
            }
        }
        g_hf[d] = scar_dev_clamp_f64_to_f32(acc * inv_f);
    }
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double acc = 0.0;
        #pragma unroll 1
        for (int j = 0; j < 7; ++j) {
            if ((uint32_t)j < ctx_len) {
                uint32_t bv = ((uint32_t)((last7_packed >> (j * 8)) & 0xFFULL)) % V;
                uint32_t rcol = (d & ~63u) + ((d - (uint32_t)(j * 7)) & 63u);
                acc += (double)s_wng[j] * (double)scar_dev_sanitize(d_byte_world[(size_t)bv * dw + rcol]);
            }
        }
        g_hw[d] = scar_dev_clamp_f64_to_f32(acc * inv_w);
    }
    for (uint32_t r = (uint32_t)tid; r < rl; r += 128u) g_rw_loc[r] = 0.0f;
    __syncthreads();

    /* Mandatory GoldenSlice language-nullspace projection P_perp_lang on virtual g_hw */
    if (d_golden_u_lang != nullptr) {
        __shared__ float s_proj8[8];
        #pragma unroll 1
        for (int l = 0; l < 8; ++l) {
            const float* ul = d_golden_u_lang + (size_t)l * dw;
            double dp = 0.0;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                dp += (double)g_hw[d] * (double)scar_dev_sanitize(ul[d]);
            }
            dp = scar_warp_reduce_sum_f64(dp);
            if (lane == 0) sd_gs_red[warp] = dp;
            __syncthreads();
            if (tid == 0) s_proj8[l] = scar_dev_clamp_f64_to_f32(sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3]);
            __syncthreads();
        }
        double gs_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs = (double)g_hw[d];
            for (int l = 0; l < 8; ++l) {
                gs -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
            }
            gs_n2 += gs * gs;
        }
        gs_n2 = scar_warp_reduce_sum_f64(gs_n2);
        if (lane == 0) sd_gs_red[warp] = gs_n2;
        __syncthreads();
        double gs_tot = sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3];
        double inv_gs = (gs_tot > 1e-24) ? (1.0 / sqrt(gs_tot)) : 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gs = (double)g_hw[d];
            for (int l = 0; l < 8; ++l) {
                gs -= (double)s_proj8[l] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)l * dw + d]);
            }
            g_hw[d] = scar_dev_clamp_f64_to_f32(gs * inv_gs);
        }
        __syncthreads();
    }

    /* 2. Read-only query against ScarBusStateO1.w_fast + ring + virtual rank-s delta */
    __shared__ float s_rcos_max;
    if (tid == 0) s_rcos_max = -1.0f;
    __syncthreads();

    __shared__ float s_vw_loc[16];
    #pragma unroll 1
    for (uint32_t r = 0u; r < rl; ++r) {
        if (!d_ring_valid_ro || !d_ring_valid_ro[r]) {
            continue;
        }
        double dp = 0.0, rk_n2 = 0.0;
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
            double rkv = (double)scar_dev_sanitize(d_ring_keys_ro[(size_t)r * dk + k]);
            dp    += (double)g_hw[k % dw] * rkv;
            rk_n2 += rkv * rkv;
        }
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_gs_red[warp] = dp; __syncthreads();
        double dp_tot = sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3]; __syncthreads();
        rk_n2 = scar_warp_reduce_sum_f64(rk_n2); if (lane == 0) sd_gs_red[warp] = rk_n2; __syncthreads();
        if (tid == 0) {
            double n2_tot = sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3];
            float cs = (n2_tot > 4.0)
                ? scar_dev_clamp_f64_to_f32(dp_tot / sqrt(n2_tot))
                : scar_dev_clamp_f64_to_f32(dp_tot);
            if (cs > s_rcos_max) s_rcos_max = cs;
            g_rw_loc[r] = scar_c1_cap_resonance(cs, 0.20f);
        }
        __syncthreads();
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t t = 0u; t < s_cur && t < 16u; ++t) {
        double dp = 0.0;
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
            dp += (double)g_hw[k % dw] * (double)scar_dev_sanitize(d_virt_k[(size_t)t * dk + k]);
        }
        dp = scar_warp_reduce_sum_f64(dp); if (lane == 0) sd_gs_red[warp] = dp; __syncthreads();
        if (tid == 0) s_vw_loc[t] = scar_dev_clamp_f64_to_f32(0.35 * (sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3]));
        __syncthreads();
    }
    float max_ring_cos_out = s_rcos_max;
    __syncthreads();

    float tier_w0 = scar_dev_sanitize(d_head_scalars[13]);
    float tier_w1 = scar_dev_sanitize(d_head_scalars[14]);
    uint32_t g_use = (G > 0u && (db % G) == 0u) ? G : 1u;
    uint32_t d_sub = db / g_use;
    double bn2 = 0.0;
    for (uint32_t b_ch = (uint32_t)tid; b_ch < db; b_ch += 128u) {
        double wf_v = 0.0;
        if (d_w_fast_ro) {
            uint32_t gs = scar_wy_subspace_row_from_channel(db, g_use, d_sub, b_ch);
            const float* wf_row = d_w_fast_ro + (size_t)gs * dk;
            for (uint32_t k = 0u; k < dk; ++k) wf_v += (double)scar_dev_sanitize(wf_row[k]) * (double)g_hw[k % dw];
        }
        for (uint32_t t = 0u; t < s_cur && t < 16u; ++t) {
            wf_v += (double)s_vw_loc[t] * (double)scar_dev_sanitize(d_virt_v[(size_t)t * db + b_ch]);
        }
        double rg_v = 0.0, rg_ws = 0.0;
        for (uint32_t r = 0u; r < rl; ++r) {
            if (g_rw_loc[r] > 0.0f) {
                rg_v  += (double)g_rw_loc[r] * (double)scar_dev_sanitize(d_ring_vals_ro[(size_t)r * db + b_ch]);
                rg_ws += (double)g_rw_loc[r];
            }
        }
        if (rg_ws > 1e-6) rg_v /= rg_ws;
        double rv_d = ((tier_w0 != 0.0f) ? ((double)tier_w0 * wf_v) : 0.0) +
                      ((tier_w1 != 0.0f) ? ((double)tier_w1 * rg_v) : 0.0);
        float rv = scar_dev_clamp_f64_to_f32(rv_d);
        g_bus[b_ch] = rv;
        bn2 += (double)rv * (double)rv;
    }
    bn2 = scar_warp_reduce_sum_f64(bn2); if (lane == 0) sd_gs_red[warp] = bn2; __syncthreads();
    float sat = (float)(1.0 / sqrt(1.0 + (sd_gs_red[0] + sd_gs_red[1] + sd_gs_red[2] + sd_gs_red[3])));
    for (uint32_t b_ch = (uint32_t)tid; b_ch < db; b_ch += 128u) g_bus[b_ch] *= sat;
    __syncthreads();

    /* Optional Block-64 Planar SO(2) ProperTime phase rotation on g_hf */
    if (enable_proper_time_phase != 0u) {
        float pt0 = d_proper_time_ro ? fminf(1e6f, fmaxf(-1e6f, scar_dev_sanitize(d_proper_time_ro[0]))) : 0.0f;
        float prop_t = fminf(1e6f, fmaxf(-1e6f, scar_dev_sanitize(pt0 + (float)proper_time_step * 0.50f)));
        uint32_t half_pairs = df >> 1u;
        for (uint32_t idx = (uint32_t)tid; idx < half_pairs; idx += 128u) {
            uint32_t b64 = (idx >> 5u) << 6u;
            uint32_t k   = idx & 31u;
            float ang = prop_t * scar_proper_time_inv_freq(k, 64u);
            float c_ang = cosf(ang);
            float s_ang = sinf(ang);
            float x0 = g_hf[b64 + k];
            float x1 = g_hf[b64 + 32u + k];
            g_hf[b64 + k]       = x0 * c_ang - x1 * s_ang;
            g_hf[b64 + 32u + k] = x0 * s_ang + x1 * c_ang;
        }
        __syncthreads();
    }

    /* 3. SphericalCapSimplexHead readout logits (with epistemic top-8 cap_gain modulation V4-03!) */
    float mix_w0 = scar_dev_sanitize(d_head_scalars[0]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[1]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[2]);
    float h_temp = scar_dev_sanitize(d_head_scalars[3]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[4]);
    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        const float* af = d_out_form  + (size_t)v * df;
        const float* aw = d_out_world + (size_t)v * dw;
        const float* ab = d_out_bus   + (size_t)v * db;
        double cf_d = 0.0, cw_d = 0.0, cb_d = 0.0;
        for (uint32_t d = 0u; d < df; ++d) cf_d += (double)g_hf[d]  * (double)scar_dev_sanitize(af[d]);
        for (uint32_t d = 0u; d < dw; ++d) cw_d += (double)g_hw[d]  * (double)scar_dev_sanitize(aw[d]);
        for (uint32_t d = 0u; d < db; ++d) cb_d += (double)g_bus[d] * (double)scar_dev_sanitize(ab[d]);
        double mix_sum_d = (double)mix_w0 * cf_d + (double)mix_w1 * cw_d + (double)mix_w2 * cb_d;
        d_logits_row[v] = scar_dev_clamp_f64_to_f32(mix_sum_d);
    }
    __syncthreads();
    __shared__ float s_top8[8];
    if (tid == 0) {
        float m8 = 0.0f;
        if (V > 1u) {
            uint32_t k_cap = (V < 8u) ? V : 8u;
            for (uint32_t j = 0u; j < k_cap; ++j) s_top8[j] = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t v = 0u; v < V; ++v) {
                float cv = scar_dev_sanitize(d_logits_row[v]);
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
        sd_gs_red[0] = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, nullptr, nullptr);
    }
    __syncthreads();
    double ghost_teff = sd_gs_red[0];
    __syncthreads();
    for (uint32_t v = (uint32_t)tid; v < V; v += 128u) {
        d_logits_row[v] = scar_dev_clamp_f64_to_f32(ghost_teff * (double)d_logits_row[v]);
    }
    __syncthreads();
    return max_ring_cos_out;
}

__global__ void scar_ghost_jump_seed_topk_kernel(
    const uint8_t* __restrict__ d_recent_bytes,
    const uint32_t* __restrict__ d_recent_len,
    const uint8_t* __restrict__ d_prefix_bytes,
    uint32_t prefix_len,
    const float* __restrict__ d_byte_form,
    const float* __restrict__ d_byte_world,
    const float* __restrict__ d_golden_u_lang,
    const float* __restrict__ d_out_form,
    const float* __restrict__ d_out_world,
    const float* __restrict__ d_out_bus,
    const float* __restrict__ d_head_scalars,
    const float* __restrict__ d_w_fast_ro,
    const float* __restrict__ d_ring_keys_ro,
    const float* __restrict__ d_ring_vals_ro,
    const uint8_t* __restrict__ d_ring_valid_ro,
    float* __restrict__ g_hf,                   /* [df] */
    float* __restrict__ g_hw,                   /* [dw] */
    float* __restrict__ g_bus,                  /* [db] */
    float* __restrict__ g_rw_loc,               /* [max(1, rl)] */
    float* __restrict__ d_logits_scratch,       /* [V] */
    float* __restrict__ d_probs_scratch,        /* [V] */
    uint8_t* __restrict__ d_ctx_ring_out,       /* [64] */
    uint32_t* __restrict__ d_ctx_len_out,       /* [1] */
    uint8_t* __restrict__ d_seed_bytes_out,     /* [K_br] */
    float* __restrict__ d_seed_scores_out,      /* [K_br] */
    float anti_loop_penalty,
    uint32_t K_br,
    uint32_t rl,
    uint32_t G,
    uint32_t V, uint32_t df, uint32_t dw, uint32_t db, uint32_t dk,
    uint32_t enable_proper_time_phase,
    const float* __restrict__ d_proper_time_ro
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ uint8_t s_ctx[64];
    __shared__ uint32_t s_clen;

    if (tid == 0) {
        uint32_t rlen = d_recent_len ? d_recent_len[0] : 0u;
        if (rlen > 64u) rlen = 64u;
        uint32_t tot = rlen + prefix_len;
        uint32_t keep = (tot <= 64u) ? tot : 64u;
        uint32_t skip = tot - keep;
        for (uint32_t i = 0u; i < keep; ++i) {
            uint32_t src_i = skip + i;
            s_ctx[i] = (src_i < rlen) ? d_recent_bytes[src_i] : d_prefix_bytes[src_i - rlen];
        }
        if (keep == 0u) { s_ctx[0] = 32u; keep = 1u; }
        s_clen = keep;
        d_ctx_len_out[0] = keep;
        for (uint32_t i = 0u; i < keep; ++i) d_ctx_ring_out[i] = s_ctx[i];
    }
    __syncthreads();

    uint64_t last7_init = 0ULL;
    for (uint32_t j = 0u; j < 7u && j < s_clen; ++j) {
        last7_init |= ((uint64_t)s_ctx[s_clen - 1u - j]) << (j * 8u);
    }
    (void)scar_dev_ghost_step_eval(
        last7_init, s_clen, d_byte_form, d_byte_world, d_golden_u_lang,
        d_out_form, d_out_world, d_out_bus, d_head_scalars,
        d_w_fast_ro, d_ring_keys_ro, d_ring_vals_ro, d_ring_valid_ro,
        nullptr, nullptr, 0u, rl, G, V, df, dw, db, dk,
        g_hf, g_hw, g_bus, g_rw_loc, d_logits_scratch,
        enable_proper_time_phase, d_proper_time_ro, 1u
    );
    scar_dev_coop128_tsallis15_probs_f32(d_logits_scratch, d_probs_scratch, (int)V, tid, warp, lane);

    if (tid == 0) {
        float pen_c = fminf(fmaxf(scar_dev_sanitize(anti_loop_penalty), 0.0f), 1e6f);
        float temp_denom = fmaxf(fabsf(scar_dev_sanitize(d_head_scalars[3])), 1.0f);
        uint32_t v_lo = (V > 1u) ? 1u : 0u;
        /* Score each candidate byte v >= v_lo with Tsallis prob + normalized logit - recent-repeat anti-loop */
        #pragma unroll 1
        for (uint32_t b = 0u; b < K_br; ++b) {
            float best_sc = 0.0f;
            uint32_t best_v = (b + 1u < V) ? (b + 1u) : v_lo;
            bool found = false;
            #pragma unroll 1
            for (uint32_t v = v_lo; v < V; ++v) {
                uint8_t cand_b = scar_vocab_token_to_nonvac_byte(v);
                bool used = false;
                for (uint32_t prev = 0u; prev < b; ++prev) {
                    if (d_seed_bytes_out[prev] == cand_b) { used = true; break; }
                }
                if (used) continue;
                float rep_pen = 0.0f;
                for (uint32_t lag = 0u; lag < 8u && lag < s_clen; ++lag) {
                    if (s_ctx[s_clen - 1u - lag] == cand_b) {
                        rep_pen += pen_c * (0.40f / (float)(lag + 1u));
                    }
                }
                float sc = scar_dev_sanitize(
                    d_probs_scratch[v] + 0.05f * (scar_dev_sanitize(d_logits_scratch[v]) / temp_denom) - rep_pen
                );
                if (!found || sc > best_sc) { best_sc = sc; best_v = v; found = true; }
            }
            uint8_t chosen_b = scar_vocab_token_to_nonvac_byte(best_v);
            if (!found) {
                float rep_pen = 0.0f;
                for (uint32_t lag = 0u; lag < 8u && lag < s_clen; ++lag) {
                    if (s_ctx[s_clen - 1u - lag] == chosen_b) {
                        rep_pen += pen_c * (0.40f / (float)(lag + 1u));
                    }
                }
                best_sc = scar_dev_sanitize(
                    d_probs_scratch[best_v] + 0.05f * (scar_dev_sanitize(d_logits_scratch[best_v]) / temp_denom) - rep_pen
                );
            }
            d_seed_bytes_out[b]  = chosen_b;
            d_seed_scores_out[b] = scar_dev_sanitize(best_sc);
        }
    }
}

__global__ void scar_ghost_jump_rollout_branches_kernel(
    const uint8_t* __restrict__ d_ctx_ring_init,    /* [64] */
    const uint32_t* __restrict__ d_ctx_len_init,    /* [1] */
    const uint8_t* __restrict__ d_seed_bytes,       /* [K_br] */
    const float* __restrict__ d_seed_scores,        /* [K_br] */
    const float* __restrict__ d_h_prev_ro,          /* [dw] read-only from ScarBusStateO1! */
    const float* __restrict__ d_byte_form,
    const float* __restrict__ d_byte_world,
    const float* __restrict__ d_golden_u_lang,      /* [8, dw] or NULL */
    const float* __restrict__ d_value_pole,         /* [dw] learned by Frontier Scouts or NULL */
    const float* __restrict__ d_out_form,
    const float* __restrict__ d_out_world,
    const float* __restrict__ d_out_bus,
    const float* __restrict__ d_head_scalars,
    const float* __restrict__ d_w_fast_ro,
    const float* __restrict__ d_ring_keys_ro,
    const float* __restrict__ d_ring_vals_ro,
    const uint8_t* __restrict__ d_ring_valid_ro,
    float* __restrict__ g_hf_all,                   /* [K_br, df] */
    float* __restrict__ g_hw_all,                   /* [K_br, dw] */
    float* __restrict__ g_bus_all,                  /* [K_br, db] */
    float* __restrict__ g_rw_all,                   /* [K_br, max(1, rl)] */
    float* __restrict__ d_virt_hw_all,              /* [K_br, H_st, dw] */
    float* __restrict__ d_virt_k_all,               /* [K_br, H_st, dk] */
    float* __restrict__ d_virt_v_all,               /* [K_br, H_st, db] */
    float* __restrict__ d_logits_all,               /* [K_br, V] */
    float* __restrict__ d_probs_all,                /* [K_br, V] */
    uint8_t* __restrict__ d_branch_bytes_out,       /* [K_br, H_st] */
    float* __restrict__ d_branch_scores_out,        /* [K_br] */
    float anti_loop_penalty,
    uint32_t K_br,
    uint32_t H_st,
    uint32_t rl,
    uint32_t G,
    uint32_t V, uint32_t df, uint32_t dw, uint32_t db, uint32_t dk,
    uint32_t enable_proper_time_phase,
    const float* __restrict__ d_proper_time_ro
) {
    uint32_t br = blockIdx.x;
    if (br >= K_br) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ uint8_t s_ctx[64];
    __shared__ uint32_t s_clen;
    __shared__ uint8_t s_cur_byte;
    __shared__ float s_cum_score;
    __shared__ float s_ring_cos;
    __shared__ double sd_red[4];

    if (tid == 0) {
        uint32_t cl = d_ctx_len_init[0];
        if (cl > 64u) cl = 64u;
        for (uint32_t i = 0u; i < cl; ++i) s_ctx[i] = d_ctx_ring_init[i];
        s_clen = cl;
        s_cur_byte = d_seed_bytes[br];
        s_cum_score = d_seed_scores[br];
    }
    __syncthreads();

    uint32_t rl_stride = (rl > 0u) ? rl : 1u;
    float* g_hf     = g_hf_all  + (size_t)br * df;
    float* g_hw     = g_hw_all  + (size_t)br * dw;
    float* g_bus    = g_bus_all + (size_t)br * db;
    float* g_rw_loc = g_rw_all  + (size_t)br * rl_stride;
    float* virt_hw = d_virt_hw_all + (size_t)br * H_st * dw;
    float* virt_k  = d_virt_k_all  + (size_t)br * H_st * dk;
    float* virt_v  = d_virt_v_all  + (size_t)br * H_st * db;
    float* l_row   = d_logits_all  + (size_t)br * V;
    float* p_row   = d_probs_all   + (size_t)br * V;

    for (uint32_t s = 0u; s < H_st; ++s) {
        if (tid == 0) {
            uint8_t cb = s_cur_byte;
            d_branch_bytes_out[(size_t)br * H_st + s] = cb;
            if (s_clen < 64u) {
                s_ctx[s_clen++] = cb;
            } else {
                for (int i = 0; i < 63; ++i) s_ctx[i] = s_ctx[i + 1];
                s_ctx[63] = cb;
            }
        }
        __syncthreads();

        uint64_t last7_step = 0ULL;
        for (uint32_t j = 0u; j < 7u && j < s_clen; ++j) {
            last7_step |= ((uint64_t)s_ctx[s_clen - 1u - j]) << (j * 8u);
        }
        float max_rcos = scar_dev_ghost_step_eval(
            last7_step, s_clen, d_byte_form, d_byte_world, d_golden_u_lang,
            d_out_form, d_out_world, d_out_bus, d_head_scalars,
            d_w_fast_ro, d_ring_keys_ro, d_ring_vals_ro, d_ring_valid_ro,
            virt_k, virt_v, s, rl, G, V, df, dw, db, dk,
            g_hf, g_hw, g_bus, g_rw_loc, l_row,
            enable_proper_time_phase, d_proper_time_ro, s + 2u
        );
        if (tid == 0) s_ring_cos = max_rcos;
        __syncthreads();

        /* Compute repulsive cosine anti-loop penalty against state->h_prev & prior virtual trajectory */
        double c_hp = 0.0, hp_n2 = 0.0;
        if (d_h_prev_ro) {
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double hpv = (double)scar_dev_sanitize(d_h_prev_ro[d]);
                c_hp  += (double)g_hw[d] * hpv;
                hp_n2 += hpv * hpv;
            }
        }
        c_hp = scar_warp_reduce_sum_f64(c_hp); if (lane == 0) sd_red[warp] = c_hp; __syncthreads();
        double c_hp_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]; __syncthreads();
        hp_n2 = scar_warp_reduce_sum_f64(hp_n2); if (lane == 0) sd_red[warp] = hp_n2; __syncthreads();
        double hp_n2_tot = sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3];
        float max_state_cos = -1.0f;
        if (d_h_prev_ro && hp_n2_tot > 1e-16) {
            max_state_cos = (hp_n2_tot > 4.0)
                ? scar_dev_sanitize((float)(c_hp_tot / sqrt(hp_n2_tot)))
                : scar_dev_sanitize((float)c_hp_tot);
        }
        __syncthreads();

        for (uint32_t t = 0u; t < s; ++t) {
            float cv = 0.0f;
            const float* vh = virt_hw + (size_t)t * dw;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) cv += g_hw[d] * vh[d];
            cv = scar_warp_reduce_sum(cv); if (lane == 0) sd_red[warp] = (double)cv; __syncthreads();
            float f_cv = (float)(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            if (f_cv > max_state_cos) max_state_cos = f_cv;
            __syncthreads();
        }

        /* Frontier Scouts <-> Ghost-Jump synergy: value_pole trajectory alignment (0.25 * <g_hw, value_pole>) */
        float val_align = 0.0f;
        if (d_value_pole != nullptr) {
            float va = 0.0f;
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                va += g_hw[d] * scar_dev_sanitize(d_value_pole[d]);
            }
            va = scar_warp_reduce_sum(va); if (lane == 0) sd_red[warp] = (double)va; __syncthreads();
            val_align = 0.25f * (float)(sd_red[0] + sd_red[1] + sd_red[2] + sd_red[3]);
            __syncthreads();
        }

        /* Append virtual delta vectors (zero mutation of ScarBusStateO1!) */
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) virt_hw[(size_t)s * dw + d] = g_hw[d];
        for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) virt_k[(size_t)s * dk + k]  = g_hw[k % dw];
        for (uint32_t b_ch = (uint32_t)tid; b_ch < db; b_ch += 128u) virt_v[(size_t)s * db + b_ch] = g_bus[b_ch];
        __syncthreads();

        scar_dev_coop128_tsallis15_probs_f32(l_row, p_row, (int)V, tid, warp, lane);
        if (tid == 0) {
            float pen_c = fminf(fmaxf(scar_dev_sanitize(anti_loop_penalty), 0.0f), 1e6f);
            float temp_denom = fmaxf(fabsf(scar_dev_sanitize(d_head_scalars[3])), 1.0f);
            float cos_pen = fminf(2.0f, fmaxf(0.0f, scar_dev_sanitize(fmaxf(0.0f, max_state_cos - 0.55f) + 0.5f * fmaxf(0.0f, s_ring_cos - 0.65f))));
            float best_next_sc = 0.0f;
            uint32_t v_lo = (V > 1u) ? 1u : 0u;
            uint32_t best_next_v = v_lo;
            bool found_next = false;
            float best_p = 0.0f;
            #pragma unroll 1
            for (uint32_t v = v_lo; v < V; ++v) {
                if (p_row[v] > best_p) best_p = p_row[v];
                uint8_t cand_b = scar_vocab_token_to_nonvac_byte(v);
                float rep_pen = 0.0f;
                for (uint32_t lag = 0u; lag < 8u && lag < s_clen; ++lag) {
                    if (s_ctx[s_clen - 1u - lag] == cand_b) {
                        rep_pen += pen_c * (0.40f / (float)(lag + 1u));
                    }
                }
                float sc = scar_dev_sanitize(
                    p_row[v] + 0.05f * (scar_dev_sanitize(l_row[v]) / temp_denom) - rep_pen
                );
                if (!found_next || sc > best_next_sc) { best_next_sc = sc; best_next_v = v; found_next = true; }
            }
            float pen_term = (pen_c > 0.0f) ? scar_dev_sanitize(pen_c * cos_pen) : 0.0f;
            s_cum_score = scar_dev_sanitize(s_cum_score + scar_dev_sanitize(best_p + val_align - pen_term));
            s_cur_byte = scar_vocab_token_to_nonvac_byte(best_next_v);
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_branch_scores_out[br] = scar_dev_sanitize(s_cum_score);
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

    uint32_t K_br = (gj->max_branches <= 16u) ? gj->max_branches : 16u;
    uint32_t H_st = (gj->horizon_steps <= 16u) ? gj->horizon_steps : 16u;
    uint32_t V  = eng->cfg.vocab_size;
    uint32_t df = eng->cfg.d_form;
    uint32_t dw = eng->cfg.d_world;
    uint32_t db = eng->cfg.d_bus;
    uint32_t dk = eng->cfg.d_key;
    uint32_t rl = state->ring_len;
    uint32_t G  = (state->num_subspaces > 0u) ? state->num_subspaces : eng->cfg.num_subspaces;
    if (V < 2u || df == 0u || dw == 0u || db == 0u || dk == 0u || G == 0u || (db % G) != 0u ||
        (df & 63u) != 0u) return -1;
    uint32_t rl_alloc = (rl > 0u) ? rl : 1u;
    float pen = scar_isfinite_f32(anti_loop_penalty) ? fminf(fmaxf(0.0f, anti_loop_penalty), 1e6f) : 0.0f;

    const uint32_t tail_len = (prefix_bytes && prefix_len > 0u)
        ? ((prefix_len <= 64u) ? prefix_len : 64u)
        : 0u;
    const uint8_t* tail_ptr = (tail_len > 0u)
        ? (prefix_bytes + ((size_t)prefix_len - (size_t)tail_len))
        : nullptr;

    size_t off = 0u;
    auto push_b = [&](size_t nb) -> size_t { size_t o = off; off += SCAR_ALIGN64(nb > 0u ? nb : 64u); return o; };
    size_t o_pref    = push_b(64u);
    size_t o_ctx     = push_b(64u);
    size_t o_clen    = push_b(sizeof(uint32_t));
    size_t o_sbytes  = push_b(K_br);
    size_t o_sscores = push_b((size_t)K_br * sizeof(float));
    size_t o_g_hf    = push_b((size_t)(K_br + 1u) * df * sizeof(float));
    size_t o_g_hw    = push_b((size_t)(K_br + 1u) * dw * sizeof(float));
    size_t o_g_bus   = push_b((size_t)(K_br + 1u) * db * sizeof(float));
    size_t o_g_rw    = push_b((size_t)(K_br + 1u) * rl_alloc * sizeof(float));
    size_t o_vhw     = push_b((size_t)K_br * H_st * dw * sizeof(float));
    size_t o_vk      = push_b((size_t)K_br * H_st * dk * sizeof(float));
    size_t o_vv      = push_b((size_t)K_br * H_st * db * sizeof(float));
    size_t o_logits  = push_b((size_t)(K_br + 1u) * V * sizeof(float));
    size_t o_probs   = push_b((size_t)(K_br + 1u) * V * sizeof(float));
    size_t o_bbytes  = push_b((size_t)K_br * H_st);
    size_t o_bscores = push_b((size_t)K_br * sizeof(float));

    int rc = scar_ensure_seq_arena(eng, off);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    uint8_t*  d_pref    = p + o_pref;
    uint8_t*  d_ctx     = p + o_ctx;
    uint32_t* d_clen    = (uint32_t*)(void*)(p + o_clen);
    uint8_t*  d_sbytes  = p + o_sbytes;
    float*    d_sscores = (float*)(void*)(p + o_sscores);
    float*    d_g_hf    = (float*)(void*)(p + o_g_hf);
    float*    d_g_hw    = (float*)(void*)(p + o_g_hw);
    float*    d_g_bus   = (float*)(void*)(p + o_g_bus);
    float*    d_g_rw    = (float*)(void*)(p + o_g_rw);
    float*    d_vhw     = (float*)(void*)(p + o_vhw);
    float*    d_vk      = (float*)(void*)(p + o_vk);
    float*    d_vv      = (float*)(void*)(p + o_vv);
    float*    d_logits  = (float*)(void*)(p + o_logits);
    float*    d_probs   = (float*)(void*)(p + o_probs);
    uint8_t*  d_bbytes  = p + o_bbytes;
    float*    d_bscores = (float*)(void*)(p + o_bscores);

    if (tail_len > 0u) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_pref, tail_ptr, tail_len, cudaMemcpyHostToDevice, eng->stream));
    }

    const float* d_vp_use = (eng->cfg.lean_mode == 0u) ? eng->value_pole.d_poles : nullptr;
    const uint32_t pt_en  = (eng->cfg.enable_proper_time_phase != 0u) ? 1u : 0u;

    scar_ghost_jump_seed_topk_kernel<<<1u, 128u, 0, eng->stream>>>(
        state->recent_bytes, state->recent_len, d_pref, tail_len,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles, eng->d_golden_u_lang,
        eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
        eng->out_bus_anchors.d_poles, eng->d_head_scalars,
        state->w_fast, state->ring_keys, state->ring_vals, state->ring_valid,
        d_g_hf, d_g_hw, d_g_bus, d_g_rw,
        d_logits, d_probs, d_ctx, d_clen, d_sbytes, d_sscores,
        pen, K_br, rl, G, V, df, dw, db, dk,
        pt_en, state->proper_time
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    scar_ghost_jump_rollout_branches_kernel<<<K_br, 128u, 0, eng->stream>>>(
        d_ctx, d_clen, d_sbytes, d_sscores, state->h_prev,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles, eng->d_golden_u_lang, d_vp_use,
        eng->out_form_anchors.d_poles, eng->out_world_anchors.d_poles,
        eng->out_bus_anchors.d_poles, eng->d_head_scalars,
        state->w_fast, state->ring_keys, state->ring_vals, state->ring_valid,
        d_g_hf + df, d_g_hw + dw, d_g_bus + db, d_g_rw + rl_alloc,
        d_vhw, d_vk, d_vv, d_logits + V, d_probs + V,
        d_bbytes, d_bscores, pen, K_br, H_st, rl, G, V, df, dw, db, dk,
        pt_en, state->proper_time
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    uint8_t h_bbytes[16 * 16];
    float   h_bscores[16];
    memset(h_bbytes, 0, sizeof(h_bbytes));
    memset(h_bscores, 0, sizeof(h_bscores));
    SCAR_CUDA_CHECK(cudaMemcpyAsync(h_bbytes,  d_bbytes,  (size_t)K_br * H_st, cudaMemcpyDeviceToHost, eng->stream));
    SCAR_CUDA_CHECK(cudaMemcpyAsync(h_bscores, d_bscores, (size_t)K_br * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    uint32_t best_br = 0u;
    for (uint32_t b = 1u; b < K_br; ++b) {
        if (h_bscores[b] > h_bscores[best_br]) best_br = b;
    }
    for (uint32_t s = 0u; s < gj->horizon_steps; ++s) {
        out_best_branch_bytes[s] = (s < H_st) ? h_bbytes[best_br * H_st + s] : h_bbytes[best_br * H_st + (H_st - 1u)];
    }
    if (out_branch_scores) {
        for (uint32_t b = 0u; b < gj->max_branches; ++b) {
            out_branch_scores[b] = (b < K_br) ? h_bscores[b] : h_bscores[K_br - 1u];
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
        ag.total_steps > (uint32_t)INT32_MAX ||
        ag.min_lean_steps > (uint32_t)INT32_MAX ||
        ag.max_lean_steps > (uint32_t)INT32_MAX ||
        (ag.titan_vernier_bits != 0u && ag.titan_vernier_bits != 4u && ag.titan_vernier_bits != 8u) ||
        !scar_isfinite_f32(ag.lr_e8_phase1) || ag.lr_e8_phase1 < 0.0f ||
        !scar_isfinite_f32(ag.lr_pole_phase1) || ag.lr_pole_phase1 < 0.0f ||
        !scar_isfinite_f32(ag.lr_e8_phase2) || ag.lr_e8_phase2 < 0.0f ||
        !scar_isfinite_f32(ag.lr_pole_phase2) || ag.lr_pole_phase2 < 0.0f ||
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
            if (scar_shard_sample_batch(shard_mmap, (uint64_t)s, B, T, h_batch_pin[slot], h_ooc_pin[slot]) != 0) {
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

        const int eval_boundary = (s == 0u) || (((s + 1u) % chk_every) == 0u) || ((s + 1u) >= max_s1);
        if (scar_titan_cuda_train_step_no_grad(
                eng1, &st1, h_batch_pin[slot], h_ooc_pin[slot], B, T,
                ag.lr_e8_phase1, ag.lr_pole_phase1, 0, 0) != 0) {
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
            if (scar_shard_sample_batch(shard_mmap, (uint64_t)s, B, T, h_batch_pin[slot], h_ooc_pin[slot]) != 0) {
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

        if (scar_titan_cuda_train_step_no_grad(
                eng2, &st2, h_batch_pin[slot], h_ooc_pin[slot], B, T,
                ag.lr_e8_phase2, ag.lr_pole_phase2, heal_p2, 0) != 0) {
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

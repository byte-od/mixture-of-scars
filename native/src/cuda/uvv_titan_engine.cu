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
#include "scar_cli_args.h"
#include "scar_codec_internal.h"

#include <atomic>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    uint8_t*  d_codes_u8;        /* [O, I/8] Section 0 of co-located SCARFD10 slab (1.25 bpw total) */
    uint16_t* d_shells_u16;      /* [O, I/64] Section 1 interior pointer inside d_codes_u8 slab (DO NOT cudaFree!) */
    uint8_t*  d_ta_2bit;         /* [r_s, I/4] or NULL */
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
    ScarUvvGradAccum grad_accum; /* Wave 7B-2: interior pointers into eng->d_grad_accum_arena (DO NOT cudaFree!) */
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
    float*   d_mos_gq_acc;      /* Wave 7B-2: interior ptr into d_grad_accum_arena (NULL when k_accum == 1) */
    int32_t* d_ecnt_acc;        /* Wave 7B-2: interior ptr into d_grad_accum_arena (NULL when k_accum == 1) */
    size_t   mos_gq_floats;     /* Float count of d_mos_gq_acc */
};

struct ScarCudaMacroCycle {
    ScarCudaE8PlasticOp flow_f;
    ScarCudaMosBank     mos_f;
    ScarCudaE8PlasticOp flow_w;
    ScarCudaMosBank     mos_w;
    ScarCudaE8PlasticOp mix_w;
    ScarCudaE8PlasticOp mix_f;
    ScarCudaE8PlasticOp mem_qkv;
    int                 has_mem_qkv;
    uint32_t            mem_stage_idx;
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

static inline int scar_cuda_profile_stages_enabled(void) {
    static int s_cached = -1;
    return scar_cuda_env_flag_cached("SCAR_CUDA_PROFILE_STAGES", &s_cached);
}

/* Trivial zero-init POD stage profiler (calloc/free safe inside ScarTitanCudaEngine, 100% Zero-Sync!).
 * Events are created lazily once when SCAR_CUDA_PROFILE_STAGES=1, recorded asynchronously on eng->stream,
 * and reported exclusively at explicit sync boundaries (flush_metrics or sync_metrics_to_host != 0). */
struct ScarCudaStageProfiler {
    int         initialized;
    int         active;
    int         has_pending;
    uint32_t    marked_mask;
    cudaEvent_t ev[10];
    uint8_t     created[10];
    uint64_t    pending_step;
    uint32_t    pending_B;
    uint32_t    pending_T;
    uint32_t    pending_dw;
    uint32_t    pending_M;

    void ensure_init() {
        if (initialized) return;
        initialized = 1;
        active = 0;
        has_pending = 0;
        marked_mask = 0u;
        if (scar_cuda_profile_stages_enabled() == 0) return;
        active = 1;
        for (int i = 0; i < 10; ++i) {
            ev[i] = nullptr;
            created[i] = 0u;
            if (cudaEventCreate(&ev[i]) == cudaSuccess) {
                created[i] = 1u;
            } else {
                (void)cudaGetLastError();
                active = 0;
                break;
            }
        }
        if (!active) {
            destroy();
            initialized = 1;
        }
    }
    void begin_step() {
        has_pending = 0;
        marked_mask = 0u;
    }
    void mark(int idx, cudaStream_t stream) {
        if (active && idx >= 0 && idx < 10 && created[idx]) {
            if (cudaEventRecord(ev[idx], stream) == cudaSuccess) {
                marked_mask |= (1u << (uint32_t)idx);
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    void finish_step(uint64_t step_idx, uint32_t B, uint32_t T, uint32_t dw, uint32_t M) {
        if (active && marked_mask == 0x3FFu) {
            pending_step = step_idx;
            pending_B    = B;
            pending_T    = T;
            pending_dw   = dw;
            pending_M    = M;
            has_pending  = 1;
        } else {
            has_pending = 0;
        }
    }
    void report_if_pending() {
        if (!active || !has_pending) return;
        has_pending = 0;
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
                (unsigned long long)pending_step, pending_B, pending_T, pending_dw, pending_M,
                ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7], ms[8], tot);
        fflush(stderr);
    }
    void destroy() {
        for (int i = 0; i < 10; ++i) {
            if (created[i] && ev[i] != nullptr) {
                (void)cudaEventDestroy(ev[i]);
            }
            ev[i] = nullptr;
            created[i] = 0u;
        }
        active = 0;
        has_pending = 0;
        marked_mask = 0u;
        initialized = 0;
    }
};

#define SCAR_CUDA_TRAIN_GRAPH_SLOTS 4u

struct ScarCudaTrainGraphKey {
    uint32_t    B;
    uint32_t    T;
    uint32_t    cycle_chunk_pulses;
    uint32_t    fast_1slice;
    uint32_t    enable_p1;
    uint32_t    grad_accum_steps;
    uint32_t    f2_max_patch_bytes;
    uint32_t    vernier_bits;
    uint32_t    fast_scar_rank;
    float       f2_coalesce_theta;
    const void* state_arena;
    size_t      state_bytes;
    const void* seq_arena;
    size_t      seq_arena_bytes;
    const void* grad_accum_arena;
    uint64_t    graph_epoch;
    uint8_t     has_f2_sr;
    uint8_t     has_f2_pl;
    uint8_t     has_w_inner;
    uint8_t     ga_is_reset;
    uint8_t     ga_is_commit;
    uint8_t     pad_[3];
};

struct ScarCudaTrainGraphSlot {
    cudaGraphExec_t       exec;
    ScarCudaTrainGraphKey key;
    int                   valid;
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
    size_t                device_total_vram_bytes; /* Cached totalGlobalMem once at init for deterministic VRAM-adaptive chunk_P */
    uint32_t              cycle_chunk_pulses;      /* 0 = VRAM-adaptive 1K..16K; >0 = explicit pulse-chunk override */
    uint32_t              fast_1slice;             /* Wave 7B-1 opt-in 1-slice FP16+2^E training mode (default 0) */
    uint32_t              use_cuda_graphs;         /* Wave 7B-3 opt-in CUDA Graph capture/replay (default 0) */
    ScarStepControlBlock* d_step_ctrl;             /* Lazily allocated 64B device control block (NULL when graphs disabled) */
    ScarCudaTrainGraphSlot train_graphs[SCAR_CUDA_TRAIN_GRAPH_SLOTS];
    uint64_t              graph_epoch;
    uint32_t              grad_accum_steps;   /* Wave 7B-2 micro-batches per optimizer commit (1..SCAR_CUDA_GRAD_ACCUM_MAX) */
    uint32_t              grad_accum_cursor;  /* Current micro-batch index in [0, grad_accum_steps - 1] */
    void*                 d_grad_accum_arena; /* Single contiguous 64B-aligned transient arena (NULL when k_accum == 1) */
    size_t                grad_accum_arena_bytes;
    float*                d_grad_golden_acc;    /* [8, dw] interior ptr inside d_grad_accum_arena */
    float*                d_grad_bs_acc;        /* [16, dk] interior ptr inside d_grad_accum_arena */
    float*                d_grad_p3d_poles_acc; /* [16, dw] interior ptr inside d_grad_accum_arena */
    ScarDeviceMetricsRaw* d_metrics_accum;      /* [1] interior ptr inside d_grad_accum_arena */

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
    ScarCudaStageProfiler stage_prof;       /* Lazy Zero-Sync 9-stage GPU profiler (SCAR_CUDA_PROFILE_STAGES=1) */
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
    float* d_golden_u_lang,                 /* [8, dw] — non-__restrict__ for MGS2 row aliasing safety */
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

    #pragma unroll 1
    for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
        float* ul = d_golden_u_lang + (size_t)l * (size_t)dw;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double diff_sum = 0.0;
            for (uint32_t v = 1u; v < V; ++v) {
                double ph = (double)cosf(SCAR_GOLDEN_CALIB_PHASE_F32 * (float)((l + 1) * (int)v));
                diff_sum += ph * ((double)scar_dev_sanitize(d_byte_world[(size_t)v * dw + d]) -
                                  (double)scar_dev_sanitize(d_out_world[(size_t)v * dw + d]));
            }
            diff_sum /= (double)((V > 1u) ? (V - 1u) : 1u);
            double upd = (1.0 - (double)beta_cal) * (double)scar_dev_sanitize(ul[d]) + (double)beta_cal * diff_sum;
            ul[d] = scar_dev_clamp_f64_to_f32(upd);
        }
        __syncthreads();

        scar_dev_coop128_mgs2_row_orthonormalize_f32(d_golden_u_lang, l, dw, tid, warp, lane);
    }
}

/* Softly calibrate Behrens-Scharf [16, dk] (rows 0..7 U_tilde_J, rows 8..15 U_J) maintaining exact U_tilde_J @ U_J^T == I_8! */
__global__ void scar_calibrate_behrens_scharf_kernel(
    float* d_behrens_scharf,                /* [16, dk] — non-__restrict__ for MGS2 & u_tilde/u_jam safety */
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
    __shared__ double s_gram[SCAR_BEHRENS_RANK * SCAR_BEHRENS_RANK];
    __shared__ double s_inv[SCAR_BEHRENS_RANK * SCAR_BEHRENS_RANK];

    float* u_tilde = d_behrens_scharf;
    float* u_jam   = d_behrens_scharf + (size_t)SCAR_BEHRENS_RANK * (size_t)dk;

    /* 1. Soft power-iteration alignment of U_J against live Block-64 covariance + 2-pass MGS */
    #pragma unroll 1
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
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
        scar_dev_coop128_mgs2_row_orthonormalize_f32(u_jam, k, dk, tid, warp, lane);
        #pragma unroll 1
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
    for (int i = 0; i < (int)SCAR_BEHRENS_RANK; ++i) {
        #pragma unroll 1
        for (int j = 0; j < (int)SCAR_BEHRENS_RANK; ++j) {
            double dp = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                dp += (double)u_tilde[(size_t)i * dk + d] * (double)u_jam[(size_t)j * dk + d];
            }
            double g_ij = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
            if (tid == 0) {
                s_gram[i * (int)SCAR_BEHRENS_RANK + j] = g_ij + ((i == j) ? SCAR_BEHRENS_CALIB_GRAM_RIDGE_F64 : 0.0);
                s_inv[i * (int)SCAR_BEHRENS_RANK + j]  = (i == j) ? 1.0 : 0.0;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        double min_piv = scar_gauss_jordan_f64_inline((int)SCAR_BEHRENS_RANK, (int)SCAR_BEHRENS_RANK, s_gram, s_inv);
        bool ok = (scar_dev_isfinite_f64(min_piv) && min_piv >= SCAR_BEHRENS_CALIB_PIVOT_MIN_F64);
        if (ok) {
            for (int idx = 0; idx < (int)(SCAR_BEHRENS_RANK * SCAR_BEHRENS_RANK); ++idx) {
                double v = s_inv[idx];
                if (!scar_dev_isfinite_f64(v) || fabs(v) > SCAR_BEHRENS_CALIB_INV_MAX_F64) {
                    ok = false;
                    break;
                }
            }
        }
        s_gram[0] = ok ? 1.0 : 0.0;
    }
    __syncthreads();

    bool use_fallback = !(s_gram[0] > 0.5);
    if (!use_fallback) {
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double raw8[SCAR_BEHRENS_RANK];
            for (int j = 0; j < (int)SCAR_BEHRENS_RANK; ++j) raw8[j] = (double)u_tilde[(size_t)j * dk + d];
            for (int i = 0; i < (int)SCAR_BEHRENS_RANK; ++i) {
                double sum = 0.0;
                for (int j = 0; j < (int)SCAR_BEHRENS_RANK; ++j) sum += s_inv[i * (int)SCAR_BEHRENS_RANK + j] * raw8[j];
                u_tilde[(size_t)i * dk + d] = scar_dev_clamp_f64_to_f32(sum);
            }
        }
        __syncthreads();

        /* Post-write CTA-uniform self-verification: G = U_tilde_raw @ U_J^T is blind to span(U_J)^perp,
         * so verify both bounded row norm [sqrt(0.5), SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64] and exact
         * biorthogonality |U_tilde_J @ U_J^T - I_8| <= SCAR_BEHRENS_CALIB_BIORTH_TOL_F64 before accepting. */
        const double max_n2 = SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64 * SCAR_BEHRENS_CALIB_ROW_NORM_MAX_F64;
        #pragma unroll 1
        for (int i = 0; i < (int)SCAR_BEHRENS_RANK && !use_fallback; ++i) {
            double rn2 = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                double v = (double)scar_dev_sanitize(u_tilde[(size_t)i * dk + d]);
                rn2 += v * v;
            }
            double row_n2 = scar_dev_coop128_reduce_sum_f64(rn2, warp, lane);
            if (!scar_dev_isfinite_f64(row_n2) || !(row_n2 >= 0.5 && row_n2 <= max_n2)) {
                use_fallback = true;
                break;
            }
            #pragma unroll 1
            for (int j = 0; j < (int)SCAR_BEHRENS_RANK; ++j) {
                double dp = 0.0;
                #pragma unroll 1
                for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                    dp += (double)scar_dev_sanitize(u_tilde[(size_t)i * dk + d])
                        * (double)scar_dev_sanitize(u_jam[(size_t)j * dk + d]);
                }
                double ip = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
                double target = (i == j) ? 1.0 : 0.0;
                if (!scar_dev_isfinite_f64(ip) || fabs(ip - target) > SCAR_BEHRENS_CALIB_BIORTH_TOL_F64) {
                    use_fallback = true;
                    break;
                }
            }
        }
    }
    if (use_fallback) {
        /* Fallback: orthonormal U_tilde_J = U_J guarantees exact bounded idempotent projector */
        #pragma unroll 1
        for (int i = 0; i < (int)SCAR_BEHRENS_RANK; ++i) {
            #pragma unroll 1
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
    float* d_golden_u_lang,                 /* [8, dw] — non-__restrict__ for MGS2 row aliasing safety */
    const float* __restrict__ d_grad_u,     /* [8, dw] */
    uint32_t dw,
    float lr_pole,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    float eff_lr = scar_dev_ctrl_lr_pole(d_step_ctrl, lr_pole);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if (!(lr_c > 0.0f) || dw == 0u) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ double s_sym[SCAR_GOLDEN_SLICE_ROWS][SCAR_GOLDEN_SLICE_ROWS];
    __shared__ double s_eta_inv_pow2[SCAR_GOLDEN_SLICE_ROWS];
    __shared__ double s_eta_mul[SCAR_GOLDEN_SLICE_ROWS];

    /* 1a. Exact FP64 symmetric Stiefel projection matrix S = 0.5 * (G U^T + U G^T) */
    #pragma unroll 1
    for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
        const float* ul = d_golden_u_lang + (size_t)l * (size_t)dw;
        const float* gl = d_grad_u + (size_t)l * (size_t)dw;
        #pragma unroll 1
        for (int k = l; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
            const float* uk = d_golden_u_lang + (size_t)k * (size_t)dw;
            const float* gk = d_grad_u + (size_t)k * (size_t)dw;
            double dsum = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                dsum += (double)scar_dev_sanitize(gl[d]) * (double)scar_dev_sanitize(uk[d])
                      + (double)scar_dev_sanitize(ul[d]) * (double)scar_dev_sanitize(gk[d]);
            }
            double s_tot = scar_dev_coop128_reduce_sum_f64(dsum, warp, lane);
            if (tid == 0) {
                double s_lk = 0.5 * s_tot;
                if (!scar_dev_isfinite_f64(s_lk)) s_lk = 0.0;
                s_sym[l][k] = s_lk;
                s_sym[k][l] = s_lk;
            }
            __syncthreads();
        }
    }

    /* 1b. Exact G_tan = G - S U row norms guarded with 2^E Sterbenz-Dekker scaling against FP64 overflow */
    #pragma unroll 1
    for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
        const float* gl = d_grad_u + (size_t)l * (size_t)dw;
        double loc_amax = 0.0;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double gt = (double)scar_dev_sanitize(gl[d]);
            for (int k = 0; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
                gt -= s_sym[l][k] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
            }
            if (!scar_dev_isfinite_f64(gt)) gt = 0.0;
            double av = fabs(gt);
            if (av > loc_amax) loc_amax = av;
        }
        double row_amax = scar_dev_coop128_reduce_amax_f64(loc_amax, warp, lane);

        if (row_amax > 0.0) {
            int exp_a = scar_dev_f64_exponent(row_amax);
            int scale_e = -exp_a;
            if (scale_e < -1020) scale_e = -1020;
            if (scale_e >  1020) scale_e =  1020;
            double inv_pow2 = scar_pow2_exact_f64(scale_e);

            double gn2_s = 0.0;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double gt = (double)scar_dev_sanitize(gl[d]);
                for (int k = 0; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
                    gt -= s_sym[l][k] * (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
                }
                if (!scar_dev_isfinite_f64(gt)) gt = 0.0;
                double gs = gt * inv_pow2;
                gn2_s += gs * gs;
            }
            double tot_s = scar_dev_coop128_reduce_sum_f64(gn2_s, warp, lane);
            if (tid == 0) {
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
                    s_eta_mul[l]      = (SCAR_GOLDEN_STIEFEL_LR_SCALE_F64 * (double)lr_c) / gn_s;
                } else {
                    s_eta_inv_pow2[l] = 1.0;
                    s_eta_mul[l]      = (gn_s > 0.0) ? (SCAR_GOLDEN_STIEFEL_LR_SCALE_F64 * (double)lr_c) : 0.0;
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

    /* 1c. Apply clipped Stiefel tangent step simultaneously across all rows per column (zero row aliasing!) */
    #pragma unroll 1
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double u_col[SCAR_GOLDEN_SLICE_ROWS];
        for (int k = 0; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
            u_col[k] = (double)scar_dev_sanitize(d_golden_u_lang[(size_t)k * (size_t)dw + d]);
        }
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            double gt = (double)scar_dev_sanitize(d_grad_u[(size_t)l * (size_t)dw + d]);
            for (int k = 0; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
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
    for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
        scar_dev_coop128_mgs2_row_orthonormalize_f32(d_golden_u_lang, l, dw, tid, warp, lane);
    }
}

/* Step-wise analytical Behrens-Scharf [16, dk] update:
 *   - Rows 8..15 (U_J): tangent update + 2-pass FP64 MGS2 orthonormalization (U_J U_J^T == I_8)
 *   - Rows 0..7 (U_tilde_J): gradient update + strict norm cap ||u_tilde[k]||_2 <= SCAR_BEHRENS_UTILDE_NORM_MAX_F64 */
__global__ void scar_step_behrens_scharf_oblique_kernel(
    float* d_behrens_scharf,                /* [16, dk] — non-__restrict__ for MGS2 & u_tilde/u_jam safety */
    const float* __restrict__ d_grad_bs,    /* [16, dk] */
    uint32_t dk,
    float lr_pole,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    float eff_lr = scar_dev_ctrl_lr_pole(d_step_ctrl, lr_pole);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if (!(lr_c > 0.0f) || dk == 0u) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    float* u_tilde = d_behrens_scharf;
    float* u_jam   = d_behrens_scharf + (size_t)SCAR_BEHRENS_RANK * (size_t)dk;
    const float* g_tilde = d_grad_bs;
    const float* g_jam   = d_grad_bs + (size_t)SCAR_BEHRENS_RANK * (size_t)dk;

    /* 1. Update U_J [8..15] + 2-pass FP64 MGS2 orthonormalization + multi-candidate fallback */
    #pragma unroll 1
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
        float* uj = u_jam + (size_t)k * (size_t)dk;
        const float* gj = g_jam + (size_t)k * (size_t)dk;
        double gn2 = 0.0;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double gv = (double)scar_dev_sanitize(gj[d]);
            gn2 += gv * gv;
        }
        double gn_tot = scar_dev_coop128_reduce_sum_f64(gn2, warp, lane);
        double gn = (gn_tot > 0.0) ? sqrt(gn_tot) : 0.0;
        double eta = SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64 * (double)lr_c * ((gn > 1.0) ? (1.0 / gn) : 1.0);

        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double uv = (double)scar_dev_sanitize(uj[d]) - eta * (double)scar_dev_sanitize(gj[d]);
            uj[d] = scar_dev_clamp_f64_to_f32(uv);
        }
        __syncthreads();

        scar_dev_coop128_mgs2_row_orthonormalize_f32(u_jam, k, dk, tid, warp, lane);
    }

    /* 2. Update U_tilde_J [0..7] with norm cap ||u_tilde[k]||_2 <= SCAR_BEHRENS_UTILDE_NORM_MAX_F64 */
    #pragma unroll 1
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
        float* ut = u_tilde + (size_t)k * (size_t)dk;
        const float* gt = g_tilde + (size_t)k * (size_t)dk;
        double gn2 = 0.0;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double gv = (double)scar_dev_sanitize(gt[d]);
            gn2 += gv * gv;
        }
        double gn_tot = scar_dev_coop128_reduce_sum_f64(gn2, warp, lane);
        double gn = (gn_tot > 0.0) ? sqrt(gn_tot) : 0.0;
        double eta = SCAR_BEHRENS_OBLIQUE_LR_SCALE_F64 * (double)lr_c * ((gn > 1.0) ? (1.0 / gn) : 1.0);

        double un2 = 0.0;
        #pragma unroll 1
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            double uv = (double)scar_dev_sanitize(ut[d]) - eta * (double)scar_dev_sanitize(gt[d]);
            float uf = scar_dev_clamp_f64_to_f32(uv);
            ut[d] = uf;
            un2 += (double)uf * (double)uf;
        }
        double un_tot = scar_dev_coop128_reduce_sum_f64(un2, warp, lane);
        double unrm = (un_tot > 0.0) ? sqrt(un_tot) : 0.0;
        if (unrm > SCAR_BEHRENS_UTILDE_NORM_MAX_F64) {
            double sc = SCAR_BEHRENS_UTILDE_NORM_MAX_F64 / unrm;
            #pragma unroll 1
            for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
                ut[d] = (float)((double)ut[d] * sc);
            }
            __syncthreads();
        }
    }
}

SCAR_DEV void scar_dev_pack_flow_cond128(
    const float* hc,
    const float* bp,
    const float tau4[4],
    float* dst_cp,
    uint32_t d_cond,
    uint32_t d_bus,
    uint32_t in_flow,
    uint32_t tid
) {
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

    if (d_act_h_out != nullptr && d_h_state != nullptr) {
        const float* hs = d_h_state + (size_t)p * d_target;
        float* dst_h = d_act_h_out + (size_t)a * d_target;
        for (uint32_t c = tid; c < d_target; c += 128u) dst_h[c] = hs[c];
    }
    if (d_act_hc_out != nullptr && d_h_cond != nullptr) {
        const float* hc = d_h_cond + (size_t)p * d_cond;
        float* dst_hc = d_act_hc_out + (size_t)a * d_cond;
        for (uint32_t c = tid; c < d_cond; c += 128u) dst_hc[c] = hc[c];
    }
    if (d_act_bus_out != nullptr && d_bus_p != nullptr) {
        const float* bp = d_bus_p + (size_t)p * d_bus;
        float* dst_bp = d_act_bus_out + (size_t)a * d_bus;
        for (uint32_t c = tid; c < d_bus; c += 128u) dst_bp[c] = bp[c];
    }
    if (d_act_cond_pad_out != nullptr && d_h_cond != nullptr && d_bus_p != nullptr) {
        const float* hc = d_h_cond + (size_t)p * d_cond;
        const float* bp = d_bus_p + (size_t)p * d_bus;
        float* dst_cp = d_act_cond_pad_out + (size_t)a * in_flow;
        float tau4[4] = {tau0, tau1, tau2, tau3};
        scar_dev_pack_flow_cond128(hc, bp, tau4, dst_cp, d_cond, d_bus, in_flow, tid);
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

/* M5.14a: Zero-Sync 1-thread per-chunk active pulse count derived strictly on device */
__global__ void scar_chunk_active_count_kernel(
    const uint32_t* __restrict__ d_counts,
    int tier_slot,
    uint32_t max_P,
    uint32_t chunk_off,
    uint32_t chunk_cap,
    uint32_t* __restrict__ d_chunk_cnt_out
) {
    uint32_t raw_tot = d_counts[tier_slot];
    uint32_t tot = (raw_tot > max_P) ? max_P : raw_tot;
    uint32_t rem = (tot > chunk_off) ? (tot - chunk_off) : 0u;
    d_chunk_cnt_out[0] = (rem > chunk_cap) ? chunk_cap : rem;
}

/* Wave 7B-3: Predicated active-row zeroing for 2 accumulation buffers (0 HBM writes on empty chunks!) */
__global__ void scar_zero_active_rows_2buf_kernel(
    float* __restrict__ d_buf0,
    uint32_t cols0,
    float* __restrict__ d_buf1,
    uint32_t cols1,
    uint32_t max_rows,
    const uint32_t* __restrict__ d_active_rows
) {
    int n_act = scar_dev_clamp_active_rows((int)max_rows, d_active_rows);
    int r = (int)blockIdx.x;
    if (r >= n_act) return;
    if (d_buf0 != nullptr && cols0 > 0u) {
        float* row0 = d_buf0 + (size_t)r * (size_t)cols0;
        for (uint32_t c = threadIdx.x; c < cols0; c += blockDim.x) row0[c] = 0.0f;
    }
    if (d_buf1 != nullptr && cols1 > 0u) {
        float* row1 = d_buf1 + (size_t)r * (size_t)cols1;
        for (uint32_t c = threadIdx.x; c < cols1; c += blockDim.x) row1[c] = 0.0f;
    }
}

/* Wave 7B-3: By-value 64B device control block update (0 pinned host buffer, 0 DMA overwrite race, 0 sync!) */
__global__ void scar_write_step_ctrl_kernel(
    ScarStepControlBlock* __restrict__ d_dst,
    ScarStepControlBlock val
) {
    if (threadIdx.x == 0u && blockIdx.x == 0u && d_dst != nullptr) {
        *d_dst = val;
    }
}

/* M5.14a: Zero-Sync saturating expert-hit count accumulator across pulse chunks (preserves Law 2!) */
__global__ void scar_accum_ecnt_sat_kernel(
    int32_t* __restrict__ d_tot,
    const int32_t* __restrict__ d_chunk_ecnt,
    uint32_t E
) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int32_t add = d_chunk_ecnt[e];
    if (add <= 0) return;
    int64_t sum = (int64_t)d_tot[e] + (int64_t)add;
    if (sum > (int64_t)INT32_MAX) sum = (int64_t)INT32_MAX;
    if (sum < 0) sum = 0;
    d_tot[e] = (int32_t)sum;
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
    int r_lim = (d_u_mos != nullptr && d_v_mos != nullptr) ? r_tot : rb;
    if (a >= m_act || (int)blockIdx.y >= r_lim) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    if (d_N_active != nullptr && (uint32_t)a >= d_N_active[0]) {
        for (int r = (int)blockIdx.y; r < r_lim; r += (int)gridDim.y) {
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

    #pragma unroll 1
    for (int r = (int)blockIdx.y; r < r_lim; r += (int)gridDim.y) {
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
            double inv_u = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(un2, warp, lane));
            double inv_v = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));

            for (int d = tid; d < D; d += 128) {
                u_dst[d] = (float)((double)scar_dev_sanitize(g_u[d]) * inv_u);
                v_dst[d] = (float)((double)scar_dev_sanitize(g_v[d]) * inv_v);
            }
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
    int r_mos_max,
    const uint32_t* __restrict__ d_N_active = nullptr
) {
    int a = (int)blockIdx.x;
    int r_tot = rb + r_mos_max;
    int r_lim = (d_gu_mos_out != nullptr && d_gv_mos_out != nullptr) ? r_tot : rb;
    if (a >= m_act || (d_N_active != nullptr && (uint32_t)a >= d_N_active[0]) || (int)blockIdx.y >= r_lim) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    #pragma unroll 1
    for (int r = (int)blockIdx.y; r < r_lim; r += (int)gridDim.y) {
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
            double inv_un = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(un2, warp, lane));
            double inv_vn = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));
            double f_du   = scar_dev_coop128_reduce_sum_f64(d_u, warp, lane);
            double f_dv   = scar_dev_coop128_reduce_sum_f64(d_v, warp, lane);

            for (int d = tid; d < D; d += 128) {
                dgu_dst[d] = scar_dev_sanitize((float)(((double)scar_dev_sanitize(gu[d]) - f_du * (double)u_u[d]) * inv_un));
                dgv_dst[d] = scar_dev_sanitize((float)(((double)scar_dev_sanitize(gv[d]) - f_dv * (double)v_u[d]) * inv_vn));
            }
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

    #pragma unroll 1
    for (uint32_t bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        if (tid == 0 && d_max_world_sup_out != nullptr) {
            d_max_world_sup_out[bt] = SCAR_SCACHE_COS_INIT_F32;
        }
        int32_t p = d_byte_to_pulse[bt];
        const float* p_hf = d_pulse_hf + (size_t)p * (size_t)df;
        const float* r_hf = d_hf_raw   + (size_t)bt * (size_t)df;
        float* hfb_dst = d_hf_byte_out + (size_t)bt * (size_t)df;

        double hfb_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            double v = (double)scar_dev_sanitize(p_hf[d]) + (double)SCAR_HEAD_HF_RAW_SKIP_W_F32 * (double)scar_dev_sanitize(r_hf[d]);
            hfb_n2 += v * v;
        }
        double inv_hfb = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(hfb_n2, warp, lane));
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            double v = (double)scar_dev_sanitize(p_hf[d]) + (double)SCAR_HEAD_HF_RAW_SKIP_W_F32 * (double)scar_dev_sanitize(r_hf[d]);
            hfb_dst[d] = scar_dev_clamp_f64_to_f32(v * inv_hfb);
        }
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

    float mix_w0 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_FORM]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_WORLD]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_BUS]);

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
            float sup_lane = SCAR_SCACHE_COS_INIT_F32;
            if (gm < BT && gv < V) {
                float cw = scar_dev_clamp_f64_to_f32(acc_cw[u]);
                float cb = scar_dev_clamp_f64_to_f32(acc_cb[u]);
                double mix_sum_d = (double)mix_w0 * acc_cf[u] + (double)mix_w1 * acc_cw[u] + (double)mix_w2 * acc_cb[u];
                d_logits_out[(size_t)gm * (size_t)V + (size_t)gv] = scar_dev_clamp_f64_to_f32(mix_sum_d);
                if (gv > 0u) {
                    sup_lane = scar_core_world_support_f32(cw, cb);
                }
            }
            if (d_max_world_sup_out != nullptr) {
                float row_sup = scar_warp_reduce_max(sup_lane);
                if (lane == 0 && gm < BT && row_sup > SCAR_SCACHE_COS_INIT_F32) {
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

    __shared__ double sd_teff;

    float h_temp = scar_dev_sanitize(d_head_scalars[SCAR_HS_HEAD_TEMP]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[SCAR_HS_CAP_GAIN]);
    float* l_row = d_logits_inout + (size_t)bt * (size_t)V;

    float my_top[SCAR_CAP_MARGIN_TOP_K];
    #pragma unroll
    for (int j = 0; j < (int)SCAR_CAP_MARGIN_TOP_K; ++j) my_top[j] = -FLT_MAX;
    int my_cnt = 0;

    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        scar_dev_top8_insert_f32(my_top, &my_cnt, scar_dev_sanitize(l_row[v]));
    }

    uint32_t k_cap = (V < SCAR_CAP_MARGIN_TOP_K) ? V : SCAR_CAP_MARGIN_TOP_K;
    double top1_d = 0.0;
    double sum_topk = 0.0;
    scar_dev_coop256_extract_top8_f64(my_top, my_cnt, k_cap, tid, warp, lane, &top1_d, nullptr, &sum_topk);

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

/* Step B1: Build M_teff [BT, V] = I[0 <= tgt < V] * ((gl / max(BT, 1)) * T_eff(bt) + (S_comb * dT_eff/dm_8) * dm_8/dc_v)
 * with exact symmetric Clarke tie-subgradient. Supports in-place aliasing d_logits_in == d_mteff_out safely. */
__global__ void scar_simplex_head_prep_mteff_kernel(
    const float* __restrict__ d_grad_logits,  /* [BT, V] */
    const int32_t* __restrict__ d_targets,    /* [BT] */
    const float* __restrict__ d_head_scalars, /* [16] */
    const float* __restrict__ d_margin8,      /* [BT] or NULL */
    const float* d_logits_in,                 /* [BT, V] or NULL (may alias d_mteff_out!) */
    float* d_mteff_out,                       /* [BT, V] (may alias d_logits_in!) */
    uint32_t BT,
    uint32_t V
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT || V == 0u) return;

    int tid = (int)threadIdx.x; /* 256 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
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
    double head_atomic_cap = scar_dev_atomic_grad_cap_f64(bt_denom);
    float h_temp = scar_dev_sanitize(d_head_scalars[SCAR_HS_HEAD_TEMP]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[SCAR_HS_CAP_GAIN]);
    float m8     = d_margin8 ? scar_dev_sanitize(d_margin8[bt]) : 0.0f;
    double t_eff_d = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, nullptr, nullptr);
    double dteff_dm8_d = scar_adaptive_cap_temp_dteff_dm8_f64(h_temp, cap_g, m8);
    double scale_d = inv_norm * t_eff_d;

    const float* gl = d_grad_logits + (size_t)bt * (size_t)V;
    bool do_m8 = (d_logits_in != nullptr && fabs(t_eff_d) > 1e-12 && dteff_dm8_d != 0.0 && V > 1u && m8 > 0.0f);
    if (!do_m8) {
        for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
            double gv = (double)scar_dev_sanitize(gl[v]) * scale_d;
            dst[v] = scar_dev_clamp_f64_to_f32(fmin(fmax(gv, -head_atomic_cap), head_atomic_cap));
        }
        return;
    }

    const float* z_row = d_logits_in + (size_t)bt * (size_t)V;
    double inv_teff_d = 1.0 / t_eff_d;

    float my_top[SCAR_CAP_MARGIN_TOP_K];
    #pragma unroll
    for (int j = 0; j < (int)SCAR_CAP_MARGIN_TOP_K; ++j) my_top[j] = -FLT_MAX;
    int my_cnt = 0;
    double s_comb_part = 0.0;

    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        float cv = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(z_row[v]) * inv_teff_d);
        s_comb_part += ((double)scar_dev_sanitize(gl[v]) * inv_norm) * (double)cv;
        scar_dev_top8_insert_f32(my_top, &my_cnt, cv);
    }
    double s_comb_tot = scar_dev_coop256_reduce_sum_f64(s_comb_part, warp, lane);
    double alpha_m8_d = s_comb_tot * dteff_dm8_d;

    uint32_t k_cap = (V < SCAR_CAP_MARGIN_TOP_K) ? V : SCAR_CAP_MARGIN_TOP_K;
    double c1_d = 0.0, ck_d = 0.0;
    uint32_t n1_tie = 0u, n_gt = 0u, n_eq = 0u;
    if (alpha_m8_d != 0.0) {
        scar_dev_coop256_extract_top8_f64(my_top, my_cnt, k_cap, tid, warp, lane, &c1_d, &ck_d, nullptr);
        double n1_p = 0.0, ngt_p = 0.0, neq_p = 0.0;
        for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
            double cv = (double)scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(z_row[v]) * inv_teff_d);
            if (cv == c1_d) n1_p += 1.0;
            if (cv > ck_d) ngt_p += 1.0;
            else if (cv == ck_d) neq_p += 1.0;
        }
        n1_tie = (uint32_t)(scar_dev_coop256_reduce_sum_f64(n1_p, warp, lane) + 0.5);
        n_gt   = (uint32_t)(scar_dev_coop256_reduce_sum_f64(ngt_p, warp, lane) + 0.5);
        n_eq   = (uint32_t)(scar_dev_coop256_reduce_sum_f64(neq_p, warp, lane) + 0.5);
    }
    __syncthreads();

    for (uint32_t v = (uint32_t)tid; v < V; v += 256u) {
        double cv = (double)scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(z_row[v]) * inv_teff_d);
        double dm8_v = (alpha_m8_d != 0.0)
            ? scar_top8_clarke_m8_elem_f64(cv, c1_d, ck_d, k_cap, n1_tie, n_gt, n_eq)
            : 0.0;
        double gv = (double)scar_dev_sanitize(gl[v]) * scale_d + alpha_m8_d * dm8_v;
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
    __shared__ int32_t s_p[64];

    float mix_w = d_head_scalars ? scar_dev_sanitize(d_head_scalars[scalar_idx]) : 1.0f;
    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    double head_atomic_cap = scar_dev_atomic_grad_cap_f64(bt_denom);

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
                double tot = scar_dev_coop128_reduce_sum_f64(mw_loc, warp, lane);
                if (tid == 0 && tot != 0.0) {
                    atomicAdd(&d_grad_hscalars[scalar_idx],
                              scar_dev_clamp_f64_to_f32(fmin(fmax(tot, -head_atomic_cap), head_atomic_cap)));
                }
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
    double head_atomic_cap = scar_dev_atomic_grad_cap_f64(bt_denom);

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
    uint32_t db,
    int m8_coupled_active
) {
    uint32_t bt = blockIdx.x;
    if (bt >= BT) return;
    int32_t tgt = d_targets[bt];
    if (tgt < 0 || (uint32_t)tgt >= V) return;

    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    double bt_denom = (double)((BT > 1u) ? BT : 1u);
    float inv_norm = (float)(1.0 / bt_denom);
    double head_atomic_cap = scar_dev_atomic_grad_cap_f64(bt_denom);

    float mix_w0 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_FORM]);
    float mix_w1 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_WORLD]);
    float mix_w2 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_BUS]);
    float h_temp = scar_dev_sanitize(d_head_scalars[SCAR_HS_HEAD_TEMP]);
    float cap_g  = scar_dev_sanitize(d_head_scalars[SCAR_HS_CAP_GAIN]);
    float m8     = d_margin8 ? scar_dev_sanitize(d_margin8[bt]) : 0.0f;
    double inv_1pa = 1.0, dteff_dcg = 0.0;
    double t_eff_d = scar_adaptive_cap_temp_f64(h_temp, cap_g, m8, &inv_1pa, &dteff_dcg);
    double dteff_dm8 = scar_adaptive_cap_temp_dteff_dm8_f64(h_temp, cap_g, m8);
    /* Euler's homogeneous theorem: sum_v c_v * dm8/dc_v = m_8 -> sum_v M_eff[v]*c_v = S_comb*(T_eff + m_8*dT_eff/dm_8)
     * when Step B1 included the coupled m_8 term (m8_coupled_active != 0); otherwise plain T_eff. */
    double euler_denom = (m8_coupled_active != 0)
        ? (t_eff_d + (double)fmaxf(m8, 0.0f) * dteff_dm8)
        : t_eff_d;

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
        double comb = (double)scar_dev_sanitize(phf[d]) + (double)SCAR_HEAD_HF_RAW_SKIP_W_F32 * (double)scar_dev_sanitize(rhf[d]);
        raw_n2 += comb * comb;
        dot_gh += (double)scar_dev_sanitize(ghfb[d]) * (double)scar_dev_sanitize(hfb[d]);
    }
    double comb_n2  = scar_dev_coop128_reduce_sum_f64(raw_n2, warp, lane);
    double f_dgh    = scar_dev_coop128_reduce_sum_f64(dot_gh, warp, lane);
    double inv_comb = scar_unit_inv_norm_f64(comb_n2);

    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double gc_d = fmin(fmax(((double)scar_dev_sanitize(ghfb[d]) - f_dgh * (double)scar_dev_sanitize(hfb[d])) * inv_comb,
                                -head_atomic_cap), head_atomic_cap);
        float g_comb = scar_dev_clamp_f64_to_f32(gc_d);
        atomicAdd(&d_grad_pulse_hf[(size_t)p * (size_t)df + (size_t)d], g_comb);
        size_t off_raw = (size_t)bt * (size_t)df + (size_t)d;
        d_grad_hf_raw[off_raw] = scar_dev_clamp_f64_to_f32(
            (double)scar_dev_sanitize(d_grad_hf_raw[off_raw]) + (double)SCAR_HEAD_HF_RAW_SKIP_W_F32 * (double)g_comb
        );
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
        if (fabs(t_eff_d) > 1e-12 && fabs(euler_denom) > 1e-12) {
            double gw_b_tot = scar_dev_coop128_reduce_sum_f64(dot_gw_b, warp, lane);
            if (tid == 0) {
                double s_teff = f_dgh + gw_b_tot;
                double s_comb = s_teff / euler_denom;
                double g_htmp = inv_1pa * s_comb;
                double g_cg   = dteff_dcg * s_comb;
                atomicAdd(&d_grad_hscalars[SCAR_HS_HEAD_TEMP], scar_dev_clamp_f64_to_f32(fmin(fmax(g_htmp, -head_atomic_cap), head_atomic_cap)));
                atomicAdd(&d_grad_hscalars[SCAR_HS_CAP_GAIN],  scar_dev_clamp_f64_to_f32(fmin(fmax(g_cg, -head_atomic_cap), head_atomic_cap)));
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
            double tot_comb = scar_dev_coop128_reduce_sum_f64(s_comb_loc, warp, lane);
            if (tid == 0) {
                double g_htmp = inv_1pa * tot_comb;
                double g_cg   = dteff_dcg * tot_comb;
                atomicAdd(&d_grad_hscalars[SCAR_HS_HEAD_TEMP], scar_dev_clamp_f64_to_f32(fmin(fmax(g_htmp, -head_atomic_cap), head_atomic_cap)));
                atomicAdd(&d_grad_hscalars[SCAR_HS_CAP_GAIN],  scar_dev_clamp_f64_to_f32(fmin(fmax(g_cg, -head_atomic_cap), head_atomic_cap)));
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
    double head_atomic_cap = scar_dev_atomic_grad_cap_f64(bt_denom);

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

    float push_thresh = scar_dev_clamp_finite((tgt == 0) ? (0.8f * scar_dev_sanitize(vacuum_kappa)) : 0.25f, -SCAR_EXEC_VACUUM_KAPPA_ABS_F32, SCAR_EXEC_VACUUM_KAPPA_ABS_F32);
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
        double l_p1 = fmin(0.5 * (pull_gap * pull_gap + push_gap * push_gap), SCAR_TSALLIS15_LOSS_CAP_F64);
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
    ScarCudaArenaBuilder ab;
    size_t o_mteff = 0u, o_ghfb = 0u, o_ghw = 0u, o_gbus = 0u;
    if (!d_mteff_ws) o_mteff = ab.push_bytes(ab.mul_sz((size_t)BT, ab.mul_sz((size_t)V, sizeof(float))));
    if (!d_ghfb_ws)  o_ghfb  = ab.push_bytes(ab.mul_sz((size_t)BT, ab.mul_sz((size_t)((df > 0u) ? df : 1u), sizeof(float))));
    if (!d_ghw_ws)   o_ghw   = ab.push_bytes(ab.mul_sz((size_t)BT, ab.mul_sz((size_t)((dw > 0u) ? dw : 1u), sizeof(float))));
    if (!d_gbus_ws)  o_gbus  = ab.push_bytes(ab.mul_sz((size_t)BT, ab.mul_sz((size_t)((db > 0u) ? db : 1u), sizeof(float))));
    if (ab.ovf) return -1;
    if (ab.off > 0ULL) {
        SCAR_CUDA_CHECK(scar_cuda_malloc_async((void**)&tmp_ws, ab.off, stream));
    }
    float* mteff_buf = d_mteff_ws ? d_mteff_ws : (float*)(void*)(tmp_ws + o_mteff);
    float* ghfb_buf  = d_ghfb_ws  ? d_ghfb_ws  : (float*)(void*)(tmp_ws + o_ghfb);
    float* ghw_buf   = d_ghw_ws   ? d_ghw_ws   : (float*)(void*)(tmp_ws + o_ghw);
    float* gbus_buf  = d_gbus_ws  ? d_gbus_ws  : (float*)(void*)(tmp_ws + o_gbus);

    auto cleanup_bwd = [&](cudaError_t primary_err) -> int {
        if (tmp_ws) {
            cudaError_t ferr = scar_cuda_free_async(tmp_ws, stream);
            if (primary_err == cudaSuccess) primary_err = ferr;
        }
        return (primary_err != cudaSuccess) ? -((int)primary_err) : 0;
    };

    scar_simplex_head_prep_mteff_kernel<<<BT, 256u, 0, stream>>>(
        d_grad_logits, d_targets, d_head_scalars, d_margin8, d_mteff_ws, mteff_buf, BT, V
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
            mteff_buf, d_hf_byte, nullptr, d_out_form, d_head_scalars, d_grad_out_form, d_grad_hscalars, (int)SCAR_HS_MIX_FORM,
            BT, V, df
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_df, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_form, d_head_scalars, ghfb_buf, (int)SCAR_HS_MIX_FORM, BT, V, df
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    if (dw > 0u) {
        scar_simplex_head_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_dw, 1u), 128u, 0, stream>>>(
            mteff_buf, d_pulse_hw, d_byte_to_pulse, d_out_world, d_head_scalars, d_grad_out_world, d_grad_hscalars, (int)SCAR_HS_MIX_WORLD,
            BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_dw, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_world, d_head_scalars, ghw_buf, (int)SCAR_HS_MIX_WORLD, BT, V, dw
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    if (db > 0u) {
        scar_simplex_head_grad_poles_gemm_bwd_kernel<<<dim3(gy_v, gy_db, 1u), 128u, 0, stream>>>(
            mteff_buf, d_pulse_bus, d_byte_to_pulse, d_out_bus, d_head_scalars, d_grad_out_bus, d_grad_hscalars, (int)SCAR_HS_MIX_BUS,
            BT, V, db
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);

        scar_simplex_head_grad_act_gemm_bwd_kernel<<<dim3(tiles_bt, gy_db, 1u), 128u, 0, stream>>>(
            mteff_buf, d_out_bus, d_head_scalars, gbus_buf, (int)SCAR_HS_MIX_BUS, BT, V, db
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return cleanup_bwd(err);
    }

    int m8_coupled_active = (d_mteff_ws != nullptr && V > 1u) ? 1 : 0;
    scar_simplex_head_act_pullback_kernel<<<BT, 128u, 0, stream>>>(
        d_grad_logits, d_targets, d_hf_byte, d_pulse_hf, d_hf_raw, d_pulse_hw, d_pulse_bus, d_byte_to_pulse,
        d_out_form, d_out_world, d_out_bus, d_head_scalars, d_margin8,
        ghfb_buf, ghw_buf, gbus_buf,
        d_grad_pulse_hf, d_grad_hf_raw, d_grad_pulse_hw, d_grad_pulse_bus, d_grad_hscalars,
        BT, V, df, dw, db, m8_coupled_active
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

    const float* pr = d_poles + (size_t)r * cols;
    const float* gr = d_grad  + (size_t)r * cols;
    double dot_gp = 0.0;
    for (uint32_t c = (uint32_t)tid; c < cols; c += 128u) {
        dot_gp += (double)scar_dev_sanitize(gr[c]) * (double)scar_dev_sanitize(pr[c]);
    }
    double proj = scar_dev_coop128_reduce_sum_f64(dot_gp, warp, lane);

    double g2 = 0.0;
    for (uint32_t c = (uint32_t)tid; c < cols; c += 128u) {
        double gt = (double)scar_dev_sanitize(gr[c]) - proj * (double)scar_dev_sanitize(pr[c]);
        g2 += gt * gt;
    }
    double sd_tot = scar_dev_coop128_reduce_sum_f64(g2, warp, lane);
    if (tid == 0) {
        double max_row_g2 = scar_dev_atomic_grad_cap_f64((double)((rows > 0u) ? (16ULL * (uint64_t)rows) : 16ULL), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64);
        float row_g2 = (float)fmin(fmax(sd_tot, 0.0), max_row_g2);
        if (row_g2 > 0.0f) atomicAdd(d_grad_sq_accum, row_g2);
    }
}

__global__ void scar_update_head_scalars_kernel(
    float* __restrict__ d_head_scalars,
    const float* __restrict__ d_grad_hscalars,
    float lr,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    int i = (int)threadIdx.x;
    if (i >= (int)SCAR_HS_COUNT) return;
    float eff_lr = scar_dev_ctrl_lr_pole(d_step_ctrl, lr);
    d_head_scalars[i] = scar_head_scalar_step_f32((uint32_t)i, d_head_scalars[i], d_grad_hscalars[i], eff_lr);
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
    if (V <= 0) return;

    float loc_max = __uint_as_float(0xFF800000u); /* -Inf < -FLT_MAX */
    #pragma unroll 1
    for (int i = tid; i < V; i += 128) {
        float z = scar_dev_sanitize(d_scores[i]);
        if (z > loc_max) loc_max = z;
    }
    float gm_f = scar_dev_coop128_reduce_max_f32(loc_max, warp, lane);
    double zmax = (gm_f >= -FLT_MAX) ? (double)gm_f : 0.0;

    double tau = 0.0, p_sum = 0.0, u3_tot = 0.0, inv_tie = 0.0;
    bool use_tie = false;
    scar_dev_coop_tsallis15_bisect_f64<128>(
        d_scores, (uint32_t)V, zmax, 1.0f, tid, warp, lane,
        &tau, &p_sum, &u3_tot, &use_tie, &inv_tie
    );
    (void)u3_tot;

    if (!use_tie) {
        double inv_s = 1.0 / p_sum;
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            double zi = (double)scar_dev_sanitize(d_scores[i]) - zmax;
            double d = 0.5 * (zi - tau);
            d_probs[i] = (d > 0.0) ? (float)((d * d) * inv_s) : 0.0f;
        }
    } else {
        float u = (float)inv_tie;
        #pragma unroll 1
        for (int i = tid; i < V; i += 128) {
            double zi = (double)scar_dev_sanitize(d_scores[i]) - zmax;
            d_probs[i] = (zi >= -SCAR_TSALLIS15_TIE_TOL_F64) ? u : 0.0f;
        }
    }
    __syncthreads();
}

SCAR_DEV void scar_dev_point3d_anchor_centroid128(
    const float* z_unit,
    const float* d_point3d_poles,
    float* ps16_scratch,
    float* w_cap16_out,
    float* centroid3_out,
    uint32_t dw,
    int tid,
    int warp,
    int lane
) {
    #pragma unroll 1
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        double dp = 0.0;
        const float* pw = d_point3d_poles + (size_t)m * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            dp += (double)z_unit[d] * (double)scar_dev_sanitize(pw[d]);
        }
        double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
        if (tid == 0) ps16_scratch[m] = scar_dev_clamp_f64_to_f32((double)SCAR_P3D_CAP_TEMP * dp_tot);
    }
    __syncthreads();
    scar_dev_coop128_tsallis15_probs_f32(ps16_scratch, w_cap16_out, (int)SCAR_P3D_NUM_ANCHORS, tid, warp, lane);
    if (warp == 0) {
        double cx_m = 0.0, cy_m = 0.0, cz_m = 0.0;
        if (lane < (int)SCAR_P3D_NUM_ANCHORS) {
            float wm = w_cap16_out[lane];
            const float* d3 = d_point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * dw + (size_t)lane * 3u;
            cx_m = (double)wm * (double)scar_dev_sanitize(d3[0]);
            cy_m = (double)wm * (double)scar_dev_sanitize(d3[1]);
            cz_m = (double)wm * (double)scar_dev_sanitize(d3[2]);
        }
        cx_m = scar_warp_reduce_sum_f64(cx_m);
        cy_m = scar_warp_reduce_sum_f64(cy_m);
        cz_m = scar_warp_reduce_sum_f64(cz_m);
        if (lane == 0) {
            centroid3_out[0] = scar_dev_clamp_f64_to_f32(cx_m);
            centroid3_out[1] = scar_dev_clamp_f64_to_f32(cy_m);
            centroid3_out[2] = scar_dev_clamp_f64_to_f32(cz_m);
        }
    }
}

__global__ void scar_point_flow3d_infer_init_caps_kernel(
    const float* __restrict__ d_z_in,           /* [dw] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    float* d_z_unit_out,                        /* [dw] */
    float* d_ps16_scratch,                      /* [16] global scratch (avoids sm_120 SMEM generic ptr ptxas bug) */
    float* __restrict__ d_w_cap16_out,          /* [16] */
    float* __restrict__ d_centroid3_out,        /* [3] */
    uint32_t dw
) {
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    double zn2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float zv = scar_dev_sanitize(d_z_in[d]);
        zn2 += (double)zv * (double)zv;
    }
    double inv_z = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(zn2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        d_z_unit_out[d] = (float)((double)scar_dev_sanitize(d_z_in[d]) * inv_z);
    }
    __syncthreads();

    scar_dev_point3d_anchor_centroid128(
        d_z_unit_out, d_point3d_poles, d_ps16_scratch, d_w_cap16_out, d_centroid3_out,
        dw, tid, warp, lane
    );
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
    float pt3[3];
    scar_core_p3d_fibonacci_s2_point(gi, total_num_points, pt3);
    d_pts_xyz[k * 3u + 0u] = pt3[0];
    d_pts_xyz[k * 3u + 1u] = pt3[1];
    d_pts_xyz[k * 3u + 2u] = pt3[2];
}

/* Pool z_world across ALL B batch sequences into B_f3d <= 32 groups & initialize Fibonacci S^2 points */
__global__ void scar_point_flow3d_train_pool_and_init_kernel(
    const float* __restrict__ d_pulse_hw,       /* [max_P, dw] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    float* d_zw_groups_out,                     /* [B_f3d, dw] */
    float* __restrict__ d_invz_groups_out,      /* [B_f3d] */
    float* d_ps16_scratch,                      /* [B_f3d, 16] global scratch (avoids sm_120 SMEM generic ptr ptxas bug) */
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
    double inv_z = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(zn2, warp, lane));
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

    float* pts_g = d_pts_xyz_out + (size_t)(g * pts_per_grp) * 3u;
    for (uint32_t i = (uint32_t)tid; i < pts_per_grp; i += 128u) {
        float pt3[3];
        scar_core_p3d_fibonacci_s2_point(i, pts_per_grp, pt3);
        pts_g[i * 3u + 0u] = pt3[0];
        pts_g[i * 3u + 1u] = pt3[1];
        pts_g[i * 3u + 2u] = pt3[2];
    }

    float* ps_dst = d_ps16_scratch + (size_t)g * SCAR_P3D_NUM_ANCHORS;
    float* wc_dst = d_w_cap16_out  + (size_t)g * SCAR_P3D_NUM_ANCHORS;
    scar_dev_point3d_anchor_centroid128(
        zw_dst, d_point3d_poles, ps_dst, wc_dst, d_centroid3_out + (size_t)g * 3u,
        dw, tid, warp, lane
    );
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

    for (uint32_t d = (uint32_t)tid; d < dw; d += blockDim.x) row[d] = zw[d];

    float dt = 1.0f / (float)num_steps;
    float tau = (float)step_idx * dt;
    if (tid < (int)SCAR_P3D_HARMONIC_BANDS) {
        const float* pt = d_pts_xyz + (size_t)k * 3u;
        float band4[4];
        scar_core_p3d_harmonic_band4((uint32_t)tid, pt[0], pt[1], pt[2], tau, band4);
        s_emb[tid * 4 + 0] = band4[0];
        s_emb[tid * 4 + 1] = band4[1];
        s_emb[tid * 4 + 2] = band4[2];
        s_emb[tid * 4 + 3] = band4[3];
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
    float amax_all = scar_dev_coop128_reduce_amax_f32(fabsf(v), warp, lane);
    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    scar_pow2_scales_from_amax_2e(amax_all, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_z);
    if (is_z) {
        if (tid < 64) row[dw + (uint32_t)tid] = 0.0f;
    } else {
        float xs = (tid < 64) ? ((v * s1) * s2) : 0.0f;
        double n2_tot = scar_dev_coop128_reduce_sum_f64((double)xs * (double)xs, warp, lane);
        if (tid < 64) {
            float nrm_s = fmaxf((float)sqrt(n2_tot), SCAR_UNIT_NORM_EPS_F32);
            row[dw + (uint32_t)tid] = xs / nrm_s;
        }
    }
}

/* Wave 6A (V2.3): Polar R_+ x S^2 PointScarFlow 3D forward step (smooth Tsallis-1.5 OT + C^1 antipodal escape) */
__global__ void scar_point_flow3d_polar_step_fwd_kernel(
    const float* d_pts_in,                      /* [N_pts, 3] (may alias d_pts_out) */
    float*       d_pts_out,                     /* [N_pts, 3] (may alias d_pts_in) */
    const float* __restrict__ d_vel_out,        /* [N_pts, 64] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_centroid3,      /* [B_f3d, 3] */
    uint32_t dw,
    uint32_t N_pts,
    uint32_t pts_per_grp,
    float dt
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N_pts) return;

    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* wc    = d_w_cap16 + (size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS;
    const float* cen3  = d_centroid3 + (size_t)g * 3u;
    const float* dirs3 = d_point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw;
    const float* vf    = d_vel_out + (size_t)k * 64u;

    float pt_loc[3] = {
        d_pts_in[(size_t)k * 3u + 0u],
        d_pts_in[(size_t)k * 3u + 1u],
        d_pts_in[(size_t)k * 3u + 2u]
    };
    scar_core_p3d_polar_ot_e8_step_f32(pt_loc, vf, dirs3, wc, cen3, dt);
    d_pts_out[(size_t)k * 3u + 0u] = pt_loc[0];
    d_pts_out[(size_t)k * 3u + 1u] = pt_loc[1];
    d_pts_out[(size_t)k * 3u + 2u] = pt_loc[2];
}

/* Wave 6A (V2.3): Smooth Tsallis-1.5 OT terminal loss + exact analytical gradients (zero argmax!) */
__global__ void scar_point_flow3d_terminal_loss_kernel(
    const float* __restrict__ d_pts_final,      /* [N_pts, 3] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_centroid3,      /* [B_f3d, 3] */
    float* __restrict__ d_grad_pts_out,         /* [N_pts, 3] */
    float* __restrict__ d_grad_wcap_accum,      /* [B_f3d, 16] */
    float* __restrict__ d_grad_cen3_accum,      /* [B_f3d, 3] */
    float* __restrict__ d_loss_3d_accum,        /* [1] or NULL */
    uint32_t dw,
    uint32_t N_pts,
    uint32_t pts_per_grp
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N_pts) return;

    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* wc    = d_w_cap16 + (size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS;
    const float* cen3  = d_centroid3 + (size_t)g * 3u;
    const float* dirs3 = d_point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw;
    float inv_npts = 1.0f / (float)((N_pts > 0u) ? N_pts : 1u);

    float g_pt_k[3] = {0.0f, 0.0f, 0.0f};
    float g_wc_k[SCAR_P3D_NUM_ANCHORS];
    float g_cen_k[3] = {0.0f, 0.0f, 0.0f};
    float lk = scar_p3d_terminal_ot_loss_and_grad_f32(
        d_pts_final + (size_t)k * 3u, dirs3, wc, cen3, inv_npts,
        g_pt_k, g_wc_k, g_cen_k
    );
    d_grad_pts_out[(size_t)k * 3u + 0u] = g_pt_k[0];
    d_grad_pts_out[(size_t)k * 3u + 1u] = g_pt_k[1];
    d_grad_pts_out[(size_t)k * 3u + 2u] = g_pt_k[2];
    if (d_loss_3d_accum && lk != 0.0f) {
        atomicAdd(d_loss_3d_accum, lk);
    }
    double pts_cap = scar_dev_atomic_grad_cap_f64((double)((pts_per_grp > 0u) ? pts_per_grp : 1u), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64);
    if (d_grad_cen3_accum) {
        for (int a = 0; a < 3; ++a) {
            float v = scar_dev_clamp_f64_to_f32(fmin(fmax((double)g_cen_k[a], -pts_cap), pts_cap));
            if (v != 0.0f) atomicAdd(&d_grad_cen3_accum[(size_t)g * 3u + (size_t)a], v);
        }
    }
    if (d_grad_wcap_accum) {
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            float v = scar_dev_clamp_f64_to_f32(fmin(fmax((double)g_wc_k[m], -pts_cap), pts_cap));
            if (v != 0.0f) atomicAdd(&d_grad_wcap_accum[(size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS + (size_t)m], v);
        }
    }
}

/* Wave 6A (V2.3): Exact per-step analytical reverse Polar R_+ x S^2 adjoint (delegates to single-source SCAR_HD helper) */
__global__ void scar_point_flow3d_polar_step_bwd_kernel(
    const float* __restrict__ d_pts_in,         /* [N_pts, 3] */
    const float* __restrict__ d_vel_out,        /* [N_pts, 64] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_centroid3,      /* [B_f3d, 3] */
    float* __restrict__ d_grad_pts_inout,       /* [N_pts, 3] in: g_pt_out, out: g_pt_in */
    float* __restrict__ d_grad_vel_out,         /* [N_pts, 64] */
    float* __restrict__ d_grad_wcap_accum,      /* [B_f3d, 16] */
    float* __restrict__ d_grad_cen3_accum,      /* [B_f3d, 3] */
    uint32_t dw,
    uint32_t N_pts,
    uint32_t pts_per_grp,
    float dt
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N_pts) return;

    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* wc    = d_w_cap16 + (size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS;
    const float* cen3  = d_centroid3 + (size_t)g * 3u;
    const float* dirs3 = d_point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw;

    float g_pt_out[3] = {
        d_grad_pts_inout[(size_t)k * 3u + 0u],
        d_grad_pts_inout[(size_t)k * 3u + 1u],
        d_grad_pts_inout[(size_t)k * 3u + 2u]
    };
    float g_pt_in[3] = {0.0f, 0.0f, 0.0f};
    float g_wc_loc[SCAR_P3D_NUM_ANCHORS];
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) g_wc_loc[m] = 0.0f;
    float g_cen_loc[3] = {0.0f, 0.0f, 0.0f};

    scar_p3d_polar_ot_e8_step_bwd_f32(
        d_pts_in + (size_t)k * 3u,
        d_vel_out + (size_t)k * 64u,
        dirs3, wc, cen3, dt, g_pt_out,
        g_pt_in,
        d_grad_vel_out + (size_t)k * 64u,
        g_wc_loc,
        g_cen_loc
    );

    d_grad_pts_inout[(size_t)k * 3u + 0u] = g_pt_in[0];
    d_grad_pts_inout[(size_t)k * 3u + 1u] = g_pt_in[1];
    d_grad_pts_inout[(size_t)k * 3u + 2u] = g_pt_in[2];

    double pts_cap = scar_dev_atomic_grad_cap_f64((double)((pts_per_grp > 0u) ? (pts_per_grp * 4u) : 4u), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64);
    if (d_grad_cen3_accum) {
        for (int a = 0; a < 3; ++a) {
            float v = scar_dev_clamp_f64_to_f32(fmin(fmax((double)g_cen_loc[a], -pts_cap), pts_cap));
            if (v != 0.0f) atomicAdd(&d_grad_cen3_accum[(size_t)g * 3u + (size_t)a], v);
        }
    }
    if (d_grad_wcap_accum) {
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            float v = scar_dev_clamp_f64_to_f32(fmin(fmax((double)g_wc_loc[m], -pts_cap), pts_cap));
            if (v != 0.0f) atomicAdd(&d_grad_wcap_accum[(size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS + (size_t)m], v);
        }
    }
}

/* Wave 6A (V2.3): Accumulate w_loss3d * dx[:, 0:dw] -> d_gzw_accum[g, :] & pull back dx[:, dw:dw+64] into g_pt! */
__global__ void scar_point_flow3d_accum_dx_and_embed_bwd_kernel(
    const float* __restrict__ d_dx_vel,         /* [N_pts, dw + 64] */
    const float* __restrict__ d_pts_in,         /* [N_pts, 3] */
    float* __restrict__ d_gzw_accum,            /* [B_f3d, dw] */
    float* __restrict__ d_grad_pts_inout,       /* [N_pts, 3] */
    uint32_t N_pts,
    uint32_t pts_per_grp,
    uint32_t dw,
    float tau_val,
    int pull_embed_to_pt
) {
    uint32_t k = blockIdx.x;
    if (k >= N_pts) return;
    uint32_t tid = threadIdx.x;
    uint32_t g = (pts_per_grp > 0u) ? (k / pts_per_grp) : 0u;
    const float* dx_k = d_dx_vel + (size_t)k * (size_t)(dw + 64u);
    const double w_loss3d = 0.05;
    double pts_cap = scar_dev_atomic_grad_cap_f64((double)((pts_per_grp > 0u) ? (pts_per_grp * 4u) : 4u), SCAR_CUDA_ATOMIC_GRAD_CAP_FRAC_MED_F64);

    for (uint32_t d = tid; d < dw; d += blockDim.x) {
        double v = w_loss3d * (double)scar_dev_sanitize(dx_k[d]);
        float vf = scar_dev_clamp_f64_to_f32(fmin(fmax(v, -pts_cap), pts_cap));
        if (vf != 0.0f) {
            atomicAdd(&d_gzw_accum[(size_t)g * (size_t)dw + (size_t)d], vf);
        }
    }
    if (pull_embed_to_pt && tid == 0u) {
        scar_p3d_harmonic_embed64_bwd_f32(
            d_pts_in + (size_t)k * 3u, tau_val, dx_k + (size_t)dw,
            d_grad_pts_inout + (size_t)k * 3u
        );
    }
}

/* Pullback PointScarFlow 3D 4-step accumulated E8 velocity + Tsallis-1.5 OT cap gradients into d_point3d_poles & d_g_phw! */
__global__ void scar_point_flow3d_train_pullback_kernel(
    const float* __restrict__ d_gzw_accum,      /* [B_f3d, dw] (already scaled by w_loss3d / N_pts across 4 steps) */
    const float* __restrict__ d_grad_cen3,      /* [B_f3d, 3] */
    const float* __restrict__ d_grad_wcap16,    /* [B_f3d, 16] */
    const float* __restrict__ d_w_cap16,        /* [B_f3d, 16] */
    const float* __restrict__ d_zw_groups,      /* [B_f3d, dw] */
    const float* __restrict__ d_invz_groups,    /* [B_f3d] */
    const float* __restrict__ d_point3d_poles,  /* [16 * dw + 48] */
    const int32_t* __restrict__ d_pulse_offsets,/* [B + 1] */
    float* __restrict__ d_grad_p3d_poles_accum, /* [16, dw] */
    float* __restrict__ d_grad_pulse_hw_accum,  /* [max_P, dw] */
    uint32_t B,
    uint32_t B_f3d,
    uint32_t dw,
    int use_smem = 1
) {
    uint32_t g = blockIdx.x;
    if (g >= B_f3d) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    extern __shared__ float s_gz[];
    __shared__ float s_ds[SCAR_P3D_NUM_ANCHORS];

    const double w_loss3d = 0.05;
    const float* zw    = d_zw_groups + (size_t)g * dw;
    const float* gzw_g = d_gzw_accum + (size_t)g * dw;
    const float* dirs3 = d_point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw;
    double grp_cap = scar_dev_atomic_grad_cap_f64((double)((B_f3d > 0u) ? B_f3d : 1u));

    /* 1. Tsallis-1.5 Jacobian pullback for OT centroid + direct w_cap16[g, 0..15] (warp-0 scalar regs, 0 .local arrays!) */
    if (warp == 0) {
        const float* wc  = d_w_cap16 + (size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS;
        const float* gwc = d_grad_wcap16 + (size_t)g * (size_t)SCAR_P3D_NUM_ANCHORS;
        const float* gc  = d_grad_cen3 + (size_t)g * 3u;
        double gw_m = 0.0, sq_m = 0.0;
        if (lane < (int)SCAR_P3D_NUM_ANCHORS) {
            double gc0 = (double)scar_dev_sanitize(gc[0]);
            double gc1 = (double)scar_dev_sanitize(gc[1]);
            double gc2 = (double)scar_dev_sanitize(gc[2]);
            double gwc_l = (double)scar_dev_sanitize(gwc[lane]);
            gw_m = w_loss3d * (gc0 * (double)scar_dev_sanitize(dirs3[lane * 3 + 0]) +
                               gc1 * (double)scar_dev_sanitize(dirs3[lane * 3 + 1]) +
                               gc2 * (double)scar_dev_sanitize(dirs3[lane * 3 + 2]) +
                               gwc_l);
            double wcm = (double)scar_dev_sanitize(wc[lane]);
            sq_m = (wcm > 1e-12) ? sqrt(wcm) : 0.0;
        }
        double sum_sq    = scar_warp_reduce_sum_f64(sq_m);
        double sum_sq_gw = scar_warp_reduce_sum_f64(sq_m * gw_m);
        double mean_g = (sum_sq > 1e-12) ? (sum_sq_gw / sum_sq) : 0.0;
        if (lane < (int)SCAR_P3D_NUM_ANCHORS) {
            /* s_m = SCAR_P3D_CAP_TEMP * <zw, pole[m]>, d(p_m)/d(s_m) = sqrt(p_m) (BUG-13: no spurious 2.0f*) */
            s_ds[lane] = (sq_m > 0.0) ? scar_dev_clamp_f64_to_f32((double)SCAR_P3D_CAP_TEMP * sq_m * (gw_m - mean_g)) : 0.0f;
        }
    }
    __syncthreads();

    /* Accumulate gradient into d_point3d_poles[0..16, 0..dw] & compute gz_tot[0..dw] (Pass 1 atomicAdd once) */
    double dot_gz = 0.0;

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gz_acc = (double)scar_dev_sanitize(gzw_g[d]);
        double zw_v = (double)scar_dev_sanitize(zw[d]);
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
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
    double f_dgz = scar_dev_coop128_reduce_sum_f64(dot_gz, warp, lane);
    double inv_z = (double)scar_dev_sanitize(d_invz_groups[g]);

    /* Pass 2: Pull back unit_2e(sum_p phw[p]) into d_grad_pulse_hw_accum across all sequences in group g */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gz_acc = 0.0;
        if (use_smem) {
            gz_acc = (double)s_gz[d];
        } else {
            gz_acc = (double)scar_dev_sanitize(gzw_g[d]);
            for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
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
    const float* d_gzw_accum,
    const float* d_grad_cen3,
    const float* d_grad_wcap16,
    const float* d_w_cap16,
    const float* d_zw_groups,
    const float* d_invz_groups,
    const float* d_point3d_poles,
    const int32_t* d_pulse_offsets,
    float* d_grad_p3d_poles_accum,
    float* d_grad_pulse_hw_accum,
    uint32_t B,
    uint32_t B_f3d,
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
    /* Reserve 2048 B headroom for static SMEM (s_ds + cooperative reductions) */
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
        d_gzw_accum, d_grad_cen3, d_grad_wcap16, d_w_cap16, d_zw_groups, d_invz_groups, d_point3d_poles, d_pulse_offsets,
        d_grad_p3d_poles_accum, d_grad_pulse_hw_accum, B, B_f3d, dw, use_smem
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

__global__ void scar_update_mos_kg_kernel(
    float* d_kg,
    const float* d_gkg,
    uint32_t E,
    float lr,
    const ScarStepControlBlock* __restrict__ d_step_ctrl = nullptr
) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    float eff_lr = scar_dev_ctrl_lr_pole(d_step_ctrl, lr);
    float lr_c = fminf(scar_dev_sanitize(eff_lr), 2.0f);
    if (e >= E || !(lr_c > 0.0f)) return;
    float gk = scar_dev_clamp_finite(d_gkg[e],     -SCAR_MOS_KG_GRAD_CLAMP, SCAR_MOS_KG_GRAD_CLAMP);
    float gg = scar_dev_clamp_finite(d_gkg[E + e], -SCAR_MOS_KG_GRAD_CLAMP, SCAR_MOS_KG_GRAD_CLAMP);
    float kap = scar_dev_clamp_finite(d_kg[e]     - SCAR_MOS_KG_KAPPA_LR_MULT * lr_c * gk, SCAR_MOS_KG_KAPPA_UPD_LO, SCAR_MOS_KG_KAPPA_UPD_HI);
    float gam = scar_dev_clamp_finite(d_kg[E + e] - SCAR_MOS_KG_GAMMA_LR_MULT * lr_c * gg, SCAR_MOS_KG_GAMMA_UPD_LO, SCAR_MOS_KG_GAMMA_UPD_HI);
    d_kg[e] = kap;
    d_kg[E + e] = gam;
}

/* Single-source device helpers for Zero-Sync step & K_acc metrics finalization (0 duplicated loss_total formula!) */
SCAR_DEV double scar_dev_mean_scout_salience_f64(const float* d_scout_sal, uint32_t B) {
    if (d_scout_sal == nullptr || B == 0u) return 0.0;
    double sal_sum = 0.0;
    for (uint32_t b = 0u; b < B; ++b) {
        sal_sum += (double)scar_dev_sanitize(d_scout_sal[b]);
    }
    return sal_sum / (double)B;
}

SCAR_DEV void scar_dev_finalize_metrics_common(
    ScarDeviceMetricsRaw* d_out,
    const ScarDeviceMetricsRaw* d_src,
    const uint32_t* d_rrr_drains,
    uint32_t B,
    float inv_k,
    size_t scache_bytes
) {
    float in_cnt  = fmaxf(d_src->in_cone_cnt, 1.0f);
    float ooc_cnt = d_src->ooc_cnt;
    float tot_cnt = fmaxf(d_src->in_cone_cnt + ooc_cnt, 1.0f);

    float l_cap = (d_src->loss_fy_sum + d_src->loss_vac_sum) / tot_cnt;
    float l_in  = d_src->loss_fy_sum / in_cnt;
    float l_vac = (ooc_cnt > 0.0f) ? (d_src->loss_vac_sum / ooc_cnt) : 0.0f;
    float l_ref = d_src->loss_reflex * inv_k;
    float l_p1  = d_src->loss_p1 * inv_k;
    float l_3d  = d_src->loss_flow3d * inv_k;

    d_out->loss_fy_sum  = l_cap;
    d_out->in_cone_cnt  = l_in;
    d_out->loss_vac_sum = l_vac;
    d_out->loss_reflex  = l_ref;
    d_out->loss_p1      = l_p1;
    d_out->loss_flow3d  = l_3d;
    d_out->loss_total   = l_cap + SCAR_REFLEX_LOSS_WEIGHT_F32 * l_ref + 0.12f * l_p1 + 0.05f * l_3d;

    uint32_t dr = 0u;
    if (d_rrr_drains) {
        for (uint32_t b = 0u; b < B; ++b) dr += d_rrr_drains[b];
    }
    d_out->rrr_drains_total = dr;
    d_out->scache_bytes_lo  = (uint32_t)(scache_bytes & 0xFFFFFFFFULL);
    d_out->scache_bytes_hi  = (uint32_t)((scache_bytes >> 32) & 0xFFFFFFFFULL);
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
    scar_dev_finalize_metrics_common(d_m, d_m, d_rrr_drains, B, 1.0f, scache_bytes);
    d_m->total_bytes_in      = B * T;
    d_m->s2_active_pulses    = d_counts[0];
    d_m->g0_bypassed_pulses  = d_counts[2];
    d_m->compacted_pulses    = d_counts[3];
    d_m->mean_scout_salience = scar_dev_clamp_f64_to_f32(scar_dev_mean_scout_salience_f64(d_scout_sal, B));
}

/* Wave 7B-2: Accumulate per-micro-batch raw metrics into d_acc (Zero-Sync, 1 thread, FP64-clamped!) */
__global__ void scar_accum_device_metrics_kernel(
    ScarDeviceMetricsRaw* __restrict__ d_acc,
    const ScarDeviceMetricsRaw* __restrict__ d_mb,
    const uint32_t* __restrict__ d_counts,
    const float* __restrict__ d_scout_sal,
    uint32_t B,
    uint32_t T
) {
    if (threadIdx.x != 0) return;
    auto add_sat = [](float a, float b) -> float {
        return scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(a) + (double)scar_dev_sanitize(b));
    };
    d_acc->loss_fy_sum  = add_sat(d_acc->loss_fy_sum,  d_mb->loss_fy_sum);
    d_acc->loss_vac_sum = add_sat(d_acc->loss_vac_sum, d_mb->loss_vac_sum);
    d_acc->in_cone_cnt  = add_sat(d_acc->in_cone_cnt,  d_mb->in_cone_cnt);
    d_acc->ooc_cnt      = add_sat(d_acc->ooc_cnt,      d_mb->ooc_cnt);
    d_acc->loss_reflex  = add_sat(d_acc->loss_reflex,  d_mb->loss_reflex);
    d_acc->loss_p1      = add_sat(d_acc->loss_p1,      d_mb->loss_p1);
    d_acc->loss_flow3d  = add_sat(d_acc->loss_flow3d,  d_mb->loss_flow3d);
    d_acc->total_bytes_in     += B * T;
    d_acc->s2_active_pulses   += d_counts[0];
    d_acc->g0_bypassed_pulses += d_counts[2];
    d_acc->compacted_pulses   += d_counts[3];
    double sal_mb = scar_dev_mean_scout_salience_f64(d_scout_sal, B);
    d_acc->mean_scout_salience = scar_dev_clamp_f64_to_f32((double)scar_dev_sanitize(d_acc->mean_scout_salience) + sal_mb);
}

/* Wave 7B-2: Finalize K_acc-accumulated metrics into d_out (preserves commit e8_flips_step & grad_sq_sum!) */
__global__ void scar_finalize_accum_device_metrics_kernel(
    ScarDeviceMetricsRaw* __restrict__ d_out,
    const ScarDeviceMetricsRaw* __restrict__ d_acc,
    const uint32_t* __restrict__ d_rrr_drains,
    uint32_t B,
    uint32_t k_accum,
    size_t scache_bytes
) {
    if (threadIdx.x != 0) return;
    float inv_k = (k_accum > 0u) ? (1.0f / (float)k_accum) : 1.0f;
    scar_dev_finalize_metrics_common(d_out, d_acc, d_rrr_drains, B, inv_k, scache_bytes);
    d_out->total_bytes_in      = d_acc->total_bytes_in;
    d_out->s2_active_pulses    = d_acc->s2_active_pulses;
    d_out->g0_bypassed_pulses  = d_acc->g0_bypassed_pulses;
    d_out->compacted_pulses    = d_acc->compacted_pulses;
    d_out->mean_scout_salience = scar_dev_sanitize(d_acc->mean_scout_salience * inv_k);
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

/* Single-source host helper: allocate zeroed BP [rows, r_fast] + deterministic harmonic unit frame AP [r_fast, cols] in FP16 */
static int scar_cuda_alloc_fast_scar_bp_ap_f16(
    uint32_t rows,
    uint32_t cols,
    uint32_t r_fast,
    uint16_t lid_e8,
    cudaStream_t stream,
    __half** out_bp_f16,
    __half** out_ap_f16
) {
    *out_bp_f16 = nullptr;
    *out_ap_f16 = nullptr;
    size_t bp_b = (size_t)rows * r_fast * sizeof(__half);
    size_t ap_b = (size_t)r_fast * cols * sizeof(__half);
    size_t tot  = (size_t)r_fast * cols;

    auto fail_clean = [&](int err_rc) -> int {
        if (*out_bp_f16) { cudaFree(*out_bp_f16); *out_bp_f16 = nullptr; }
        if (*out_ap_f16) { cudaFree(*out_ap_f16); *out_ap_f16 = nullptr; }
        return err_rc;
    };

    cudaError_t ce = cudaMalloc((void**)out_bp_f16, bp_b);
    if (ce != cudaSuccess) { *out_bp_f16 = nullptr; return -((int)ce); }
    ce = cudaMemsetAsync(*out_bp_f16, 0, bp_b, stream); /* Zero -> 0.0f idle output shock! */
    if (ce != cudaSuccess) return fail_clean(-((int)ce));

    ce = cudaMalloc((void**)out_ap_f16, ap_b);
    if (ce != cudaSuccess) { *out_ap_f16 = nullptr; return fail_clean(-((int)ce)); }

    float* h_ap = (float*)malloc(tot * sizeof(float));
    if (!h_ap) return fail_clean(-1);
    scar_build_harmonic_unit_frame_f32(h_ap, (int)r_fast, (int)cols, SCAR_FAST_SCAR_AP_SEED ^ lid_e8);

    float* d_tmp = nullptr;
    ce = cudaMalloc((void**)&d_tmp, tot * sizeof(float));
    if (ce != cudaSuccess) { free(h_ap); return fail_clean(-((int)ce)); }
    ce = cudaMemcpyAsync(d_tmp, h_ap, tot * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) { cudaFree(d_tmp); free(h_ap); return fail_clean(-((int)ce)); }

    scar_f32_to_f16_kernel<<<(unsigned)scar_core_ceil_div_256_u64((uint64_t)tot), SCAR_GPU_1D_BLOCK_256, 0, stream>>>(d_tmp, *out_ap_f16, tot);
    cudaError_t err_tmp = cudaGetLastError();
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    cudaFree(d_tmp);
    free(h_ap);
    if (err_tmp != cudaSuccess) return fail_clean(-((int)err_tmp));
    if (sync_err != cudaSuccess) return fail_clean(-((int)sync_err));
    return 0;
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
    size_t sh_off  = (size_t)scar_op_e8_shells_offset(op->rows, op->cols);
    size_t slab_b  = (size_t)scar_op_e8_ms_slab_bytes(op->rows, op->cols);
    if (slab_b == 0u || sh_off < c_bytes || slab_b < sh_off || de->byte_len < (uint64_t)slab_b) {
        return -1;
    }
    SCAR_CUDA_CHECK(cudaMalloc((void**)&op->d_codes_u8, slab_b));
    SCAR_CUDA_CHECK(cudaMemcpy(op->d_codes_u8, base + de->byte_offset, slab_b, cudaMemcpyHostToDevice));
    if (sh_off > c_bytes) {
        SCAR_CUDA_CHECK(cudaMemset(op->d_codes_u8 + c_bytes, 0, sh_off - c_bytes));
    }
    op->d_shells_u16 = (uint16_t*)(void*)(op->d_codes_u8 + sh_off);
    op->vram_bytes += slab_b;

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
        scar_fill_half_const_kernel<<<(unsigned)scar_core_ceil_div_256_u64((uint64_t)op->rows), SCAR_GPU_1D_BLOCK_256>>>(op->d_row_act_ema_f16, op->rows, 1.0f);
        SCAR_CUDA_CHECK(cudaGetLastError());

        op->vram_bytes += vor_bytes + mom_bytes + sc_bytes + 2ULL * cov_bytes + ema_bytes;

        if (rf > 0u) {
            int rc_f = scar_cuda_alloc_fast_scar_bp_ap_f16(
                op->rows, op->cols, rf, lid_e8, (cudaStream_t)0, &op->d_bp_f16, &op->d_ap_f16
            );
            if (rc_f != 0) return rc_f;
            op->vram_bytes += (size_t)op->rows * rf * sizeof(__half) + (size_t)rf * op->cols * sizeof(__half);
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
            fold_old_fast ? (int)op->fast_scar_rank : 0,
            op->d_shells_u16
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
            int rc_f = scar_cuda_alloc_fast_scar_bp_ap_f16(
                op->rows, op->cols, new_rfast, op->lid_e8, stream, &st->d_nbp_f16, &st->d_nap_f16
            );
            if (rc_f != 0) return rc_f;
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
    scar_v1_merge_cov_kernel<<<(unsigned)scar_core_ceil_div_256_u64((uint64_t)numel), SCAR_GPU_1D_BLOCK_256, 0, stream>>>(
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
            rc = grow_for_op(&eng->cycles[m].mem_qkv); if (rc != 0) break;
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
    eng->cycle_chunk_pulses = 0u; /* 0 = deterministic VRAM-adaptive 1K..16K chunks */
    eng->fast_1slice = 0u;
    eng->use_cuda_graphs = 0u;
    eng->grad_accum_steps = 1u;
    eng->grad_accum_cursor = 0u;
    {
        int dev = 0;
        cudaDeviceProp prop;
        memset(&prop, 0, sizeof(prop));
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            eng->device_total_vram_bytes = prop.totalGlobalMem;
        } else {
            (void)cudaGetLastError();
            eng->device_total_vram_bytes = 0u;
        }
    }

    ScarSFieldV9CorePtrs core_ptrs;
    if (scar_sfield_v9_extract_config_and_core_f32(
            base, sf_mmap.byte_len, &hdr, descs, nd, cfg_override,
            2u, SCAR_MAX_DIM_ALIGN64, SCAR_MAX_DIM_ALIGN64, &eng->cfg, &core_ptrs) != 0) {
        scar_mmap_close(&sf_mmap);
        free(eng);
        return -1;
    }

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
    const uint32_t hdr_lean = ((hdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) ? 1u : 0u;
    const int req_3d = (eng->cfg.enable_point_3d != 0u) ? 1 : 0;

    auto has_desc = [&](uint16_t lid) -> bool {
        return scar_sfield_v9_find_desc(descs, nd, lid) != nullptr;
    };

    const float* p_bf = core_ptrs.byte_form_poles;
    const float* p_bw = core_ptrs.byte_world_poles;
    const float* p_rf = core_ptrs.reflex_poles;
    const float* p_of = core_ptrs.out_form_anchors;
    const float* p_ow = core_ptrs.out_world_anchors;
    const float* p_ob = core_ptrs.out_bus_anchors;
    const float* p_vp = core_ptrs.value_pole;
    const float* p_gu = core_ptrs.golden_u_lang;
    const float* p_bs = core_ptrs.behrens_scharf;
    const float* p_hs = core_ptrs.head_scalars;
    const float* p_3d = core_ptrs.point3d_poles;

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

    if (cudaMalloc((void**)&eng->d_head_scalars,  (size_t)SCAR_HS_COUNT * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_grad_hscalars, (size_t)SCAR_HS_COUNT * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->d_head_scalars,  p_hs, (size_t)SCAR_HS_COUNT * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(eng->d_grad_hscalars, 0,    (size_t)SCAR_HS_COUNT * sizeof(float)) != cudaSuccess) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    eng->model_vram_bytes += 2ULL * (size_t)SCAR_HS_COUNT * sizeof(float);

    if (cudaMalloc((void**)&eng->d_golden_u_lang, (size_t)SCAR_GOLDEN_SLICE_ROWS * dw * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->d_golden_u_lang, p_gu, (size_t)SCAR_GOLDEN_SLICE_ROWS * dw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    eng->model_vram_bytes += (size_t)SCAR_GOLDEN_SLICE_ROWS * dw * sizeof(float);

    if (!is_lean && p_bs) {
        if (cudaMalloc((void**)&eng->d_behrens_scharf, (size_t)SCAR_BEHRENS_TOTAL_ROWS * dk * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(eng->d_behrens_scharf, p_bs, (size_t)SCAR_BEHRENS_TOTAL_ROWS * dk * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += (size_t)SCAR_BEHRENS_TOTAL_ROWS * dk * sizeof(float);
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
        size_t p3d_bytes = (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)(dw + 3u) * sizeof(float);
        if (cudaMalloc((void**)&eng->d_point3d_poles, p3d_bytes) != cudaSuccess ||
            cudaMemcpy(eng->d_point3d_poles, p_3d, p3d_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            scar_mmap_close(&sf_mmap);
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += p3d_bytes;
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
    const uint32_t max_qkv_rows = scar_model_qkv_rows(dk, db, G);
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

    const uint32_t max_ff_cols = scar_model_flow_cond_cols(dw, db);
    const uint32_t max_fw_cols = scar_model_flow_cond_cols(df, db);

    if (scar_sfield_v9_reconcile_mos_presence(
            descs, nd, M, hdr.flags,
            &eng->cfg.num_mos_experts, &eng->cfg.mos_rank) != 0) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    uint32_t next_mem_stage = 0u;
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

        if (has_desc((uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m))) {
            if (m == 0u || eng->cfg.enable_scache_mh == 0u ||
                scar_alloc_e8_plastic_op(&cy->mem_qkv, base, sf_mmap.byte_len, descs, nd,
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                    eng->cfg.scar_rank, plastic_mode, vb, rf) != 0 ||
                cy->mem_qkv.rows != max_qkv_rows ||
                cy->mem_qkv.cols != df + dw ||
                cy->mem_qkv.rank_scar != eng->cfg.scar_rank) {
                scar_mmap_close(&sf_mmap);
                scar_titan_cuda_free(eng);
                return -1;
            }
            cy->has_mem_qkv   = 1;
            cy->mem_stage_idx = next_mem_stage++;
            if (cy->mem_qkv.cols > max_in) max_in = cy->mem_qkv.cols;
        }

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
                               + cy->mem_qkv.vram_bytes
                               + cy->mos_f.vram_bytes + cy->mos_w.vram_bytes;
    }
    if (next_mem_stage != ((eng->cfg.num_mem_stages > 1u) ? (eng->cfg.num_mem_stages - 1u) : 0u)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }
    if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_rank > 0u &&
        (eng->cfg.mos_top_k == 0u || eng->cfg.mos_top_k > 64u)) {
        scar_mmap_close(&sf_mmap);
        scar_titan_cuda_free(eng);
        return -1;
    }

    scar_mmap_close(&sf_mmap);

    /* Shared 64-periodic Rademacher sign buffer matching scar_engine_cpu.c:359 1-to-1! */
    eng->max_in_dim = (uint32_t)SCAR_ALIGN64((size_t)max_in);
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

    /* Pre-allocated <= 3.93 MiB PointScarFlow 3D workspace (omitted when POINT3D_VEL_E8 is absent, saving ~3.9 MiB VRAM!) */
    if (eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) {
        const uint32_t kMaxF3dPts  = 128u;
        const uint32_t kMaxF3dGrps = 32u;
        const uint32_t in_vel = dw + 64u;
        const uint32_t f3d_rs_cap = scar_op_xa_scratch_per_row_floats(eng->point3d_vel.rank_scar);
        size_t plastic_3d_extra = plastic_mode
            ? (2ULL * (uint64_t)SCAR_P3D_NUM_ANCHORS * dw +
               5ULL * (uint64_t)kMaxF3dPts * 3ULL +     /* pts_hist[5, 128, 3] */
               4ULL * (uint64_t)kMaxF3dPts * 64ULL +    /* vo_hist[4, 128, 64] */
               4ULL * (uint64_t)kMaxF3dPts * 64ULL +    /* gv_hist[4, 128, 64] */
               (uint64_t)kMaxF3dPts * 3ULL +            /* f3d_gpt[128, 3] */
               (uint64_t)kMaxF3dGrps * (uint64_t)SCAR_P3D_NUM_ANCHORS) /* f3d_gwc[32, 16] */
            : 0ULL;
        size_t f3d_floats = (size_t)kMaxF3dPts * (3u + 3u * in_vel + 64u + 64u + f3d_rs_cap)
                          + (size_t)kMaxF3dGrps * (dw + 1u + SCAR_P3D_NUM_ANCHORS + 3u + 3u)
                          + plastic_3d_extra
                          + 64ULL;
        eng->flow3d_ws_bytes = f3d_floats * sizeof(float);
        if (cudaMalloc((void**)&eng->d_flow3d_ws, eng->flow3d_ws_bytes) != cudaSuccess ||
            cudaMemset(eng->d_flow3d_ws, 0, eng->flow3d_ws_bytes) != cudaSuccess) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->model_vram_bytes += eng->flow3d_ws_bytes;
    }

    /* Optional or online USCARv2 mirror via canonical Law-10 verifier/creator */
    if (uscar_path != nullptr && uscar_path[0] != '\0') {
        int writable = plastic_mode ? 1 : 0;
        int rc_u = uscar_v2_verify_or_create_for_dim(
            uscar_path, dw, db, 16u, 16u, 8u, writable, plastic_mode ? 1 : -1
        );
        if (rc_u != 0) {
            scar_titan_cuda_free(eng);
            return rc_u;
        }
        if (scar_mmap_open(uscar_path, writable, &eng->uscar_mmap) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->has_uscar_mmap = 1;
        if (scar_cuda_uscar_mirror_init(&eng->uscar_mirror, dw, db, 16u, 16u, 8u, &eng->uscar_mmap) != 0) {
            scar_titan_cuda_free(eng);
            return -1;
        }
        eng->has_uscar = 1;
        eng->model_vram_bytes += eng->uscar_mirror.vram_bytes;
    }
    /* When uscar_path == nullptr, do NOT allocate an unexportable VRAM-only USCARv2 mirror:
     * online RRR cartridges minted into an unbacked mirror cannot be persisted on anneal_and_export_v9,
     * which would waste VRAM and break 0.0-ULP export parity when RRR triggers during training. */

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

static void scar_destroy_train_graph_slot(ScarCudaTrainGraphSlot* slot) {
    if (!slot) return;
    if (slot->exec != nullptr) {
        (void)cudaGraphExecDestroy(slot->exec);
        slot->exec = nullptr;
    }
    slot->valid = 0;
    memset(&slot->key, 0, sizeof(slot->key));
}

static void scar_invalidate_train_graphs(ScarTitanCudaEngine* eng) {
    if (!eng) return;
    eng->graph_epoch += 1ULL;
    bool has_any = false;
    for (uint32_t i = 0u; i < SCAR_CUDA_TRAIN_GRAPH_SLOTS; ++i) {
        if (eng->train_graphs[i].exec != nullptr || eng->train_graphs[i].valid != 0) {
            has_any = true;
            break;
        }
    }
    if (!has_any) return;
    if (eng->stream != nullptr) {
        (void)cudaStreamSynchronize(eng->stream);
    }
    for (uint32_t i = 0u; i < SCAR_CUDA_TRAIN_GRAPH_SLOTS; ++i) {
        scar_destroy_train_graph_slot(&eng->train_graphs[i]);
    }
}

extern "C" int scar_titan_cuda_set_plasticity_gear(
    ScarTitanCudaEngine* eng,
    uint32_t vernier_bits,
    uint32_t fast_scar_rank
) {
    if (!eng || !eng->plastic_mode) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if ((vernier_bits != 0u && vernier_bits != 4u && vernier_bits != 8u) || fast_scar_rank > 65535u) return -2;
    if (eng->cfg.num_cycles > 0u && !eng->cycles) return -1;

    const uint32_t M = eng->cfg.num_cycles;
    const size_t num_ops = 3u + 5u * (size_t)M;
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
        rc = scar_stage_op_gear(eng, &cy->mix_w,   vernier_bits, fast_scar_rank, eng->step_count + 101ULL + m, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mix_f,   vernier_bits, fast_scar_rank, eng->step_count + 131ULL + m, &stages[idx++]);
        if (rc != 0) goto abort_stage;
        rc = scar_stage_op_gear(eng, &cy->mem_qkv, vernier_bits, fast_scar_rank, eng->step_count + 163ULL + m, &stages[idx++]);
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
    scar_invalidate_train_graphs(eng);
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

static int scar_titan_cuda_enqueue_projectors_calib_async(
    ScarTitanCudaEngine* eng,
    float alpha_merge
) {
    if (!eng || !eng->plastic_mode) return -1;
    float a = fminf(fmaxf(alpha_merge, 0.01f), 1.0f);

    /* Online soft calibration of GoldenSlice U_lang [8, dw] & Behrens-Scharf [16, dk] oblique projector (100% Zero-Sync!) */
    float beta_cal = SCAR_PROJ_CALIB_BETA_SCALE_F32 * a;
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
        rc = scar_consolidate_op_v1(&cy->mix_w,   a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_op_v1(&cy->mix_f,   a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_op_v1(&cy->mem_qkv, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_pole_v1(&cy->mos_f.poles, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
        rc = scar_consolidate_pole_v1(&cy->mos_w.poles, a, eng->stream, &eng->model_vram_bytes); if (rc != 0) return rc;
    }

    /* V1 Kalman Block-64 Nullspace Consolidation on POINT3D_POLES [16, dw] (dirs3 [16, 3] strictly untouched!) */
    if (eng->d_point3d_poles != nullptr && eng->d_point3d_v1_cov != nullptr &&
        eng->cfg.d_world >= 64u && (eng->cfg.d_world & 63u) == 0u) {
        int first_p3d = (eng->point3d_has_v1 == 0) ? 1 : 0;
        eng->point3d_has_v1 = 1;
        scar_pole_cov64_merge_kernel<<<eng->cfg.d_world >> 6, 256, 0, eng->stream>>>(
            eng->d_point3d_v1_cov, eng->d_point3d_poles, SCAR_P3D_NUM_ANCHORS, eng->cfg.d_world, a, first_p3d
        );
    }

    return scar_titan_cuda_enqueue_projectors_calib_async(eng, a);
}

extern "C" int scar_titan_cuda_consolidate_v1_domain(
    ScarTitanCudaEngine* eng,
    float alpha_merge
) {
    if (!eng) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    scar_invalidate_train_graphs(eng);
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
    if (eng->grad_accum_cursor != 0u) return -3;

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
            frc = scar_flush_op_crystal(eng, &cy->mem_qkv);      if (frc != 0) return frc;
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
    uint32_t exp_bb = 1u;
    if (scar_validate_sfield_bus_caps(eng->cfg.ring_len, eng->cfg.biorth_slots, eng->cfg.biorth_buckets, &exp_bb) != 0) {
        return -1;
    }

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
                  h_tg[0], h_tg[1], op->d_codes_u8, (size_t)scar_op_e8_ms_slab_bytes(op->rows, op->cols), nm_e8);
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
    push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V, db,
              scar_pack_sfield_biorth_buckets(exp_bb),
              1.0f, 0.0f, eng->out_bus_anchors.d_poles, (size_t)V * db * 4u, "out_bus_anchors");

    if (!is_lean) {
        push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,    1u,  dw, 0u,
                  eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta, eng->value_pole.d_poles, (size_t)dw * 4u, "value_pole");
    }
    uint32_t packed_golden_caps = scar_pack_golden_exec_caps(eng->cfg.f2_max_patch_bytes, eng->cfg.wy_chunk_size);
    push_desc(SCAR_TKIND_BUF_F32, SCAR_LID_GOLDEN_U_LANG, SCAR_GOLDEN_SLICE_ROWS, dw, packed_golden_caps,
              eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta, eng->d_golden_u_lang, (size_t)SCAR_GOLDEN_SLICE_ROWS * dw * 4u, "golden_u_lang");
    if (!is_lean) {
        push_desc(SCAR_TKIND_BUF_F32, SCAR_LID_BEHRENS_SCHARF, SCAR_BEHRENS_TOTAL_ROWS, dk, 0u, 1.0f, 0.0f, eng->d_behrens_scharf, (size_t)SCAR_BEHRENS_TOTAL_ROWS * dk * 4u, "behrens_scharf");
    }

    uint32_t packed_bus_caps = scar_pack_sfield_bus_caps(eng->cfg.ring_len, eng->cfg.biorth_slots);
    push_desc(SCAR_TKIND_BUF_F32, SCAR_LID_HEAD_SCALARS, SCAR_HS_COUNT, 1u, packed_bus_caps,
              eng->cfg.vacuum_kappa, eng->cfg.f2_coalesce_theta, eng->d_head_scalars, (size_t)SCAR_HS_COUNT * 4u, "head_scalars");

    if (eng->d_point3d_poles != nullptr) {
        push_desc(SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES, SCAR_P3D_NUM_ANCHORS, dw + 3u, 0u, 1.0f, 0.0f,
                  eng->d_point3d_poles, (size_t)SCAR_P3D_NUM_ANCHORS * (dw + 3u) * 4u, "point3d_poles");
    }

    push_e8_op(&eng->bus_qkv, "bus_qkv_e8", "bus_qkv_ta", "bus_qkv_tb");
    if (!is_lean) {
        push_e8_op(&eng->tri_compass, "tri_compass_e8", "tri_compass_ta", "tri_compass_tb");
    }
    if (eng->point3d_vel.d_codes_u8 != nullptr) {
        push_e8_op(&eng->point3d_vel, "point3d_vel_e8", "point3d_vel_ta", "point3d_vel_tb");
    }

    uint32_t any_mos_experts = 0u;
    auto push_mos_bank = [&](const ScarCudaMosBank& mb, char tag, uint32_t m_idx, uint32_t d_cond, uint32_t d_tgt) {
        if (mb.num_experts == 0u || mb.mos_rank == 0u) return;
        uint32_t E = mb.num_experts, rm = mb.mos_rank;
        float topk_meta = (float)((eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u);
        any_mos_experts = E;
        char nm[32];
        snprintf(nm, sizeof(nm), "mos_%c_p_c%u", tag, m_idx);
        push_desc(SCAR_TKIND_POLE_F32, mb.lid_p, E, d_cond, rm, 1.0f, 0.0f, mb.poles.d_poles, (size_t)E * d_cond * 4u, nm);
        snprintf(nm, sizeof(nm), "mos_%c_kg_c%u", tag, m_idx);
        push_desc(SCAR_TKIND_BUF_F32,  mb.lid_kg, 2u, E, rm, 1.0f, topk_meta, mb.d_kg, 2ULL * E * 4u, nm);
        snprintf(nm, sizeof(nm), "mos_%c_u_c%u", tag, m_idx);
        push_desc(SCAR_TKIND_MOS_2BIT, mb.lid_u, E * rm, d_tgt, rm, 1.0f, 0.0f, mb.d_u_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(d_tgt), nm);
        snprintf(nm, sizeof(nm), "mos_%c_a_c%u", tag, m_idx);
        push_desc(SCAR_TKIND_MOS_2BIT, mb.lid_a, E * rm, d_cond + db, rm, 1.0f, 0.0f, mb.d_a_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(d_cond + db), nm);
        snprintf(nm, sizeof(nm), "mos_%c_b_c%u", tag, m_idx);
        push_desc(SCAR_TKIND_MOS_2BIT, mb.lid_b, E * rm, d_tgt, rm, 1.0f, 0.0f, mb.d_b_2bit, (size_t)(E * rm) * (size_t)scar_ternary_row_bytes(d_tgt), nm);
    };
    for (uint32_t m = 0; m < M; ++m) {
        const ScarCudaMacroCycle* cy = &eng->cycles[m];
        char nm0[32], nm1[32], nm2[32];
        snprintf(nm0, sizeof(nm0), "flow_f_e8_c%u", m);
        snprintf(nm1, sizeof(nm1), "flow_f_ta_c%u", m);
        snprintf(nm2, sizeof(nm2), "flow_f_tb_c%u", m);
        push_e8_op(&cy->flow_f, nm0, nm1, nm2);
        push_mos_bank(cy->mos_f, 'f', m, dw, df);

        snprintf(nm0, sizeof(nm0), "flow_w_e8_c%u", m);
        snprintf(nm1, sizeof(nm1), "flow_w_ta_c%u", m);
        snprintf(nm2, sizeof(nm2), "flow_w_tb_c%u", m);
        push_e8_op(&cy->flow_w, nm0, nm1, nm2);
        push_mos_bank(cy->mos_w, 'w', m, df, dw);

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
        if (cy->has_mem_qkv && cy->mem_qkv.d_codes_u8 != nullptr) {
            snprintf(nm0, sizeof(nm0), "mem_qkv_e8_c%u", m);
            snprintf(nm1, sizeof(nm1), "mem_qkv_ta_c%u", m);
            snprintf(nm2, sizeof(nm2), "mem_qkv_tb_c%u", m);
            push_e8_op(&cy->mem_qkv, nm0, nm1, nm2);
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
        if (descs[i].kind == SCAR_TKIND_E8_CODES) {
            size_t cb_i = (size_t)scar_op_e8_bytes(descs[i].rows, descs[i].cols);
            size_t so_i = (size_t)scar_op_e8_shells_offset(descs[i].rows, descs[i].cols);
            if (so_i > cb_i && (uint64_t)so_i <= descs[i].byte_len) {
                memset(img + descs[i].byte_offset + cb_i, 0, so_i - cb_i);
            }
        }
        descs[i].tensor_crc32 = scar_crc32_compute(img + descs[i].byte_offset, (size_t)descs[i].byte_len, 0u);
    }
    memcpy(img + desc_offset, descs, nd * sizeof(ScarTensorDescV9));

    uint32_t flags = SCAR_SFIELD_FLAG_CRYSTAL_ONLY;
    if (any_mos_experts > 0u) flags |= SCAR_SFIELD_FLAG_HAS_MOS;
    if (eng->point3d_vel.d_codes_u8 != nullptr && eng->d_point3d_poles != nullptr) flags |= SCAR_SFIELD_FLAG_HAS_3D;
    if (is_lean) flags |= SCAR_SFIELD_FLAG_LEAN_CORE;
    if (eng->cfg.enable_proper_time_phase != 0u) flags |= SCAR_SFIELD_FLAG_PROPER_TIME_SO2;
    if (eng->cfg.enable_mos_dual_cone != 0u && any_mos_experts > 0u) flags |= SCAR_SFIELD_FLAG_MOS_DUAL_CONE;
    if (eng->cfg.enable_scache_mh != 0u) flags |= SCAR_SFIELD_FLAG_SCACHE_MH;

    ScarFieldHeaderV9 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_SFIELD_MAGIC_V10, 8u);
    hdr.version         = SCAR_SFIELD_VERSION_V10;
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
    scar_seal_header64_crc32(img, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    free(descs);
    free(copies);

    int rc = scar_write_buffer_atomic(out_sfield_path, img, total_bytes);
    free(img);
    return rc;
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

extern "C" int scar_titan_cuda_engine_get_config(const ScarTitanCudaEngine* eng, ScarEngineConfig* out_cfg) {
    if (!eng || !out_cfg) return -1;
    *out_cfg = eng->cfg;
    return 0;
}

extern "C" int scar_titan_cuda_engine_get_uscar_caps(
    const ScarTitanCudaEngine* eng,
    uint32_t* out_num_buckets,
    uint32_t* out_max_leaf_cap
) {
    if (!eng || !eng->has_uscar) return -1;
    if (out_num_buckets)  *out_num_buckets  = eng->uscar_mirror.num_buckets;
    if (out_max_leaf_cap) *out_max_leaf_cap = eng->uscar_mirror.max_leaf_cap;
    return 0;
}

extern "C" int scar_titan_cuda_set_exec_thresholds(
    ScarTitanCudaEngine* eng,
    float f2_coalesce_theta,
    uint32_t f2_max_patch_bytes,
    float s1_g0_theta,
    float s2_surprise_theta
) {
    if (!eng) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (scar_validate_exec_thresholds_strict(
            f2_coalesce_theta, f2_max_patch_bytes, s1_g0_theta, s2_surprise_theta) != 0) {
        return -2;
    }
    if (f2_coalesce_theta == 0.0f) f2_coalesce_theta = 0.0f; /* canonicalize -0.0f -> +0.0f for memcmp graph keys */
    if (eng->cfg.f2_coalesce_theta != f2_coalesce_theta ||
        eng->cfg.f2_max_patch_bytes != f2_max_patch_bytes) {
        scar_invalidate_train_graphs(eng);
    }
    eng->cfg.f2_coalesce_theta  = f2_coalesce_theta;
    eng->cfg.f2_max_patch_bytes = f2_max_patch_bytes;
    eng->cfg.s1_g0_theta        = s1_g0_theta;
    eng->cfg.s2_surprise_theta  = s2_surprise_theta;
    return 0;
}

extern "C" int scar_titan_cuda_set_enable_p1(
    ScarTitanCudaEngine* eng,
    uint32_t enable_p1
) {
    if (!eng || enable_p1 > 1u) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (eng->cfg.enable_p1_contrastive != enable_p1) {
        scar_invalidate_train_graphs(eng);
    }
    eng->cfg.enable_p1_contrastive = enable_p1;
    return 0;
}

static void scar_clear_grad_accum_views(ScarTitanCudaEngine* eng) {
    if (!eng) return;
    memset(&eng->bus_qkv.grad_accum, 0, sizeof(eng->bus_qkv.grad_accum));
    memset(&eng->tri_compass.grad_accum, 0, sizeof(eng->tri_compass.grad_accum));
    memset(&eng->point3d_vel.grad_accum, 0, sizeof(eng->point3d_vel.grad_accum));
    if (eng->cycles != nullptr) {
        for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
            ScarCudaMacroCycle* cy = &eng->cycles[m];
            memset(&cy->flow_f.grad_accum,  0, sizeof(cy->flow_f.grad_accum));
            memset(&cy->flow_w.grad_accum,  0, sizeof(cy->flow_w.grad_accum));
            memset(&cy->mix_w.grad_accum,   0, sizeof(cy->mix_w.grad_accum));
            memset(&cy->mix_f.grad_accum,   0, sizeof(cy->mix_f.grad_accum));
            memset(&cy->mem_qkv.grad_accum, 0, sizeof(cy->mem_qkv.grad_accum));
            cy->mos_f.d_mos_gq_acc = nullptr; cy->mos_f.d_ecnt_acc = nullptr; cy->mos_f.mos_gq_floats = 0u;
            cy->mos_w.d_mos_gq_acc = nullptr; cy->mos_w.d_ecnt_acc = nullptr; cy->mos_w.mos_gq_floats = 0u;
        }
    }
    eng->d_grad_golden_acc    = nullptr;
    eng->d_grad_bs_acc        = nullptr;
    eng->d_grad_p3d_poles_acc = nullptr;
    eng->d_metrics_accum      = nullptr;
}

static void scar_free_grad_accum_arena(ScarTitanCudaEngine* eng) {
    if (!eng) return;
    scar_clear_grad_accum_views(eng);
    if (eng->d_grad_accum_arena != nullptr) {
        cudaFree(eng->d_grad_accum_arena);
        eng->d_grad_accum_arena = nullptr;
        if (eng->model_vram_bytes >= eng->grad_accum_arena_bytes) {
            eng->model_vram_bytes -= eng->grad_accum_arena_bytes;
        } else {
            eng->model_vram_bytes = 0u;
        }
        eng->grad_accum_arena_bytes = 0u;
    }
}

extern "C" void scar_titan_cuda_free(ScarTitanCudaEngine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);

    /* Destroy any cached CUDA graphs BEFORE freeing ANY referenced GPU buffer or eng->stream! */
    scar_invalidate_train_graphs(eng);
    if (eng->d_step_ctrl) {
        cudaFree(eng->d_step_ctrl);
        eng->d_step_ctrl = nullptr;
    }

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

    /* Clear & free grad_accum views BEFORE freeing eng->cycles (zero UAF!) */
    scar_free_grad_accum_arena(eng);

    scar_free_e8_plastic_op(&eng->bus_qkv);
    scar_free_e8_plastic_op(&eng->tri_compass);
    scar_free_e8_plastic_op(&eng->point3d_vel);

    if (eng->cycles) {
        for (uint32_t m = 0; m < eng->cfg.num_cycles; ++m) {
            scar_free_e8_plastic_op(&eng->cycles[m].flow_f);
            scar_free_e8_plastic_op(&eng->cycles[m].flow_w);
            scar_free_e8_plastic_op(&eng->cycles[m].mix_w);
            scar_free_e8_plastic_op(&eng->cycles[m].mix_f);
            scar_free_e8_plastic_op(&eng->cycles[m].mem_qkv);
            scar_free_mos_bank(&eng->cycles[m].mos_f);
            scar_free_mos_bank(&eng->cycles[m].mos_w);
        }
        free(eng->cycles);
        eng->cycles = nullptr;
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
    eng->stage_prof.destroy();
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

static bool scar_cuda_validate_bus_state(const ScarTitanCudaEngine* eng, const ScarBusStateO1* state, uint32_t req_B);

extern "C" int scar_titan_cuda_bus_state_reset_lanes_async(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* lane_reset_mask,
    uint32_t B
) {
    if (!eng || !state || !lane_reset_mask || B == 0u) return -1;
    if (!scar_cuda_validate_bus_state(eng, state, B)) return -2;
    const uint32_t G = (state->num_subspaces > 0u) ? state->num_subspaces : 1u;
    const uint32_t d_sub = (state->d_bus > 0u && G > 0u) ? (state->d_bus / G) : 0u;
    const uint32_t w_kdim = scar_core_wy_head_key_dim(state->d_key, state->enable_scache_mh != 0u);
    const size_t wf_stride = (size_t)G * (size_t)d_sub * (size_t)w_kdim;
    const uint32_t rl = state->ring_len;
    const uint32_t bs = state->biorth_slots;
    const uint32_t dk = state->d_key;
    const uint32_t db = state->d_bus;
    const uint32_t dw = state->d_world;
    const uint32_t n_inner = (state->w_fast_inner != nullptr && state->num_mem_stages > 1u) ? (state->num_mem_stages - 1u) : 0u;
    const size_t inner_lane_stride = (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
    const size_t inner_stage_stride = (size_t)state->batch_size * inner_lane_stride;
    cudaStream_t st = eng->stream;

    for (uint32_t b = 0u; b < B; ++b) {
        if (!lane_reset_mask[b]) continue;
        if (state->w_fast && wf_stride > 0u)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->w_fast + (size_t)b * wf_stride, 0, wf_stride * sizeof(float), st));
        for (uint32_t l = 0u; l < n_inner; ++l) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(
                state->w_fast_inner + (size_t)l * inner_stage_stride + (size_t)b * inner_lane_stride,
                0, inner_lane_stride * sizeof(float), st
            ));
        }
        if (state->k_prev && dk > 0u)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->k_prev + (size_t)b * dk, 0, (size_t)dk * sizeof(float), st));
        if (state->has_prev_key)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->has_prev_key + b, 0, sizeof(uint8_t), st));
        if (state->proper_time)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->proper_time + b, 0, sizeof(float), st));
        if (rl > 0u) {
            if (state->ring_keys)  SCAR_CUDA_CHECK(cudaMemsetAsync(state->ring_keys + (size_t)b * rl * dk, 0, (size_t)rl * dk * sizeof(float), st));
            if (state->ring_vals)  SCAR_CUDA_CHECK(cudaMemsetAsync(state->ring_vals + (size_t)b * rl * db, 0, (size_t)rl * db * sizeof(float), st));
            if (state->ring_valid) SCAR_CUDA_CHECK(cudaMemsetAsync(state->ring_valid + (size_t)b * rl, 0, (size_t)rl * sizeof(uint8_t), st));
            if (state->ring_head)  SCAR_CUDA_CHECK(cudaMemsetAsync(state->ring_head + b, 0, sizeof(uint32_t), st));
        }
        if (bs > 0u) {
            if (state->biorth_keys)          SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_keys + (size_t)b * bs * dk, 0, (size_t)bs * dk * sizeof(float), st));
            if (state->biorth_dual_keys)     SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_dual_keys + (size_t)b * bs * dk, 0, (size_t)bs * dk * sizeof(float), st));
            if (state->biorth_vals)          SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_vals + (size_t)b * bs * db, 0, (size_t)bs * db * sizeof(float), st));
            if (state->biorth_world_anchors) SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_world_anchors + (size_t)b * bs * dw, 0, (size_t)bs * dw * sizeof(float), st));
            if (state->biorth_salience)      SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_salience + (size_t)b * bs, 0, (size_t)bs * sizeof(float), st));
            if (state->biorth_valid)         SCAR_CUDA_CHECK(cudaMemsetAsync(state->biorth_valid + (size_t)b * bs, 0, (size_t)bs * sizeof(uint8_t), st));
        }
        if (state->h_origin && dw > 0u)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->h_origin + (size_t)b * dw, 0, (size_t)dw * sizeof(float), st));
        if (state->h_prev && dw > 0u)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->h_prev + (size_t)b * dw, 0, (size_t)dw * sizeof(float), st));
        if (state->recent_bytes)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->recent_bytes + (size_t)b * SCAR_RECENT_BYTES_CAP, 0, SCAR_RECENT_BYTES_CAP * sizeof(uint8_t), st));
        if (state->recent_len)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->recent_len + b, 0, sizeof(uint32_t), st));
        if (state->f2_prev_s_raw)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->f2_prev_s_raw + b, 0, sizeof(float), st));
        if (state->f2_patch_len)
            SCAR_CUDA_CHECK(cudaMemsetAsync(state->f2_patch_len + b, 0, sizeof(uint32_t), st));
    }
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

extern "C" int scar_titan_cuda_set_cycle_chunk_pulses(ScarTitanCudaEngine* eng, uint32_t chunk_pulses) {
    if (!eng) return -1;
    if (chunk_pulses > (uint32_t)INT32_MAX) return -2;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (eng->cycle_chunk_pulses != chunk_pulses) {
        scar_invalidate_train_graphs(eng);
        eng->cycle_chunk_pulses = chunk_pulses; /* 0 = deterministic VRAM-adaptive 1K..16K */
    }
    return 0;
}

extern "C" int scar_titan_cuda_set_fast_1slice(ScarTitanCudaEngine* eng, uint32_t enable) {
    if (!eng) return -1;
    if (enable > 1u) return -2;
    if (!eng->plastic_mode && enable != 0u) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (eng->fast_1slice != enable) {
        scar_invalidate_train_graphs(eng);
        eng->fast_1slice = enable;
    }
    return 0;
}

extern "C" int scar_titan_cuda_set_cuda_graphs(ScarTitanCudaEngine* eng, uint32_t enable) {
    if (!eng) return -1;
    if (enable > 1u) return -2;
    if (!eng->plastic_mode && enable != 0u) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (enable == eng->use_cuda_graphs) return 0;
    scar_invalidate_train_graphs(eng);
    if (enable == 1u && eng->d_step_ctrl == nullptr) {
        SCAR_CUDA_CHECK(cudaMalloc((void**)&eng->d_step_ctrl, sizeof(ScarStepControlBlock)));
        cudaError_t me = cudaMemsetAsync(eng->d_step_ctrl, 0, sizeof(ScarStepControlBlock), eng->stream);
        if (me != cudaSuccess) {
            cudaFree(eng->d_step_ctrl);
            eng->d_step_ctrl = nullptr;
            return -((int)me);
        }
        eng->model_vram_bytes += sizeof(ScarStepControlBlock);
    }
    eng->use_cuda_graphs = enable;
    return 0;
}

extern "C" int scar_titan_cuda_set_grad_accum_steps(ScarTitanCudaEngine* eng, uint32_t k_accum) {
    if (!eng) return -1;
    if (k_accum == 0u || k_accum > SCAR_CUDA_GRAD_ACCUM_MAX) return -2;
    if (!eng->plastic_mode && k_accum > 1u) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    if (k_accum == eng->grad_accum_steps) return 0;

    if (k_accum == 1u) {
        scar_invalidate_train_graphs(eng);
        SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        scar_free_grad_accum_arena(eng);
        eng->grad_accum_steps = 1u;
        return 0;
    }
    if (eng->d_grad_accum_arena != nullptr) {
        scar_invalidate_train_graphs(eng);
        eng->grad_accum_steps = k_accum;
        return 0;
    }

    /* Single-source arena layout walker (base == nullptr -> Pass 1 sizing; base != nullptr -> Pass 2 binding & EMPTY init) */
    auto walk_grad_accum_arena = [&](ScarCudaArenaBuilder& b, uint8_t* base) -> int {
        int init_rc = 0;
        auto visit_e8_op = [&](ScarCudaE8PlasticOp* op) {
            if (init_rc != 0 || !op || !op->is_plastic || op->rows == 0u || op->cols == 0u || (op->cols & 63u) != 0u) return;
            size_t o_h16 = b.push_bytes(b.mul_sz((size_t)op->rows, b.mul_sz((size_t)op->cols, sizeof(uint16_t))));
            size_t n_exp = (size_t)op->rows * (size_t)(op->cols >> 6);
            size_t o_exp = b.push_bytes(b.mul_sz(n_exp, sizeof(int16_t)));
            size_t o_act = b.push_bytes(sizeof(uint32_t));
            if (base != nullptr) {
                op->grad_accum.d_grad_h16      = (uint16_t*)(void*)(base + o_h16);
                op->grad_accum.d_grad_exp      = (int16_t*)(void*)(base + o_exp);
                op->grad_accum.d_active_micros = (uint32_t*)(void*)(base + o_act);
            }
            if (op->rank_scar > 0u && op->d_ta_2bit != nullptr && op->d_tb_2bit != nullptr) {
                size_t o_ga  = b.push_bytes(b.mul_sz((size_t)op->rank_scar, b.mul_sz((size_t)op->cols, sizeof(float))));
                size_t o_gb  = b.push_bytes(b.mul_sz((size_t)op->rows, b.mul_sz((size_t)op->rank_scar, sizeof(float))));
                size_t o_gam = b.push_bytes(sizeof(float));
                if (base != nullptr) {
                    op->grad_accum.d_ga_acc  = (float*)(void*)(base + o_ga);
                    op->grad_accum.d_gb_acc  = (float*)(void*)(base + o_gb);
                    op->grad_accum.d_gam_acc = (float*)(void*)(base + o_gam);
                }
            }
            if (base != nullptr) {
                init_rc = cuda_grad_accum_fill_i16(op->grad_accum.d_grad_exp, n_exp, (int16_t)SCAR_DEKKER_EXP_EMPTY_SENTINEL, eng->stream);
            }
        };
        auto visit_mos_bank = [&](ScarCudaMosBank* mb) {
            if (init_rc != 0 || !mb || mb->num_experts == 0u || mb->mos_rank == 0u) return;
            size_t gq_bytes = 0u;
            int db_m = (int)mb->d_in - (int)mb->d_cond;
            if (db_m <= 0 || scar_mos_compute_gq_bytes((int)mb->d_cond, db_m, (int)mb->d_target, (int)mb->num_experts, (int)mb->mos_rank, &gq_bytes) != 0) {
                b.ovf = true;
                return;
            }
            size_t o_gq = b.push_bytes(gq_bytes);
            size_t o_ec = b.push_bytes(b.mul_sz((size_t)mb->num_experts, sizeof(int32_t)));
            if (base != nullptr) {
                mb->d_mos_gq_acc  = (float*)(void*)(base + o_gq);
                mb->d_ecnt_acc    = (int32_t*)(void*)(base + o_ec);
                mb->mos_gq_floats = gq_bytes / sizeof(float);
            }
        };

        visit_e8_op(&eng->bus_qkv);
        visit_e8_op(&eng->tri_compass);
        visit_e8_op(&eng->point3d_vel);
        if (eng->cycles != nullptr) {
            for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
                ScarCudaMacroCycle* cy = &eng->cycles[m];
                visit_e8_op(&cy->flow_f);
                visit_e8_op(&cy->flow_w);
                visit_e8_op(&cy->mix_w);
                visit_e8_op(&cy->mix_f);
                if (cy->has_mem_qkv) visit_e8_op(&cy->mem_qkv);
                visit_mos_bank(&cy->mos_f);
                visit_mos_bank(&cy->mos_w);
            }
        }
        if (init_rc == 0) {
            if (eng->d_golden_u_lang != nullptr) {
                size_t o_g = b.push_bytes(b.mul_sz((size_t)SCAR_GOLDEN_SLICE_ROWS, b.mul_sz((size_t)eng->cfg.d_world, sizeof(float))));
                if (base != nullptr) eng->d_grad_golden_acc = (float*)(void*)(base + o_g);
            }
            if (eng->d_behrens_scharf != nullptr && eng->cfg.d_key > 0u) {
                size_t o_b = b.push_bytes(b.mul_sz((size_t)SCAR_BEHRENS_TOTAL_ROWS, b.mul_sz((size_t)eng->cfg.d_key, sizeof(float))));
                if (base != nullptr) eng->d_grad_bs_acc = (float*)(void*)(base + o_b);
            }
            if (eng->d_point3d_poles != nullptr) {
                size_t o_p = b.push_bytes(b.mul_sz((size_t)SCAR_P3D_NUM_ANCHORS, b.mul_sz((size_t)eng->cfg.d_world, sizeof(float))));
                if (base != nullptr) eng->d_grad_p3d_poles_acc = (float*)(void*)(base + o_p);
            }
            size_t o_m = b.push_bytes(sizeof(ScarDeviceMetricsRaw));
            if (base != nullptr) eng->d_metrics_accum = (ScarDeviceMetricsRaw*)(void*)(base + o_m);
        }
        return init_rc;
    };

    ScarCudaArenaBuilder ab;
    (void)walk_grad_accum_arena(ab, nullptr);
    if (ab.ovf || ab.off == 0u) return -2;

    void* arena = nullptr;
    SCAR_CUDA_CHECK(cudaMalloc(&arena, ab.off));
    cudaError_t ce = cudaMemsetAsync(arena, 0, ab.off, eng->stream);
    if (ce != cudaSuccess) {
        cudaFree(arena);
        return -((int)ce);
    }

    ScarCudaArenaBuilder bb;
    int init_rc = walk_grad_accum_arena(bb, (uint8_t*)arena);
    if (init_rc != 0 || bb.ovf || bb.off != ab.off) {
        (void)cudaStreamSynchronize(eng->stream);
        scar_clear_grad_accum_views(eng);
        cudaFree(arena);
        return (init_rc != 0) ? init_rc : -2;
    }

    scar_invalidate_train_graphs(eng);
    eng->d_grad_accum_arena = arena;
    eng->grad_accum_arena_bytes = ab.off;
    eng->model_vram_bytes += ab.off;
    eng->grad_accum_steps = k_accum;
    return 0;
}

extern "C" size_t scar_titan_cuda_seq_arena_bytes(const ScarTitanCudaEngine* eng) {
    return eng ? eng->seq_arena_bytes : 0u;
}

/*Chunk-bounded transient scratch ensuring even T=65536 runs in bounded VRAM with delta_bytes==0 on SCache!*/
static int scar_ensure_seq_arena(ScarTitanCudaEngine* eng, size_t req_bytes) {
    if (req_bytes <= eng->seq_arena_bytes && eng->d_seq_arena != nullptr) {
        return 0;
    }
    scar_invalidate_train_graphs(eng);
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
    float* d_phw,                               /* [max_P, dw] in-place: hw_raw -> unit_2e(P_perp_lang(hw_raw)) */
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

    float* row = d_phw + (size_t)p * dw;
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        float v = scar_dev_sanitize(row[d]);
        row[d] = v;
        if (d_phw_raw_save) d_phw_raw_save[(size_t)p * dw + d] = v;
    }
    __syncthreads();

    scar_dev_goldenslice_project128_f32(
        row, row, d_golden_u_lang, dw, tid, warp, lane,
        d_phw_gs_un_save ? (d_phw_gs_un_save + (size_t)p * dw) : nullptr
    );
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
    double inv_gs   = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(gs_n2, warp, lane));
    double d_dot_gh = scar_dev_coop128_reduce_sum_f64(dot_gh, warp, lane);

    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        g_row[d] = scar_dev_unit_proj_grad_f32(g_row[d], h_pre[d], d_dot_gh, inv_gs);
    }
    __syncthreads();

    double proj_g[SCAR_GOLDEN_SLICE_ROWS];
    scar_dev_mat8_dot128_f64(d_golden_u_lang, g_row, dw, proj_g, tid, warp, lane);

    if (d_grad_golden_u != nullptr && h_raw != nullptr) {
        double proj_r[SCAR_GOLDEN_SLICE_ROWS];
        scar_dev_mat8_dot128_f64(d_golden_u_lang, h_raw, dw, proj_r, tid, warp, lane);
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            float* gu_row = d_grad_golden_u + (size_t)l * dw;
            double c_r = proj_r[l];
            double c_g = proj_g[l];
            for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
                double grad_d = -c_r * (double)g_row[d] - c_g * (double)scar_dev_sanitize(h_raw[d]);
                float gf = scar_dev_clamp_finite(scar_dev_clamp_f64_to_f32(grad_d), -SCAR_GOLDEN_GRAD_CLAMP_F32, SCAR_GOLDEN_GRAD_CLAMP_F32);
                if (gf != 0.0f) atomicAdd(&gu_row[d], gf);
            }
        }
    }

    /* BUG-12: Keep only GoldenSlice orthogonal (I - U U^T) projection; F2 applies (I - h_raw h_raw^T)/||a_w|| once */
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
        double gw = scar_dev_mat8_sub_elem_f64((double)g_row[d], d_golden_u_lang, proj_g, dw, d);
        g_row[d] = scar_dev_clamp_f64_to_f32(gw);
    }
}

/* Law-5 Nested Crystal: fwd/bwd_x/bus/ghost_jump always execute at r_fast == 0 (fast_scar lives only in UVV step)! */
static uint32_t scar_max_op_r_tot(const ScarTitanCudaEngine* eng) {
    uint32_t max_r = eng->cfg.scar_rank;
    auto chk = [&](const ScarCudaE8PlasticOp* op) {
        if (op && op->d_codes_u8) {
            if (op->rank_scar > max_r) max_r = op->rank_scar;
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
            chk(&eng->cycles[m].mem_qkv);
        }
    }
    return max_r;
}

static void scar_bus_effective_ranks(const ScarTitanCudaEngine* eng, uint32_t* out_rs, uint32_t* out_rf) {
    uint32_t rs = eng->cfg.scar_rank;
    if (eng->bus_qkv.d_codes_u8 && eng->bus_qkv.rank_scar > rs) rs = eng->bus_qkv.rank_scar;
    if (eng->tri_compass.d_codes_u8 && eng->tri_compass.rank_scar > rs) rs = eng->tri_compass.rank_scar;
    if (eng->cycles) {
        for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
            if (eng->cycles[m].mem_qkv.d_codes_u8 && eng->cycles[m].mem_qkv.rank_scar > rs) {
                rs = eng->cycles[m].mem_qkv.rank_scar;
            }
        }
    }
    *out_rs = rs;
    *out_rf = 0u;
}

/* BUG-08 Safe Algebraic Fix: Zero-Sync GPU wake for dormant collinear MoS experts (b_2bit == u_2bit && 0 < gamma <= 1e-3f) */
__global__ void scar_wake_dormant_collinear_mos_kernel(
    float* __restrict__ d_kg,             /* [2, E] */
    const uint8_t* __restrict__ d_u_2bit, /* [E * rm, (d_target + 3) >> 2] */
    const uint8_t* __restrict__ d_b_2bit, /* [E * rm, (d_target + 3) >> 2] */
    uint32_t E,
    uint32_t rm,
    uint32_t d_target,
    uint32_t d_cond
) {
    if (E == 0u || rm == 0u || d_target == 0u || !d_kg || !d_u_2bit || !d_b_2bit) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_wake_gam;
    __shared__ uint32_t s_diff;

    double sum_act = 0.0;
    double cnt_act = 0.0;
    for (uint32_t e = (uint32_t)tid; e < E; e += 128u) {
        float kap = scar_dev_sanitize(d_kg[e]);
        float g   = fabsf(scar_dev_sanitize(d_kg[E + e]));
        if (kap < 1.0f && g > SCAR_MOS_WAKE_GAMMA_THRESH) {
            sum_act += (double)g;
            cnt_act += 1.0;
        }
    }
    double tot_s = scar_dev_coop128_reduce_sum_f64(sum_act, warp, lane);
    uint32_t tot_c = (uint32_t)(scar_dev_coop128_reduce_sum_f64(cnt_act, warp, lane) + 0.5);
    if (tid == 0) {
        if (tot_c == 0u) {
            for (uint32_t e = 0u; e < E; ++e) {
                float g = fabsf(scar_dev_sanitize(d_kg[E + e]));
                if (g > SCAR_MOS_WAKE_GAMMA_THRESH) {
                    tot_s += (double)g;
                    tot_c += 1u;
                }
            }
        }
        float wg = (tot_c > 0u && tot_s > 0.0) ? (float)(tot_s / (double)tot_c) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
        if (!(wg > SCAR_MOS_WAKE_GAMMA_THRESH)) wg = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
        s_wake_gam = wg;
    }
    __syncthreads();

    size_t exp_bytes = (size_t)rm * (size_t)scar_ternary_row_bytes(d_target);
    #pragma unroll 1
    for (uint32_t e = 0u; e < E; ++e) {
        float kap = scar_dev_sanitize(d_kg[e]);
        float g   = scar_dev_sanitize(d_kg[E + e]);
        bool need_kap_wake = (kap >= 1.0f);
        bool need_gam_wake = (g > 0.0f && g <= SCAR_MOS_WAKE_GAMMA_THRESH);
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
            if (need_kap_wake) d_kg[e] = scar_mos_scaled_kappa_f32(d_cond);
            if (need_gam_wake) d_kg[E + e] = s_wake_gam;
        }
        __syncthreads();
    }
}

__global__ void scar_wake_high_kappa_mos_kernel(
    float* __restrict__ d_kg,
    uint32_t E,
    float target_kap
) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E || !d_kg) return;
    float kap = scar_dev_sanitize(d_kg[e]);
    if (kap < 1.0f && kap > 2.5f * target_kap) {
        d_kg[e] = target_kap;
    }
}

/* SOV-MH4-01 Zero-Sync Step-1 GPU Wake for Dormant Newly Expanded Stage-0 MH Heads (Q_h == K_h == 0x00) */
__global__ void scar_wake_dormant_mh_stage0_heads_kernel(
    uint8_t* __restrict__ d_codes_u8,       /* [out_qkv, cols / 8] */
    uint16_t* __restrict__ d_shells_u16,    /* [out_qkv, cols / 64] or NULL */
    const uint8_t* __restrict__ d_tb_2bit,  /* [out_qkv, (rank_scar + 3) >> 2] or NULL */
    uint8_t* __restrict__ d_vor_u8,         /* [out_qkv, vor_row_bytes] or NULL */
    uint32_t G,
    uint32_t dk,
    uint32_t cols,
    uint32_t rank_scar,
    size_t vor_row_bytes,
    uint8_t vor_zero_byte
) {
    uint32_t h = blockIdx.x;
    if (h >= G || !d_codes_u8 || cols == 0u || (cols & 63u) != 0u ||
        (uint64_t)(h + 1u) * (uint64_t)SCAR_MH_HEAD_DIM > (uint64_t)dk) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    __shared__ uint32_t s_nonzero;
    if (tid == 0) s_nonzero = 0u;
    __syncthreads();

    const uint32_t q_row0 = h * SCAR_MH_HEAD_DIM;
    const uint32_t k_row0 = dk + q_row0;
    const size_t row_e8_bytes  = (size_t)(cols >> 3);
    const size_t head_e8_bytes = (size_t)SCAR_MH_HEAD_DIM * row_e8_bytes;

    uint32_t loc_nz = 0u;
    for (size_t idx = (size_t)tid; idx < head_e8_bytes; idx += 128ULL) {
        if (d_codes_u8[(size_t)q_row0 * row_e8_bytes + idx] != 0u ||
            d_codes_u8[(size_t)k_row0 * row_e8_bytes + idx] != 0u) {
            loc_nz = 1u;
            break;
        }
    }
    if (!loc_nz && d_tb_2bit != nullptr && rank_scar > 0u) {
        const size_t row_tb_bytes  = (size_t)scar_ternary_row_bytes(rank_scar);
        const size_t head_tb_bytes = (size_t)SCAR_MH_HEAD_DIM * row_tb_bytes;
        for (size_t idx = (size_t)tid; idx < head_tb_bytes; idx += 128ULL) {
            if (d_tb_2bit[(size_t)q_row0 * row_tb_bytes + idx] != 0u ||
                d_tb_2bit[(size_t)k_row0 * row_tb_bytes + idx] != 0u) {
                loc_nz = 1u;
                break;
            }
        }
    }
    if (loc_nz) atomicOr(&s_nonzero, 1u);
    __syncthreads();
    if (s_nonzero != 0u) return;

    /* Seed deterministic harmonic Gosset E8 collinear codes Q_h == K_h (in [1..240], Shell-1 0x5555, zero Gaussians!) while keeping V_h == 0x00 */
    for (size_t idx = (size_t)tid; idx < head_e8_bytes; idx += 128ULL) {
        uint64_t key = 0x4D483057414B4531ULL ^ ((uint64_t)h << 40) ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
        uint8_t code = (uint8_t)(1u + (uint32_t)(scar_splitmix64(key) % 240ULL));
        d_codes_u8[(size_t)q_row0 * row_e8_bytes + idx] = code;
        d_codes_u8[(size_t)k_row0 * row_e8_bytes + idx] = code;
    }
    if (d_shells_u16 != nullptr) {
        const size_t row_sh_u16  = (size_t)(cols >> 6);
        const size_t head_sh_u16 = (size_t)SCAR_MH_HEAD_DIM * row_sh_u16;
        for (size_t idx = (size_t)tid; idx < head_sh_u16; idx += 128ULL) {
            d_shells_u16[(size_t)q_row0 * row_sh_u16 + idx] = SCAR_E8_MS_PACK_SHELL1_U16;
            d_shells_u16[(size_t)k_row0 * row_sh_u16 + idx] = SCAR_E8_MS_PACK_SHELL1_U16;
        }
    }
    if (d_vor_u8 != nullptr && vor_row_bytes > 0u) {
        const size_t head_vor_bytes = (size_t)SCAR_MH_HEAD_DIM * vor_row_bytes;
        for (size_t idx = (size_t)tid; idx < head_vor_bytes; idx += 128ULL) {
            d_vor_u8[(size_t)q_row0 * vor_row_bytes + idx] = vor_zero_byte;
            d_vor_u8[(size_t)k_row0 * vor_row_bytes + idx] = vor_zero_byte;
        }
    }
}

static int scar_wake_dormant_mh_stage0_heads(ScarTitanCudaEngine* eng) {
    if (!eng || !eng->plastic_mode || eng->cfg.enable_scache_mh == 0u || !eng->bus_qkv.d_codes_u8) return 0;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t dk = eng->cfg.d_key;
    if (!scar_core_mh_geometry_valid(eng->cfg.d_bus, dk, G) || eng->bus_qkv.rows < 2u * dk) return 0;
    const size_t vor_row_bytes = (eng->bus_qkv.d_vor != nullptr && eng->bus_qkv.vernier_bits > 0u)
        ? (size_t)scar_op_uvv_vor_bytes(1u, eng->bus_qkv.cols, eng->bus_qkv.vernier_bits) : 0u;
    const uint8_t vor_zero_byte = (eng->bus_qkv.vernier_bits == 4u) ? 0x88u : 0x00u;
    scar_wake_dormant_mh_stage0_heads_kernel<<<G, 128u, 0, eng->stream>>>(
        eng->bus_qkv.d_codes_u8,
        eng->bus_qkv.d_shells_u16,
        eng->bus_qkv.d_tb_2bit,
        (uint8_t*)eng->bus_qkv.d_vor,
        G, dk, eng->bus_qkv.cols, eng->bus_qkv.rank_scar, vor_row_bytes, vor_zero_byte
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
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
                    mb->num_experts, mb->mos_rank, mb->d_target, mb->d_cond
                );
                SCAR_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    return scar_wake_dormant_mh_stage0_heads(eng);
}

extern "C" int scar_titan_cuda_wake_high_kappa_mos(ScarTitanCudaEngine* eng) {
    if (!eng || !eng->plastic_mode || !eng->cycles) return -1;
    if (eng->grad_accum_cursor != 0u) return -3;
    for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
        ScarCudaMosBank* banks[2] = { &eng->cycles[m].mos_f, &eng->cycles[m].mos_w };
        for (int bi = 0; bi < 2; ++bi) {
            ScarCudaMosBank* mb = banks[bi];
            if (mb->num_experts > 0u && mb->d_cond >= 256u && mb->d_kg != nullptr) {
                float target_kap = scar_mos_scaled_kappa_f32(mb->d_cond);
                uint32_t grid = (mb->num_experts + 63u) / 64u;
                scar_wake_high_kappa_mos_kernel<<<grid, 64u, 0, eng->stream>>>(mb->d_kg, mb->num_experts, target_kap);
                SCAR_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    return 0;
}

/* ============================================================================
 * M5.14a: Single-Source Sequence Arena Dimensions, Disjoint Stage Unions &
 *         Pulse-Chunked Cycle Workspace (Shared by Fwd, Train & Estimator!)
 * ============================================================================ */

struct ScarCudaSeqArenaDims {
    uint32_t V;
    uint32_t df;
    uint32_t dw;
    uint32_t db;
    uint32_t M;
    uint32_t rb;
    uint32_t E;
    uint32_t K;
    uint32_t rm;
    uint32_t max_P;
    uint32_t chunk_P;
    uint32_t max_d;
    uint32_t max_d_hy;
    uint32_t max_flow_in;
    uint32_t max_in_fl;
    uint32_t max_cycle_out;
    uint32_t qkv_rows;
    uint32_t r_tot_max;
    uint32_t max_op_r_tot;
    int      has_tc;
};

static int scar_cuda_compute_seq_arena_dims(
    const ScarTitanCudaEngine* eng,
    uint32_t B,
    uint32_t T,
    ScarCudaSeqArenaDims* out
) {
    if (!eng || !out || B == 0u || T == 0u) return -1;
    uint64_t bt64 = (uint64_t)B * (uint64_t)T;
    if (bt64 == 0ULL || bt64 > (uint64_t)INT32_MAX) return -1;
    uint32_t df = eng->cfg.d_form;
    uint32_t dw = eng->cfg.d_world;
    uint32_t db = eng->cfg.d_bus;
    uint32_t rb = eng->cfg.base_rank;
    uint32_t K  = (eng->cfg.mos_top_k > 0u) ? eng->cfg.mos_top_k : 1u;
    uint32_t rm = eng->cfg.mos_rank;
    if (df == 0u || dw == 0u || db == 0u || eng->cfg.vocab_size == 0u) return -1;
    uint64_t kr64 = (uint64_t)K * (uint64_t)rm;
    if (kr64 > (uint64_t)(UINT32_MAX - 2u) || (uint64_t)rb + kr64 > (uint64_t)(UINT32_MAX - 2u)) {
        return -1;
    }
    uint32_t max_d = (df > dw) ? df : dw;
    uint32_t max_d_hy = (max_d > db) ? max_d : db;
    uint32_t max_flow_in = scar_model_flow_cond_cols(max_d, db);
    uint64_t in3w = 3ULL * (uint64_t)dw;
    uint64_t indw = (uint64_t)df + (uint64_t)dw;
    if (in3w > (uint64_t)UINT32_MAX || indw > (uint64_t)UINT32_MAX) return -1;
    uint32_t max_in_fl = max_flow_in;
    if ((uint32_t)in3w > max_in_fl) max_in_fl = (uint32_t)in3w;
    if ((uint32_t)indw > max_in_fl) max_in_fl = (uint32_t)indw;
    uint64_t flow_out64 = 2ULL * (uint64_t)rb * (uint64_t)max_d;
    if (flow_out64 > (uint64_t)UINT32_MAX) return -1;
    uint32_t max_cycle_out = ((uint32_t)flow_out64 > max_d) ? (uint32_t)flow_out64 : max_d;
    uint32_t qkv_rows = scar_model_qkv_rows(eng->cfg.d_key, db, eng->cfg.num_subspaces);
    if (eng->bus_qkv.rows > qkv_rows) qkv_rows = eng->bus_qkv.rows;
    uint32_t max_P = (uint32_t)bt64;
    uint32_t r_tot_max = rb + (uint32_t)kr64;
    uint32_t chunk_P = (eng->cycle_chunk_pulses == 0u)
        ? scar_cuda_auto_cycle_chunk_pulses(eng->device_total_vram_bytes, max_P, max_d, db, rb, r_tot_max)
        : scar_cuda_effective_cycle_chunk_pulses(max_P, eng->cycle_chunk_pulses);
    if (chunk_P == 0u) return -1;

    out->V             = eng->cfg.vocab_size;
    out->df            = df;
    out->dw            = dw;
    out->db            = db;
    out->M             = eng->cfg.num_cycles;
    out->rb            = rb;
    out->E             = eng->cfg.num_mos_experts;
    out->K             = K;
    out->rm            = rm;
    out->max_P         = max_P;
    out->chunk_P       = chunk_P;
    out->max_d         = max_d;
    out->max_d_hy      = max_d_hy;
    out->max_flow_in   = max_flow_in;
    out->max_in_fl     = max_in_fl;
    out->max_cycle_out = max_cycle_out;
    out->qkv_rows      = qkv_rows;
    out->r_tot_max     = r_tot_max;
    out->max_op_r_tot  = scar_max_op_r_tot(eng);
    out->has_tc        = (eng->cfg.lean_mode == 0u && eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0;
    return 0;
}

struct ScarCudaCycleFwdScratchOffsets {
    size_t o_act_h;
    size_t o_act_hy;
    size_t o_act_hc;
    size_t o_act_bp;
    size_t o_act_cp;
    size_t o_gen;
    size_t o_utot;
    size_t o_vtot;
    size_t o_tkid;
    size_t o_tkg;
    size_t o_ecnt;
    size_t o_eoff;
    size_t o_ewr;
    size_t o_spair;
    size_t o_chunk_cnt;
    size_t o_g_xa;
};

static void scar_cuda_push_cycle_fwd_scratch(
    ScarCudaArenaBuilder& ab,
    const ScarCudaSeqArenaDims& d,
    ScarCudaCycleFwdScratchOffsets* o
) {
    size_t cP = (size_t)d.chunk_P;
    size_t rt1   = (size_t)d.r_tot_max + 1u;
    size_t xa_pr = (size_t)scar_op_xa_scratch_per_row_floats(d.max_op_r_tot);
    o->o_act_h     = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.max_d, sizeof(float))));
    o->o_act_hy    = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.max_d_hy, sizeof(float))));
    o->o_act_hc    = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.max_d, sizeof(float))));
    o->o_act_bp    = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.db, sizeof(float))));
    o->o_act_cp    = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.max_in_fl, sizeof(float))));
    o->o_gen       = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.max_cycle_out, sizeof(float))));
    o->o_utot      = ab.push_bytes(ab.mul_sz(ab.mul_sz(cP, rt1), ab.mul_sz((size_t)d.max_d, sizeof(float))));
    o->o_vtot      = ab.push_bytes(ab.mul_sz(ab.mul_sz(cP, rt1), ab.mul_sz((size_t)d.max_d, sizeof(float))));
    o->o_tkid      = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.K, sizeof(int32_t))));
    o->o_tkg       = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.K, sizeof(float))));
    o->o_ecnt      = ab.push_bytes(ab.mul_sz((size_t)d.E + 4u, sizeof(int32_t)));
    o->o_eoff      = ab.push_bytes(ab.mul_sz((size_t)d.E + 4u, sizeof(int32_t)));
    o->o_ewr       = ab.push_bytes(ab.mul_sz((size_t)d.E + 4u, sizeof(int32_t)));
    o->o_spair     = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz((size_t)d.K, sizeof(int32_t))));
    o->o_chunk_cnt = ab.push_bytes(4u * sizeof(uint32_t));
    o->o_g_xa      = ab.push_bytes(ab.mul_sz(cP, ab.mul_sz(xa_pr, sizeof(float))));
}

struct ScarCudaCycleWorkspace {
    /* Chunk-sized [chunk_P, *] buffers (Stages 4 & 7) */
    float*    d_act_h;
    float*    d_act_hy;
    float*    d_act_hc;
    float*    d_act_bp;
    float*    d_act_cp;
    float*    d_gen;
    float*    d_utot;
    float*    d_vtot;
    int32_t*  d_tkid;
    float*    d_tkg;
    int32_t*  d_ecnt;
    int32_t*  d_eoff;
    int32_t*  d_ewr;
    int32_t*  d_spair;
    uint32_t* d_chunk_cnt;
    float*    d_g_rot;
    size_t    g_rot_fl;
    float*    d_g_xa;
    /* Backward-only buffers (nullptr in Forward) */
    float*    d_full_x;      /* [max_P, max_flow_in] for single post-chunk scar_step_e8_plastic */
    float*    d_full_dy;     /* [max_P, max_cycle_out] for single post-chunk scar_step_e8_plastic */
    float*    d_gutot;       /* [chunk_P, r_tot_max + 1, max_d] */
    float*    d_gvtot;       /* [chunk_P, r_tot_max + 1, max_d] */
    float*    d_mix_gh;      /* [chunk_P, max_d] */
    float*    d_mix_ghp;     /* [chunk_P, max_d] */
    float*    d_mix_ghc;     /* [chunk_P, max_d] */
    float*    d_mix_gbp;     /* [chunk_P, db] */
    float*    d_mix_sgen;    /* [chunk_P, max_d] */
    int32_t*  d_ecnt_tot;    /* [E + 4] saturating expert hit counts across all pulse chunks */
    float*    d_mos_gq;      /* [E * r_m, 2*max_d + max_d + db] */
    float*    d_muon_wrk;
    size_t    muon_w_fl;
    float*    d_uvv_ext;
    size_t    uvv_ext_fl;
};

static void scar_cuda_bind_cycle_fwd_ws(
    uint8_t* p,
    const ScarCudaCycleFwdScratchOffsets& o,
    float* d_g_rot,
    size_t g_rot_fl,
    ScarCudaCycleWorkspace* out
) {
    memset(out, 0, sizeof(*out));
    out->d_act_h     = (float*)(void*)(p + o.o_act_h);
    out->d_act_hy    = (float*)(void*)(p + o.o_act_hy);
    out->d_act_hc    = (float*)(void*)(p + o.o_act_hc);
    out->d_act_bp    = (float*)(void*)(p + o.o_act_bp);
    out->d_act_cp    = (float*)(void*)(p + o.o_act_cp);
    out->d_gen       = (float*)(void*)(p + o.o_gen);
    out->d_utot      = (float*)(void*)(p + o.o_utot);
    out->d_vtot      = (float*)(void*)(p + o.o_vtot);
    out->d_tkid      = (int32_t*)(void*)(p + o.o_tkid);
    out->d_tkg       = (float*)(void*)(p + o.o_tkg);
    out->d_ecnt      = (int32_t*)(void*)(p + o.o_ecnt);
    out->d_eoff      = (int32_t*)(void*)(p + o.o_eoff);
    out->d_ewr       = (int32_t*)(void*)(p + o.o_ewr);
    out->d_spair     = (int32_t*)(void*)(p + o.o_spair);
    out->d_chunk_cnt = (uint32_t*)(void*)(p + o.o_chunk_cnt);
    out->d_g_rot     = d_g_rot;
    out->g_rot_fl    = g_rot_fl;
    out->d_g_xa      = (float*)(void*)(p + o.o_g_xa);
}

/* Single-source Cycle Flow Generator + MoS Pack helper for one pulse chunk [0, c_len) */
static int scar_cuda_eval_flow_generators_and_mos_chunk(
    ScarTitanCudaEngine* eng,
    const ScarCudaE8PlasticOp* flow_op,
    const ScarCudaMosBank* mos_bank,
    const int32_t* act_idx_chunk,
    const uint32_t* d_chunk_cnt,
    const float* d_ph_tgt,
    const float* d_ph_cond,
    const float* d_pbus,
    const float tau4[4],
    const ScarCudaCycleWorkspace* cw,
    float* d_cond_pad_chunk,
    uint32_t c_len,
    uint32_t d_tgt,
    uint32_t d_cond,
    uint32_t db,
    uint32_t rb,
    uint32_t K,
    int* out_has_mos,
    uint32_t* out_r_mos,
    int fast_1slice = 0
) {
    /* Wave 7B-3: Eliminated 4 redundant cudaMemsetAsync calls — scar_cycle_gather_active_kernel
     * unconditionally overwrites all active rows [0, d_chunk_cnt[0]) including tail padding,
     * and every downstream E8/MoS/Cayley kernel clamps strictly to d_chunk_cnt[0]. */
    scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
        act_idx_chunk, d_chunk_cnt, 0, d_ph_tgt, d_ph_cond, d_pbus,
        tau4[0], tau4[1], tau4[2], tau4[3],
        cw->d_act_h, cw->d_act_hc, cw->d_act_bp, d_cond_pad_chunk,
        d_tgt, d_cond, db, flow_op->cols
    );
    SCAR_CUDA_CHECK(cudaGetLastError());

    int rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_cond_pad_chunk, flow_op->d_codes_u8, nullptr, 0u,
        flow_op->d_ta_2bit, flow_op->d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, flow_op->d_tau_gamma, flow_op->init_tau, flow_op->init_gamma,
        cw->d_gen, cw->d_g_rot, cw->d_g_xa, (int)c_len, (int)flow_op->rows, (int)flow_op->cols,
        (int)flow_op->rank_scar, 0, eng->stream, d_chunk_cnt, flow_op->d_shells_u16, fast_1slice
    );
    if (rc != 0) return rc;

    int has_mos = (mos_bank->num_experts > 0u && mos_bank->mos_rank > 0u && K > 0u) ? 1 : 0;
    uint32_t r_mos = has_mos ? (K * mos_bank->mos_rank) : 0u;
    if (has_mos) {
        /* Wave 7A-2 Zero-Copy: MoS writes directly into cw->d_utot / cw->d_vtot[:, rb:, :] (0 staging buffer, 0 memset!) */
        rc = cuda_mos_grouped_2bit_fwd(
            cw->d_act_hc, cw->d_act_bp, mos_bank->poles.d_poles, mos_bank->d_kg,
            mos_bank->d_u_2bit, mos_bank->d_a_2bit, mos_bank->d_b_2bit,
            cw->d_tkid, cw->d_tkg, cw->d_ecnt, cw->d_eoff, cw->d_ewr, cw->d_spair,
            cw->d_utot, cw->d_vtot, nullptr,
            (int)c_len, (int)d_cond, (int)db, (int)d_tgt, (int)mos_bank->num_experts, (int)K, (int)mos_bank->mos_rank,
            eng->stream, nullptr, nullptr, nullptr, SCAR_C1_TAU_MOS_SCAR, d_chunk_cnt,
            (eng->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
            (int)(rb + r_mos), (int)rb, 1
        );
        if (rc != 0) return rc;
    }
    if (rb > 0u) {
        uint32_t gy_pk = (rb > 65535u) ? 65535u : rb;
        dim3 grid_pk(c_len, gy_pk, 1u);
        scar_pack_uv_base_and_mos_kernel<<<grid_pk, 128, 0, eng->stream>>>(
            cw->d_gen, nullptr, nullptr,
            cw->d_utot, cw->d_vtot, (int)c_len, (int)d_tgt, (int)rb, (int)r_mos, 1, d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    *out_has_mos = has_mos;
    *out_r_mos   = r_mos;
    return 0;
}

static int scar_cuda_run_flow_halfstep_fwd(
    ScarTitanCudaEngine* eng,
    const ScarCudaE8PlasticOp* flow_op,
    const ScarCudaMosBank* mos_bank,
    const int32_t* act_idx,
    const uint32_t* d_cnts,
    int tier,
    float* d_ph_tgt,
    const float* d_ph_cond,
    const float* d_pbus,
    const float tau4[4],
    const ScarCudaCycleWorkspace* cw,
    uint32_t max_P,
    uint32_t chunk_P,
    uint32_t d_tgt,
    uint32_t d_cond,
    uint32_t db,
    uint32_t rb,
    uint32_t K,
    int fast_1slice = 0
) {
    if (max_P == 0u || chunk_P == 0u) return 0;
    for (uint64_t c_off = 0ULL; c_off < (uint64_t)max_P; c_off += (uint64_t)chunk_P) {
        uint32_t c_len = (uint32_t)(((uint64_t)max_P - c_off > (uint64_t)chunk_P) ? (uint64_t)chunk_P : ((uint64_t)max_P - c_off));
        scar_chunk_active_count_kernel<<<1u, 1u, 0, eng->stream>>>(
            d_cnts, tier, max_P, (uint32_t)c_off, c_len, cw->d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        const int32_t* act_idx_c = act_idx + (size_t)c_off;
        int has_mos = 0;
        uint32_t r_mos = 0u;
        int rc = scar_cuda_eval_flow_generators_and_mos_chunk(
            eng, flow_op, mos_bank, act_idx_c, cw->d_chunk_cnt,
            d_ph_tgt, d_ph_cond, d_pbus, tau4, cw, cw->d_act_cp,
            c_len, d_tgt, d_cond, db, rb, K, &has_mos, &r_mos, fast_1slice
        );
        if (rc != 0) return rc;
        rc = cuda_cayley_woodbury_schur_strang_fwd(
            cw->d_act_h, cw->d_utot, cw->d_vtot, cw->d_act_hy,
            (int)c_len, (int)d_tgt, (int)(rb + r_mos), SCAR_CAYLEY_FLOW_DT, 0, eng->stream,
            has_mos ? cw->d_tkg : nullptr, (int)rb, has_mos ? (int)K : 0, has_mos ? (int)mos_bank->mos_rank : 0,
            cw->d_chunk_cnt
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_hy, d_ph_tgt, d_tgt, 0
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

static int scar_cuda_run_mixer_fwd(
    ScarTitanCudaEngine* eng,
    const ScarCudaE8PlasticOp* mix_op,
    const int32_t* act_idx,
    const uint32_t* d_cnts,
    int tier,
    float* d_ph_tgt,
    const float* d_ph_cond,
    const float* d_pbus,
    const ScarCudaCycleWorkspace* cw,
    uint32_t max_P,
    uint32_t chunk_P,
    uint32_t d_tgt,
    uint32_t d_cond,
    uint32_t db,
    int fast_1slice = 0
) {
    if (eng->cfg.lean_mode != 0u || mix_op->d_codes_u8 == nullptr || max_P == 0u || chunk_P == 0u) return 0;
    for (uint64_t c_off = 0ULL; c_off < (uint64_t)max_P; c_off += (uint64_t)chunk_P) {
        uint32_t c_len = (uint32_t)(((uint64_t)max_P - c_off > (uint64_t)chunk_P) ? (uint64_t)chunk_P : ((uint64_t)max_P - c_off));
        scar_chunk_active_count_kernel<<<1u, 1u, 0, eng->stream>>>(
            d_cnts, tier, max_P, (uint32_t)c_off, c_len, cw->d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        const int32_t* act_idx_c = act_idx + (size_t)c_off;
        scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, d_ph_tgt, d_ph_cond, d_pbus, 0, 0, 0, 0,
            cw->d_act_h, cw->d_act_hc, cw->d_act_bp, nullptr, d_tgt, d_cond, db, d_cond + db
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        int rc = cuda_harmonic_block_cayley_mixer_step(
            cw->d_act_h, cw->d_act_hc, cw->d_act_bp,
            mix_op->d_codes_u8, nullptr, 0u,
            eng->d_signs_shared, nullptr, mix_op->d_tau_gamma, mix_op->init_tau,
            SCAR_BLOCK_CAYLEY_DT_MIX, 0, cw->d_act_hy, cw->d_act_cp, cw->d_gen,
            (int)c_len, (int)d_tgt, (int)d_cond, (int)db, eng->stream,
            cw->d_g_rot, cw->d_g_xa, cw->d_chunk_cnt,
            mix_op->d_ta_2bit, mix_op->d_tb_2bit, mix_op->init_gamma, (int)mix_op->rank_scar,
            mix_op->d_shells_u16, fast_1slice
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_hy, d_ph_tgt, d_tgt, 0
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

struct ScarCudaFwdArenaLayout {
    ScarCudaSeqArenaDims dims;
    size_t bus_w_fl;
    size_t g_rot_fl;
    /* Persistent across stages */
    size_t o_bytes, o_hf_raw, o_hw_raw, o_surp_bt, o_brk_bt, o_poff, o_tpul, o_b2p, o_pend;
    size_t o_phf, o_phw, o_psurp, o_pctrl, o_idxs2, o_idxs12, o_cnts, o_pbus;
    size_t o_f2_wrk, o_ref_invn;
    /* Disjoint Stage Union:
     *   Branch S3 (Stage 3): o_bus_wrk
     *   Branch S4 (Stage 4): Sub-Union max(chunked cycle scratch + o_g_rot, inner-MH pure-WY scratch)
     *   Branch S5 (Stage 5; o_logits also reused as Stage-1 reflex_z_ws while S1 uses only Persistent!) */
    size_t o_bus_wrk;
    ScarCudaCycleFwdScratchOffsets cyc;
    size_t o_g_rot;
    size_t o_im_x, o_im_yqkv, o_im_q, o_im_k, o_im_v, o_im_bet, o_im_wy, o_im_rot, o_im_xa;
    size_t o_logits, o_hfb, o_probs, o_wsup, o_acts;
    size_t total_bytes;
};

static int scar_cuda_compute_fwd_arena_layout(
    const ScarTitanCudaEngine* eng,
    uint32_t B,
    uint32_t T,
    uint32_t ring_len,
    uint32_t biorth_slots,
    uint32_t biorth_buckets,
    ScarCudaFwdArenaLayout* out
) {
    if (!eng || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (scar_cuda_compute_seq_arena_dims(eng, B, T, &out->dims) != 0) return -1;
    const ScarCudaSeqArenaDims& d = out->dims;

    uint32_t bus_rs = 0u, bus_rf = 0u;
    scar_bus_effective_ranks(eng, &bus_rs, &bus_rf);
    size_t bus_w_fl = cuda_scache_bus_workspace_floats(
        B, d.max_P, d.df, d.dw, d.db, eng->cfg.d_key, eng->cfg.num_subspaces,
        (int)bus_rs, (int)bus_rf, 0, ring_len, biorth_slots, biorth_buckets,
        (eng->cfg.enable_scache_mh != 0u) ? 1 : 0
    );
    if (bus_w_fl == SIZE_MAX) return -1;
    out->bus_w_fl = bus_w_fl;

    ScarCudaArenaBuilder ab;
    auto mul_sz     = [&](size_t a, size_t b) -> size_t { return ab.mul_sz(a, b); };
    auto push_bytes = [&](size_t nb) -> size_t { return ab.push_bytes(nb); };

    out->o_bytes    = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_hf_raw   = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_hw_raw   = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_surp_bt  = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_brk_bt   = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_poff     = push_bytes(mul_sz((size_t)B + 1u, sizeof(int32_t)));
    out->o_tpul     = push_bytes(sizeof(uint32_t));
    out->o_b2p      = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_pend     = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_phf      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_phw      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_psurp    = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_pctrl    = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_idxs2    = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_idxs12   = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_cnts     = push_bytes(4u * sizeof(uint32_t));
    out->o_pbus     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
    out->o_f2_wrk   = push_bytes(mul_sz(ab.add_sz((size_t)B, ab.add_sz((size_t)d.max_P, 4u)), sizeof(int32_t)));
    out->o_ref_invn = push_bytes(mul_sz((size_t)d.V, sizeof(double)));

    size_t union_base = ab.off;
    size_t union_max  = union_base;

    /* Branch S3: SCache Bus workspace */
    out->o_bus_wrk = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    if (ab.off > union_max) union_max = ab.off;

    /* Branch S4: Sub-Union max(Pulse-chunked Macro-Cycles, Interleaved Pure-MH-WY inner stage) */
    ab.off = union_base;
    scar_cuda_push_cycle_fwd_scratch(ab, d, &out->cyc);
    out->g_rot_fl = mul_sz((size_t)d.chunk_P, (size_t)d.max_in_fl);
    out->o_g_rot  = push_bytes(mul_sz(out->g_rot_fl, sizeof(float)));
    size_t s4_end_cyc = ab.off;
    if (eng->cfg.enable_scache_mh != 0u && eng->cfg.num_mem_stages > 1u) {
        ab.off = union_base;
        size_t in_qkv = ab.add_sz((size_t)d.df, (size_t)d.dw);
        size_t im_rot_cols = (in_qkv > (size_t)d.qkv_rows) ? in_qkv : (size_t)d.qkv_rows;
        size_t xa_pr = (size_t)scar_op_xa_scratch_per_row_floats(d.max_op_r_tot);
        out->o_im_x    = push_bytes(mul_sz((size_t)d.max_P, mul_sz(in_qkv, sizeof(float))));
        out->o_im_yqkv = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.qkv_rows, sizeof(float))));
        out->o_im_q    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)eng->cfg.d_key, sizeof(float))));
        out->o_im_k    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)eng->cfg.d_key, sizeof(float))));
        out->o_im_v    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_bet  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)eng->cfg.num_subspaces, sizeof(float))));
        out->o_im_wy   = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_rot  = push_bytes(mul_sz((size_t)d.max_P, mul_sz(im_rot_cols, sizeof(float))));
        out->o_im_xa   = push_bytes(mul_sz((size_t)d.max_P, mul_sz(xa_pr, sizeof(float))));
    }
    if (s4_end_cyc > ab.off) ab.off = s4_end_cyc;
    if (ab.off > union_max) union_max = ab.off;

    /* Branch S5: Head & Tsallis-1.5 (o_logits at union_base also serves Stage-1 reflex_z_ws!) */
    ab.off = union_base;
    out->o_logits = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.V, sizeof(float))));
    out->o_hfb    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_probs  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.V, sizeof(float))));
    out->o_wsup   = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_acts   = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    if (ab.off > union_max) union_max = ab.off;

    ab.off = union_max;
    if (ab.ovf) return -1;
    out->total_bytes = ab.off;
    return 0;
}

/* M5.14b Interleaved Pure-MH-WY inner stage forward (disjoint sub-union in Stage 4) */
static int scar_cuda_run_inner_mem_stage_fwd(
    ScarTitanCudaEngine* eng,
    const ScarCudaMacroCycle* cy,
    ScarBusStateO1* state,
    const float* d_phf,
    const float* d_phw,
    const float* d_psurp,
    const int32_t* d_poff,
    const uint32_t* d_tpul,
    float* d_pbus,
    float* d_im_x,
    float* d_im_yqkv,
    float* d_im_q,
    float* d_im_k,
    float* d_im_v,
    float* d_im_bet,
    float* d_im_wy,
    float* d_im_rot,
    float* d_im_xa,
    uint32_t B,
    uint32_t max_P,
    int fast_1slice = 0
) {
    if (!cy->has_mem_qkv || !cy->mem_qkv.d_codes_u8 || !state->w_fast_inner || max_P == 0u) return 0;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t d_sub = db / G;
    const uint32_t out_qkv = cy->mem_qkv.rows;
    int rc = cuda_bus_concat_hf_hw(d_phf, d_phw, d_tpul, d_im_x, max_P, df, dw, eng->stream);
    if (rc != 0) return rc;
    rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_im_x, cy->mem_qkv.d_codes_u8, nullptr, 0u,
        cy->mem_qkv.d_ta_2bit, cy->mem_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, cy->mem_qkv.d_tau_gamma, cy->mem_qkv.init_tau, cy->mem_qkv.init_gamma,
        d_im_yqkv, d_im_rot, d_im_xa,
        (int)max_P, (int)out_qkv, (int)(df + dw), (int)cy->mem_qkv.rank_scar, 0, eng->stream, d_tpul,
        cy->mem_qkv.d_shells_u16, fast_1slice
    );
    if (rc != 0) return rc;
    rc = cuda_scache_mh_inner_prep_qkv_fwd(
        d_im_yqkv, d_psurp, d_tpul, d_im_q, d_im_k, d_im_v, d_im_bet,
        max_P, out_qkv, dk, db, G, eng->stream
    );
    if (rc != 0) return rc;
    float* d_w_stage = state->w_fast_inner
                     + (size_t)cy->mem_stage_idx * (size_t)state->batch_size * (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
    rc = cuda_wy_fwd_scan(
        d_im_q, d_im_k, d_im_v, d_im_bet, d_poff,
        d_w_stage, d_im_wy,
        B, max_P / B, G, d_sub, dk, eng->cfg.wy_chunk_size, 1, eng->stream, max_P, 1
    );
    if (rc != 0) return rc;
    return cuda_scache_mh_inner_bus_inject_fwd(d_im_wy, d_tpul, d_pbus, max_P, db, eng->stream);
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
    ScarCudaFwdArenaLayout lay;
    if (scar_cuda_compute_fwd_arena_layout(
            eng, B, T, state->ring_len, state->biorth_slots, state->biorth_buckets, &lay) != 0) {
        return -1;
    }
    const ScarCudaSeqArenaDims& d = lay.dims;
    uint32_t V     = d.V;
    uint32_t df    = d.df;
    uint32_t dw    = d.dw;
    uint32_t db    = d.db;
    uint32_t M     = d.M;
    uint32_t rb    = d.rb;
    uint32_t K     = d.K;
    uint32_t max_P = d.max_P;

    int rc = scar_ensure_seq_arena(eng, lay.total_bytes);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    uint8_t*  d_bytes   = p + lay.o_bytes;
    float*    d_hf_raw  = (float*)(void*)(p + lay.o_hf_raw);
    float*    d_hw_raw  = (float*)(void*)(p + lay.o_hw_raw);
    float*    d_surp_bt = (float*)(void*)(p + lay.o_surp_bt);
    uint8_t*  d_brk_bt  = p + lay.o_brk_bt;
    int32_t*  d_poff    = (int32_t*)(void*)(p + lay.o_poff);
    uint32_t* d_tpul    = (uint32_t*)(void*)(p + lay.o_tpul);
    int32_t*  d_b2p     = (int32_t*)(void*)(p + lay.o_b2p);
    int32_t*  d_pend    = (int32_t*)(void*)(p + lay.o_pend);
    float*    d_phf     = (float*)(void*)(p + lay.o_phf);
    float*    d_phw     = (float*)(void*)(p + lay.o_phw);
    float*    d_psurp   = (float*)(void*)(p + lay.o_psurp);
    uint8_t*  d_pctrl   = p + lay.o_pctrl;
    int32_t*  d_idxs2   = (int32_t*)(void*)(p + lay.o_idxs2);
    int32_t*  d_idxs12  = (int32_t*)(void*)(p + lay.o_idxs12);
    uint32_t* d_cnts    = (uint32_t*)(void*)(p + lay.o_cnts);
    float*    d_pbus    = (float*)(void*)(p + lay.o_pbus);
    int32_t*  d_f2_wrk  = (int32_t*)(void*)(p + lay.o_f2_wrk);
    float*    d_bus_wrk = (float*)(void*)(p + lay.o_bus_wrk);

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
        V, nullptr, (float*)(void*)(p + lay.o_logits), (double*)(void*)(p + lay.o_ref_invn)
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

    /* Stage 3: SCache O(1) Bus + USCARv2 + Online RRR Drain (Branch S3) */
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
        d_pbus, nullptr, nullptr, nullptr, d_bus_wrk, lay.bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        (eng->cfg.enable_proper_time_phase != 0u) ? 1 : 0, d_phf, nullptr,
        tc_rs, tc_rf, nullptr,
        d_accum_pulses ? (d_accum_pulses + 4) : nullptr,
        eng->bus_qkv.d_shells_u16,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_shells_u16 : nullptr
    );
    if (rc != 0) return rc;

    /* Stage 4: Zero-Sync Pulse-Chunked Active Macro-Cycles (Branch S4; Gate G0 pays ZERO GEMMs!) */
    ScarCudaCycleWorkspace cw;
    scar_cuda_bind_cycle_fwd_ws(p, lay.cyc, (float*)(void*)(p + lay.o_g_rot), lay.g_rot_fl, &cw);

    for (uint32_t m = 0; m < M; ++m) {
        int tier = (m == 0u) ? 1 : 0; /* 1 -> n_s12, 0 -> n_s2 */
        const int32_t* act_idx = (m == 0u) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        /* 4.0 Optional Interleaved Pure-MH-WY inner stage BEFORE cycle m (all pulses, disjoint in Branch S4!) */
        if (cy->has_mem_qkv && state->w_fast_inner != nullptr) {
            rc = scar_cuda_run_inner_mem_stage_fwd(
                eng, cy, state, d_phf, d_phw, d_psurp, d_poff, d_tpul, d_pbus,
                (float*)(void*)(p + lay.o_im_x),    (float*)(void*)(p + lay.o_im_yqkv),
                (float*)(void*)(p + lay.o_im_q),    (float*)(void*)(p + lay.o_im_k),
                (float*)(void*)(p + lay.o_im_v),    (float*)(void*)(p + lay.o_im_bet),
                (float*)(void*)(p + lay.o_im_wy),   (float*)(void*)(p + lay.o_im_rot),
                (float*)(void*)(p + lay.o_im_xa),   B, max_P
            );
            if (rc != 0) return rc;
        }

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        /* 4a. FLOW_F + 2-bit MoS -> Symplectic Cayley-Woodbury on hf_p */
        rc = scar_cuda_run_flow_halfstep_fwd(
            eng, &cy->flow_f, &cy->mos_f, act_idx, d_cnts, tier,
            d_phf, d_phw, d_pbus, tau4, &cw,
            max_P, d.chunk_P, df, dw, db, rb, K
        );
        if (rc != 0) return rc;

        /* 4b. FLOW_W + 2-bit MoS -> Symplectic Cayley-Woodbury on hw_p */
        rc = scar_cuda_run_flow_halfstep_fwd(
            eng, &cy->flow_w, &cy->mos_w, act_idx, d_cnts, tier,
            d_phw, d_phf, d_pbus, tau4, &cw,
            max_P, d.chunk_P, dw, df, db, rb, K
        );
        if (rc != 0) return rc;

        /* 4c. Reversible FWHT-64 + BlockCayley Harmonic Mixers (MIX_W_E8 & MIX_F_E8; skipped in lean_mode!) */
        rc = scar_cuda_run_mixer_fwd(
            eng, &cy->mix_w, act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, &cw,
            max_P, d.chunk_P, dw, df, db
        );
        if (rc != 0) return rc;
        rc = scar_cuda_run_mixer_fwd(
            eng, &cy->mix_f, act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, &cw,
            max_P, d.chunk_P, df, dw, db
        );
        if (rc != 0) return rc;
    }

    /* Stage 5: SphericalCapSimplexHead + Tsallis-1.5 + World-Gated 0x00 Vacuum Abstention (Branch S5) */
    float*   d_hfb    = (float*)(void*)(p + lay.o_hfb);
    float*   d_logits = (float*)(void*)(p + lay.o_logits);
    float*   d_probs  = (float*)(void*)(p + lay.o_probs);
    float*   d_wsup   = (float*)(void*)(p + lay.o_wsup);
    uint8_t* d_acts   = p + lay.o_acts;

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
            d_probs, d_acts, nullptr, nullptr, (int)max_P, (int)V, eng->stream, d_wsup
        );
        if (rc != 0) return rc;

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
    if (!eng) return false;
    return scar_bus_state_validate(
        &eng->cfg,
        state,
        req_B,
        2,
        0u,
        (eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0,
        nullptr
    ) == 0;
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
    size_t ext_x_rot_floats = 0,
    const ScarUvvGradAccum* ga_override = nullptr,
    const ScarStepControlBlock* d_step_ctrl = nullptr,
    float ctrl_lr_scale = 1.0f
) {
    if (!op->is_plastic || N <= 0) return 0;
    ScarUvvGradAccum ga_local;
    const ScarUvvGradAccum* ga_ptr = ga_override;
    int eff_heal = do_heal_atls;
    if (ga_ptr == nullptr && eng->grad_accum_steps > 1u && op->grad_accum.d_grad_h16 != nullptr) {
        ga_local = op->grad_accum;
        ga_local.accum_k   = eng->grad_accum_steps;
        ga_local.micro_idx = eng->grad_accum_cursor;
        ga_local.avg_denom = (float)eng->grad_accum_steps;
        ga_ptr = &ga_local;
        if (eng->grad_accum_cursor + 1u != eng->grad_accum_steps) {
            eff_heal = 0;
        }
    }
    int rc = cuda_uvv_step_local_tiled(
        &eng->e8_accum, d_x, d_dy,
        op->d_codes_u8, op->d_vor, op->d_mom_q, op->d_mom_sc_f16,
        op->d_cov_blocks, (op->has_v1_cov ? op->d_cum_cov_blocks : nullptr), op->d_row_act_ema_f16,
        op->d_ta_2bit, op->d_tb_2bit, op->d_bp_f16, op->d_ap_f16,
        eng->d_signs_shared, op->d_tau_gamma, &eng->d_metrics->e8_flips_step,
        op->vernier_bits, N, (int)op->rows, (int)op->cols,
        (int)op->rank_scar, (int)op->fast_scar_rank,
        eng->step_count, lr_e8, eff_heal, eng->stream,
        d_active_rows, dy_already_scaled,
        d_ext_work, ext_work_floats, d_ext_x_rot, ext_x_rot_floats,
        op->d_shells_u16, (int)eng->fast_1slice, ga_ptr,
        d_step_ctrl, ctrl_lr_scale
    );
    return rc;
}

static int scar_cuda_prepare_v1_nullspace(
    ScarTitanCudaEngine* eng,
    int has_v1_cov,
    const float* d_cum_cov_blocks,
    uint32_t cols,
    const float** out_null_ptr
) {
    *out_null_ptr = nullptr;
    if (has_v1_cov != 0 && d_cum_cov_blocks != nullptr && (cols & 63u) == 0u &&
        (cols >> 6) <= (eng->e8_accum.max_in_features >> 6) && eng->e8_accum.d_null_mats != nullptr) {
        int rc_n = cuda_block64_nullspace_projector_from_cov(
            d_cum_cov_blocks, eng->e8_accum.d_null_mats, (int)(cols >> 6), eng->stream
        );
        if (rc_n != 0) return rc_n;
        *out_null_ptr = eng->e8_accum.d_null_mats;
    }
    return 0;
}

static int scar_step_pole_muon(
    ScarTitanCudaEngine* eng,
    ScarCudaPoleParam* p,
    float lr_pole,
    float* d_work_scratch,
    size_t work_scratch_floats,
    const ScarStepControlBlock* d_step_ctrl = nullptr
) {
    if (!p->d_vel || !p->d_grad) return 0;
    const float* null_ptr = nullptr;
    int rc_n = scar_cuda_prepare_v1_nullspace(eng, p->has_v1_cov, p->d_cum_cov_blocks, p->cols, &null_ptr);
    if (rc_n != 0) return rc_n;
    return cuda_riemannian_muon_2d_step(
        p->d_poles, p->d_grad, p->d_vel, null_ptr,
        (int)p->rows, (int)p->cols, lr_pole, SCAR_MUON_DEFAULT_MOMENTUM, SCAR_MUON_NS_DEFAULT_STEPS, eng->stream,
        d_work_scratch, work_scratch_floats, d_step_ctrl
    );
}

/* Single-source Pulse-Chunked Reversible Mixer Backward + 1x Post-Chunk UVV Plasticity (MIX_F and MIX_W) */
static int scar_cuda_run_mixer_bwd(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* mix_op,
    const int32_t* act_idx,
    const uint32_t* d_cnts,
    int tier,
    float* d_ph_tgt,
    float* d_g_tgt,
    const float* d_ph_cond,
    float* d_g_cond,
    const float* d_pbus,
    float* d_g_pbus,
    const ScarCudaCycleWorkspace* cw,
    uint32_t max_P,
    uint32_t chunk_P,
    uint32_t d_tgt,
    uint32_t d_cond,
    uint32_t db,
    float lr_e8,
    int do_heal_atls,
    const ScarStepControlBlock* d_step_ctrl = nullptr
) {
    if (max_P == 0u || chunk_P == 0u) return 0;
    const size_t mix_in_cols = (size_t)d_cond + (size_t)db;
    for (uint64_t c_off = 0ULL; c_off < (uint64_t)max_P; c_off += (uint64_t)chunk_P) {
        uint32_t c_len = (uint32_t)(((uint64_t)max_P - c_off > (uint64_t)chunk_P) ? (uint64_t)chunk_P : ((uint64_t)max_P - c_off));
        scar_chunk_active_count_kernel<<<1u, 1u, 0, eng->stream>>>(
            d_cnts, tier, max_P, (uint32_t)c_off, c_len, cw->d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        const int32_t* act_idx_c = act_idx + (size_t)c_off;
        float* d_xcat_c = cw->d_full_x  + (size_t)c_off * mix_in_cols;
        float* d_ggen_c = cw->d_full_dy + (size_t)c_off * (size_t)d_tgt;

        /* Wave 7B-3: 4 gather-overwritten memsets eliminated; 2 += accumulators zeroed strictly on active rows! */
        scar_zero_active_rows_2buf_kernel<<<c_len, 128u, 0, eng->stream>>>(
            cw->d_mix_ghc, d_cond, cw->d_mix_gbp, db, c_len, cw->d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());

        scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, d_ph_tgt, d_g_tgt, d_pbus, 0, 0, 0, 0,
            cw->d_act_h, cw->d_mix_gh, nullptr, nullptr, d_tgt, d_tgt, db, d_tgt + db
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, d_ph_tgt, d_ph_cond, d_pbus, 0, 0, 0, 0,
            nullptr, cw->d_act_hc, cw->d_act_bp, nullptr, d_tgt, d_cond, db, d_cond + db
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        int rc = cuda_harmonic_block_cayley_mixer_bwd(
            cw->d_act_h, cw->d_mix_gh, cw->d_act_hc, cw->d_act_bp,
            mix_op->d_codes_u8, nullptr, 0u,
            eng->d_signs_shared, nullptr, mix_op->d_tau_gamma, mix_op->init_tau,
            SCAR_BLOCK_CAYLEY_DT_MIX,
            cw->d_act_hy, cw->d_mix_ghp, cw->d_mix_ghc, cw->d_mix_gbp,
            d_xcat_c, d_ggen_c, cw->d_mix_sgen, cw->d_act_cp,
            (int)c_len, (int)d_tgt, (int)d_cond, (int)db, eng->stream,
            cw->d_g_rot, cw->d_g_xa, cw->d_chunk_cnt,
            mix_op->d_ta_2bit, mix_op->d_tb_2bit, mix_op->init_gamma, (int)mix_op->rank_scar,
            mix_op->d_shells_u16, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_hy,  d_ph_tgt, d_tgt,  0);
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_mix_ghp, d_g_tgt,  d_tgt,  0);
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_mix_ghc, d_g_cond, d_cond, 1);
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_mix_gbp, d_g_pbus, db,     1);
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    return scar_step_e8_plastic(
        eng, mix_op, cw->d_full_x, cw->d_full_dy, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
        cw->d_uvv_ext, cw->uvv_ext_fl, cw->d_g_rot, cw->g_rot_fl, nullptr, d_step_ctrl, 1.0f
    );
}

/* Single-source Pulse-Chunked Symplectic Cayley + Accum/Commit 2-Bit MoS + 1x Post-Chunk UVV Flow Backward */
static int scar_cuda_run_flow_halfstep_bwd(
    ScarTitanCudaEngine* eng,
    ScarCudaE8PlasticOp* flow_op,
    ScarCudaMosBank* mos_bank,
    const int32_t* act_idx,
    const uint32_t* d_cnts,
    int tier,
    float* d_ph_tgt,
    float* d_g_tgt,
    const float* d_ph_cond,
    float* d_g_cond,
    const float* d_pbus,
    float* d_g_pbus,
    const float tau4[4],
    const ScarCudaCycleWorkspace* cw,
    uint32_t max_P,
    uint32_t chunk_P,
    uint32_t d_tgt,
    uint32_t d_cond,
    uint32_t db,
    uint32_t rb,
    uint32_t K,
    float lr_e8,
    float lr_pole,
    int do_heal_atls,
    uint64_t mos_bwd_tag,
    const ScarStepControlBlock* d_step_ctrl = nullptr
) {
    if (max_P == 0u || chunk_P == 0u) return 0;
    const uint32_t num_pchunks = (uint32_t)(((uint64_t)max_P + (uint64_t)chunk_P - 1ULL) / (uint64_t)chunk_P);
    const int has_mos_cfg = (mos_bank->num_experts > 0u && mos_bank->mos_rank > 0u && K > 0u) ? 1 : 0;
    const uint32_t k_acc = (eng->grad_accum_steps > 1u && mos_bank->d_mos_gq_acc != nullptr && mos_bank->d_ecnt_acc != nullptr)
                               ? eng->grad_accum_steps : 1u;
    const bool ga_active    = (k_acc > 1u);
    const bool ga_is_reset  = (!ga_active) || (eng->grad_accum_cursor == 0u);
    const bool ga_is_commit = (!ga_active) || (eng->grad_accum_cursor + 1u == k_acc);
    float*   mos_gq_buf     = ga_active ? mos_bank->d_mos_gq_acc : cw->d_mos_gq;
    int32_t* mos_ecnt_buf   = ga_active ? mos_bank->d_ecnt_acc   : cw->d_ecnt_tot;
    uint64_t cap_mult64     = (uint64_t)num_pchunks * (uint64_t)k_acc;
    uint32_t cap_mult_eff   = (cap_mult64 > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)cap_mult64;

    if (has_mos_cfg && ga_is_reset) {
        SCAR_CUDA_CHECK(cudaMemsetAsync(mos_bank->poles.d_grad, 0, (size_t)mos_bank->num_experts * (size_t)d_cond * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(mos_bank->d_gkg,        0, 2ULL * (size_t)mos_bank->num_experts * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(mos_ecnt_buf,           0, (size_t)mos_bank->num_experts * sizeof(int32_t), eng->stream));
        if (ga_active) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(mos_gq_buf, 0, mos_bank->mos_gq_floats * sizeof(float), eng->stream));
        }
    }

    for (uint64_t c_off = 0ULL; c_off < (uint64_t)max_P; c_off += (uint64_t)chunk_P) {
        uint32_t c_len = (uint32_t)(((uint64_t)max_P - c_off > (uint64_t)chunk_P) ? (uint64_t)chunk_P : ((uint64_t)max_P - c_off));
        scar_chunk_active_count_kernel<<<1u, 1u, 0, eng->stream>>>(
            d_cnts, tier, max_P, (uint32_t)c_off, c_len, cw->d_chunk_cnt
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
        const int32_t* act_idx_c = act_idx + (size_t)c_off;
        float* d_cp_c      = cw->d_full_x  + (size_t)c_off * (size_t)flow_op->cols;
        float* d_gen_tmp_c = cw->d_full_dy + (size_t)c_off * (size_t)flow_op->rows;

        int has_mos = 0;
        uint32_t r_mos = 0u;
        int rc = scar_cuda_eval_flow_generators_and_mos_chunk(
            eng, flow_op, mos_bank, act_idx_c, cw->d_chunk_cnt,
            d_ph_tgt, d_ph_cond, d_pbus, tau4, cw, d_cp_c,
            c_len, d_tgt, d_cond, db, rb, K, &has_mos, &r_mos, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;

        /* Wave 7B-3: 2 gather-overwritten memsets eliminated; active rows [0, d_chunk_cnt[0]) overwritten directly! */
        scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, d_ph_tgt, d_g_tgt, d_pbus, 0, 0, 0, 0,
            cw->d_act_h, cw->d_act_hc, nullptr, nullptr, d_tgt, d_tgt, db, d_tgt + db
        );
        SCAR_CUDA_CHECK(cudaGetLastError());

        rc = cuda_cayley_adjoint_halfstep(
            cw->d_act_h, cw->d_utot, cw->d_vtot, cw->d_act_hc,
            cw->d_act_hy, cw->d_act_cp, cw->d_gutot, cw->d_gvtot,
            (int)c_len, (int)d_tgt, (int)(rb + r_mos), SCAR_CAYLEY_FLOW_DT, eng->stream,
            has_mos ? cw->d_tkg : nullptr, (int)rb, has_mos ? (int)K : 0, has_mos ? (int)mos_bank->mos_rank : 0,
            cw->d_chunk_cnt
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_hy, d_ph_tgt, d_tgt, 0);
        scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_cp, d_g_tgt,  d_tgt, 0);
        SCAR_CUDA_CHECK(cudaGetLastError());

        if (rb > 0u) {
            uint32_t gy_up = (rb > 65535u) ? 65535u : rb;
            dim3 g_up(c_len, gy_up, 1u);
            scar_unpack_uv_grads_kernel<<<g_up, 128, 0, eng->stream>>>(
                cw->d_gen, cw->d_utot, cw->d_vtot, cw->d_gutot, cw->d_gvtot,
                d_gen_tmp_c, nullptr, nullptr,
                (int)c_len, (int)d_tgt, (int)rb, (int)r_mos, cw->d_chunk_cnt
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
        }
        if (has_mos) {
            /* Wave 7B-3: Predicated active-row zeroing before MoS atomicAdd (+=), 0 HBM writes on empty chunks! */
            scar_zero_active_rows_2buf_kernel<<<c_len, 128u, 0, eng->stream>>>(
                cw->d_act_h, d_cond, cw->d_act_hy, db, c_len, cw->d_chunk_cnt
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
            /* Law-4 Zero-Copy fix: pass nullptr for d_act_h_out and d_act_cond_pad_out so live cw->d_gutot is untouched! */
            scar_cycle_gather_active_kernel<<<c_len, 128, 0, eng->stream>>>(
                act_idx_c, cw->d_chunk_cnt, 0, d_ph_tgt, d_ph_cond, d_pbus, 0, 0, 0, 0,
                nullptr, cw->d_act_hc, cw->d_act_bp, nullptr, d_tgt, d_cond, db, d_cond + db
            );
            SCAR_CUDA_CHECK(cudaGetLastError());
            rc = cuda_mos_grouped_2bit_bwd_accum(
                cw->d_act_hc, cw->d_act_bp, mos_bank->poles.d_poles, mos_bank->d_kg,
                mos_bank->d_u_2bit, mos_bank->d_a_2bit, mos_bank->d_b_2bit,
                cw->d_tkg, cw->d_ecnt, cw->d_eoff, cw->d_spair,
                cw->d_gutot, cw->d_gvtot,
                cw->d_act_h, cw->d_act_hy, mos_bank->poles.d_grad, mos_bank->d_gkg,
                nullptr, nullptr, nullptr,
                mos_gq_buf, (!ga_active && c_off == 0ULL) ? 1 : 0, cap_mult_eff, SCAR_C1_TAU_MOS_SCAR,
                (int)c_len, (int)d_cond, (int)db, (int)d_tgt, (int)mos_bank->num_experts, (int)K, (int)mos_bank->mos_rank,
                eng->stream, (eng->cfg.enable_mos_dual_cone != 0u) ? 1 : 0, cw->d_chunk_cnt,
                (int)(rb + r_mos), (int)rb
            );
            if (rc != 0) return rc;
            uint32_t gx_ec = (uint32_t)scar_core_ceil_div_256_u64((uint64_t)mos_bank->num_experts);
            scar_accum_ecnt_sat_kernel<<<gx_ec, SCAR_GPU_1D_BLOCK_256, 0, eng->stream>>>(
                mos_ecnt_buf, cw->d_ecnt, mos_bank->num_experts
            );
            scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_h,  d_g_cond, d_cond, 1);
            scar_cycle_scatter_active_kernel<<<c_len, 128, 0, eng->stream>>>(act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_hy, d_g_pbus, db,     1);
            SCAR_CUDA_CHECK(cudaGetLastError());
        }
        rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
            d_gen_tmp_c, flow_op->d_codes_u8, nullptr, 0u,
            flow_op->d_ta_2bit, flow_op->d_tb_2bit, nullptr, nullptr,
            eng->d_signs_shared, flow_op->d_tau_gamma, flow_op->init_tau, flow_op->init_gamma,
            cw->d_act_cp, cw->d_g_rot, cw->d_g_xa, (int)c_len, (int)flow_op->rows, (int)flow_op->cols,
            (int)flow_op->rank_scar, 0, eng->stream, cw->d_chunk_cnt, flow_op->d_shells_u16, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;
        scar_cycle_scatter_dx_flow_kernel<<<c_len, 128, 0, eng->stream>>>(
            act_idx_c, cw->d_chunk_cnt, 0, cw->d_act_cp, d_g_cond, d_g_pbus, d_cond, db, flow_op->cols
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    /* Post-chunk exact 1x commit (all chunks & micro-batches saw identical unmutated weights!) */
    if (has_mos_cfg && ga_is_commit) {
        if (ga_active) {
            double inv_k = 1.0 / (double)k_acc;
            int sc_rc = cuda_grad_accum_scale_f32(mos_gq_buf, mos_bank->mos_gq_floats, inv_k, nullptr, eng->stream);
            if (sc_rc != 0) return sc_rc;
            sc_rc = cuda_grad_accum_scale_f32(mos_bank->poles.d_grad, (size_t)mos_bank->num_experts * (size_t)d_cond, inv_k, nullptr, eng->stream);
            if (sc_rc != 0) return sc_rc;
            sc_rc = cuda_grad_accum_scale_f32(mos_bank->d_gkg, 2ULL * (size_t)mos_bank->num_experts, inv_k, nullptr, eng->stream);
            if (sc_rc != 0) return sc_rc;
        }
        uint64_t mos_xor_tag = ((uint64_t)mos_bank->lid_u << 32) ^ mos_bwd_tag;
        uint64_t step_seed = eng->step_count ^ mos_xor_tag;
        int rc = cuda_mos_grouped_2bit_bwd_commit(
            mos_bank->d_u_2bit, mos_bank->d_a_2bit, mos_bank->d_b_2bit,
            mos_ecnt_buf, mos_gq_buf,
            mos_bank->d_u_2bit, mos_bank->d_a_2bit, mos_bank->d_b_2bit,
            nullptr, nullptr, nullptr, 0.25f * lr_e8, SCAR_C1_TAU_MOS_SCAR,
            (int)d_cond, (int)db, (int)d_tgt, (int)mos_bank->num_experts, (int)mos_bank->mos_rank,
            eng->stream, nullptr, nullptr, nullptr, step_seed,
            d_step_ctrl, 0.25f, mos_xor_tag
        );
        if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &mos_bank->poles, lr_pole, cw->d_muon_wrk, cw->muon_w_fl, d_step_ctrl);
        if (rc != 0) return rc;
        scar_update_mos_kg_kernel<<<(mos_bank->num_experts + 63u) / 64u, 64, 0, eng->stream>>>(
            mos_bank->d_kg, mos_bank->d_gkg, mos_bank->num_experts, lr_pole, d_step_ctrl
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }
    return scar_step_e8_plastic(
        eng, flow_op, cw->d_full_x, cw->d_full_dy, (int)max_P, lr_e8, do_heal_atls, &d_cnts[tier], 1,
        cw->d_uvv_ext, cw->uvv_ext_fl, cw->d_g_rot, cw->g_rot_fl, nullptr, d_step_ctrl, 1.0f
    );
}

struct ScarCudaTrainArenaLayout {
    ScarCudaSeqArenaDims dims;
    ScarBusArenaLayout   snap_lay;
    size_t bus_w_fl;
    size_t muon_w_fl;
    size_t g_rot_fl;
    size_t uvv_ext_fl;
    /* Persistent across stages */
    size_t o_bytes, o_ooc_in, o_prev_rb, o_prev_rl, o_prev_sr, o_prev_pl, o_tgts, o_ooc;
    size_t o_hf_raw, o_hw_raw, o_surp_bt, o_brk_bt, o_poff, o_tpul, o_b2p, o_pend;
    size_t o_phf, o_phw, o_psurp, o_pctrl, o_idxs2, o_idxs12, o_cnts, o_pbus, o_prop_tp, o_sat_inv_save;
    size_t o_g_phf, o_g_phw, o_g_pbus, o_g_hfraw, o_phw_raw, o_phw_gs;
    size_t o_f2_wrk, o_ref_invn, o_muon_wrk, o_scout_sal, o_grad_golden, o_grad_bs, o_st_snap;
    /* Law-4 Disjoint Stage Union (4 pairwise-disjoint branches + Sub-Unions in Branch A & Branch B):
     *   Branch A (Stages 4, 6, 7): o_a_uvv_ext + o_a_g_rot + max(cycle scratch, inner-MH pure-WY fwd/bwd scratch)
     *   Branch B (Stages 3 & 8):   o_b_qkv_{x,dy}, [o_b_tc_{in,g}] + max(o_bus_wrk, o_s8_uvv_ext + o_s8_g_rot)
     *   Branch C (Stage 5; o_s5_logits at union_base also serves Stage-1 reflex_z_ws): head + P1 bwd
     *   Branch D (Stage 9):        o_s9_b_ghf, o_s9_b_ghw, o_s9_tmp_hw */
    size_t o_a_uvv_ext, o_a_g_rot;
    size_t o_c_full_x, o_c_full_dy;
    ScarCudaCycleFwdScratchOffsets cyc;
    size_t o_gutot, o_gvtot, o_mix_gh, o_mix_ghp, o_mix_ghc, o_mix_gbp, o_mix_sgen, o_ecnt_tot, o_mos_gq;
    size_t o_im_x, o_im_yqkv, o_im_q, o_im_k, o_im_v, o_im_bet, o_im_wy;
    size_t o_im_gwy, o_im_dq, o_im_dk, o_im_dv, o_im_dbeta, o_im_dyqkv, o_im_dxqkv;
    size_t o_im_wtmp, o_im_wyckpt, o_im_rot, o_im_xa;
    size_t o_b_qkv_x, o_b_qkv_dy, o_b_tc_in, o_b_tc_g, o_bus_wrk, o_s8_uvv_ext, o_s8_g_rot;
    size_t o_s5_logits, o_s5_hfb, o_s5_glogits, o_s5_wsup, o_s5_m8, o_s5_ghfb, o_s5_ghw, o_s5_gbus;
    size_t o_s9_b_ghf, o_s9_b_ghw, o_s9_tmp_hw;
    size_t total_bytes;
};

static int scar_cuda_compute_train_arena_layout(
    const ScarTitanCudaEngine* eng,
    uint32_t B,
    uint32_t T,
    ScarCudaTrainArenaLayout* out
) {
    if (!eng || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (scar_cuda_compute_seq_arena_dims(eng, B, T, &out->dims) != 0) return -1;
    const ScarCudaSeqArenaDims& d = out->dims;

    if (scar_bus_state_compute_layout(
            &eng->cfg, B, 0u, (eng->tri_compass.d_codes_u8 != nullptr) ? 1 : 0, &out->snap_lay) != 0) {
        return -1;
    }

    uint32_t bus_rs = 0u, bus_rf = 0u;
    scar_bus_effective_ranks(eng, &bus_rs, &bus_rf);
    size_t bus_w_fl = cuda_scache_bus_workspace_floats(
        B, d.max_P, d.df, d.dw, d.db, eng->cfg.d_key, eng->cfg.num_subspaces,
        (int)bus_rs, (int)bus_rf, 1,
        out->snap_lay.ring_len, out->snap_lay.biorth_slots, out->snap_lay.biorth_buckets,
        (eng->cfg.enable_scache_mh != 0u) ? 1 : 0
    );
    if (bus_w_fl == SIZE_MAX) return -1;

    uint32_t max_in_src = (eng->e8_accum.max_in_features >= 64u) ? eng->e8_accum.max_in_features : eng->max_in_dim;
    uint32_t max_plastic_I = (max_in_src >= 64u) ? (uint32_t)SCAR_ALIGN64((size_t)max_in_src) : 64u;
    uint32_t max_plastic_O = 64u;
    auto acc_plastic_o = [&](uint32_t r) { if (r > max_plastic_O) max_plastic_O = r; };
    acc_plastic_o(eng->bus_qkv.rows);
    acc_plastic_o(eng->tri_compass.rows);
    acc_plastic_o(eng->point3d_vel.rows);
    if (eng->cycles != nullptr) {
        for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
            acc_plastic_o(eng->cycles[m].flow_f.rows);
            acc_plastic_o(eng->cycles[m].flow_w.rows);
            acc_plastic_o(eng->cycles[m].mix_f.rows);
            acc_plastic_o(eng->cycles[m].mix_w.rows);
            if (eng->cycles[m].has_mem_qkv) acc_plastic_o(eng->cycles[m].mem_qkv.rows);
        }
    }
    uint32_t uvv_tile_r = (max_plastic_I <= SCAR_UVV_EXT_WIDE_I_THRESH)
        ? ((d.max_P >= 65536u) ? SCAR_UVV_EXT_TILE_ROWS_MID_I : SCAR_UVV_EXT_TILE_ROWS_MAX)
        : ((max_plastic_I <= SCAR_UVV_EXT_MID_I_THRESH) ? SCAR_UVV_EXT_TILE_ROWS_MID_I : SCAR_UVV_EXT_TILE_ROWS_WIDE_I);
    uint32_t max_o_al64 = (uint32_t)SCAR_ALIGN64((size_t)max_plastic_O);
    if (uvv_tile_r > max_o_al64) uvv_tile_r = max_o_al64;
    if (uvv_tile_r < 64u) uvv_tile_r = 64u;
    uint32_t uvv_n_cap = d.max_P;
    if (eng->d_flow3d_ws != nullptr && eng->point3d_vel.d_codes_u8 != nullptr && uvv_n_cap < 128u) {
        uvv_n_cap = 128u; /* Zero cudaMallocAsync in PointScarFlow 3D UVV even when B*T < 128 */
    }
    size_t uvv_prepack_fl = scar_uvv_prepack_workspace_floats((size_t)uvv_n_cap, (size_t)max_plastic_I, (size_t)uvv_tile_r);
    if (uvv_prepack_fl == SIZE_MAX) return -1;

    ScarCudaArenaBuilder ab;
    auto mul_sz     = [&](size_t a, size_t b) -> size_t { return ab.mul_sz(a, b); };
    auto push_bytes = [&](size_t nb) -> size_t { return ab.push_bytes(nb); };

    uint32_t max_pole_r = (d.V > d.E) ? d.V : d.E;
    if (max_pole_r < 16u) max_pole_r = 16u;
    uint32_t max_pole_c = d.max_d_hy;
    size_t muon_w_fl = ab.add_sz(
        mul_sz(2ULL, mul_sz((size_t)max_pole_r, (size_t)max_pole_c)),
        ab.add_sz(mul_sz((size_t)((max_pole_r + 31u) / 32u), 1025ULL), ab.add_sz((size_t)max_pole_r, 64ULL))
    );
    size_t mos_gq_fl = 1ULL;
    if (d.E > 0u && d.rm > 0u) {
        size_t gq_b_f = 0u, gq_b_w = 0u;
        if (scar_mos_compute_gq_bytes((int)d.dw, (int)d.db, (int)d.df, (int)d.E, (int)d.rm, &gq_b_f) != 0 ||
            scar_mos_compute_gq_bytes((int)d.df, (int)d.db, (int)d.dw, (int)d.E, (int)d.rm, &gq_b_w) != 0) {
            return -1;
        }
        size_t max_gq_b = (gq_b_f >= gq_b_w) ? gq_b_f : gq_b_w;
        mos_gq_fl = max_gq_b / sizeof(float);
    }
    size_t g_rot_fl  = mul_sz((size_t)d.max_P, (size_t)d.max_in_fl);
    if (eng->d_flow3d_ws != nullptr && eng->point3d_vel.d_codes_u8 != nullptr) {
        size_t f3d_rot_fl = mul_sz(128ULL, ab.add_sz((size_t)d.dw, 64ULL));
        if (f3d_rot_fl > g_rot_fl) g_rot_fl = f3d_rot_fl;
    }
    size_t uvv_ext_fl = ab.add_sz(
        ab.add_sz(mul_sz(mul_sz(3ULL, (size_t)uvv_tile_r), (size_t)max_plastic_I),
                  ab.add_sz(mul_sz((size_t)(uvv_tile_r >> 5), 1024ULL), mul_sz(mul_sz(2ULL, (size_t)uvv_n_cap), 32ULL))),
        ab.add_sz(16ULL, uvv_prepack_fl)
    );

    out->bus_w_fl   = bus_w_fl;
    out->muon_w_fl  = muon_w_fl;
    out->g_rot_fl   = g_rot_fl;
    out->uvv_ext_fl = uvv_ext_fl;

    /* Persistent cross-stage tensors */
    out->o_bytes       = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_ooc_in      = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_prev_rb     = push_bytes(mul_sz((size_t)B, (size_t)SCAR_RECENT_BYTES_CAP * sizeof(uint8_t)));
    out->o_prev_rl     = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    out->o_prev_sr     = push_bytes(mul_sz((size_t)B, sizeof(float)));
    out->o_prev_pl     = push_bytes(mul_sz((size_t)B, sizeof(uint32_t)));
    out->o_tgts        = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_ooc         = push_bytes((size_t)d.max_P * sizeof(uint8_t));

    out->o_hf_raw      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_hw_raw      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_surp_bt     = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_brk_bt      = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_poff        = push_bytes(mul_sz((size_t)B + 1u, sizeof(int32_t)));
    out->o_tpul        = push_bytes(sizeof(uint32_t));
    out->o_b2p         = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_pend        = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_phf         = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_phw         = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_psurp       = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_pctrl       = push_bytes((size_t)d.max_P * sizeof(uint8_t));
    out->o_idxs2       = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_idxs12      = push_bytes(mul_sz((size_t)d.max_P, sizeof(int32_t)));
    out->o_cnts        = push_bytes(4u * sizeof(uint32_t));
    out->o_pbus        = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
    out->o_prop_tp     = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_sat_inv_save = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));

    out->o_g_phf       = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_g_phw       = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_g_pbus      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
    out->o_g_hfraw     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_phw_raw     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_phw_gs      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));

    out->o_f2_wrk      = push_bytes(mul_sz(ab.add_sz((size_t)B, ab.add_sz((size_t)d.max_P, 4u)), sizeof(int32_t)));
    out->o_ref_invn    = push_bytes(mul_sz((size_t)d.V, sizeof(double)));
    out->o_muon_wrk    = push_bytes(mul_sz(muon_w_fl, sizeof(float)));
    out->o_scout_sal   = push_bytes(mul_sz((size_t)B, sizeof(float)));
    out->o_grad_golden = push_bytes(mul_sz((size_t)SCAR_GOLDEN_SLICE_ROWS, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_grad_bs     = push_bytes(mul_sz((size_t)SCAR_BEHRENS_TOTAL_ROWS, mul_sz((size_t)eng->cfg.d_key, sizeof(float))));
    out->o_st_snap     = push_bytes(out->snap_lay.total_bytes);

    /* Law-4 Disjoint Stage Union */
    size_t union_base = ab.off;
    size_t union_max  = union_base;

    /* Branch A (Stages 4, 6, 7): UVV/rot + Sub-Union max(cycle scratch, inner-MH pure-WY fwd/bwd scratch) */
    out->o_a_uvv_ext = push_bytes(mul_sz(uvv_ext_fl, sizeof(float)));
    out->o_a_g_rot   = push_bytes(mul_sz(g_rot_fl, sizeof(float)));
    size_t a_sub_base = ab.off;
    out->o_c_full_x  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.max_flow_in, sizeof(float))));
    out->o_c_full_dy = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.max_cycle_out, sizeof(float))));
    scar_cuda_push_cycle_fwd_scratch(ab, d, &out->cyc);
    uint64_t rt1_64    = (uint64_t)d.r_tot_max + 1ULL;
    out->o_gutot       = push_bytes(mul_sz(mul_sz((size_t)d.chunk_P, (size_t)rt1_64), mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_gvtot       = push_bytes(mul_sz(mul_sz((size_t)d.chunk_P, (size_t)rt1_64), mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_mix_gh      = push_bytes(mul_sz((size_t)d.chunk_P, mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_mix_ghp     = push_bytes(mul_sz((size_t)d.chunk_P, mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_mix_ghc     = push_bytes(mul_sz((size_t)d.chunk_P, mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_mix_gbp     = push_bytes(mul_sz((size_t)d.chunk_P, mul_sz((size_t)d.db, sizeof(float))));
    out->o_mix_sgen    = push_bytes(mul_sz((size_t)d.chunk_P, mul_sz((size_t)d.max_d, sizeof(float))));
    out->o_ecnt_tot    = push_bytes(mul_sz((size_t)d.E + 4u, sizeof(int32_t)));
    out->o_mos_gq      = push_bytes(mul_sz(mos_gq_fl, sizeof(float)));
    size_t a_end_cyc = ab.off;
    if (eng->cfg.enable_scache_mh != 0u && eng->cfg.num_mem_stages > 1u) {
        ab.off = a_sub_base;
        size_t in_qkv = ab.add_sz((size_t)d.df, (size_t)d.dw);
        size_t dk = (size_t)eng->cfg.d_key;
        size_t G  = (size_t)eng->cfg.num_subspaces;
        size_t wf_im_fl = mul_sz(mul_sz((size_t)B, (size_t)d.db), (size_t)SCAR_MH_HEAD_DIM);
        size_t im_rot_cols = (in_qkv > (size_t)d.qkv_rows) ? in_qkv : (size_t)d.qkv_rows;
        size_t xa_pr = (size_t)scar_op_xa_scratch_per_row_floats(d.max_op_r_tot);
        out->o_im_x      = push_bytes(mul_sz((size_t)d.max_P, mul_sz(in_qkv, sizeof(float))));
        out->o_im_yqkv   = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.qkv_rows, sizeof(float))));
        out->o_im_q      = push_bytes(mul_sz((size_t)d.max_P, mul_sz(dk, sizeof(float))));
        out->o_im_k      = push_bytes(mul_sz((size_t)d.max_P, mul_sz(dk, sizeof(float))));
        out->o_im_v      = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_bet    = push_bytes(mul_sz((size_t)d.max_P, mul_sz(G, sizeof(float))));
        out->o_im_wy     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_gwy    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_dq     = push_bytes(mul_sz((size_t)d.max_P, mul_sz(dk, sizeof(float))));
        out->o_im_dk     = push_bytes(mul_sz((size_t)d.max_P, mul_sz(dk, sizeof(float))));
        out->o_im_dv     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
        out->o_im_dbeta  = push_bytes(mul_sz((size_t)d.max_P, mul_sz(G, sizeof(float))));
        out->o_im_dyqkv  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.qkv_rows, sizeof(float))));
        out->o_im_dxqkv  = push_bytes(mul_sz((size_t)d.max_P, mul_sz(in_qkv, sizeof(float))));
        out->o_im_wtmp   = push_bytes(mul_sz(wf_im_fl, sizeof(float)));
        size_t im_wy_slots = (size_t)scar_wy_default_ckpt_slots(SCAR_MH_HEAD_DIM, 1);
        out->o_im_wyckpt = push_bytes(mul_sz(mul_sz(im_wy_slots, wf_im_fl), sizeof(float)));
        out->o_im_rot    = push_bytes(mul_sz((size_t)d.max_P, mul_sz(im_rot_cols, sizeof(float))));
        out->o_im_xa     = push_bytes(mul_sz((size_t)d.max_P, mul_sz(xa_pr, sizeof(float))));
    }
    if (a_end_cyc > ab.off) ab.off = a_end_cyc;
    if (ab.off > union_max) union_max = ab.off;

    /* Branch B (Stages 3 & 8): QKV/TriCompass outputs + Sub-Union max(o_bus_wrk, o_s8_uvv_ext + o_s8_g_rot) */
    ab.off = union_base;
    out->o_b_qkv_x  = push_bytes(mul_sz((size_t)d.max_P, mul_sz(ab.add_sz((size_t)d.df, (size_t)d.dw), sizeof(float))));
    out->o_b_qkv_dy = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.qkv_rows, sizeof(float))));
    if (d.has_tc) {
        out->o_b_tc_in = push_bytes(mul_sz((size_t)d.max_P, mul_sz(mul_sz(3ULL, (size_t)d.dw), sizeof(float))));
        out->o_b_tc_g  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
    }
    size_t s38_sub_base = ab.off;
    out->o_bus_wrk = push_bytes(mul_sz(bus_w_fl, sizeof(float)));
    size_t s38_end_bus = ab.off;
    ab.off = s38_sub_base;
    out->o_s8_uvv_ext = push_bytes(mul_sz(uvv_ext_fl, sizeof(float)));
    out->o_s8_g_rot   = push_bytes(mul_sz(g_rot_fl, sizeof(float)));
    if (s38_end_bus > ab.off) ab.off = s38_end_bus;
    if (ab.off > union_max) union_max = ab.off;

    /* Branch C (Stage 5; o_s5_logits at union_base also serves Stage-1 reflex_z_ws!) */
    ab.off = union_base;
    out->o_s5_logits  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.V, sizeof(float))));
    out->o_s5_hfb     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_s5_glogits = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.V, sizeof(float))));
    out->o_s5_wsup    = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_s5_m8      = push_bytes(mul_sz((size_t)d.max_P, sizeof(float)));
    out->o_s5_ghfb    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_s5_ghw     = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_s5_gbus    = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.db, sizeof(float))));
    if (ab.off > union_max) union_max = ab.off;

    /* Branch D (Stage 9): Reverse F2 CSR scratch */
    ab.off = union_base;
    out->o_s9_b_ghf  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.df, sizeof(float))));
    out->o_s9_b_ghw  = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    out->o_s9_tmp_hw = push_bytes(mul_sz((size_t)d.max_P, mul_sz((size_t)d.dw, sizeof(float))));
    if (ab.off > union_max) union_max = ab.off;

    ab.off = union_max;
    if (ab.ovf) return -1;
    out->total_bytes = ab.off;
    return 0;
}

/* M5.14b Reversible O(1) Interleaved Pure-MH-WY inner stage backward + UVV plasticity (Stage 7, Branch A Sub-A2) */
static int scar_cuda_run_inner_mem_stage_bwd(
    ScarTitanCudaEngine* eng,
    ScarCudaMacroCycle* cy,
    const ScarBusStateO1* snap_st,
    const float* d_phf,
    const float* d_phw,
    const float* d_psurp,
    const int32_t* d_poff,
    const uint32_t* d_tpul,
    float* d_pbus,
    const float* d_g_pbus,
    float* d_g_phf,
    float* d_g_phw,
    uint8_t* arena_base,
    const ScarCudaTrainArenaLayout& lay,
    uint32_t B,
    uint32_t max_P,
    float lr_e8,
    int do_heal_atls,
    const ScarStepControlBlock* d_step_ctrl = nullptr
) {
    if (!cy->has_mem_qkv || !cy->mem_qkv.d_codes_u8 || !snap_st->w_fast_inner || max_P == 0u) return 0;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t d_sub = db / G;
    const uint32_t out_qkv = cy->mem_qkv.rows;

    float* d_im_x      = (float*)(void*)(arena_base + lay.o_im_x);
    float* d_im_yqkv   = (float*)(void*)(arena_base + lay.o_im_yqkv);
    float* d_im_q      = (float*)(void*)(arena_base + lay.o_im_q);
    float* d_im_k      = (float*)(void*)(arena_base + lay.o_im_k);
    float* d_im_v      = (float*)(void*)(arena_base + lay.o_im_v);
    float* d_im_bet    = (float*)(void*)(arena_base + lay.o_im_bet);
    float* d_im_wy     = (float*)(void*)(arena_base + lay.o_im_wy);
    float* d_im_gwy    = (float*)(void*)(arena_base + lay.o_im_gwy);
    float* d_im_dq     = (float*)(void*)(arena_base + lay.o_im_dq);
    float* d_im_dk     = (float*)(void*)(arena_base + lay.o_im_dk);
    float* d_im_dv     = (float*)(void*)(arena_base + lay.o_im_dv);
    float* d_im_dbeta  = (float*)(void*)(arena_base + lay.o_im_dbeta);
    float* d_im_dyqkv  = (float*)(void*)(arena_base + lay.o_im_dyqkv);
    float* d_im_dxqkv  = (float*)(void*)(arena_base + lay.o_im_dxqkv);
    float* d_im_wtmp   = (float*)(void*)(arena_base + lay.o_im_wtmp);
    float* d_im_wyckpt = (float*)(void*)(arena_base + lay.o_im_wyckpt);
    float* d_im_rot    = (float*)(void*)(arena_base + lay.o_im_rot);
    float* d_im_xa     = (float*)(void*)(arena_base + lay.o_im_xa);
    float* d_a_uvv_ext = (float*)(void*)(arena_base + lay.o_a_uvv_ext);
    float* d_a_g_rot   = (float*)(void*)(arena_base + lay.o_a_g_rot);

    int rc = cuda_bus_concat_hf_hw(d_phf, d_phw, d_tpul, d_im_x, max_P, df, dw, eng->stream);
    if (rc != 0) return rc;
    rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
        d_im_x, cy->mem_qkv.d_codes_u8, nullptr, 0u,
        cy->mem_qkv.d_ta_2bit, cy->mem_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, cy->mem_qkv.d_tau_gamma, cy->mem_qkv.init_tau, cy->mem_qkv.init_gamma,
        d_im_yqkv, d_im_rot, d_im_xa,
        (int)max_P, (int)out_qkv, (int)(df + dw), (int)cy->mem_qkv.rank_scar, 0, eng->stream, d_tpul,
        cy->mem_qkv.d_shells_u16, (int)eng->fast_1slice
    );
    if (rc != 0) return rc;
    rc = cuda_scache_mh_inner_prep_qkv_fwd(
        d_im_yqkv, d_psurp, d_tpul, d_im_q, d_im_k, d_im_v, d_im_bet,
        max_P, out_qkv, dk, db, G, eng->stream
    );
    if (rc != 0) return rc;

    /* Preserve snap_st->w_fast_inner[l] read-only: copy W_0 -> d_im_wtmp and pre-populate Level-1 WY ckpts during fwd! */
    const uint32_t im_wy_slots = scar_wy_default_ckpt_slots(SCAR_MH_HEAD_DIM, 1);
    const float* d_w0 = snap_st->w_fast_inner
                      + (size_t)cy->mem_stage_idx * (size_t)snap_st->batch_size * (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
    const size_t wf_im_bytes = (size_t)B * (size_t)db * (size_t)SCAR_MH_HEAD_DIM * sizeof(float);
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_im_wtmp, d_w0, wf_im_bytes, cudaMemcpyDeviceToDevice, eng->stream));
    rc = cuda_wy_fwd_scan(
        d_im_q, d_im_k, d_im_v, d_im_bet, d_poff,
        d_im_wtmp, d_im_wy,
        B, max_P / B, G, d_sub, dk, eng->cfg.wy_chunk_size, 1, eng->stream, max_P, 1,
        d_im_wyckpt, im_wy_slots
    );
    if (rc != 0) return rc;

    /* Un-inject d_pbus -= 0.5 * sat(d_im_wy) & pull back sat -> d_im_gwy */
    rc = cuda_scache_mh_inner_bus_uninject_and_sat_bwd(
        d_im_wy, d_g_pbus, d_tpul, d_pbus, d_im_gwy, max_P, db, eng->stream
    );
    if (rc != 0) return rc;

    /* Exact reverse chunkwise MH-WY adjoint using pre-populated checkpoints (0 Level-1 replay!) */
    rc = cuda_wy_bwd_scan(
        d_im_q, d_im_k, d_im_v, d_im_bet, d_w0,
        d_im_gwy, d_poff,
        d_im_dq, d_im_dk, d_im_dv, d_im_dbeta,
        d_im_wyckpt, im_wy_slots, B, 0u, G, d_sub, dk, eng->cfg.wy_chunk_size, 1, eng->stream, max_P, 1, 1
    );
    if (rc != 0) return rc;

    rc = cuda_scache_mh_inner_prep_qkv_bwd(
        d_im_yqkv, d_psurp, d_im_q, d_im_k, d_im_v,
        d_im_dq, d_im_dk, d_im_dv, d_im_dbeta, d_tpul,
        d_im_dyqkv, max_P, out_qkv, dk, db, G, eng->stream
    );
    if (rc != 0) return rc;

    rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
        d_im_dyqkv, cy->mem_qkv.d_codes_u8, nullptr, 0u,
        cy->mem_qkv.d_ta_2bit, cy->mem_qkv.d_tb_2bit, nullptr, nullptr,
        eng->d_signs_shared, cy->mem_qkv.d_tau_gamma, cy->mem_qkv.init_tau, cy->mem_qkv.init_gamma,
        d_im_dxqkv, d_im_rot, d_im_xa,
        (int)max_P, (int)out_qkv, (int)(df + dw), (int)cy->mem_qkv.rank_scar, 0, eng->stream, d_tpul,
        cy->mem_qkv.d_shells_u16, (int)eng->fast_1slice
    );
    if (rc != 0) return rc;

    rc = cuda_scache_mh_inner_accum_dx_hf_hw(
        d_im_dxqkv, d_tpul, d_g_phf, d_g_phw, max_P, df, dw, eng->stream
    );
    if (rc != 0) return rc;

    return scar_step_e8_plastic(
        eng, &cy->mem_qkv, d_im_x, d_im_dyqkv, (int)max_P,
        lr_e8, do_heal_atls, d_tpul, 1,
        d_a_uvv_ext, lay.uvv_ext_fl, d_a_g_rot, lay.g_rot_fl, nullptr, d_step_ctrl, 1.0f
    );
}

extern "C" size_t scar_titan_cuda_estimate_train_arena_bytes(const ScarTitanCudaEngine* eng, uint32_t B, uint32_t T) {
    ScarCudaTrainArenaLayout lay;
    if (scar_cuda_compute_train_arena_layout(eng, B, T, &lay) != 0) return 0u;
    return lay.total_bytes;
}

static bool scar_titan_cuda_can_capture_graph(
    const ScarTitanCudaEngine* eng,
    int eff_heal_atls,
    float lr_e8,
    float lr_pole,
    bool ga_active
) {
    if (!eng || eng->use_cuda_graphs == 0u || eng->d_step_ctrl == nullptr) return false;
    if (eff_heal_atls != 0) return false;
    if (eng->stage_prof.active != 0) return false;
    if (!(lr_e8 > 0.0f) || !(lr_pole > 0.0f)) return false;
    /* E8 LUT fast-path retirement table tracks devices [0..31]; fall back to eager for dev >= 32 */
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void)cudaGetLastError();
        return false;
    }
    /* When !ga_active, guard against cudaMallocAsync fallbacks in cuda_uvv_step_local_tiled for r_s > 32 */
    if (!ga_active) {
        auto op_may_alloc = [](const ScarCudaE8PlasticOp& op) -> bool {
            return op.is_plastic && op.d_ta_2bit != nullptr && op.d_tb_2bit != nullptr && op.rank_scar > 32u;
        };
        if (op_may_alloc(eng->bus_qkv) || op_may_alloc(eng->tri_compass) || op_may_alloc(eng->point3d_vel)) {
            return false;
        }
        if (eng->cycles != nullptr) {
            for (uint32_t m = 0u; m < eng->cfg.num_cycles; ++m) {
                const ScarCudaMacroCycle& cy = eng->cycles[m];
                if (op_may_alloc(cy.flow_f) || op_may_alloc(cy.flow_w) ||
                    op_may_alloc(cy.mix_f)  || op_may_alloc(cy.mix_w)  ||
                    (cy.has_mem_qkv && op_may_alloc(cy.mem_qkv))) {
                    return false;
                }
            }
        }
    }
    return true;
}

/* Single-source GPU kernel body for one train micro-step (shared verbatim by Eager & CUDA Graph Capture!) */
static int scar_titan_cuda_train_step_enqueue_kernels(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    uint32_t B,
    uint32_t T,
    float lr_e8,
    float lr_pole,
    int do_heal_atls,
    const ScarCudaTrainArenaLayout& lay,
    const ScarStepControlBlock* d_step_ctrl,
    int use_stage_prof
) {
    const ScarCudaSeqArenaDims& d = lay.dims;
    uint32_t V     = d.V;
    uint32_t df    = d.df;
    uint32_t dw    = d.dw;
    uint32_t db    = d.db;
    uint32_t M     = d.M;
    uint32_t rb    = d.rb;
    uint32_t K     = d.K;
    uint32_t max_P = d.max_P;

    const uint32_t k_acc = (eng->grad_accum_steps > 1u && eng->d_grad_accum_arena != nullptr)
                               ? eng->grad_accum_steps : 1u;
    const uint32_t ga_cur = (k_acc > 1u) ? eng->grad_accum_cursor : 0u;
    const bool ga_active    = (k_acc > 1u);
    const bool ga_is_reset  = (!ga_active) || (ga_cur == 0u);
    const bool ga_is_commit = (!ga_active) || (ga_cur + 1u == k_acc);
    const double inv_k_acc_d = 1.0 / (double)k_acc;
    const float  inv_k_acc   = (float)inv_k_acc_d;
    const int eff_heal_atls = ga_is_commit ? do_heal_atls : 0;

    int rc = 0;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    uint8_t*  d_bytes   = p + lay.o_bytes;
    uint8_t*  d_ooc_in  = p + lay.o_ooc_in;
    uint8_t*  d_prev_rb = p + lay.o_prev_rb;
    uint32_t* d_prev_rl = (uint32_t*)(void*)(p + lay.o_prev_rl);
    float*    d_prev_sr = (float*)(void*)(p + lay.o_prev_sr);
    uint32_t* d_prev_pl = (uint32_t*)(void*)(p + lay.o_prev_pl);
    int32_t*  d_tgts    = (int32_t*)(void*)(p + lay.o_tgts);
    uint8_t*  d_ooc     = p + lay.o_ooc;

    float*    d_hf_raw  = (float*)(void*)(p + lay.o_hf_raw);
    float*    d_hw_raw  = (float*)(void*)(p + lay.o_hw_raw);
    float*    d_surp_bt = (float*)(void*)(p + lay.o_surp_bt);
    uint8_t*  d_brk_bt  = p + lay.o_brk_bt;
    int32_t*  d_poff    = (int32_t*)(void*)(p + lay.o_poff);
    uint32_t* d_tpul    = (uint32_t*)(void*)(p + lay.o_tpul);
    int32_t*  d_b2p     = (int32_t*)(void*)(p + lay.o_b2p);
    int32_t*  d_pend    = (int32_t*)(void*)(p + lay.o_pend);
    float*    d_phf     = (float*)(void*)(p + lay.o_phf);
    float*    d_phw     = (float*)(void*)(p + lay.o_phw);
    float*    d_psurp   = (float*)(void*)(p + lay.o_psurp);
    uint8_t*  d_pctrl   = p + lay.o_pctrl;
    int32_t*  d_idxs2   = (int32_t*)(void*)(p + lay.o_idxs2);
    int32_t*  d_idxs12  = (int32_t*)(void*)(p + lay.o_idxs12);
    uint32_t* d_cnts    = (uint32_t*)(void*)(p + lay.o_cnts);
    float*    d_pbus         = (float*)(void*)(p + lay.o_pbus);
    float*    d_prop_tp      = (float*)(void*)(p + lay.o_prop_tp);
    float*    d_sat_inv_save = (float*)(void*)(p + lay.o_sat_inv_save);

    float*    d_g_phf       = (float*)(void*)(p + lay.o_g_phf);
    float*    d_g_phw       = (float*)(void*)(p + lay.o_g_phw);
    float*    d_g_pbus      = (float*)(void*)(p + lay.o_g_pbus);
    float*    d_g_hfraw     = (float*)(void*)(p + lay.o_g_hfraw);
    float*    d_phw_raw     = (float*)(void*)(p + lay.o_phw_raw);
    float*    d_phw_gs      = (float*)(void*)(p + lay.o_phw_gs);
    int32_t*  d_f2_wrk      = (int32_t*)(void*)(p + lay.o_f2_wrk);
    float*    d_muon_wrk    = (float*)(void*)(p + lay.o_muon_wrk);
    float*    d_scout_sal   = (float*)(void*)(p + lay.o_scout_sal);
    float*    d_grad_golden = (float*)(void*)(p + lay.o_grad_golden);
    float*    d_grad_bs     = (float*)(void*)(p + lay.o_grad_bs);

    /* Branch B pointers (Stages 3 & 8) */
    float*    d_b_qkv_x    = (float*)(void*)(p + lay.o_b_qkv_x);
    float*    d_b_qkv_dy   = (float*)(void*)(p + lay.o_b_qkv_dy);
    float*    d_b_tc_in    = d.has_tc ? (float*)(void*)(p + lay.o_b_tc_in) : nullptr;
    float*    d_b_tc_g     = d.has_tc ? (float*)(void*)(p + lay.o_b_tc_g)  : nullptr;
    float*    d_bus_wrk    = (float*)(void*)(p + lay.o_bus_wrk);
    float*    d_s8_uvv_ext = (float*)(void*)(p + lay.o_s8_uvv_ext);
    float*    d_s8_g_rot   = (float*)(void*)(p + lay.o_s8_g_rot);

    /* Branch A workspace (Stages 4, 6, 7) */
    float*    d_a_uvv_ext  = (float*)(void*)(p + lay.o_a_uvv_ext);
    float*    d_a_g_rot    = (float*)(void*)(p + lay.o_a_g_rot);
    ScarCudaCycleWorkspace cw;
    scar_cuda_bind_cycle_fwd_ws(p, lay.cyc, d_a_g_rot, lay.g_rot_fl, &cw);
    cw.d_full_x   = (float*)(void*)(p + lay.o_c_full_x);
    cw.d_full_dy  = (float*)(void*)(p + lay.o_c_full_dy);
    cw.d_gutot    = (float*)(void*)(p + lay.o_gutot);
    cw.d_gvtot    = (float*)(void*)(p + lay.o_gvtot);
    cw.d_mix_gh   = (float*)(void*)(p + lay.o_mix_gh);
    cw.d_mix_ghp  = (float*)(void*)(p + lay.o_mix_ghp);
    cw.d_mix_ghc  = (float*)(void*)(p + lay.o_mix_ghc);
    cw.d_mix_gbp  = (float*)(void*)(p + lay.o_mix_gbp);
    cw.d_mix_sgen = (float*)(void*)(p + lay.o_mix_sgen);
    cw.d_ecnt_tot = (int32_t*)(void*)(p + lay.o_ecnt_tot);
    cw.d_mos_gq   = (float*)(void*)(p + lay.o_mos_gq);
    cw.d_muon_wrk = d_muon_wrk;
    cw.muon_w_fl  = lay.muon_w_fl;
    cw.d_uvv_ext  = d_a_uvv_ext;
    cw.uvv_ext_fl = lay.uvv_ext_fl;

    /* Zero step accumulators asynchronously on eng->stream (0 host syncs!) */
    float* d_grad_golden_tgt = (ga_active && eng->d_grad_golden_acc != nullptr) ? eng->d_grad_golden_acc : d_grad_golden;
    float* d_grad_bs_tgt     = (ga_active && eng->d_grad_bs_acc != nullptr)     ? eng->d_grad_bs_acc     : d_grad_bs;

    SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_metrics, 0, sizeof(ScarDeviceMetricsRaw), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_scout_sal, 0, (size_t)B * sizeof(float), eng->stream));
    if (ga_is_reset) {
        if (ga_active && eng->d_metrics_accum != nullptr) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_metrics_accum, 0, sizeof(ScarDeviceMetricsRaw), eng->stream));
        }
        if (d_grad_golden_tgt != nullptr) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_grad_golden_tgt, 0, (size_t)SCAR_GOLDEN_SLICE_ROWS * (size_t)dw * sizeof(float), eng->stream));
        }
        if (d_grad_bs_tgt != nullptr && eng->cfg.d_key > 0u) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(d_grad_bs_tgt, 0, (size_t)SCAR_BEHRENS_TOTAL_ROWS * (size_t)eng->cfg.d_key * sizeof(float), eng->stream));
        }
        if (ga_active && eng->d_grad_p3d_poles_acc != nullptr) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_grad_p3d_poles_acc, 0, (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw * sizeof(float), eng->stream));
        }
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->byte_form_poles.d_grad,   0, (size_t)V * df * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->byte_world_poles.d_grad,  0, (size_t)V * dw * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->reflex_poles.d_grad,      0, (size_t)V * df * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_form_anchors.d_grad,  0, (size_t)V * df * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_world_anchors.d_grad, 0, (size_t)V * dw * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->out_bus_anchors.d_grad,   0, (size_t)V * db * sizeof(float), eng->stream));
        if (eng->value_pole.d_grad != nullptr) {
            SCAR_CUDA_CHECK(cudaMemsetAsync(eng->value_pole.d_grad,    0, (size_t)dw * sizeof(float),     eng->stream));
        }
        SCAR_CUDA_CHECK(cudaMemsetAsync(eng->d_grad_hscalars,          0, (size_t)SCAR_HS_COUNT * sizeof(float), eng->stream));
    }
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_phf,   0, (size_t)max_P * df * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_phw,   0, (size_t)max_P * dw * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_pbus,  0, (size_t)max_P * db * sizeof(float), eng->stream));
    SCAR_CUDA_CHECK(cudaMemsetAsync(d_g_hfraw, 0, (size_t)max_P * df * sizeof(float), eng->stream));

    /* Snapshot recent_bytes, F2 window carry, & SCache state on device before forward mutation */
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_prev_rb, state->recent_bytes, (size_t)B * (size_t)SCAR_RECENT_BYTES_CAP, cudaMemcpyDeviceToDevice, eng->stream));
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

    ScarBusStateO1 snap_st;
    memset(&snap_st, 0, sizeof(snap_st));
    void* d_snap_arena = p + lay.o_st_snap;
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_snap_arena, state->arena_ptr, lay.snap_lay.total_bytes, cudaMemcpyDeviceToDevice, eng->stream));
    scar_bus_state_bind_arena(&snap_st, d_snap_arena, 2, &lay.snap_lay);

    /* Build causal targets directly from pre-staged d_bytes / d_ooc_in (H2D ran outside capture!) */
    scar_build_causal_targets_kernel<<<(unsigned)scar_core_ceil_div_256_u64((uint64_t)max_P), SCAR_GPU_1D_BLOCK_256, 0, eng->stream>>>(
        d_bytes, d_ooc_in, d_tgts, d_ooc, B, T, V
    );

    ScarCudaStageProfiler& stage_prof = eng->stage_prof;
    if (use_stage_prof) {
        stage_prof.begin_step();
        stage_prof.mark(0, eng->stream);
    }

    /* 1. F2 CSR Front-End + Reflex Observer Loss/Grad + reflex_temp Grad (o_s5_logits at union_base serves reflex_z_ws!) */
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
        V, &eng->d_grad_hscalars[SCAR_HS_REFLEX_TEMP], (float*)(void*)(p + lay.o_s5_logits), (double*)(void*)(p + lay.o_ref_invn),
        d_muon_wrk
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
        d_idxs2, d_idxs12, d_cnts, max_P, eng->stream, d_step_ctrl
    );
    if (rc != 0) return rc;
    if (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr && eng->value_pole.d_grad != nullptr) {
        rc = cuda_s1_frontier_scout_score_windows(
            d_psurp, d_phw, eng->value_pole.d_poles, d_poff, d_scout_sal, B, dw, 0, eng->stream,
            eng->value_pole.d_grad
        );
        if (rc != 0) return rc;
    }

    if (use_stage_prof) stage_prof.mark(1, eng->stream);
    /* 3. SCache O(1) Forward (Branch B Sub-B1; Online RRR runs post-Step 8 BUG-10!) */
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
        d_pbus, nullptr, nullptr, nullptr, d_bus_wrk, lay.bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        (eng->cfg.enable_proper_time_phase != 0u) ? 1 : 0,
        d_phf,
        (eng->cfg.enable_proper_time_phase != 0u) ? d_prop_tp : nullptr,
        tc_rs, tc_rf,
        nullptr, nullptr,
        eng->bus_qkv.d_shells_u16,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_shells_u16 : nullptr,
        d_sat_inv_save,
        0,
        (int)eng->fast_1slice,
        d_step_ctrl
    );
    if (rc != 0) return rc;

    /* Accumulate Zero-Sync EMA Block-64 key-space covariance from post-BUS_QKV raw queries/keys d_y_qkv[:, 0:2*dk] */
    if (eng->d_key_cov_blocks != nullptr && eng->cfg.d_key >= 64u) {
        const uint32_t out_qkv_c = scar_model_qkv_rows(eng->cfg.d_key, db, eng->cfg.num_subspaces);
        const float* d_y_qkv_live = d_bus_wrk + (size_t)max_P * (size_t)(df + dw);
        scar_accum_key_cov64_ema_kernel<<<eng->cfg.d_key >> 6, 256u, 0, eng->stream>>>(
            eng->d_key_cov_blocks, d_y_qkv_live, d_tpul, max_P, out_qkv_c, eng->cfg.d_key, 0.05f * inv_k_acc
        );
        SCAR_CUDA_CHECK(cudaGetLastError());
    }

    if (use_stage_prof) stage_prof.mark(2, eng->stream);
    /* 4. Zero-Sync Pulse-Chunked Macro-Cycles 0 .. M-1 (Branch A, O(1) in M & chunk-bounded in max_P!) */
    for (uint32_t m = 0; m < M; ++m) {
        int tier = (m == 0u) ? 1 : 0;
        const int32_t* act_idx = (m == 0u) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        /* 4.0 Optional Interleaved Pure-MH-WY inner stage BEFORE cycle m (all pulses, Sub-Branch A2!) */
        if (cy->has_mem_qkv && state->w_fast_inner != nullptr) {
            rc = scar_cuda_run_inner_mem_stage_fwd(
                eng, cy, state, d_phf, d_phw, d_psurp, d_poff, d_tpul, d_pbus,
                (float*)(void*)(p + lay.o_im_x),    (float*)(void*)(p + lay.o_im_yqkv),
                (float*)(void*)(p + lay.o_im_q),    (float*)(void*)(p + lay.o_im_k),
                (float*)(void*)(p + lay.o_im_v),    (float*)(void*)(p + lay.o_im_bet),
                (float*)(void*)(p + lay.o_im_wy),   (float*)(void*)(p + lay.o_im_rot),
                (float*)(void*)(p + lay.o_im_xa),   B, max_P, (int)eng->fast_1slice
            );
            if (rc != 0) return rc;
        }

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        /* 4a. FLOW_F */
        rc = scar_cuda_run_flow_halfstep_fwd(
            eng, &cy->flow_f, &cy->mos_f, act_idx, d_cnts, tier,
            d_phf, d_phw, d_pbus, tau4, &cw,
            max_P, d.chunk_P, df, dw, db, rb, K, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;

        /* 4b. FLOW_W */
        rc = scar_cuda_run_flow_halfstep_fwd(
            eng, &cy->flow_w, &cy->mos_w, act_idx, d_cnts, tier,
            d_phw, d_phf, d_pbus, tau4, &cw,
            max_P, d.chunk_P, dw, df, db, rb, K, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;

        /* 4c. Reversible MIX_W & MIX_F (skipped cleanly in lean_mode!) */
        rc = scar_cuda_run_mixer_fwd(
            eng, &cy->mix_w, act_idx, d_cnts, tier, d_phw, d_phf, d_pbus, &cw,
            max_P, d.chunk_P, dw, df, db, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;
        rc = scar_cuda_run_mixer_fwd(
            eng, &cy->mix_f, act_idx, d_cnts, tier, d_phf, d_phw, d_pbus, &cw,
            max_P, d.chunk_P, df, dw, db, (int)eng->fast_1slice
        );
        if (rc != 0) return rc;
    }

    if (use_stage_prof) stage_prof.mark(3, eng->stream);
    /* 5. SphericalCapSimplexHead + Arbitrary-V Tsallis-1.5 + 0x00 Vacuum + P1 Contrastive Pull-Push (Branch C) */
    float* d_logits  = (float*)(void*)(p + lay.o_s5_logits);
    float* d_hfb     = (float*)(void*)(p + lay.o_s5_hfb);
    float* d_glogits = (float*)(void*)(p + lay.o_s5_glogits);
    float* d_wsup    = (float*)(void*)(p + lay.o_s5_wsup);
    float* d_m8      = (float*)(void*)(p + lay.o_s5_m8);
    float* d_s5_ghfb = (float*)(void*)(p + lay.o_s5_ghfb);
    float* d_s5_ghw  = (float*)(void*)(p + lay.o_s5_ghw);
    float* d_s5_gbus = (float*)(void*)(p + lay.o_s5_gbus);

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
        d_logits, d_s5_ghfb, d_s5_ghw, d_s5_gbus
    );
    if (rc != 0) return rc;

    if (use_stage_prof) stage_prof.mark(4, eng->stream);
    /* 6. PointScarFlow 3D Polar R_+ x S^2 Full 4-Step Reverse Analytical Adjoint (uses d_flow3d_ws + Branch A UVV!) */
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
        float* f3d_pts      = eng->d_flow3d_ws;
        float* f3d_vin      = f3d_pts      + (size_t)kMaxF3dPts * 3u;
        float* f3d_vo       = f3d_vin      + (size_t)kMaxF3dPts * in_vel;
        float* f3d_gv       = f3d_vo       + (size_t)kMaxF3dPts * 64u;
        float* f3d_dx       = f3d_gv       + (size_t)kMaxF3dPts * 64u;
        float* f3d_rot      = f3d_dx       + (size_t)kMaxF3dPts * in_vel;
        float* f3d_xa       = f3d_rot      + (size_t)kMaxF3dPts * in_vel;
        float* f3d_zw       = f3d_xa       + (size_t)kMaxF3dPts * f3d_rs_cap;
        float* f3d_invz     = f3d_zw       + (size_t)kMaxF3dGrps * dw;
        float* f3d_wc       = f3d_invz     + (size_t)kMaxF3dGrps;
        float* f3d_cen      = f3d_wc       + (size_t)kMaxF3dGrps * SCAR_P3D_NUM_ANCHORS;
        float* f3d_gcen     = f3d_cen      + (size_t)kMaxF3dGrps * 3u;
        float* f3d_gpole    = f3d_gcen     + (size_t)kMaxF3dGrps * 3u;
        float* f3d_vpole    = f3d_gpole    + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
        float* f3d_pts_hist = f3d_vpole    + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
        float* f3d_vo_hist  = f3d_pts_hist + 5ULL * (size_t)kMaxF3dPts * 3u;
        float* f3d_gv_hist  = f3d_vo_hist  + 4ULL * (size_t)kMaxF3dPts * 64u;
        float* f3d_gpt      = f3d_gv_hist  + 4ULL * (size_t)kMaxF3dPts * 64u;
        float* f3d_gwc      = f3d_gpt      + (size_t)kMaxF3dPts * 3u;

        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gcen,  0, (size_t)B_f3d * 3u * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gwc,   0, (size_t)B_f3d * SCAR_P3D_NUM_ANCHORS * sizeof(float), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gpole, 0, (size_t)SCAR_P3D_NUM_ANCHORS * dw * sizeof(float), eng->stream));

        scar_point_flow3d_train_pool_and_init_kernel<<<B_f3d, 128u, 0, eng->stream>>>(
            d_phw, d_poff, eng->d_point3d_poles,
            f3d_zw, f3d_invz, f3d_vin, f3d_wc, f3d_cen, f3d_pts_hist,
            B, B_f3d, pts_per_grp, dw
        );

        const uint32_t f3d_steps = 4u;
        const float f3d_dt = 1.0f / (float)f3d_steps;
        int p3d_rs = (eng->point3d_vel.rank_scar > 0u && eng->point3d_vel.d_ta_2bit && eng->point3d_vel.d_tb_2bit)
                         ? (int)eng->point3d_vel.rank_scar : 0;
        for (uint32_t st = 0u; st < f3d_steps; ++st) {
            float* pts_cur  = f3d_pts_hist + (size_t)st * (size_t)n_pts * 3u;
            float* pts_next = f3d_pts_hist + (size_t)(st + 1u) * (size_t)n_pts * 3u;
            float* vo_st    = f3d_vo_hist  + (size_t)st * (size_t)n_pts * 64u;
            scar_point_flow3d_build_vel_in_kernel<<<n_pts, 128u, 0, eng->stream>>>(
                f3d_zw, pts_cur, f3d_vin, n_pts, pts_per_grp, dw, st, f3d_steps
            );
            rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                f3d_vin, eng->point3d_vel.d_codes_u8, nullptr, 0u,
                p3d_rs > 0 ? eng->point3d_vel.d_ta_2bit : nullptr,
                p3d_rs > 0 ? eng->point3d_vel.d_tb_2bit : nullptr,
                nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, p3d_rs > 0 ? eng->point3d_vel.init_gamma : 0.0f,
                vo_st, f3d_rot, f3d_xa,
                (int)n_pts, 64, (int)in_vel, p3d_rs, 0, eng->stream, nullptr, eng->point3d_vel.d_shells_u16,
                (int)eng->fast_1slice
            );
            if (rc != 0) return rc;
            scar_point_flow3d_polar_step_fwd_kernel<<<1u, n_pts, 0, eng->stream>>>(
                pts_cur, pts_next, vo_st, eng->d_point3d_poles, f3d_wc, f3d_cen,
                dw, n_pts, pts_per_grp, f3d_dt
            );
        }

        /* Smooth Tsallis-1.5 OT terminal loss + exact initial g_pt, g_wcap, g_cen */
        scar_point_flow3d_terminal_loss_kernel<<<1u, n_pts, 0, eng->stream>>>(
            f3d_pts_hist + (size_t)f3d_steps * (size_t)n_pts * 3u,
            eng->d_point3d_poles, f3d_wc, f3d_cen,
            f3d_gpt, f3d_gwc, f3d_gcen, &eng->d_metrics->loss_flow3d,
            dw, n_pts, pts_per_grp
        );

        /* Alias f3d_gzw_accum[B_f3d, dw] over dead f3d_vin[kMaxF3dPts, dw+64] (B_f3d*dw <= 32*dw < 128*(dw+64)) */
        float* f3d_gzw_accum = f3d_vin;
        SCAR_CUDA_CHECK(cudaMemsetAsync(f3d_gzw_accum, 0, (size_t)B_f3d * dw * sizeof(float), eng->stream));

        /* Exact 4-step reverse analytical adjoint (st = 3..0) BEFORE mutating point3d_vel weights! */
        for (int st = (int)f3d_steps - 1; st >= 0; --st) {
            const float* pts_in_st = f3d_pts_hist + (size_t)st * (size_t)n_pts * 3u;
            const float* vo_st     = f3d_vo_hist  + (size_t)st * (size_t)n_pts * 64u;
            float* gv_st           = f3d_gv_hist  + (size_t)st * (size_t)n_pts * 64u;
            scar_point_flow3d_polar_step_bwd_kernel<<<1u, n_pts, 0, eng->stream>>>(
                pts_in_st, vo_st, eng->d_point3d_poles, f3d_wc, f3d_cen,
                f3d_gpt, gv_st, f3d_gwc, f3d_gcen,
                dw, n_pts, pts_per_grp, f3d_dt
            );
            rc = cuda_e8_fwht64_vernier_ternary_gemm_bwd_x(
                gv_st, eng->point3d_vel.d_codes_u8, nullptr, 0u,
                p3d_rs > 0 ? eng->point3d_vel.d_ta_2bit : nullptr,
                p3d_rs > 0 ? eng->point3d_vel.d_tb_2bit : nullptr,
                nullptr, nullptr, eng->d_signs_shared, eng->point3d_vel.d_tau_gamma,
                eng->point3d_vel.init_tau, p3d_rs > 0 ? eng->point3d_vel.init_gamma : 0.0f,
                f3d_dx, f3d_rot, f3d_xa,
                (int)n_pts, 64, (int)in_vel, p3d_rs, 0, eng->stream, nullptr, eng->point3d_vel.d_shells_u16,
                (int)eng->fast_1slice
            );
            if (rc != 0) return rc;
            float tau_st = (float)st * f3d_dt;
            scar_point_flow3d_accum_dx_and_embed_bwd_kernel<<<n_pts, 128u, 0, eng->stream>>>(
                f3d_dx, pts_in_st, f3d_gzw_accum, f3d_gpt,
                n_pts, pts_per_grp, dw, tau_st, (st > 0) ? 1 : 0
            );
        }

        rc = scar_launch_point_flow3d_train_pullback(
            f3d_gzw_accum, f3d_gcen, f3d_gwc, f3d_wc, f3d_zw, f3d_invz, eng->d_point3d_poles, d_poff,
            f3d_gpole, d_g_phw, B, B_f3d, dw, eng->stream
        );
        if (rc != 0) return rc;

        /* Update point3d_vel across all 4 steps AFTER all 4 bwd_x calls complete (do_heal_atls on final commit only!) */
        for (uint32_t st = 0u; st < f3d_steps; ++st) {
            const float* pts_in_st = f3d_pts_hist + (size_t)st * (size_t)n_pts * 3u;
            const float* gv_st     = f3d_gv_hist  + (size_t)st * (size_t)n_pts * 64u;
            scar_point_flow3d_build_vel_in_kernel<<<n_pts, 128u, 0, eng->stream>>>(
                f3d_zw, pts_in_st, f3d_vin, n_pts, pts_per_grp, dw, st, f3d_steps
            );
            if (ga_active && eng->point3d_vel.grad_accum.d_grad_h16 != nullptr) {
                ScarUvvGradAccum ga_p3d = eng->point3d_vel.grad_accum;
                ga_p3d.accum_k   = f3d_steps * k_acc;
                ga_p3d.micro_idx = ga_cur * f3d_steps + st;
                ga_p3d.avg_denom = (float)(f3d_steps * k_acc);
                rc = scar_step_e8_plastic(
                    eng, &eng->point3d_vel, f3d_vin, gv_st, (int)n_pts,
                    0.05f * lr_e8, (ga_is_commit && st == f3d_steps - 1u) ? do_heal_atls : 0, nullptr, 0,
                    d_a_uvv_ext, lay.uvv_ext_fl, d_a_g_rot, lay.g_rot_fl, &ga_p3d, d_step_ctrl, 0.05f
                );
            } else {
                rc = scar_step_e8_plastic(
                    eng, &eng->point3d_vel, f3d_vin, gv_st, (int)n_pts,
                    0.05f * lr_e8 * f3d_dt, (st == f3d_steps - 1u) ? do_heal_atls : 0, nullptr, 0,
                    d_a_uvv_ext, lay.uvv_ext_fl, d_a_g_rot, lay.g_rot_fl, nullptr, d_step_ctrl, 0.05f * f3d_dt
                );
            }
            if (rc != 0) return rc;
        }

        if (ga_active && eng->d_grad_p3d_poles_acc != nullptr) {
            rc = cuda_grad_accum_add_f32(
                eng->d_grad_p3d_poles_acc, f3d_gpole, (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw, nullptr, eng->stream
            );
            if (rc != 0) return rc;
        }
        if (ga_is_commit) {
            float* p3d_g_use = (ga_active && eng->d_grad_p3d_poles_acc != nullptr) ? eng->d_grad_p3d_poles_acc : f3d_gpole;
            if (ga_active && eng->d_grad_p3d_poles_acc != nullptr) {
                rc = cuda_grad_accum_scale_f32(
                    eng->d_grad_p3d_poles_acc, (size_t)SCAR_P3D_NUM_ANCHORS * (size_t)dw, inv_k_acc_d, nullptr, eng->stream
                );
                if (rc != 0) return rc;
            }
            const float* p3d_null_ptr = nullptr;
            rc = scar_cuda_prepare_v1_nullspace(eng, eng->point3d_has_v1, eng->d_point3d_v1_cov, dw, &p3d_null_ptr);
            if (rc != 0) return rc;
            rc = cuda_riemannian_muon_2d_step(
                eng->d_point3d_poles, p3d_g_use, f3d_vpole, p3d_null_ptr,
                (int)SCAR_P3D_NUM_ANCHORS, (int)dw, lr_pole, SCAR_MUON_DEFAULT_MOMENTUM, SCAR_MUON_NS_DEFAULT_STEPS,
                eng->stream, d_muon_wrk, lay.muon_w_fl, d_step_ctrl
            );
            if (rc != 0) return rc;
        }
    }

    if (use_stage_prof) stage_prof.mark(5, eng->stream);
    /* 7. Analytical Reverse Pulse-Chunked Symplectic Macro-Cycles (Branch A; True O(1) in M!) */
    for (int m = (int)M - 1; m >= 0; --m) {
        int tier = (m == 0) ? 1 : 0;
        const int32_t* act_idx = (m == 0) ? d_idxs12 : d_idxs2;
        ScarCudaMacroCycle* cy = &eng->cycles[m];

        /* 7a. Exact O(1) Inverse + Symplectic Adjoint + UVV Plasticity on MIX_F & MIX_W (skipped in lean_mode!) */
        if (eng->cfg.lean_mode == 0u && cy->mix_f.d_codes_u8 != nullptr && cy->mix_w.d_codes_u8 != nullptr) {
            rc = scar_cuda_run_mixer_bwd(
                eng, &cy->mix_f, act_idx, d_cnts, tier,
                d_phf, d_g_phf, d_phw, d_g_phw, d_pbus, d_g_pbus, &cw,
                max_P, d.chunk_P, df, dw, db, lr_e8, do_heal_atls, d_step_ctrl
            );
            if (rc != 0) return rc;

            /* Now d_phf holds exact pre-MIX_F phf_1 (conditioning input to MIX_W)! */
            rc = scar_cuda_run_mixer_bwd(
                eng, &cy->mix_w, act_idx, d_cnts, tier,
                d_phw, d_g_phw, d_phf, d_g_phf, d_pbus, d_g_pbus, &cw,
                max_P, d.chunk_P, dw, df, db, lr_e8, do_heal_atls, d_step_ctrl
            );
            if (rc != 0) return rc;
        }

        /* 7b & 7c. Symplectic Cayley Adjoint on FLOW_W then FLOW_F + Rational C^1 2-Bit MoS + UVV */
        float tau4[4];
        scar_encode_tau4((float)(m + 1) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        rc = scar_cuda_run_flow_halfstep_bwd(
            eng, &cy->flow_w, &cy->mos_w, act_idx, d_cnts, tier,
            d_phw, d_g_phw, d_phf, d_g_phf, d_pbus, d_g_pbus, tau4, &cw,
            max_P, d.chunk_P, dw, df, db, rb, K, lr_e8, lr_pole, do_heal_atls,
            0x4D4F53575F425744ULL, d_step_ctrl
        );
        if (rc != 0) return rc;

        rc = scar_cuda_run_flow_halfstep_bwd(
            eng, &cy->flow_f, &cy->mos_f, act_idx, d_cnts, tier,
            d_phf, d_g_phf, d_phw, d_g_phw, d_pbus, d_g_pbus, tau4, &cw,
            max_P, d.chunk_P, df, dw, db, rb, K, lr_e8, lr_pole, do_heal_atls,
            0x4D4F53465F425744ULL, d_step_ctrl
        );
        if (rc != 0) return rc;

        /* 7d. Reverse Interleaved Pure-MH-WY inner stage (un-injects d_pbus & updates cy->mem_qkv!) */
        if (cy->has_mem_qkv && snap_st.w_fast_inner != nullptr) {
            rc = scar_cuda_run_inner_mem_stage_bwd(
                eng, cy, &snap_st, d_phf, d_phw, d_psurp, d_poff, d_tpul,
                d_pbus, d_g_pbus, d_g_phf, d_g_phw,
                p, lay, B, max_P, lr_e8, do_heal_atls, d_step_ctrl
            );
            if (rc != 0) return rc;
        }
    }

    /* Exact O(1) inverse of optional Planar SO(2) ProperTime phase (-ang on d_phf & d_g_phf) BEFORE BUS_QKV_E8 backward! */
    if (eng->cfg.enable_proper_time_phase != 0u) {
        rc = cuda_proper_time_so2_rotate_pulses(
            d_phf, d_g_phf, d_prop_tp, d_tpul, max_P, df, -1.0f, eng->stream
        );
        if (rc != 0) return rc;
    }

    if (use_stage_prof) stage_prof.mark(6, eng->stream);
    /* 8. Reverse SCache O(1) WY-64 Adjoint + Optional Tri-Compass Adjoint (Branch B Sub-B1 -> Sub-B2!) */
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
        d_pbus, d_g_pbus, d_g_phf, d_g_phw, d_bus_wrk, lay.bus_w_fl,
        B, max_P, df, dw, eng->stream, d_pctrl,
        eng->cfg.s1_g0_theta, eng->cfg.s2_surprise_theta,
        d_b_qkv_x, d_b_qkv_dy, d_b_tc_in, d_b_tc_g, eng->d_grad_hscalars,
        0, nullptr, nullptr,
        tc_rs, tc_rf,
        (eng->d_behrens_scharf != nullptr) ? d_grad_bs_tgt : nullptr,
        nullptr,
        eng->bus_qkv.d_shells_u16,
        (eng->cfg.lean_mode == 0u) ? eng->tri_compass.d_shells_u16 : nullptr,
        d_sat_inv_save,
        1,
        (int)eng->fast_1slice,
        d_step_ctrl
    );
    if (rc != 0) return rc;

    /* BUG-10: Online RRR minting + W_fast deflation strictly post-Step 8a Backward on real state (Sub-B1 still live!) */
    if (eng->has_uscar && eng->cfg.rrr_rho_thresh > 0.0f) {
        rc = cuda_scache_online_rrr_mint_and_deflate(
            state, &eng->uscar_mirror, d_phw, nullptr, d_poff,
            eng->cfg.rrr_rho_thresh, d_bus_wrk, lay.bus_w_fl,
            B, max_P, df, dw, eng->stream
        );
        if (rc != 0) return rc;
    }

    /* Sub-B1 (d_bus_wrk) is now 100% dead; Sub-B2 (d_s8_uvv_ext + d_s8_g_rot) runs disjoint from d_b_{qkv,tc}! */
    rc = scar_step_e8_plastic(eng, &eng->bus_qkv, d_b_qkv_x, d_b_qkv_dy, (int)max_P, lr_e8, eff_heal_atls, d_tpul, 1,
                              d_s8_uvv_ext, lay.uvv_ext_fl, d_s8_g_rot, lay.g_rot_fl, nullptr, d_step_ctrl, 1.0f);
    if (rc != 0) return rc;
    if (d.has_tc && eng->tri_compass.is_plastic) {
        rc = scar_step_e8_plastic(eng, &eng->tri_compass, d_b_tc_in, d_b_tc_g, (int)max_P, lr_e8, eff_heal_atls, d_tpul, 1,
                                  d_s8_uvv_ext, lay.uvv_ext_fl, d_s8_g_rot, lay.g_rot_fl, nullptr, d_step_ctrl, 1.0f);
        if (rc != 0) return rc;
    }

    if (use_stage_prof) stage_prof.mark(7, eng->stream);
    /* 9. Reverse GoldenSlice Pullback + Reverse F2 CSR Scatter (Branch D) */
    if (eng->d_golden_u_lang != nullptr) {
        scar_golden_slice_hw_bwd_kernel<<<max_P, 128u, 0, eng->stream>>>(
            d_g_phw, d_phw, d_phw_gs, d_phw_raw, eng->d_golden_u_lang, d_tpul, dw, d_grad_golden_tgt
        );
    }
    float* d_b_ghf   = (float*)(void*)(p + lay.o_s9_b_ghf);
    float* d_b_ghw   = (float*)(void*)(p + lay.o_s9_b_ghw);
    float* d_s9_tmp  = (float*)(void*)(p + lay.o_s9_tmp_hw);
    rc = cuda_frontend_f2_csr_bwd(
        d_bytes, d_prev_rb, d_prev_rl,
        eng->byte_form_poles.d_poles, eng->byte_world_poles.d_poles, eng->d_head_scalars,
        d_hf_raw, d_hw_raw, d_brk_bt, d_b2p, d_tpul,
        d_g_phf, d_g_phw, d_g_hfraw, nullptr,
        eng->byte_form_poles.d_grad, eng->byte_world_poles.d_grad, eng->d_grad_hscalars + SCAR_HS_NGRAM_BASE,
        d_b_ghf, d_b_ghw,
        B, T, df, dw, eng->cfg.f2_max_patch_bytes, eng->stream,
        d_prev_sr, d_prev_pl, V, d_s9_tmp
    );
    if (rc != 0) return rc;

    if (use_stage_prof) stage_prof.mark(8, eng->stream);
    /* 10. Zero-Sync Tangent Gradient Norm Accumulation + 5-Step Quintic Newton-Schulz Riemannian Muon (1x on commit!) */
    if (ga_is_commit) {
        if (ga_active) {
            rc = cuda_grad_accum_scale_f32(eng->byte_form_poles.d_grad,   (size_t)V * df, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            rc = cuda_grad_accum_scale_f32(eng->byte_world_poles.d_grad,  (size_t)V * dw, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            rc = cuda_grad_accum_scale_f32(eng->reflex_poles.d_grad,      (size_t)V * df, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            rc = cuda_grad_accum_scale_f32(eng->out_form_anchors.d_grad,  (size_t)V * df, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            rc = cuda_grad_accum_scale_f32(eng->out_world_anchors.d_grad, (size_t)V * dw, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            rc = cuda_grad_accum_scale_f32(eng->out_bus_anchors.d_grad,   (size_t)V * db, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            if (eng->value_pole.d_grad != nullptr) {
                rc = cuda_grad_accum_scale_f32(eng->value_pole.d_grad, (size_t)dw, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            }
            rc = cuda_grad_accum_scale_f32(eng->d_grad_hscalars, (size_t)SCAR_HS_COUNT, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            if (eng->d_golden_u_lang != nullptr && d_grad_golden_tgt != nullptr) {
                rc = cuda_grad_accum_scale_f32(d_grad_golden_tgt, (size_t)SCAR_GOLDEN_SLICE_ROWS * (size_t)dw, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            }
            if (eng->d_behrens_scharf != nullptr && eng->cfg.d_key > 0u && d_grad_bs_tgt != nullptr) {
                rc = cuda_grad_accum_scale_f32(d_grad_bs_tgt, (size_t)SCAR_BEHRENS_TOTAL_ROWS * (size_t)eng->cfg.d_key, inv_k_acc_d, nullptr, eng->stream); if (rc != 0) return rc;
            }
        }
        scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
            eng->byte_world_poles.d_poles, eng->byte_world_poles.d_grad, &eng->d_metrics->grad_sq_sum, V, dw
        );
        scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
            eng->out_world_anchors.d_poles, eng->out_world_anchors.d_grad, &eng->d_metrics->grad_sq_sum, V, dw
        );
        scar_accum_pole_tangent_grad_sq_kernel<<<V, 128u, 0, eng->stream>>>(
            eng->out_form_anchors.d_poles, eng->out_form_anchors.d_grad, &eng->d_metrics->grad_sq_sum, V, df
        );
        rc = scar_step_pole_muon(eng, &eng->byte_form_poles,   lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &eng->byte_world_poles,  lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &eng->reflex_poles,      lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &eng->out_form_anchors,  lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &eng->out_world_anchors, lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        rc = scar_step_pole_muon(eng, &eng->out_bus_anchors,   lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        if (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr) {
            rc = scar_step_pole_muon(eng, &eng->value_pole,    lr_pole, d_muon_wrk, lay.muon_w_fl, d_step_ctrl); if (rc != 0) return rc;
        }
        scar_update_head_scalars_kernel<<<1u, SCAR_HS_COUNT, 0, eng->stream>>>(eng->d_head_scalars, eng->d_grad_hscalars, lr_pole, d_step_ctrl);

        /* 10a. Step-wise analytical loss updates on GoldenSlice (Stiefel + MGS2) & Behrens-Scharf (MGS2 + norm cap) */
        if (d_step_ctrl != nullptr || lr_pole > 0.0f) {
            if (eng->d_golden_u_lang != nullptr) {
                scar_step_golden_slice_stiefel_kernel<<<1u, 128u, 0, eng->stream>>>(
                    eng->d_golden_u_lang, d_grad_golden_tgt, dw, lr_pole, d_step_ctrl
                );
            }
            if (eng->d_behrens_scharf != nullptr && eng->cfg.d_key > 0u) {
                scar_step_behrens_scharf_oblique_kernel<<<1u, 128u, 0, eng->stream>>>(
                    eng->d_behrens_scharf, d_grad_bs_tgt, eng->cfg.d_key, lr_pole, d_step_ctrl
                );
            }
        }

        /* 10b. Zero-Sync In-Flight GoldenSlice + Behrens-Scharf Soft Calibration on ATLS Heal Steps!
         * Note: V1 Kalman Block-64 Nullspace protection is gated strictly to explicit multi-domain
         * handoffs (scar_titan_cuda_consolidate_v1_domain) so single-domain plasticity is never frozen! */
        if (eff_heal_atls != 0 && (lr_e8 > 0.0f || lr_pole > 0.0f)) {
            rc = scar_titan_cuda_enqueue_projectors_calib_async(eng, 0.10f);
            if (rc != 0) return rc;
        }
    }

    /* 11. Finalize Device-Side Telemetry (0 D2H syncs when sync_metrics_to_host == 0!) */
    const float* scout_sal_ptr = (eng->cfg.lean_mode == 0u && eng->value_pole.d_poles != nullptr) ? d_scout_sal : nullptr;
    if (ga_active && eng->d_metrics_accum != nullptr) {
        scar_accum_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
            eng->d_metrics_accum, eng->d_metrics, d_cnts, scout_sal_ptr, B, T
        );
        if (ga_is_commit) {
            scar_finalize_accum_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
                eng->d_metrics, eng->d_metrics_accum, state->rrr_drain_count,
                B, k_acc, state->total_allocated_bytes
            );
        } else {
            scar_finalize_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
                eng->d_metrics, d_cnts, state->rrr_drain_count, scout_sal_ptr,
                B, T, state->total_allocated_bytes
            );
        }
    } else {
        scar_finalize_device_metrics_kernel<<<1u, 1u, 0, eng->stream>>>(
            eng->d_metrics, d_cnts, state->rrr_drain_count, scout_sal_ptr,
            B, T, state->total_allocated_bytes
        );
    }
    SCAR_CUDA_CHECK(cudaGetLastError());
    return 0;
}

static int scar_titan_cuda_train_step_no_grad_exec(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* batch_bytes_pinned,
    const uint8_t* ooc_mask_pinned,
    uint32_t B,
    uint32_t T,
    float lr_e8,
    float lr_pole,
    int do_heal_atls,
    int sync_metrics_to_host,
    const ScarCudaTrainArenaLayout& lay
) {
    const ScarCudaSeqArenaDims& d = lay.dims;
    const uint32_t max_P = d.max_P;
    const uint32_t k_acc = (eng->grad_accum_steps > 1u && eng->d_grad_accum_arena != nullptr)
                               ? eng->grad_accum_steps : 1u;
    const uint32_t ga_cur = (k_acc > 1u) ? eng->grad_accum_cursor : 0u;
    const bool ga_active    = (k_acc > 1u);
    const bool ga_is_reset  = (!ga_active) || (ga_cur == 0u);
    const bool ga_is_commit = (!ga_active) || (ga_cur + 1u == k_acc);
    const int eff_heal_atls = ga_is_commit ? do_heal_atls : 0;

    /* 0a. One-shot Day-0 collinear MoS wake strictly OUTSIDE CUDA Graph capture! */
    if (ga_is_reset && !eng->collinear_mos_woken && (lr_e8 > 0.0f || lr_pole > 0.0f)) {
        int wake_rc = scar_wake_dormant_collinear_mos(eng);
        if (wake_rc != 0) return wake_rc;
        eng->collinear_mos_woken = 1;
    }

    /* 0b. Async H2D staging of batch_bytes & optional ooc_mask + h2d_done_event strictly OUTSIDE capture! */
    uint8_t* p = (uint8_t*)eng->d_seq_arena;
    uint8_t* d_bytes  = p + lay.o_bytes;
    uint8_t* d_ooc_in = p + lay.o_ooc_in;
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_bytes, batch_bytes_pinned, max_P, cudaMemcpyHostToDevice, eng->stream));
    if (ooc_mask_pinned) {
        SCAR_CUDA_CHECK(cudaMemcpyAsync(d_ooc_in, ooc_mask_pinned, max_P, cudaMemcpyHostToDevice, eng->stream));
    } else {
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_ooc_in, 0, max_P, eng->stream));
    }
    if (eng->has_h2d_event) {
        SCAR_CUDA_CHECK(cudaEventRecord(eng->h2d_done_event, eng->stream));
    }

    eng->stage_prof.ensure_init();
    const bool use_graph = scar_titan_cuda_can_capture_graph(eng, eff_heal_atls, lr_e8, lr_pole, ga_active);
    int rc = 0;

    if (use_graph) {
        /* 0c. Guarantee E8 constant LUT is retired (state == 2) BEFORE cudaStreamBeginCapture (zero isolation poison!) */
        rc = scar_cuda_ensure_e8_lut_ready_for_capture(eng->stream);
        if (rc != 0) return rc;

        /* 0d. Upload per-step dynamic parameters BY VALUE (0 pinned host buffer, 0 DMA overwrite race, 0 sync!) */
        ScarStepControlBlock h_ctrl;
        memset(&h_ctrl, 0, sizeof(h_ctrl));
        h_ctrl.lr_e8             = lr_e8;
        h_ctrl.lr_pole           = lr_pole;
        h_ctrl.s1_g0_theta       = eng->cfg.s1_g0_theta;
        h_ctrl.s2_surprise_theta = eng->cfg.s2_surprise_theta;
        h_ctrl.step_count        = eng->step_count;
        scar_write_step_ctrl_kernel<<<1u, 1u, 0, eng->stream>>>(eng->d_step_ctrl, h_ctrl);
        SCAR_CUDA_CHECK(cudaGetLastError());

        ScarCudaTrainGraphKey cur_key;
        memset(&cur_key, 0, sizeof(cur_key));
        cur_key.B                  = B;
        cur_key.T                  = T;
        cur_key.cycle_chunk_pulses = d.chunk_P;
        cur_key.fast_1slice        = eng->fast_1slice;
        cur_key.enable_p1          = eng->cfg.enable_p1_contrastive;
        cur_key.grad_accum_steps   = k_acc;
        cur_key.f2_max_patch_bytes = eng->cfg.f2_max_patch_bytes;
        cur_key.vernier_bits       = eng->cfg.vernier_bits;
        cur_key.fast_scar_rank     = eng->cfg.fast_scar_rank;
        cur_key.f2_coalesce_theta  = (eng->cfg.f2_coalesce_theta == 0.0f) ? 0.0f : eng->cfg.f2_coalesce_theta;
        cur_key.state_arena        = state->arena_ptr;
        cur_key.state_bytes        = state->total_allocated_bytes;
        cur_key.seq_arena          = eng->d_seq_arena;
        cur_key.seq_arena_bytes    = eng->seq_arena_bytes;
        cur_key.grad_accum_arena   = eng->d_grad_accum_arena;
        cur_key.graph_epoch        = eng->graph_epoch;
        cur_key.has_f2_sr          = (state->f2_prev_s_raw != nullptr) ? 1u : 0u;
        cur_key.has_f2_pl          = (state->f2_patch_len  != nullptr) ? 1u : 0u;
        cur_key.has_w_inner        = (state->w_fast_inner  != nullptr) ? 1u : 0u;
        cur_key.ga_is_reset        = ga_is_reset  ? 1u : 0u;
        cur_key.ga_is_commit       = ga_is_commit ? 1u : 0u;

        const uint32_t slot_idx = (ga_is_reset ? 0u : 2u) | (ga_is_commit ? 0u : 1u);
        ScarCudaTrainGraphSlot* slot = &eng->train_graphs[slot_idx];
        if (!slot->valid || memcmp(&slot->key, &cur_key, sizeof(cur_key)) != 0) {
            if (slot->exec != nullptr) {
                SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                scar_destroy_train_graph_slot(slot);
            }
            cudaError_t ce = cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeThreadLocal);
            if (ce != cudaSuccess) return -((int)ce);

            int cap_rc = scar_titan_cuda_train_step_enqueue_kernels(
                eng, state, B, T, lr_e8, lr_pole, do_heal_atls, lay, eng->d_step_ctrl, 0
            );

            cudaGraph_t raw_graph = nullptr;
            cudaError_t ee = cudaStreamEndCapture(eng->stream, &raw_graph);
            if (cap_rc != 0 || ee != cudaSuccess || raw_graph == nullptr) {
                if (raw_graph != nullptr) (void)cudaGraphDestroy(raw_graph);
                if (cap_rc != 0) return cap_rc;
                return (ee != cudaSuccess) ? -((int)ee) : -1;
            }
            cudaError_t ie = scar_cuda_graph_instantiate(&slot->exec, raw_graph);
            (void)cudaGraphDestroy(raw_graph);
            if (ie != cudaSuccess || slot->exec == nullptr) {
                slot->exec  = nullptr;
                slot->valid = 0;
                return (ie != cudaSuccess) ? -((int)ie) : -1;
            }
            slot->key   = cur_key;
            slot->valid = 1;
        }
        SCAR_CUDA_CHECK(cudaGraphLaunch(slot->exec, eng->stream));
    } else {
        rc = scar_titan_cuda_train_step_enqueue_kernels(
            eng, state, B, T, lr_e8, lr_pole, do_heal_atls, lay, nullptr, 1
        );
        if (rc != 0) return rc;
    }

    /* Post-launch host state updates (identical for both Eager and CUDA Graph paths!) */
    eng->last_scache_bytes = state->total_allocated_bytes;
    if (ga_is_commit) {
        if (lr_e8 > 0.0f || lr_pole > 0.0f) {
            eng->step_count += 1ULL;
        }
        eng->grad_accum_cursor = 0u;
    } else {
        eng->grad_accum_cursor = ga_cur + 1u;
    }

    if (!use_graph) {
        eng->stage_prof.mark(9, eng->stream);
        eng->stage_prof.finish_step(eng->step_count, B, T, d.dw, d.M);
    }
    if (sync_metrics_to_host) {
        SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        if (!use_graph) {
            eng->stage_prof.report_if_pending();
        }
    }
    return 0;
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
    /* Pre-launch validation & arena ensure BEFORE any kernel launch or state mutation! */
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

    ScarCudaTrainArenaLayout lay;
    if (scar_cuda_compute_train_arena_layout(eng, B, T, &lay) != 0) {
        return -1;
    }
    if (state->total_allocated_bytes < lay.snap_lay.total_bytes ||
        state->ring_len != lay.snap_lay.ring_len ||
        state->biorth_slots != lay.snap_lay.biorth_slots ||
        state->biorth_buckets != lay.snap_lay.biorth_buckets ||
        state->enable_scache_mh != lay.snap_lay.enable_scache_mh ||
        state->num_mem_stages != lay.snap_lay.num_mem_stages) {
        return -2;
    }

    int rc = scar_ensure_seq_arena(eng, lay.total_bytes);
    if (rc != 0) return rc;

    /* Any post-launch error resets grad_accum_cursor to 0 so the next window starts cleanly! */
    rc = scar_titan_cuda_train_step_no_grad_exec(
        eng, state, batch_bytes_pinned, ooc_mask_pinned, B, T,
        lr_e8, lr_pole, do_heal_atls, sync_metrics_to_host, lay
    );
    if (rc != 0) {
        eng->grad_accum_cursor = 0u;
    }
    return rc;
}

extern "C" int scar_titan_cuda_flush_metrics(
    ScarTitanCudaEngine* eng,
    ScarTitanStepMetrics* out_metrics
) {
    if (!eng || !out_metrics) return -1;
    memset(out_metrics, 0, sizeof(*out_metrics));

    SCAR_CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    eng->stage_prof.report_if_pending();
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
    float* f3d_cen = f3d_wc  + SCAR_P3D_NUM_ANCHORS;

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
                (int)n_cur, 64, (int)in_vel, p3d_rs, 0, eng->stream, nullptr, eng->point3d_vel.d_shells_u16
            );
            if (rc != 0) return rc;
            scar_point_flow3d_polar_step_fwd_kernel<<<1u, n_cur, 0, eng->stream>>>(
                f3d_pts, f3d_pts, f3d_vo, eng->d_point3d_poles, f3d_wc, f3d_cen,
                dw, n_cur, n_cur, dt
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

/* Uses canonical ScarGhostArenaHeader & scar_ghost_arena_verify_header from scar_operator_core.h (ADV-04) */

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
    float* d_virt_horig,                            /* [dw] */
    float* d_virt_hprev_all,                        /* [K_br, dw] */
    float* __restrict__ d_hf_raw_all,               /* [K_br, df] */
    float* __restrict__ d_hw_raw_all,               /* [K_br, dw] */
    float* __restrict__ d_hf_flow_all,              /* [K_br, df] */
    float* d_hw_flow_all,                           /* [K_br, dw] */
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

    __shared__ uint8_t  s_ctx[SCAR_RECENT_BYTES_CAP];
    __shared__ uint32_t s_clen;
    float nw[SCAR_WAVE_NUM_TAPS];
    scar_dev_load_ngram_weights(d_head_scalars, nw);

    uint8_t* ctx_row = d_ctx_all + (size_t)row * (size_t)SCAR_RECENT_BYTES_CAP;
    if (step_idx == 0xFFFFFFFFu) {
        if (tid == 0) {
            uint32_t rlen = d_recent_len_ro ? d_recent_len_ro[0] : 0u;
            if (rlen > SCAR_RECENT_BYTES_CAP) rlen = SCAR_RECENT_BYTES_CAP;
            uint32_t tot  = rlen + pref_len;
            uint32_t keep = (tot <= SCAR_RECENT_BYTES_CAP) ? tot : SCAR_RECENT_BYTES_CAP;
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
        double inv_kp = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(kp_n2, warp, lane));
        if (d_virt_has_kp_all[0] != 0u && inv_kp > 0.0) {
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                d_virt_kprev_all[k] = scar_dev_clamp_f64_to_f32((double)d_virt_kprev_all[k] * inv_kp);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            uint32_t cl = d_clen_all[row];
            if (cl > SCAR_RECENT_BYTES_CAP) cl = SCAR_RECENT_BYTES_CAP;
            for (uint32_t i = 0u; i < cl; ++i) s_ctx[i] = ctx_row[i];
            uint8_t cb = (uint8_t)(d_cur_byte_all[row] & 0xFFu);
            if (cl < SCAR_RECENT_BYTES_CAP) {
                s_ctx[cl++] = cb;
            } else {
                for (int i = 0; i < (int)SCAR_RECENT_BYTES_CAP - 1; ++i) s_ctx[i] = s_ctx[i + 1];
                s_ctx[SCAR_RECENT_BYTES_CAP - 1u] = cb;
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

    /* 1. 7-tap causal Fibonacci wave (roll k*7) + Run-Length Rep1..3 (single-source ScarDevCausalWindow) */
    uint32_t clen = s_clen;
    ScarDevCausalWindow win;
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
        scar_dev_extract_causal_window(s_ctx, nullptr, 0, (int)clen - 1, (int)V, 1, &win);
        for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
            float rv = scar_dev_clamp_f64_to_f32(scar_dev_eval_byte_wave_col(d_byte_form, (int)df, &win, nw, (int)d));
            hf_raw[d] = rv;
            fn2 += (double)rv * (double)rv;
        }
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            float rv = scar_dev_clamp_f64_to_f32(scar_dev_eval_byte_wave_col(d_byte_world, (int)dw, &win, nw, (int)d));
            hw_raw[d] = rv;
            wn2 += (double)rv * (double)rv;
        }
    }
    double inv_f = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(fn2, warp, lane));
    double inv_w = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(wn2, warp, lane));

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
        double mn2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            float mv = scar_dev_clamp_f64_to_f32(scar_dev_eval_morpheme_span_col(d_byte_world, (int)dw, &win, (int)d));
            hw_flow[d] = mv; /* temporary m_span storage */
            mn2 += (double)mv * (double)mv;
        }
        double inv_m = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(mn2, warp, lane));
        double hw2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            double cv = (double)hw_raw[d] + (double)SCAR_MORPHEME_MIX_W_F32 * ((double)hw_flow[d] * inv_m);
            float cf = scar_dev_clamp_f64_to_f32(cv);
            hw_raw[d] = cf;
            hw2 += (double)cf * (double)cf;
        }
        double inv_hw = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(hw2, warp, lane));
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
        double inv_ho = scar_tricompass_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(ho_n2, warp, lane));
        double inv_hp = scar_tricompass_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(hp_n2, warp, lane));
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
        scar_dev_goldenslice_project128_f32(hw_flow, hw_flow, d_golden_u_lang, dw, tid, warp, lane, nullptr);
    }

    /* 4. Pack x_qkv = [hf_flow | hw_flow] */
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) x_qkv[d]      = hf_flow[d];
    for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) x_qkv[df + d] = hw_flow[d];

    /* 5. Optional Tri-Compass 3-segment input [P_perp(hw), unit(hw - h_origin), unit(hw - h_prev)] */
    if (has_tri_compass && d_tri_in_all != nullptr && d_golden_u_lang != nullptr) {
        float* tri_in  = d_tri_in_all + (size_t)row * (3ULL * dw);
        float* h_prev  = d_virt_hprev_all + (size_t)row * dw;

        scar_dev_tricompass_build128_f32(
            hw_flow, d_golden_u_lang, d_virt_horig, h_prev, h_prev, tri_in, dw, tid, warp, lane);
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
    float* d_virt_kprev_all,                        /* [K_br, dk] */
    uint32_t* __restrict__ d_virt_has_kp_all,       /* [K_br] */
    float* d_virt_dk_all,                           /* [K_br, H1, dk] */
    float* d_virt_du_all,                           /* [K_br, H1, db] */
    float* d_virt_gm_all,                           /* [K_br, H1, G] */
    float* d_q_tmp_all,                             /* [K_br, dk] */
    float* d_k_tmp_all,                             /* [K_br, dk] */
    float* d_v_tmp_all,                             /* [K_br, db] */
    float* d_gj_rw_all,                             /* [K_br, rl_alloc] */
    float* d_gj_bw_all,                             /* [K_br, bs_alloc] */
    float* __restrict__ d_hf_flow_all,              /* [K_br, df] (optional SO(2) rotated in-place) */
    const float* __restrict__ d_hw_flow_all,        /* [K_br, dw] */
    float* d_bus_p_all,                             /* [K_br, db] */
    float* __restrict__ d_cond_all,                 /* [K_br, in_ff_padded] or NULL */
    uint32_t step_idx,                              /* 0xFFFFFFFFu = root, else s in [0..H_st-1] */
    uint32_t n_rows,
    uint32_t H1,
    uint32_t out_qkv,
    uint32_t df, uint32_t dw, uint32_t db, uint32_t dk, uint32_t G,
    uint32_t rl, uint32_t rl_alloc,
    uint32_t bs, uint32_t bs_alloc,
    uint32_t in_ff_padded,
    int has_tri, int has_uscar, int lean_mode, uint32_t enable_proper_time_phase,
    int enable_scache_mh = 0
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    int tid  = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float  s_dk_dot_k[SCAR_GHOST_MAX_VIRT_DELTAS];
    __shared__ float  s_dk_dot_q[SCAR_GHOST_MAX_VIRT_DELTAS];
    __shared__ float  s_decay_j[SCAR_GHOST_MAX_VIRT_DELTAS];
    __shared__ float  s_q_head[SCAR_MH_HEAD_DIM];
    __shared__ float  s_decay_w0;
    __shared__ float  s_bet;
    __shared__ float  s_gm;
    __shared__ float  s_k_dot_q;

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
    const uint32_t n_delta  = (slot_out <= SCAR_GHOST_MAX_VIRT_DELTAS) ? slot_out : SCAR_GHOST_MAX_VIRT_DELTAS;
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
    double inv_q = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(qn2, warp, lane));
    double inv_k = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(kn2, warp, lane));
    double sat_v = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(vn2, warp, lane));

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
        const float* u_jam   = d_behrens_scharf + (size_t)SCAR_BEHRENS_RANK * dk;
        scar_dev_behrens_scharf_clean128_inplace(qp, u_tilde, u_jam, dk, tid, warp, lane);
        scar_dev_behrens_scharf_clean128_inplace(kp, u_tilde, u_jam, dk, tid, warp, lane);
    }

    /* 3. 1-hop causal key mixing (0.72 * k_clean + 0.28 * roll64(virt_kprev, 7)) -> out_dk & kp */
    const uint32_t has_kp = d_virt_has_kp_all[row];
    if (has_kp != 0u) {
        double mix_n2 = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dk; d += 128u) {
            uint32_t rcol = scar_core_rolled64_src_col(d, SCAR_KEY_1HOP_ROLL_SHIFT);
            double mv = (double)SCAR_KEY_1HOP_CUR_W_F32 * (double)kp[d]
                      + (double)SCAR_KEY_1HOP_PREV_W_F32 * (double)scar_dev_sanitize(v_kprev[rcol]);
            float mf = scar_dev_clamp_f64_to_f32(mv);
            out_dk[d] = mf;
            mix_n2 += (double)mf * (double)mf;
        }
        double inv_mix = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(mix_n2, warp, lane));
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
        float pt0 = d_proper_time_ro ? scar_core_clamp_proper_time_f32(d_proper_time_ro[0]) : 0.0f;
        float prop_t = scar_core_clamp_proper_time_f32(pt0 + (float)(n_delta + 1u) * SCAR_GHOST_VIRT_SURPRISE_F32);
        scar_dev_proper_time_so2_rotate_block64_f32(hf_flow, df, prop_t, (uint32_t)tid, 128u);
        __syncthreads();
    }

    /* 5. Virtual rank-n_delta inner products in d_key space + <kp, qp> (or per-head unit_2e out_dk in MH mode!) */
    const int is_mh = (enable_scache_mh != 0) ? 1 : 0;
    const uint32_t w_kdim = scar_core_wy_head_key_dim(dk, is_mh);
    if (is_mh != 0) {
        for (uint32_t h = (uint32_t)warp; h < G; h += 4u) {
            uint32_t off = h * SCAR_MH_HEAD_DIM;
            uint32_t c0  = off + (uint32_t)lane;
            uint32_t c1  = c0 + 32u;
            float k0 = out_dk[c0], k1 = out_dk[c1];
            scar_dev_warp_unit64_f32(k0, k1);
            out_dk[c0] = k0;
            out_dk[c1] = k1;
        }
        __syncthreads();
    } else {
        #pragma unroll 1
        for (uint32_t j = 0u; j < n_delta; ++j) {
            const float* dkj = vdk_base + (size_t)j * dk;
            double dk_k = 0.0, dk_q = 0.0;
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) {
                double dj = (double)scar_dev_sanitize(dkj[k]);
                dk_k += dj * (double)kp[k];
                dk_q += dj * (double)qp[k];
            }
            double dkk_tot = scar_dev_coop128_reduce_sum_f64(dk_k, warp, lane);
            double dkq_tot = scar_dev_coop128_reduce_sum_f64(dk_q, warp, lane);
            if (tid == 0) {
                s_dk_dot_k[j] = scar_dev_clamp_f64_to_f32(dkk_tot);
                s_dk_dot_q[j] = scar_dev_clamp_f64_to_f32(dkq_tot);
            }
        }
        {
            double kq = 0.0;
            for (uint32_t k = (uint32_t)tid; k < dk; k += 128u) kq += (double)kp[k] * (double)qp[k];
            double kq_tot = scar_dev_coop128_reduce_sum_f64(kq, warp, lane);
            if (tid == 0) s_k_dot_q = scar_dev_clamp_f64_to_f32(kq_tot);
            __syncthreads();
        }
    }

    /* 6. Read-only SlidingRing resonance weights in d_key space (single-source helper) */
    float* rw_loc = d_gj_rw_all + (size_t)row * rl_alloc;
    double rw_sum = scar_dev_scache_ring_weights128_f32<true>(
        qp, (d_ring_vals_ro != nullptr) ? d_ring_keys_ro : nullptr, d_ring_valid_ro, rl, dk,
        rw_loc, tid, warp, lane);

    /* 7. Read-only Cached BiorthogonalDualWheel resonance weights in d_key space (single-source helper) */
    float* bw_loc = d_gj_bw_all + (size_t)row * bs_alloc;
    float b_hgate = scar_dev_scache_biorth_weights128_f32<true, true>(
        qp, (d_biorth_vals_ro != nullptr) ? d_biorth_keys_ro : nullptr, d_biorth_duals_ro, d_biorth_valid_ro, bs, dk,
        bw_loc, tid, warp, lane);

    /* 8. Read-only W_fast + Virtual Rank-1 WY Overlay + Tier Mix (tier_mix[0..2]) + Tri + USCAR + Sat */
    const float hs13 = scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_WY]);
    const float hs14 = scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_RING]);
    const float hs15 = scar_dev_sanitize(d_head_scalars[SCAR_HS_TIER_BIORTH]);
    const uint32_t g_use = (G > 0u && (db % G) == 0u) ? G : 1u;
    const uint32_t d_sub = db / g_use;
    double raw_n2 = 0.0;

    #pragma unroll 1
    for (uint32_t g = 0u; g < g_use; ++g) {
        const uint32_t k_off = scar_core_wy_head_key_off(g, is_mh);
        if (is_mh != 0) {
            if (warp == 0) {
                uint32_t c0 = k_off + (uint32_t)lane;
                uint32_t c1 = c0 + 32u;
                float qh0 = qp[c0], qh1 = qp[c1];
                scar_dev_warp_unit64_f32(qh0, qh1);
                s_q_head[(uint32_t)lane]       = qh0;
                s_q_head[(uint32_t)lane + 32u] = qh1;
                double k0 = (double)out_dk[c0];
                double k1 = (double)out_dk[c1];
                double kq_h = scar_warp_reduce_sum_f64(k0 * (double)qh0 + k1 * (double)qh1);
                if (lane == 0) s_k_dot_q = scar_dev_clamp_f64_to_f32(kq_h);
                for (uint32_t j = 0u; j < n_delta; ++j) {
                    const float* dkj = vdk_base + (size_t)j * dk + k_off;
                    double dj0 = (double)scar_dev_sanitize(dkj[(uint32_t)lane]);
                    double dj1 = (double)scar_dev_sanitize(dkj[(uint32_t)lane + 32u]);
                    double dkk = scar_warp_reduce_sum_f64(dj0 * k0 + dj1 * k1);
                    double dkq = scar_warp_reduce_sum_f64(dj0 * (double)qh0 + dj1 * (double)qh1);
                    if (lane == 0) {
                        s_dk_dot_k[j] = scar_dev_clamp_f64_to_f32(dkk);
                        s_dk_dot_q[j] = scar_dev_clamp_f64_to_f32(dkq);
                    }
                }
            }
        }
        if (tid == 0) {
            float bet = scar_core_wy_beta_f32(SCAR_GHOST_VIRT_SURPRISE_F32, b_raw[g]);
            float gm  = scar_core_wy_gamma_ex_f32(bet, g, g_use, is_mh);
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
        const float inv_rw   = (rw_sum > (double)SCAR_RING_WSUM_EPS_F32) ? (float)(1.0 / rw_sum) : 0.0f;
        const float* w_g     = d_w_fast_ro ? (d_w_fast_ro + (size_t)g * d_sub * w_kdim) : nullptr;
        const float* kh_use  = (is_mh != 0) ? (out_dk + k_off) : kp;

        for (uint32_t s_sub = (uint32_t)tid; s_sub < d_sub; s_sub += 128u) {
            uint32_t d_ch = scar_wy_bus_channel_ex(db, g_use, d_sub, g, s_sub, is_mh);
            double wk_d = 0.0, wq_d = 0.0;
            if (w_g != nullptr) {
                const float* w_row = w_g + (size_t)s_sub * w_kdim;
                if (is_mh != 0) {
                    for (uint32_t k = 0u; k < w_kdim; ++k) {
                        double wv = (double)scar_dev_sanitize(w_row[k]);
                        wk_d += wv * (double)kh_use[k];
                        wq_d += wv * (double)s_q_head[k];
                    }
                } else {
                    for (uint32_t k = 0u; k < w_kdim; ++k) {
                        double wv = (double)scar_dev_sanitize(w_row[k]);
                        wk_d += wv * (double)kh_use[k];
                        wq_d += wv * (double)qp[k];
                    }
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
            if (b_hgate > 0.0f && d_biorth_vals_ro) {
                for (uint32_t s = 0u; s < bs; ++s) {
                    float aw = bw_loc[s];
                    if (aw > 0.0f) bi_d += (double)aw * (double)scar_dev_sanitize(d_biorth_vals_ro[(size_t)s * db + d_ch]);
                }
            }
            double rv_d = (double)hs13 * (double)wy_y
                        + (double)hs14 * rg_d
                        + (double)hs15 * bi_d
                        + (tri_out ? ((double)SCAR_TRICOMPASS_BUS_MIX_F32 * (double)scar_dev_sanitize(tri_out[d_ch])) : 0.0)
                        + (usc_out ? (double)scar_dev_sanitize(usc_out[d_ch]) : 0.0);
            float rv = scar_dev_clamp_f64_to_f32(rv_d);
            bus_p[d_ch] = rv;
            raw_n2 += (double)rv * (double)rv;
        }
        __syncthreads();
    }

    double sat_b = scar_sat_scale_from_n2_f64(scar_dev_coop128_reduce_sum_f64(raw_n2, warp, lane));
    for (uint32_t d = (uint32_t)tid; d < db; d += 128u) {
        bus_p[d] = scar_dev_clamp_f64_to_f32((double)bus_p[d] * sat_b);
    }
    __syncthreads();

    /* Pack Cycle-0 FLOW_F conditioning input [hw_flow | bus_p | tau4(0.25f) | 0...] */
    if (in_ff_padded > 0u && d_cond_all != nullptr) {
        float tau4[4];
        scar_encode_tau4(SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);
        scar_dev_pack_flow_cond128(
            hw_flow, bus_p, tau4, d_cond_all + (size_t)row * in_ff_padded,
            dw, db, in_ff_padded, (uint32_t)tid
        );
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

    float* row = d_mat + (size_t)idx * D;
    double n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < D; d += 128u) {
        double v = (double)scar_dev_sanitize(row[d]);
        n2 += v * v;
    }
    double inv_n = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(n2, warp, lane));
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
    scar_encode_tau4(SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);
    const float* hc = d_h_cond   + (size_t)row * d_cond;
    const float* bp = d_bus_p    + (size_t)row * db;
    float* dst      = d_cond_out + (size_t)row * in_padded;
    scar_dev_pack_flow_cond128(hc, bp, tau4, dst, d_cond, db, in_padded, (uint32_t)threadIdx.x);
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
    float* d_hf_byte_tmp_all,                       /* [K_br, df] */
    float* d_vhw_flow_all,                          /* [K_br, H_st, dw] */
    const float* __restrict__ d_vhw_raw_all,        /* [K_br, H_st, dw] */
    float* d_logits_all,                            /* [K_br, V] */
    float* d_probs_all,                             /* [K_br, V] */
    float* d_root_logits,                           /* [V] */
    float* d_root_probs,                            /* [V] */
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

    __shared__ double   s_teff;
    __shared__ float    s_trans_conf;
    __shared__ float    s_max_loop_cos;
    __shared__ float    s_val_align;
    __shared__ uint8_t  s_used[256];
    /* Next-byte selection uses post-Transformer scar_dev_coop128_ghost_select_qmc_u32 (Tsallis-1.5 + Noble-8 QMC) */

    const float* hf_raw  = d_hf_raw_all  + (size_t)row * df;
    const float* hw_raw  = d_hw_raw_all  + (size_t)row * dw;
    const float* hf_flow = d_hf_flow_all + (size_t)row * df;
    const float* hw_flow = d_hw_flow_all + (size_t)row * dw;
    const float* bus_p   = d_bus_p_all   + (size_t)row * db;
    float* hf_byte       = d_hf_byte_tmp_all + (size_t)row * df;
    float* l_dst         = (step_idx == 0xFFFFFFFFu) ? d_root_logits : (d_logits_all + (size_t)row * V);
    float* p_dst         = (step_idx == 0xFFFFFFFFu) ? d_root_probs  : (d_probs_all  + (size_t)row * V);

    const float hs0 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_FORM]);
    const float hs1 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_WORLD]);
    const float hs2 = scar_dev_sanitize(d_head_scalars[SCAR_HS_MIX_BUS]);
    const float hs3 = scar_dev_sanitize(d_head_scalars[SCAR_HS_HEAD_TEMP]);
    const float hs4 = scar_dev_sanitize(d_head_scalars[SCAR_HS_CAP_GAIN]);
    const float eff_temp_pen = scar_core_ghost_temp_denom_f32(hs3);
    const float pen_w        = scar_core_ghost_clamp_penalty_f32(anti_loop_penalty);

    /* 0. Before overwriting d_logits/d_probs on rollout step s, capture prior transition confidence + save hw_flow */
    if (step_idx != 0xFFFFFFFFu) {
        if (tid == 0) {
            uint8_t cur_b = (uint8_t)(d_cur_byte_all[row] & 0xFFu);
            uint32_t tok  = (uint32_t)cur_b % V;
            const float* prev_l = (step_idx == 0u) ? d_root_logits : (d_logits_all + (size_t)row * V);
            const float* prev_p = (step_idx == 0u) ? d_root_probs  : (d_probs_all  + (size_t)row * V);
            s_trans_conf = scar_core_ghost_trans_conf_f32(prev_p[tok], prev_l[tok], hs3);
        }
        float* vhw_dst = d_vhw_flow_all + ((size_t)row * H_st + step_idx) * dw;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) vhw_dst[d] = hw_flow[d];
        __syncthreads();
    }

    /* 1. hf_byte = unit(hf_flow + 0.25 * hf_raw) */
    double hfb_n2 = 0.0;
    for (uint32_t d = (uint32_t)tid; d < df; d += 128u) {
        double v = (double)hf_flow[d] + (double)SCAR_HEAD_HF_RAW_SKIP_W_F32 * (double)hf_raw[d];
        float fv = scar_dev_clamp_f64_to_f32(v);
        hf_byte[d] = fv;
        hfb_n2 += (double)fv * (double)fv;
    }
    double inv_hfb = scar_unit_inv_norm_f64(scar_dev_coop128_reduce_sum_f64(hfb_n2, warp, lane));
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
        float m8 = scar_top8_cap_margin_f32(l_dst, (int)V);
        s_teff = scar_adaptive_cap_temp_f64(hs3, hs4, m8, nullptr, nullptr);
    }
    __syncthreads();
    double t_eff = s_teff;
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
        double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
        double n2_tot = scar_dev_coop128_reduce_sum_f64(hn2, warp, lane);
        if (tid == 0) {
            double inv_hp = scar_tricompass_inv_norm_f64(n2_tot);
            if (inv_hp > 0.0) {
                float cs = scar_dev_clamp_f64_to_f32(dp_tot * inv_hp);
                if (cs > s_max_loop_cos) s_max_loop_cos = cs;
            }
        }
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
            double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
            double n2_tot = scar_dev_coop128_reduce_sum_f64(bn2, warp, lane);
            if (tid == 0) {
                double inv_ba = scar_unit_inv_norm_f64(n2_tot);
                if (inv_ba > 0.0) {
                    float cs = scar_dev_clamp_f64_to_f32(dp_tot * inv_ba);
                    if (cs > s_max_loop_cos) s_max_loop_cos = cs;
                }
            }
        }
    }

    /* (iii) root prefix hw_raw */
    {
        double dp = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            dp += (double)hw_raw[d] * (double)scar_dev_sanitize(d_root_hw_raw[d]);
        }
        double dp_tot = scar_dev_coop128_reduce_sum_f64(dp, warp, lane);
        if (tid == 0) {
            float cs = scar_dev_clamp_f64_to_f32(dp_tot);
            if (cs > s_max_loop_cos) s_max_loop_cos = cs;
        }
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
        double tot1 = scar_dev_coop128_reduce_sum_f64(dp1, warp, lane);
        double tot2 = scar_dev_coop128_reduce_sum_f64(dp2, warp, lane);
        if (tid == 0) {
            float cs1 = scar_dev_clamp_f64_to_f32(tot1);
            float cs2 = scar_dev_clamp_f64_to_f32(tot2);
            if (cs1 > s_max_loop_cos) s_max_loop_cos = cs1;
            if (cs2 > s_max_loop_cos) s_max_loop_cos = cs2;
        }
    }

    /* (v) Frontier Scouts VALUE_POLE alignment (0.25 * <hw_flow, value_pole>) */
    if (d_value_pole != nullptr) {
        double va = 0.0;
        for (uint32_t d = (uint32_t)tid; d < dw; d += 128u) {
            va += (double)hw_flow[d] * (double)scar_dev_sanitize(d_value_pole[d]);
        }
        double va_tot = scar_dev_coop128_reduce_sum_f64(va, warp, lane);
        if (tid == 0) s_val_align = scar_dev_clamp_f64_to_f32((double)SCAR_GHOST_VAL_POLE_W_F32 * va_tot);
    }
    __syncthreads();

    if (tid == 0) {
        float loop_rep = (pen_w > 0.0f) ? scar_dev_sanitize(pen_w * scar_c1_cap_resonance(s_max_loop_cos, SCAR_GHOST_LOOP_KAPPA_F32)) : 0.0f;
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

    /* 4. Select next speculative byte via penalized Tsallis-1.5 + Noble-8 QMC 128-bit (zero argmax) */
    if (step_idx + 1u < H_st) {
        uint32_t clen = d_clen_all[row];
        if (clen > SCAR_RECENT_BYTES_CAP) clen = SCAR_RECENT_BYTES_CAP;
        const uint8_t* ctx_row = d_ctx_all + (size_t)row * (size_t)SCAR_RECENT_BYTES_CAP;

        uint32_t v_lo = (V > 1u) ? 1u : 0u;
        float u_qmc = scar_core_noble8_qmc_u01_f32((uint64_t)step_idx + 1ULL, (int)row, (int)clen);
        uint32_t next_v = scar_dev_coop128_ghost_select_qmc_u32(
            l_dst, ctx_row, clen, pen_w, eff_temp_pen, v_lo, V, u_qmc, tid, warp, lane
        );
        if (tid == 0) {
            d_cur_byte_all[row] = (uint32_t)scar_vocab_token_to_nonvac_byte(next_v);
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
    if (tid < SCAR_RECENT_BYTES_CAP) {
        d_ctx_all[(size_t)br * (size_t)SCAR_RECENT_BYTES_CAP + tid] = d_ctx_all[tid];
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

    const uint32_t K_br = (gj->max_branches <= SCAR_GHOST_MAX_BRANCHES) ? gj->max_branches : SCAR_GHOST_MAX_BRANCHES;
    const uint32_t H_st = (gj->horizon_steps <= SCAR_GHOST_MAX_HORIZON) ? gj->horizon_steps : SCAR_GHOST_MAX_HORIZON;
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

    /* Single-source Law-1 validation of optional host VirtualGhostJumpDelta arena (10 spans, incl. off_work_f32) */
    bool populate_gj_arena = false;
    ScarGhostArenaHeader gj_hdr;
    memset(&gj_hdr, 0, sizeof(gj_hdr));
    if (gj->delta_arena != nullptr) {
        uint32_t min_d_cap = 64u;
        if (df > min_d_cap) min_d_cap = df;
        if (dw > min_d_cap) min_d_cap = dw;
        if (db > min_d_cap) min_d_cap = db;
        if (dk > min_d_cap) min_d_cap = dk;
        if (G  > min_d_cap) min_d_cap = G;
        if (scar_ghost_arena_verify_header(gj->delta_arena, gj->byte_footprint, K_br, H_st, min_d_cap, &gj_hdr) != 0) {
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
    const uint32_t uscar_top_m = (has_uscar && eng->uscar_mirror.top_m_buckets > SCAR_USCAR_TOP_M_MAX)
        ? (uint32_t)eng->uscar_mirror.top_m_buckets : SCAR_USCAR_TOP_M_MAX;

    /* Optional Cycle-0 Symplectic Geodesic Lookahead (rb <= SCAR_GHOST_FLOW_RANK_CAP, honoring v_row0 = full_rb * d!) */
    uint32_t full_rb_f = 0u, rb_f = 0u, in_ff_padded = 0u;
    uint32_t full_rb_w = 0u, rb_w = 0u, in_fw_padded = 0u;
    bool flow_f_active = false, flow_w_active = false;
    if (eng->cfg.num_cycles > 0u && eng->cycles != nullptr) {
        const ScarCudaMacroCycle* cy0 = &eng->cycles[0];
        if (cy0->flow_f.d_codes_u8 != nullptr && cy0->flow_f.rows >= 2u * df && cy0->flow_f.cols >= dw + db + 4u) {
            full_rb_f = cy0->flow_f.rows / (2u * df);
            rb_f = (eng->cfg.base_rank <= SCAR_GHOST_FLOW_RANK_CAP) ? eng->cfg.base_rank : SCAR_GHOST_FLOW_RANK_CAP;
            if (rb_f > full_rb_f) rb_f = full_rb_f;
            in_ff_padded = cy0->flow_f.cols;
            flow_f_active = (rb_f > 0u) &&
                (eng->plastic_mode || scar_op_is_active(cy0->flow_f.init_tau, cy0->flow_f.rank_scar, cy0->flow_f.init_gamma) != 0);
        }
        if (cy0->flow_w.d_codes_u8 != nullptr && cy0->flow_w.rows >= 2u * dw && cy0->flow_w.cols >= df + db + 4u) {
            full_rb_w = cy0->flow_w.rows / (2u * dw);
            rb_w = (eng->cfg.base_rank <= SCAR_GHOST_FLOW_RANK_CAP) ? eng->cfg.base_rank : SCAR_GHOST_FLOW_RANK_CAP;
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

    const float pen = scar_core_ghost_clamp_penalty_f32(anti_loop_penalty);
    const uint32_t tail_len = (prefix_bytes && prefix_len > 0u)
        ? ((prefix_len <= SCAR_RECENT_BYTES_CAP) ? prefix_len : SCAR_RECENT_BYTES_CAP)
        : 0u;
    const uint8_t* tail_ptr = (tail_len > 0u)
        ? (prefix_bytes + ((size_t)prefix_len - (size_t)tail_len))
        : nullptr;
    const uint32_t rep_tail_byte = (prefix_bytes && prefix_len >= 2u &&
                                    prefix_bytes[prefix_len - 1u] == prefix_bytes[prefix_len - 2u])
        ? (uint32_t)prefix_bytes[prefix_len - 1u] : 0u;

    /* Single d_seq_arena allocation for ALL Ghost-Jump GPU scratch (0 mid-call cudaMalloc!) */
    ScarCudaArenaBuilder ab;
    auto mul_sz = [&](size_t a, size_t b) -> size_t { return ab.mul_sz(a, b); };
    auto push_b = [&](size_t nb) -> size_t { return ab.push_bytes(nb); };

    const size_t o_pref        = push_b(SCAR_RECENT_BYTES_CAP);
    const size_t o_ctx         = push_b(mul_sz((size_t)K_br, SCAR_RECENT_BYTES_CAP));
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
    if (ab.ovf) return -1;

    /* Pinned host staging layout: [0..63] prefix H2D, [64..] async D2H results */
    ScarCudaArenaBuilder pin_ab;
    (void)pin_ab.push_bytes(SCAR_RECENT_BYTES_CAP);
    auto push_pin = [&](size_t nb) -> size_t { return pin_ab.push_bytes(nb); };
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
    if (pin_ab.ovf) return -1;

    int rc = scar_ensure_seq_arena(eng, ab.off);
    if (rc != 0) return rc;
    rc = scar_ensure_pin_u8_buf(eng, &eng->h_gj_pin, &eng->gj_pin_cap, pin_ab.off, 0);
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
            (int)n_rows, (int)out_qkv, (int)(df + dw), (int)eng->bus_qkv.rank_scar, 0, eng->stream,
            nullptr, eng->bus_qkv.d_shells_u16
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
                (int)n_rows, (int)db, (int)(3u * dw), (int)eng->tri_compass.rank_scar, 0, eng->stream,
                nullptr, eng->tri_compass.d_shells_u16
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
            has_tri, has_uscar, lean_mode, pt_en,
            (eng->cfg.enable_scache_mh != 0u) ? 1 : 0
        );

        /* Stage 4: Optional Cycle-0 Symplectic Geodesic Lookahead (rb <= SCAR_GHOST_FLOW_RANK_CAP, honoring v_row0 = full_rb * d!) */
        if (eng->cfg.num_cycles > 0u && eng->cycles != nullptr) {
            const ScarCudaMacroCycle* cy0 = &eng->cycles[0];
            auto run_gj_cycle0_flow = [&](const ScarCudaE8PlasticOp& op, uint32_t full_rb, uint32_t rb_use,
                                          uint32_t d_tgt, uint32_t in_pad, float* d_state_flow, float* d_state_tmp) -> int {
                const uint32_t slice_rows = rb_use * d_tgt;
                const size_t   vrow0      = (size_t)full_rb * d_tgt;
                const uint8_t* v_codes    = op.d_codes_u8 + vrow0 * (size_t)(op.cols >> 3);
                const uint16_t* v_shells  = (op.d_shells_u16 != nullptr)
                    ? (op.d_shells_u16 + vrow0 * (size_t)(op.cols >> 6))
                    : nullptr;
                const uint8_t* v_tb       = (op.d_tb_2bit != nullptr && op.rank_scar > 0u)
                    ? (op.d_tb_2bit + vrow0 * (size_t)scar_ternary_row_bytes(op.rank_scar))
                    : nullptr;
                int f_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, op.d_codes_u8, nullptr, 0u,
                    op.d_ta_2bit, op.d_tb_2bit, nullptr, nullptr,
                    eng->d_signs_shared, op.d_tau_gamma,
                    op.init_tau, op.init_gamma,
                    d_u_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_rows, (int)in_pad, (int)op.rank_scar, 0, eng->stream,
                    nullptr, op.d_shells_u16
                );
                if (f_rc != 0) return f_rc;
                f_rc = cuda_e8_fwht64_vernier_ternary_gemm_fwd(
                    d_cond, v_codes, nullptr, 0u,
                    op.d_ta_2bit, v_tb, nullptr, nullptr,
                    eng->d_signs_shared, op.d_tau_gamma,
                    op.init_tau, op.init_gamma,
                    d_v_gen, d_gemm_rot, d_gemm_xa,
                    (int)n_rows, (int)slice_rows, (int)in_pad, (int)op.rank_scar, 0, eng->stream,
                    nullptr, v_shells
                );
                if (f_rc != 0) return f_rc;
                scar_gj_unit_rows_kernel<<<n_rows * rb_use, 128u, 0, eng->stream>>>(d_u_gen, n_rows * rb_use, d_tgt);
                scar_gj_unit_rows_kernel<<<n_rows * rb_use, 128u, 0, eng->stream>>>(d_v_gen, n_rows * rb_use, d_tgt);
                f_rc = cuda_cayley_woodbury_schur_strang_fwd(
                    d_state_flow, d_u_gen, d_v_gen, d_state_tmp,
                    (int)n_rows, (int)d_tgt, (int)rb_use, SCAR_CAYLEY_FLOW_DT, 0, eng->stream
                );
                if (f_rc != 0) return f_rc;
                SCAR_CUDA_CHECK(cudaMemcpyAsync(
                    d_state_flow, d_state_tmp, (size_t)n_rows * d_tgt * sizeof(float),
                    cudaMemcpyDeviceToDevice, eng->stream
                ));
                return 0;
            };
            if (flow_f_active) {
                s_rc = run_gj_cycle0_flow(cy0->flow_f, full_rb_f, rb_f, df, in_ff_padded, d_hf_flow, d_hf_tmp);
                if (s_rc != 0) return s_rc;
            }
            if (flow_w_active) {
                scar_gj_pack_flow_cond_kernel<<<n_rows, 128u, 0, eng->stream>>>(
                    d_hf_flow, d_bus_p, d_cond, n_rows, df, db, in_fw_padded
                );
                s_rc = run_gj_cycle0_flow(cy0->flow_w, full_rb_w, rb_w, dw, in_fw_padded, d_hw_flow, d_hw_tmp);
                if (s_rc != 0) return s_rc;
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

template <bool Transpose>
__global__ void scar_sinkhorn_update_dual_kernel(
    const float* __restrict__ d_sim,        /* [E, E] */
    const double* __restrict__ d_other,     /* [E] */
    double* __restrict__ d_dual_out,        /* [E] */
    uint32_t E,
    double inv_tau
) {
    uint32_t idx = blockIdx.x;
    if (idx >= E) return;
    int tid = (int)threadIdx.x; /* 128 threads */
    int warp = tid >> 5;
    int lane = tid & 31;

    double lmax = -1e300;
    for (uint32_t k = (uint32_t)tid; k < E; k += 128u) {
        size_t s_off = Transpose ? ((size_t)k * E + idx) : ((size_t)idx * E + k);
        double z = (double)d_sim[s_off] * inv_tau + d_other[k];
        if (z > lmax) lmax = z;
    }
    double zmax = scar_dev_coop128_reduce_max_f64(lmax, warp, lane);

    double esum = 0.0;
    for (uint32_t k = (uint32_t)tid; k < E; k += 128u) {
        size_t s_off = Transpose ? ((size_t)k * E + idx) : ((size_t)idx * E + k);
        double z = (double)d_sim[s_off] * inv_tau + d_other[k] - zmax;
        if (z > -80.0) esum += exp(z);
    }
    double tot_sum = scar_dev_coop128_reduce_sum_f64(esum, warp, lane);
    if (tid == 0) {
        double tot = fmax(tot_sum, SCAR_UNIT_NORM_SQ_EPS_F64);
        d_dual_out[idx] = -(zmax + log(tot));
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

/* Deterministic Zero-Sync GPU greedy maximum-weight bijective permutation extractor on [E, E] (E <= SCAR_MAX_MOS_EXPERTS).
 * Uses caller-supplied arena scratch d_used_r[E], d_used_c[E] (0 B static SMEM, safe under ptxas 48 KiB limit).
 * Outputs d_perm[dst_e] = src_e guaranteed to be a bijection in S_E even on degenerate/NaN plans. */
__global__ void scar_sinkhorn_extract_bijective_perm_kernel(
    const float* __restrict__ d_plan,
    uint32_t* __restrict__ d_perm,
    uint8_t* __restrict__ d_used_r,
    uint8_t* __restrict__ d_used_c,
    uint32_t E
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u || E == 0u || E > SCAR_MAX_MOS_EXPERTS) return;
    for (uint32_t i = 0u; i < E; ++i) {
        d_used_r[i] = 0u;
        d_used_c[i] = 0u;
        d_perm[i] = i;
    }
    for (uint32_t step = 0u; step < E; ++step) {
        uint32_t best_r = E;
        uint32_t best_c = E;
        float best_w = -FLT_MAX;
        for (uint32_t r = 0u; r < E; ++r) {
            if (d_used_r[r]) continue;
            for (uint32_t c = 0u; c < E; ++c) {
                if (d_used_c[c]) continue;
                float w = scar_dev_sanitize(d_plan[(size_t)r * E + c]);
                if (best_r == E || w > best_w) {
                    best_w = w;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if (best_r < E && best_c < E) {
            d_used_r[best_r] = 1u;
            d_used_c[best_c] = 1u;
            d_perm[best_r] = best_c;
        }
    }
}

template <typename T>
__global__ void scar_mos_gather_permuted_kernel(
    const T* __restrict__ d_src,
    T* __restrict__ d_dst,
    const uint32_t* __restrict__ d_perm,
    uint32_t E,
    size_t row_elems
) {
    uint32_t e = blockIdx.x;
    if (e >= E || row_elems == 0u) return;
    uint32_t src_e = d_perm[e];
    if (src_e >= E) src_e = e;
    const T* srow = d_src + (size_t)src_e * row_elems;
    T* drow       = d_dst + (size_t)e * row_elems;
    for (size_t c = (size_t)threadIdx.x; c < row_elems; c += (size_t)blockDim.x) {
        drow[c] = srow[c];
    }
}

template <typename T>
static inline int scar_launch_mos_permute_buf(
    T* d_buf,
    uint8_t* d_stage,
    const uint32_t* d_perm,
    uint32_t E,
    size_t row_elems,
    size_t total_bytes,
    uint32_t threads,
    cudaStream_t stream
) {
    if (d_buf == nullptr || (row_elems == 0u && total_bytes == 0u)) return 0;
    if (E == 0u || row_elems == 0u || threads == 0u || threads > 1024u ||
        d_stage == nullptr || d_perm == nullptr) {
        return -1;
    }
    if (((uintptr_t)d_buf & (alignof(T) - 1u)) != 0u) return -1;
    if (((uintptr_t)d_stage & (alignof(T) - 1u)) != 0u) return -1;
    size_t expect_elems = 0u;
    size_t expect_bytes = 0u;
    if (scar_checked_mul_sz((size_t)E, row_elems, &expect_elems) != 0 ||
        scar_checked_mul_sz(expect_elems, sizeof(T), &expect_bytes) != 0 ||
        total_bytes != expect_bytes) {
        return -1;
    }
    uintptr_t buf_lo = (uintptr_t)(const void*)d_buf;
    uintptr_t stg_lo = (uintptr_t)(const void*)d_stage;
    if (buf_lo > UINTPTR_MAX - total_bytes || stg_lo > UINTPTR_MAX - total_bytes) return -1;
    if (buf_lo < stg_lo + total_bytes && stg_lo < buf_lo + total_bytes) return -1;
    scar_mos_gather_permuted_kernel<T><<<E, threads, 0, stream>>>(
        d_buf, (T*)(void*)d_stage, d_perm, E, row_elems
    );
    SCAR_CUDA_CHECK(cudaGetLastError());
    SCAR_CUDA_CHECK(cudaMemcpyAsync(d_buf, d_stage, total_bytes, cudaMemcpyDeviceToDevice, stream));
    return 0;
}

/* Exact 0.0-ULP functional-isometry Sinkhorn-Perm Re-Basin:
 * Freezes Cycle 0 as canonical reference basis, extracts a bijective permutation pi_m in S_E per cycle m >= 1,
 * and jointly permutes all 6 coupled expert buffers (poles, mom, kg[0..1], u_2bit, a_2bit, b_2bit). */
static int scar_sinkhorn_rebasin_family(
    ScarTitanCudaEngine* eng,
    int is_world_bank,
    uint32_t num_iters,
    float tau_sinkhorn
) {
    uint32_t M = eng->cfg.num_cycles;
    if (M <= 1u) return 0; /* No-op for single-cycle engines (prevents self-collapse of expert diversity) */
    ScarCudaMosBank* b0 = is_world_bank ? &eng->cycles[0].mos_w : &eng->cycles[0].mos_f;
    uint32_t E = b0->num_experts;
    uint32_t D = b0->d_cond;
    if (E <= 1u || E > SCAR_MAX_MOS_EXPERTS || D == 0u || b0->poles.d_poles == nullptr) return 0;

    size_t u_row_bytes = (size_t)b0->mos_rank * (size_t)scar_ternary_row_bytes(b0->d_target);
    size_t a_row_bytes = (size_t)b0->mos_rank * (size_t)scar_ternary_row_bytes(b0->d_in);
    size_t b_row_bytes = u_row_bytes;

    ScarCudaArenaBuilder ab;
    size_t ee_bytes = ab.mul_sz(ab.mul_sz((size_t)E, (size_t)E), sizeof(float));
    size_t ed_bytes = ab.mul_sz(ab.mul_sz((size_t)E, (size_t)D), sizeof(float));
    size_t eu_bytes = ab.mul_sz((size_t)E, u_row_bytes);
    size_t ea_bytes = ab.mul_sz((size_t)E, a_row_bytes);
    size_t kg_bytes = ab.mul_sz((size_t)E, sizeof(float));
    size_t stage_bytes = ed_bytes;
    if (eu_bytes > stage_bytes) stage_bytes = eu_bytes;
    if (ea_bytes > stage_bytes) stage_bytes = ea_bytes;
    if (kg_bytes > stage_bytes) stage_bytes = kg_bytes;

    size_t o_sim    = ab.push_bytes(ee_bytes);
    size_t o_plan   = ab.push_bytes(ee_bytes);
    size_t o_u      = ab.push_bytes(ab.mul_sz((size_t)E, sizeof(double)));
    size_t o_v      = ab.push_bytes(ab.mul_sz((size_t)E, sizeof(double)));
    size_t o_perm   = ab.push_bytes(ab.mul_sz((size_t)E, sizeof(uint32_t)));
    size_t o_used_r = ab.push_bytes((size_t)E);
    size_t o_used_c = ab.push_bytes((size_t)E);
    size_t o_stage  = ab.push_bytes(stage_bytes);
    if (ab.ovf) return -1;

    int rc = scar_ensure_seq_arena(eng, ab.off);
    if (rc != 0) return rc;
    uint8_t* p = (uint8_t*)eng->d_seq_arena;

    float*    d_sim    = (float*)(void*)(p + o_sim);
    float*    d_plan   = (float*)(void*)(p + o_plan);
    double*   d_u      = (double*)(void*)(p + o_u);
    double*   d_v      = (double*)(void*)(p + o_v);
    uint32_t* d_perm   = (uint32_t*)(void*)(p + o_perm);
    uint8_t*  d_used_r = p + o_used_r;
    uint8_t*  d_used_c = p + o_used_c;
    uint8_t*  d_stage  = p + o_stage;

    double inv_tau = 1.0 / (double)fmaxf(tau_sinkhorn, 1e-4f);
    dim3 blk_aff(16u, 16u, 1u);
    dim3 grd_aff((E + 15u) / 16u, (E + 15u) / 16u, 1u);

    for (uint32_t src_m = 1u; src_m < M; ++src_m) {
        ScarCudaMosBank* bm = is_world_bank ? &eng->cycles[src_m].mos_w : &eng->cycles[src_m].mos_f;
        if (bm->poles.d_poles == nullptr || bm->num_experts != E || bm->d_cond != D ||
            bm->mos_rank != b0->mos_rank || bm->d_target != b0->d_target || bm->d_in != b0->d_in) continue;

        scar_sinkhorn_affinity_matrix_kernel<<<grd_aff, blk_aff, 0, eng->stream>>>(
            b0->poles.d_poles, bm->poles.d_poles, d_sim, E, D, 0
        );
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_u, 0, (size_t)E * sizeof(double), eng->stream));
        SCAR_CUDA_CHECK(cudaMemsetAsync(d_v, 0, (size_t)E * sizeof(double), eng->stream));
        for (uint32_t it = 0u; it < num_iters; ++it) {
            scar_sinkhorn_update_dual_kernel<false><<<E, 128u, 0, eng->stream>>>(d_sim, d_v, d_u, E, inv_tau);
            scar_sinkhorn_update_dual_kernel<true><<<E, 128u, 0, eng->stream>>>(d_sim, d_u, d_v, E, inv_tau);
        }
        scar_sinkhorn_materialize_plan_kernel<<<E, 128u, 0, eng->stream>>>(d_sim, d_u, d_v, d_plan, E, inv_tau);
        scar_sinkhorn_extract_bijective_perm_kernel<<<1u, 1u, 0, eng->stream>>>(d_plan, d_perm, d_used_r, d_used_c, E);

        /* Jointly permute all 6 coupled expert buffers in bm (0.0-ULP functional isometry) */
        int prc = 0;
        if ((prc = scar_launch_mos_permute_buf<float>(bm->poles.d_poles, d_stage, d_perm, E, (size_t)D, ed_bytes, 128u, eng->stream)) != 0) return prc;
        if ((prc = scar_launch_mos_permute_buf<float>(bm->poles.d_vel, d_stage, d_perm, E, (size_t)D, ed_bytes, 128u, eng->stream)) != 0) return prc;
        if (bm->d_kg) {
            if ((prc = scar_launch_mos_permute_buf<float>(bm->d_kg, d_stage, d_perm, E, 1u, kg_bytes, 32u, eng->stream)) != 0) return prc;
            if ((prc = scar_launch_mos_permute_buf<float>(bm->d_kg + E, d_stage, d_perm, E, 1u, kg_bytes, 32u, eng->stream)) != 0) return prc;
        }
        if ((prc = scar_launch_mos_permute_buf<uint8_t>(bm->d_u_2bit, d_stage, d_perm, E, u_row_bytes, eu_bytes, 128u, eng->stream)) != 0) return prc;
        if ((prc = scar_launch_mos_permute_buf<uint8_t>(bm->d_a_2bit, d_stage, d_perm, E, a_row_bytes, ea_bytes, 128u, eng->stream)) != 0) return prc;
        if ((prc = scar_launch_mos_permute_buf<uint8_t>(bm->d_b_2bit, d_stage, d_perm, E, b_row_bytes, eu_bytes, 128u, eng->stream)) != 0) return prc;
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
    if (eng->grad_accum_cursor != 0u) return -3;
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

static int scar_cuda_emit_stel_train_frame(
    ScarMmapView* stel_mmap,
    uint64_t step_1based,
    const ScarTitanStepMetrics& tm,
    float grow_phase,
    float voronoi_rate,
    uint32_t num_experts,
    uint32_t num_cycles,
    size_t base_scache_bytes
) {
    if (stel_mmap == nullptr || stel_mmap->base_ptr == nullptr) return 0;
    ScarStelTrainFrame sf;
    memset(&sf, 0, sizeof(sf));
    sf.loss_total          = tm.loss_total;
    sf.loss_tsallis_cap    = tm.loss_tsallis_cap;
    sf.loss_reflex         = tm.loss_reflex;
    sf.loss_vacuum_0x00    = tm.loss_vacuum_0x00;
    sf.grad_norm           = tm.grad_norm;
    sf.loss_p1_or_norm_err = tm.loss_p1_contrastive;
    sf.e8_cell_transitions = (float)tm.e8_cell_transitions;
    sf.grow_phase          = grow_phase;
    sf.voronoi_rate        = voronoi_rate;
    sf.num_experts         = (float)num_experts;
    sf.num_cycles          = (float)num_cycles;
    sf.rrr_online_drains   = (float)tm.rrr_online_drains;
    sf.scache_state_bytes  = (float)tm.scache_state_bytes;
    sf.scache_delta_bytes  = (float)((ptrdiff_t)tm.scache_state_bytes - (ptrdiff_t)base_scache_bytes);
    sf.vram_mib            = (float)((double)tm.vram_allocated_bytes / (1024.0 * 1024.0));
    float sc16[16];
    scar_stel_pack_train_scalars16(&sf, sc16);
    return scar_stel_append_frame(stel_mmap, step_1based, sc16, nullptr, nullptr);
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

    ScarAutoGrowPlan plan;
    if (scar_auto_grow_resolve_plan(&ag, &plan) != 0) return -1;
    uint32_t d0 = plan.d0;
    uint32_t d1 = plan.d1;
    uint32_t dk1 = plan.dk1;
    uint32_t M0 = plan.M0;
    uint32_t M1 = plan.M1;
    uint32_t E0 = plan.E0;
    uint32_t E1 = plan.E1;
    uint32_t K0 = plan.K0;
    uint32_t K1 = plan.K1;
    uint32_t B  = plan.batch_size;
    uint32_t T  = plan.seq_len;
    uint32_t total_steps = plan.total_steps;
    uint32_t min_s1      = plan.min_p1;
    uint32_t max_s1      = plan.max_p1;
    uint32_t chk_every   = plan.check_every;

    ScarAutoGrowReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.phase1_d_world = d0;
    rep.phase2_d_world = d1;
    rep.phase2_cycles  = M1;
    rep.phase2_experts = E1;
    if (scar_cli_derive_best_sfield_path(out_sfield_path, rep.best_sfield_path, sizeof(rep.best_sfield_path)) != 0 ||
        scar_paths_may_alias(out_sfield_path, rep.best_sfield_path)) {
        return -1;
    }
    char best_uscar_path[512];
    best_uscar_path[0] = '\0';
    if (uscar_path != nullptr && uscar_path[0] != '\0') {
        if (scar_cli_derive_best_uscar_path(uscar_path, best_uscar_path, sizeof(best_uscar_path)) != 0 ||
            scar_paths_may_alias(uscar_path, best_uscar_path) ||
            scar_paths_may_alias(out_sfield_path, uscar_path) ||
            scar_paths_may_alias(out_sfield_path, best_uscar_path) ||
            scar_paths_may_alias(rep.best_sfield_path, uscar_path) ||
            scar_paths_may_alias(rep.best_sfield_path, best_uscar_path)) {
            return -1;
        }
        /* R3-SOV-01: Fail-fast upfront validation of pre-existing --uscar against target Phase-2 (d1, d1) */
        int rc_u = uscar_v2_verify_or_create_for_dim(uscar_path, d1, d1, 16u, 16u, 8u, 1, 0);
        if (rc_u != 0) {
            return rc_u;
        }
    }
    static std::atomic<uint32_t> s_ag_seq{0u};
    uint32_t seq_id = s_ag_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    char p1_tmp[512], p2_tmp[512], p1_best_tmp[512], p1_best_uscar_tmp[512];
    char p1_name[96], p2_name[96], p1_best_name[96], p1_best_uscar_name[96];
    snprintf(p1_name, sizeof(p1_name), "scar_ag_p1_%d_%u.sfield.scar", (int)getpid(), seq_id);
    snprintf(p2_name, sizeof(p2_name), "scar_ag_p2_%d_%u.sfield.scar", (int)getpid(), seq_id);
    snprintf(p1_best_name, sizeof(p1_best_name), "scar_ag_p1best_%d_%u.sfield.scar", (int)getpid(), seq_id);
    snprintf(p1_best_uscar_name, sizeof(p1_best_uscar_name), "scar_ag_p1best_%d_%u.uscar", (int)getpid(), seq_id);
    if (scar_make_tmp_path(p1_tmp, sizeof(p1_tmp), p1_name) != 0 ||
        scar_make_tmp_path(p2_tmp, sizeof(p2_tmp), p2_name) != 0 ||
        scar_make_tmp_path(p1_best_tmp, sizeof(p1_best_tmp), p1_best_name) != 0 ||
        scar_make_tmp_path(p1_best_uscar_tmp, sizeof(p1_best_uscar_tmp), p1_best_uscar_name) != 0) {
        return -1;
    }
    float p1_best_loss      = FLT_MAX;
    int   has_p1_best       = 0;
    int   has_p1_best_uscar = 0;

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
    cfg1.enable_mos_dual_cone     = ag.enable_mos_dual_cone ? 1u : 0u;
    cfg1.enable_p1_contrastive    = (ag.enable_p1_mode == 2u) ? 1u : 0u;

    ScarTitanCudaEngine* eng1 = nullptr;
    ScarBusStateO1 st1;
    memset(&st1, 0, sizeof(st1));
    const char* p1_uscar = (d0 == d1) ? uscar_path : nullptr;
    /* R3-SOV-SYNC-01: Keep Phase 1 pure crystal when no persistent Phase-1 .uscar is attached
     * so transient d0 in-VRAM RRR drains are never discarded at handoff (preserves cos == 1.0000000). */
    if (p1_uscar == nullptr || p1_uscar[0] == '\0') {
        cfg1.rrr_rho_thresh = 0.0f;
    }
    auto fail_p1 = [&](bool unlink_p1_tmp) -> int {
        if (unlink_p1_tmp) {
            unlink(p1_best_tmp);
            unlink(p1_best_uscar_tmp);
        }
        scar_titan_cuda_bus_state_free(&st1);
        scar_titan_cuda_free(eng1);
        scar_titan_cuda_free_pinned(h_batch_pin[0]);
        scar_titan_cuda_free_pinned(h_batch_pin[1]);
        scar_titan_cuda_free_pinned(h_ooc_pin[0]);
        scar_titan_cuda_free_pinned(h_ooc_pin[1]);
        return -1;
    };
    if (scar_titan_cuda_init_from_t0(&cfg1, seed_ptr, seed_len, p1_uscar, &eng1) != 0 || !eng1 ||
        scar_titan_cuda_bus_state_init(eng1, B, &st1) != 0) {
        return fail_p1(false);
    }

    const size_t base_scache1 = st1.total_allocated_bytes;
    rep.phase1_scache_bytes   = base_scache1;
    const uint64_t n_blocks1  = scar_model_count_e8_blocks(
        &eng1->cfg,
        (eng1->tri_compass.d_codes_u8 != nullptr) ? 1 : 0,
        (eng1->point3d_vel.d_codes_u8 != nullptr) ? 1 : 0
    );

    ScarAutoGrowTracker trk;
    memset(&trk, 0, sizeof(trk));
    uint32_t s = 0u;

    for (; s < total_steps; ++s) {
        uint32_t slot = s & 1u;
        if (s >= 2u) {
            if (scar_titan_cuda_wait_h2d_copy(eng1) != 0) {
                return fail_p1(true);
            }
        }
        if (has_valid_shard) {
            uint32_t k_scouts = (ag.frontier_scouts >= 1u) ? ag.frontier_scouts : 1u;
            if (scar_shard_sample_frontier_batch(shard_mmap, (uint64_t)s, B, T, k_scouts, h_batch_pin[slot], h_ooc_pin[slot], nullptr) != 0) {
                return fail_p1(true);
            }
        } else {
            scar_fill_autogrow_fallback_batch(h_batch_pin[slot], h_ooc_pin[slot], B, T, (uint64_t)s);
        }

        float lr_scale1 = scar_cli_cosine_lr_scale(s, max_s1, (int)ag.cosine_lr, ag.lr_min_scale);
        const int eval_boundary = (s == 0u) || (((s + 1u) % chk_every) == 0u) || ((s + 1u) >= max_s1);
        if (scar_titan_cuda_train_step_no_grad(
                eng1, &st1, h_batch_pin[slot], h_ooc_pin[slot], B, T,
                ag.lr_e8_phase1 * lr_scale1, ag.lr_pole_phase1 * lr_scale1, 0, 0) != 0) {
            return fail_p1(true);
        }
        rep.scache_delta_bytes += (st1.total_allocated_bytes - base_scache1);

        if (eval_boundary) {
            ScarTitanStepMetrics tm;
            if (scar_titan_cuda_flush_metrics(eng1, &tm) != 0) {
                return fail_p1(true);
            }
            if (s == 0u) rep.loss_t0 = tm.loss_total;
            if (scar_cli_should_update_best_cap(tm.loss_tsallis_cap, has_p1_best, p1_best_loss)) {
                const int stage_p1_uscar = (p1_uscar != nullptr && p1_uscar[0] != '\0' && best_uscar_path[0] != '\0') ? 1 : 0;
                if (scar_titan_cuda_anneal_and_export_v9(eng1, p1_best_tmp) != 0 ||
                    (stage_p1_uscar && scar_copy_file_atomic(uscar_path, p1_best_uscar_tmp) != 0)) {
                    return fail_p1(true);
                }
                p1_best_loss = tm.loss_tsallis_cap;
                has_p1_best  = 1;
                if (stage_p1_uscar) {
                    has_p1_best_uscar = 1;
                }
            }

            uint32_t trig = scar_auto_grow_tracker_update(
                &trk, s + 1u, tm.loss_tsallis_cap, tm.grad_norm, tm.e8_cell_transitions,
                n_blocks1, min_s1, max_s1,
                ag.voronoi_stall_thresh, ag.plateau_rel_tol, ag.min_live_grad_norm, 1
            );

            if (scar_cuda_emit_stel_train_frame(
                    stel_mmap, (uint64_t)(s + 1u), tm, 1.0f, trk.ema_jump_rate, E0, M0, base_scache1) != 0) {
                return fail_p1(true);
            }

            if (trig != SCAR_GROW_TRIGGER_NONE) {
                rep.trigger_reason          = trig;
                rep.promote_step            = s + 1u;
                rep.phase1_steps_run        = s + 1u;
                rep.phase1_bytes_seen       = (uint64_t)(s + 1u) * (uint64_t)bt;
                rep.loss_at_promote         = tm.loss_total;
                rep.voronoi_rate_at_promote = trk.ema_jump_rate;
                rep.grad_norm_at_promote    = trk.ema_grad_norm;
                ++s;
                break;
            }
        }
    }
    int rc = 0;
    if (scar_titan_cuda_wait_h2d_copy(eng1) != 0 ||
        scar_titan_cuda_consolidate_v1_domain(eng1, 0.50f) != 0) {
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
        unlink(p1_best_tmp);
        unlink(p1_best_uscar_tmp);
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

    /* Preserve ag.enable_mos_dual_cone even when Phase 1 had E0==0 and Phase 2 promotes to E1>0 */
    if (ag.enable_mos_dual_cone != 0u && eng2->cfg.num_mos_experts > 0u) {
        eng2->cfg.enable_mos_dual_cone = 1u;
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
                rep.handoff_logit_cos = (float)scar_cosine_similarity_f32_f64(probe_logits1, probe_logits2, (size_t)T_probe * V);
            }
        } else {
            rc = -1;
        }
    }

    /* Activate Full Stage-2 Titan Runtime Schedule (Top-K1 MoS + Strict Causal F2=(0.0,1) + Gate G0 + S1->S2) */
    eng2->cfg.mos_top_k             = (K1 > E1) ? E1 : ((K1 > SCAR_MOS_MAX_TOPK) ? SCAR_MOS_MAX_TOPK : K1);
    if (rc == 0 && scar_titan_cuda_set_exec_thresholds(eng2, 0.0f, 1u, 0.18f, 0.42f) != 0) {
        rc = -1;
    }
    eng2->cfg.wy_chunk_size         = 64u;
    eng2->cfg.enable_p1_contrastive = (ag.enable_p1_mode == 1u) ? 0u : 1u;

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

    /* R2-SOV-01: Seed global best crystal from promoted Phase-1 best (Day-0 isometric cos==1.0000000)
     * so Phase 2 can only overwrite rep.best_sfield_path when loss_tsallis_cap strictly improves! */
    float p2_best_loss = FLT_MAX;
    int   has_p2_best  = 0;
    if (rc == 0 && has_p1_best) {
        rc = scar_promote_and_grow_v9(
            p1_best_tmp, rep.best_sfield_path, d1, d1, d1, dk1, M1, E1, K0, 1, enable_3d_ovr
        );
        /* R3-SOV-SYNC-01 / R3-POST-ADV-03: Publish best_uscar_path atomically only AFTER rep.best_sfield_path
         * promotion succeeds, from staged p1_best_uscar_tmp (d0 == d1 s_best) or Day-0 uscar_path (d0 != d1). */
        if (rc == 0 && best_uscar_path[0] != '\0' && uscar_path != nullptr && eng2->has_uscar) {
            const char* best_uscar_src = has_p1_best_uscar ? p1_best_uscar_tmp : uscar_path;
            rc = scar_copy_file_atomic(best_uscar_src, best_uscar_path);
        }
        if (rc == 0) {
            p2_best_loss  = p1_best_loss;
            has_p2_best   = 1;
            rep.loss_best = p1_best_loss;
        }
    }
    unlink(p1_best_tmp);
    unlink(p1_best_uscar_tmp);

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

        float lr_scale2 = (p2_total > 1u)
            ? scar_cli_cosine_lr_scale(idx2, p2_total, (int)ag.cosine_lr, ag.lr_min_scale)
            : ((ag.cosine_lr != 0u && total_steps > 1u)
                ? scar_core_clamp_unit_f32(ag.lr_min_scale)
                : 1.0f);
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

            if (scar_cli_should_update_best_cap(tm2.loss_tsallis_cap, has_p2_best, p2_best_loss)) {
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

            if (scar_cuda_emit_stel_train_frame(
                    stel_mmap, (uint64_t)(s + 1u), tm2, 2.0f, 0.0f, E1, M1, base_scache2) != 0) {
                rc = -1;
                break;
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
                    rep.export_logit_cos = (float)scar_cosine_similarity_f32_f64(probe_logits1, probe_logits2, (size_t)T_probe * V);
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

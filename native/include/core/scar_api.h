/*
 * native/include/scar_api.h
 *
 * Unified Stable C ABI ("extern C") across all 4 Sovereign Native Layers:
 *   1. libscar_core/codec  (C99/C11 + Arm NEON + AVX2/FMA + Zarr v3 + Containers + Scientific Codec)
 *   2. libscar_titan       (C99/C++20 .sfield.scar v9/10 + .scarshard + PPMI-1.5 + Reference CPU Infer)
 *   3. libscar_{codec,titan,qw4}_metal (ObjC++ + 3 Domain Metal AOT/JIT + MTLBuffer bytesNoCopy Zero-Copy)
 *   4. libscar_titan_cuda  (C++20 + CUDA C++/PTX/WMMA Unpruned Titan Training & Inference)
 *
 * Strictly Zero-PyTorch, Zero-Python, Zero-NumPy, Zero-Autograd, Zero-Gaussian, Zero-Sync.
 */

#ifndef SCAR_API_H
#define SCAR_API_H

#include "scar_containers.h"
#include "scar_math_2e.h"

/* Compile-time ABI parity between UScarHeaderV2 (scar_containers.h) and GPU shader constants (scar_math_2e_core.inc) */
typedef char scar_assert_uscar_dir_off[(offsetof(UScarHeaderV2, dir_offset) == SCAR_USCAR_HDR_DIR_OFFSET_BYTE) ? 1 : -1];
typedef char scar_assert_uscar_meta_off[(offsetof(UScarHeaderV2, meta_offset) == SCAR_USCAR_HDR_META_OFFSET_BYTE) ? 1 : -1];
typedef char scar_assert_uscar_wiped_flag[(USCAR_FLAG_WIPED_0X00 == SCAR_USCAR_FLAG_WIPED_0X00) ? 1 : -1];

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Configuration & O(1) SCache State (delta_bytes == 0 across all T -> inf)
 * ============================================================================ */

#ifndef SCAR_MAX_MACRO_CYCLES
/* Max macro-cycles M = 2038 so SCAR_LID_CYCLE_MEM_QKV_TB(2037) = 300 + 2037*32 + 28 = 65512 <= UINT16_MAX */
#define SCAR_MAX_MACRO_CYCLES  2038u
#endif

#ifndef SCAR_CUDA_GRAD_ACCUM_MAX
/* Max micro-batches per Zero-Shadow Block-64 FP16+2^E gradient accumulation window (Wave 7B-2) */
#define SCAR_CUDA_GRAD_ACCUM_MAX 16u
#endif

typedef struct {
    uint32_t vocab_size;            /* Default 256 (UTF-8 byte-level, 0x00 = Vacuum) */
    uint32_t d_form;                /* Multiple of 64 */
    uint32_t d_world;               /* Multiple of 64 */
    uint32_t d_bus;                 /* Multiple of num_subspaces & 64 */
    uint32_t d_key;                 /* Multiple of 64 */
    uint32_t num_cycles;            /* Macro-cycles M */
    uint32_t num_subspaces;         /* G subspaces in W_fast */
    uint32_t base_rank;             /* Unrestricted Cayley rank r (Schur 2x2 + Strang!) */
    uint32_t scar_rank;             /* 2-bit ternary scar rank r_s */
    uint32_t num_mos_experts;       /* E in [4 .. 4096+] */
    uint32_t mos_top_k;             /* Active experts per pulse (1..4) */
    uint32_t mos_rank;              /* Rank per MoS specialist */
    uint32_t wy_chunk_size;         /* 64 (unclamped!) */
    uint32_t ring_len;              /* Sliding sensory ring fixed capacity */
    uint32_t biorth_slots;          /* Dual-wheel shock bank slots */
    uint32_t biorth_buckets;        /* Spherical hash buckets */
    uint32_t f2_max_patch_bytes;    /* Dynamic concept pulse max bytes (e.g., 8..16) */
    float    f2_coalesce_theta;     /* Surprise threshold for pulse break (0.25f) */
    float    s1_g0_theta;           /* Gate G0 full bypass threshold (0.35f) */
    float    s2_surprise_theta;     /* S1 -> S2 escalation threshold (0.60f) */
    float    vacuum_kappa;          /* 0x00 out-of-cone abstention threshold */
    float    rrr_rho_thresh;        /* Online RRR W_fast spectral load trigger (0.65f) */
    uint32_t vernier_bits;          /* 0 = L8 Pure Crystal Zero-Anneal-Shock, 4 or 8 = CUDA Titan UVV */
    uint32_t fast_scar_rank;        /* 0 or 16 (CUDA Titan UVV(8,16) gear) */
    uint32_t lean_mode;             /* 0 = Full 14-Organ Titan, 1 = 8-Stage Sovereign Scar Lean (L1..L8) */
    uint32_t enable_proper_time_phase; /* 0 = OFF by default (D1 ablation), 1 = Block-64 planar SO(2) phase */
    uint32_t enable_p1_contrastive; /* 1 = Full default, 0 = Lean default (G4 ablation; opt-in supported) */
    uint32_t enable_point_3d;       /* 1 = Full default, 0 = Lean default (opt-in PointScarFlow 3D!) */
    uint32_t enable_mos_dual_cone;  /* 0 = Unilateral cap (default, v9 legacy-exact), 1 = Block-64 Dual-Cone MoS */
    uint32_t enable_scache_mh;      /* 0 = Legacy shared-key WY, 1 = Multi-Head Block-Diagonal (H=db/64, d_k_head=64) */
    uint32_t num_mem_stages;        /* 0 or 1 = Stage 0 only; 2..M = Stage 0 + (L_mem-1) interleaved pure-MH-WY stages */
} ScarEngineConfig;

/* Canonical runtime probe reporting whether this library was built with SCAR_ENABLE_V1=1 (0 = default v2/v3). */
int scar_runtime_v1_enabled(void);

void scar_default_config(ScarEngineConfig* cfg, uint32_t d_model);
void scar_lean_default_config(ScarEngineConfig* cfg, uint32_t d_model);

/* O(1) Associative Memory State (exact constant byte size independent of T) */
typedef struct {
    uint32_t batch_size;
    uint32_t d_bus;
    uint32_t d_key;
    uint32_t d_world;
    uint32_t num_subspaces;
    uint32_t ring_len;
    uint32_t biorth_slots;
    uint32_t biorth_buckets;
    size_t   total_allocated_bytes; /* Invariant: constant for all sequence lengths T! */

    /* Host or Device arena pointer owning all fixed O(1) state slabs in a single allocation */
    void*    arena_ptr;
    int      on_device;             /* 0 = Host C99, 1 = Metal Shared, 2 = CUDA VRAM */

    /* Sub-pointers inside arena_ptr (zero dynamic reallocations during forward/train) */
    float*   w_fast;                /* [B, G, d_sub, d_key] */
    float*   k_prev;                /* [B, d_key] */
    uint8_t* has_prev_key;          /* [B] */
    float*   proper_time;           /* [B] */
    float*   ring_keys;             /* [B, ring_len, d_key] */
    float*   ring_vals;             /* [B, ring_len, d_bus] */
    uint8_t* ring_valid;            /* [B, ring_len] */
    uint32_t* ring_head;            /* [B] */
    float*   biorth_keys;           /* [B, biorth_slots, d_key] */
    float*   biorth_dual_keys;      /* [B, biorth_slots, d_key] CACHED dual keys! */
    float*   biorth_vals;           /* [B, biorth_slots, d_bus] */
    float*   biorth_world_anchors;  /* [B, biorth_slots, d_world] for online RRR minting! */
    float*   biorth_salience;       /* [B, biorth_slots] */
    uint8_t* biorth_valid;          /* [B, biorth_slots] */
    float*   h_origin;              /* [B, d_world] prompt origin centroid */
    float*   h_prev;                /* [B, d_world] */
    uint8_t* recent_bytes;          /* [B, 64] causal boundary ring (1x pass, zero 19x replay!) */
    uint32_t* recent_len;           /* [B] */
    uint32_t* rrr_drain_count;      /* [B] device counter of online RRR drains */
    float*    f2_prev_s_raw;        /* [B] causal FIR surprise carry across windows */
    uint32_t* f2_patch_len;         /* [B] causal F2 patch length carry across windows (>0 = started) */
    uint32_t  enable_scache_mh;     /* 0 = legacy [B, G, d_sub, d_key], 1 = MH [B, H, 64, 64] */
    uint32_t  num_mem_stages;       /* L_mem >= 1 (1 = Stage 0 only; >1 = Stage 0 + w_fast_inner) */
    float*    w_fast_inner;         /* [L_mem - 1, B, H, 64, 64] or NULL if num_mem_stages <= 1 */
} ScarBusStateO1;

/* VirtualGhostJumpDelta: O(1) speculative lookahead + repulsive cosine anti-loop without cloning ScarBusStateO1! */
typedef struct {
    uint32_t max_branches;          /* e.g. 3..8 */
    uint32_t horizon_steps;         /* e.g. 2..3 */
    uint32_t d_world;
    size_t   byte_footprint;        /* Strictly < 8 MiB */
    void*    delta_arena;
} VirtualGhostJumpDelta;

int  scar_ghost_jump_init(VirtualGhostJumpDelta* gj, uint32_t max_branches, uint32_t horizon_steps, uint32_t d_world);
void scar_ghost_jump_free(VirtualGhostJumpDelta* gj);

/* ============================================================================
 * 2. Phase 0: libscar_codec (SIMD Kernels, Containers, USCARv2, Zarr v3, CPU Infer)
 * ============================================================================ */

void scar_simd_fwht64_batch_f32(float* data, size_t num_blocks64, const float* signs64);

void scar_simd_e8_ms_ternary_gemm_f32(
    const float* x,                 /* [N, I] */
    const uint8_t* codes_u8,        /* [O, I/8] (codes <= 240u) */
    const uint16_t* shells_u16,     /* [O, I/64] 8x2-bit shells per Block-64, or NULL (uniform 1.0f) */
    const uint8_t* a_tern_2bit,     /* [r_s, I/4] or NULL */
    const uint8_t* b_tern_2bit,     /* [O, r_s/4] or NULL */
    const float* signs_in,          /* [I] +-1 Rademacher */
    float tau_base,
    float gamma_scar,
    float* y_out,                   /* [N, O] */
    int N, int O, int I, int r_s
);

void scar_simd_e8_ternary_gemm_f32(
    const float* x,                 /* [N, I] */
    const uint8_t* codes_u8,        /* [O, I/8] (1.000 bpw) */
    const uint8_t* a_tern_2bit,     /* [r_s, I/4] or NULL */
    const uint8_t* b_tern_2bit,     /* [O, r_s/4] or NULL */
    const float* signs_in,          /* [I] +-1 Rademacher */
    float tau_base,
    float gamma_scar,
    float* y_out,                   /* [N, O] */
    int N, int O, int I, int r_s
);

#if defined(__GNUC__) || defined(__clang__)
__attribute__((deprecated("Use scar_e8_blocks_gather_bounded_f32")))
#endif
void scar_e8_blocks_gather_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
);

void scar_e8_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
);

void scar_d4_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
);

int scar_scache_biorth_recall_unbounded_f32(
    const float* query,             /* [D] */
    const float* slot_keys,         /* [M, D] (no 256ch/128slot cap!) */
    const float* slot_vals,         /* [M, D_v] */
    const uint8_t* slot_valid,      /* [M] */
    int M, int D, int D_v,
    float lambda_reg,
    float kappa_cap,
    float* out_val,                 /* [D_v] */
    float* scratch_arena            /* Pre-allocated arena: zero malloc! */
);

/* 64-Byte Aligned Bump Scratch Arena (Zero-Malloc Hot-Path Codec & Factorizer Reuse) */
typedef struct ScarScratchArena {
    uint8_t* base;
    size_t   cap;
    size_t   used;
    size_t   peak_used;
    uint64_t alloc_count;
    int      owned;
} ScarScratchArena;

int    scar_scratch_arena_init(ScarScratchArena* arena, size_t cap_bytes);
int    scar_scratch_arena_init_external(ScarScratchArena* arena, void* buf64, size_t cap_bytes);
void*  scar_scratch_arena_alloc64(ScarScratchArena* arena, size_t bytes);
void*  scar_scratch_arena_calloc64(ScarScratchArena* arena, size_t count, size_t elem_size);
size_t scar_scratch_arena_mark(const ScarScratchArena* arena);
void   scar_scratch_arena_release(ScarScratchArena* arena, size_t mark);
void   scar_scratch_arena_reset(ScarScratchArena* arena);
void   scar_scratch_arena_free(ScarScratchArena* arena);

/* .scar v6 1D & 2D Unified Scar Codec & Zarr v3 bytes-to-bytes C codec entrypoints */
size_t scar_v6_encode_f32_with_arena(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
);
size_t scar_v6_max_encoded_2d_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank);
size_t scar_v6_2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank);
size_t scar_v6_encode_2d_f32_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
);
size_t scar_v6_encode_2d_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
);
size_t scar_v6_decode_f32_with_arena(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap,
    ScarScratchArena* arena
);
int scar_v6_write_2d_file(
    const char* path,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err
);
size_t scar_zarr3_encode_f32(const float* src, size_t numel, int use_e8, float max_rel_err, uint8_t* dst, size_t dst_cap);
size_t scar_zarr3_encode_2d_f32(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
);
size_t scar_zarr3_encode_2d_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
);
size_t scar_zarr3_decode_f32(const uint8_t* src, size_t src_len, float* dst, size_t dst_numel_cap);

/* USCARv2 Store O(1) Gosset E8 Lookup, Online RRR Minting, Stats, and <1ms GDPR 0x00 Wipe */
typedef struct UScarStatsV2 {
    uint32_t d_world;
    uint32_t d_bus;
    uint32_t num_buckets;
    uint32_t max_leaf_cap;
    uint32_t max_rank;
    uint32_t capacity;          /* num_buckets * max_leaf_cap */
    uint32_t num_cartridges;    /* allocated cartridge slots (active + wiped) */
    uint32_t active_cartridges;
    uint32_t wiped_cartridges;
    uint32_t free_slots;        /* capacity - active_cartridges */
    uint64_t file_bytes;
    uint64_t state_fp;          /* 64-bit Law-1 verified state fingerprint */
} UScarStatsV2;

int uscar_v2_create_file(const char* path, uint32_t d_world, uint32_t d_bus, uint32_t num_buckets, uint32_t max_leaf_cap, uint16_t max_rank);
int uscar_v2_verify_full_bytes(const uint8_t* base, size_t byte_len);
int uscar_v2_compute_state_fingerprint(const uint8_t* base, size_t byte_len, uint64_t* out_fp);
int uscar_v2_get_stats(const ScarMmapView* store_mmap, UScarStatsV2* out_stats);
int uscar_v2_mint_rrr_cartridge(
    ScarMmapView* store_mmap,
    uint64_t cartridge_hash,
    const float* q_world,           /* [N_obs, d_world] */
    const float* y_bus_target,      /* [N_obs, d_bus] */
    int n_obs,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa
);
int uscar_v2_wipe_gdpr_0x00(ScarMmapView* store_mmap, uint64_t cartridge_hash);
void uscar_v2_query_o1_cpu(
    const ScarMmapView* store_mmap,
    const float* h_world,           /* [N, d_world] */
    int N,
    float* out_bus_delta,           /* [N, d_bus] */
    float* out_max_resonance        /* [N] */
);

/* Deterministic Zero-Gaussian Harmonic Init + Crystal-Only .sfield.scar v9 Builder & Isometric Expansion */
int scar_build_crystal_model_v9(const char* out_path, const ScarEngineConfig* cfg, const uint8_t* seed_utf8, size_t seed_len);
int scar_expand_model_v9_isometric(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
);
/* Zero-Shock Day-0 Promotion: Scar Lean -> Full 14-Organ Titan (+ optional width/depth expansion & 3D!) */
int scar_promote_lean_to_titan_v9(
    const char* in_lean_path,
    const char* out_titan_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
);

/* Full 7-Axis Morphogenetic Promotion & Isometric Expansion:
 * Simultaneously expands (d_form, d_world, d_bus, d_key, num_cycles, num_mos_experts, mos_top_k)
 * and optionally promotes Lean -> Full 14-Organ Titan with Day-0 logit_cos == 1.0000000 and
 * non-zero Step-1 analytical wake-up gradients via collinear skew-zero & periodic-64 seeding! */
int scar_promote_and_grow_v9(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override          /* -1 = auto (keep or enable on Titan), 0 = omit 3D, 1 = enable 3D */
);

/* Extended 7-Axis Promotion & Isometric Expansion adding interleaved SCache stage count L_mem (0 = preserve). */
int scar_promote_and_grow_v9_ex(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override,
    uint32_t target_num_mem_stages  /* 0 = preserve source L_mem; >= src L_mem & <= M1 = add zero-shock stages */
);

typedef struct ScarCpuEngine ScarCpuEngine;
int  scar_cpu_engine_load_mmap(const char* sfield_path, const char* uscar_path, ScarCpuEngine** out_eng);
int  scar_cpu_engine_get_config(const ScarCpuEngine* eng, ScarEngineConfig* out_cfg);
void scar_cpu_engine_free(ScarCpuEngine* eng);
int  scar_cpu_bus_state_init(const ScarCpuEngine* eng, uint32_t batch_size, ScarBusStateO1* out_st);
void scar_cpu_bus_state_free(ScarBusStateO1* st);
int  scar_cpu_encode_world_prompt(const ScarCpuEngine* eng, const uint8_t* utf8_bytes, uint32_t len, float* out_z_world);

int scar_cpu_forward_sequence(
    const ScarCpuEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,        /* [B, T] */
    uint32_t B, uint32_t T,
    float* out_logits,              /* [B, T, V] pre-cap scores */
    float* out_probs,               /* [B, T, V] Tsallis-1.5 sparse probs */
    uint8_t* out_actions,           /* [B, T] Tsallis-1.5 + Noble-8 QMC 128-bit or 0x00 vacuum abstain! */
    uint32_t* out_num_pulses        /* Physical F2 compacted T_pulsos count! */
);

/* PointScarFlow 3D deterministic Fibonacci S^2 -> target crystal inference (<= 4 MiB workspace) */
int scar_cpu_point_flow_3d_infer(
    const ScarCpuEngine* eng,
    const float* z_world,           /* [d_world] conditioning vector */
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz                  /* [num_points, 3] */
);

/* Speculative Ghost-Jump Lookahead + Repulsive Cosine Anti-Loop (zero ScarBusStateO1 clone!) */
int scar_cpu_speculative_ghost_jump(
    const ScarCpuEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,    /* [prefix_len] for b = 0 */
    uint32_t prefix_len,
    float anti_loop_penalty,        /* Repulsive cosine penalty on cyclic attractors */
    uint8_t* out_best_branch_bytes, /* [gj->horizon_steps] */
    float* out_branch_scores        /* [gj->max_branches] */
);

/* ============================================================================
 * 2b. Sovereign Python-Free C99 SIMD Scar Lean (8-Stage L1..L8 @no_grad Trainer & Engine)
 * ============================================================================ */

typedef struct ScarLeanCpuTrainer ScarLeanCpuTrainer;

typedef struct {
    float    loss_total;
    float    loss_tsallis_cap;
    float    loss_reflex;
    float    loss_vacuum_0x00;
    float    loss_point_flow_3d;
    float    grad_norm;
    float    max_norm_err;
    uint32_t e8_cell_transitions;
    uint32_t ternary_flips;
    uint32_t nan_inf_count;
    size_t   scache_state_bytes;    /* Strictly O(1): delta_bytes == 0 across all T! */
} ScarLeanStepMetrics;

int  scar_lean_cpu_init_from_t0(const ScarEngineConfig* cfg, const uint8_t* seed_utf8, size_t seed_len, const char* uscar_path, ScarLeanCpuTrainer** out_tr);
void scar_lean_cpu_free(ScarLeanCpuTrainer* tr);
int  scar_lean_cpu_bus_state_init(const ScarLeanCpuTrainer* tr, uint32_t batch_size, ScarBusStateO1* out_st);

int  scar_lean_cpu_train_step_no_grad(
    ScarLeanCpuTrainer* tr,
    ScarBusStateO1* state,
    const uint8_t* batch_bytes,     /* [B, T] UTF-8 bytes */
    const uint8_t* ooc_mask,        /* [B, T] optional 0x00 out-of-cone mask */
    uint32_t B, uint32_t T,
    float lr_e8,
    float lr_pole,
    ScarLeanStepMetrics* out_metrics
);

int  scar_lean_cpu_forward_sequence(
    const ScarLeanCpuTrainer* tr,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,        /* [B, T] */
    uint32_t B, uint32_t T,
    float* out_logits,              /* [B, T, V] or NULL */
    float* out_probs,               /* [B, T, V] or NULL */
    uint8_t* out_actions,           /* [B, T] or NULL */
    uint32_t* out_num_pulses        /* or NULL */
);

/* Exports pure 0.0-drift SCARFDv9 (SCAR_SFIELD_FLAG_CRYSTAL_ONLY | SCAR_SFIELD_FLAG_LEAN_CORE) */
int  scar_lean_cpu_export_v9(const ScarLeanCpuTrainer* tr, const char* out_sfield_path);

/* Consolidates Block-64 V1 Kalman nullspace covariance + GoldenSlice Procrustes across continual domains on CPU */
int  scar_lean_cpu_consolidate_v1_domain(ScarLeanCpuTrainer* tr, float alpha_merge);

/* Optional PointScarFlow 3D inference on ScarLeanCpuTrainer (returns -1 if model created with enable_point_3d == 0) */
int  scar_lean_cpu_point_flow_3d_infer(
    const ScarLeanCpuTrainer* tr,
    const float* z_world,
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz
);

/* Linked Phase 1 (Scar Lean) -> Phase 2 (Titan + Elastic Morphogenesis) CUDA 80GB Auto-Growth Config & Report */
#define SCAR_GROW_TRIGGER_NONE            0u
#define SCAR_GROW_TRIGGER_VORONOI_STALL   1u
#define SCAR_GROW_TRIGGER_CAP_PLATEAU     2u
#define SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET 3u

typedef struct {
    uint32_t d_model_init;          /* Phase-1 Lean starting width (multiple of 64, e.g. 256 on CUDA 80GB) */
    uint32_t lean_cycles;           /* Phase-1 macro-cycles (default: 1) */
    uint32_t lean_experts;          /* Phase-1 MoS experts (default: 4) */
    uint32_t lean_topk;             /* Phase-1 MoS top-k (default: 1) */
    uint32_t base_rank;             /* Cayley generator base rank (default: 8 at d>=256 else 4) */
    uint32_t scar_rank;             /* 2-bit ternary scar rank (default: 8 at d>=256 else 4) */
    uint32_t mos_rank;              /* 2-bit MoS specialist rank (default: 4) */
    uint32_t enable_proper_time;    /* Optional planar SO(2) phase (default: 0) */
    int      enable_point_3d;       /* 0 = off in Lean (enabled in Titan unless keep_3d_off_in_titan), 1 = on in both */
    int      keep_3d_off_in_titan;  /* 1 = keep 3D omitted even after Titan promotion if user requested --enable-3d 0 */

    /* Target Phase-2 Titan Morphogenetic Geometry (0 = auto-scale 2x width, 4x MoS experts, +2..3 cycles, topk=2) */
    uint32_t target_d_world;
    uint32_t target_cycles;
    uint32_t target_mos_experts;
    uint32_t target_mos_topk;
    uint32_t titan_vernier_bits;    /* Default: 8 (UVV 8-bit sub-Voronoi, delta=0.005) */
    uint32_t titan_fast_rank;       /* Default: 16 (UVV(8,16) fast harmonic subspace) */

    /* CUDA 80GB Training Schedule & Physical Phase-Transition Thresholds */
    uint32_t total_steps;
    uint32_t batch_size;            /* Default: 32 on CUDA 80GB (scales up to 64..128) */
    uint32_t seq_len;               /* Default: 2048 UTF-8 bytes per sequence */
    float    lr_e8_phase1;          /* Default: 0.040f */
    float    lr_pole_phase1;        /* Default: 0.030f */
    float    lr_e8_phase2;          /* Default: 0.020f */
    float    lr_pole_phase2;        /* Default: 0.015f */
    uint32_t cosine_lr;             /* 1 = deterministic cosine lr + Noble-8 QMC cooling across Phase 1 & Phase 2 */
    float    lr_min_scale;          /* Floor scale in [0.0, 1.0] when cosine_lr != 0 (default: 0.10f) */
    uint32_t min_lean_steps;        /* Warmup floor before checking Voronoi stall (0 = auto max(4, steps/4)) */
    uint32_t max_lean_steps;        /* Ceiling handoff so Phase 2 always gets budget (0 = auto 3*steps/4) */
    uint32_t check_every;           /* Zero-Sync window evaluation cadence in steps (default: 10) */
    float    voronoi_stall_thresh;  /* e8_cell_transitions / num_e8_blocks EMA threshold (default: 0.0025f) */
    float    min_live_grad_norm;    /* Minimum tangent gradient norm proving error remains (default: 1e-3f) */
    float    plateau_rel_tol;       /* Relative Tsallis-1.5 EMA improvement floor (default: 0.010f = 1.0%) */
    uint32_t frontier_scouts;       /* 0 or 1 = standard shard sampling; 2..16 = algebraic Tsallis-1.5 Frontier Scouts */
    uint32_t enable_mos_dual_cone;  /* 0 = Unilateral cap (default), 1 = Wave 6A Block-64 Dual-Cone MoS */
    uint32_t enable_p1_mode;        /* 0 = default (OFF in Lean, ON in Titan), 1 = force OFF in both, 2 = force ON in both */
} ScarAutoGrowConfig;

typedef struct {
    uint32_t trigger_reason;        /* SCAR_GROW_TRIGGER_* */
    uint32_t promote_step;          /* Exact step index where Phase 1 -> Phase 2 fired */
    uint32_t phase1_steps_run;
    uint32_t phase2_steps_run;
    uint64_t phase1_bytes_seen;
    uint64_t total_bytes_seen;
    float    loss_t0;
    float    loss_at_promote;
    float    loss_final;
    float    voronoi_rate_at_promote;
    float    grad_norm_at_promote;
    float    handoff_logit_cos;     /* Verified Day-0 promotion cosine on CUDA (>= 0.99999) */
    float    export_logit_cos;      /* Verified final ATLS crystal export cosine (>= 0.999) */
    uint32_t phase1_d_world;
    uint32_t phase2_d_world;
    uint32_t phase2_cycles;
    uint32_t phase2_experts;
    uint32_t rrr_online_drains;
    size_t   phase1_scache_bytes;
    size_t   phase2_scache_bytes;
    size_t   phase2_vram_bytes;
    size_t   scache_delta_bytes;    /* Invariant: strictly 0 in both phases! */
    float    loss_best;             /* Best Phase-2 (or Phase-1) rolling loss exported to best_sfield_path */
    char     best_sfield_path[512]; /* Preserved best crystal path (<out>.best.sfield.scar, AGENTS.md §4.3) */
} ScarAutoGrowReport;

void scar_auto_grow_default_config(ScarAutoGrowConfig* cfg, uint32_t d_model_init, uint32_t total_steps);

/* ============================================================================
 * 3. Phase 1: libscar_{titan,codec}_metal (Apple Silicon Zero-Copy bytesNoCopy Crystal-Only)
 * ============================================================================ */

typedef struct ScarMetalEngine ScarMetalEngine;

int  scar_metal_engine_load_zero_copy(const char* sfield_path, const char* uscar_path, ScarMetalEngine** out_eng);
int  scar_metal_engine_get_config(const ScarMetalEngine* eng, ScarEngineConfig* out_cfg);
void scar_metal_engine_free(ScarMetalEngine* eng);
size_t scar_metal_allocated_bytes(const ScarMetalEngine* eng);
int  scar_metal_is_zero_copy_verified(const ScarMetalEngine* eng);

int  scar_metal_is_available(void);
int  scar_titan_metal_is_available(void);
int  scar_metal_bus_state_init(const ScarMetalEngine* eng, uint32_t batch_size, ScarBusStateO1* out_st);
void scar_metal_bus_state_free(ScarBusStateO1* st);

int scar_metal_forward_sequence(
    ScarMetalEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,        /* [B, T] */
    uint32_t B, uint32_t T,
    float* out_logits,              /* [B, T, V] */
    float* out_probs,               /* [B, T, V] */
    uint8_t* out_actions,           /* [B, T] */
    uint32_t* out_num_pulses
);

int scar_metal_point_flow_3d_infer(
    ScarMetalEngine* eng,
    const float* z_world,           /* [d_world] conditioning vector */
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz                  /* [num_points, 3] */
);

int scar_metal_encode_world_prompt(
    const ScarMetalEngine* eng,
    const uint8_t* utf8_bytes,
    uint32_t len,
    float* out_z_world              /* [d_world] */
);

int scar_metal_speculative_ghost_jump(
    ScarMetalEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,    /* [prefix_len] for b = 0 */
    uint32_t prefix_len,
    float anti_loop_penalty,        /* Repulsive cosine penalty on cyclic attractors */
    uint8_t* out_best_branch_bytes, /* [gj->horizon_steps] */
    float* out_branch_scores        /* [gj->max_branches] or NULL */
);

/* ============================================================================
 * 4. Phases 2-4: libscar_titan_cuda (Unpruned Titan CUDA Training & Inference)
 * ============================================================================ */

typedef struct ScarTitanCudaEngine ScarTitanCudaEngine;

typedef struct {
    float    loss_total;
    float    loss_tsallis_cap;
    float    loss_reflex;
    float    loss_vacuum_0x00;
    float    loss_in_cone;
    float    loss_p1_contrastive;
    float    loss_point_flow_3d;
    float    grad_norm;             /* Device-accumulated Riemannian tangent gradient norm */
    uint32_t total_bytes_in;
    uint32_t compacted_pulses;      /* F2 CSR T_pulsos (< B*T) */
    uint32_t s2_active_pulses;      /* Indirect dispatch S2 count */
    uint32_t g0_bypassed_pulses;    /* Gate G0 zero-GEMM bypassed count */
    uint32_t e8_cell_transitions;   /* UVV Gosset E8 Voronoi jumps */
    uint32_t rrr_online_drains;     /* Online W_fast -> USCARv2 drains */
    size_t   scache_state_bytes;    /* Invariant: delta_bytes == 0! */
    size_t   vram_allocated_bytes;  /* Zero [O,I] BF16/FP32 cache! */
    float    mean_scout_salience;   /* Zero-Sync GPU S1 Frontier Scout mean window salience */
} ScarTitanStepMetrics;

int  scar_titan_cuda_init_from_t0(const ScarEngineConfig* cfg, const uint8_t* seed_utf8, size_t seed_len, const char* uscar_path, ScarTitanCudaEngine** out_eng);
int  scar_titan_cuda_load_crystal_mmap(const char* sfield_path, const char* uscar_path, ScarTitanCudaEngine** out_eng);
int  scar_titan_cuda_load_plastic_v9(const char* sfield_path, const char* uscar_path, uint32_t vernier_bits, uint32_t fast_scar_rank, ScarTitanCudaEngine** out_eng);
int  scar_titan_cuda_engine_get_config(const ScarTitanCudaEngine* eng, ScarEngineConfig* out_cfg);
int  scar_titan_cuda_engine_get_uscar_caps(const ScarTitanCudaEngine* eng, uint32_t* out_num_buckets, uint32_t* out_max_leaf_cap);
int  scar_titan_cuda_set_exec_thresholds(
    ScarTitanCudaEngine* eng,
    float f2_coalesce_theta,
    uint32_t f2_max_patch_bytes,
    float s1_g0_theta,
    float s2_surprise_theta
);
int  scar_titan_cuda_anneal_and_export_v9(ScarTitanCudaEngine* eng, const char* out_sfield_path);
int  scar_titan_cuda_set_plasticity_gear(ScarTitanCudaEngine* eng, uint32_t vernier_bits, uint32_t fast_scar_rank);
int  scar_titan_cuda_consolidate_v1_domain(ScarTitanCudaEngine* eng, float alpha_merge);
int  scar_titan_cuda_sinkhorn_rebasin_mos(ScarTitanCudaEngine* eng, uint32_t num_iters, float tau_sinkhorn);
int  scar_titan_cuda_wait_h2d_copy(ScarTitanCudaEngine* eng);
int  scar_titan_cuda_alloc_pinned(size_t byte_len, void** out_ptr);
void scar_titan_cuda_free_pinned(void* ptr);
void scar_titan_cuda_free(ScarTitanCudaEngine* eng);

int  scar_titan_cuda_bus_state_init(const ScarTitanCudaEngine* eng, uint32_t batch_size, ScarBusStateO1* out_st);
int  scar_titan_cuda_bus_state_reset_lanes_async(ScarTitanCudaEngine* eng, ScarBusStateO1* state, const uint8_t* lane_reset_mask, uint32_t B);
int  scar_titan_cuda_set_enable_p1(ScarTitanCudaEngine* eng, uint32_t enable_p1);
int  scar_titan_cuda_set_cycle_chunk_pulses(ScarTitanCudaEngine* eng, uint32_t chunk_pulses);
int  scar_titan_cuda_set_fast_1slice(ScarTitanCudaEngine* eng, uint32_t enable);
int  scar_titan_cuda_set_grad_accum_steps(ScarTitanCudaEngine* eng, uint32_t k_accum);
int  scar_titan_cuda_set_cuda_graphs(ScarTitanCudaEngine* eng, uint32_t enable);
int  scar_titan_cuda_wake_high_kappa_mos(ScarTitanCudaEngine* eng);
size_t scar_titan_cuda_seq_arena_bytes(const ScarTitanCudaEngine* eng);
size_t scar_titan_cuda_estimate_train_arena_bytes(const ScarTitanCudaEngine* eng, uint32_t B, uint32_t T);
void scar_titan_cuda_bus_state_free(ScarBusStateO1* st);

/* Zero-Sync, Zero-Autograd (@no_grad), Unpruned Titan CUDA Training Step */
int scar_titan_cuda_train_step_no_grad(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* batch_bytes_pinned, /* [B, T] UTF-8 bytes */
    const uint8_t* ooc_mask_pinned,    /* [B, T] optional 0x00 out-of-cone targets */
    uint32_t B, uint32_t T,
    float lr_e8,
    float lr_pole,
    int do_heal_atls,
    int sync_metrics_to_host           /* 0 inside hot loops (100% Zero-Sync!), 1 only at log boundaries */
);

int scar_titan_cuda_flush_metrics(ScarTitanCudaEngine* eng, ScarTitanStepMetrics* out_metrics);

int scar_titan_cuda_forward_sequence(
    ScarTitanCudaEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B, uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
);

int scar_titan_cuda_point_flow_3d_infer(
    ScarTitanCudaEngine* eng,
    const float* z_world,           /* [d_world] conditioning vector */
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz                  /* [num_points, 3] */
);

int scar_titan_cuda_speculative_ghost_jump(
    ScarTitanCudaEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,    /* [prefix_len] */
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes, /* [gj->horizon_steps] */
    float* out_branch_scores        /* [gj->max_branches] */
);

/* Sovereign CUDA 80GB Linked Phase 1 (Scar Lean L8) -> Phase 2 (Titan UVV(8,16) + 7-Axis Growth + ATLS) Orchestrator */
int scar_titan_cuda_auto_grow_train(
    const ScarAutoGrowConfig* cfg,
    const ScarMmapView* shard_mmap, /* .scarshard DMA mmap (or NULL for built-in structured corpus) */
    const char* uscar_path,         /* Optional .uscar v2 path for online RRR drains */
    ScarMmapView* stel_mmap,        /* Optional .stel ring telemetry mmap */
    const char* out_sfield_path,    /* Final crystallized .sfield.scar v9 ready for Metal/MPS & CUDA */
    ScarAutoGrowReport* out_report
);

/* ============================================================================
 * 5. Phase 4: libscar_corpus (.scarshard Packer, PPMI-1.5 Seed, Suffix Forensic)
 * ============================================================================ */

int scar_shard_pack_utf8(const char* out_shard_path, const uint8_t* raw_corpus, size_t corpus_len, uint32_t target_seq_len);
int scar_shard_verify_mmap(const ScarMmapView* shard_mmap);
int scar_shard_sample_batch(const ScarMmapView* shard_mmap, uint64_t step_seed, uint32_t B, uint32_t T, uint8_t* out_batch, uint8_t* out_ooc_mask);
int scar_shard_sample_frontier_batch(
    const ScarMmapView* shard_mmap,
    uint64_t step_seed,
    uint32_t B,
    uint32_t T,
    uint32_t num_candidates,
    uint8_t* out_batch,
    uint8_t* out_ooc_mask,
    float* out_salience_opt /* [B] optional per-row Tsallis-1.5 salience (or NULL) */
);
int scar_shard_sample_contiguous_batch(
    const ScarMmapView* shard_mmap,
    uint64_t* lane_cursors,     /* [B] in/out per-lane byte cursor across corpus (initialized by caller or 0) */
    uint32_t B,
    uint32_t T,
    uint8_t* out_batch,         /* [B, T] */
    uint8_t* out_ooc_mask,      /* [B, T] or NULL */
    uint8_t* out_lane_reset     /* [B] or NULL: set to 1 iff lane wrapped/crossed a story boundary */
);
void scar_ppmi15_bipartite_frames_c99(const uint8_t* utf8_data, size_t len, uint32_t d_form, uint32_t d_world, float* out_form_poles, float* out_world_poles);
uint32_t scar_forensic_longest_common_substring_c99(const uint8_t* generated, size_t gen_len, const uint8_t* corpus, size_t corpus_len);

/* ============================================================================
 * 6. Sovereign Canonical Evaluation (AGENTS.md §4.3 — Exact Tsallis-1.5 L_FY,
 *    Multi-Window O(1) SCache Streaming vs Reset, 0x00 OOC Abstention,
 *    F2 / USCARv2 Telemetry & VirtualGhostJumpDelta + O(N) Suffix Automaton LCS)
 * ============================================================================ */

typedef enum {
    SCAR_EVAL_BACKEND_AUTO  = 0u,
    SCAR_EVAL_BACKEND_CPU   = 1u,
    SCAR_EVAL_BACKEND_METAL = 2u,
    SCAR_EVAL_BACKEND_CUDA  = 3u
} ScarCanonicalEvalBackend;

typedef struct {
    uint32_t backend;               /* SCAR_EVAL_BACKEND_* */
    uint32_t batch_size;            /* Default: 4 */
    uint32_t seq_len;               /* Per-window horizon T (default: 512) */
    uint32_t num_windows;           /* Consecutive O(1) SCache windows W per stream (default: 4) */
    uint64_t seed_base;             /* Deterministic shard stream seed (default: 70001ULL) */
    uint32_t ghost_branches;        /* VirtualGhostJumpDelta branches K in [0..16] (default: 4; 0 = off) */
    uint32_t ghost_horizon;         /* VirtualGhostJumpDelta horizon H in [1..16] (default: 8) */
    float    anti_loop_penalty;     /* Repulsive cosine anti-loop weight (default: 0.35f) */
} ScarCanonicalEvalConfig;

typedef struct {
    uint32_t backend_used;          /* SCAR_EVAL_BACKEND_CPU | METAL | CUDA */
    uint32_t vocab_size;
    uint32_t d_world;
    uint32_t num_cycles;
    uint32_t num_mos_experts;
    uint32_t lean_mode;
    uint64_t total_eval_bytes;
    uint64_t total_in_cone_targets;
    uint64_t total_ooc_targets;
    uint64_t total_compacted_pulses;
    double   loss_fy_stream;            /* Continuous multi-window O(1) SCache Tsallis-1.5 Fenchel-Young loss */
    double   loss_fy_reset;             /* Same windows with ScarBusStateO1 reset before every window */
    double   context_gain_fy;           /* loss_fy_reset - loss_fy_stream (> 0 => SCache memory helps!) */
    double   loss_vac_fy;               /* Canonical Tsallis-1.5 L_FY toward y = 0x00 on ooc_mask == 1 */
    double   top1_acc_stream;           /* In-cone exact top-1 accuracy (continuous O(1) stream) */
    double   top1_acc_reset;            /* In-cone exact top-1 accuracy (reset baseline) */
    double   cap_support_recall_stream; /* Fraction of in-cone targets with p_y > 0 inside spherical cap */
    double   mean_support_size;         /* Mean active Tsallis-1.5 support |{i : p_i > 0}| */
    double   ooc_abstain_recall;        /* Fraction of ooc_mask == 1 positions where action == 0x00 */
    double   in_cone_false_vac_rate;    /* Fraction of in-cone targets where action == 0x00 */
    double   f2_compression_ratio;      /* total_eval_bytes / max(1, total_compacted_pulses) */
    uint32_t uscar_active_cartridges;   /* Active non-wiped cartridges verified in .uscar v2 (0 if none) */
    uint32_t ghost_gen_bytes;           /* Bytes produced by VirtualGhostJumpDelta speculative rollout */
    uint32_t ghost_max_lcs_bytes;       /* O(N) Suffix Automaton LCS vs reference/val shard */
    uint8_t  ghost_sample_utf8[64];     /* Raw speculative bytes produced (first ghost_gen_bytes <= 64) */
    size_t   scache_bytes_w1;           /* ScarBusStateO1 bytes after window 1 */
    size_t   scache_bytes_wN;           /* ScarBusStateO1 bytes after window W */
    size_t   scache_delta_bytes;        /* Invariant: strictly 0 across all W windows! */
    int      zero_copy_verified;        /* 1 on Apple Metal MTLBuffer bytesNoCopy, 0 otherwise */
    uint64_t total_g0_pulses;           /* Dynamic Gate G0 zero-GEMM bypassed pulse count across Pass 1 */
    uint64_t total_s1_pulses;           /* Dynamic Gate S1 (cycle-0 only) pulse count across Pass 1 */
    uint64_t total_s2_pulses;           /* Dynamic Gate S2 (deep multi-cycle) pulse count across Pass 1 */
    uint64_t uscar_query_hits;          /* Dynamic .uscar v2 O(1) query hit count across Pass 1 */
} ScarCanonicalEvalReport;

void scar_canonical_eval_default_config(ScarCanonicalEvalConfig* cfg);

int scar_cpu_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
);

int scar_metal_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
);

int scar_titan_cuda_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_API_H */

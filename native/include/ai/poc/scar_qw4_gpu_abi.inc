/*
 * native/include/scar_qw4_gpu_abi.inc
 *
 * Route-1 PoC (Qwen4-35B-SCache, Paper 2b) Single-Source GPU Dispatch ABI Structs
 * shared identically across C11, C++20, ObjC++ (Apple Metal host), NVIDIA CUDA,
 * and Metal Shading Language (MSL).
 *
 * Strictly isolated from core / codec / titan translation units (Phase 1 DAG).
 * Every struct carries a compile-time size assertion.
 */

#ifndef SCAR_QW4_GPU_ABI_INC
#define SCAR_QW4_GPU_ABI_INC

#include "scar_gpu_abi_structs.inc"

#ifdef __METAL_VERSION__
#define SCAR_ABI_U32 uint
#define SCAR_ABI_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#include <stdint.h>
#define SCAR_ABI_U32 uint32_t
#ifdef __cplusplus
#define SCAR_ABI_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SCAR_ABI_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
#endif

typedef struct ScarGpuMoeRouteParams {
    SCAR_ABI_U32 d_model;
    SCAR_ABI_U32 moe_inter;
    SCAR_ABI_U32 num_experts;
    SCAR_ABI_U32 top_k;            /* <= SCAR_MOE_MAX_TOPK (8) */
    SCAR_ABI_U32 has_shared;       /* 1 iff shared expert included in LayerMoESlab */
    SCAR_ABI_U32 norm_topk_prob;   /* 1 iff top-k weights renormalized to sum 1 */
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
} ScarGpuMoeRouteParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMoeRouteParams) == 32, "ScarGpuMoeRouteParams must be 32 bytes");

typedef struct ScarGpuDeltaNetStepParams {
    SCAR_ABI_U32 d_model;
    SCAR_ABI_U32 num_k_heads;      /* e.g. 16 (dynamic from SCARQW41) */
    SCAR_ABI_U32 num_v_heads;      /* e.g. 32 (dynamic from SCARQW41) */
    SCAR_ABI_U32 k_head_dim;       /* e.g. 128 */
    SCAR_ABI_U32 v_head_dim;       /* e.g. 128 */
    SCAR_ABI_U32 conv_kernel;      /* e.g. 4 */
    SCAR_ABI_U32 conv_pos;         /* circular slot index in [0..conv_kernel-1] */
    SCAR_ABI_U32 batch_size;
    SCAR_ABI_U32 has_norm;         /* 1 iff linear_attn.norm present (2^E RMS, zero eps) */
    SCAR_ABI_U32 has_z_gate;       /* 1 iff in_proj_z present */
    SCAR_ABI_U32 pad_reserved;     /* Must be 0 */
    SCAR_ABI_U32 pad2;
} ScarGpuDeltaNetStepParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuDeltaNetStepParams) == 48, "ScarGpuDeltaNetStepParams must be 48 bytes");

typedef struct ScarGpuEngramFuseParams {
    SCAR_ABI_U32 d_model;          /* 2048 */
    SCAR_ABI_U32 hc_count;         /* 1 or 4 */
    SCAR_ABI_U32 conv_kernel;      /* e.g. 4 */
    SCAR_ABI_U32 conv_pos;         /* circular slot in [0..ring_len-1] */
    SCAR_ABI_U32 e_dim;            /* p_rows = hc_count * d_model (or d_model) */
    SCAR_ABI_U32 batch_size;
    SCAR_ABI_U32 flags;            /* bit0: conv1d, bit1: norm_key, bit2: norm_query, bit3: norm_conv */
    SCAR_ABI_U32 conv_dilation;    /* dilation >= 1 (ngram_size = 3 for Qwen4 PLE) */
} ScarGpuEngramFuseParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuEngramFuseParams) == 32, "ScarGpuEngramFuseParams must be 32 bytes");

typedef struct ScarGpuQw4SampleParams {
    SCAR_ABI_U32 vocab_size;       /* 248320 */
    SCAR_ABI_U32 step_idx;
    float        inv_temp;
    float        vacuum_kappa;
    float        u_qmc;
    float        anti_loop_pen;
    SCAR_ABI_U32 recent_len;       /* Active length of recent_tokens ring (<= 64) */
    SCAR_ABI_U32 flags;            /* Reserved (0) */
    float        cap_gain;         /* Stage 2D-3: m_8 adaptive inverse-temp gain in [0, 4] (0 = off, 0.0-ULP) */
    float        reactive_pen;     /* Stage 2D-3: reactive cycle repulsion penalty (>= 0; 0 = no active cycle) */
    SCAR_ABI_U32 cycle_meta;       /* scar_core_qw4_pack_samp_cycle_meta(recent_pos, cycle_period) */
    SCAR_ABI_U32 loop_next_tok;    /* Predicted next repeating token ID (or SCAR_QW4_VACUUM_TOKEN_SENTINEL) */
} ScarGpuQw4SampleParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuQw4SampleParams) == 48, "ScarGpuQw4SampleParams must be 48 bytes");

/* Pre-indexed per-expert GPU descriptor table entry inside LayerMoESlab or Multi-Pool MoE LRU (80B). */
typedef struct ScarGpuMoeExpertSlot {
    SCAR_ABI_U32           blob_rel_offset; /* 64B-aligned offset of expert SC2DSCAR v2 inside slab/pool[pool_idx] */
    SCAR_ABI_U32           expert_id;
    SCAR_ABI_U32           proj_kind;       /* 0=gate_up, 1=down, 2=sh_gate, 3=sh_up, 4=sh_down */
    SCAR_ABI_U32           pool_idx;        /* 0 in Full ZC / standalone; 0..3 pool buffer index in Multi-Pool LRU */
    ScarGpuBlockGemvParams gemv;
} ScarGpuMoeExpertSlot;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMoeExpertSlot) == 80, "ScarGpuMoeExpertSlot must be 80 bytes");

/* Wave 2D-0: Single-source ScarRingBank descriptor (16B, shared across C11 / C++20 / CUDA / Metal MSL). */
typedef struct ScarQw4RingBankSpec {
    SCAR_ABI_U32 offset;       /* Start slot in flat ring arena [0..ring_len) */
    SCAR_ABI_U32 cap;          /* Slot count (>= SCAR_QW4_MIN_RING_LEN); contiguous disjoint partition */
    SCAR_ABI_U32 policy_flags; /* SCAR_QW4_BANK_* (EPHEMERAL, PROMOTE, ELASTIC, SUPERSEDE, FREEZE_ONCE) */
    SCAR_ABI_U32 pad0;         /* Reserved (must be 0) */
} ScarQw4RingBankSpec;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarQw4RingBankSpec) == 16, "ScarQw4RingBankSpec must be 16 bytes");

/* Route 1 Transplanted QSA -> Sovereign Native GQA SCache MH O(1) GPU step parameters (96B, Wave 2D future-proof). */
typedef struct ScarGpuQw4ScacheParams {
    SCAR_ABI_U32 d_model;          /* d_bus == d_key == d_model (multiple of 64) */
    SCAR_ABI_U32 h_kv_sub;         /* kv_in_dim / sub_d (number of W_fast sub_d x sub_d blocks) */
    SCAR_ABI_U32 q_in_dim;         /* o_proj.cols (e.g. 4096 or D) */
    SCAR_ABI_U32 kv_in_dim;        /* k_proj.rows (e.g. 512 or D) */
    SCAR_ABI_U32 ring_len;         /* Fixed SlidingRing capacity (<= SCAR_QW4_MAX_RING_LEN = 2048) */
    SCAR_ABI_U32 biorth_slots;     /* Fixed per-KV-head BiorthogonalDualWheel capacity (<= SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS) */
    SCAR_ABI_U32 sub_d;            /* W_fast block dim in [1..256] dividing head_dim */
    SCAR_ABI_U32 q_norm_dim;       /* 0 if absent, else head_dim */
    SCAR_ABI_U32 k_norm_dim;       /* 0 if absent, else head_dim */
    SCAR_ABI_U32 has_uscar;        /* bit0=SCAR_QW4_SC_USCAR_BIT_QUERY (compute per-KV/rem queries & qu_D), bit1=SCAR_QW4_SC_USCAR_BIT_DRAIN (record evictions on anchor) */
    SCAR_ABI_U32 head_dim;         /* Validated GQA head_dim in [1..1024] */
    SCAR_ABI_U32 n_q_heads;        /* q_in_dim / head_dim */
    SCAR_ABI_U32 step_idx;         /* Current token step */
    SCAR_ABI_U32 n_kv_heads;       /* kv_in_dim / head_dim (divides n_q_heads) */
    float        sal_decay;        /* Clamped in [0.9, 0.99999] */
    float        surp_thresh;      /* Biorthogonal write threshold */
    SCAR_ABI_U32 so2_phase_dim;    /* Component-5 planar SO(2) dim (0 or multiple of 64, clamped per head) */
    float        so2_base_freq;    /* Component-5 planar SO(2) base frequency (default 1e7) */
    float        ring_beta;        /* SlidingRing Tsallis-1.5 curvature scale (default 0.5) */
    SCAR_ABI_U32 sink_len;         /* Wave L1 pinned attention sink capacity in [0..SCAR_QW4_MAX_SINK_LEN] */
    SCAR_ABI_U32 bank_cfg;         /* scar_core_qw4_pack_bank_cfg(num_banks, write_bank, read_mask, biorth_buckets) */
    SCAR_ABI_U32 bank_ctrl_flags;  /* scar_core_qw4_pack_bank_ctrl(...) | scar_core_qw4_pack_sc_pre_ctrl(...) */
    SCAR_ABI_U32 write_tag;        /* Stage 2D-2 ArtifactRing FNV1a-32 tag (0 in 2D-0..1) */
    SCAR_ABI_U32 hier_block_sz;    /* Reserved (0; retired in Wave 2C / Exp 6; keeps 96B ABI invariant) */
} ScarGpuQw4ScacheParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuQw4ScacheParams) == 96, "ScarGpuQw4ScacheParams must be 96 bytes");

/* Unified Qw4 elementwise / 2^E RMS / C1-gate / residual kernel parameters (32B). */
typedef struct ScarGpuQw4ElemParams {
    SCAR_ABI_U32 dim;
    SCAR_ABI_U32 num_groups;
    SCAR_ABI_U32 group_dim;
    SCAR_ABI_U32 mode;             /* 0=rms_2e, 1=c1_gate_mul, 2=res_add, 3=moe_accum, 4=hc_collapse, 5=scache_finish, 6=hc_contract, 7=qsa_deinterleave, 8=uscar_capture_obs, 9=dn_prep_qk, 10=scache_prep_q_so2, 11=calib_accum, 12=moe_warm_count, 13=raw_act, 14=hc4_contract_rms_2e, 15=res_add_hc_rms_2e */
    SCAR_ABI_U32 aux0;
    SCAR_ABI_U32 aux1;
    float        alpha;
    float        beta;
} ScarGpuQw4ElemParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuQw4ElemParams) == 32, "ScarGpuQw4ElemParams must be 32 bytes");

/* Wave C / 2F-2 / 2J-2: Grouped MoE batched GEMM chunk descriptor (16B: maps 1 TG.y tile to <= SCAR_QW4_SGM_TM (64) tokens on 1 expert). */
typedef struct ScarGpuMoeGemmChunk {
    SCAR_ABI_U32 slot_idx;         /* Expert ID in Full ZC, or local active index in Budgeted MoE LRU wave */
    SCAR_ABI_U32 start_assign;     /* Start offset inside sorted assignments [0..total_assign-1] */
    SCAR_ABI_U32 t_cnt;            /* Number of tokens in this chunk, strictly in [1..SCAR_QW4_SGM_TM] */
    SCAR_ABI_U32 flags;            /* Reserved (0) */
} ScarGpuMoeGemmChunk;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMoeGemmChunk) == 16, "ScarGpuMoeGemmChunk must be 16 bytes");

/* Wave C / 2F-2: Full Zero-Copy GPU-only MoE group sort & indirect dispatch builder parameters (48B). */
typedef struct ScarGpuMoeGroupSortParams {
    SCAR_ABI_U32 batch_size;
    SCAR_ABI_U32 top_k;
    SCAR_ABI_U32 num_experts;
    SCAR_ABI_U32 max_tiles_gu;
    SCAR_ABI_U32 max_scar_gu;
    SCAR_ABI_U32 row_tgs_gu;
    SCAR_ABI_U32 pad0;             /* Reserved (0; retired act_tgs after Wave M5-C1 fused C^1 gate_mul; preserves 48B ABI) */
    SCAR_ABI_U32 max_tiles_dn;
    SCAR_ABI_U32 max_scar_dn;
    SCAR_ABI_U32 row_tgs_dn;
    SCAR_ABI_U32 chunk_tm;         /* 0 -> SCAR_QW4_GEMM_TM (8u); SCAR_QW4_SGM_TM (64u) iff both gu & dn use SGM */
    SCAR_ABI_U32 pad1;
} ScarGpuMoeGroupSortParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMoeGroupSortParams) == 48, "ScarGpuMoeGroupSortParams must be 48 bytes");


#undef SCAR_ABI_STATIC_ASSERT
#undef SCAR_ABI_U32

#endif /* SCAR_QW4_GPU_ABI_INC */

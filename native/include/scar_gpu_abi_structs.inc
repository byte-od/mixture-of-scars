/*
 * native/include/scar_gpu_abi_structs.inc
 *
 * Canonical Single-Source GPU Dispatch & Container ABI Structs shared identically
 * across C11, C++20, ObjC++ (Apple Metal host), NVIDIA CUDA, and Metal Shading Language (MSL).
 *
 * ZERO hand-mirrored ABI struct copies; every struct carries a compile-time size assertion.
 */

#ifndef SCAR_GPU_ABI_STRUCTS_INC
#define SCAR_GPU_ABI_STRUCTS_INC

#ifdef __METAL_VERSION__
#define SCAR_ABI_U16 ushort
#define SCAR_ABI_I32 int
#define SCAR_ABI_U32 uint
#define SCAR_ABI_U64 ulong
#define SCAR_ABI_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SCAR_ABI_U16 uint16_t
#define SCAR_ABI_I32 int32_t
#define SCAR_ABI_U32 uint32_t
#define SCAR_ABI_U64 uint64_t
#ifdef __cplusplus
#define SCAR_ABI_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SCAR_ABI_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
#endif

typedef struct ScarGpuIndirectArgs {
    SCAR_ABI_U32 threadgroupsPerGrid[3];
} ScarGpuIndirectArgs;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuIndirectArgs) == 12, "ScarGpuIndirectArgs must be 12 bytes");

typedef struct ScarGpuFrontendParams {
    SCAR_ABI_U32 B;
    SCAR_ABI_U32 T;
    SCAR_ABI_U32 vocab_size;
    SCAR_ABI_U32 d_form;
    SCAR_ABI_U32 d_world;
    SCAR_ABI_U32 f2_max_patch_bytes;
    float        f2_coalesce_theta;
    float        s1_g0_theta;
    float        s2_surprise_theta;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
    SCAR_ABI_U32 pad2;
} ScarGpuFrontendParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuFrontendParams) == 48, "ScarGpuFrontendParams must be 48 bytes");

typedef struct ScarGpuGemmParams {
    SCAR_ABI_U32 N_max;
    SCAR_ABI_U32 O;
    SCAR_ABI_U32 I;
    SCAR_ABI_U32 r_s;
    float        tau_base;
    float        gamma_scar;
    SCAR_ABI_U32 use_indirect;
    SCAR_ABI_U32 tier_slot; /* 0 = direct N_max, 1 = S12 count, 2 = S2 count, 3 = T_pulsos */
} ScarGpuGemmParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuGemmParams) == 32, "ScarGpuGemmParams must be 32 bytes");

/* Wave 6B: Per-row metadata emitted by 1-TG GEMM pre-stage (FTZ-immune 2^E scale + flags) */
typedef struct ScarGpuGemmPreMeta {
    float        inv_s1;
    float        inv_s2;
    SCAR_ABI_I32 row_e;        /* exact binary exponent E where amax in [2^E, 2^(E+1)) (0 in deadband) */
    SCAR_ABI_U32 flags;        /* SCAR_GEMM_PRE_FLAG_ROW_ZERO | SCAR_GEMM_PRE_FLAG_NEED_2E */
} ScarGpuGemmPreMeta;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuGemmPreMeta) == 16, "ScarGpuGemmPreMeta must be 16 bytes");

typedef struct ScarGpuBusParams {
    SCAR_ABI_U32 B;
    SCAR_ABI_U32 d_form;
    SCAR_ABI_U32 d_world;
    SCAR_ABI_U32 d_bus;
    SCAR_ABI_U32 d_key;
    SCAR_ABI_U32 num_subspaces;
    SCAR_ABI_U32 wy_chunk_size;
    SCAR_ABI_U32 ring_len;
    SCAR_ABI_U32 biorth_slots;
    SCAR_ABI_U32 biorth_buckets;
    SCAR_ABI_U32 has_uscar;
    SCAR_ABI_U32 uscar_num_buckets;
    SCAR_ABI_U32 uscar_max_leaf_cap;
    SCAR_ABI_U32 uscar_num_cartridges;
    SCAR_ABI_U32 uscar_top_m;
    float        s1_g0_theta;
    float        s2_surprise_theta;
    SCAR_ABI_U32 lean_mode;
    SCAR_ABI_U32 enable_proper_time_phase;
    SCAR_ABI_U32 has_behrens_scharf;
    SCAR_ABI_U32 has_tri_compass;
    SCAR_ABI_U32 qkv_rows;
    SCAR_ABI_U32 enable_scache_mh;
    SCAR_ABI_U32 pad2;
} ScarGpuBusParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuBusParams) == 96, "ScarGpuBusParams must be 96 bytes");

typedef struct ScarGpuFlowPrepParams {
    SCAR_ABI_U32 d_cond;
    SCAR_ABI_U32 d_bus;
    SCAR_ABI_U32 out_dim_padded;
    float        tau_val;
    SCAR_ABI_U32 tier_slot; /* 1 = S12, 2 = S2 */
    SCAR_ABI_U32 has_tau4;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
} ScarGpuFlowPrepParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuFlowPrepParams) == 32, "ScarGpuFlowPrepParams must be 32 bytes");

typedef struct ScarGpuCayleyMosParams {
    SCAR_ABI_U32 D;
    SCAR_ABI_U32 d_pole;
    SCAR_ABI_U32 d_partner;
    SCAR_ABI_U32 d_bus;
    SCAR_ABI_U32 base_rank;
    SCAR_ABI_U32 base_active;
    SCAR_ABI_U32 num_mos_experts;
    SCAR_ABI_U32 mos_top_k;
    SCAR_ABI_U32 mos_rank;
    float        dt;
    SCAR_ABI_U32 tier_slot; /* 1 = S12, 2 = S2 */
    SCAR_ABI_U32 has_mos;
} ScarGpuCayleyMosParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuCayleyMosParams) == 48, "ScarGpuCayleyMosParams must be 48 bytes");

typedef struct ScarGpuMixerParams {
    SCAR_ABI_U32 d_target;
    SCAR_ABI_U32 tier_slot;
    float        dt_mix;
    SCAR_ABI_U32 pad0;
} ScarGpuMixerParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMixerParams) == 16, "ScarGpuMixerParams must be 16 bytes");

typedef struct ScarGpuHeadParams {
    SCAR_ABI_U32 B;
    SCAR_ABI_U32 T;
    SCAR_ABI_U32 vocab_size;
    SCAR_ABI_U32 d_form;
    SCAR_ABI_U32 d_world;
    SCAR_ABI_U32 d_bus;
    float        vacuum_kappa;
    SCAR_ABI_U32 pad0;
} ScarGpuHeadParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuHeadParams) == 32, "ScarGpuHeadParams must be 32 bytes");

typedef struct ScarGpuPoint3DParams {
    SCAR_ABI_U32 d_world;
    SCAR_ABI_U32 num_points;
    SCAR_ABI_U32 p0;
    SCAR_ABI_U32 cnt;
    float        tau;
    float        dt;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
} ScarGpuPoint3DParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuPoint3DParams) == 32, "ScarGpuPoint3DParams must be 32 bytes");

typedef struct ScarGpuUscarQueryParams {
    SCAR_ABI_U32 n_rows;
    SCAR_ABI_U32 d_world;
    SCAR_ABI_U32 d_bus;
    SCAR_ABI_U32 uscar_num_buckets;
    SCAR_ABI_U32 uscar_max_leaf_cap;
    SCAR_ABI_U32 uscar_num_cartridges;
    SCAR_ABI_U32 uscar_top_m;
    SCAR_ABI_U32 count_hits;
} ScarGpuUscarQueryParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuUscarQueryParams) == 32, "ScarGpuUscarQueryParams must be 32 bytes");

typedef struct ScarGpuGjCayleyParams {
    SCAR_ABI_U32 n_rows;
    SCAR_ABI_U32 D;
    SCAR_ABI_U32 rb;
    SCAR_ABI_U32 do_cayley;
    float        dt;
    SCAR_ABI_U32 pack_next_cond;
    SCAR_ABI_U32 d_bus;
    SCAR_ABI_U32 next_cond_padded;
} ScarGpuGjCayleyParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuGjCayleyParams) == 32, "ScarGpuGjCayleyParams must be 32 bytes");

typedef struct ScarGpuGhostJumpParams {
    SCAR_ABI_U32 V;
    SCAR_ABI_U32 df;
    SCAR_ABI_U32 dw;
    SCAR_ABI_U32 db;
    SCAR_ABI_U32 dk;
    SCAR_ABI_U32 num_subspaces;
    SCAR_ABI_U32 ring_len;
    SCAR_ABI_U32 biorth_slots;
    SCAR_ABI_U32 prefix_len;
    SCAR_ABI_U32 K_br;
    SCAR_ABI_U32 H_st;
    SCAR_ABI_U32 out_qkv;
    SCAR_ABI_U32 step_idx;       /* 0xFFFFFFFFu = root seed (n_rows=1); 0..H_st-1 = branch step (n_rows=K_br) */
    SCAR_ABI_U32 n_rows;         /* 1 for root seed, K_br for branch steps */
    SCAR_ABI_U32 in_ff_padded;   /* Cycle-0 FLOW_F padded input cols (0 if num_cycles == 0) */
    SCAR_ABI_U32 in_fw_padded;   /* Cycle-0 FLOW_W padded input cols (0 if num_cycles == 0) */
    float        anti_loop_penalty;
    SCAR_ABI_U32 lean_mode;
    SCAR_ABI_U32 has_golden_u;
    SCAR_ABI_U32 has_behrens_scharf;
    SCAR_ABI_U32 has_tri_compass;
    SCAR_ABI_U32 has_uscar;
    SCAR_ABI_U32 has_value_pole;
    SCAR_ABI_U32 has_h_prev;
    SCAR_ABI_U32 has_h_origin;
    SCAR_ABI_U32 enable_proper_time_phase;
    SCAR_ABI_U32 num_cycles;
    SCAR_ABI_U32 rep_tail_byte;  /* non-zero repeat tail byte when prefix_len>=2 && p[-1]==p[-2], else 0 */
    SCAR_ABI_U32 enable_scache_mh;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
    SCAR_ABI_U32 pad2;
} ScarGpuGhostJumpParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuGhostJumpParams) == 128, "ScarGpuGhostJumpParams must be 128 bytes");

typedef struct ScarGpuUScarBucketDir {
    SCAR_ABI_U32 bucket_id;
    SCAR_ABI_U32 leaf_count;
    SCAR_ABI_U32 active_count;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U64 centroid_e8_off;
    SCAR_ABI_U64 poles_block_off;
    SCAR_ABI_U64 dual_poles_off;
    SCAR_ABI_U64 cholesky_l_off;
    SCAR_ABI_U64 self_gain_off;
    SCAR_ABI_U64 reserved;
} ScarGpuUScarBucketDir;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuUScarBucketDir) == 64, "ScarGpuUScarBucketDir must be 64 bytes");

typedef struct ScarGpuUScarMeta {
    SCAR_ABI_U64 cartridge_hash;
    SCAR_ABI_U64 doc_hash;
    SCAR_ABI_U32 bucket_id;
    SCAR_ABI_U16 local_slot;
    SCAR_ABI_U16 r_eff;
    SCAR_ABI_U32 flags;
    float        horizon_kappa;
    SCAR_ABI_U64 pole_off;
    SCAR_ABI_U64 a_off;
    SCAR_ABI_U64 b_off;
    SCAR_ABI_U32 slot_crc32;
    SCAR_ABI_U32 pad1;
} ScarGpuUScarMeta;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuUScarMeta) == 64, "ScarGpuUScarMeta must be 64 bytes");

typedef struct ScarGpuSci2DGatherParams {
    SCAR_ABI_U32 rows;
    SCAR_ABI_U32 cols;
    SCAR_ABI_U32 blocks_per_row;
    SCAR_ABI_U32 codec_mode;
    SCAR_ABI_U32 scar_rank;
    SCAR_ABI_U32 subflags2d;
    SCAR_ABI_U32 num_blocks;
    SCAR_ABI_U32 num_queries;
    SCAR_ABI_U32 deq_offset;
    SCAR_ABI_U32 gamma_offset;
    SCAR_ABI_U32 ta_offset;
    SCAR_ABI_U32 tb_offset;
    SCAR_ABI_U32 codes_offset;
    SCAR_ABI_U32 scales_offset;
    SCAR_ABI_U32 zmask_offset;
    SCAR_ABI_U32 nzero_offset;
    SCAR_ABI_U32 spikes_offset;
    SCAR_ABI_U32 num_spikes;
    SCAR_ABI_U32 zmask_active_cnt;
    SCAR_ABI_U32 nzero_active_cnt;
    SCAR_ABI_U32 dir_words;
    SCAR_ABI_U32 nan_offset;
    SCAR_ABI_U32 nan_active_cnt;
    SCAR_ABI_U32 block_means_offset; /* byte offset to uint16_t[num_blocks] inside scales_offset (0 if !BLOCK_MEAN_F16) */
} ScarGpuSci2DGatherParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuSci2DGatherParams) == 96, "ScarGpuSci2DGatherParams must be 96 bytes");

typedef struct ScarGpuObliqueProjParams {
    SCAR_ABI_U32 dim;
    SCAR_ABI_U32 num_frames;
    SCAR_ABI_U32 eff_rank;
    SCAR_ABI_U32 pad0;
} ScarGpuObliqueProjParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuObliqueProjParams) == 16, "ScarGpuObliqueProjParams must be 16 bytes");

typedef struct ScarGpuSci2DQuantParams {
    SCAR_ABI_U32 num_blocks;
    SCAR_ABI_U32 codec_mode;     /* SCAR_SCI2D_CODEC_D4_VQ4 (0) or SCAR_SCI2D_CODEC_GOSSET_E8 (1) */
    SCAR_ABI_U32 biorthogonal;   /* 1 = 3-candidate tournament + Pass-2 dual-LS refinement */
    SCAR_ABI_U32 has_signs64;    /* 1 = multiply by signs64[64] before FWHT-64 & after post-butterfly */
    SCAR_ABI_U32 has_out_rec;    /* 1 = emit CHG-05 post-butterfly reconstructed blocks [num_blocks*64] */
    SCAR_ABI_U32 emit_g0_mask;   /* 1 = all-zero block emits SCAR_SCI2D_G0_SCALE_SENTINEL (-1.0f) */
    SCAR_ABI_U32 init_by_rms;    /* 1 = RMS init (when biorthogonal == 0) */
    SCAR_ABI_U32 pad0;
} ScarGpuSci2DQuantParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuSci2DQuantParams) == 32, "ScarGpuSci2DQuantParams must be 32 bytes");

typedef struct ScarGpuNdSynthParams {
    SCAR_ABI_U32 d0;
    SCAR_ABI_U32 m_spatial;
    SCAR_ABI_U32 k_spec;
    SCAR_ABI_U32 flags;             /* SCAR_ND_FLAG_* */
    SCAR_ABI_U32 u_spec_offset;     /* byte offset inside SCARNDv1 blob */
    SCAR_ABI_U32 zfiber_offset;     /* byte offset inside SCARNDv1 blob (0 if !ZERO_FIBER) */
    SCAR_ABI_U32 spikes3d_offset;   /* byte offset inside SCARNDv1 blob (0 if !HAS_SPIKES3D) */
    SCAR_ABI_U32 num_3d_spikes;
    SCAR_ABI_U32 nan_fiber_offset;  /* byte offset inside SCARNDv1 blob (0 if !NAN_FIBER) */
    SCAR_ABI_U32 nan_popcnt_offset; /* byte offset inside SCARNDv1 blob (0 if !POPCNT_NANMASK) */
    SCAR_ABI_U32 nan_dir_words;     /* POPCNT directory word count (0 if !POPCNT_NANMASK) */
    SCAR_ABI_U32 nan_active_cnt;    /* POPCNT active 64-voxel blocks (0 if !POPCNT_NANMASK) */
} ScarGpuNdSynthParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuNdSynthParams) == 48, "ScarGpuNdSynthParams must be 48 bytes");

typedef struct ScarGpuNdProjParams {
    SCAR_ABI_U32 d0;
    SCAR_ABI_U32 m_spatial;
    SCAR_ABI_U32 k_spec;
    SCAR_ABI_U32 pad0;
} ScarGpuNdProjParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuNdProjParams) == 16, "ScarGpuNdProjParams must be 16 bytes");

typedef struct ScarGpuNd3DSpike {
    SCAR_ABI_U32 flat_idx;
    SCAR_ABI_U32 exact_bits;
} ScarGpuNd3DSpike;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuNd3DSpike) == 8, "ScarGpuNd3DSpike must be 8 bytes");

typedef struct ScarGpuZarrPatchEntryU64 {
    SCAR_ABI_U32 elem_idx;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U64 payload_u64;
} ScarGpuZarrPatchEntryU64;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuZarrPatchEntryU64) == 16, "ScarGpuZarrPatchEntryU64 must be 16 bytes");

typedef struct ScarGpuSzr6UnpackParams {
    SCAR_ABI_U32 numel;           /* Logical elements (<= 0x7FFFFFFFu) */
    SCAR_ABI_U32 dtype_u32;       /* SCAR_ZARR_DT_* (0..13) */
    SCAR_ABI_U32 zflags;          /* SCAR_ZND_FLAG_* */
    SCAR_ABI_U32 dst_big_endian;  /* 1 iff output requires big-endian scalar bytes */
    SCAR_ABI_I32 f64_exp2_val;    /* Power-of-two exponent [-1075..1024] when F64_EXP2E set */
    SCAR_ABI_U32 num_patches;     /* Count of ScarZarrPatchEntryU64 entries */
    SCAR_ABI_U32 patch_offset;    /* 64B-aligned byte offset of patch table in SZR6 v2 blob */
    SCAR_ABI_U32 raw_pay_offset;  /* 64B-aligned byte offset of raw chunk payload in SZR6 v2 blob */
} ScarGpuSzr6UnpackParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuSzr6UnpackParams) == 32, "ScarGpuSzr6UnpackParams must be 32 bytes");

/* Round P5: Single-source SC2DSCAR v2 & SCARNDv1 GPU encode ABI structs (C11, C++20, CUDA & Metal MSL) */
typedef struct ScarGpuSci2DEncPrepParams {
    SCAR_ABI_U32 rows;
    SCAR_ABI_U32 cols;
    SCAR_ABI_U32 blocks_per_row;
    SCAR_ABI_U32 preserve_exact_zeros; /* 0 = off, 1 = on/auto (Option B coastal) */
    SCAR_ABI_U32 num_blocks;
    SCAR_ABI_U32 col_first;            /* 0 = row-first Ruiz, 1 = col-first (>35-decade col spread) */
    SCAR_ABI_U32 allow_block_mean;     /* 1 = enable Q8 auto-gated BLOCK_MEAN_F16 (0 when exact_lossless) */
    SCAR_ABI_U32 pad1;
} ScarGpuSci2DEncPrepParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuSci2DEncPrepParams) == 32, "ScarGpuSci2DEncPrepParams must be 32 bytes");

typedef struct ScarGpuSci2DEncRecParams {
    SCAR_ABI_U32 rows;
    SCAR_ABI_U32 cols;
    SCAR_ABI_U32 blocks_per_row;
    SCAR_ABI_U32 eff_rank;
    SCAR_ABI_U32 num_blocks;
    SCAR_ABI_U32 codec_mode; /* 0 = D4_VQ4, 1 = GOSSET_E8 */
    SCAR_ABI_U32 pad1;
    SCAR_ABI_U32 pad2;
} ScarGpuSci2DEncRecParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuSci2DEncRecParams) == 32, "ScarGpuSci2DEncRecParams must be 32 bytes");

typedef struct ScarGpuNdGramParams {
    SCAR_ABI_U32 d0;
    SCAR_ABI_U32 m_spatial;
    SCAR_ABI_U32 step_m;
    SCAR_ABI_U32 has_zfiber;
    SCAR_ABI_U32 gs1_bits;
    SCAR_ABI_U32 gs2_bits;
    SCAR_ABI_U32 pad0;
    SCAR_ABI_U32 pad1;
} ScarGpuNdGramParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuNdGramParams) == 32, "ScarGpuNdGramParams must be 32 bytes");

/* Route 1 (Qwen4-35B-SCache): Single-source extended Block-GEMV, GPU-only MoE Top-8,
 * inherited DeltaNet step, Engram L1 fuse & Tsallis-1.5 QMC sampler GPU ABI structs. */
typedef struct ScarGpuBlockGemvParams {
    SCAR_ABI_U32 rows;
    SCAR_ABI_U32 cols;
    SCAR_ABI_U32 blocks_per_row;   /* padded_cols == blocks_per_row << 6 */
    SCAR_ABI_U32 codec_mode;       /* 0=D4_VQ4, 1=GOSSET_E8, 2=INT4_BLK64, 3=TWISTED_DUAL_E8, 4=RACE4_TWISTED_E8, 5=TWISTED_TRIPLE_E8, 6=JOINT_RACE4_E8, 7=E8H_12B, 8=HOLO4_E8H_14B, 9=E8H_14B_PURE */
    SCAR_ABI_U32 subflags2d;       /* SCAR_SCI2D_SUBFLAG_* */
    SCAR_ABI_U32 scar_rank;        /* 0..64 */
    SCAR_ABI_U32 fwht_width;       /* 64, 512, or 1024 */
    SCAR_ABI_U32 num_col_spikes;   /* K (0 if !COL_SPIKE_FP16) */
    SCAR_ABI_U32 deq_offset;
    SCAR_ABI_U32 codes_offset;
    SCAR_ABI_U32 shells_offset;    /* 0 if !has_aux_u16 (E8-MS shells_u16, RACE4/JOINT_RACE4/HOLO4_E8H rot_sel_u16, or E8H_14B_PURE oi_hi2_u16) */
    SCAR_ABI_U32 scales_offset;
    SCAR_ABI_U32 gamma_offset;     /* 0 if scar_rank == 0 */
    SCAR_ABI_U32 ta_offset;
    SCAR_ABI_U32 tb_offset;
    SCAR_ABI_U32 spikes_offset;
} ScarGpuBlockGemvParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuBlockGemvParams) == 64, "ScarGpuBlockGemvParams must be 64 bytes");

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
    SCAR_ABI_U32 sub_d;            /* W_fast block dim in [1..64] dividing head_dim */
    SCAR_ABI_U32 q_norm_dim;       /* 0 if absent, else head_dim */
    SCAR_ABI_U32 k_norm_dim;       /* 0 if absent, else head_dim */
    SCAR_ABI_U32 has_uscar;        /* bit0=SCAR_QW4_SC_USCAR_BIT_QUERY (compute qu_D & query), bit1=SCAR_QW4_SC_USCAR_BIT_DRAIN (record evictions on anchor) */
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
    SCAR_ABI_U32 hier_block_sz;    /* Stage 2D-4 MasterCtrlRing sealed block size (0 in 2D-0..3) */
} ScarGpuQw4ScacheParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuQw4ScacheParams) == 96, "ScarGpuQw4ScacheParams must be 96 bytes");

/* Unified Qw4 elementwise / 2^E RMS / C1-gate / residual kernel parameters (32B). */
typedef struct ScarGpuQw4ElemParams {
    SCAR_ABI_U32 dim;
    SCAR_ABI_U32 num_groups;
    SCAR_ABI_U32 group_dim;
    SCAR_ABI_U32 mode;             /* 0=rms_2e, 1=c1_gate_mul, 2=res_add, 3=moe_accum, 4=hc_collapse, 5=scache_finish, 6=hc_contract, 7=qsa_deinterleave, 8=uscar_capture_obs, 9=dn_prep_qk, 10=scache_prep_q_so2, 11=calib_accum, 12=moe_warm_count, 13=raw_act */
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
    SCAR_ABI_U32 act_tgs;
    SCAR_ABI_U32 max_tiles_dn;
    SCAR_ABI_U32 max_scar_dn;
    SCAR_ABI_U32 row_tgs_dn;
    SCAR_ABI_U32 chunk_tm;         /* 0 -> SCAR_QW4_GEMM_TM (8u); SCAR_QW4_SGM_TM (64u) iff both gu & dn use SGM */
    SCAR_ABI_U32 pad1;
} ScarGpuMoeGroupSortParams;
SCAR_ABI_STATIC_ASSERT(sizeof(ScarGpuMoeGroupSortParams) == 48, "ScarGpuMoeGroupSortParams must be 48 bytes");

#undef SCAR_ABI_STATIC_ASSERT
#undef SCAR_ABI_U64
#undef SCAR_ABI_U32
#undef SCAR_ABI_I32
#undef SCAR_ABI_U16

#endif /* SCAR_GPU_ABI_STRUCTS_INC */

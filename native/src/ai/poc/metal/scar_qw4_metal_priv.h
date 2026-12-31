/*
 * native/src/ai/poc/metal/scar_qw4_metal_priv.h
 *
 * Strictly internal ObjC++ private header shared ONLY between:
 *   - native/src/ai/poc/metal/scar_qw4_metal.mm          (Full-ZC v2/v3 engine + embed_host_pread)
 *   - native/src/ai/poc/v1/scar_qw4_metal_lru_v1.mm      (Legacy Wave-LRU S3-FIFO + Slab-Stream; SCAR_ENABLE_V1=1)
 *   - native/src/ai/poc/metal/scar_qw4_metal_lru_stub.mm (Fail-closed stub; SCAR_ENABLE_V1=0 default)
 *
 * Excluded from native/include/ and SCAR_PUBLIC_HEADERS; all cross-TU helpers use hidden visibility.
 */

#ifndef SCAR_QW4_METAL_PRIV_H
#define SCAR_QW4_METAL_PRIV_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "scar_qw4_internal.h"
#include "scar_metal_loader.h"

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

struct SCAR_MTL_INTERNAL Qw4MtlRawSlot {
    bool          present = false;
    id<MTLBuffer> buf     = nil;
    NSUInteger    rel_off = 0u;
    uint32_t      rows    = 0u;
    uint32_t      cols    = 0u;

    void clear() {
        present = false;
        buf     = nil;
        rel_off = 0u;
        rows    = 0u;
        cols    = 0u;
    }
};

struct SCAR_MTL_INTERNAL Qw4MtlMatSlot {
    bool                   present    = false;
    bool                   is_raw_f16 = false;
    id<MTLBuffer>          buf        = nil;
    NSUInteger             rel_off    = 0u;
    ScarGpuBlockGemvParams gp         = {};
    uint32_t               rows       = 0u;
    uint32_t               cols       = 0u;

    Qw4MtlRawSlot as_raw_slot() const {
        Qw4MtlRawSlot rw;
        rw.present = present;
        rw.buf     = buf;
        rw.rel_off = rel_off;
        rw.rows    = rows;
        rw.cols    = cols;
        return rw;
    }

    void clear() {
        present    = false;
        is_raw_f16 = false;
        buf        = nil;
        rel_off    = 0u;
        memset(&gp, 0, sizeof(gp));
        rows = 0u;
        cols = 0u;
    }
};

struct SCAR_MTL_INTERNAL Qw4MtlLayer {
    bool     has_deltanet = false;
    bool     has_scache   = false;
    bool     has_hc       = false;
    bool     has_ple      = false;
    bool     has_moe      = false;

    /* Norms & Hyper-Connections (down/up accept RAW_FP16 or SC2D_BLOB) */
    Qw4MtlRawSlot input_norm;
    Qw4MtlRawSlot post_attn_norm;
    Qw4MtlRawSlot hc_attn_norm, hc_attn_inject;
    Qw4MtlMatSlot hc_attn_down, hc_attn_up;
    Qw4MtlRawSlot hc_mlp_norm,  hc_mlp_inject;
    Qw4MtlMatSlot hc_mlp_down,  hc_mlp_up;

    /* DeltaNet */
    Qw4MtlMatSlot dn_in_qkv, dn_in_z, dn_in_a, dn_in_b, dn_out_proj;
    Qw4MtlRawSlot dn_conv1d, dn_a_log, dn_dt_bias, dn_norm;
    uint32_t dn_num_k_heads = 0u;
    uint32_t dn_num_v_heads = 0u;
    uint32_t dn_k_dim       = 0u;
    uint32_t dn_v_dim       = 0u;
    uint32_t dn_conv_k      = 0u;
    uint32_t dn_qkv_total   = 0u;

    /* Transplanted QSA -> Sovereign Native GQA SCache MH O(1) */
    Qw4MtlMatSlot qsa_q, qsa_k, qsa_v, qsa_o;
    Qw4MtlRawSlot qsa_q_norm, qsa_k_norm;
    uint32_t qsa_o_in     = 0u;
    uint32_t qsa_kv_out   = 0u;
    uint32_t qsa_has_gate = 0u;
    uint32_t qsa_hd       = 0u;
    uint32_t qsa_n_q      = 0u;
    uint32_t qsa_n_kv     = 0u;
    uint32_t qsa_sub_d    = 0u;
    uint32_t qsa_h_kv_sub = 0u;

    /* MoE */
    struct SCAR_MTL_INTERNAL Qw4MoeLruExpertMeta {
        size_t               gu_file_off = 0u;
        size_t               dn_file_off = 0u;
        uint32_t             gu_byte_len = 0u;
        uint32_t             dn_byte_len = 0u;
        bool                 validated   = false;
        ScarGpuMoeExpertSlot gu_slot     = {};
        ScarGpuMoeExpertSlot dn_slot     = {};
    };
    Qw4MtlRawSlot moe_gate, moe_shared_gate;
    bool          moe_slab_present    = false;
    size_t        moe_slab_file_off   = 0u;
    uint32_t      moe_slab_byte_len   = 0u;
    bool          moe_all_validated   = false;
    id<MTLBuffer> moe_slab_buf        = nil;
    NSUInteger    moe_slab_rel_off    = 0u;
    id<MTLBuffer> moe_slots_buf       = nil; /* Full ZC: ScarGpuMoeExpertSlot[2*E] */
    Qw4MtlMatSlot moe_sh_mats[3];            /* Unified shared expert (gate, up, down) ZC in BOTH modes */
    std::vector<Qw4MoeLruExpertMeta> moe_lru_experts; /* Legacy v1 LRU Mode: validated CPU metadata for E routed experts */
    uint32_t      moe_num_experts     = 0u;
    uint32_t      moe_has_shared      = 0u;
    uint32_t      moe_inter           = 0u;
    uint32_t      moe_sh_inter        = 0u;
    uint32_t      moe_max_tiles_gu    = 1u;
    uint32_t      moe_max_tiles_dn    = 1u;
    uint32_t      moe_max_scar_gu     = 0u;
    uint32_t      moe_max_scar_dn     = 0u;
    bool          moe_any_spikes_gu   = false;
    bool          moe_any_spikes_dn   = false;
    bool          moe_all_blk64_gu    = true;
    bool          moe_all_blk64_dn    = true;
    bool          moe_all_i4_sgm      = true;
    bool          moe_any_needs_x_col = false;
    uint8_t       moe_fast_mask_gu    = 0u;
    uint8_t       moe_fast_mask_dn    = 0u;

    /* PLE / Engram (Layer 1) */
    Qw4MtlMatSlot ple_key_proj, ple_value_proj;
    Qw4MtlRawSlot ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    uint32_t      ple_conv_k        = 0u;
    uint32_t      ple_conv_dil      = 1u;
    uint32_t      ple_conv_ring_len = 0u;

    /* Strictly O(1) Per-Layer Persistent GPU State Buffers */
    id<MTLBuffer> dn_conv_ring = nil;
    uint32_t      dn_conv_pos  = 0u;
    id<MTLBuffer> dn_state_s   = nil;

    id<MTLBuffer> sc_w_fast          = nil;
    id<MTLBuffer> sc_ring_k          = nil;
    id<MTLBuffer> sc_ring_v          = nil;
    id<MTLBuffer> sc_ring_attn_q15   = nil; /* uint32_t[n_kv * ring_len + aux] */
    id<MTLBuffer> sc_sink_k          = nil; /* float[sink_len * kv_out] (nil when sink_len == 0) */
    id<MTLBuffer> sc_sink_v          = nil; /* float[sink_len * kv_out] (nil when sink_len == 0) */
    id<MTLBuffer> sc_biorth_k        = nil; /* float/f16[n_kv * biorth_slots * hd] */
    id<MTLBuffer> sc_biorth_v        = nil; /* float/f16[n_kv * biorth_slots * hd] */
    id<MTLBuffer> sc_biorth_knorm    = nil; /* uint32_t[n_kv * biorth_slots] (+ bkvexp if BIORTH_FP16) */
    id<MTLBuffer> sc_biorth_sal      = nil; /* float[n_kv * biorth_slots] */
    id<MTLBuffer> sc_biorth_birth    = nil; /* uint32_t[n_kv * biorth_slots] */
    id<MTLBuffer> sc_biorth_u_loo    = nil; /* float[n_kv * biorth_slots] */
    id<MTLBuffer> sc_biorth_attn_q15 = nil; /* uint32_t[n_kv * biorth_slots] */
    id<MTLBuffer> sc_meta_buf        = nil; /* uint32_t[8 + 2*n_kv*kb + ...] */
    id<MTLBuffer> sc_drain_buf       = nil; /* anchor-only float[n_kv * CAP * (2*hd + 2)] Zero-Sync Biorth drain ring */
    id<MTLBuffer> sc_drain_meta      = nil; /* anchor-only uint32_t[n_kv] saturating drain counts */

    id<MTLBuffer> ple_conv_ring = nil;
    uint32_t      ple_conv_pos  = 0u;

    void clear_buffers() {
        input_norm.clear(); post_attn_norm.clear();
        hc_attn_norm.clear(); hc_attn_down.clear(); hc_attn_up.clear(); hc_attn_inject.clear();
        hc_mlp_norm.clear(); hc_mlp_down.clear(); hc_mlp_up.clear(); hc_mlp_inject.clear();
        dn_in_qkv.clear(); dn_in_z.clear(); dn_in_a.clear(); dn_in_b.clear(); dn_out_proj.clear();
        dn_conv1d.clear(); dn_a_log.clear(); dn_dt_bias.clear(); dn_norm.clear();
        qsa_q.clear(); qsa_k.clear(); qsa_v.clear(); qsa_o.clear();
        qsa_q_norm.clear(); qsa_k_norm.clear();
        moe_gate.clear(); moe_shared_gate.clear();
        moe_slab_present = false;
        moe_slab_file_off = 0u; moe_slab_byte_len = 0u; moe_all_validated = false;
        moe_slab_buf = nil; moe_slots_buf = nil;
        moe_sh_mats[0].clear(); moe_sh_mats[1].clear(); moe_sh_mats[2].clear();
        moe_lru_experts.clear();
        ple_key_proj.clear(); ple_value_proj.clear();
        ple_conv1d.clear(); ple_norm_key.clear(); ple_norm_query.clear(); ple_norm_conv.clear();
        dn_conv_ring = nil; dn_state_s = nil;
        sc_w_fast = nil; sc_ring_k = nil; sc_ring_v = nil; sc_ring_attn_q15 = nil;
        sc_sink_k = nil; sc_sink_v = nil;
        sc_biorth_k = nil; sc_biorth_v = nil; sc_biorth_knorm = nil;
        sc_biorth_sal = nil; sc_biorth_birth = nil; sc_biorth_u_loo = nil; sc_biorth_attn_q15 = nil;
        sc_meta_buf = nil;
        sc_drain_buf = nil;
        sc_drain_meta = nil;
        ple_conv_ring = nil;
    }
};

/* Opaque legacy v1 Wave-LRU S3-FIFO + Slab-Stream + MTLSharedEvent state (defined ONLY in v1/scar_qw4_metal_lru_v1.mm). */
struct SCAR_MTL_INTERNAL Qw4MtlLruState;

/* Transient ARC-safe command-buffer state threaded through prefill & spec-verify encoders. */
struct SCAR_MTL_INTERNAL Qw4PrefillCbState {
    id<MTLCommandBuffer>         cmd              = nil;
    id<MTLComputeCommandEncoder> enc              = nil;
    id<MTLCommandBuffer>         prev_done        = nil;
    id<MTLCommandBuffer>         in_flight_cmd    = nil;
    id<MTLCommandBuffer>         hit_cmd          = nil;
    bool                         committed_any_cb = false;
};

struct SCAR_MTL_INTERNAL ScarQw4MetalEngine {
    ScarQw4EngineConfig   cfg  = {};
    ScarQw4ModelInfo      info = {};

    id<MTLDevice>         device = nil;
    id<MTLCommandQueue>   queue  = nil;
    id<MTLLibrary>        lib    = nil;

    /* Compute pipelines */
    id<MTLComputePipelineState> pso_embed                = nil;
    id<MTLComputePipelineState> pso_raw_f16_embed        = nil;
    id<MTLComputePipelineState> pso_prep_tiles           = nil;
    id<MTLComputePipelineState> pso_prep_tiles_blk64     = nil;
    id<MTLComputePipelineState> pso_prep_scar            = nil;
    id<MTLComputePipelineState> pso_hc_raw_act_prep      = nil;
    id<MTLComputePipelineState> pso_block_gemv           = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4        = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_scar   = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_scar_b4 = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_wide   = nil;
    id<MTLComputePipelineState> pso_block_gemv_e8h       = nil;
    id<MTLComputePipelineState> pso_block_gemv_jrace4    = nil;
    id<MTLComputePipelineState> pso_block_gemm           = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_small_b      = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_scar_small_b = nil;
    id<MTLComputePipelineState> pso_block_gemm_e8h_small_b     = nil;
    id<MTLComputePipelineState> pso_block_gemm_jrace4_small_b  = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_sgm      = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_sgm_base = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv         = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv_1tg_row = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemm         = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemm_sgm     = nil;
    bool                        supports_sgm             = false;
    id<MTLComputePipelineState> pso_moe_route            = nil;
    id<MTLComputePipelineState> pso_moe_group_sort       = nil;
    id<MTLComputePipelineState> pso_dn_conv              = nil;
    id<MTLComputePipelineState> pso_dn_conv_recur        = nil;
    id<MTLComputePipelineState> pso_dn_recur_batch       = nil;
    id<MTLComputePipelineState> pso_scache_update        = nil;
    id<MTLComputePipelineState> pso_scache_wfast_rows    = nil;
    id<MTLComputePipelineState> pso_scache_wfast_surp    = nil;
    id<MTLComputePipelineState> pso_scache_biorth        = nil;
    id<MTLComputePipelineState> pso_scache_score_precomp = nil;
    id<MTLComputePipelineState> pso_scache_recall           = nil;
    id<MTLComputePipelineState> pso_scache_recall_chunk     = nil;
    id<MTLComputePipelineState> pso_scache_spec_q15_commit  = nil;
    id<MTLComputePipelineState> pso_engram_fuse          = nil;
    id<MTLComputePipelineState> pso_elem_op              = nil;
    id<MTLComputePipelineState> pso_sample_s1            = nil;
    id<MTLComputePipelineState> pso_sample_s2            = nil;
    id<MTLComputePipelineState> pso_sample_s3            = nil;
    id<MTLComputePipelineState> pso_uscar_query          = nil;

    /* Zero-Copy weight & optional .uscar v2 files */
    ScarMetalZeroCopyFile qw4_zc;
    ScarQw4View           qw4_view = {};

    bool                  has_engram = false;
    bool                  any_ple    = false;
    ScarEngramReader      eng_reader = SCAR_ENGRAM_READER_INIT;

    bool                  has_bpe  = false;
    ScarMmapView          bpe_mm   = SCAR_MMAP_VIEW_INIT;
    ScarBpeView           bpe_view = {};

    bool                  has_uscar               = false;
    ScarMmapView          uscar_rw_mm             = SCAR_MMAP_VIEW_INIT;
    size_t                uscar_aligned_len       = 0u;
    UScarHeaderV2         uscar_hdr               = {};
    uint32_t              uscar_active_cartridges = 0u;
    uint32_t              uscar_meta_crc32        = 0u;
    id<MTLBuffer>         uscar_buf               = nil;
    uint32_t              uscar_anchor_layer      = UINT32_MAX;
    uint32_t              uscar_drain_rr_idx      = 0u;
    /* Transient Online-RRR capture buffer (nil outside scar_qw4_metal_uscar_remember_tokens) */
    id<MTLBuffer>         d_cap_qy                = nil;
    uint32_t              cap_max_obs             = 0u;
    uint32_t              cap_cur_obs             = 0u;
    uint32_t              cap_stride_tokens       = 1u;
    uint32_t              cap_step_counter        = 0u;
    /* Transient empirical calibration 2^E accumulators (nil outside scar_qw4_metal_collect_calib_stats; 0 B in state_bytes) */
    id<MTLBuffer>         d_cal_gu_me             = nil;
    id<MTLBuffer>         d_cal_exp_me            = nil;

    /* Constant canonical LUTs uploaded once */
    id<MTLBuffer>         d_e8_lut    = nil;
    id<MTLBuffer>         d_d4_lut    = nil;
    id<MTLBuffer>         d_e8h10_lut = nil;
    id<MTLBuffer>         d_signs64         = nil;
    id<MTLBuffer>         d_dummy           = nil;
    id<MTLBuffer>         d_gemv_repair_ind = nil; /* 16 x 16B disjoint indirect repair slots for concurrent B=1 fast GEMV */

    /* Global model tensors */
    Qw4MtlMatSlot         embed_tokens;
    bool                  embed_host_pread  = false; /* Apex Backbone (Full-ZC & LRU): streamed RAW_FP16 embed via pread (0 B wired RAM) */
    size_t                embed_file_off    = 0u;
    uint8_t*              embed_pread_stage = nullptr;
    size_t                embed_pread_cap   = 0u;
    std::vector<uint32_t> embed_dedup_order;
    Qw4MtlRawSlot         final_norm;
    Qw4MtlRawSlot         final_hc_norm;
    Qw4MtlMatSlot         final_hc_down;
    Qw4MtlMatSlot         final_hc_up;
    bool                  has_final_hc     = false;
    Qw4MtlMatSlot         lm_head;
    std::vector<Qw4MtlLayer> layers;

    /* Strictly O(1) persistent global state */
    id<MTLBuffer>         d_h_state       = nil;
    id<MTLBuffer>         d_recent_tokens = nil;
    uint32_t              recent_pos      = 0u;
    uint32_t              recent_len      = 0u;
    uint32_t              ple_tok_hist[3] = {0u, 0u, 0u};
    uint32_t              bank_write_tags[SCAR_QW4_MAX_RING_BANKS] = {};
    uint64_t              step_idx         = 0ULL;
    uint64_t              state_bytes      = 0ULL;
    uint64_t              init_state_bytes = 0ULL;
    bool                  state_poisoned   = false;

    /* Dedicated F_NOCACHE fd (shared by Full-ZC embed_host_pread & legacy v1 Wave-LRU) + opaque v1 LRU state */
    int                   moe_io_fd               = -1;
    bool                  moe_lru_enabled         = false;
    bool                  moe_direct_io_active    = false;
    bool                  moe_slab_stream_enabled = false;
    Qw4MtlLruState*       lru                     = nullptr;
    std::vector<uint32_t> ple_step_hist_buf;

    /* Pre-allocated fixed GPU scratch (ZERO per-token/per-prefill allocations!) */
    uint32_t              prefill_super_batch     = SCAR_QW4_PREFILL_MAX_BATCH;
    uint32_t              moe_group_max_batch     = SCAR_QW4_PREFILL_MAX_BATCH;
    uint32_t              moe_group_max_assign    = SCAR_QW4_MOE_MAX_ASSIGN;
    uint32_t              gemv_scratch_stride     = 0u;
    uint32_t              gemv_tile_stride        = 0u;
    uint32_t              moe_gemm_scratch_stride = 0u;
    uint32_t              moe_gemm_tile_stride    = 0u;
    size_t                x_col_buf_bytes         = 0u;
    bool                  x_col_full_moe          = false;
    uint32_t              prep_tg_64              = 64u;
    uint32_t              prep_tg_256             = 256u;
    id<MTLBuffer>         d_batch_h_state   = nil;
    id<MTLBuffer>         d_batch_token_ids = nil;
    id<MTLBuffer>         d_x_col_m   = nil;
    id<MTLBuffer>         d_x_col_e   = nil;
    id<MTLBuffer>         d_x_rot     = nil;
    id<MTLBuffer>         d_tile_e    = nil;
    id<MTLBuffer>         d_z_scar    = nil;
    id<MTLBuffer>         d_z_e       = nil;

    id<MTLBuffer>         d_x_in          = nil;
    id<MTLBuffer>         d_x_norm        = nil;
    id<MTLBuffer>         d_sub_out       = nil;
    id<MTLBuffer>         d_h_tmp         = nil;
    id<MTLBuffer>         d_hc_inj        = nil;
    id<MTLBuffer>         d_work_a        = nil;
    id<MTLBuffer>         d_work_b        = nil;
    id<MTLBuffer>         d_work_c        = nil;
    id<MTLBuffer>         d_work_d        = nil;
    id<MTLBuffer>         d_work_e        = nil;
    id<MTLBuffer>         d_work_sc       = nil;
    id<MTLBuffer>         d_sc_intra_q15  = nil;
    id<MTLBuffer>         d_sc_pre_scores = nil;
    id<MTLBuffer>         d_sc_dirty_log  = nil;
    id<MTLBuffer>         d_uscar_q       = nil;
    id<MTLBuffer>         d_uscar_tmp     = nil;
    id<MTLBuffer>         d_uscar_hits    = nil;
    id<MTLBuffer>         d_engram_cat    = nil;

    id<MTLBuffer>         d_moe_scores        = nil;
    id<MTLBuffer>         d_moe_topk_ids      = nil;
    id<MTLBuffer>         d_moe_topk_w        = nil;
    id<MTLBuffer>         d_moe_sh_gate       = nil;
    id<MTLBuffer>         d_moe_gu            = nil;
    id<MTLBuffer>         d_moe_exp_out       = nil;
    id<MTLBuffer>         d_moe_sh_out        = nil;
    id<MTLBuffer>         d_moe_chunks[2]     = {nil, nil};
    id<MTLBuffer>         d_moe_assign_eid[2] = {nil, nil};
    id<MTLBuffer>         d_moe_assign_tok[2] = {nil, nil};
    id<MTLBuffer>         d_moe_assign_dst[2] = {nil, nil};
    id<MTLBuffer>         d_moe_meta[2]       = {nil, nil};
    id<MTLBuffer>         d_moe_indirect      = nil;

    /* Lazy Zero-SCache-Clone GPU-Shadow Speculative Arena (0 B when unused, strictly scratch => delta_bytes == 0) */
    struct SCAR_MTL_INTERNAL Qw4MtlSpecArena {
        bool                    initialized = false;
        std::vector<NSUInteger> dn_state_off;
        std::vector<NSUInteger> dn_conv_off;
        std::vector<NSUInteger> dn_qkv_off;
        std::vector<NSUInteger> dn_a_off;
        std::vector<NSUInteger> dn_b_off;
        std::vector<NSUInteger> sc_k_off;
        std::vector<NSUInteger> sc_v_off;
        std::vector<NSUInteger> sc_q15_off;
        std::vector<NSUInteger> ple_conv_off;
        std::vector<NSUInteger> ple_k_off;
        id<MTLBuffer>           d_dn_state_shadow    = nil;
        id<MTLBuffer>           d_dn_conv_shadow     = nil;
        id<MTLBuffer>           d_dn_qkv_stash       = nil;
        id<MTLBuffer>           d_dn_a_stash         = nil;
        id<MTLBuffer>           d_dn_b_stash         = nil;
        id<MTLBuffer>           d_sc_k_stash         = nil;
        id<MTLBuffer>           d_sc_v_stash         = nil;
        id<MTLBuffer>           d_spec_q15_stash     = nil;
        id<MTLBuffer>           d_ple_conv_shadow    = nil;
        id<MTLBuffer>           d_ple_k_stash        = nil;
        id<MTLBuffer>           d_spec_logits        = nil;
        id<MTLBuffer>           d_spec_recent_tokens = nil;
        id<MTLBuffer>           d_spec_sample_meta   = nil;
        void clear() {
            d_dn_state_shadow = nil; d_dn_conv_shadow = nil;
            d_dn_qkv_stash = nil; d_dn_a_stash = nil; d_dn_b_stash = nil;
            d_sc_k_stash = nil; d_sc_v_stash = nil; d_spec_q15_stash = nil;
            d_ple_conv_shadow = nil; d_ple_k_stash = nil;
            d_spec_logits = nil; d_spec_recent_tokens = nil; d_spec_sample_meta = nil;
            dn_state_off.clear(); dn_conv_off.clear(); dn_qkv_off.clear(); dn_a_off.clear(); dn_b_off.clear();
            sc_k_off.clear(); sc_v_off.clear(); sc_q15_off.clear(); ple_conv_off.clear(); ple_k_off.clear();
            initialized = false;
        }
    } spec_arena;

    id<MTLBuffer>         d_logits        = nil;
    id<MTLBuffer>         d_logits_work   = nil;
    id<MTLBuffer>         d_probs_work    = nil;
    id<MTLBuffer>         d_sample_meta   = nil;
    id<MTLBuffer>         d_samp_tg_fin   = nil;
    id<MTLBuffer>         d_samp_tg_zmax  = nil;
    id<MTLBuffer>         d_samp_tg_top8  = nil;
    id<MTLBuffer>         d_samp_tg_t8cnt = nil;
    id<MTLBuffer>         d_samp_cand_cnt = nil;
    id<MTLBuffer>         d_samp_cand_idx = nil;
    id<MTLBuffer>         d_samp_cand_val = nil;
};

/* Inline single-source Metal geometry / capability helpers shared by Full-ZC and v1 LRU TUs */
static inline uint32_t qw4_gemv_num_tiles(const ScarGpuBlockGemvParams& gp) {
    return scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width);
}

static inline bool qw4_drain_cb(__strong id<MTLCommandBuffer>& cb_ref) {
    if (cb_ref == nil) return true;
    if (cb_ref.status == MTLCommandBufferStatusNotEnqueued) {
        cb_ref = nil;
        return false;
    }
    [cb_ref waitUntilCompleted];
    bool ok = (cb_ref.status == MTLCommandBufferStatusCompleted);
    cb_ref = nil;
    return ok;
}

static inline bool qw4_gp_can_use_prep_blk64(const ScarGpuBlockGemvParams& gp) {
    return ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) == 0u) &&
           (scar_core_sci2d_code_stride(gp.codec_mode) != 0u) &&
           (scar_core_sci2d_twisted_extra_planes(gp.codec_mode) == 0u) &&
           (scar_core_sci2d_is_e8h10(gp.codec_mode) == 0) &&
           (scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width) == 64u);
}

static inline bool qw4_gp_needs_x_col(
    const ScarGpuBlockGemvParams& gp,
    uint32_t prep_tg_64,
    uint32_t prep_tg_256
) {
    if (gp.scar_rank > 0u || gp.num_col_spikes > 0u) return true;
    const uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
    const uint32_t eff_tg = (tile_w <= 64u) ? prep_tg_64 : prep_tg_256;
    return (eff_tg == 0u) || (tile_w > eff_tg * 4u);
}

static inline bool qw4_gp_can_use_i4_sgm(const ScarGpuBlockGemvParams& gp) {
    return (scar_core_sci2d_code_stride(gp.codec_mode) != 0u) &&
           ((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) &&
           (gp.scar_rank <= 64u) &&
           (gp.rows >= SCAR_QW4_SGM_BLOCK_MIN_ROWS) && (gp.cols > 0u) &&
           (gp.blocks_per_row >= SCAR_QW4_SGM_BLOCK_MIN_BPR);
}

/* Wave M3/U2 DRY: Fast-GEMV / small-B bitmask constants are defined in scar_qw4_math.inc (SCAR_QW4_FAST_GEMV_*). */
static inline uint8_t qw4_gp_fast_gemv_mask(const ScarGpuBlockGemvParams& gp) {
    if (!scar_core_qw4_is_fast_gemv_slot(gp.codec_mode, gp.subflags2d, gp.scar_rank, gp.num_col_spikes)) {
        return (uint8_t)SCAR_QW4_FAST_GEMV_FALLBACK;
    }
    if (gp.codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
        return (uint8_t)((gp.scar_rank == 0u && gp.num_col_spikes == 0u) ? SCAR_QW4_FAST_GEMV_I4 : SCAR_QW4_FAST_GEMV_I4_SCAR);
    }
    return (uint8_t)((gp.codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? SCAR_QW4_FAST_GEMV_JRACE4 : SCAR_QW4_FAST_GEMV_E8H);
}

static inline bool qw4_fast_gemv_mask_eligible(uint8_t fast_mask) {
    const uint8_t k_fast_all = (uint8_t)(SCAR_QW4_FAST_GEMV_I4 | SCAR_QW4_FAST_GEMV_I4_SCAR |
                                         SCAR_QW4_FAST_GEMV_E8H | SCAR_QW4_FAST_GEMV_JRACE4);
    if (fast_mask == 0u || (fast_mask & (uint8_t)(~k_fast_all)) != 0u) return false;
    const uint32_t n_passes = ((fast_mask & SCAR_QW4_FAST_GEMV_I4) != 0u ? 1u : 0u) +
                              ((fast_mask & SCAR_QW4_FAST_GEMV_I4_SCAR) != 0u ? 1u : 0u) +
                              ((fast_mask & SCAR_QW4_FAST_GEMV_E8H) != 0u ? 1u : 0u) +
                              ((fast_mask & SCAR_QW4_FAST_GEMV_JRACE4) != 0u ? 1u : 0u);
    return (n_passes <= 2u);
}

struct SCAR_MTL_INTERNAL Qw4RoutedSlotCaps {
    uint32_t max_tiles_gu    = 1u;
    uint32_t max_tiles_dn    = 1u;
    uint32_t max_scar_gu     = 0u;
    uint32_t max_scar_dn     = 0u;
    bool     any_spikes_gu   = false;
    bool     any_spikes_dn   = false;
    bool     all_blk64_gu    = true;
    bool     all_blk64_dn    = true;
    bool     all_i4_sgm      = true;
    bool     any_needs_x_col = false;
    uint8_t  fast_mask_gu    = 0u;
    uint8_t  fast_mask_dn    = 0u;
};

static inline void qw4_merge_routed_slot_caps(
    const ScarGpuBlockGemvParams& gp,
    uint32_t proj_kind,
    uint32_t prep_tg_64,
    uint32_t prep_tg_256,
    Qw4RoutedSlotCaps* io
) {
    const uint32_t nt = qw4_gemv_num_tiles(gp);
    const bool b64 = qw4_gp_can_use_prep_blk64(gp);
    const uint8_t fm = qw4_gp_fast_gemv_mask(gp);
    if (!qw4_gp_can_use_i4_sgm(gp)) io->all_i4_sgm = false;
    if (qw4_gp_needs_x_col(gp, prep_tg_64, prep_tg_256)) io->any_needs_x_col = true;
    if (proj_kind == 0u) {
        if (nt > io->max_tiles_gu) io->max_tiles_gu = nt;
        if (gp.scar_rank > io->max_scar_gu) io->max_scar_gu = gp.scar_rank;
        if (gp.num_col_spikes > 0u) io->any_spikes_gu = true;
        if (!b64) io->all_blk64_gu = false;
        io->fast_mask_gu = (uint8_t)(io->fast_mask_gu | fm);
    } else {
        if (nt > io->max_tiles_dn) io->max_tiles_dn = nt;
        if (gp.scar_rank > io->max_scar_dn) io->max_scar_dn = gp.scar_rank;
        if (gp.num_col_spikes > 0u) io->any_spikes_dn = true;
        if (!b64) io->all_blk64_dn = false;
        io->fast_mask_dn = (uint8_t)(io->fast_mask_dn | fm);
    }
}

static inline void qw4_layer_apply_routed_caps(Qw4MtlLayer& ly, const Qw4RoutedSlotCaps& c) {
    ly.moe_max_tiles_gu    = c.max_tiles_gu;
    ly.moe_max_tiles_dn    = c.max_tiles_dn;
    ly.moe_max_scar_gu     = c.max_scar_gu;
    ly.moe_max_scar_dn     = c.max_scar_dn;
    ly.moe_any_spikes_gu   = c.any_spikes_gu;
    ly.moe_any_spikes_dn   = c.any_spikes_dn;
    ly.moe_all_blk64_gu    = c.all_blk64_gu;
    ly.moe_all_blk64_dn    = c.all_blk64_dn;
    ly.moe_all_i4_sgm      = c.all_i4_sgm;
    ly.moe_any_needs_x_col = c.any_needs_x_col;
    ly.moe_fast_mask_gu    = c.fast_mask_gu;
    ly.moe_fast_mask_dn    = c.fast_mask_dn;
}

static inline Qw4RoutedSlotCaps qw4_layer_read_routed_caps(const Qw4MtlLayer& ly) {
    Qw4RoutedSlotCaps c;
    c.max_tiles_gu    = ly.moe_max_tiles_gu;
    c.max_tiles_dn    = ly.moe_max_tiles_dn;
    c.max_scar_gu     = ly.moe_max_scar_gu;
    c.max_scar_dn     = ly.moe_max_scar_dn;
    c.any_spikes_gu   = ly.moe_any_spikes_gu;
    c.any_spikes_dn   = ly.moe_any_spikes_dn;
    c.all_blk64_gu    = ly.moe_all_blk64_gu;
    c.all_blk64_dn    = ly.moe_all_blk64_dn;
    c.all_i4_sgm      = ly.moe_all_i4_sgm;
    c.any_needs_x_col = ly.moe_any_needs_x_col;
    c.fast_mask_gu    = ly.moe_fast_mask_gu;
    c.fast_mask_dn    = ly.moe_fast_mask_dn;
    return c;
}

static inline id<MTLComputePipelineState> qw4_select_i4_sgm_pso(
    const ScarQw4MetalEngine* eng,
    bool has_scar_or_sp
) {
    return (!has_scar_or_sp && eng->pso_block_gemm_i4_sgm_base != nil)
        ? eng->pso_block_gemm_i4_sgm_base
        : eng->pso_block_gemm_i4_sgm;
}

static inline bool qw4_can_use_i4_sgm_batch(
    const ScarQw4MetalEngine* eng,
    uint32_t batch_size,
    bool gp_eligible
) {
    return (eng != nullptr) && eng->supports_sgm && (eng->pso_block_gemm_i4_sgm != nil) &&
           (batch_size >= SCAR_QW4_SGM_MIN_BATCH) && gp_eligible;
}

static inline bool qw4_can_use_i4_sgm_moe_batch(
    const ScarQw4MetalEngine* eng,
    uint32_t batch_size,
    bool gp_eligible
) {
    return (batch_size >= SCAR_QW4_SGM_MOE_MIN_BATCH) &&
           qw4_can_use_i4_sgm_batch(eng, batch_size, gp_eligible);
}

static inline uint32_t qw4_next_moe_indirect_win(
    uint32_t S,
    uint32_t w_off,
    uint32_t moe_win_max,
    uint32_t b_max
) {
    const uint32_t rem  = S - w_off;
    const uint32_t cand = std::min(moe_win_max, rem);
    if (b_max > 0u && cand > b_max) {
        const uint32_t tail = cand % b_max;
        if (tail > 0u && tail < SCAR_QW4_SGM_MOE_MIN_BATCH) {
            return cand - tail;
        }
    }
    return cand;
}

static inline int qw4_validate_and_build_routed_slot(
    const uint8_t* blob_ptr,
    size_t byte_len,
    uint32_t expert_id,
    uint32_t proj_kind,
    uint32_t d_model,
    uint32_t max_scratch_stride,
    uint32_t max_tile_stride,
    int verify_crc,
    uint32_t* io_moe_inter,
    ScarGpuMoeExpertSlot* out_slot
) {
    return scar_qw4_validate_and_build_routed_slot(
        blob_ptr, byte_len, expert_id, proj_kind, d_model,
        max_scratch_stride, max_tile_stride, 0u, 0u, verify_crc, io_moe_inter, out_slot);
}

static inline uint32_t qw4_cap_moe_win_for_x_col(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    uint32_t win_cand
) {
    if (!ly.moe_any_needs_x_col || eng->x_col_full_moe) return win_cand;
    const uint32_t K_ly   = std::max(1u, std::min(eng->info.moe_top_k, std::min(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK)));
    const uint64_t gu_scr = std::max((uint64_t)SCAR_ALIGN64_U64((uint64_t)eng->info.d_model), (uint64_t)eng->moe_gemm_scratch_stride);
    const uint64_t dn_scr = std::max((uint64_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter), (uint64_t)eng->moe_gemm_scratch_stride);
    const uint64_t denom  = std::max(gu_scr, dn_scr) * (uint64_t)sizeof(float) * (uint64_t)K_ly;
    if (denom == 0ULL) return 0u;
    const uint64_t cap_t = (uint64_t)eng->x_col_buf_bytes / denom;
    return (cap_t < (uint64_t)win_cand) ? (uint32_t)cap_t : win_cand;
}

/* Open-time resolved LRU/Slab-Stream policy shared between Full-ZC open() and LRU/stub TUs (zero ObjC objects). */
struct SCAR_MTL_INTERNAL Qw4MtlLruOpenPolicy {
    bool     has_explicit_budget = false;
    uint64_t eff_budget_mb       = 0ULL;
    int      max_slots_rc        = 0;
    uint64_t max_slots_ov        = 0ULL;
    int      pool_cap_rc         = 0;
    uint64_t pool_cap_ov         = 0ULL;
    int      slab_stream_rc      = 0;
    uint64_t slab_stream_ov      = 0ULL;
    bool     want_alias_slab     = false;
};

/* Wave 2C DRY: Single-source strict env & budget resolution shared by scar_qw4_metal_lru_v1.mm & scar_qw4_metal_lru_stub.mm. */
static inline int qw4_metal_lru_parse_open_env(
    const ScarQw4EngineConfig& cfg,
    Qw4MtlLruOpenPolicy* out_pol
) {
    if (out_pol == nullptr) return -1;
    *out_pol = Qw4MtlLruOpenPolicy{};
    uint64_t budget_mb = 0ULL;
    const int budget_rc      = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_LRU_BUDGET_MB", &budget_mb);
    const int max_slots_rc   = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_LRU_MAX_SLOTS", &out_pol->max_slots_ov);
    const int pool_cap_rc    = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_POOL_CAP_BYTES", &out_pol->pool_cap_ov);
    const int slab_stream_rc = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_SLAB_STREAM", &out_pol->slab_stream_ov);
    if (budget_rc < 0 || max_slots_rc < 0 || pool_cap_rc < 0 || slab_stream_rc < 0) return -1;
    if (budget_rc == 1 && budget_mb > (UINT64_MAX >> 20)) return -1;
    if (slab_stream_rc == 1 && out_pol->slab_stream_ov > 1ULL) return -1;

    out_pol->max_slots_rc        = max_slots_rc;
    out_pol->pool_cap_rc         = pool_cap_rc;
    out_pol->slab_stream_rc      = slab_stream_rc;
    out_pol->has_explicit_budget = (cfg.moe_lru_budget_mb != 0 || budget_rc == 1);
    out_pol->eff_budget_mb       = (cfg.moe_lru_budget_mb != 0)
        ? ((cfg.moe_lru_budget_mb == SCAR_QW4_MOE_LRU_FORCE_OFF) ? 0ULL : (uint64_t)cfg.moe_lru_budget_mb)
        : ((budget_rc == 1) ? budget_mb : 0ULL);
    return 0;
}

/* Core Full-ZC encoder helpers implemented in scar_qw4_metal.mm (called by v1/scar_qw4_metal_lru_v1.mm) */
SCAR_MTL_INTERNAL void qw4_encode_rms_2e(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    const Qw4MtlRawSlot* w_opt,
    uint32_t num_groups,
    uint32_t group_dim,
    uint32_t per_group_w,
    uint32_t add_one_w,
    id<MTLBuffer> out_buf,
    NSUInteger x_off = 0u,
    uint32_t batch_size = 1u,
    NSUInteger out_off = 0u,
    uint32_t row_stride = 0u,
    uint32_t skip_rms = 0u,
    id<MTLBuffer> z_gate_opt = nil
);
SCAR_MTL_INTERNAL void qw4_encode_hc_mix_input(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> h_buf,
    NSUInteger h_off,
    const Qw4MtlRawSlot& hc_norm,
    const Qw4MtlMatSlot& hc_down,
    const Qw4MtlMatSlot& hc_up,
    const Qw4MtlRawSlot* hc_inject_opt,
    id<MTLBuffer> out_mixed,
    id<MTLBuffer> out_inj_opt,
    uint32_t batch_size = 1u,
    NSUInteger out_mixed_off = 0u,
    NSUInteger out_inj_off = 0u,
    const Qw4MtlRawSlot* post_norm_opt = nullptr,
    bool skip_hc_norm = false
);
SCAR_MTL_INTERNAL void qw4_encode_moe_route(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    NSUInteger norm_in_off,
    uint32_t batch_size,
    NSUInteger topk_off,
    uint32_t K
);
SCAR_MTL_INTERNAL void qw4_encode_moe_shared_gate(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t batch_size = 1u,
    NSUInteger norm_in_off = 0u,
    NSUInteger sh_gate_off = 0u
);
SCAR_MTL_INTERNAL void qw4_encode_moe_shared_body(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t batch_size = 1u,
    NSUInteger norm_in_off = 0u,
    NSUInteger sh_out_off = 0u
);
SCAR_MTL_INTERNAL void qw4_encode_moe_decode_wave(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> ids_buf,
    uint32_t d_model,
    uint32_t moe_inter,
    uint32_t n_slots,
    const Qw4RoutedSlotCaps& caps,
    id<MTLBuffer> norm_in,
    NSUInteger exp_out_off,
    NSUInteger norm_in_off = 0u,
    NSUInteger topk_ids_off = 0u
);
SCAR_MTL_INTERNAL void qw4_encode_moe_grouped_gemm(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> slots_buf,
    uint32_t d_model,
    uint32_t moe_inter,
    uint32_t max_tiles_gu,
    uint32_t max_tiles_dn,
    uint32_t max_scar_gu,
    uint32_t max_scar_dn,
    bool use_blk64_gu,
    bool use_blk64_dn,
    bool use_sgm_moe,
    bool use_indirect,
    uint32_t stage_idx,
    uint32_t direct_total_assign,
    uint32_t direct_num_chunks,
    id<MTLBuffer> norm_in,
    NSUInteger norm_in_off = 0u,
    bool any_spikes_gu = true,
    bool any_spikes_dn = true,
    bool use_small_b_grouped = false,
    uint8_t fast_mask_gu = 0u,
    uint8_t fast_mask_dn = 0u,
    uint32_t norm_in_stride = 0u
);
SCAR_MTL_INTERNAL void qw4_encode_moe_accum(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    uint32_t K_eff,
    uint32_t batch_size,
    bool use_decode_perm
);
SCAR_MTL_INTERNAL void qw4_encode_res_add(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> out_h_buf,
    NSUInteger out_h_off,
    uint32_t batch_size
);
SCAR_MTL_INTERNAL void qw4_encode_final_readout(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> h_buf,
    NSUInteger h_off,
    uint64_t readout_step_idx,
    bool h_tmp_pre_normed = false
);
SCAR_MTL_INTERNAL void qw4_metal_encode_layer_attn_batch(
    ScarQw4MetalEngine* eng,
    uint32_t l,
    uint32_t m_tok_off,
    uint32_t B_m,
    uint64_t micro_base_step,
    bool is_last_global_micro,
    uint32_t step_flags,
    id<MTLComputeCommandEncoder> enc,
    const ScarQw4MetalEngine::Qw4MtlSpecArena* spec_opt = nullptr
);
SCAR_MTL_INTERNAL void qw4_metal_encode_layer_moe_indirect_window(
    ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    uint32_t w_tok_off,
    uint32_t B_w,
    id<MTLBuffer> slab_buf,
    NSUInteger slab_off,
    id<MTLBuffer> slots_buf,
    uint32_t stage_idx,
    id<MTLComputeCommandEncoder> enc
);

/* Legacy v1 Wave-LRU / Slab-Stream boundary (implemented in v1/scar_qw4_metal_lru_v1.mm OR metal/scar_qw4_metal_lru_stub.mm) */
SCAR_MTL_INTERNAL int qw4_metal_lru_resolve_open_policy(
    const ScarQw4EngineConfig& cfg,
    bool has_any_moe,
    uint64_t rwss_bytes,
    uint64_t rwss_thresh,
    uint64_t auto_need_bytes,
    bool auto_overflow,
    Qw4MtlLruOpenPolicy* out_pol,
    bool* out_use_moe_lru
);
SCAR_MTL_INTERNAL int qw4_metal_lru_open_pre_scratch(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan128_total_bytes,
    uint64_t max_slot_stride,
    uint64_t max_slab_bytes,
    size_t def_cap,
    size_t max_buf_len
);
SCAR_MTL_INTERNAL bool qw4_metal_lru_can_fit_moe_tier(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLruOpenPolicy& pol,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan_total_bytes
);
SCAR_MTL_INTERNAL void qw4_metal_lru_release_slab_stream(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol_opt
);
SCAR_MTL_INTERNAL int qw4_metal_lru_open_alloc_pools(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t total_scratch_bytes
);
SCAR_MTL_INTERNAL void qw4_metal_lru_close(ScarQw4MetalEngine* eng);
SCAR_MTL_INTERNAL void qw4_metal_lru_reset_pins(ScarQw4MetalEngine* eng);
SCAR_MTL_INTERNAL void qw4_metal_lru_fill_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats);
SCAR_MTL_INTERNAL int qw4_metal_lru_decode_layer(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    Qw4MtlLayer& ly,
    uint32_t K,
    id<MTLBuffer> norm_in,
    __strong id<MTLCommandBuffer>& cmd,
    __strong id<MTLComputeCommandEncoder>& enc,
    __strong id<MTLCommandBuffer>& prev_done,
    __strong id<MTLCommandBuffer>& in_flight_cmd,
    __strong id<MTLCommandBuffer>& hit_cmd,
    bool* io_committed_any_cb,
    uint32_t* out_k_eff,
    bool* out_use_decode_perm
);
SCAR_MTL_INTERNAL void qw4_metal_lru_sync_event_on_fail(ScarQw4MetalEngine* eng);
SCAR_MTL_INTERNAL int qw4_metal_lru_encode_layer_batch(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    uint32_t m_tok_off,
    uint32_t B_m,
    Qw4PrefillCbState& cbs
);
SCAR_MTL_INTERNAL int qw4_metal_lru_prefill_super_chunk_layers(
    ScarQw4MetalEngine* eng,
    uint32_t S,
    uint64_t base_step,
    bool is_last_super,
    bool do_slab_warmup,
    bool skip_readout,
    uint32_t step_flags,
    Qw4PrefillCbState& cbs
);

#endif /* SCAR_QW4_METAL_PRIV_H */

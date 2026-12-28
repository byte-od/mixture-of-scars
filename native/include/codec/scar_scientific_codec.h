/*
 * native/include/scar_scientific_codec.h
 *
 * Sovereign Native Scientific ScarCodec (MIG-01..06), O(1) Physical SCache &
 * Bifurcated Behrens-Scharf / GoldenSlice Subspace Projector.
 *
 * Strict DRY reuse of libscar_codec (scar_math_2e.h, scar_containers.h,
 * scar_operator_core.h, scar_api.h). Zero Python, Zero Autograd, Zero Gaussians.
 */

#ifndef SCAR_SCIENTIFIC_CODEC_H
#define SCAR_SCIENTIFIC_CODEC_H

#include "scar_api.h"
#include "scar_operator_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. ScarScratchArena (DRY Reuse of Canonical Arena from scar_api.h)
 *    & Multi-Core Chunk Dispatcher (Apple GCD / POSIX pthreads)
 * ============================================================================ */

static inline int scar_arena_init_ext(ScarScratchArena* arena, void* backing_buf, size_t byte_cap) {
    if (arena == NULL || backing_buf == NULL || byte_cap < 64u) return -1;
    uintptr_t p = (uintptr_t)backing_buf;
    uintptr_t aligned = 0u;
    if (scar_align64_uptr(p, &aligned) != 0) return -1;
    size_t lead = (size_t)(aligned - p);
    if (lead >= byte_cap) return -1;
    return scar_scratch_arena_init_external(arena, (void*)aligned, byte_cap - lead);
}

static inline int scar_arena_init_heap(ScarScratchArena* arena, size_t byte_cap) {
    return scar_scratch_arena_init(arena, byte_cap);
}

static inline void scar_arena_destroy(ScarScratchArena* arena) {
    scar_scratch_arena_free(arena);
}

static inline void* scar_arena_alloc64(ScarScratchArena* arena, size_t byte_len) {
    return scar_scratch_arena_alloc64(arena, byte_len);
}

static inline size_t scar_arena_mark(const ScarScratchArena* arena) {
    return scar_scratch_arena_mark(arena);
}

static inline void scar_arena_reset(ScarScratchArena* arena, size_t mark_offset) {
    scar_scratch_arena_release(arena, mark_offset);
}

/* ScarParallelChunkFn & scar_parallel_chunks_run live canonically in scar_operator_core.h */

/* ============================================================================
 * 2. SC2DSCAR v2 Unified 2D Biorthogonal Scar Field Codec (MIG-01, NAT-01/02)
 *    Solves Rank Starvation (per-rank gamma_ranks), Heterogeneous Rows (Ruiz
 *    bilateral 2^E + FP16 + padded_cols), Coastal Option B (POPCNT zero mask),
 *    -0.0f Sign Bit Preservation, MAD Shock Masking & L_inf abs_tolerance.
 * ============================================================================ */

/* SCAR_SCI2D_CODEC_*, SCAR_SCI2D_G0_SCALE_SENTINEL, SCAR_SCI2D_SUBFLAG_*, and SCAR_OBLIQUE_PROJ_MAX_RANK
 * are defined canonically in scar_math_2e_core.inc (via scar_api.h -> scar_math_2e.h) for C99, CUDA & Metal MSL. */

static inline int scar_oblique_proj_validate_apply_args(
    const float* u_j,
    const float* u_tilde_j,
    const float* in_mat,
    float* out_mat,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
) {
    if (in_mat == NULL || out_mat == NULL || dim == 0u || num_frames == 0u) return -1;
    if (eff_rank > SCAR_OBLIQUE_PROJ_MAX_RANK) return -1;
    if (eff_rank > 0u && (u_j == NULL || u_tilde_j == NULL)) return -1;
    return 0;
}

static inline int scar_sci2d_validate_quant_blocks_args(
    const float* blocks64_in,
    size_t num_blocks,
    uint32_t codec_mode,
    uint8_t* out_codes,
    float* out_scales,
    size_t* out_in_bytes,
    size_t* out_codes_bytes,
    size_t* out_scales_bytes
) {
    if (blocks64_in == NULL || out_codes == NULL || out_scales == NULL) return -1;
    if (num_blocks == 0u || num_blocks > (size_t)UINT32_MAX) return -1;
    if (codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) return -1;
    if (num_blocks > (SIZE_MAX / (64u * sizeof(float)))) return -1;
    const size_t code_stride = (size_t)scar_core_sci2d_code_stride(codec_mode);
    if (code_stride == 0u) return -1;
    if (out_in_bytes != NULL)     *out_in_bytes     = num_blocks * 64u * sizeof(float);
    if (out_codes_bytes != NULL)  *out_codes_bytes  = num_blocks * code_stride;
    if (out_scales_bytes != NULL) *out_scales_bytes = num_blocks * sizeof(float);
    return 0;
}

typedef struct {
    uint32_t codec_mode;           /* SCAR_SCI2D_CODEC_D4_VQ4 or SCAR_SCI2D_CODEC_GOSSET_E8 */
    uint32_t max_scar_rank;        /* 0 .. 64 */
    uint32_t max_point_spikes;     /* Budgeted top-K spikes when abs_tolerance <= 0 */
    int      biorthogonal;         /* 1 = Dual LS block scale + coupled Pass-2 refinement */
    int      preserve_exact_zeros; /* -1 = auto (Option B coastal), 0 = off, 1 = force */
    int      use_adaptive_d4_lut;  /* 1 = weighted K-Means D4 VQ4 codebook (D4 mode) */
    float    mad_shock_sigma;      /* Pre-mask extreme shocks > sigma * MAD before scar fit (default 6.0f) */
    float    max_rel_err;          /* Optional relative error bound (<= 0 disables rel spike trigger) */
    double   abs_tolerance;        /* > 0.0 enforces strict |x - x_hat| <= abs_tolerance (0 violations) */
    int      exact_lossless;       /* 1 = strict 0-ULP bitwise exact spikes (or RAW_BYPASS if >= raw) */
} ScarSci2DConfig;

typedef struct {
    uint32_t row_col_idx;          /* Column index within row (0 .. cols-1) */
    float    exact_val;            /* Exact IEEE-754 float32 replacement value */
} ScarSci2DSpikeEntry;

void   scar_sci_build_default_d4_lut(float out_d4[256][4]);
void   scar_sci_build_default_signs64(float out_signs64[64]);
void   scar_sci2d_default_config(ScarSci2DConfig* cfg, uint32_t codec_mode);
size_t scar_sci2d_max_encoded_bytes(uint32_t rows, uint32_t cols, const ScarSci2DConfig* cfg);
size_t scar_sci2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank);

size_t scar_sci2d_encode_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
);

size_t scar_sci2d_decode_from_buf(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap,
    uint32_t* out_rows_opt,
    uint32_t* out_cols_opt
);

int scar_sci2d_write_file(
    const char* path,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg
);

int scar_sci2d_read_file_alloc(
    const char* path,
    float** out_data,
    uint32_t* out_rows,
    uint32_t* out_cols
);

/* ============================================================================
 * 3. ScarBlockViewV6: Zero-Copy O(1) mmap Random Block Read & Batch Gather
 *    (MIG-02, Quebra 6: < 0.5 us C11 SIMD + Apple Metal bytesNoCopy + CUDA)
 * ============================================================================ */

typedef struct {
    const uint8_t*             base_ptr;
    size_t                     byte_len;
    ScarContainerHeaderV6      hdr;
    ScarV6Scar2DHeader         hdr2d;
    int                        is_2d;
    uint32_t                   rows;
    uint32_t                   cols;
    uint32_t                   padded_cols;
    uint32_t                   blocks_per_row;
    uint32_t                   subflags2d;
    /* CHG-03: All container-backed pointers stored as alignment-safe const uint8_t*
     * (prevents ISO C11 §6.3.2.3p7 / -fsanitize=alignment UB on unaligned buffers). */
    const uint8_t*             gamma_ranks;        /* float[scar_rank] */
    const uint8_t*             row_m_f16;          /* uint16_t[rows] */
    const uint8_t*             row_exp2;           /* int16_t[rows] */
    const uint8_t*             col_m_f16;          /* uint16_t[cols] */
    const uint8_t*             col_exp2;           /* int16_t[cols] */
    const uint8_t*             ta_2bit;            /* [scar_rank, (cols+3)>>2] */
    const uint8_t*             tb_2bit;            /* [rows, (scar_rank+3)>>2] */
    const uint8_t*             codes_u8;           /* E8 [8B], E8H/HOLO4_E8H/E8H_14B_PURE [12B], D4/TwistedDual/Race4/JointRace4 [16B], TwistedTriple [24B], INT4_BLK64 [32B] per blk64 */
    const uint8_t*             e8_shells_u16;      /* Optional uint16_t[num_blocks] co-located after codes_u8 (E8_MULTISHELL, RACE4/JOINT_RACE4/HOLO4_E8H rot_sel, or E8H_14B_PURE oi_hi2) */
    const uint8_t*             block_scales;       /* float[num_blocks], uint16_t[num_blocks] if FP16_SCALES, or uint16_t[num_blocks>>3] if SCALE_TILE512 */
    const uint8_t*             d4_lut256;          /* Optional adaptive float[256][4] or NULL */
    const uint8_t*             block_means_f16;    /* Optional uint16_t[num_blocks] inside scales_offset or NULL */
    const uint8_t*             zmask_dir_u64;      /* uint64_t[(num_blocks+63)/64] */
    const uint8_t*             zmask_prefix_u32;   /* uint32_t[(num_blocks+63)/64] */
    const uint8_t*             zmask_words_u64;    /* uint64_t[num_partial_zmask_blocks] */
    uint32_t                   zmask_active_cnt;
    const uint8_t*             nzero_dir_u64;      /* uint64_t[(num_blocks+63)/64] */
    const uint8_t*             nzero_prefix_u32;   /* uint32_t[(num_blocks+63)/64] */
    const uint8_t*             nzero_words_u64;    /* uint64_t[num_neg_zero_blocks] */
    uint32_t                   nzero_active_cnt;
    const uint8_t*             nan_dir_u64;        /* uint64_t[(num_blocks+63)/64] */
    const uint8_t*             nan_prefix_u32;     /* uint32_t[(num_blocks+63)/64] */
    const uint8_t*             nan_words_u64;      /* uint64_t[num_nan_blocks] */
    uint32_t                   nan_active_cnt;
    const uint8_t*             row_spike_offsets;  /* uint32_t[rows + 1] */
    const uint8_t*             row_spikes;         /* ScarSci2DSpikeEntry[num_spikes] */
    const uint8_t*             col_spike_ids;      /* Optional uint32_t[num_spikes] strictly ascending < cols (COL_SPIKE_FP16) */
    const uint8_t*             col_spike_vals_f16; /* Optional uint16_t[num_spikes * rows] col-major (COL_SPIKE_FP16) */
    uint32_t                   fwht_width;         /* 64 (default), 512 or 1024 (FWHT_WIDE) */
    const uint8_t*             raw_bypass_f32;     /* float[rows*cols] non-NULL iff RAW_BYPASS */
    int                        is_mmap_page_backed;/* 1 iff bound via scar_block_view_v6_bind_mmap */
} ScarBlockViewV6;

/* Alignment-safe memcpy element accessors for ScarBlockViewV6 (Law 8 / CHG-03) */
static inline float scar_bv6_gamma_rank(const ScarBlockViewV6* v, uint32_t k) {
    float x = 0.0f;
    if (v != NULL && v->gamma_ranks != NULL && k < v->hdr2d.scar_rank) {
        memcpy(&x, v->gamma_ranks + (size_t)k * sizeof(float), sizeof(float));
    }
    return x;
}
static inline float scar_bv6_block_scale(const ScarBlockViewV6* v, uint32_t blk) {
    float x = 0.0f;
    if (v != NULL && v->block_scales != NULL && blk < v->hdr.num_blocks) {
        const uint32_t sidx = scar_core_sci2d_scale_idx(blk, v->subflags2d);
        if ((v->subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) {
            uint16_t h = 0u;
            memcpy(&h, v->block_scales + (size_t)sidx * sizeof(uint16_t), sizeof(uint16_t));
            x = scar_core_f16_bits_to_f32((uint32_t)h);
        } else {
            memcpy(&x, v->block_scales + (size_t)sidx * sizeof(float), sizeof(float));
        }
    }
    return x;
}
static inline uint16_t scar_bv6_row_m_f16(const ScarBlockViewV6* v, uint32_t r) {
    uint16_t x = SCAR_FP16_ONE_BITS;
    if (v != NULL && v->row_m_f16 != NULL && r < v->rows) {
        memcpy(&x, v->row_m_f16 + (size_t)r * sizeof(uint16_t), sizeof(uint16_t));
    }
    return x;
}
static inline int16_t scar_bv6_row_exp2(const ScarBlockViewV6* v, uint32_t r) {
    int16_t x = 0;
    if (v != NULL && v->row_exp2 != NULL && r < v->rows) {
        memcpy(&x, v->row_exp2 + (size_t)r * sizeof(int16_t), sizeof(int16_t));
    }
    return x;
}
static inline uint16_t scar_bv6_col_m_f16(const ScarBlockViewV6* v, uint32_t c) {
    uint16_t x = SCAR_FP16_ONE_BITS;
    if (v != NULL && v->col_m_f16 != NULL && c < v->cols) {
        memcpy(&x, v->col_m_f16 + (size_t)c * sizeof(uint16_t), sizeof(uint16_t));
    }
    return x;
}
static inline int16_t scar_bv6_col_exp2(const ScarBlockViewV6* v, uint32_t c) {
    int16_t x = 0;
    if (v != NULL && v->col_exp2 != NULL && c < v->cols) {
        memcpy(&x, v->col_exp2 + (size_t)c * sizeof(int16_t), sizeof(int16_t));
    }
    return x;
}
static inline uint32_t scar_bv6_row_spike_offset(const ScarBlockViewV6* v, uint32_t r) {
    uint32_t x = 0u;
    if (v != NULL && v->row_spike_offsets != NULL && r <= v->rows) {
        memcpy(&x, v->row_spike_offsets + (size_t)r * sizeof(uint32_t), sizeof(uint32_t));
    }
    return x;
}
static inline ScarSci2DSpikeEntry scar_bv6_row_spike(const ScarBlockViewV6* v, uint32_t idx) {
    ScarSci2DSpikeEntry e;
    e.row_col_idx = 0u;
    e.exact_val   = 0.0f;
    if (v != NULL && v->row_spikes != NULL && idx < v->hdr.num_spikes) {
        memcpy(&e, v->row_spikes + (size_t)idx * sizeof(ScarSci2DSpikeEntry), sizeof(ScarSci2DSpikeEntry));
    }
    return e;
}

#include "scar_gpu_abi_structs.inc"

static inline uint32_t scar_bv6_u8_offset_or(
    const ScarBlockViewV6* view,
    const uint8_t* ptr,
    uint32_t fallback_off
) {
    if (view != NULL && view->base_ptr != NULL && ptr != NULL &&
        ptr >= view->base_ptr && (size_t)(ptr - view->base_ptr) <= view->byte_len &&
        (size_t)(ptr - view->base_ptr) <= (size_t)UINT32_MAX) {
        return (uint32_t)(ptr - view->base_ptr);
    }
    return fallback_off;
}

/* Single-source SC2DSCAR v2 GPU gather parameter builder (shared by Apple Metal & NVIDIA CUDA) */
static inline void scar_sci2d_build_gather_params(
    const ScarBlockViewV6* view,
    uint32_t num_queries,
    ScarGpuSci2DGatherParams* out_p
) {
    if (view == NULL || out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->rows             = view->rows;
    out_p->cols             = view->cols;
    out_p->blocks_per_row   = view->blocks_per_row;
    out_p->codec_mode       = view->hdr.codec_mode;
    out_p->scar_rank        = view->hdr2d.scar_rank;
    out_p->subflags2d       = view->subflags2d;
    out_p->num_blocks       = view->hdr.num_blocks;
    out_p->num_queries      = num_queries;
    out_p->deq_offset       = scar_bv6_u8_offset_or(view, view->row_m_f16, view->hdr2d.deq_offset);
    out_p->gamma_offset     = scar_bv6_u8_offset_or(view, view->gamma_ranks, view->hdr2d.reserved[2]);
    out_p->ta_offset        = scar_bv6_u8_offset_or(view, view->ta_2bit, view->hdr2d.ta_offset);
    out_p->tb_offset        = scar_bv6_u8_offset_or(view, view->tb_2bit, view->hdr2d.tb_offset);
    out_p->codes_offset     = scar_bv6_u8_offset_or(
        view,
        (view->raw_bypass_f32 != NULL) ? view->raw_bypass_f32 : view->codes_u8,
        view->hdr.codes_offset
    );
    out_p->scales_offset    = scar_bv6_u8_offset_or(view, view->block_scales, view->hdr.scales_offset);
    out_p->zmask_offset     = view->hdr2d.reserved[3];
    out_p->nzero_offset     = view->hdr2d.reserved[4];
    out_p->spikes_offset    = scar_bv6_u8_offset_or(view, view->row_spike_offsets, view->hdr2d.reserved[5]);
    out_p->num_spikes       = view->hdr.num_spikes;
    out_p->zmask_active_cnt = view->zmask_active_cnt;
    out_p->nzero_active_cnt = view->nzero_active_cnt;
    out_p->dir_words        = (uint32_t)(((uint64_t)view->hdr.num_blocks + 63ULL) >> 6);
    out_p->nan_offset         = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                                    ? view->hdr.masks_offset
                                    : 0u;
    out_p->nan_active_cnt     = view->nan_active_cnt;
    out_p->block_means_offset = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u)
                                    ? scar_bv6_u8_offset_or(view, view->block_means_f16, 0u)
                                    : 0u;
}

/* Single-source fail-closed SC2DSCAR v2 extended Block-GEMV parameter builder (shared by C99, Metal & CUDA).
 * Rejects unsupported legacy sparse-mask modes (RAW_BYPASS, POPCNT_ZMASK, NEG_ZERO_MASK, ROW_SPIKE_CSR,
 * ADAPTIVE_D4, POPCNT_NANMASK, BLOCK_MEAN_F16) so orthogonal-adjoint Block-GEMV is 100% exact. */
static inline int scar_sci2d_build_block_gemv_params(
    const ScarBlockViewV6* view,
    ScarGpuBlockGemvParams* out_p
) {
    if (view == NULL || out_p == NULL || view->base_ptr == NULL || !view->is_2d ||
        view->rows == 0u || view->cols == 0u || view->cols > UINT32_MAX - 63u ||
        view->blocks_per_row == 0u || view->hdr.num_blocks == 0u) {
        return -1;
    }
    if (view->blocks_per_row != ((view->cols + 63u) >> 6) ||
        (uint64_t)view->rows * (uint64_t)view->blocks_per_row != (uint64_t)view->hdr.num_blocks) {
        return -1;
    }
    if (view->row_m_f16 == NULL || view->row_exp2 == NULL ||
        view->col_m_f16 == NULL || view->col_exp2 == NULL ||
        view->codes_u8 == NULL || view->block_scales == NULL) {
        return -1;
    }
    const uint64_t c_stride = (uint64_t)scar_core_sci2d_code_stride(view->hdr.codec_mode);
    if (c_stride == 0ULL) {
        return -1;
    }
    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ) == 0u) {
        return -1;
    }
    if ((view->subflags2d & ~SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK) != 0u) {
        return -1;
    }
    if (((view->subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) &&
        view->hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return -1;
    }
    uint32_t fwht_w = 64u;
    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) {
        fwht_w = scar_core_sci2d_fwht_wide_width(view->cols);
        if (fwht_w == 0u) return -1;
    } else if (scar_core_sci2d_is_e8h10(view->hdr.codec_mode) != 0) {
        return -1; /* E8H_14B_PURE mandates FWHT_WIDE (cols % 512 == 0) */
    }
    const int has_tile512 = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != 0u) ? 1 : 0;
    if (has_tile512) {
        if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) == 0u ||
            scar_core_sci2d_fwht_wide_width(view->cols) == 0u) {
            return -1;
        }
    }
    uint32_t deq_off    = scar_bv6_u8_offset_or(view, view->row_m_f16, 0u);
    uint32_t codes_off  = scar_bv6_u8_offset_or(view, view->codes_u8, 0u);
    uint32_t scales_off = scar_bv6_u8_offset_or(view, view->block_scales, 0u);
    if (deq_off < 128u || codes_off < 128u || scales_off < 128u ||
        ((deq_off | codes_off | scales_off) & 63u) != 0u) {
        return -1;
    }
    const uint64_t vlen64     = (uint64_t)view->byte_len;
    const uint64_t deq_bytes  = ((uint64_t)view->rows + (uint64_t)view->cols) * 4ULL;
    const uint64_t code_bytes = (uint64_t)view->hdr.num_blocks * c_stride;
    const uint64_t sc_elem    = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 2ULL : 4ULL;
    const uint64_t num_scales = scar_core_sci2d_num_scales_u64((uint64_t)view->hdr.num_blocks, view->subflags2d);
    const uint64_t sc_bytes   = num_scales * sc_elem;
    if ((uint64_t)deq_off > vlen64 || deq_bytes > vlen64 - (uint64_t)deq_off ||
        (uint64_t)codes_off > vlen64 || code_bytes > vlen64 - (uint64_t)codes_off ||
        (uint64_t)scales_off > vlen64 || sc_bytes > vlen64 - (uint64_t)scales_off) {
        return -1;
    }
    if (view->row_exp2  != view->row_m_f16 + (size_t)view->rows * 2u ||
        view->col_m_f16 != view->row_exp2  + (size_t)view->rows * 2u ||
        view->col_exp2  != view->col_m_f16 + (size_t)view->cols * 2u) {
        return -1;
    }
    uint32_t shells_off = 0u;
    if (scar_core_sci2d_has_aux_u16(view->hdr.codec_mode, view->subflags2d) != 0) {
        shells_off = scar_bv6_u8_offset_or(view, view->e8_shells_u16, 0u);
        const uint64_t sh_bytes = (uint64_t)view->hdr.num_blocks * 2ULL;
        const uint64_t exp_sh_off = (uint64_t)codes_off + scar_core_align64_u64(code_bytes);
        if (shells_off < 128u || (shells_off & 63u) != 0u ||
            (uint64_t)shells_off != exp_sh_off ||
            (uint64_t)shells_off > vlen64 || sh_bytes > vlen64 - (uint64_t)shells_off) {
            return -1;
        }
    }
    uint32_t sr = view->hdr2d.scar_rank;
    if (sr > 64u) return -1;
    if (((view->subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) && sr == 0u) return -1;
    uint32_t gamma_off = 0u, ta_off = 0u, tb_off = 0u;
    if (sr > 0u) {
        gamma_off = scar_bv6_u8_offset_or(view, view->gamma_ranks, 0u);
        ta_off    = scar_bv6_u8_offset_or(view, view->ta_2bit, 0u);
        tb_off    = scar_bv6_u8_offset_or(view, view->tb_2bit, 0u);
        const int is_i4s = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
        const uint64_t gm_bytes = (uint64_t)sr * 4ULL;
        const uint64_t ta_bytes = is_i4s
            ? scar_core_int4_blk64_slab_bytes(sr, view->cols)
            : scar_op_ta_bytes(sr, view->cols);
        const uint64_t tb_bytes = is_i4s
            ? scar_core_int4_blk64_slab_bytes(sr, view->rows)
            : scar_op_tb_bytes(view->rows, sr);
        if (gamma_off < 128u || ta_off < 128u || tb_off < 128u ||
            ((gamma_off | ta_off | tb_off) & 63u) != 0u ||
            (uint64_t)gamma_off > vlen64 || gm_bytes > vlen64 - (uint64_t)gamma_off ||
            (uint64_t)ta_off > vlen64 || ta_bytes > vlen64 - (uint64_t)ta_off ||
            (uint64_t)tb_off > vlen64 || tb_bytes > vlen64 - (uint64_t)tb_off) {
            return -1;
        }
    }
    uint32_t num_sp = 0u, sp_off = 0u;
    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16) != 0u) {
        num_sp = view->hdr.num_spikes;
        sp_off = scar_bv6_u8_offset_or(view, view->col_spike_ids, 0u);
        if (num_sp == 0u || num_sp > view->cols || sp_off < 128u || (sp_off & 63u) != 0u ||
            view->col_spike_vals_f16 == NULL) {
            return -1;
        }
        const uint64_t sp_vals_rel = scar_core_col_spike_vals_rel_off(num_sp);
        const uint64_t sp_bytes    = sp_vals_rel + (uint64_t)num_sp * (uint64_t)view->rows * 2ULL;
        if ((uint64_t)sp_off > vlen64 || sp_bytes > vlen64 - (uint64_t)sp_off ||
            view->col_spike_vals_f16 != view->col_spike_ids + (size_t)sp_vals_rel) {
            return -1;
        }
        for (uint32_t k = 0u; k < num_sp; ++k) {
            uint32_t cid = 0u;
            memcpy(&cid, view->col_spike_ids + (size_t)k * sizeof(uint32_t), sizeof(uint32_t));
            if (cid >= view->cols) return -1;
        }
    }
    /* Reject negative Gate G0 blocks combined with scar/col-spike/SCALE_TILE512 (exact block-zeroing contract) */
    if (sr > 0u || num_sp > 0u || has_tile512) {
        const uint32_t step = has_tile512 ? 8u : 1u;
        for (uint32_t b = 0u; b < view->hdr.num_blocks; b += step) {
            if (scar_bv6_block_scale(view, b) < 0.0f) return -1;
        }
    }

    memset(out_p, 0, sizeof(*out_p));
    out_p->rows           = view->rows;
    out_p->cols           = view->cols;
    out_p->blocks_per_row = view->blocks_per_row;
    out_p->codec_mode     = view->hdr.codec_mode;
    out_p->subflags2d     = view->subflags2d;
    out_p->scar_rank      = sr;
    out_p->fwht_width     = fwht_w;
    out_p->num_col_spikes = num_sp;
    out_p->deq_offset     = deq_off;
    out_p->codes_offset   = codes_off;
    out_p->shells_offset  = shells_off;
    out_p->scales_offset  = scales_off;
    out_p->gamma_offset   = gamma_off;
    out_p->ta_offset      = ta_off;
    out_p->tb_offset      = tb_off;
    out_p->spikes_offset  = sp_off;
    return 0;
}

/* Single-source SC2DSCAR v2 GPU batch Block-64 quantize parameter builder (shared by Metal & CUDA) */
static inline void scar_sci2d_build_quant_params(
    uint32_t num_blocks,
    uint32_t codec_mode,
    int biorthogonal,
    int has_signs64,
    int has_out_rec,
    int emit_g0_mask,
    int init_by_rms,
    ScarGpuSci2DQuantParams* out_p
) {
    if (out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->num_blocks   = num_blocks;
    out_p->codec_mode   = codec_mode;
    out_p->biorthogonal = (biorthogonal != 0) ? 1u : 0u;
    out_p->has_signs64  = (has_signs64 != 0) ? 1u : 0u;
    out_p->has_out_rec  = (has_out_rec != 0) ? 1u : 0u;
    out_p->emit_g0_mask = (emit_g0_mask != 0) ? 1u : 0u;
    out_p->init_by_rms  = (init_by_rms != 0) ? 1u : 0u;
    out_p->pad0         = 0u;
}

/* Single-source builders for P5 GPU scientific encode ABI structs (shared by Metal & CUDA) */
static inline void scar_sci2d_build_enc_prep_params(
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    int preserve_exact_zeros,
    uint32_t num_blocks,
    uint32_t col_first,
    int allow_block_mean,
    ScarGpuSci2DEncPrepParams* out_p
) {
    if (out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->rows                 = rows;
    out_p->cols                 = cols;
    out_p->blocks_per_row       = bpr;
    out_p->preserve_exact_zeros = (preserve_exact_zeros != 0) ? 1u : 0u;
    out_p->num_blocks           = num_blocks;
    out_p->col_first            = col_first;
    out_p->allow_block_mean     = (allow_block_mean != 0) ? 1u : 0u;
}

static inline void scar_sci2d_build_enc_rec_params(
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    uint32_t eff_rank,
    uint32_t num_blocks,
    uint32_t codec_mode,
    ScarGpuSci2DEncRecParams* out_p
) {
    if (out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->rows           = rows;
    out_p->cols           = cols;
    out_p->blocks_per_row = bpr;
    out_p->eff_rank       = eff_rank;
    out_p->num_blocks     = num_blocks;
    out_p->codec_mode     = codec_mode;
}

static inline void scar_nd_build_gram_params(
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t step_m,
    int has_zfiber,
    float gs1,
    float gs2,
    ScarGpuNdGramParams* out_p
) {
    if (out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->d0         = d0;
    out_p->m_spatial  = m_spatial;
    out_p->step_m     = step_m;
    out_p->has_zfiber = (has_zfiber != 0) ? 1u : 0u;
    out_p->gs1_bits   = scar_f32_to_bits(gs1);
    out_p->gs2_bits   = scar_f32_to_bits(gs2);
}

/* Single-source fail-closed SC2DSCAR v2 encode validator (shared by CPU, Metal & CUDA) */
static inline int scar_sci2d_validate_encode_args(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg_in,
    const void* dst,
    size_t dst_cap,
    ScarSci2DConfig* out_cfg,
    uint32_t* out_padded_cols,
    uint32_t* out_bpr,
    uint32_t* out_num_blocks
) {
    if (src == NULL || rows == 0u || cols == 0u || cols > UINT32_MAX - 63u) return -1;
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    uint64_t padded64 = SCAR_ALIGN64_U64(cols);
    uint64_t num_blocks64 = (uint64_t)rows * (padded64 >> 6);
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL ||
        numel64 > (uint64_t)(SIZE_MAX - 192u) / (uint64_t)sizeof(float) ||
        num_blocks64 == 0ULL || num_blocks64 > (uint64_t)UINT32_MAX ||
        num_blocks64 > (uint64_t)(SIZE_MAX / (64u * sizeof(float)))) {
        return -1;
    }
    if (dst != NULL) {
        if (dst_cap == 0u) return -1;
        /* Reject host aliasing between src and dst via canonical scar_byte_ranges_overlap */
        if (scar_byte_ranges_overlap(src, (size_t)numel64 * sizeof(float), dst, dst_cap)) return -1;
    }
    ScarSci2DConfig cfg;
    if (cfg_in != NULL) cfg = *cfg_in;
    else scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    if (cfg.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && cfg.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return -1;
    }
    if (scar_sci2d_config_validate_tolerances(cfg.max_rel_err, cfg.abs_tolerance) != 0) {
        return -1;
    }
    if (cfg.max_scar_rank > 64u) cfg.max_scar_rank = 64u;
    if (out_cfg != NULL)         *out_cfg         = cfg;
    if (out_padded_cols != NULL) *out_padded_cols = (uint32_t)padded64;
    if (out_bpr != NULL)         *out_bpr         = (uint32_t)(padded64 >> 6);
    if (out_num_blocks != NULL)  *out_num_blocks  = (uint32_t)num_blocks64;
    return 0;
}

/* Single-source fail-closed predicate: returns 1 iff view uses only legacy scientific GPU modes
 * (D4_VQ4 or GOSSET_E8 and subflags within SCAR_SCI2D_SUBFLAG_LEGACY_MASK 0x03FFu). */
static inline int scar_sci2d_is_legacy_v2_mode(const ScarBlockViewV6* view) {
    if (view == NULL || !view->is_2d) return 0;
    if (view->hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 &&
        view->hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return 0;
    }
    return ((view->subflags2d & ~SCAR_SCI2D_SUBFLAG_LEGACY_MASK) == 0u) ? 1 : 0;
}

/* Single-source fail-closed SC2DSCAR v2 geometry & block_means_f16 view validator (shared by decode, gather, O(1) read & ND):
 * enforces valid 2D dimensions, num_blocks == rows * bpr > 0, exact canonical 4B-aligned offset, & uintptr_t-safe bounds. */
static inline int scar_sci2d_validate_block_means_view(const ScarBlockViewV6* view) {
    if (view == NULL || view->base_ptr == NULL || !view->is_2d || view->byte_len < 128u) return -1;
    if (view->rows == 0u || view->cols == 0u || view->cols > UINT32_MAX - 63u) return -1;
    uint32_t exp_bpr = (view->cols + 63u) >> 6;
    if (view->blocks_per_row != exp_bpr || view->hdr.num_blocks == 0u ||
        (uint64_t)view->rows * (uint64_t)exp_bpr != (uint64_t)view->hdr.num_blocks) {
        return -1;
    }
    if ((view->subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) == 0u) return 0;
    if ((view->subflags2d & (SCAR_SCI2D_SUBFLAG_RAW_BYPASS | SCAR_SCI2D_SUBFLAG_FP16_SCALES | SCAR_SCI2D_SUBFLAG_SCALE_TILE512)) != 0u) return -1;
    if (view->block_means_f16 == NULL) return -1;
    uintptr_t base_u = (uintptr_t)view->base_ptr;
    uintptr_t bm_u   = (uintptr_t)view->block_means_f16;
    if (bm_u < base_u || bm_u - base_u > view->byte_len) return -1;
    if (view->hdr.scales_offset < 128u || (view->hdr.scales_offset & 63u) != 0u) return -1;
    uint64_t exp_bm_off = (uint64_t)view->hdr.scales_offset
                        + (uint64_t)view->hdr.num_blocks * 4ULL
                        + (((view->subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u) ? (256ULL * 16ULL) : 0ULL);
    uint64_t bm_off   = (uint64_t)(size_t)(bm_u - base_u);
    uint64_t bm_bytes = (uint64_t)view->hdr.num_blocks * 2ULL;
    if (bm_off != exp_bm_off || bm_off > (uint64_t)UINT32_MAX || (bm_off & 3ULL) != 0ULL ||
        bm_off > (uint64_t)view->byte_len || bm_bytes > (uint64_t)view->byte_len - bm_off) {
        return -1;
    }
    return 0;
}

/* Single-source fail-closed SC2DSCAR v2 full-matrix GPU decode validator (shared by Metal & CUDA) */
static inline int scar_sci2d_validate_decode_args(
    const ScarBlockViewV6* view,
    const void* out_mat,
    size_t out_numel_cap,
    size_t* out_numel,
    size_t* out_bytes
) {
    if (view == NULL || view->base_ptr == NULL || view->byte_len < 128u ||
        !view->is_2d || view->rows == 0u || view->cols == 0u ||
        view->blocks_per_row == 0u || view->hdr.num_blocks == 0u || out_mat == NULL) {
        return -1;
    }
    if (!scar_sci2d_is_legacy_v2_mode(view)) return -1;
    if (scar_sci2d_validate_block_means_view(view) != 0) return -1;
    if ((size_t)view->rows > SIZE_MAX / (size_t)view->cols) return -1;
    size_t numel = (size_t)view->rows * (size_t)view->cols;
    if (numel == 0u || out_numel_cap < numel || numel > SIZE_MAX / sizeof(float)) return -1;
    if (out_numel != NULL) *out_numel = numel;
    if (out_bytes != NULL) *out_bytes = numel * sizeof(float);
    return 0;
}

/* Single-source fail-closed SC2DSCAR v2 O(1) GPU gather validator (shared by Metal & CUDA) */
static inline int scar_sci2d_validate_gather_args(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    const float* out_blocks64
) {
    if (view == NULL || view->base_ptr == NULL || view->byte_len < 128u ||
        !view->is_2d || view->rows == 0u || view->cols == 0u ||
        view->blocks_per_row == 0u || view->hdr.num_blocks == 0u) {
        return -1;
    }
    if (!scar_sci2d_is_legacy_v2_mode(view)) return -1;
    if (scar_sci2d_validate_block_means_view(view) != 0) return -1;
    if (num_queries == 0u) return 0;
    if (row_indices == NULL || col_block_indices == NULL || out_blocks64 == NULL) return -1;
    if (num_queries > (size_t)UINT32_MAX || num_queries > SIZE_MAX / (64u * sizeof(float))) return -1;
    return 0;
}

/* Precomputed extended SC2DSCAR v2 serialization spec (Route 1 E8-MS / INT4-B64 / FWHT-Wide / COL_SPIKE_FP16).
 * Caller supplies pre-quantized arrays; scar_sci2d_pack_precomputed_to_buf validates all invariants and
 * seals a canonical Law-1 SC2DSCAR v2 blob readable by scar_block_view_v6_bind & scar_sci2d_decode_from_buf. */
typedef struct {
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        codec_mode;          /* 0=D4_VQ4, 1=GOSSET_E8, 2=INT4_BLK64, 3=TWISTED_DUAL_E8, 4=RACE4_TWISTED_E8, 5=TWISTED_TRIPLE_E8, 6=JOINT_RACE4_E8, 7=E8H_12B, 8=HOLO4_E8H_14B, 9=E8H_14B_PURE */
    uint32_t        subflags2d;          /* BILATERAL_DEQ + optional FP16_SCALES/E8_MULTISHELL/INT4_SCAR/FWHT_WIDE/COL_SPIKE_FP16/SCALE_TILE512 */
    uint32_t        scar_rank;           /* 0..64 */
    const uint16_t* row_m_f16;           /* [rows] */
    const int16_t*  row_exp2;            /* [rows] */
    const uint16_t* col_m_f16;           /* [cols] */
    const int16_t*  col_exp2;            /* [cols] */
    const uint8_t*  codes_u8;            /* [num_blocks * code_stride] */
    const uint16_t* e8_shells_u16;       /* [num_blocks] iff E8_MULTISHELL, RACE4/JOINT_RACE4/HOLO4_E8H rot_sel, or E8H_14B_PURE oi_hi2 */
    const void*     block_scales;        /* uint16_t[num_blocks>>3] if SCALE_TILE512, uint16_t[num_blocks] if FP16_SCALES, else float[num_blocks] */
    const float*    gamma_ranks;         /* [scar_rank] iff scar_rank > 0 */
    const uint8_t*  ta_slab;             /* 2-bit [r, (cols+3)>>2] or INT4-B64 slab [r, cols] iff scar_rank > 0 */
    const uint8_t*  tb_slab;             /* 2-bit [rows, (r+3)>>2] or INT4-B64 slab [r, rows] iff scar_rank > 0 */
    uint32_t        num_col_spikes;      /* K iff COL_SPIKE_FP16 (0 < K <= cols) */
    const uint32_t* col_spike_ids;       /* [K] strictly ascending < cols */
    const uint16_t* col_spike_vals_f16;  /* [K * rows] column-major */
} ScarSci2DPrecomputedSpec;

int scar_fwht_wide_inplace_f32(float* x, uint32_t width);

size_t scar_sci2d_pack_precomputed_to_buf(
    const ScarSci2DPrecomputedSpec* spec,
    uint8_t* dst,
    size_t dst_cap
);

/* Extended SC2DSCAR v2 encoder configuration (E8-MultiShell / INT4-B64 / FWHT-Wide / INT4_SCAR / COL_SPIKE_FP16 / Calibrated Ruiz & 2-Pass Coupled Scar). */
typedef struct {
    uint32_t     codec_mode;          /* 0=D4_VQ4, 1=GOSSET_E8, 2=INT4_BLK64, 3=TWISTED_DUAL_E8, 4=RACE4_TWISTED_E8, 5=TWISTED_TRIPLE_E8, 6=JOINT_RACE4_E8, 7=E8H_12B, 8=HOLO4_E8H_14B, 9=E8H_14B_PURE */
    uint32_t     use_fp16_scales;     /* 1 = FP16 block scales, 0 = FP32 */
    uint32_t     use_e8_multishell;   /* 1 = E8-MultiShell (requires GOSSET_E8) */
    uint32_t     use_fwht_wide;       /* 1 = FWHT-512/1024 pre-rotation (auto-disabled if cols % 512 != 0 when auto) */
    uint32_t     scar_rank;           /* 0..64 residual low-rank scar */
    uint32_t     use_int4_scar;       /* 1 = INT4-B64 scar (requires scar_rank > 0), 0 = 2-bit ternary scar */
    uint32_t     num_col_spikes;      /* 0..cols top outlier columns preserved exact in FP16 */
    const float* col_importance_opt;  /* Optional [cols] upstream channel RMS s_c (NULL = standard unweighted Ruiz) */
    float        col_imp_alpha;       /* Importance exponent in [0.0f, SCAR_SCI2D_IMP_ALPHA_MAX_F32] (0.0f = off) */
    uint32_t     coupled_scar_passes; /* 0 or 1 = 1-pass; 2 = monotonic 2-pass coupled Lattice <-> (2-bit or INT4-B64) Scar refinement */
} ScarSci2DExtConfig;

void scar_sci2d_default_ext_config(ScarSci2DExtConfig* cfg, uint32_t codec_mode);

/* Encodes [rows, cols] float32 matrix into extended SC2DSCAR v2 container (0 on error).
 * Pass dst == NULL for exact/upper-bound required bytes; streams low-RAM when scar_rank == 0 && num_col_spikes == 0. */
size_t scar_sci2d_encode_extended_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DExtConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
);

int scar_block_view_v6_bind(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarBlockViewV6* out_view
);

int scar_block_view_v6_bind_mmap(
    const ScarMmapView* mmap_view,
    int verify_crc,
    ScarBlockViewV6* out_view
);

int scar_v6_read_2d_block_o1(
    const ScarBlockViewV6* view,
    uint32_t row_idx,
    uint32_t col_block_idx,
    float out_block64[64]
);

int scar_v6_gather_2d_blocks_o1(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    float* out_blocks64
);

/* Optional Hardware Zero-Copy Accelerators (linked when Metal/CUDA target built) */
int scar_metal_sci2d_gather_blocks_zerocopy(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    float* out_blocks64
);

int scar_metal_sci2d_decode_zerocopy(
    const ScarBlockViewV6* view,
    float* out_mat,                 /* [view->rows * view->cols] row-major */
    size_t out_numel_cap
);

int scar_metal_sci2d_quantize_blocks_zerocopy(
    const float* blocks64_in,       /* [num_blocks * 64] contiguous */
    size_t num_blocks,
    uint32_t codec_mode,            /* SCAR_SCI2D_CODEC_D4_VQ4 or SCAR_SCI2D_CODEC_GOSSET_E8 */
    int biorthogonal,
    int init_by_rms,
    int emit_g0_mask,
    const float (*d4_lut_opt)[4],   /* Optional [256][4] (NULL -> default symmetric SC2DSCAR D4 LUT) */
    const float* signs64_opt,       /* Optional [64] (NULL -> no sign pre/post modulation) */
    uint8_t* out_codes,             /* [num_blocks * (E8?8:16)] */
    float* out_scales,              /* [num_blocks] */
    float* out_rec_opt              /* Optional [num_blocks * 64] CHG-05 post-butterfly rec */
);

/* Round P5: Full End-to-End Apple Metal Zero-Copy SC2DSCAR v2 Encode (returns encoded bytes or 0 on error) */
size_t scar_metal_sci2d_encode_zerocopy(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
);

int scar_metal_oblique_proj_apply_zerocopy(
    const float* u_j,               /* [dim, eff_rank] row-major */
    const float* u_tilde_j,         /* [dim, eff_rank] row-major */
    const float* in_d_by_t,         /* [dim, num_frames] row-major (may alias out_d_by_t) */
    float* out_d_by_t,              /* [dim, num_frames] row-major */
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
);

int scar_cuda_sci2d_gather_blocks_async(
    const ScarBlockViewV6* view,
    const uint8_t* d_blob_base,     /* Device-resident 8B-aligned container bytes (REQUIRED, non-NULL; fails closed on host/NULL) */
    const uint32_t* d_row_indices,
    const uint32_t* d_col_block_indices,
    size_t num_queries,
    float* d_out_blocks64,
    void* cuda_stream_opaque
);

int scar_cuda_sci2d_decode_async(
    const ScarBlockViewV6* view,
    const uint8_t* d_blob_base,     /* Device-resident 8B-aligned container bytes (REQUIRED, non-NULL) */
    float* d_out_mat,               /* Device-resident [view->rows * view->cols] row-major */
    size_t out_numel_cap,
    void* cuda_stream_opaque
);

int scar_cuda_sci2d_quantize_blocks_async(
    const float* d_blocks64_in,     /* Device [num_blocks * 64] */
    size_t num_blocks,
    uint32_t codec_mode,            /* SCAR_SCI2D_CODEC_D4_VQ4 or SCAR_SCI2D_CODEC_GOSSET_E8 */
    int biorthogonal,
    int init_by_rms,
    int emit_g0_mask,
    const float* d_d4_lut_opt,      /* Optional device [256*4] (NULL -> canonical SC2DSCAR D4 LUT) */
    const float* d_signs64_opt,     /* Optional device [64] (NULL -> no sign pre/post modulation) */
    uint8_t* d_out_codes,           /* Device [num_blocks * (E8?8:16)] */
    float* d_out_scales,            /* Device [num_blocks] */
    float* d_out_rec_opt,           /* Optional device [num_blocks * 64] */
    void* cuda_stream_opaque
);

/* Round P5: 100% Zero-Sync Device-to-Device SC2DSCAR v2 Core Encode (Classify+Infill -> FP64 Ruiz -> Pad64 -> Block-64 Quantize) */
typedef struct {
    uint8_t*  d_block_is_g0;        /* Device [num_blocks] */
    uint64_t* d_block_zmask;        /* Device [num_blocks] */
    uint64_t* d_block_nzero;        /* Device [num_blocks] */
    uint64_t* d_block_nan;          /* Device [num_blocks] */
    uint16_t* d_row_m_f16;          /* Device [rows] */
    int16_t*  d_row_exp2;           /* Device [rows] */
    uint16_t* d_col_m_f16;          /* Device [cols] */
    int16_t*  d_col_exp2;           /* Device [cols] */
    uint8_t*  d_codes;              /* Device [num_blocks * (E8 ? 8 : 16)] */
    float*    d_scales;             /* Device [num_blocks] */
    uint32_t* d_rec_bits_opt;       /* Optional device [rows * cols] IEEE-754 reconstructed bits */
    uint32_t* d_meta_counts;        /* Device [4] (or [8] when d_block_means_f16_opt != NULL):
                                     * {partial_z, neg_zero, nan, col_first, dc_q8_sum_lo, act_blks, dc_q8_sum_hi, use_blk_mean} */
    uint32_t* d_row_amax_u32_opt;   /* Optional device [rows] raw IEEE-754 abs-max bits */
    uint32_t* d_col_amax_u32_opt;   /* Optional device [cols] raw IEEE-754 abs-max bits */
    uint16_t* d_block_means_f16_opt;/* Optional device [num_blocks] Q8 auto-gated fp16 block means */
} ScarCudaSci2DEncCoreOut;

int scar_cuda_sci2d_encode_core_async(
    const float* d_src,             /* Device [rows * cols] row-major */
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,            /* SCAR_SCI2D_CODEC_D4_VQ4 or SCAR_SCI2D_CODEC_GOSSET_E8 */
    int biorthogonal,
    int preserve_exact_zeros,       /* -1/1 = Option B coastal, 0 = off */
    const float* d_d4_lut_opt,      /* Optional device [256*4] (NULL -> canonical SC2DSCAR D4 LUT) */
    const float* d_signs64_opt,     /* Optional device [64] (NULL -> canonical SC2DSCAR signs64) */
    const ScarCudaSci2DEncCoreOut* out_dev,
    void* cuda_stream_opaque
);

/* Round P5: Full End-to-End NVIDIA CUDA SC2DSCAR v2 Encode into host CRC32-sealed buffer (returns bytes or 0) */
size_t scar_cuda_sci2d_encode_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg,
    uint8_t* dst,
    size_t dst_cap,
    void* cuda_stream_opaque
);

int scar_cuda_oblique_proj_apply_async(
    const float* d_u_j,             /* [dim, eff_rank] device */
    const float* d_u_tilde_j,       /* [dim, eff_rank] device */
    const float* d_in_d_by_t,       /* [dim, num_frames] device (may alias d_out_d_by_t) */
    float* d_out_d_by_t,            /* [dim, num_frames] device */
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank,
    void* cuda_stream_opaque
);

int scar_cuda_gram_sym_f32_async(
    const float* d_mat,             /* Device [rows, cols] row-major (computes G = M M^T [rows, rows]) */
    float* d_gram,                  /* Device [rows, rows] row-major symmetric output */
    uint32_t rows,
    uint32_t cols,
    void* cuda_stream_opaque
);

/* ============================================================================
 * 4. ScarCodecND & SCARNDv1 3D/N-D Spectral-Tucker Container (MIG-03, Quebra 7)
 *    SCAR_ND_MAX_DIMS, SCAR_ND_MAX_D0, and SCAR_ND_FLAG_* live canonically
 *    in scar_math_2e_core.inc (shared by C11, C++20, CUDA & Metal MSL).
 * ============================================================================ */

typedef struct {
    char     magic[8];          /* "SCARNDv1" */
    uint32_t version;           /* 1 */
    uint32_t ndim;              /* 3 .. 32 */
    uint32_t k_spec;            /* Spectral rank <= shape[0] */
    uint32_t flags;             /* SCAR_ND_FLAG_* */
    uint32_t num_3d_spikes;
    uint32_t shape_offset;      /* 64B-aligned uint64_t shape[ndim] */
    uint32_t u_spec_offset;     /* 64B-aligned float U_spec[D0 * k_spec] */
    uint32_t zfiber_offset;     /* 64B-aligned uint64_t zero_fiber_u64[(M+63)/64] */
    uint32_t spikes3d_offset;   /* 64B-aligned ScarND3DSpike[num_3d_spikes] */
    uint32_t sc2d_offset;       /* 64B-aligned embedded SC2DSCAR v2 blob */
    uint32_t sc2d_len;
    uint32_t nanmask_offset;    /* 64B-aligned NAN_FIBER / POPCNT_NANMASK offset (0 if neither flag set) */
    uint32_t payload_crc32;     /* CRC32 over [64 .. EOF) */
    uint32_t hdr_crc32;         /* CRC32 over [0 .. 59] */
} ScarContainerHeaderNDv1;

typedef char scar_assert_nd_hdr_64b[(sizeof(ScarContainerHeaderNDv1) == 64) ? 1 : -1];

typedef struct {
    uint32_t flat_idx;
    float    exact_val;
} ScarND3DSpike;

typedef struct {
    uint32_t        spectral_rank;
    uint32_t        max_3d_spikes;
    ScarSci2DConfig spatial_cfg;
} ScarNDConfig;

typedef struct {
    const uint8_t*          base_ptr;
    size_t                  byte_len;
    ScarContainerHeaderNDv1 hdr;
    uint64_t                shape[SCAR_ND_MAX_DIMS];
    uint32_t                d0;
    uint32_t                d1;
    uint32_t                d2_flat;
    /* CHG-03: Alignment-safe const uint8_t* views */
    const uint8_t*          u_spec;            /* float[d0, k_spec] */
    const uint8_t*          zero_fiber_u64;    /* uint64_t[(d1*d2_flat + 63)/64] */
    const uint8_t*          nan_fiber_u64;     /* Optional uint64_t[(d1*d2_flat + 63)/64] iff NAN_FIBER */
    uint32_t                nan_popcnt_offset; /* Byte offset to POPCNT_NANMASK section (0 if unset) */
    const uint8_t*          nan_dir_u64;       /* Optional POPCNT directory uint64_t[nan_dir_words] */
    const uint8_t*          nan_words_u64;     /* Optional POPCNT words uint64_t[nan_active_cnt] */
    const uint8_t*          nan_prefix_u32;    /* Optional POPCNT prefix uint32_t[nan_dir_words] */
    uint32_t                nan_dir_words;
    uint32_t                nan_active_cnt;
    const uint8_t*          spikes3d;          /* ScarND3DSpike[num_3d_spikes] sorted by flat_idx */
    const uint8_t*          raw_bypass_f32;    /* float[d0*d1*d2_flat] */
    ScarBlockViewV6         spatial_view;
} ScarNDMmapView;

static inline float scar_nd_u_spec_f32(const ScarNDMmapView* v, size_t idx) {
    float x = 0.0f;
    if (v != NULL && v->u_spec != NULL && idx < (size_t)v->d0 * (size_t)v->hdr.k_spec) {
        memcpy(&x, v->u_spec + idx * sizeof(float), sizeof(float));
    }
    return x;
}
static inline ScarND3DSpike scar_nd_spike3d(const ScarNDMmapView* v, uint32_t idx) {
    ScarND3DSpike s;
    s.flat_idx  = 0u;
    s.exact_val = 0.0f;
    if (v != NULL && v->spikes3d != NULL && idx < v->hdr.num_3d_spikes) {
        memcpy(&s, v->spikes3d + (size_t)idx * sizeof(ScarND3DSpike), sizeof(ScarND3DSpike));
    }
    return s;
}

void   scar_nd_default_config(ScarNDConfig* cfg, uint32_t spectral_rank, uint32_t codec_mode);
size_t scar_nd_max_encoded_bytes(const uint64_t* shape, uint32_t ndim, const ScarNDConfig* cfg);

size_t scar_nd_encode_to_buf(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
);

int scar_nd_bind_view(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarNDMmapView* out_view
);

size_t scar_nd_decode_from_buf(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap,
    uint64_t out_shape_opt[SCAR_ND_MAX_DIMS],
    uint32_t* out_ndim_opt
);

int scar_nd_decode_voxel_strip_o1(
    const ScarNDMmapView* view,
    uint32_t y_idx,
    uint32_t x_idx,
    float* out_strip_d0
);

int scar_nd_write_file(
    const char* path,
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg
);

/* Single-source fail-closed SCARNDv1 view layout & canonical pointer validator (shared by O(1) strip & GPU decode) */
static inline int scar_nd_validate_view_layout(
    const ScarNDMmapView* view,
    size_t* out_m_spatial,
    size_t* out_total
) {
    if (view == NULL || view->base_ptr == NULL || view->byte_len < 128u) {
        return -1;
    }
    if (view->d0 == 0u || view->d0 > SCAR_ND_MAX_D0 || view->d1 == 0u || view->d2_flat == 0u) {
        return -1;
    }
    if ((uint64_t)view->d1 > (uint64_t)UINT32_MAX / (uint64_t)view->d2_flat) return -1;
    uint64_t m_sp64 = (uint64_t)view->d1 * (uint64_t)view->d2_flat;
    if ((uint64_t)view->d0 > 0x7FFFFFFFULL / m_sp64) return -1;
    uint64_t tot64 = (uint64_t)view->d0 * m_sp64;
    if (tot64 == 0ULL || tot64 > (uint64_t)SIZE_MAX / (uint64_t)sizeof(float)) return -1;

    if ((view->hdr.flags & ~SCAR_ND_FLAG_KNOWN_MASK) != 0u) return -1;
    if ((view->hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        if (view->hdr.flags != SCAR_ND_FLAG_RAW_BYPASS || view->hdr.num_3d_spikes != 0u ||
            view->hdr.k_spec != 0u || view->hdr.u_spec_offset != 0u ||
            view->hdr.zfiber_offset != 0u || view->hdr.spikes3d_offset != 0u ||
            view->hdr.nanmask_offset != 0u || view->nan_popcnt_offset != 0u ||
            view->nan_dir_words != 0u || view->nan_active_cnt != 0u) {
            return -1;
        }
        uint64_t raw_bytes = tot64 * 4ULL;
        if (view->hdr.sc2d_offset < 64u || (view->hdr.sc2d_offset & 63u) != 0u ||
            (uint64_t)view->hdr.sc2d_len != raw_bytes ||
            (uint64_t)view->hdr.sc2d_offset > (uint64_t)view->byte_len ||
            raw_bytes > (uint64_t)view->byte_len - (uint64_t)view->hdr.sc2d_offset) {
            return -1;
        }
    } else {
        uint32_t k_spec = view->hdr.k_spec;
        if (k_spec == 0u || k_spec > view->d0 || k_spec > SCAR_ND_MAX_D0) return -1;
        if (view->d2_flat > UINT32_MAX - 63u) return -1;
        if (((view->hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) != 0u) != (view->hdr.num_3d_spikes > 0u)) return -1;
        uint64_t uspec_bytes = (uint64_t)view->d0 * (uint64_t)k_spec * 4ULL;
        if (view->hdr.u_spec_offset < 64u || (view->hdr.u_spec_offset & 63u) != 0u ||
            (uint64_t)view->hdr.u_spec_offset > (uint64_t)view->byte_len ||
            uspec_bytes > (uint64_t)view->byte_len - (uint64_t)view->hdr.u_spec_offset) {
            return -1;
        }
        if ((view->hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) {
            uint64_t zf_bytes = ((m_sp64 + 63ULL) >> 6) * 8ULL;
            if (view->hdr.zfiber_offset < 64u || (view->hdr.zfiber_offset & 63u) != 0u ||
                (uint64_t)view->hdr.zfiber_offset > (uint64_t)view->byte_len ||
                zf_bytes > (uint64_t)view->byte_len - (uint64_t)view->hdr.zfiber_offset ||
                view->zero_fiber_u64 != view->base_ptr + view->hdr.zfiber_offset) {
                return -1;
            }
        } else if (view->hdr.zfiber_offset != 0u || view->zero_fiber_u64 != NULL) {
            return -1;
        }
        {
            int has_nf = ((view->hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) ? 1 : 0;
            int has_np = ((view->hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) ? 1 : 0;
            if (has_nf || has_np) {
                uint64_t nf_bytes = has_nf ? (((m_sp64 + 63ULL) >> 6) * 8ULL) : 0ULL;
                if (view->hdr.nanmask_offset < 64u || (view->hdr.nanmask_offset & 63u) != 0u ||
                    (uint64_t)view->hdr.nanmask_offset > (uint64_t)view->byte_len) {
                    return -1;
                }
                if (has_nf) {
                    if (nf_bytes > (uint64_t)view->byte_len - (uint64_t)view->hdr.nanmask_offset ||
                        view->nan_fiber_u64 != view->base_ptr + view->hdr.nanmask_offset) {
                        return -1;
                    }
                } else if (view->nan_fiber_u64 != NULL) {
                    return -1;
                }
                if (has_np) {
                    uint64_t np_off64 = has_nf
                        ? ((uint64_t)view->hdr.nanmask_offset + SCAR_ALIGN64_U64(nf_bytes))
                        : (uint64_t)view->hdr.nanmask_offset;
                    uint32_t exp_vox_blks = (uint32_t)((tot64 + 63ULL) >> 6);
                    uint32_t exp_dir_w    = (uint32_t)(((uint64_t)exp_vox_blks + 63ULL) >> 6);
                    uint32_t hdr_active   = 0u;
                    if (np_off64 > (uint64_t)UINT32_MAX ||
                        (uint32_t)np_off64 != view->nan_popcnt_offset ||
                        view->nan_dir_words != exp_dir_w ||
                        scar_popcnt_validate_header_bounds(
                            view->base_ptr, view->byte_len, (uint32_t)np_off64,
                            exp_dir_w, exp_vox_blks, &hdr_active, NULL) != 0 ||
                        view->nan_active_cnt != hdr_active) {
                        return -1;
                    }
                    const uint8_t* exp_dir   = view->base_ptr + np_off64 + 8u;
                    const uint8_t* exp_words = exp_dir + (size_t)exp_dir_w * 8u;
                    const uint8_t* exp_pref  = exp_words + (size_t)hdr_active * 8u;
                    if (view->nan_dir_u64 != exp_dir ||
                        view->nan_words_u64 != exp_words ||
                        view->nan_prefix_u32 != exp_pref) {
                        return -1;
                    }
                } else if (view->nan_popcnt_offset != 0u || view->nan_dir_words != 0u || view->nan_active_cnt != 0u ||
                           view->nan_dir_u64 != NULL || view->nan_words_u64 != NULL || view->nan_prefix_u32 != NULL) {
                    return -1;
                }
            } else if (view->hdr.nanmask_offset != 0u || view->nan_popcnt_offset != 0u ||
                       view->nan_dir_words != 0u || view->nan_active_cnt != 0u ||
                       view->nan_fiber_u64 != NULL || view->nan_dir_u64 != NULL ||
                       view->nan_words_u64 != NULL || view->nan_prefix_u32 != NULL) {
                return -1;
            }
        }
        if (view->hdr.num_3d_spikes > 0u) {
            uint64_t sp_bytes = (uint64_t)view->hdr.num_3d_spikes * (uint64_t)sizeof(ScarND3DSpike);
            if (view->hdr.spikes3d_offset < 64u || (view->hdr.spikes3d_offset & 63u) != 0u ||
                (uint64_t)view->hdr.spikes3d_offset > (uint64_t)view->byte_len ||
                sp_bytes > (uint64_t)view->byte_len - (uint64_t)view->hdr.spikes3d_offset) {
                return -1;
            }
        } else if (view->hdr.spikes3d_offset != 0u) {
            return -1;
        }
        if (view->hdr.sc2d_offset < 64u || (view->hdr.sc2d_offset & 63u) != 0u || view->hdr.sc2d_len < 128u ||
            (uint64_t)view->hdr.sc2d_offset > (uint64_t)view->byte_len ||
            (uint64_t)view->hdr.sc2d_len > (uint64_t)view->byte_len - (uint64_t)view->hdr.sc2d_offset) {
            return -1;
        }
        uint32_t exp_bpr = (view->d2_flat + 63u) >> 6;
        uint64_t exp_nblk = (uint64_t)k_spec * (uint64_t)view->d1 * (uint64_t)exp_bpr;
        if (!view->spatial_view.is_2d || view->spatial_view.base_ptr != view->base_ptr + view->hdr.sc2d_offset ||
            view->spatial_view.byte_len != (size_t)view->hdr.sc2d_len ||
            view->spatial_view.rows != k_spec * view->d1 ||
            view->spatial_view.cols != view->d2_flat ||
            view->spatial_view.blocks_per_row != exp_bpr ||
            view->spatial_view.hdr.num_blocks == 0u ||
            (uint64_t)view->spatial_view.hdr.num_blocks != exp_nblk ||
            !scar_sci2d_is_legacy_v2_mode(&view->spatial_view) ||
            scar_sci2d_validate_block_means_view(&view->spatial_view) != 0) {
            return -1;
        }
    }

    if (out_m_spatial != NULL) *out_m_spatial = (size_t)m_sp64;
    if (out_total != NULL)     *out_total     = (size_t)tot64;
    return 0;
}

/* Single-source SCARNDv1 GPU decode validator & parameter builder (shared by Metal & CUDA) */
static inline int scar_nd_validate_decode_args(
    const ScarNDMmapView* view,
    const void* out_3d,
    size_t out_numel_cap,
    size_t* out_m_spatial,
    size_t* out_total,
    size_t* out_bytes
) {
    size_t m_sp = 0u, total = 0u;
    if (out_3d == NULL || scar_nd_validate_view_layout(view, &m_sp, &total) != 0 || out_numel_cap < total) {
        return -1;
    }
    if (out_m_spatial != NULL) *out_m_spatial = m_sp;
    if (out_total != NULL)     *out_total     = total;
    if (out_bytes != NULL)     *out_bytes     = total * sizeof(float);
    return 0;
}

static inline void scar_nd_build_synth_params(
    const ScarNDMmapView* view,
    ScarGpuNdSynthParams* out_p
) {
    if (view == NULL || out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->d0              = view->d0;
    out_p->m_spatial       = view->d1 * view->d2_flat;
    out_p->k_spec          = view->hdr.k_spec;
    out_p->flags           = view->hdr.flags;
    out_p->u_spec_offset   = view->hdr.u_spec_offset;
    out_p->zfiber_offset     = ((view->hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) ? view->hdr.zfiber_offset : 0u;
    out_p->spikes3d_offset   = (view->hdr.num_3d_spikes > 0u) ? view->hdr.spikes3d_offset : 0u;
    out_p->num_3d_spikes     = view->hdr.num_3d_spikes;
    out_p->nan_fiber_offset  = ((view->hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) ? view->hdr.nanmask_offset : 0u;
    out_p->nan_popcnt_offset = ((view->hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) ? view->nan_popcnt_offset : 0u;
    out_p->nan_dir_words     = ((view->hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) ? view->nan_dir_words : 0u;
    out_p->nan_active_cnt    = ((view->hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) ? view->nan_active_cnt : 0u;
}

static inline int scar_nd_validate_project_args(
    const float* work_3d,
    const float* u_spec,
    float* out_emap,
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t k_spec,
    size_t* out_work_bytes,
    size_t* out_uspec_bytes,
    size_t* out_emap_bytes
) {
    if (work_3d == NULL || u_spec == NULL || out_emap == NULL) return -1;
    if (d0 == 0u || d0 > SCAR_ND_MAX_D0 || m_spatial == 0u || k_spec == 0u || k_spec > d0) return -1;
    if ((uint64_t)d0 > 0x7FFFFFFFULL / (uint64_t)m_spatial) return -1;
    size_t wn = (size_t)d0 * (size_t)m_spatial;
    size_t un = (size_t)d0 * (size_t)k_spec;
    size_t en = (size_t)k_spec * (size_t)m_spatial;
    if (wn > SIZE_MAX / sizeof(float) || un > SIZE_MAX / sizeof(float) || en > SIZE_MAX / sizeof(float)) {
        return -1;
    }
    if (out_work_bytes != NULL)  *out_work_bytes  = wn * sizeof(float);
    if (out_uspec_bytes != NULL) *out_uspec_bytes = un * sizeof(float);
    if (out_emap_bytes != NULL)  *out_emap_bytes  = en * sizeof(float);
    return 0;
}

int scar_metal_nd_decode_zerocopy(
    const ScarNDMmapView* view,
    float* out_3d,
    size_t out_numel_cap
);

int scar_metal_nd_project_3d_zerocopy(
    const float* work_3d,           /* [d0, m_spatial] row-major */
    const float* u_spec,            /* [d0, k_spec] row-major */
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t k_spec,
    float* out_emap                 /* [k_spec, m_spatial] row-major */
);

/* Round P5: Full End-to-End Apple Metal Zero-Copy SCARNDv1 3D/N-D Encode (returns encoded bytes or 0) */
size_t scar_metal_nd_encode_zerocopy(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
);

int scar_cuda_nd_decode_async(
    const ScarNDMmapView* view,
    const uint8_t* d_blob_base,     /* Device-resident 8B-aligned SCARNDv1 bytes */
    float* d_out_3d,                /* Device-resident [d0 * d1 * d2_flat] */
    size_t out_numel_cap,
    void* cuda_stream_opaque
);

int scar_cuda_nd_project_3d_async(
    const float* d_work_3d,         /* Device [d0, m_spatial] row-major */
    const float* d_u_spec,          /* Device [d0, k_spec] row-major */
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t k_spec,
    float* d_out_emap,              /* Device [k_spec, m_spatial] row-major */
    void* cuda_stream_opaque
);

/* Round P5: Full End-to-End NVIDIA CUDA SCARNDv1 3D/N-D Encode into host CRC32-sealed buffer (returns bytes or 0) */
size_t scar_cuda_nd_encode_to_buf(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg,
    uint8_t* dst,
    size_t dst_cap,
    void* cuda_stream_opaque
);

/* ============================================================================
 * 5. Extended SZR6 N-D 14-Dtype Strided Zarr v3 Codec (MIG-04, Quebra 3 & 7)
 *    SCAR_ZARR_DT_* and SCAR_ZND_FLAG_* live canonically in scar_math_2e_core.inc.
 * ============================================================================ */

typedef enum {
    SCAR_ZARR_DTYPE_BOOL = SCAR_ZARR_DT_BOOL,
    SCAR_ZARR_DTYPE_I8   = SCAR_ZARR_DT_I8,
    SCAR_ZARR_DTYPE_I16  = SCAR_ZARR_DT_I16,
    SCAR_ZARR_DTYPE_I32  = SCAR_ZARR_DT_I32,
    SCAR_ZARR_DTYPE_I64  = SCAR_ZARR_DT_I64,
    SCAR_ZARR_DTYPE_U8   = SCAR_ZARR_DT_U8,
    SCAR_ZARR_DTYPE_U16  = SCAR_ZARR_DT_U16,
    SCAR_ZARR_DTYPE_U32  = SCAR_ZARR_DT_U32,
    SCAR_ZARR_DTYPE_U64  = SCAR_ZARR_DT_U64,
    SCAR_ZARR_DTYPE_F16  = SCAR_ZARR_DT_F16,
    SCAR_ZARR_DTYPE_F32  = SCAR_ZARR_DT_F32,
    SCAR_ZARR_DTYPE_F64  = SCAR_ZARR_DT_F64,
    SCAR_ZARR_DTYPE_C64  = SCAR_ZARR_DT_C64,
    SCAR_ZARR_DTYPE_C128 = SCAR_ZARR_DT_C128
} ScarZarrDtype;

typedef struct {
    void*         data;
    uint32_t      ndim;
    uint64_t      shape[SCAR_ND_MAX_DIMS];
    int64_t       byte_strides[SCAR_ND_MAX_DIMS];
    ScarZarrDtype dtype;
    int           big_endian;
} ScarStrideView;

typedef struct {
    char     magic[4];          /* "SZR6" */
    uint16_t version;           /* 2 */
    uint16_t dtype_u16;         /* ScarZarrDtype */
    uint32_t zflags;            /* SCAR_ZND_FLAG_* */
    uint32_t ndim;              /* 1 .. 32 */
    int32_t  f64_exp2_val;      /* Power-of-two exponent extracted in double [-1075..1024] */
    uint32_t payload_len;
    uint32_t patch_len;
    uint32_t reserved0;         /* Explicit 8B alignment pad; must be 0 */
    uint64_t numel;
    uint64_t raw_bytes;
    uint32_t shape_crc32;
    uint32_t payload_crc32;
    uint32_t patch_crc32;
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 59] */
} ScarZarr3NdHeaderV2;

typedef char scar_assert_zarr3_nd_hdr_64b[(sizeof(ScarZarr3NdHeaderV2) == 64) ? 1 : -1];

typedef ScarGpuZarrPatchEntryU64 ScarZarrPatchEntryU64;

size_t scar_zarr_dtype_elem_bytes(ScarZarrDtype dtype);
int    scar_stride_view_init_contiguous(
    ScarStrideView* view,
    void* data,
    const uint64_t* shape,
    uint32_t ndim,
    ScarZarrDtype dtype,
    int big_endian
);

size_t scar_zarr3_nd_max_encoded_bytes(const ScarStrideView* src_view, const ScarSci2DConfig* cfg);

size_t scar_zarr3_nd_encode_strided(
    const ScarStrideView* src_view,
    const ScarSci2DConfig* cfg,
    int exact_lossless,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
);

int scar_zarr3_nd_decode_strided(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    ScarStrideView* dst_view
);

/* Strict Law-1 SZR6 v2 byte-buffer verifier (magic, CRCs, flags, dtype, bounds, patch table, inner shape).
 * Returns 0 on valid SZR6 v2 (populating *out_hdr if non-NULL), non-zero on any malformed/forged input. */
int scar_zarr3_nd_verify_v2_bytes(
    const uint8_t* src,
    size_t src_len,
    ScarZarr3NdHeaderV2* out_hdr
);

/* Single-source Law-1 SZR6 v2 contiguous GPU decode validator, view planner & param builder (Metal & CUDA) */
static inline int scar_zarr3_nd_validate_gpu_decode_args(
    const uint8_t* src,
    size_t src_len,
    const void* dst_buf,
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    ScarZarr3NdHeaderV2* out_hdr,
    size_t* out_pay_off,
    size_t* out_patch_off
) {
    if (src == NULL || dst_buf == NULL || out_hdr == NULL) return -1;
    if (scar_zarr3_nd_verify_v2_bytes(src, src_len, out_hdr) != 0) return -1;
    if ((ScarZarrDtype)out_hdr->dtype_u16 != expected_dtype) return -1;
    if (out_hdr->numel == 0ULL || out_hdr->numel > 0x7FFFFFFFULL) return -1;
    if (out_hdr->raw_bytes == 0ULL || (uint64_t)dst_byte_cap < out_hdr->raw_bytes) return -1;
    uint64_t shape_bytes64 = (uint64_t)out_hdr->ndim * (uint64_t)sizeof(uint64_t);
    uint64_t pay_off64     = 64ULL + SCAR_ALIGN64_U64(shape_bytes64);
    uint64_t pay_al64      = SCAR_ALIGN64_U64((uint64_t)out_hdr->payload_len);
    uint64_t patch_off64   = pay_off64 + pay_al64;
    if (pay_off64 > (uint64_t)src_len || patch_off64 > (uint64_t)src_len ||
        pay_off64 > (uint64_t)UINT32_MAX || patch_off64 > (uint64_t)UINT32_MAX) {
        return -1;
    }
    if (out_pay_off != NULL)   *out_pay_off   = (size_t)pay_off64;
    if (out_patch_off != NULL) *out_patch_off = (size_t)patch_off64;
    return 0;
}

typedef struct {
    ScarZarr3NdHeaderV2 hdr;
    size_t              pay_off;
    size_t              patch_off;
    int                 is_raw;
    int                 is_tucker;
    int                 nd_raw_bypass;
    size_t              f_count;
    size_t              f32_bytes;
    size_t              emap_bytes;
    ScarNDMmapView      nd_view;
    ScarBlockViewV6     b2d_view;
} ScarZarr3GpuDecodePlan;

static inline int scar_zarr3_nd_prepare_gpu_plan(
    const uint8_t* src,
    size_t src_len,
    const void* dst_buf,
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    ScarZarr3GpuDecodePlan* out_plan
) {
    if (out_plan == NULL) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    if (scar_zarr3_nd_validate_gpu_decode_args(
            src, src_len, dst_buf, dst_byte_cap, expected_dtype,
            &out_plan->hdr, &out_plan->pay_off, &out_plan->patch_off) != 0) {
        return -1;
    }
    out_plan->is_raw    = ((out_plan->hdr.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u) ? 1 : 0;
    out_plan->is_tucker = ((out_plan->hdr.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u) ? 1 : 0;
    if (out_plan->is_raw) return 0;

    int is_cplx = scar_core_zarr_dtype_is_complex((uint32_t)expected_dtype);
    uint64_t fc64 = is_cplx ? (out_plan->hdr.numel * 2ULL) : out_plan->hdr.numel;
    if (fc64 == 0ULL || fc64 > 0x7FFFFFFFULL || fc64 > (uint64_t)SIZE_MAX / (uint64_t)sizeof(float)) {
        return -1;
    }
    out_plan->f_count   = (size_t)fc64;
    out_plan->f32_bytes = out_plan->f_count * sizeof(float);

    if (out_plan->is_tucker) {
        if (scar_nd_bind_view(src + out_plan->pay_off, (size_t)out_plan->hdr.payload_len, 0, &out_plan->nd_view) != 0) {
            return -1;
        }
        if (scar_nd_validate_view_layout(&out_plan->nd_view, NULL, NULL) != 0) {
            return -1;
        }
        if ((out_plan->nd_view.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
            out_plan->nd_raw_bypass = 1;
        } else {
            uint64_t m_sp = (uint64_t)out_plan->nd_view.d1 * (uint64_t)out_plan->nd_view.d2_flat;
            uint64_t en = (uint64_t)out_plan->nd_view.hdr.k_spec * m_sp;
            if (en == 0ULL || en > (uint64_t)SIZE_MAX / (uint64_t)sizeof(float)) return -1;
            out_plan->emap_bytes = (size_t)en * sizeof(float);
        }
    } else {
        if (scar_block_view_v6_bind(src + out_plan->pay_off, (size_t)out_plan->hdr.payload_len, 0, &out_plan->b2d_view) != 0) {
            return -1;
        }
        if (!scar_sci2d_is_legacy_v2_mode(&out_plan->b2d_view) ||
            scar_sci2d_validate_block_means_view(&out_plan->b2d_view) != 0) {
            return -1;
        }
    }
    return 0;
}

static inline void scar_zarr3_nd_build_unpack_params(
    const ScarZarr3NdHeaderV2* hdr,
    size_t pay_off,
    size_t patch_off,
    int dst_big_endian,
    ScarGpuSzr6UnpackParams* out_p
) {
    if (hdr == NULL || out_p == NULL) return;
    memset(out_p, 0, sizeof(*out_p));
    out_p->numel          = (uint32_t)hdr->numel;
    out_p->dtype_u32      = (uint32_t)hdr->dtype_u16;
    out_p->zflags         = hdr->zflags;
    out_p->dst_big_endian = (dst_big_endian != 0) ? 1u : 0u;
    out_p->f64_exp2_val   = ((hdr->zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? hdr->f64_exp2_val : 0;
    out_p->num_patches    = (hdr->patch_len > 0u) ? (hdr->patch_len / (uint32_t)sizeof(ScarZarrPatchEntryU64)) : 0u;
    out_p->patch_offset   = (hdr->patch_len > 0u) ? (uint32_t)patch_off : 0u;
    out_p->raw_pay_offset = ((hdr->zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u) ? (uint32_t)pay_off : 0u;
}

int scar_metal_zarr3_nd_decode_contig_zerocopy(
    const uint8_t* src,
    size_t src_len,
    void* dst_buf,
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    int dst_big_endian
);

int scar_cuda_zarr3_nd_decode_contig_async(
    const uint8_t* h_src_hdr_view,  /* Host SZR6 v2 bytes for Law-1 header/view binding */
    size_t src_len,
    const uint8_t* d_src_blob,      /* Device-resident 8B-aligned SZR6 v2 bytes */
    void* d_dst_buf,                /* Device-resident contiguous output (naturally aligned to dtype) */
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    int dst_big_endian,
    void* cuda_stream_opaque
);

/* ============================================================================
 * 6. Physical O(1) SCache (ScarPhysicalSCacheO1 — MIG-05, Quebra 4)
 *    2^E-Equivariant Calib (1e-45..FLT_MAX), Bidirectional Post-Burst Variance,
 *    Nominal Anchor Anti-DC-Inversion, Dual Biorthogonal Recall (0 malloc)
 *    and Optional .uscar v2 Online RRR Overflow Drain.
 * ============================================================================ */

typedef struct {
    uint32_t channels;
    uint32_t num_slots;
    float    surprise_threshold;   /* Default 3.5f */
    float    ema_decay;            /* Default 0.99f */
    float    fast_relax_decay;     /* Faster downward variance decay after bursts (default 0.80f) */
    float    biorth_lambda;        /* Cholesky Gram ridge (default 1e-2f) */
    float    grassmann_merge_cos;  /* Anti-lockout slot fusion threshold (default 0.94f) */
    float    w_fast_lr;            /* Widrow-Hoff fast residual learning rate (default 0.05f, in [0, 1]) */
    float    w_fast_blend;         /* Blend weight for W_fast residual during recall (default 0.08f, in [0, 1]) */
    uint32_t warmup_steps;         /* Nominal anchor warmup frames (default 24, min 2) */
} ScarPhysicalSCacheConfig;

typedef struct {
    ScarPhysicalSCacheConfig cfg;
    size_t    total_allocated_bytes; /* Strictly constant O(1) across all T -> inf (delta_bytes == 0) */
    void*     arena_ptr;
    uint64_t  frames_ingested;
    uint64_t  anomalies_captured;
    uint64_t  rrr_drains;

    /* Sub-pointers inside single fixed arena_ptr */
    double*   ema_mean;            /* [C] FP64 equivariant running mean (no 1e-6 floor!) */
    double*   ema_std;             /* [C] FP64 hypot-updated bidirectional RMS/std (1e-308..1e+308!) */
    double*   nominal_mean;        /* [C] Nominal calm anchor (anti-DC-inversion) */
    double*   nominal_std;         /* [C] Nominal calm hypot-updated RMS/std (zero squaring underflow!) */
    uint64_t  nominal_count;
    uint32_t  consec_anomaly_cnt;
    uint16_t* slot_vals_f16;       /* [M, C] normalized FP16 mantissas */
    int16_t*  slot_exp2;           /* [M] per-slot exact 2^E scale (preserves 1e-300..FLT_MAX!) */
    int64_t*  slot_ts;             /* [M] signed timestamp (any int64_t valid; empty iff slot_hits[m] == 0) */
    float*    slot_surprise;       /* [M] surprise score */
    uint32_t* slot_hits;           /* [M] Grassmannian merge multiplicity (0 = empty slot) */
    float*    w_fast;              /* [C, C] Widrow-Hoff O(1) fast associative residual */
    double*   recall_scratch;      /* Pre-allocated Cholesky/Gram FP64 workspace (0 malloc!) */
    const ScarMmapView* bound_uscar_store; /* Optional non-owning .uscar v2 view bound on ingest for O(1) recall */
} ScarPhysicalSCacheO1;

void   scar_phys_scache_default_config(ScarPhysicalSCacheConfig* cfg, uint32_t channels, uint32_t num_slots);
int    scar_phys_scache_init(ScarPhysicalSCacheO1* sc, const ScarPhysicalSCacheConfig* cfg);
void   scar_phys_scache_free(ScarPhysicalSCacheO1* sc);
size_t scar_phys_scache_physical_bytes(const ScarPhysicalSCacheO1* sc);

/* Ingests one multi-channel sensor frame (supports optional .uscar v2 drain handle) */
float scar_phys_scache_ingest_f32(
    ScarPhysicalSCacheO1* sc,
    const float* frame_c,
    int64_t timestamp_idx,
    ScarMmapView* optional_uscar_store
);

/* Double-precision ingest wrapper for ultra-small signals (e.g., LIGO 10^-19 strain) */
float scar_phys_scache_ingest_f64(
    ScarPhysicalSCacheO1* sc,
    const double* frame_c,
    int64_t timestamp_idx,
    ScarMmapView* optional_uscar_store
);

/* Partial-cue associative recall (0 malloc, uses pre-allocated sc->recall_scratch; observed_mask_u8[c] != 0 means observed) */
int scar_phys_scache_recall_partial_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    const uint8_t* observed_mask_u8,
    int biorthogonal,
    float* out_reconstructed_c
);

/* Partial-cue associative recall with explicit optional .uscar v2 cartridge store (0 malloc, delta_bytes == 0!) */
int scar_phys_scache_recall_partial_uscar_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    const uint8_t* observed_mask_u8,
    int biorthogonal,
    const ScarMmapView* optional_uscar_store,
    float* out_reconstructed_c
);

/* Wave 2D-4 DRY Synergy: Exact 0.0-ULP Cauchy-Schwarz sealed block pruning over ScarPhysicalSCacheO1
 * (zero struct ABI change to ScarPhysicalSCacheO1; automatic staleness rejection via snapshot metadata). */
typedef struct {
    float    r_ball;
    float    c_norm;
    uint32_t valid;
    uint32_t slot_lo;
    uint32_t slot_hi;
    uint32_t snap_channels;
    uint32_t snap_slots;
    uint32_t pad0;
    uint64_t snap_anomalies;
} ScarPhysCsBall;

int scar_phys_scache_build_cs_balls(
    const ScarPhysicalSCacheO1* sc,
    uint32_t block_size,
    ScarPhysCsBall* out_balls,
    float* out_centroids,          /* [max_blocks, sc->cfg.channels] row-major */
    uint32_t max_blocks,
    uint32_t* out_num_blocks
);

int scar_phys_scache_recall_full_tsallis15_pruned_f32(
    ScarPhysicalSCacheO1* sc,
    const float* cue_c,
    float beta,
    const ScarPhysCsBall* balls_opt,
    const float* centroids_opt,
    uint32_t num_blocks,
    float* out_reconstructed_c,
    uint32_t* out_pruned_blocks_opt
);

/* ============================================================================
 * 7. Bifurcated Fail-Safe Behrens-Scharf & GoldenSlice Projector (MIG-06, Quebra 2)
 * ============================================================================ */

typedef enum {
    SCAR_PROJ_MODE_AUTO                = 0, /* Auto-selects Branch A / B / C fail-safe */
    SCAR_PROJ_MODE_ORTHOGONAL_GOLDEN   = 1, /* Branch A: GoldenSlice P_perp = I - U U^T */
    SCAR_PROJ_MODE_OBLIQUE_SIGNAL_FREE = 2, /* Branch B: Behrens-Scharf with min sin(theta) gate */
    SCAR_PROJ_MODE_OBLIQUE_BLIND       = 3  /* Branch C: Spectral ratio gate + OSP strictly in U_S^perp */
} ScarProjCalibMode;

typedef struct {
    uint32_t dim;
    uint32_t eff_rank;
    int      selected_branch;      /* 0 = identity (no jammer), 1 = A (Golden), 2 = B (Behrens), 3 = C (Blind OSP) */
    float    min_sin_theta_kept;
    float    max_thermal_gain;
    float*   u_j;                  /* [dim, eff_rank] row-major */
    float*   u_tilde_j;            /* [dim, eff_rank] row-major (equals u_j for orthogonal/OSP) */
} ScarObliqueProjector;

int scar_oblique_projector_fit_2e_f32(
    const float* calib_col_major_d_by_t, /* [dim, num_frames] row-major: row d, col t */
    uint32_t dim,
    uint32_t num_frames,
    const float* u_signal_opt,           /* [dim, signal_rank] row-major, or NULL for Branch A */
    uint32_t signal_rank,
    uint32_t max_jammer_rank,
    ScarProjCalibMode mode,
    float ridge_lambda,
    float min_sin_theta,                 /* Default 0.25f -> thermal gain <= 16x (1/sin^2) */
    ScarObliqueProjector* out_proj
);

int scar_oblique_projector_apply_2e_f32(
    const ScarObliqueProjector* proj,
    const float* in_d_by_t,              /* [dim, num_frames] row-major */
    uint32_t num_frames,
    float* out_d_by_t                    /* [dim, num_frames] row-major (may alias in_d_by_t) */
);

void scar_oblique_projector_free(ScarObliqueProjector* proj);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_SCIENTIFIC_CODEC_H */

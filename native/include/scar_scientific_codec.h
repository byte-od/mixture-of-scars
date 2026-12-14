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
    const size_t code_stride = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8u : 16u;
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
    const uint8_t*             codes_u8;           /* E8 [num_blocks*8] or D4 [num_blocks*16] */
    const uint8_t*             block_scales;       /* float[num_blocks] */
    const uint8_t*             d4_lut256;          /* Optional adaptive float[256][4] or NULL */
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
        memcpy(&x, v->block_scales + (size_t)blk * sizeof(float), sizeof(float));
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
    out_p->nan_offset       = ((view->subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                                  ? view->hdr.masks_offset
                                  : 0u;
    out_p->nan_active_cnt   = view->nan_active_cnt;
    out_p->pad0             = 0u;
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
    if ((size_t)view->rows > SIZE_MAX / (size_t)view->cols) return -1;
    size_t numel = (size_t)view->rows * (size_t)view->cols;
    if (numel == 0u || out_numel_cap < numel || numel > SIZE_MAX / sizeof(float)) return -1;
    if (out_numel != NULL) *out_numel = numel;
    if (out_bytes != NULL) *out_bytes = numel * sizeof(float);
    return 0;
}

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
 * ============================================================================ */

#define SCAR_ND_MAX_DIMS          32u
#define SCAR_ND_MAX_D0            2048u
#define SCAR_ND_FLAG_ZERO_FIBER   0x01u
#define SCAR_ND_FLAG_HAS_SPIKES3D 0x04u
#define SCAR_ND_FLAG_RAW_BYPASS   0x08u
#define SCAR_ND_FLAG_KNOWN_MASK   0x0Du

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
    uint32_t reserved0;         /* Must be 0 */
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

/* ============================================================================
 * 5. Extended SZR6 N-D 14-Dtype Strided Zarr v3 Codec (MIG-04, Quebra 3 & 7)
 * ============================================================================ */

typedef enum {
    SCAR_ZARR_DTYPE_BOOL = 0,
    SCAR_ZARR_DTYPE_I8   = 1,
    SCAR_ZARR_DTYPE_I16  = 2,
    SCAR_ZARR_DTYPE_I32  = 3,
    SCAR_ZARR_DTYPE_I64  = 4,
    SCAR_ZARR_DTYPE_U8   = 5,
    SCAR_ZARR_DTYPE_U16  = 6,
    SCAR_ZARR_DTYPE_U32  = 7,
    SCAR_ZARR_DTYPE_U64  = 8,
    SCAR_ZARR_DTYPE_F16  = 9,
    SCAR_ZARR_DTYPE_F32  = 10,
    SCAR_ZARR_DTYPE_F64  = 11,
    SCAR_ZARR_DTYPE_C64  = 12,
    SCAR_ZARR_DTYPE_C128 = 13
} ScarZarrDtype;

#define SCAR_ZND_FLAG_RAW_CHUNK       0x0001u
#define SCAR_ZND_FLAG_AUTH_V64        0x0002u
#define SCAR_ZND_FLAG_BIG_ENDIAN      0x0004u
#define SCAR_ZND_FLAG_ND_TUCKER       0x0008u
#define SCAR_ZND_FLAG_F64_EXP2E       0x0010u
#define SCAR_ZND_FLAG_F64_PATCH       0x0020u
#define SCAR_ZND_FLAG_EXACT_ELEM_U64  0x0040u
#define SCAR_ZND_FLAG_KNOWN_MASK      0x007Fu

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

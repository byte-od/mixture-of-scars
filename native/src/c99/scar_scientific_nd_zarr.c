/*
 * native/src/c99/scar_scientific_nd_zarr.c
 *
 * Sovereign C11/SIMD Implementation of:
 *   1. ScarCodecND & SCARNDv1 3D/N-D Spectral-Tucker Container (MIG-03, Quebra 7)
 *   2. Extended SZR6 N-D 14-Dtype Strided Zarr v3 Codec (MIG-04, Quebra 3 & Quebra 7)
 *
 * Hardened against Stage 1 Pair + Adversarial Challenger audit (C2, C3, C6, C7, H1, H3..H8, H10, M1, M3, M4).
 * Zero Python, Zero Autograd, Zero Gaussians.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"

#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Alignment-safe load/store, arena check, clamp & comparator reused 100% DRY from scar_codec_internal.h / scar_math_2e.h */

static inline ScarND3DSpike nd_ld_sp3(const void* base, uint32_t idx) {
    ScarND3DSpike s;
    memcpy(&s, (const uint8_t*)base + (size_t)idx * sizeof(s), sizeof(s));
    return s;
}

static inline void nd_st_sp3(void* base, uint32_t idx, ScarND3DSpike s) {
    memcpy((uint8_t*)base + (size_t)idx * sizeof(s), &s, sizeof(s));
}

/* ============================================================================
 * 1. ScarCodecND & SCARNDv1 (3D / N-D Spectral-Tucker + SC2DSCAR v2 Payload)
 * ============================================================================ */

typedef struct {
    float    abs_err;
    uint32_t flat_idx;
    uint32_t exact_bits;
} ScarNdSpikeCand;

static int scar_nd_cmp_spike_idx(const void* a, const void* b) {
    const ScarNdSpikeCand* sa = (const ScarNdSpikeCand*)a;
    const ScarNdSpikeCand* sb = (const ScarNdSpikeCand*)b;
    return (sa->flat_idx < sb->flat_idx) ? -1 : ((sa->flat_idx > sb->flat_idx) ? 1 : 0);
}

static void scar_nd_heap_sift_down(ScarNdSpikeCand* h, uint32_t n, uint32_t i) {
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        uint32_t r = l + 1u;
        uint32_t sm = i;
        if (l < n && h[l].abs_err < h[sm].abs_err) sm = l;
        if (r < n && h[r].abs_err < h[sm].abs_err) sm = r;
        if (sm == i) break;
        ScarNdSpikeCand tmp = h[i];
        h[i] = h[sm];
        h[sm] = tmp;
        i = sm;
    }
}

void scar_nd_default_config(ScarNDConfig* cfg, uint32_t spectral_rank, uint32_t codec_mode) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->spectral_rank = (spectral_rank > 0u) ? spectral_rank : 8u;
    cfg->max_3d_spikes = 1024u;
    scar_sci2d_default_config(&cfg->spatial_cfg, codec_mode);
    cfg->spatial_cfg.max_scar_rank = 16u;
    cfg->spatial_cfg.max_point_spikes = 256u;
}

static int scar_nd_validate_shape(
    const uint64_t* shape,
    uint32_t ndim,
    uint32_t* out_d0,
    uint32_t* out_d1,
    uint32_t* out_d2_flat,
    uint32_t* out_m_spatial,
    uint32_t* out_total
) {
    if (shape == NULL || ndim < 3u || ndim > SCAR_ND_MAX_DIMS) return -1;
    uint64_t d0 = shape[0];
    uint64_t d1 = shape[1];
    uint64_t d2 = 1ULL;
    for (uint32_t i = 2u; i < ndim; ++i) {
        if (shape[i] == 0ULL || d2 > (uint64_t)UINT32_MAX / shape[i]) return -1;
        d2 *= shape[i];
    }
    /* C2 + C6 fix: strict SCAR_ND_MAX_D0 & division-based 64-bit overflow guards */
    if (d0 == 0ULL || d0 > (uint64_t)SCAR_ND_MAX_D0 || d1 == 0ULL || d2 == 0ULL) return -1;
    if (d2 > (uint64_t)(UINT32_MAX - 63u)) return -1;
    if (d1 > (uint64_t)UINT32_MAX / d2) return -1;
    uint64_t m_sp = d1 * d2;
    if (d0 > (uint64_t)UINT32_MAX / m_sp) return -1;
    uint64_t total = d0 * m_sp;
    if (total > 0x7FFFFFFFULL || total > (uint64_t)(SIZE_MAX - 512u) / (uint64_t)sizeof(float)) return -1;
    *out_d0 = (uint32_t)d0;
    *out_d1 = (uint32_t)d1;
    *out_d2_flat = (uint32_t)d2;
    *out_m_spatial = (uint32_t)m_sp;
    *out_total = (uint32_t)total;
    return 0;
}

size_t scar_nd_max_encoded_bytes(const uint64_t* shape, uint32_t ndim, const ScarNDConfig* cfg) {
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, m_sp = 0u, total = 0u;
    if (scar_nd_validate_shape(shape, ndim, &d0, &d1, &d2, &m_sp, &total) != 0) return 0u;
    if (cfg != NULL) {
        if (cfg->spatial_cfg.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 &&
            cfg->spatial_cfg.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
            return 0u;
        }
        if (scar_sci2d_config_validate_tolerances(cfg->spatial_cfg.max_rel_err,
                                                  cfg->spatial_cfg.abs_tolerance) != 0) {
            return 0u;
        }
    }
    uint32_t k_spec = (cfg != NULL && cfg->spectral_rank > 0u) ? cfg->spectral_rank : 8u;
    if (k_spec > d0) k_spec = d0;
    if ((uint64_t)k_spec * (uint64_t)d1 > (uint64_t)UINT32_MAX) return 0u;

    uint32_t num_vox_blks = (total + 63u) >> 6;
    uint32_t vox_dir_w    = (num_vox_blks + 63u) >> 6;
    uint64_t zf_bytes_al  = SCAR_ALIGN64_U64((((uint64_t)m_sp + 63ULL) >> 6) * sizeof(uint64_t));
    uint64_t np_bytes_al  = SCAR_ALIGN64_U64(scar_popcnt_section_bytes_u64(vox_dir_w, num_vox_blks));

    uint64_t b = 64ULL;
    if (scar_checked_add_u64(&b, SCAR_ALIGN64_U64((uint64_t)ndim * sizeof(uint64_t))) != 0 ||
        scar_checked_add_u64(&b, SCAR_ALIGN64_U64((uint64_t)d0 * (uint64_t)k_spec * sizeof(float))) != 0 ||
        scar_checked_add_u64(&b, zf_bytes_al) != 0 ||
        scar_checked_add_u64(&b, zf_bytes_al) != 0 || /* worst-case NAN_FIBER */
        scar_checked_add_u64(&b, np_bytes_al) != 0) { /* worst-case POPCNT_NANMASK */
        return 0u;
    }
    uint32_t max_sp = (cfg != NULL && cfg->spatial_cfg.exact_lossless == 0 &&
                       cfg->spatial_cfg.abs_tolerance <= 0.0 && cfg->spatial_cfg.max_rel_err <= 0.0f)
                          ? cfg->max_3d_spikes
                          : total;
    if (max_sp > total) max_sp = total;
    if (scar_checked_add_u64(&b, SCAR_ALIGN64_U64((uint64_t)max_sp * sizeof(ScarND3DSpike))) != 0) return 0u;
    const ScarSci2DConfig* scfg = (cfg != NULL) ? &cfg->spatial_cfg : NULL;
    size_t sp2d_max = scar_sci2d_max_encoded_bytes(k_spec * d1, d2, scfg);
    if (sp2d_max == 0u) return 0u;
    if (scar_checked_add_u64(&b, SCAR_ALIGN64_U64((uint64_t)sp2d_max)) != 0) return 0u;
    uint64_t raw_cap = 64ULL + SCAR_ALIGN64_U64((uint64_t)ndim * sizeof(uint64_t)) + SCAR_ALIGN64_U64((uint64_t)total * 4ULL) + 64ULL;
    if (b < raw_cap) b = raw_cap;
#if SIZE_MAX < UINT64_MAX
    if (b > (uint64_t)SIZE_MAX) return 0u;
#endif
    return (size_t)b;
}

static size_t scar_nd_write_raw_bypass(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    size_t total_numel,
    uint8_t* dst,
    size_t dst_cap
) {
    if (ndim == 0u || ndim > SCAR_ND_MAX_DIMS) return 0u;
    if ((uint64_t)total_numel > 0x7FFFFFFFULL ||
        (uint64_t)total_numel > (uint64_t)(SIZE_MAX - 512u) / (uint64_t)sizeof(float)) {
        return 0u;
    }
    uint64_t shape_off64 = 64ULL;
    uint64_t raw_off64 = shape_off64 + SCAR_ALIGN64_U64((uint64_t)ndim * (uint64_t)sizeof(uint64_t));
    uint64_t raw_bytes64 = (uint64_t)total_numel * (uint64_t)sizeof(float);
    uint64_t total64 = raw_off64 + SCAR_ALIGN64_U64(raw_bytes64);
    if (total64 > (uint64_t)UINT32_MAX) return 0u;
#if SIZE_MAX < UINT64_MAX
    if (total64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    size_t shape_off = (size_t)shape_off64;
    size_t raw_off = (size_t)raw_off64;
    size_t raw_bytes = (size_t)raw_bytes64;
    size_t total = (size_t)total64;
    if (dst == NULL || dst_cap < total) return 0u;
    memset(dst, 0, total);
    memcpy(dst + shape_off, shape, (size_t)ndim * sizeof(uint64_t));
    memcpy(dst + raw_off, src, raw_bytes);

    ScarContainerHeaderNDv1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARNDv1", 8u);
    hdr.version = 1u;
    hdr.ndim = ndim;
    hdr.flags = SCAR_ND_FLAG_RAW_BYPASS;
    hdr.shape_offset = (uint32_t)shape_off;
    hdr.sc2d_offset = (uint32_t)raw_off;
    hdr.sc2d_len = (uint32_t)raw_bytes;
    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return total;
}

typedef struct {
    const float*    work_3d;
    const uint64_t* zfiber;
    double*         gram;
    uint32_t        d0;
    uint32_t        m_spatial;
    uint64_t        step_m;
    size_t          zero_fiber_cnt;
    float           gs1;
    float           gs2;
} ScarNdGramCtx;

static void scar_nd_gram_upper_row_worker(size_t i_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarNdGramCtx* ctx = (ScarNdGramCtx*)user_ctx;
    uint32_t i = (uint32_t)i_sz;
    uint32_t d0 = ctx->d0;
    uint32_t ms = ctx->m_spatial;
    const float* ri = ctx->work_3d + (size_t)i * (size_t)ms;
    double* gi = ctx->gram + (size_t)i * (size_t)d0;
    for (uint32_t j = i; j < d0; ++j) {
        const float* rj = ctx->work_3d + (size_t)j * (size_t)ms;
        double acc = 0.0;
        for (uint64_t m64 = 0ULL; m64 < (uint64_t)ms; m64 += ctx->step_m) {
            uint32_t m = (uint32_t)m64;
            if (ctx->zero_fiber_cnt > 0u && (((ctx->zfiber[m >> 6] >> (m & 63u)) & 1ULL) != 0ULL)) continue;
            double ai = ((double)ri[m] * (double)ctx->gs1) * (double)ctx->gs2;
            double aj = ((double)rj[m] * (double)ctx->gs1) * (double)ctx->gs2;
            acc += ai * aj;
        }
        gi[j] = acc;
    }
}

typedef struct {
    const float*    work_3d;
    const float*    u_spec;
    float*          emap;
    uint32_t        d0;
    uint32_t        k_spec;
    uint32_t        m_spatial;
    size_t          m_tiles;
} ScarNdProjCtx;

static void scar_nd_proj_tile_worker(size_t chunk_idx, size_t total, void* user_ctx) {
    (void)total;
    ScarNdProjCtx* ctx = (ScarNdProjCtx*)user_ctx;
    uint32_t k = (uint32_t)(chunk_idx / ctx->m_tiles);
    size_t tile = chunk_idx - (size_t)k * ctx->m_tiles;
    uint32_t m0 = (uint32_t)(tile << 10);
    if (k >= ctx->k_spec || m0 >= ctx->m_spatial) return;
    uint32_t m1 = (m0 + 1024u <= ctx->m_spatial) ? (m0 + 1024u) : ctx->m_spatial;
    float* ek = ctx->emap + (size_t)k * (size_t)ctx->m_spatial;
    for (uint32_t m = m0; m < m1; ++m) {
        double acc = 0.0;
        for (uint32_t t = 0u; t < ctx->d0; ++t) {
            float utk = ctx->u_spec[(size_t)t * (size_t)ctx->k_spec + k];
            if (utk != 0.0f) {
                acc += (double)utk * (double)ctx->work_3d[(size_t)t * (size_t)ctx->m_spatial + m];
            }
        }
        ek[m] = scar_clamp_f64_to_f32(acc);
    }
}

typedef struct {
    const float*    u_spec_f32;    /* Non-NULL for encode synth; NULL for decode synth (uses uspec_bytes) */
    const uint8_t*  uspec_bytes;   /* Non-NULL for decode synth (alignment-safe) */
    const float*    emap;
    const uint64_t* zfiber_u64;    /* Non-NULL for encode synth when zero_fiber_cnt > 0 */
    const uint8_t*  zfiber_bytes;  /* Non-NULL for decode synth when ZERO_FIBER flag set */
    const uint64_t* nfiber_u64;    /* Non-NULL for encode synth when nan_fiber_cnt > 0 */
    const uint8_t*  nfiber_bytes;  /* Non-NULL for decode synth when NAN_FIBER flag set */
    const uint64_t* vox_nan_u64;   /* Non-NULL for encode synth when nan_vox_blocks > 0 */
    const uint8_t*  nan_dir_u64;   /* Non-NULL for decode synth when POPCNT_NANMASK set */
    const uint8_t*  nan_prefix_u32;
    const uint8_t*  nan_words_u64;
    uint32_t        nan_dir_words;
    uint32_t        nan_active_cnt;
    float*          dst_3d;
    uint32_t        k_spec;
    size_t          m_spatial;
} ScarNdSynthSliceCtx;

static void scar_nd_synth_slice_worker(size_t t_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarNdSynthSliceCtx* ctx = (ScarNdSynthSliceCtx*)user_ctx;
    uint32_t t = (uint32_t)t_sz;
    uint32_t k_spec = ctx->k_spec;
    size_t ms = ctx->m_spatial;
    size_t t_off = (size_t)t * ms;
    float* out_sl = ctx->dst_3d + t_off;
    const int has_zf = (ctx->zfiber_u64 != NULL || ctx->zfiber_bytes != NULL);
    const int has_nf = (ctx->nfiber_u64 != NULL || ctx->nfiber_bytes != NULL);
    const int has_vn = (ctx->vox_nan_u64 != NULL ||
                        (ctx->nan_dir_u64 != NULL && ctx->nan_active_cnt > 0u));

    for (size_t m0 = 0u; m0 < ms; m0 += 64u) {
        size_t tile = (ms - m0 < 64u) ? (ms - m0) : 64u;
        uint64_t zw = has_zf
            ? ((ctx->zfiber_u64 != NULL) ? ctx->zfiber_u64[m0 >> 6]
                                         : scar_ld_u64(ctx->zfiber_bytes + (m0 >> 6) * 8u))
            : 0ULL;
        uint64_t nw = has_nf
            ? ((ctx->nfiber_u64 != NULL) ? ctx->nfiber_u64[m0 >> 6]
                                         : scar_ld_u64(ctx->nfiber_bytes + (m0 >> 6) * 8u))
            : 0ULL;
        uint64_t tile_mask = (tile == 64u) ? ~0ULL : ((1ULL << tile) - 1ULL);
        int all_skipped = (((zw | nw) & tile_mask) == tile_mask);

        double acc[64];
        if (!all_skipped) {
            memset(acc, 0, tile * sizeof(double));
            for (uint32_t k = 0u; k < k_spec; ++k) {
                double utk = (ctx->u_spec_f32 != NULL)
                    ? (double)ctx->u_spec_f32[(size_t)t * (size_t)k_spec + k]
                    : (double)scar_ld_f32(ctx->uspec_bytes + ((size_t)t * (size_t)k_spec + k) * 4u);
                if (utk == 0.0) continue;
                const float* ek = ctx->emap + (size_t)k * ms + m0;
                for (size_t j = 0u; j < tile; ++j) {
                    acc[j] += utk * (double)ek[j];
                }
            }
        }

        uint32_t cached_vblk = UINT32_MAX;
        uint64_t cached_vw   = 0ULL;
        for (size_t j = 0u; j < tile; ++j) {
            if (((nw >> j) & 1ULL) != 0ULL) {
                scar_st_u32(&out_sl[m0 + j], SCAR_IEEE_F32_QNAN_BITS);
            } else if (((zw >> j) & 1ULL) != 0ULL) {
                out_sl[m0 + j] = 0.0f;
            } else {
                int is_vnan = 0;
                if (has_vn) {
                    size_t flat_idx = t_off + m0 + j;
                    uint32_t vblk = (uint32_t)(flat_idx >> 6);
                    if (vblk != cached_vblk) {
                        cached_vblk = vblk;
                        cached_vw = (ctx->vox_nan_u64 != NULL)
                            ? ctx->vox_nan_u64[vblk]
                            : scar_popcnt_prefix_lookup(
                                  ctx->nan_dir_u64, ctx->nan_prefix_u32, ctx->nan_words_u64,
                                  ctx->nan_dir_words, ctx->nan_active_cnt, vblk);
                    }
                    is_vnan = (((cached_vw >> (flat_idx & 63u)) & 1ULL) != 0ULL);
                }
                if (is_vnan) {
                    scar_st_u32(&out_sl[m0 + j], SCAR_IEEE_F32_QNAN_BITS);
                } else {
                    out_sl[m0 + j] = scar_clamp_f64_to_f32(acc[j]);
                }
            }
        }
    }
}

size_t scar_nd_encode_with_backend(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const void* cfg_in_nd,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap,
    const ScarNdEncBackendOps* gpu_ops_opt
) {
    const ScarNDConfig* cfg_in = (const ScarNDConfig*)cfg_in_nd;
    uint32_t d0 = 0u, d1 = 0u, d2_flat = 0u, m_spatial = 0u, total_u32 = 0u;
    if (src == NULL || dst == NULL || dst_cap == 0u ||
        scar_nd_validate_shape(shape, ndim, &d0, &d1, &d2_flat, &m_spatial, &total_u32) != 0) {
        return 0u;
    }
    size_t total_numel = (size_t)total_u32;
    if (scar_byte_ranges_overlap(src, total_numel * sizeof(float), dst, dst_cap)) {
        return 0u;
    }

    ScarNDConfig cfg;
    if (cfg_in != NULL) cfg = *cfg_in;
    else scar_nd_default_config(&cfg, 8u, SCAR_SCI2D_CODEC_D4_VQ4);

    if (cfg.spatial_cfg.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 &&
        cfg.spatial_cfg.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return 0u;
    }
    if (scar_sci2d_config_validate_tolerances(cfg.spatial_cfg.max_rel_err,
                                              cfg.spatial_cfg.abs_tolerance) != 0) {
        return 0u;
    }

    uint32_t k_spec = (cfg.spectral_rank > 0u) ? cfg.spectral_rank : 8u;
    if (k_spec > d0) k_spec = d0;
    if ((uint64_t)k_spec * (uint64_t)d1 > (uint64_t)UINT32_MAX) return 0u;

    int use_exact   = (cfg.spatial_cfg.exact_lossless != 0);
    int use_abs_tol = (!use_exact && cfg.spatial_cfg.abs_tolerance > 0.0);
    int use_rel_tol = (!use_exact && !use_abs_tol && cfg.spatial_cfg.max_rel_err > 0.0f);
    uint32_t max_3d_sp = (use_exact || use_abs_tol || use_rel_tol)
                             ? total_u32
                             : ((cfg.max_3d_spikes < total_u32) ? cfg.max_3d_spikes : total_u32);

    size_t zf_words = (((size_t)m_spatial + 63u) >> 6);
    uint32_t num_vox_blks = (total_u32 + 63u) >> 6;
    uint32_t vox_dir_w    = (num_vox_blks + 63u) >> 6;
    size_t emap_rows = (size_t)k_spec * (size_t)d1;
    size_t emap_numel = emap_rows * (size_t)d2_flat;
    ScarSci2DConfig sp_cfg = cfg.spatial_cfg;
    sp_cfg.preserve_exact_zeros = 0;
    if (use_exact || use_abs_tol || use_rel_tol) {
        /* 3D error bound is enforced exactly in 3D voxel space below */
        sp_cfg.abs_tolerance = 0.0;
        sp_cfg.max_rel_err = 0.0f;
        sp_cfg.exact_lossless = 0;
    }
    size_t sc2d_cap = scar_sci2d_max_encoded_bytes((uint32_t)emap_rows, d2_flat, &sp_cfg);
    if (sc2d_cap == 0u) return 0u;

    /* H8/CH-9 fix: checked 64-bit arena sizing for 32/64-bit portability */
    size_t sci2d_scratch = scar_sci2d_scratch_bytes((uint32_t)emap_rows, d2_flat, sp_cfg.max_scar_rank);
    if (sci2d_scratch == 0u) return 0u;
    uint64_t need_arena64 = 65536ULL;
    if (scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)total_numel * (uint64_t)sizeof(float))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d2_flat * (uint64_t)sizeof(double))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d1 * (uint64_t)sizeof(double))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d1)) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d0 * (uint64_t)d0 * (uint64_t)sizeof(double)) * 2ULL) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d0 * (uint64_t)sizeof(double)) * 3ULL) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)m_spatial * (uint64_t)sizeof(float))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)d0 * (uint64_t)k_spec * (uint64_t)sizeof(float))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)emap_numel * (uint64_t)sizeof(float)) * 2ULL) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)zf_words * (uint64_t)sizeof(uint64_t)) * 3ULL) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)num_vox_blks * (uint64_t)sizeof(uint64_t))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)sc2d_cap)) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64((uint64_t)max_3d_sp * (uint64_t)sizeof(ScarNdSpikeCand))) != 0 ||
        scar_checked_add_u64(&need_arena64, (uint64_t)sci2d_scratch) != 0) {
        return 0u;
    }
#if SIZE_MAX < UINT64_MAX
    if (need_arena64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    size_t need_arena = (size_t)need_arena64;

    ScarScratchArena local_arena;
    ScarScratchArena* arena = arena_opt;
    size_t saved_mark = 0u;
    int owns_local = 0;
    if (!scar_arena_has_room(arena, need_arena)) {
        if (scar_arena_init_heap(&local_arena, need_arena) != 0) return 0u;
        arena = &local_arena;
        owns_local = 1;
    } else {
        saved_mark = scar_arena_mark(arena);
    }

    size_t encoded_len = 0u;
    float* work_3d      = (float*)scar_arena_alloc64(arena, total_numel * sizeof(float));
    uint64_t* zfiber    = (uint64_t*)scar_arena_alloc64(arena, zf_words * sizeof(uint64_t));
    uint64_t* nfiber    = (uint64_t*)scar_arena_alloc64(arena, zf_words * sizeof(uint64_t));
    uint64_t* skip_fib  = (uint64_t*)scar_arena_alloc64(arena, zf_words * sizeof(uint64_t));
    uint64_t* vox_nan   = (uint64_t*)scar_arena_alloc64(arena, (size_t)num_vox_blks * sizeof(uint64_t));
    double* gram        = (double*)scar_arena_alloc64(arena, (size_t)d0 * (size_t)d0 * sizeof(double));
    double* u_svd       = (double*)scar_arena_alloc64(arena, (size_t)d0 * (size_t)d0 * sizeof(double));
    double* s_svd       = (double*)scar_arena_alloc64(arena, (size_t)d0 * sizeof(double));
    double* slice_amax  = (double*)scar_arena_alloc64(arena, (size_t)d0 * sizeof(double));
    double* t_med_buf   = (double*)scar_arena_alloc64(arena, (size_t)d0 * sizeof(double));
    float*  fiber_amax  = (float*)scar_arena_alloc64(arena, (size_t)m_spatial * sizeof(float));
    float* u_spec       = (float*)scar_arena_alloc64(arena, (size_t)d0 * (size_t)k_spec * sizeof(float));
    float* emap         = (float*)scar_arena_alloc64(arena, emap_numel * sizeof(float));
    float* emap_rec     = (float*)scar_arena_alloc64(arena, emap_numel * sizeof(float));
    uint8_t* sc2d_blob  = (uint8_t*)scar_arena_alloc64(arena, sc2d_cap);
    if (!work_3d || !zfiber || !nfiber || !skip_fib || !vox_nan || !gram || !u_svd || !s_svd ||
        !slice_amax || !t_med_buf || !fiber_amax || !u_spec || !emap || !emap_rec || !sc2d_blob) {
        goto cleanup;
    }

    memset(zfiber, 0, zf_words * sizeof(uint64_t));
    memset(nfiber, 0, zf_words * sizeof(uint64_t));
    memset(skip_fib, 0, zf_words * sizeof(uint64_t));
    memset(vox_nan, 0, (size_t)num_vox_blks * sizeof(uint64_t));
    memset(slice_amax, 0, (size_t)d0 * sizeof(double));
    size_t zero_fiber_cnt = 0u;
    size_t nan_fiber_cnt  = 0u;
    uint32_t nan_vox_blocks = 0u;
    float max_abs_3d = 0.0f;

    /* Law-7 sNaN-safe classification: disjoint ZERO_FIBER, NAN_FIBER & partial-t POPCNT_NANMASK */
    for (uint32_t m = 0u; m < m_spatial; ++m) {
        uint32_t nan_cnt = 0u;
        uint32_t inf_cnt = 0u;
        uint32_t fin_nz_cnt = 0u;
        uint32_t fin_cnt = 0u;
        float fam = 0.0f;
        for (uint32_t t = 0u; t < d0; ++t) {
            size_t flat = (size_t)t * (size_t)m_spatial + m;
            uint32_t b = scar_ld_u32(&src[flat]);
            uint32_t abs_b = b & 0x7FFFFFFFu;
            if (abs_b > 0x7F800000u) {
                ++nan_cnt;
                work_3d[flat] = 0.0f;
            } else if (abs_b == 0x7F800000u) {
                ++inf_cnt;
                work_3d[flat] = 0.0f;
            } else {
                float v = scar_bits_to_f32(b);
                work_3d[flat] = v;
                t_med_buf[fin_cnt++] = (double)v;
                float av = fabsf(v);
                if (av > max_abs_3d) max_abs_3d = av;
                if (av > fam) fam = av;
                if ((double)av > slice_amax[t]) slice_amax[t] = (double)av;
                if (v != 0.0f) ++fin_nz_cnt;
            }
        }
        fiber_amax[m] = fam;
        if (nan_cnt == d0) {
            nfiber[m >> 6]   |= (1ULL << (m & 63u));
            skip_fib[m >> 6] |= (1ULL << (m & 63u));
            ++nan_fiber_cnt;
        } else if (nan_cnt == 0u && inf_cnt == 0u && fin_nz_cnt == 0u) {
            zfiber[m >> 6]   |= (1ULL << (m & 63u));
            skip_fib[m >> 6] |= (1ULL << (m & 63u));
            ++zero_fiber_cnt;
        } else if (nan_cnt > 0u) {
            /* Partial-t NaNs: record in 64-voxel POPCNT bitplane & infill smoothly with temporal median */
            float t_fill = 0.0f;
            if (fin_cnt > 0u) {
                qsort(t_med_buf, (size_t)fin_cnt, sizeof(double), scar_cmp_f64_asc);
                double med_d = (fin_cnt & 1u)
                    ? t_med_buf[fin_cnt >> 1]
                    : (t_med_buf[(fin_cnt >> 1) - 1u] + 0.5 * (t_med_buf[fin_cnt >> 1] - t_med_buf[(fin_cnt >> 1) - 1u]));
                t_fill = scar_clamp_f64_to_f32(med_d);
            }
            for (uint32_t t = 0u; t < d0; ++t) {
                size_t flat = (size_t)t * (size_t)m_spatial + m;
                if ((scar_ld_u32(&src[flat]) & 0x7FFFFFFFu) > 0x7F800000u) {
                    work_3d[flat] = t_fill;
                    uint32_t vblk = (uint32_t)(flat >> 6);
                    if (vox_nan[vblk] == 0ULL) ++nan_vox_blocks;
                    vox_nan[vblk] |= (1ULL << (flat & 63u));
                }
            }
        }
    }

    size_t skip_fiber_cnt = zero_fiber_cnt + nan_fiber_cnt;
    if (skip_fiber_cnt > 0u && skip_fiber_cnt < (size_t)m_spatial) {
        size_t inf_mark = scar_arena_mark(arena);
        double* row_med_buf   = (double*)scar_arena_alloc64(arena, (size_t)d2_flat * sizeof(double));
        double* slice_lat_med = (double*)scar_arena_alloc64(arena, (size_t)d1 * sizeof(double));
        uint8_t* lat_has_nz   = (uint8_t*)scar_arena_alloc64(arena, (size_t)d1);
        if (!row_med_buf || !slice_lat_med || !lat_has_nz) goto cleanup;

        for (uint32_t t = 0u; t < d0; ++t) {
            float* sl = work_3d + (size_t)t * (size_t)m_spatial;
            memset(lat_has_nz, 0, d1);
            for (uint32_t y = 0u; y < d1; ++y) {
                size_t cnt = 0u;
                for (uint32_t x = 0u; x < d2_flat; ++x) {
                    uint32_t m = y * d2_flat + x;
                    if (((skip_fib[m >> 6] >> (m & 63u)) & 1ULL) == 0ULL) row_med_buf[cnt++] = (double)sl[m];
                }
                if (cnt > 0u) {
                    qsort(row_med_buf, cnt, sizeof(double), scar_cmp_f64_asc);
                    slice_lat_med[y] = (cnt & 1u) ? row_med_buf[cnt >> 1]
                                                  : (row_med_buf[(cnt >> 1) - 1u] + 0.5 * (row_med_buf[cnt >> 1] - row_med_buf[(cnt >> 1) - 1u]));
                    lat_has_nz[y] = 1u;
                }
            }
            for (uint32_t y = 0u; y < d1; ++y) {
                if (!lat_has_nz[y]) {
                    double best_val = 0.0;
                    uint32_t best_dist = d1 + 1u;
                    for (uint32_t y2 = 0u; y2 < d1; ++y2) {
                        if (lat_has_nz[y2]) {
                            uint32_t dist = (y > y2) ? (y - y2) : (y2 - y);
                            if (dist < best_dist) { best_dist = dist; best_val = slice_lat_med[y2]; }
                        }
                    }
                    slice_lat_med[y] = best_val;
                }
                for (uint32_t x = 0u; x < d2_flat; ++x) {
                    uint32_t m = y * d2_flat + x;
                    if (((skip_fib[m >> 6] >> (m & 63u)) & 1ULL) != 0ULL) sl[m] = scar_clamp_f64_to_f32(slice_lat_med[y]);
                }
            }
        }
        scar_arena_reset(arena, inf_mark);
    }

    memset(gram, 0, (size_t)d0 * (size_t)d0 * sizeof(double));
    float gs1 = 1.0f, gs2 = 1.0f, gis1 = 1.0f, gis2 = 1.0f;
    int gexp = 0, gzero = 1;
    scar_pow2_scales_from_amax_2e(max_abs_3d, &gs1, &gs2, &gis1, &gis2, &gexp, &gzero);
    (void)gis1; (void)gis2; (void)gexp;

    if (!gzero) {
        uint64_t step_m = (m_spatial > 16384u) ? ((uint64_t)m_spatial / 16384ULL) : 1ULL;
        if (gpu_ops_opt != NULL && gpu_ops_opt->gram_3d != NULL) {
            if (gpu_ops_opt->gram_3d(
                    gpu_ops_opt->user_ctx, work_3d,
                    (skip_fiber_cnt > 0u) ? skip_fib : NULL,
                    d0, m_spatial, (uint32_t)step_m, gs1, gs2, gram) != 0) {
                goto cleanup;
            }
        } else {
            ScarNdGramCtx gctx;
            gctx.work_3d        = work_3d;
            gctx.zfiber         = skip_fib;
            gctx.gram           = gram;
            gctx.d0             = d0;
            gctx.m_spatial      = m_spatial;
            gctx.step_m         = step_m;
            gctx.zero_fiber_cnt = skip_fiber_cnt;
            gctx.gs1            = gs1;
            gctx.gs2            = gs2;
            scar_parallel_chunks_run((size_t)d0, (d0 >= 8u && m_spatial >= 256u) ? 8u : SIZE_MAX, scar_nd_gram_upper_row_worker, &gctx);
            for (uint32_t i = 0u; i < d0; ++i) {
                for (uint32_t j = i + 1u; j < d0; ++j) {
                    gram[(size_t)j * (size_t)d0 + i] = gram[(size_t)i * (size_t)d0 + j];
                }
            }
        }
        scar_sym_jacobi_eig_f64(d0, gram, s_svd, u_svd);
        for (uint32_t i = 0u; i < d0; ++i) {
            for (uint32_t k = 0u; k < k_spec; ++k) {
                float uv = (float)u_svd[(size_t)i * (size_t)d0 + k];
                u_spec[(size_t)i * (size_t)k_spec + k] = scar_isfinite_f32(uv) ? uv : 0.0f;
            }
        }
    } else {
        memset(u_spec, 0, (size_t)d0 * (size_t)k_spec * sizeof(float));
        for (uint32_t k = 0u; k < k_spec; ++k) u_spec[(size_t)k * (size_t)k_spec + k] = 1.0f;
    }

    if (gpu_ops_opt != NULL && gpu_ops_opt->project_3d != NULL) {
        if (gpu_ops_opt->project_3d(
                gpu_ops_opt->user_ctx, work_3d, u_spec, d0, m_spatial, k_spec, emap) != 0) {
            goto cleanup;
        }
    } else {
        size_t proj_m_tiles = ((size_t)m_spatial + 1023u) >> 10;
        size_t proj_chunks  = (size_t)k_spec * proj_m_tiles;
        ScarNdProjCtx pctx;
        pctx.work_3d   = work_3d;
        pctx.u_spec    = u_spec;
        pctx.emap      = emap;
        pctx.d0        = d0;
        pctx.k_spec    = k_spec;
        pctx.m_spatial = m_spatial;
        pctx.m_tiles   = proj_m_tiles;
        scar_parallel_chunks_run(proj_chunks, (total_numel >= 16384u && proj_chunks >= 4u) ? 4u : SIZE_MAX, scar_nd_proj_tile_worker, &pctx);
    }

    size_t sc2d_len = (gpu_ops_opt != NULL && gpu_ops_opt->encode_2d != NULL)
        ? gpu_ops_opt->encode_2d(gpu_ops_opt->user_ctx, emap, (uint32_t)emap_rows, d2_flat, &sp_cfg, sc2d_blob, sc2d_cap)
        : scar_sci2d_encode_to_buf(emap, (uint32_t)emap_rows, d2_flat, &sp_cfg, arena, sc2d_blob, sc2d_cap);
    if (sc2d_len == 0u) goto cleanup;

    ScarNdSpikeCand* sp_cands = NULL;
    uint32_t num_3d_sp = 0u;
    if (max_3d_sp > 0u) {
        if (gpu_ops_opt != NULL && gpu_ops_opt->decode_2d != NULL) {
            if (gpu_ops_opt->decode_2d(gpu_ops_opt->user_ctx, sc2d_blob, sc2d_len, emap_rec, emap_numel) != 0) {
                goto cleanup;
            }
        } else {
            size_t dec_emap = scar_sci2d_decode_from_buf(sc2d_blob, sc2d_len, arena, emap_rec, emap_numel, NULL, NULL);
            if (dec_emap != emap_numel) goto cleanup;
        }
        sp_cands = (ScarNdSpikeCand*)scar_arena_alloc64(arena, (size_t)max_3d_sp * sizeof(ScarNdSpikeCand));
        if (!sp_cands) goto cleanup;
        /* Parallel 3D spectral synthesis into dead work_3d slab (0 extra arena bytes, 0-ULP bit-exact!) */
        ScarNdSynthSliceCtx sctx;
        memset(&sctx, 0, sizeof(sctx));
        sctx.u_spec_f32   = u_spec;
        sctx.emap         = emap_rec;
        sctx.zfiber_u64   = (zero_fiber_cnt > 0u) ? zfiber : NULL;
        sctx.nfiber_u64   = (nan_fiber_cnt > 0u) ? nfiber : NULL;
        sctx.vox_nan_u64  = (nan_vox_blocks > 0u) ? vox_nan : NULL;
        sctx.dst_3d       = work_3d;
        sctx.k_spec       = k_spec;
        sctx.m_spatial    = (size_t)m_spatial;
        scar_parallel_chunks_run((size_t)d0, (total_numel >= 16384u && d0 >= 4u) ? 4u : SIZE_MAX, scar_nd_synth_slice_worker, &sctx);
        for (uint32_t t = 0u; t < d0; ++t) {
            const float* orig_sl = src + (size_t)t * (size_t)m_spatial;
            const float* rec_sl  = work_3d + (size_t)t * (size_t)m_spatial;
            for (uint32_t m = 0u; m < m_spatial; ++m) {
                uint32_t orig_bits = scar_ld_u32(&orig_sl[m]);
                uint32_t rec_bits  = scar_ld_u32(&rec_sl[m]);
                int orig_is_finite = ((orig_bits & 0x7F800000u) != 0x7F800000u);
                int rec_is_finite  = ((rec_bits & 0x7F800000u) != 0x7F800000u);
                float ov    = orig_is_finite ? scar_bits_to_f32(orig_bits) : 0.0f;
                float rec_v = rec_is_finite  ? scar_bits_to_f32(rec_bits)  : 0.0f;
                double d_err = (orig_is_finite && rec_is_finite)
                                   ? fabs((double)ov - (double)rec_v)
                                   : (double)INFINITY;
                int emit = 0;
                if (use_exact) {
                    if (orig_bits != rec_bits) emit = 1;
                } else if (!orig_is_finite) {
                    /* Canonical +qNaN (SCAR_IEEE_F32_QNAN_BITS) already matches rec_bits via NAN_FIBER/POPCNT_NANMASK (0 spikes!);
                     * non-canonical NaN payloads (-qNaN/sNaN/custom) and +/-Inf emit exact 3D spikes. */
                    if (orig_bits != rec_bits) {
                        emit = (use_abs_tol || use_rel_tol) ? 1 : 2;
                        d_err = (double)INFINITY;
                    }
                } else if (use_abs_tol) {
                    if (!rec_is_finite ||
                        (orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS) ||
                        d_err > cfg.spatial_cfg.abs_tolerance) {
                        emit = 1;
                    }
                } else if (use_rel_tol) {
                    if (!rec_is_finite ||
                        (orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS)) {
                        emit = 1;
                    } else {
                        double sc_cap = (slice_amax[t] > 0.0 && fiber_amax[m] > 0.0f)
                            ? fmin(slice_amax[t], (double)fiber_amax[m])
                            : fmax(slice_amax[t], (double)fiber_amax[m]);
                        double elem_ref = scar_bilateral_rel_elem_ref_f64(
                            fabs((double)ov), sc_cap, sc_cap, (double)cfg.spatial_cfg.max_rel_err
                        );
                        if (d_err > (double)cfg.spatial_cfg.max_rel_err * elem_ref) emit = 1;
                    }
                } else if (!rec_is_finite || d_err > 0.0 ||
                           (orig_bits == SCAR_IEEE_F32_NEG_ZERO_BITS && rec_bits != SCAR_IEEE_F32_NEG_ZERO_BITS)) {
                    emit = 2;
                }
                uint32_t fidx = (uint32_t)((size_t)t * (size_t)m_spatial + m);
                if (emit == 1) {
                    if (num_3d_sp < max_3d_sp) {
                        sp_cands[num_3d_sp].abs_err = (float)d_err;
                        sp_cands[num_3d_sp].flat_idx = fidx;
                        sp_cands[num_3d_sp].exact_bits = orig_bits;
                        ++num_3d_sp;
                    }
                } else if (emit == 2) {
                    /* Clamp finite error to FLT_MAX so +INFINITY stays strictly exclusive to !orig_is_finite */
                    float err_f = orig_is_finite
                                      ? scar_clamp_f64_to_f32(d_err)
                                      : (float)INFINITY;
                    if (err_f == 0.0f && orig_is_finite) {
                        err_f = (float)SCAR_FLT_TRUE_MIN_F64; /* FLT_TRUE_MIN: lowest positive Top-K heap priority */
                    }
                    if (num_3d_sp < max_3d_sp) {
                        sp_cands[num_3d_sp].abs_err = err_f;
                        sp_cands[num_3d_sp].flat_idx = fidx;
                        sp_cands[num_3d_sp].exact_bits = orig_bits;
                        ++num_3d_sp;
                        if (num_3d_sp == max_3d_sp) {
                            for (int hi = (int)(max_3d_sp >> 1) - 1; hi >= 0; --hi) {
                                scar_nd_heap_sift_down(sp_cands, max_3d_sp, (uint32_t)hi);
                            }
                        }
                    } else if (err_f > sp_cands[0].abs_err) {
                        sp_cands[0].abs_err = err_f;
                        sp_cands[0].flat_idx = fidx;
                        sp_cands[0].exact_bits = orig_bits;
                        scar_nd_heap_sift_down(sp_cands, max_3d_sp, 0u);
                    }
                }
            }
        }
        if (num_3d_sp > 1u) {
            qsort(sp_cands, num_3d_sp, sizeof(ScarNdSpikeCand), scar_nd_cmp_spike_idx);
        }
    }

    size_t off = 64u;
    size_t shape_off = off; off += SCAR_ALIGN64((size_t)ndim * sizeof(uint64_t));
    size_t uspec_off = off; off += SCAR_ALIGN64((size_t)d0 * (size_t)k_spec * sizeof(float));
    size_t zf_off = 0u;
    if (zero_fiber_cnt > 0u) { zf_off = off; off += SCAR_ALIGN64(zf_words * sizeof(uint64_t)); }
    size_t nf_off = 0u, np_off = 0u, nanmask_off = 0u;
    if (nan_fiber_cnt > 0u) {
        nf_off = off;
        off += SCAR_ALIGN64(zf_words * sizeof(uint64_t));
    }
    if (nan_vox_blocks > 0u) {
        np_off = scar_popcnt_reserve_section(&off, vox_dir_w, nan_vox_blocks);
    }
    nanmask_off = (nan_fiber_cnt > 0u) ? nf_off : np_off;
    size_t sp3_off = 0u;
    if (num_3d_sp > 0u) { sp3_off = off; off += SCAR_ALIGN64((size_t)num_3d_sp * sizeof(ScarND3DSpike)); }
    size_t sc2d_off = off; off += SCAR_ALIGN64(sc2d_len);

    size_t raw_len = 64u + SCAR_ALIGN64((size_t)ndim * sizeof(uint64_t)) + SCAR_ALIGN64(total_numel * 4u);
    if (off >= raw_len && raw_len <= dst_cap) {
        encoded_len = scar_nd_write_raw_bypass(src, shape, ndim, total_numel, dst, dst_cap);
        goto cleanup;
    }
    if (off > dst_cap || off > (size_t)UINT32_MAX || sc2d_len > (size_t)UINT32_MAX) goto cleanup;

    memset(dst, 0, off);
    memcpy(dst + shape_off, shape, (size_t)ndim * sizeof(uint64_t));
    memcpy(dst + uspec_off, u_spec, (size_t)d0 * (size_t)k_spec * sizeof(float));
    if (zero_fiber_cnt > 0u) memcpy(dst + zf_off, zfiber, zf_words * sizeof(uint64_t));
    if (nan_fiber_cnt > 0u)  memcpy(dst + nf_off, nfiber, zf_words * sizeof(uint64_t));
    if (nan_vox_blocks > 0u) {
        scar_popcnt_write_section(dst + np_off, vox_nan, num_vox_blks, vox_dir_w, nan_vox_blocks);
    }
    if (num_3d_sp > 0u) {
        for (uint32_t i = 0u; i < num_3d_sp; ++i) {
            ScarND3DSpike s;
            s.flat_idx = sp_cands[i].flat_idx;
            memcpy(&s.exact_val, &sp_cands[i].exact_bits, sizeof(uint32_t));
            nd_st_sp3(dst + sp3_off, i, s);
        }
    }
    memcpy(dst + sc2d_off, sc2d_blob, sc2d_len);

    ScarContainerHeaderNDv1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARNDv1", 8u);
    hdr.version = 1u;
    hdr.ndim = ndim;
    hdr.k_spec = k_spec;
    hdr.flags = ((zero_fiber_cnt > 0u) ? SCAR_ND_FLAG_ZERO_FIBER : 0u)
                | ((nan_fiber_cnt > 0u) ? SCAR_ND_FLAG_NAN_FIBER : 0u)
                | ((nan_vox_blocks > 0u) ? SCAR_ND_FLAG_POPCNT_NANMASK : 0u)
                | ((num_3d_sp > 0u) ? SCAR_ND_FLAG_HAS_SPIKES3D : 0u);
    hdr.num_3d_spikes = num_3d_sp;
    hdr.shape_offset = (uint32_t)shape_off;
    hdr.u_spec_offset = (uint32_t)uspec_off;
    hdr.zfiber_offset = (uint32_t)zf_off;
    hdr.spikes3d_offset = (uint32_t)sp3_off;
    hdr.sc2d_offset = (uint32_t)sc2d_off;
    hdr.sc2d_len = (uint32_t)sc2d_len;
    hdr.nanmask_offset = (uint32_t)nanmask_off;
    scar_seal_header64_crc32(dst, off, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    encoded_len = off;

cleanup:
    if (owns_local) scar_arena_destroy(&local_arena);
    else if (arena != NULL) scar_arena_reset(arena, saved_mark);
    return encoded_len;
}

size_t scar_nd_encode_to_buf(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg_in,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_nd_encode_with_backend(src, shape, ndim, cfg_in, arena_opt, dst, dst_cap, NULL);
}

int scar_nd_bind_view(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarNDMmapView* out_view
) {
    if (base == NULL || out_view == NULL || byte_len < 128u) return -1;
    memset(out_view, 0, sizeof(*out_view));

    ScarContainerHeaderNDv1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARNDv1", 8u) != 0 || hdr.version != 1u) return -1;
    if (hdr.ndim < 3u || hdr.ndim > SCAR_ND_MAX_DIMS || (hdr.flags & ~SCAR_ND_FLAG_KNOWN_MASK) != 0u) return -1;
    if (scar_crc32_compute(base, 60u, 0u) != hdr.hdr_crc32) return -1;
    if (verify_crc && scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != hdr.payload_crc32) return -1;

    uint64_t shape_bytes = (uint64_t)hdr.ndim * 8ULL;
    if ((hdr.shape_offset & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)hdr.shape_offset, shape_bytes, (uint64_t)byte_len)) return -1;
    memcpy(out_view->shape, base + hdr.shape_offset, (size_t)shape_bytes);

    uint32_t d0 = 0u, d1 = 0u, d2_flat = 0u, m_sp = 0u, total = 0u;
    if (scar_nd_validate_shape(out_view->shape, hdr.ndim, &d0, &d1, &d2_flat, &m_sp, &total) != 0) return -1;

    out_view->base_ptr = base;
    out_view->byte_len = byte_len;
    out_view->hdr = hdr;
    out_view->d0 = d0;
    out_view->d1 = d1;
    out_view->d2_flat = d2_flat;

    ScarSpan64 spans[12];
    size_t n_spans = 0u;
    spans[n_spans++] = (ScarSpan64){0ULL, 64ULL};
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.shape_offset, (uint64_t)hdr.shape_offset + shape_bytes};

    if ((hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        if (hdr.flags != SCAR_ND_FLAG_RAW_BYPASS || hdr.num_3d_spikes != 0u || hdr.k_spec != 0u ||
            hdr.u_spec_offset != 0u || hdr.zfiber_offset != 0u || hdr.spikes3d_offset != 0u ||
            hdr.nanmask_offset != 0u) {
            return -1;
        }
        uint64_t raw_bytes = (uint64_t)total * 4ULL;
        uint64_t exp_sc2d_off = 64ULL + SCAR_ALIGN64_U64(shape_bytes);
        if (hdr.shape_offset != 64u || (uint64_t)hdr.sc2d_offset != exp_sc2d_off ||
            (hdr.sc2d_offset & 63u) != 0u || (uint64_t)hdr.sc2d_len != raw_bytes ||
            hdr.sc2d_offset > byte_len ||
            SCAR_ALIGN64_U64(raw_bytes) != (uint64_t)(byte_len - (size_t)hdr.sc2d_offset)) {
            return -1;
        }
        spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.sc2d_offset, (uint64_t)hdr.sc2d_offset + raw_bytes};
        if (!scar_spans64_verify_disjoint(spans, n_spans)) return -1;
        out_view->raw_bypass_f32 = base + hdr.sc2d_offset;
        return 0;
    }

    if (hdr.k_spec == 0u || hdr.k_spec > d0 || hdr.k_spec > SCAR_ND_MAX_D0) return -1;
    if (((hdr.flags & SCAR_ND_FLAG_HAS_SPIKES3D) != 0u) != (hdr.num_3d_spikes > 0u)) return -1;

    uint64_t uspec_bytes = (uint64_t)d0 * (uint64_t)hdr.k_spec * 4ULL;
    if ((hdr.u_spec_offset & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)hdr.u_spec_offset, uspec_bytes, (uint64_t)byte_len)) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.u_spec_offset, (uint64_t)hdr.u_spec_offset + uspec_bytes};

    uint64_t zf_words64 = ((uint64_t)m_sp + 63ULL) >> 6;
    uint64_t zf_bytes   = zf_words64 * 8ULL;
    if ((hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) {
        if ((hdr.zfiber_offset & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)hdr.zfiber_offset, zf_bytes, (uint64_t)byte_len)) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.zfiber_offset, (uint64_t)hdr.zfiber_offset + zf_bytes};
    } else if (hdr.zfiber_offset != 0u) {
        return -1;
    }

    int has_nan_fiber  = ((hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) ? 1 : 0;
    int has_popcnt_nan = ((hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) ? 1 : 0;
    uint32_t np_off = 0u, np_active = 0u;
    uint32_t num_vox_blks = (total + 63u) >> 6;
    uint32_t vox_dir_w    = (num_vox_blks + 63u) >> 6;
    if (has_nan_fiber || has_popcnt_nan) {
        if ((hdr.nanmask_offset & 63u) != 0u || hdr.nanmask_offset < 64u) return -1;
        if (has_nan_fiber) {
            if (!scar_range_in_bounds_u64((uint64_t)hdr.nanmask_offset, zf_bytes, (uint64_t)byte_len)) return -1;
            spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.nanmask_offset, (uint64_t)hdr.nanmask_offset + zf_bytes};
        }
        if (has_popcnt_nan) {
            uint64_t np_off64 = has_nan_fiber
                ? ((uint64_t)hdr.nanmask_offset + SCAR_ALIGN64_U64(zf_bytes))
                : (uint64_t)hdr.nanmask_offset;
            if (np_off64 > (uint64_t)UINT32_MAX) return -1;
            np_off = (uint32_t)np_off64;
            if (scar_popcnt_validate_section(base, byte_len, np_off, vox_dir_w, num_vox_blks,
                                             &np_active, spans, &n_spans) != 0) {
                return -1;
            }
        }
    } else if (hdr.nanmask_offset != 0u) {
        return -1;
    }

    if (hdr.num_3d_spikes > 0u) {
        uint64_t sp_bytes = (uint64_t)hdr.num_3d_spikes * sizeof(ScarND3DSpike);
        if ((hdr.spikes3d_offset & 63u) != 0u || !scar_range_in_bounds_u64((uint64_t)hdr.spikes3d_offset, sp_bytes, (uint64_t)byte_len)) return -1;
        spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.spikes3d_offset, (uint64_t)hdr.spikes3d_offset + sp_bytes};
    } else if (hdr.spikes3d_offset != 0u) {
        return -1;
    }

    if ((hdr.sc2d_offset & 63u) != 0u || hdr.sc2d_len < 128u ||
        !scar_range_in_bounds_u64((uint64_t)hdr.sc2d_offset, (uint64_t)hdr.sc2d_len, (uint64_t)byte_len)) return -1;
    spans[n_spans++] = (ScarSpan64){(uint64_t)hdr.sc2d_offset, (uint64_t)hdr.sc2d_offset + (uint64_t)hdr.sc2d_len};

    /* Law 1: Verify span disjointness BEFORE reading payload contents */
    if (!scar_spans64_verify_disjoint(spans, n_spans)) return -1;

    out_view->u_spec = base + hdr.u_spec_offset;
    for (uint32_t i = 0u; i < d0 * hdr.k_spec; ++i) {
        if (!scar_isfinite_f32(scar_ld_f32(out_view->u_spec + (size_t)i * 4u))) return -1;
    }

    uint32_t m_rem = m_sp & 63u;
    uint64_t m_tail_mask = (m_rem != 0u) ? ((1ULL << m_rem) - 1ULL) : ~0ULL;
    if ((hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) {
        out_view->zero_fiber_u64 = base + hdr.zfiber_offset;
        uint64_t last_zw = scar_ld_u64(out_view->zero_fiber_u64 + (size_t)(zf_words64 - 1ULL) * 8u);
        if ((last_zw & ~m_tail_mask) != 0ULL) return -1;
    }
    if (has_nan_fiber) {
        out_view->nan_fiber_u64 = base + hdr.nanmask_offset;
        uint64_t nf_any = 0ULL;
        for (uint64_t w = 0ULL; w < zf_words64; ++w) {
            uint64_t nw = scar_ld_u64(out_view->nan_fiber_u64 + (size_t)w * 8u);
            if (w + 1ULL == zf_words64 && (nw & ~m_tail_mask) != 0ULL) return -1;
            if (out_view->zero_fiber_u64 != NULL) {
                uint64_t zw = scar_ld_u64(out_view->zero_fiber_u64 + (size_t)w * 8u);
                if ((zw & nw) != 0ULL) return -1;
            }
            nf_any |= nw;
        }
        if (nf_any == 0ULL) return -1;
    }
    if (has_popcnt_nan) {
        const uint8_t* np_sec = base + np_off;
        if (scar_popcnt_validate_dir_strict(np_sec, vox_dir_w, np_active, num_vox_blks) != 0) return -1;
        out_view->nan_popcnt_offset = np_off;
        out_view->nan_dir_u64       = np_sec + 8u;
        out_view->nan_words_u64     = out_view->nan_dir_u64 + (size_t)vox_dir_w * 8u;
        out_view->nan_prefix_u32    = out_view->nan_words_u64 + (size_t)np_active * 8u;
        out_view->nan_dir_words     = vox_dir_w;
        out_view->nan_active_cnt    = np_active;

        /* Law 1 deep check: every active POPCNT word non-zero, zero trailing bits >= total,
         * and disjoint from ZERO_FIBER | NAN_FIBER */
        uint32_t tot_rem = total & 63u;
        uint64_t tot_tail_mask = (tot_rem != 0u) ? ((1ULL << tot_rem) - 1ULL) : ~0ULL;
        uint32_t slot = 0u;
        for (uint32_t w = 0u; w < vox_dir_w; ++w) {
            uint64_t dw = scar_ld_u64(out_view->nan_dir_u64 + (size_t)w * 8u);
            while (dw != 0ULL) {
                uint32_t bit = (uint32_t)__builtin_ctzll(dw);
                dw &= (dw - 1ULL);
                uint32_t vblk = (w << 6) + bit;
                uint64_t nm_w = scar_ld_u64(out_view->nan_words_u64 + (size_t)slot * 8u);
                ++slot;
                if (nm_w == 0ULL) return -1;
                if (vblk + 1u == num_vox_blks && (nm_w & ~tot_tail_mask) != 0ULL) return -1;
                if (out_view->zero_fiber_u64 != NULL || out_view->nan_fiber_u64 != NULL) {
                    uint64_t base_flat = (uint64_t)vblk << 6;
                    uint64_t cur_m = base_flat % (uint64_t)m_sp;
                    uint32_t prev_b = 0u;
                    uint64_t tmp = nm_w;
                    while (tmp != 0ULL) {
                        uint32_t lb = (uint32_t)__builtin_ctzll(tmp);
                        tmp &= (tmp - 1ULL);
                        cur_m += (uint64_t)(lb - prev_b);
                        while (cur_m >= (uint64_t)m_sp) cur_m -= (uint64_t)m_sp;
                        prev_b = lb;
                        uint32_t mw = (uint32_t)(cur_m >> 6);
                        uint64_t mb = 1ULL << (cur_m & 63ULL);
                        if (out_view->zero_fiber_u64 != NULL &&
                            (scar_ld_u64(out_view->zero_fiber_u64 + (size_t)mw * 8u) & mb) != 0ULL) {
                            return -1;
                        }
                        if (out_view->nan_fiber_u64 != NULL &&
                            (scar_ld_u64(out_view->nan_fiber_u64 + (size_t)mw * 8u) & mb) != 0ULL) {
                            return -1;
                        }
                    }
                }
            }
        }
        if (slot != np_active) return -1;
    }
    if (hdr.num_3d_spikes > 0u) {
        out_view->spikes3d = base + hdr.spikes3d_offset;
        uint32_t prev_idx = 0u;
        for (uint32_t i = 0u; i < hdr.num_3d_spikes; ++i) {
            ScarND3DSpike s = nd_ld_sp3(out_view->spikes3d, i);
            if (s.flat_idx >= total) return -1;
            if (i > 0u && s.flat_idx <= prev_idx) return -1;
            prev_idx = s.flat_idx;
        }
    }

    if (scar_block_view_v6_bind(base + hdr.sc2d_offset, hdr.sc2d_len, verify_crc, &out_view->spatial_view) != 0) {
        return -1;
    }
    if (!scar_sci2d_is_legacy_v2_mode(&out_view->spatial_view)) {
        return -1;
    }
    if (out_view->spatial_view.rows != hdr.k_spec * d1 || out_view->spatial_view.cols != d2_flat) {
        return -1;
    }
    return 0;
}

int scar_nd_decode_voxel_strip_o1(
    const ScarNDMmapView* view,
    uint32_t y_idx,
    uint32_t x_idx,
    float* out_strip_d0
) {
    size_t m_sp_sz = 0u;
    if (out_strip_d0 == NULL || scar_nd_validate_view_layout(view, &m_sp_sz, NULL) != 0 ||
        y_idx >= view->d1 || x_idx >= view->d2_flat) {
        return -1;
    }
    uint32_t m_spatial = (uint32_t)m_sp_sz;
    uint32_t m = y_idx * view->d2_flat + x_idx;

    if ((view->hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        const uint8_t* raw_p = view->base_ptr + view->hdr.sc2d_offset;
        for (uint32_t t = 0u; t < view->d0; ++t) {
            memcpy(&out_strip_d0[t], raw_p + ((size_t)t * (size_t)m_spatial + m) * 4u, 4u);
        }
        return 0;
    }

    uint32_t k_spec = view->hdr.k_spec;

    int is_nan_fiber = 0;
    if ((view->hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u && view->nan_fiber_u64 != NULL) {
        uint64_t nw = scar_ld_u64(view->nan_fiber_u64 + (size_t)(m >> 6) * 8u);
        if (((nw >> (m & 63u)) & 1ULL) != 0ULL) is_nan_fiber = 1;
    }
    int is_zero_fiber = 0;
    if (!is_nan_fiber && (view->hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u && view->zero_fiber_u64 != NULL) {
        uint64_t zw = scar_ld_u64(view->zero_fiber_u64 + (size_t)(m >> 6) * 8u);
        if (((zw >> (m & 63u)) & 1ULL) != 0ULL) is_zero_fiber = 1;
    }

    if (is_nan_fiber) {
        for (uint32_t t = 0u; t < view->d0; ++t) {
            scar_st_u32(&out_strip_d0[t], SCAR_IEEE_F32_QNAN_BITS);
        }
    } else if (is_zero_fiber) {
        memset(out_strip_d0, 0, (size_t)view->d0 * sizeof(float));
    } else {
        uint32_t cb = x_idx >> 6;
        uint32_t lane = x_idx & 63u;
        float coeffs[SCAR_ND_MAX_D0];
        float blk64[64];
        for (uint32_t k = 0u; k < k_spec; ++k) {
            if (scar_v6_read_2d_block_o1(&view->spatial_view, k * view->d1 + y_idx, cb, blk64) != 0) return -1;
            coeffs[k] = blk64[lane];
        }
        const uint8_t* uspec_p = view->base_ptr + view->hdr.u_spec_offset;
        int has_popcnt_nan = ((view->hdr.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u && view->nan_active_cnt > 0u);
        for (uint32_t t = 0u; t < view->d0; ++t) {
            if (has_popcnt_nan) {
                uint32_t flat_idx = t * m_spatial + m;
                uint64_t nm_w = scar_popcnt_prefix_lookup(
                    view->nan_dir_u64, view->nan_prefix_u32, view->nan_words_u64,
                    view->nan_dir_words, view->nan_active_cnt, flat_idx >> 6);
                if (((nm_w >> (flat_idx & 63u)) & 1ULL) != 0ULL) {
                    scar_st_u32(&out_strip_d0[t], SCAR_IEEE_F32_QNAN_BITS);
                    continue;
                }
            }
            double acc = 0.0;
            const uint8_t* urow = uspec_p + ((size_t)t * (size_t)k_spec) * 4u;
            for (uint32_t k = 0u; k < k_spec; ++k) {
                acc += (double)scar_ld_f32(urow + (size_t)k * 4u) * (double)coeffs[k];
            }
            out_strip_d0[t] = scar_clamp_f64_to_f32(acc);
        }
    }

    if (view->hdr.num_3d_spikes > 0u) {
        const uint8_t* sp_p = view->base_ptr + view->hdr.spikes3d_offset;
        uint32_t nsp = view->hdr.num_3d_spikes;
        for (uint32_t t = 0u; t < view->d0; ++t) {
            uint32_t target = t * m_spatial + m;
            uint32_t lo = 0u, hi = nsp;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (nd_ld_sp3(sp_p, mid).flat_idx < target) lo = mid + 1u;
                else hi = mid;
            }
            if (lo < nsp) {
                ScarND3DSpike sp = nd_ld_sp3(sp_p, lo);
                if (sp.flat_idx == target) memcpy(&out_strip_d0[t], &sp.exact_val, 4u);
            }
        }
    }
    return 0;
}

size_t scar_nd_decode_from_buf(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap,
    uint64_t out_shape_opt[SCAR_ND_MAX_DIMS],
    uint32_t* out_ndim_opt
) {
    ScarNDMmapView view;
    if (scar_nd_bind_view(src, src_len, 1, &view) != 0) return 0u;
    size_t m_spatial = (size_t)view.d1 * (size_t)view.d2_flat;
    size_t total = (size_t)view.d0 * m_spatial;
    if (out_ndim_opt) *out_ndim_opt = view.hdr.ndim;
    if (out_shape_opt) memcpy(out_shape_opt, view.shape, (size_t)view.hdr.ndim * sizeof(uint64_t));
    if (dst == NULL) return total;
    if (dst_numel_cap < total) return 0u;

    if ((view.hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        memcpy(dst, view.base_ptr + view.hdr.sc2d_offset, total * sizeof(float));
        return total;
    }

    size_t emap_numel = (size_t)view.hdr.k_spec * m_spatial;
    if (emap_numel > (size_t)(SIZE_MAX - 4160u) / sizeof(float)) return 0u;
    ScarScratchArena local_arena;
    ScarScratchArena* arena = arena_opt;
    size_t saved_mark = 0u;
    int owns_local = 0;
    size_t need = SCAR_ALIGN64(emap_numel * sizeof(float)) + 4096u;
    if (!scar_arena_has_room(arena, need)) {
        if (scar_arena_init_heap(&local_arena, need) != 0) return 0u;
        arena = &local_arena;
        owns_local = 1;
    } else {
        saved_mark = scar_arena_mark(arena);
    }

    float* emap = (float*)scar_arena_alloc64(arena, emap_numel * sizeof(float));
    if (!emap) {
        if (owns_local) scar_arena_destroy(&local_arena);
        else scar_arena_reset(arena, saved_mark);
        return 0u;
    }
    size_t dec = scar_sci2d_decode_from_buf(view.base_ptr + view.hdr.sc2d_offset, view.hdr.sc2d_len,
                                            arena, emap, emap_numel, NULL, NULL);
    if (dec != emap_numel) {
        if (owns_local) scar_arena_destroy(&local_arena);
        else scar_arena_reset(arena, saved_mark);
        return 0u;
    }

    ScarNdSynthSliceCtx sctx;
    memset(&sctx, 0, sizeof(sctx));
    sctx.uspec_bytes    = view.base_ptr + view.hdr.u_spec_offset;
    sctx.emap           = emap;
    sctx.zfiber_bytes   = ((view.hdr.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) ? view.zero_fiber_u64 : NULL;
    sctx.nfiber_bytes   = ((view.hdr.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) ? view.nan_fiber_u64 : NULL;
    sctx.nan_dir_u64    = view.nan_dir_u64;
    sctx.nan_prefix_u32 = view.nan_prefix_u32;
    sctx.nan_words_u64  = view.nan_words_u64;
    sctx.nan_dir_words  = view.nan_dir_words;
    sctx.nan_active_cnt = view.nan_active_cnt;
    sctx.dst_3d         = dst;
    sctx.k_spec         = view.hdr.k_spec;
    sctx.m_spatial      = m_spatial;
    scar_parallel_chunks_run((size_t)view.d0, (total >= 16384u && view.d0 >= 4u) ? 4u : SIZE_MAX, scar_nd_synth_slice_worker, &sctx);
    if (view.hdr.num_3d_spikes > 0u) {
        const uint8_t* sp_p = view.base_ptr + view.hdr.spikes3d_offset;
        for (uint32_t i = 0u; i < view.hdr.num_3d_spikes; ++i) {
            ScarND3DSpike sp = nd_ld_sp3(sp_p, i);
            if ((size_t)sp.flat_idx < total) memcpy(&dst[sp.flat_idx], &sp.exact_val, 4u);
        }
    }

    if (owns_local) scar_arena_destroy(&local_arena);
    else scar_arena_reset(arena, saved_mark);
    return total;
}

int scar_nd_write_file(const char* path, const float* src, const uint64_t* shape, uint32_t ndim, const ScarNDConfig* cfg) {
    if (path == NULL || src == NULL || shape == NULL) return -1;
    size_t cap = scar_nd_max_encoded_bytes(shape, ndim, cfg);
    if (cap == 0u) return -1;
    void* raw_p = scar_aligned_alloc64(cap);
    if (raw_p == NULL) return -1;
    uint8_t* buf = (uint8_t*)raw_p;
    size_t len = scar_nd_encode_to_buf(src, shape, ndim, cfg, NULL, buf, cap);
    if (len == 0u) { free(buf); return -1; }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

/* ============================================================================
 * 2. Extended SZR6 N-D 14-Dtype Strided Zarr v3 Codec (MIG-04, Quebra 3 & 7)
 * ============================================================================ */

size_t scar_zarr_dtype_elem_bytes(ScarZarrDtype dtype) {
    return (size_t)scar_core_zarr_dtype_elem_bytes((uint32_t)dtype);
}

int scar_stride_view_init_contiguous(
    ScarStrideView* view,
    void* data,
    const uint64_t* shape,
    uint32_t ndim,
    ScarZarrDtype dtype,
    int big_endian
) {
    if (view == NULL || data == NULL || shape == NULL || ndim == 0u || ndim > SCAR_ND_MAX_DIMS) return -1;
    size_t esz = scar_zarr_dtype_elem_bytes(dtype);
    if (esz == 0u) return -1;
    memset(view, 0, sizeof(*view));
    view->data = data;
    view->ndim = ndim;
    view->dtype = dtype;
    view->big_endian = big_endian ? 1 : 0;
    int64_t stride = (int64_t)esz;
    for (int d = (int)ndim - 1; d >= 0; --d) {
        if (shape[d] == 0ULL) return -1;
        view->shape[d] = shape[d];
        view->byte_strides[d] = stride;
        if ((uint64_t)stride > (uint64_t)INT64_MAX / shape[d]) return -1;
        stride *= (int64_t)shape[d];
    }
    return 0;
}

static inline int scar_dtype_is_int(ScarZarrDtype dt) {
    return scar_core_zarr_dtype_is_int((uint32_t)dt);
}

static inline int scar_dtype_is_complex(ScarZarrDtype dt) {
    return scar_core_zarr_dtype_is_complex((uint32_t)dt);
}

/* Validate stride view numel, complex 2*numel bound, raw_bytes <= UINT32_MAX, and int64 offset safety (C6/C7/M4) */
static int scar_stride_view_validate(const ScarStrideView* v, int for_write, uint64_t* out_numel) {
    if (v == NULL || v->data == NULL || v->ndim == 0u || v->ndim > SCAR_ND_MAX_DIMS) return -1;
    size_t esz = scar_zarr_dtype_elem_bytes(v->dtype);
    if (esz == 0u) return -1;
    uint64_t max_n = scar_dtype_is_complex(v->dtype) ? (0x7FFFFFFFULL / 2ULL) : 0x7FFFFFFFULL;
    uint64_t max_by_bytes = (uint64_t)UINT32_MAX / (uint64_t)esz;
    if (max_n > max_by_bytes) max_n = max_by_bytes;
    uint64_t max_by_sz = (uint64_t)(SIZE_MAX - 512u) / (uint64_t)esz;
    if (max_n > max_by_sz) max_n = max_by_sz;

    uint64_t n = 1ULL;
    uint64_t max_pos_off = 0ULL;
    uint64_t max_neg_off = 0ULL;
    for (uint32_t d = 0u; d < v->ndim; ++d) {
        if (v->shape[d] == 0ULL || n > max_n / v->shape[d]) return -1;
        n *= v->shape[d];
        if (v->shape[d] > 1ULL) {
            if (for_write && v->byte_strides[d] == 0) return -1; /* Broadcast write aliasing forbidden */
            uint64_t span = v->shape[d] - 1ULL;
            int64_t st = v->byte_strides[d];
            if (st == INT64_MIN) return -1;
            uint64_t ast = (st < 0) ? (uint64_t)(-st) : (uint64_t)st;
            if (ast > (uint64_t)INT64_MAX / span) return -1;
            uint64_t contrib = ast * span;
            if (st > 0) {
                if (contrib > (uint64_t)INT64_MAX - max_pos_off) return -1;
                max_pos_off += contrib;
            } else if (st < 0) {
                if (contrib > (uint64_t)INT64_MAX - max_neg_off) return -1;
                max_neg_off += contrib;
            }
        }
    }
    *out_numel = n;
    return 0;
}

static inline void scar_bswap_copy(uint8_t* dst, const uint8_t* src, size_t n, int do_swap) {
    if (!do_swap || n <= 1u) { memcpy(dst, src, n); return; }
    if (n == 2u) { scar_st_u16(dst, (uint16_t)scar_core_bswap16_u32(scar_ld_u16(src))); return; }
    if (n == 4u) { scar_st_u32(dst, scar_core_bswap32(scar_ld_u32(src))); return; }
    if (n == 8u) { scar_st_u64(dst, scar_core_bswap64(scar_ld_u64(src))); return; }
    for (size_t i = 0u; i < n; ++i) dst[i] = src[n - 1u - i];
}

static inline void scar_read_strided_elem(const ScarStrideView* view, const uint64_t coords[SCAR_ND_MAX_DIMS], uint8_t out_le[16]) {
    int64_t byte_off = 0;
    for (uint32_t d = 0u; d < view->ndim; ++d) byte_off += (int64_t)coords[d] * view->byte_strides[d];
    const uint8_t* p = ((const uint8_t*)view->data) + byte_off;
    size_t esz = scar_zarr_dtype_elem_bytes(view->dtype);
    if (view->dtype == SCAR_ZARR_DTYPE_C64) {
        scar_bswap_copy(out_le, p, 4u, view->big_endian);
        scar_bswap_copy(out_le + 4u, p + 4u, 4u, view->big_endian);
    } else if (view->dtype == SCAR_ZARR_DTYPE_C128) {
        scar_bswap_copy(out_le, p, 8u, view->big_endian);
        scar_bswap_copy(out_le + 8u, p + 8u, 8u, view->big_endian);
    } else {
        scar_bswap_copy(out_le, p, esz, view->big_endian);
    }
}

static inline void scar_write_strided_elem(ScarStrideView* view, const uint64_t coords[SCAR_ND_MAX_DIMS], const uint8_t in_le[16]) {
    int64_t byte_off = 0;
    for (uint32_t d = 0u; d < view->ndim; ++d) byte_off += (int64_t)coords[d] * view->byte_strides[d];
    uint8_t* p = ((uint8_t*)view->data) + byte_off;
    size_t esz = scar_zarr_dtype_elem_bytes(view->dtype);
    if (view->dtype == SCAR_ZARR_DTYPE_C64) {
        scar_bswap_copy(p, in_le, 4u, view->big_endian);
        scar_bswap_copy(p + 4u, in_le + 4u, 4u, view->big_endian);
    } else if (view->dtype == SCAR_ZARR_DTYPE_C128) {
        scar_bswap_copy(p, in_le, 8u, view->big_endian);
        scar_bswap_copy(p + 8u, in_le + 8u, 8u, view->big_endian);
    } else {
        scar_bswap_copy(p, in_le, esz, view->big_endian);
    }
}

static int scar_odometer_next(uint64_t coords[SCAR_ND_MAX_DIMS], const uint64_t shape[SCAR_ND_MAX_DIMS], uint32_t ndim) {
    for (int d = (int)ndim - 1; d >= 0; --d) {
        ++coords[d];
        if (coords[d] < shape[d]) return 1;
        coords[d] = 0ULL;
    }
    return 0;
}

static inline double scar_elem_le_to_f64(const uint8_t le[16], ScarZarrDtype dt) {
    switch (dt) {
        case SCAR_ZARR_DTYPE_BOOL: return (double)(le[0] != 0u ? 1 : 0);
        case SCAR_ZARR_DTYPE_I8:   { int8_t v;   memcpy(&v, le, 1u); return (double)v; }
        case SCAR_ZARR_DTYPE_U8:   return (double)le[0];
        case SCAR_ZARR_DTYPE_I16:  return (double)scar_ld_le_i16(le);
        case SCAR_ZARR_DTYPE_U16:  return (double)scar_ld_le16(le);
        case SCAR_ZARR_DTYPE_I32:  return (double)scar_ld_le_i32(le);
        case SCAR_ZARR_DTYPE_U32:  return (double)scar_ld_le32(le);
        case SCAR_ZARR_DTYPE_I64:  return (double)scar_ld_le_i64(le);
        case SCAR_ZARR_DTYPE_U64:  return (double)scar_ld_le64(le);
        case SCAR_ZARR_DTYPE_F16:  return (double)scar_f16_bits_to_f32(scar_ld_le16(le));
        case SCAR_ZARR_DTYPE_F32:  return (double)scar_bits_to_f32(scar_ld_le32(le));
        case SCAR_ZARR_DTYPE_F64:  return scar_bits_to_f64(scar_ld_le64(le));
        default:                   return 0.0;
    }
}

static inline uint64_t scar_elem_le_to_u64_bits(const uint8_t le[16], ScarZarrDtype dt) {
    switch (dt) {
        case SCAR_ZARR_DTYPE_BOOL: return (uint64_t)(le[0] != 0u ? 1u : 0u);
        case SCAR_ZARR_DTYPE_I8:   { int8_t v;   memcpy(&v, le, 1u); return (uint64_t)(int64_t)v; }
        case SCAR_ZARR_DTYPE_U8:   return (uint64_t)le[0];
        case SCAR_ZARR_DTYPE_I16:  return (uint64_t)(int64_t)scar_ld_le_i16(le);
        case SCAR_ZARR_DTYPE_U16:  return (uint64_t)scar_ld_le16(le);
        case SCAR_ZARR_DTYPE_I32:  return (uint64_t)(int64_t)scar_ld_le_i32(le);
        case SCAR_ZARR_DTYPE_U32:  return (uint64_t)scar_ld_le32(le);
        case SCAR_ZARR_DTYPE_I64:  return (uint64_t)scar_ld_le_i64(le);
        case SCAR_ZARR_DTYPE_U64:  return scar_ld_le64(le);
        default:                   return 0ULL;
    }
}

static inline void scar_u64_bits_to_elem_le(uint64_t u, ScarZarrDtype dt, uint8_t le[16]) {
    memset(le, 0, 16u);
    switch (dt) {
        case SCAR_ZARR_DTYPE_BOOL: le[0] = (u != 0ULL) ? 1u : 0u; break;
        case SCAR_ZARR_DTYPE_I8:   { int8_t v = (int8_t)(int64_t)u; memcpy(le, &v, 1u); break; }
        case SCAR_ZARR_DTYPE_U8:   le[0] = (uint8_t)u; break;
        case SCAR_ZARR_DTYPE_I16:  { int16_t v = (int16_t)(int64_t)u; memcpy(le, &v, 2u); break; }
        case SCAR_ZARR_DTYPE_U16:  scar_st_u16(le, (uint16_t)u); break;
        case SCAR_ZARR_DTYPE_I32:  { int32_t v = (int32_t)(int64_t)u; memcpy(le, &v, 4u); break; }
        case SCAR_ZARR_DTYPE_U32:  scar_st_u32(le, (uint32_t)u); break;
        case SCAR_ZARR_DTYPE_I64:  { int64_t v = (int64_t)u; memcpy(le, &v, 8u); break; }
        case SCAR_ZARR_DTYPE_U64:  scar_st_u64(le, u); break;
        default: break;
    }
}

/* Single-source bit-exact integer modular predictor lives in scar_math_2e_core.inc
 * (scar_core_f32_exp2_to_u64_modular_pred), guaranteeing 0-ULP parity across C11, CUDA & Metal MSL. */

/* ScarZarrPatchEntryU64 lives canonically in scar_gpu_abi_structs.inc / scar_scientific_codec.h */

static inline ScarZarrPatchEntryU64 zarr_ld_patch(const uint8_t* base, uint32_t idx) {
    ScarZarrPatchEntryU64 e;
    memcpy(&e, base + (size_t)idx * sizeof(e), sizeof(e));
    return e;
}

static int zarr_should_use_nd_tucker(const ScarStrideView* sv, const ScarSci2DConfig* cfg) {
    if (scar_dtype_is_complex(sv->dtype)) return 0;
    if (sv->ndim < 3u || sv->shape[0] < 3ULL || sv->shape[0] > 512ULL) return 0;
    if (cfg != NULL && (cfg->abs_tolerance > 0.0 || cfg->max_rel_err > 0.0f)) return 0; /* H7 fix */
    return 1;
}

size_t scar_zarr3_nd_max_encoded_bytes(const ScarStrideView* src_view, const ScarSci2DConfig* cfg) {
    uint64_t numel = 0ULL;
    if (scar_stride_view_validate(src_view, 0, &numel) != 0) return 0u;
    if (cfg != NULL) {
        if (cfg->codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && cfg->codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
            return 0u;
        }
        if (scar_sci2d_config_validate_tolerances(cfg->max_rel_err, cfg->abs_tolerance) != 0) {
            return 0u;
        }
    }
    size_t esz = scar_zarr_dtype_elem_bytes(src_view->dtype);
    uint64_t raw_bytes64 = numel * (uint64_t)esz;
    uint64_t hdr_shape64 = 64ULL + SCAR_ALIGN64_U64((uint64_t)src_view->ndim * (uint64_t)sizeof(uint64_t));
    uint64_t f_count64 = scar_dtype_is_complex(src_view->dtype) ? (numel * 2ULL) : numel;
    uint64_t core_cap64 = 0ULL;
    if (zarr_should_use_nd_tucker(src_view, cfg)) {
        ScarNDConfig nd_cfg;
        scar_nd_default_config(&nd_cfg, (src_view->shape[0] < 8ULL) ? (uint32_t)src_view->shape[0] : 8u,
                               (cfg != NULL) ? cfg->codec_mode : SCAR_SCI2D_CODEC_D4_VQ4);
        if (cfg != NULL) {
            nd_cfg.spatial_cfg = *cfg;
            nd_cfg.max_3d_spikes = cfg->max_point_spikes;
        }
        core_cap64 = (uint64_t)scar_nd_max_encoded_bytes(src_view->shape, src_view->ndim, &nd_cfg);
    } else {
        uint64_t rows64 = (src_view->ndim >= 2u) ? src_view->shape[0] : 1ULL;
        uint64_t cols64 = f_count64 / rows64;
        if (rows64 <= (uint64_t)UINT32_MAX && cols64 <= (uint64_t)UINT32_MAX) {
            core_cap64 = (uint64_t)scar_sci2d_max_encoded_bytes((uint32_t)rows64, (uint32_t)cols64, cfg);
        }
    }
    if (raw_bytes64 > UINT64_MAX - 128ULL || core_cap64 > UINT64_MAX - 64ULL) return 0u;
    uint64_t patch_cap64 = SCAR_ALIGN64_U64(raw_bytes64 + 64ULL);
    uint64_t raw_cap64 = 0ULL;
    if (scar_checked_add_u64(&raw_cap64, hdr_shape64) != 0 ||
        scar_checked_add_u64(&raw_cap64, SCAR_ALIGN64_U64(raw_bytes64)) != 0 ||
        scar_checked_add_u64(&raw_cap64, 64ULL) != 0) {
        return 0u;
    }
    uint64_t total64 = 0ULL;
    if (scar_checked_add_u64(&total64, hdr_shape64) != 0 ||
        scar_checked_add_u64(&total64, SCAR_ALIGN64_U64(core_cap64)) != 0 ||
        scar_checked_add_u64(&total64, patch_cap64) != 0 ||
        scar_checked_add_u64(&total64, 256ULL) != 0) {
        return 0u;
    }
    uint64_t res64 = (total64 > raw_cap64) ? total64 : raw_cap64;
#if SIZE_MAX < UINT64_MAX
    if (res64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    return (size_t)res64;
}

static inline double scar_ldexp_f32_to_f64_finite_safe(float f, int exp2_val) {
    return scar_bits_to_f64(scar_core_f32_ldexp_to_f64_bits(f, exp2_val, 1));
}

static size_t scar_zarr3_write_raw_chunk(
    const ScarStrideView* src_view,
    uint64_t numel,
    uint8_t* dst,
    size_t dst_cap
) {
    size_t esz = scar_zarr_dtype_elem_bytes(src_view->dtype);
    if (esz == 0u || numel > (uint64_t)UINT32_MAX / (uint64_t)esz) return 0u;
    uint64_t raw_bytes64 = numel * (uint64_t)esz;
    uint64_t shape_off64 = 64ULL;
    uint64_t pay_off64 = shape_off64 + SCAR_ALIGN64_U64((uint64_t)src_view->ndim * (uint64_t)sizeof(uint64_t));
    uint64_t total64 = pay_off64 + SCAR_ALIGN64_U64(raw_bytes64);
    if (raw_bytes64 > (uint64_t)UINT32_MAX) return 0u;
#if SIZE_MAX < UINT64_MAX
    if (total64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    size_t raw_bytes = (size_t)raw_bytes64;
    size_t shape_off = (size_t)shape_off64;
    size_t pay_off = (size_t)pay_off64;
    size_t total = (size_t)total64;
    if (dst == NULL || dst_cap < total) return 0u;
    memset(dst, 0, total);
    memcpy(dst + shape_off, src_view->shape, (size_t)src_view->ndim * sizeof(uint64_t));

    uint64_t coords[SCAR_ND_MAX_DIMS];
    memset(coords, 0, sizeof(coords));
    uint8_t elem[16];
    uint8_t* p = dst + pay_off;
    for (uint64_t i = 0ULL; i < numel; ++i) {
        scar_read_strided_elem(src_view, coords, elem);
        memcpy(p, elem, esz);
        p += esz;
        scar_odometer_next(coords, src_view->shape, src_view->ndim);
    }

    ScarZarr3NdHeaderV2 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SZR6", 4u);
    hdr.version = 2u;
    hdr.dtype_u16 = (uint16_t)src_view->dtype;
    hdr.zflags = SCAR_ZND_FLAG_AUTH_V64 | SCAR_ZND_FLAG_RAW_CHUNK
                 | (src_view->big_endian ? SCAR_ZND_FLAG_BIG_ENDIAN : 0u);
    hdr.ndim = src_view->ndim;
    hdr.payload_len = (uint32_t)raw_bytes;
    hdr.numel = numel;
    hdr.raw_bytes = raw_bytes;
    hdr.shape_crc32 = scar_crc32_compute(dst + shape_off, (size_t)src_view->ndim * sizeof(uint64_t), 0u);
    hdr.payload_crc32 = scar_crc32_compute(dst + pay_off, raw_bytes, 0u);
    memcpy(dst, &hdr, 60u);
    hdr.hdr_crc32 = scar_crc32_compute(dst, 60u, 0u);
    memcpy(dst, &hdr, 64u);
    return total;
}

size_t scar_zarr3_nd_encode_strided(
    const ScarStrideView* src_view,
    const ScarSci2DConfig* cfg_in,
    int exact_lossless,
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap
) {
    uint64_t numel = 0ULL;
    if (scar_stride_view_validate(src_view, 0, &numel) != 0 || dst == NULL) return 0u;
    size_t esz = scar_zarr_dtype_elem_bytes(src_view->dtype);
    size_t raw_bytes = (size_t)numel * esz;

    ScarSci2DConfig cfg;
    if (cfg_in != NULL) cfg = *cfg_in;
    else scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);

    if (cfg.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4 && cfg.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8) {
        return 0u;
    }
    if (scar_sci2d_config_validate_tolerances(cfg.max_rel_err, cfg.abs_tolerance) != 0) {
        return 0u;
    }

    if (numel <= 32ULL) {
        return scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
    }

    int is_complex = scar_dtype_is_complex(src_view->dtype);
    uint64_t f_count64 = is_complex ? (numel * 2ULL) : numel;
    if (f_count64 > 0x7FFFFFFFULL) return 0u;
    int is_f64_family = (src_view->dtype == SCAR_ZARR_DTYPE_F64 || src_view->dtype == SCAR_ZARR_DTYPE_C128);
    int is_int = scar_dtype_is_int(src_view->dtype);
    int use_nd_tucker = zarr_should_use_nd_tucker(src_view, &cfg);

    size_t shape_off = 64u;
    size_t shape_bytes = (size_t)src_view->ndim * sizeof(uint64_t);
    size_t pay_off = shape_off + SCAR_ALIGN64(shape_bytes);
    if (pay_off >= dst_cap) return 0u;

    /* H4/BUG-03/CH-9 fix: checked 64-bit arena sizing for f_count ScarZarrPatchEntryU64 */
    uint64_t need_arena64 = 131072ULL;
    if (scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64(f_count64 * (uint64_t)sizeof(float)) * 2ULL) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64(f_count64 * (uint64_t)sizeof(double))) != 0 ||
        scar_checked_add_u64(&need_arena64, SCAR_ALIGN64_U64(f_count64 * (uint64_t)sizeof(ScarZarrPatchEntryU64))) != 0) {
        return 0u;
    }
#if SIZE_MAX < UINT64_MAX
    if (need_arena64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    size_t f_count = (size_t)f_count64;
    size_t need_arena = (size_t)need_arena64;
    ScarScratchArena local_arena;
    ScarScratchArena* arena = arena_opt;
    size_t saved_mark = 0u;
    int owns_local = 0;
    if (!scar_arena_has_room(arena, need_arena)) {
        if (scar_arena_init_heap(&local_arena, need_arena) != 0) return 0u;
        arena = &local_arena;
        owns_local = 1;
    } else {
        saved_mark = scar_arena_mark(arena);
    }

    size_t encoded_len = 0u;
    double* f64_buf = (double*)scar_arena_alloc64(arena, f_count * sizeof(double));
    float*  f32_buf = (float*)scar_arena_alloc64(arena, f_count * sizeof(float));
    float*  f32_rec = (float*)scar_arena_alloc64(arena, f_count * sizeof(float));
    if (!f64_buf || !f32_buf || !f32_rec) goto cleanup;

    uint64_t coords[SCAR_ND_MAX_DIMS];
    memset(coords, 0, sizeof(coords));
    uint8_t elem[16];
    double amax_d = 0.0;
    double amin_nz_d = DBL_MAX;
    int has_nz_d = 0;
    int has_special_float = 0;
    int has_special_f64 = 0;
    for (uint64_t i = 0ULL; i < numel; ++i) {
        scar_read_strided_elem(src_view, coords, elem);
        if (src_view->dtype == SCAR_ZARR_DTYPE_C64) {
            uint32_t re_b = scar_ld_u32(elem), im_b = scar_ld_u32(elem + 4u);
            if ((re_b & 0x7F800000u) == 0x7F800000u || re_b == SCAR_IEEE_F32_NEG_ZERO_BITS ||
                (im_b & 0x7F800000u) == 0x7F800000u || im_b == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                has_special_float = 1;
            }
            /* ADV-R3-02: Copy raw 32-bit patterns directly to f32_buf (zero float->double->float sNaN quieting) */
            memcpy(&f32_buf[2u * i + 0u], elem, 4u);
            memcpy(&f32_buf[2u * i + 1u], elem + 4u, 4u);
        } else if (src_view->dtype == SCAR_ZARR_DTYPE_F32) {
            uint32_t fb = scar_ld_u32(elem);
            if ((fb & 0x7F800000u) == 0x7F800000u || fb == SCAR_IEEE_F32_NEG_ZERO_BITS) has_special_float = 1;
            /* ADV-R3-02: Copy raw 32-bit pattern directly to f32_buf (zero float->double->float sNaN quieting) */
            memcpy(&f32_buf[i], elem, 4u);
        } else if (src_view->dtype == SCAR_ZARR_DTYPE_C128) {
            uint64_t re_u = scar_ld_u64(elem), im_u = scar_ld_u64(elem + 8u);
            if ((re_u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL || re_u == 0x8000000000000000ULL ||
                (im_u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL || im_u == 0x8000000000000000ULL) {
                has_special_f64 = 1;
            }
            double re, im;
            memcpy(&re, elem, 8u); memcpy(&im, elem + 8u, 8u);
            f64_buf[2u * i + 0u] = re;
            f64_buf[2u * i + 1u] = im;
            if (scar_isfinite_f64(re)) {
                double are = fabs(re);
                if (are > amax_d) amax_d = are;
                if (are > 0.0 && (!has_nz_d || are < amin_nz_d)) { amin_nz_d = are; has_nz_d = 1; }
            }
            if (scar_isfinite_f64(im)) {
                double aim = fabs(im);
                if (aim > amax_d) amax_d = aim;
                if (aim > 0.0 && (!has_nz_d || aim < amin_nz_d)) { amin_nz_d = aim; has_nz_d = 1; }
            }
        } else {
            if (src_view->dtype == SCAR_ZARR_DTYPE_F16) {
                uint16_t hb = scar_ld_u16(elem);
                if ((hb & 0x7C00u) == 0x7C00u || hb == 0x8000u) has_special_float = 1;
            } else if (src_view->dtype == SCAR_ZARR_DTYPE_F64) {
                uint64_t fu = scar_ld_u64(elem);
                if ((fu & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL || fu == 0x8000000000000000ULL) {
                    has_special_f64 = 1;
                }
            }
            double v = scar_elem_le_to_f64(elem, src_view->dtype);
            f64_buf[i] = v;
            if (scar_isfinite_f64(v)) {
                double av = fabs(v);
                if (av > amax_d) amax_d = av;
                if (av > 0.0 && (!has_nz_d || av < amin_nz_d)) { amin_nz_d = av; has_nz_d = 1; }
            }
        }
        scar_odometer_next(coords, src_view->shape, src_view->ndim);
    }

    int32_t exp2_d = 0;
    int wide_f64_span = 0;
    uint32_t zflags = SCAR_ZND_FLAG_AUTH_V64 | (src_view->big_endian ? SCAR_ZND_FLAG_BIG_ENDIAN : 0u);
    if ((is_f64_family || is_int) && amax_d > 0.0 && scar_isfinite_f64(amax_d)) {
        int e_max = 0, e_min = 0, e_tmp = 0;
        (void)frexp(amax_d, &e_max);
        if (has_nz_d) {
            (void)frexp(amin_nz_d, &e_min);
            if ((e_max - e_min) <= 240) {
                e_tmp = (e_max + e_min) / 2;
                if (e_max - e_tmp > 120) e_tmp = e_max - 120;
            } else {
                e_tmp = e_max - 120;
                if (is_f64_family) wide_f64_span = 1;
            }
        } else {
            e_tmp = e_max - 120;
        }
        if (e_tmp < -1075) e_tmp = -1075;
        if (e_tmp > 1024) e_tmp = 1024;
        exp2_d = (int32_t)e_tmp;
        zflags |= SCAR_ZND_FLAG_F64_EXP2E;
        for (size_t i = 0u; i < f_count; ++i) {
            double v = f64_buf[i];
            if (!scar_isfinite_f64(v)) {
                f32_buf[i] = (float)v;
            } else {
                double sv = ldexp(v, -exp2_d);
                f32_buf[i] = scar_clamp_f64_to_f32(sv);
            }
        }
    } else if (src_view->dtype != SCAR_ZARR_DTYPE_F32 && src_view->dtype != SCAR_ZARR_DTYPE_C64) {
        for (size_t i = 0u; i < f_count; ++i) f32_buf[i] = (float)f64_buf[i];
    }

    ScarSci2DConfig core_cfg = cfg;
    if (core_cfg.abs_tolerance > 0.0 && (zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) {
        double scaled_tol = ldexp(core_cfg.abs_tolerance, -exp2_d);
        if (!scar_isfinite_f64(scaled_tol) || scaled_tol > (double)FLT_MAX) {
            core_cfg.abs_tolerance = 0.0;
        } else {
            core_cfg.abs_tolerance = (scaled_tol > 0.0) ? scaled_tol : DBL_MIN;
        }
    }

    size_t pay_len = 0u;
    if (use_nd_tucker) {
        ScarNDConfig nd_cfg;
        scar_nd_default_config(&nd_cfg, (src_view->shape[0] < 8ULL) ? (uint32_t)src_view->shape[0] : 8u, core_cfg.codec_mode);
        nd_cfg.spatial_cfg = core_cfg;
        if (cfg_in != NULL) {
            nd_cfg.max_3d_spikes = core_cfg.max_point_spikes;
        }
        pay_len = scar_nd_encode_to_buf(f32_buf, src_view->shape, src_view->ndim, &nd_cfg,
                                        arena, dst + pay_off, dst_cap - pay_off);
        zflags |= SCAR_ZND_FLAG_ND_TUCKER;
    } else {
        uint32_t rows = (src_view->ndim >= 2u) ? (uint32_t)src_view->shape[0] : 1u;
        uint32_t cols = (uint32_t)(f_count / (size_t)rows);
        pay_len = scar_sci2d_encode_to_buf(f32_buf, rows, cols, &core_cfg, arena, dst + pay_off, dst_cap - pay_off);
    }
    size_t pay_aligned = 0u;
    if (pay_len == 0u || pay_len > (size_t)UINT32_MAX ||
        scar_checked_align_pow2_sz(pay_len, 64u, &pay_aligned) != 0) {
        encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
        goto cleanup;
    }

    if (pay_aligned > dst_cap - pay_off) {
        encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
        goto cleanup;
    }
    size_t patch_off = pay_off + pay_aligned;
    size_t patch_len = 0u;
    ScarZarrPatchEntryU64* patches = NULL;

    /* H5/BUG-06 & ADV-R3-02 fix: exact_lossless == 1 OR cfg.exact_lossless == 1 works bit-exactly for ALL 14 dtypes */
    const int do_exact = (exact_lossless != 0 || cfg.exact_lossless != 0);
    if (do_exact) {
        size_t dec_n = use_nd_tucker
                           ? scar_nd_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL)
                           : scar_sci2d_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL);
        if (dec_n != f_count) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        patches = (ScarZarrPatchEntryU64*)scar_arena_alloc64(arena, f_count * sizeof(ScarZarrPatchEntryU64));
        if (!patches) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        uint32_t np = 0u;
        if (is_int) {
            memset(coords, 0, sizeof(coords));
            for (uint64_t i = 0ULL; i < numel; ++i) {
                scar_read_strided_elem(src_view, coords, elem);
                uint64_t orig_u = scar_elem_le_to_u64_bits(elem, src_view->dtype);
                int eff_exp2 = ((zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? exp2_d : 0;
                uint64_t pred_u = scar_core_f32_exp2_to_u64_modular_pred(f32_rec[i], eff_exp2, (uint32_t)src_view->dtype);
                uint64_t delta_u = orig_u - pred_u;
                if (delta_u != 0ULL) {
                    patches[np].elem_idx = (uint32_t)i;
                    patches[np].pad0 = 0u;
                    patches[np].payload_u64 = delta_u;
                    ++np;
                }
                scar_odometer_next(coords, src_view->shape, src_view->ndim);
            }
            if (np > 0u) {
                zflags |= SCAR_ZND_FLAG_EXACT_ELEM_U64;
                patch_len = (size_t)np * sizeof(ScarZarrPatchEntryU64);
            }
        } else {
            /* Bitwise exact patch for F16, F32, F64, C64, C128 */
            memset(coords, 0, sizeof(coords));
            for (uint64_t i = 0ULL; i < numel; ++i) {
                scar_read_strided_elem(src_view, coords, elem);
                if (src_view->dtype == SCAR_ZARR_DTYPE_F16) {
                    uint16_t ob = scar_ld_u16(elem);
                    uint16_t pb = scar_f32_to_f16_bits(f32_rec[i]);
                    if (ob != pb) {
                        patches[np].elem_idx = (uint32_t)i;
                        patches[np].pad0 = 0u;
                        patches[np].payload_u64 = (uint64_t)ob;
                        ++np;
                    }
                } else if (src_view->dtype == SCAR_ZARR_DTYPE_F32) {
                    uint32_t ob = scar_ld_u32(elem);
                    uint32_t pb = scar_ld_u32(&f32_rec[i]);
                    if (ob != pb) {
                        patches[np].elem_idx = (uint32_t)i;
                        patches[np].pad0 = 0u;
                        patches[np].payload_u64 = (uint64_t)ob;
                        ++np;
                    }
                } else if (src_view->dtype == SCAR_ZARR_DTYPE_C64) {
                    for (uint32_t part = 0u; part < 2u; ++part) {
                        uint32_t ob = scar_ld_u32(elem + (size_t)part * 4u);
                        uint32_t pb = scar_ld_u32(&f32_rec[2u * i + part]);
                        if (ob != pb) {
                            patches[np].elem_idx = (uint32_t)(2u * i + part);
                            patches[np].pad0 = 0u;
                            patches[np].payload_u64 = (uint64_t)ob;
                            ++np;
                        }
                    }
                } else { /* F64 or C128 */
                    uint32_t n_parts = (src_view->dtype == SCAR_ZARR_DTYPE_C128) ? 2u : 1u;
                    int eff_exp2 = ((zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? exp2_d : 0;
                    for (uint32_t part = 0u; part < n_parts; ++part) {
                        size_t fi = (size_t)(n_parts * i + part);
                        uint64_t ob = scar_ld_u64(elem + (size_t)part * 8u);
                        uint64_t pb = scar_core_f32_ldexp_to_f64_bits(f32_rec[fi], eff_exp2, 1);
                        if (ob != pb) {
                            patches[np].elem_idx = (uint32_t)fi;
                            patches[np].pad0 = 0u;
                            patches[np].payload_u64 = ob;
                            ++np;
                        }
                    }
                }
                scar_odometer_next(coords, src_view->shape, src_view->ndim);
            }
            if (np > 0u) {
                zflags |= SCAR_ZND_FLAG_F64_PATCH;
                patch_len = (size_t)np * sizeof(ScarZarrPatchEntryU64);
            }
        }
    } else if (is_f64_family &&
               (wide_f64_span || cfg.abs_tolerance > 0.0 || cfg.max_rel_err > 0.0f ||
                (has_special_f64 && cfg.max_point_spikes > 0u))) {
        /* CHG-01 / CH-2 / R2-MATH-02 / R3-MATH-ZARR-01: F64/C128 F64_PATCH (wide/bounded + Top-K specials) with DBL_TRUE_MIN floor */
        const int f64_bounded_or_wide = (wide_f64_span || cfg.abs_tolerance > 0.0 || cfg.max_rel_err > 0.0f);
        const double kDblTrueMin = 4.9406564584124654e-324; /* 2^-1074 (IEEE-754 binary64 DBL_TRUE_MIN) */
        size_t dec_n = use_nd_tucker
                           ? scar_nd_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL)
                           : scar_sci2d_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL);
        if (dec_n != f_count) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        patches = (ScarZarrPatchEntryU64*)scar_arena_alloc64(arena, f_count * sizeof(ScarZarrPatchEntryU64));
        if (!patches) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        uint32_t np = 0u;
        uint32_t n_parts = (src_view->dtype == SCAR_ZARR_DTYPE_C128) ? 2u : 1u;
        memset(coords, 0, sizeof(coords));
        for (uint64_t i = 0ULL; i < numel; ++i) {
            scar_read_strided_elem(src_view, coords, elem);
            for (uint32_t part = 0u; part < n_parts; ++part) {
                size_t fi = (size_t)(n_parts * i + part);
                uint64_t orig_u64 = scar_ld_u64(elem + (size_t)part * 8u);
                double pred_d = ((zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u)
                                    ? scar_ldexp_f32_to_f64_finite_safe(f32_rec[fi], exp2_d)
                                    : (double)f32_rec[fi];
                uint64_t pred_u64 = scar_ld_u64(&pred_d);
                int orig_is_finite = ((orig_u64 & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
                int need_patch = 0;
                if (!orig_is_finite) {
                    /* Bit-exact NaN/sNaN 52-bit payload and +/-Inf preservation (bounded, wide & Top-K) */
                    if (orig_u64 != pred_u64) need_patch = 1;
                } else {
                    double orig_d = f64_buf[fi];
                    if (orig_d == 0.0) {
                        int orig_neg = ((orig_u64 >> 63) != 0ULL);
                        int pred_neg = ((pred_u64 >> 63) != 0ULL);
                        if (!scar_isfinite_f64(pred_d)) {
                            need_patch = 1;
                        } else if (orig_neg) {
                            if (pred_u64 != 0x8000000000000000ULL) need_patch = 1;
                        } else if (f64_bounded_or_wide) {
                            if (pred_d == 0.0) {
                                if (pred_neg) need_patch = 1;
                            } else {
                                if (cfg.abs_tolerance > 0.0 && fabs(pred_d) > cfg.abs_tolerance) need_patch = 1;
                                else if (cfg.max_rel_err > 0.0f && fabs(pred_d) > (double)cfg.max_rel_err * kDblTrueMin) need_patch = 1;
                            }
                        }
                    } else if (f64_bounded_or_wide) {
                        if (fabsf(f32_buf[fi]) < 1e-30f || f32_rec[fi] == 0.0f || !scar_isfinite_f64(pred_d)) {
                            need_patch = 1;
                        } else if (wide_f64_span && fabsf(f32_buf[fi]) < 1.0f && fabs(orig_d - pred_d) > 0.25 * fabs(orig_d)) {
                            need_patch = 1;
                        } else if (cfg.abs_tolerance > 0.0 && fabs(orig_d - pred_d) > cfg.abs_tolerance) {
                            need_patch = 1;
                        } else if (cfg.max_rel_err > 0.0f &&
                                   fabs(orig_d - pred_d) > (double)cfg.max_rel_err * fmax(fabs(orig_d), kDblTrueMin)) {
                            need_patch = 1;
                        }
                    } else if (!scar_isfinite_f64(pred_d)) {
                        need_patch = 1;
                    }
                }
                if (need_patch) {
                    patches[np].elem_idx = (uint32_t)fi;
                    patches[np].pad0 = 0u;
                    patches[np].payload_u64 = orig_u64;
                    ++np;
                }
            }
            scar_odometer_next(coords, src_view->shape, src_view->ndim);
        }
        if (np > 0u) {
            zflags |= SCAR_ZND_FLAG_F64_PATCH;
            patch_len = (size_t)np * sizeof(ScarZarrPatchEntryU64);
        }
    } else if (!is_int && !is_f64_family && has_special_float &&
               (cfg.abs_tolerance > 0.0 || cfg.max_rel_err > 0.0f || cfg.max_point_spikes > 0u)) {
        /* R2-MATH-02 / ADV-R3-02 / R3-MATH-ZARR-01: Preserve bit-exact F16/F32/C64 sNaN/qNaN/-NaN/+-Inf/-0.0 in bounded or Top-K mode */
        size_t dec_n = use_nd_tucker
                           ? scar_nd_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL)
                           : scar_sci2d_decode_from_buf(dst + pay_off, pay_len, arena, f32_rec, f_count, NULL, NULL);
        if (dec_n != f_count) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        patches = (ScarZarrPatchEntryU64*)scar_arena_alloc64(arena, f_count * sizeof(ScarZarrPatchEntryU64));
        if (!patches) {
            encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
            goto cleanup;
        }
        uint32_t np = 0u;
        memset(coords, 0, sizeof(coords));
        for (uint64_t i = 0ULL; i < numel; ++i) {
            scar_read_strided_elem(src_view, coords, elem);
            if (src_view->dtype == SCAR_ZARR_DTYPE_F16) {
                uint16_t ob = scar_ld_u16(elem);
                if ((ob & 0x7C00u) == 0x7C00u || ob == 0x8000u) {
                    uint16_t pb = scar_f32_to_f16_bits(f32_rec[i]);
                    if (ob != pb) {
                        patches[np].elem_idx = (uint32_t)i;
                        patches[np].pad0 = 0u;
                        patches[np].payload_u64 = (uint64_t)ob;
                        ++np;
                    }
                }
            } else if (src_view->dtype == SCAR_ZARR_DTYPE_F32) {
                uint32_t ob = scar_ld_u32(elem);
                if ((ob & 0x7F800000u) == 0x7F800000u || ob == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                    uint32_t pb = scar_ld_u32(&f32_rec[i]);
                    if (ob != pb) {
                        patches[np].elem_idx = (uint32_t)i;
                        patches[np].pad0 = 0u;
                        patches[np].payload_u64 = (uint64_t)ob;
                        ++np;
                    }
                }
            } else if (src_view->dtype == SCAR_ZARR_DTYPE_C64) {
                for (uint32_t part = 0u; part < 2u; ++part) {
                    uint32_t ob = scar_ld_u32(elem + (size_t)part * 4u);
                    if ((ob & 0x7F800000u) == 0x7F800000u || ob == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                        uint32_t pb = scar_ld_u32(&f32_rec[2u * i + part]);
                        if (ob != pb) {
                            patches[np].elem_idx = (uint32_t)(2u * i + part);
                            patches[np].pad0 = 0u;
                            patches[np].payload_u64 = (uint64_t)ob;
                            ++np;
                        }
                    }
                }
            }
            scar_odometer_next(coords, src_view->shape, src_view->ndim);
        }
        if (np > 0u) {
            zflags |= SCAR_ZND_FLAG_F64_PATCH;
            patch_len = (size_t)np * sizeof(ScarZarrPatchEntryU64);
        }
    }

    size_t patch_aligned = 0u;
    if (patch_len > (size_t)UINT32_MAX ||
        scar_checked_align_pow2_sz(patch_len, 64u, &patch_aligned) != 0) {
        encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
        goto cleanup;
    }
    size_t raw_chunk_total = pay_off + SCAR_ALIGN64(raw_bytes);

    /* C3/BUG-04 fix: Check anti-bloat AND dst_cap BEFORE copying patches or zeroing gaps! */
    size_t total = 0u;
    if (scar_checked_add_sz(patch_off, patch_aligned, &total) != 0) {
        encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
        goto cleanup;
    }
    if (total >= raw_chunk_total) {
        encoded_len = scar_zarr3_write_raw_chunk(src_view, numel, dst, dst_cap);
        goto cleanup;
    }
    if (total > dst_cap) {
        encoded_len = 0u;
        goto cleanup;
    }

    /* Zero ALL alignment gaps before writing shape/patches/header (BUG-04) */
    memset(dst, 0, shape_off);
    memcpy(dst + shape_off, src_view->shape, shape_bytes);
    if (pay_off > shape_off + shape_bytes) {
        memset(dst + shape_off + shape_bytes, 0, pay_off - (shape_off + shape_bytes));
    }
    if (patch_off > pay_off + pay_len) {
        memset(dst + pay_off + pay_len, 0, patch_off - (pay_off + pay_len));
    }
    if (patch_len > 0u) {
        memcpy(dst + patch_off, patches, patch_len);
        if (total > patch_off + patch_len) {
            memset(dst + patch_off + patch_len, 0, total - (patch_off + patch_len));
        }
    }

    ScarZarr3NdHeaderV2 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SZR6", 4u);
    hdr.version = 2u;
    hdr.dtype_u16 = (uint16_t)src_view->dtype;
    hdr.zflags = zflags;
    hdr.ndim = src_view->ndim;
    hdr.f64_exp2_val = exp2_d;
    hdr.payload_len = (uint32_t)pay_len;
    hdr.patch_len = (uint32_t)patch_len;
    hdr.numel = numel;
    hdr.raw_bytes = raw_bytes;
    hdr.shape_crc32 = scar_crc32_compute(dst + shape_off, shape_bytes, 0u);
    hdr.payload_crc32 = scar_crc32_compute(dst + pay_off, pay_len, 0u);
    hdr.patch_crc32 = (patch_len > 0u) ? scar_crc32_compute(dst + patch_off, patch_len, 0u) : 0u;
    memcpy(dst, &hdr, 60u);
    hdr.hdr_crc32 = scar_crc32_compute(dst, 60u, 0u);
    memcpy(dst, &hdr, 64u);
    encoded_len = total;

cleanup:
    if (owns_local) scar_arena_destroy(&local_arena);
    else if (arena != NULL) scar_arena_reset(arena, saved_mark);
    return encoded_len;
}

/* Single-Source Law-1 SZR6 v2 byte-buffer verifier (R1-2 / CH-6a / CH-6b) */
int scar_zarr3_nd_verify_v2_bytes(
    const uint8_t* src,
    size_t src_len,
    ScarZarr3NdHeaderV2* out_hdr
) {
    if (out_hdr != NULL) memset(out_hdr, 0, sizeof(*out_hdr));
    if (src == NULL || src_len < 64u) return -1;

    ScarZarr3NdHeaderV2 hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (memcmp(hdr.magic, "SZR6", 4u) != 0 || hdr.version != 2u || hdr.reserved0 != 0u) return -1;
    if ((hdr.zflags & SCAR_ZND_FLAG_AUTH_V64) == 0u || (hdr.zflags & ~SCAR_ZND_FLAG_KNOWN_MASK) != 0u) return -1;
    if (scar_crc32_compute(src, 60u, 0u) != hdr.hdr_crc32) return -1;
    if (hdr.ndim == 0u || hdr.ndim > SCAR_ND_MAX_DIMS || hdr.dtype_u16 > (uint16_t)SCAR_ZARR_DTYPE_C128) return -1;

    ScarZarrDtype dt = (ScarZarrDtype)hdr.dtype_u16;
    size_t esz = scar_zarr_dtype_elem_bytes(dt);
    if (esz == 0u) return -1;

    size_t shape_off = 64u;
    size_t shape_bytes = (size_t)hdr.ndim * sizeof(uint64_t);
    size_t pay_off = shape_off + SCAR_ALIGN64(shape_bytes);
    if (pay_off > src_len) return -1;
    if (scar_crc32_compute(src + shape_off, shape_bytes, 0u) != hdr.shape_crc32) return -1;

    int is_int        = scar_dtype_is_int(dt);
    int is_complex    = scar_dtype_is_complex(dt);
    int is_f64_family = (dt == SCAR_ZARR_DTYPE_F64 || dt == SCAR_ZARR_DTYPE_C128);

    uint64_t max_n = is_complex ? (0x7FFFFFFFULL / 2ULL) : 0x7FFFFFFFULL;
    uint64_t max_by_bytes = (uint64_t)UINT32_MAX / (uint64_t)esz;
    if (max_n > max_by_bytes) max_n = max_by_bytes;
    uint64_t max_by_sz = (uint64_t)(SIZE_MAX - pay_off - 64u) / (uint64_t)esz;
    if (max_n > max_by_sz) max_n = max_by_sz;

    uint64_t stored_shape[SCAR_ND_MAX_DIMS];
    memset(stored_shape, 0, sizeof(stored_shape));
    memcpy(stored_shape, src + shape_off, shape_bytes);
    uint64_t numel_prod = 1ULL;
    for (uint32_t d = 0u; d < hdr.ndim; ++d) {
        if (stored_shape[d] == 0ULL || numel_prod > max_n / stored_shape[d]) return -1;
        numel_prod *= stored_shape[d];
    }
    if (numel_prod == 0ULL || numel_prod != hdr.numel) return -1;
    if (numel_prod * (uint64_t)esz != hdr.raw_bytes) return -1;

    if (!scar_range_in_bounds_u64((uint64_t)pay_off, (uint64_t)hdr.payload_len, (uint64_t)src_len)) return -1;
    if (scar_crc32_compute(src + pay_off, (size_t)hdr.payload_len, 0u) != hdr.payload_crc32) return -1;

    int is_raw        = ((hdr.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u);
    int has_exp       = ((hdr.zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u);
    int has_u64_patch = ((hdr.zflags & SCAR_ZND_FLAG_EXACT_ELEM_U64) != 0u);
    int has_f64_patch = ((hdr.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u);
    int has_nd_tucker = ((hdr.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u);

    if (is_raw) {
        if (has_exp || has_u64_patch || has_f64_patch || has_nd_tucker ||
            hdr.patch_len != 0u || hdr.patch_crc32 != 0u || hdr.f64_exp2_val != 0 ||
            (uint64_t)hdr.payload_len != hdr.raw_bytes) {
            return -1;
        }
        size_t raw_aligned = 0u;
        if (scar_checked_align_pow2_sz((size_t)hdr.payload_len, 64u, &raw_aligned) != 0) return -1;
        if (!scar_range_in_bounds_u64((uint64_t)pay_off, (uint64_t)raw_aligned, (uint64_t)src_len) ||
            pay_off + raw_aligned != src_len) return -1;
        if (out_hdr != NULL) *out_hdr = hdr;
        return 0;
    }

    if (has_exp) {
        if (!(is_int || is_f64_family)) return -1;
        if (hdr.f64_exp2_val < -1075 || hdr.f64_exp2_val > 1024) return -1;
    } else {
        if (hdr.f64_exp2_val != 0) return -1;
    }
    if (has_u64_patch && has_f64_patch) return -1;
    if (has_u64_patch && !is_int) return -1;
    if (has_f64_patch && is_int) return -1;
    if ((has_u64_patch || has_f64_patch) != (hdr.patch_len > 0u)) return -1;
    if (hdr.patch_len == 0u && hdr.patch_crc32 != 0u) return -1;
    if (has_nd_tucker && (hdr.ndim < 3u || is_complex)) return -1;

    size_t pay_aligned = 0u;
    if (scar_checked_align_pow2_sz((size_t)hdr.payload_len, 64u, &pay_aligned) != 0) return -1;
    if (!scar_range_in_bounds_u64((uint64_t)pay_off, (uint64_t)pay_aligned, (uint64_t)src_len)) return -1;
    size_t patch_off = pay_off + pay_aligned;
    if (!scar_range_in_bounds_u64((uint64_t)patch_off, (uint64_t)hdr.patch_len, (uint64_t)src_len)) return -1;
    size_t patch_aligned = 0u;
    if (scar_checked_align_pow2_sz((size_t)hdr.patch_len, 64u, &patch_aligned) != 0) return -1;
    if (!scar_range_in_bounds_u64((uint64_t)patch_off, (uint64_t)patch_aligned, (uint64_t)src_len) ||
        patch_off + patch_aligned != src_len) return -1;

    uint64_t f_count64 = is_complex ? (hdr.numel * 2ULL) : hdr.numel;
    if (f_count64 > 0x7FFFFFFFULL || f_count64 > (uint64_t)((SIZE_MAX - 65536u - 63u) / sizeof(float))) {
        return -1;
    }

    if (hdr.patch_len > 0u) {
        if ((hdr.patch_len % sizeof(ScarZarrPatchEntryU64)) != 0u) return -1;
        if (scar_crc32_compute(src + patch_off, (size_t)hdr.patch_len, 0u) != hdr.patch_crc32) return -1;
        const uint8_t* patches_bytes = src + patch_off;
        uint32_t np = (uint32_t)(hdr.patch_len / sizeof(ScarZarrPatchEntryU64));
        uint64_t idx_limit = has_u64_patch ? hdr.numel : f_count64;
        uint32_t prev_ei = 0u;
        for (uint32_t p = 0u; p < np; ++p) {
            ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, p);
            if (pe.pad0 != 0u || (uint64_t)pe.elem_idx >= idx_limit) return -1;
            if (p > 0u && pe.elem_idx <= prev_ei) return -1;
            if (has_f64_patch) {
                if (dt == SCAR_ZARR_DTYPE_F16 && pe.payload_u64 > 0xFFFFULL) return -1;
                if ((dt == SCAR_ZARR_DTYPE_F32 || dt == SCAR_ZARR_DTYPE_C64) && pe.payload_u64 > 0xFFFFFFFFULL) {
                    return -1;
                }
            }
            prev_ei = pe.elem_idx;
        }
    }

    /* Inner payload structure & exact shape match */
    if (has_nd_tucker) {
        ScarNDMmapView nv;
        if (scar_nd_bind_view(src + pay_off, (size_t)hdr.payload_len, 1, &nv) != 0) return -1;
        if (nv.hdr.ndim != hdr.ndim) return -1;
        for (uint32_t d = 0u; d < hdr.ndim; ++d) {
            if (nv.shape[d] != stored_shape[d]) return -1;
        }
    } else {
        ScarBlockViewV6 bv;
        if (scar_block_view_v6_bind(src + pay_off, (size_t)hdr.payload_len, 1, &bv) != 0) return -1;
        uint64_t exp_rows = (hdr.ndim >= 2u) ? stored_shape[0] : 1ULL;
        if (exp_rows == 0ULL || (f_count64 % exp_rows) != 0ULL) return -1;
        uint64_t exp_cols = f_count64 / exp_rows;
        if ((uint64_t)bv.rows != exp_rows || (uint64_t)bv.cols != exp_cols ||
            (uint64_t)bv.rows * (uint64_t)bv.cols != f_count64) {
            return -1;
        }
    }

    if (out_hdr != NULL) *out_hdr = hdr;
    return 0;
}

int scar_zarr3_nd_decode_strided(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    ScarStrideView* dst_view
) {
    /* C7 fix: check dst_view->data != NULL and validate dst_view strides */
    uint64_t dst_numel = 0ULL;
    if (src == NULL || src_len < 32u || scar_stride_view_validate(dst_view, 1, &dst_numel) != 0) return -1;

    /* TRAP-02: Cross-delegate legacy SZR6 v1 ("SZR6" + "<f4") blobs cleanly via canonical scar_szr6_inspect_version */
    if (scar_szr6_inspect_version(src, src_len) == 1) {
        if (dst_view->dtype != SCAR_ZARR_DTYPE_F32 || dst_view->big_endian != 0) return -1;
        uint32_t v1_ndim = scar_ld_u32(src + 12u);
        if (v1_ndim == 0u || v1_ndim > 8u || v1_ndim != dst_view->ndim) return -1;
        size_t v1_meta_len = 16u + (size_t)v1_ndim * sizeof(uint64_t) + sizeof(uint32_t);
        if (v1_meta_len + sizeof(uint32_t) >= src_len) return -1;
        for (uint32_t d = 0u; d < v1_ndim; ++d) {
            uint64_t dim_d = scar_ld_u64(src + 16u + (size_t)d * sizeof(uint64_t));
            if (dim_d != dst_view->shape[d]) return -1;
        }
        int is_contig = 1;
        int64_t expected_stride = (int64_t)sizeof(float);
        for (int d = (int)dst_view->ndim - 1; d >= 0; --d) {
            if (dst_view->shape[d] > 1ULL && dst_view->byte_strides[d] != expected_stride) {
                is_contig = 0;
                break;
            }
            expected_stride *= (int64_t)dst_view->shape[d];
        }
        if (is_contig && (((uintptr_t)dst_view->data & 3u) == 0u)) {
            size_t dec = scar_zarr3_decode_f32_v1_internal(src, src_len, (float*)dst_view->data, (size_t)dst_numel);
            return (dec == (size_t)dst_numel) ? 0 : -1;
        }
#if SIZE_MAX < UINT64_MAX
        if (dst_numel > (uint64_t)SIZE_MAX) return -1;
#endif
        size_t need_v1_raw = 0u, need_v1 = 0u;
        if (scar_checked_mul_sz((size_t)dst_numel, sizeof(float), &need_v1_raw) != 0 ||
            scar_checked_align_pow2_sz(need_v1_raw, 64u, &need_v1) != 0) {
            return -1;
        }
        ScarScratchArena local_v1;
        ScarScratchArena* a_v1 = arena_opt;
        size_t mark_v1 = 0u;
        int owns_v1 = 0;
        if (!scar_arena_has_room(a_v1, need_v1)) {
            if (scar_arena_init_heap(&local_v1, need_v1) != 0) return -1;
            a_v1 = &local_v1;
            owns_v1 = 1;
        } else {
            mark_v1 = scar_arena_mark(a_v1);
        }
        float* tmp_f32 = (float*)scar_arena_alloc64(a_v1, (size_t)dst_numel * sizeof(float));
        int rc_v1 = -1;
        if (tmp_f32 != NULL) {
            size_t dec = scar_zarr3_decode_f32_v1_internal(src, src_len, tmp_f32, (size_t)dst_numel);
            if (dec == (size_t)dst_numel) {
                uint64_t v1_coords[SCAR_ND_MAX_DIMS];
                memset(v1_coords, 0, sizeof(v1_coords));
                for (uint64_t i = 0ULL; i < dst_numel; ++i) {
                    uint8_t elem4[16];
                    memset(elem4, 0, sizeof(elem4));
                    memcpy(elem4, &tmp_f32[i], sizeof(float));
                    scar_write_strided_elem(dst_view, v1_coords, elem4);
                    scar_odometer_next(v1_coords, dst_view->shape, dst_view->ndim);
                }
                rc_v1 = 0;
            }
        }
        if (owns_v1) scar_arena_destroy(&local_v1);
        else scar_arena_reset(a_v1, mark_v1);
        return rc_v1;
    }

    /* Single-Source Law-1 SZR6 v2 validation (R1-2 / CH-6a / CH-6b) */
    ScarZarr3NdHeaderV2 hdr;
    if (scar_zarr3_nd_verify_v2_bytes(src, src_len, &hdr) != 0) return -1;
    if (hdr.ndim != dst_view->ndim || (ScarZarrDtype)hdr.dtype_u16 != dst_view->dtype) return -1;
    if (dst_numel != hdr.numel) return -1;

    size_t esz = scar_zarr_dtype_elem_bytes(dst_view->dtype);
    size_t shape_off = 64u;
    size_t shape_bytes = (size_t)hdr.ndim * sizeof(uint64_t);
    size_t pay_off = shape_off + SCAR_ALIGN64(shape_bytes);

    uint64_t stored_shape[SCAR_ND_MAX_DIMS];
    memcpy(stored_shape, src + shape_off, shape_bytes);
    for (uint32_t d = 0u; d < hdr.ndim; ++d) {
        if (stored_shape[d] != dst_view->shape[d]) return -1;
    }

    uint64_t coords[SCAR_ND_MAX_DIMS];
    memset(coords, 0, sizeof(coords));

    int is_raw        = ((hdr.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u);
    int has_exp       = ((hdr.zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u);
    int has_u64_patch = ((hdr.zflags & SCAR_ZND_FLAG_EXACT_ELEM_U64) != 0u);
    int has_f64_patch = ((hdr.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u);

    if (is_raw) {
        const uint8_t* p = src + pay_off;
        for (uint64_t i = 0ULL; i < dst_numel; ++i) {
            uint8_t elem[16];
            memset(elem, 0, sizeof(elem));
            memcpy(elem, p, esz);
            scar_write_strided_elem(dst_view, coords, elem);
            p += esz;
            scar_odometer_next(coords, dst_view->shape, dst_view->ndim);
        }
        return 0;
    }

    size_t pay_aligned = SCAR_ALIGN64((size_t)hdr.payload_len);
    size_t patch_off = pay_off + pay_aligned;
    int is_complex = scar_dtype_is_complex(dst_view->dtype);
    size_t f_count = is_complex ? ((size_t)dst_numel * 2u) : (size_t)dst_numel;
    uint32_t np = (hdr.patch_len > 0u) ? (uint32_t)(hdr.patch_len / sizeof(ScarZarrPatchEntryU64)) : 0u;
    const uint8_t* patches_bytes = (np > 0u) ? (src + patch_off) : NULL;

    size_t need = SCAR_ALIGN64(f_count * sizeof(float)) + 65536u;
    ScarScratchArena local_arena;
    ScarScratchArena* arena = arena_opt;
    size_t saved_mark = 0u;
    int owns_local = 0;
    if (!scar_arena_has_room(arena, need)) {
        if (scar_arena_init_heap(&local_arena, need) != 0) return -1;
        arena = &local_arena;
        owns_local = 1;
    } else {
        saved_mark = scar_arena_mark(arena);
    }

    int rc = -1;
    float* f32_rec = (float*)scar_arena_alloc64(arena, f_count * sizeof(float));
    if (!f32_rec) goto cleanup;

    size_t dec_n = ((hdr.zflags & SCAR_ZND_FLAG_ND_TUCKER) != 0u)
                       ? scar_nd_decode_from_buf(src + pay_off, hdr.payload_len, arena, f32_rec, f_count, NULL, NULL)
                       : scar_sci2d_decode_from_buf(src + pay_off, hdr.payload_len, arena, f32_rec, f_count, NULL, NULL);
    if (dec_n != f_count) goto cleanup;

    uint32_t pcur = 0u;
    memset(coords, 0, sizeof(coords));
    for (uint64_t i = 0ULL; i < dst_numel; ++i) {
        uint8_t elem[16];
        memset(elem, 0, sizeof(elem));
        if (scar_dtype_is_int(dst_view->dtype)) {
            int eff_exp2 = has_exp ? hdr.f64_exp2_val : 0;
            uint64_t u = scar_core_f32_exp2_to_u64_modular_pred(f32_rec[i], eff_exp2, (uint32_t)dst_view->dtype);
            if (has_u64_patch && pcur < np) {
                ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                if (pe.elem_idx == (uint32_t)i) { u += pe.payload_u64; ++pcur; }
            }
            scar_u64_bits_to_elem_le(u, dst_view->dtype, elem);
        } else if (dst_view->dtype == SCAR_ZARR_DTYPE_F16) {
            uint16_t h = scar_f32_to_f16_bits(f32_rec[i]);
            if (has_f64_patch && pcur < np) {
                ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                if (pe.elem_idx == (uint32_t)i) { h = (uint16_t)pe.payload_u64; ++pcur; }
            }
            scar_st_u16(elem, h);
        } else if (dst_view->dtype == SCAR_ZARR_DTYPE_F32) {
            uint32_t fb = scar_ld_u32(&f32_rec[i]);
            if (has_f64_patch && pcur < np) {
                ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                if (pe.elem_idx == (uint32_t)i) { fb = (uint32_t)pe.payload_u64; ++pcur; }
            }
            scar_st_u32(elem, fb);
        } else if (dst_view->dtype == SCAR_ZARR_DTYPE_F64) {
            uint64_t db = scar_core_f32_ldexp_to_f64_bits(f32_rec[i], has_exp ? hdr.f64_exp2_val : 0, 1);
            if (has_f64_patch && pcur < np) {
                ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                if (pe.elem_idx == (uint32_t)i) { db = pe.payload_u64; ++pcur; }
            }
            scar_st_u64(elem, db);
        } else if (dst_view->dtype == SCAR_ZARR_DTYPE_C64) {
            for (uint32_t part = 0u; part < 2u; ++part) {
                uint32_t fb = scar_ld_u32(&f32_rec[2u * i + part]);
                if (has_f64_patch && pcur < np) {
                    ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                    if (pe.elem_idx == (uint32_t)(2u * i + part)) { fb = (uint32_t)pe.payload_u64; ++pcur; }
                }
                scar_st_u32(elem + (size_t)part * 4u, fb);
            }
        } else if (dst_view->dtype == SCAR_ZARR_DTYPE_C128) {
            for (uint32_t part = 0u; part < 2u; ++part) {
                uint64_t db = scar_core_f32_ldexp_to_f64_bits(f32_rec[2u * i + part], has_exp ? hdr.f64_exp2_val : 0, 1);
                if (has_f64_patch && pcur < np) {
                    ScarZarrPatchEntryU64 pe = zarr_ld_patch(patches_bytes, pcur);
                    if (pe.elem_idx == (uint32_t)(2u * i + part)) { db = pe.payload_u64; ++pcur; }
                }
                scar_st_u64(elem + (size_t)part * 8u, db);
            }
        }
        scar_write_strided_elem(dst_view, coords, elem);
        scar_odometer_next(coords, dst_view->shape, dst_view->ndim);
    }
    rc = (pcur == np) ? 0 : -1;

cleanup:
    if (owns_local) scar_arena_destroy(&local_arena);
    else if (arena != NULL) scar_arena_reset(arena, saved_mark);
    return rc;
}

/* TRAP-02: Contiguous F32 decoder hook for SZR6 v2 blobs called by scar_zarr3_decode_f32 */
size_t scar_zarr3_nd_decode_f32_contiguous_internal(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap
) {
    /* R1-2 / CH-6a: Run full Law-1 verification BEFORE returning numel on dst == NULL! */
    ScarZarr3NdHeaderV2 hdr;
    if (scar_zarr3_nd_verify_v2_bytes(src, src_len, &hdr) != 0) return 0u;
    if ((hdr.zflags & SCAR_ZND_FLAG_BIG_ENDIAN) != 0u) return 0u;
    if ((ScarZarrDtype)hdr.dtype_u16 != SCAR_ZARR_DTYPE_F32) return 0u;

    size_t numel = (size_t)hdr.numel;
    if (dst == NULL) return numel;
    if (dst_numel_cap < numel) return 0u;

    uint64_t shape[SCAR_ND_MAX_DIMS];
    memset(shape, 0, sizeof(shape));
    memcpy(shape, src + 64u, (size_t)hdr.ndim * sizeof(uint64_t));

    ScarStrideView sv;
    if (scar_stride_view_init_contiguous(&sv, dst, shape, hdr.ndim, SCAR_ZARR_DTYPE_F32, 0) != 0) {
        return 0u;
    }
    if (scar_zarr3_nd_decode_strided(src, src_len, arena_opt, &sv) != 0) {
        return 0u;
    }
    return numel;
}

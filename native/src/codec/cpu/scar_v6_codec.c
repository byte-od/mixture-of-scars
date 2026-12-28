/*
 * native/src/c99/scar_v6_codec.c
 *
 * Sovereign .scar v6 1D & 2D (SC2DSCAR v1/v3 + universal v2 dispatch) Block Codec
 * Container Serializer & Deserializer (libscar_codec, Paper 1/1b).
 *
 * Extracted from scar_container.c in Phase 1 so libscar_core has zero dependency
 * on libscar_codec (SC2DSCAR v2 dispatch stays strictly intra-libscar_codec).
 */

#include "scar_math_2e.h"
#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 3. .scar v6 Block Codec Container ("SCARv6\0\0") Serialize & Deserialize
 *    Supports 1D (bit-identical legacy) and 2D Unified Scar ("SC2DSCAR")
 *    Canonical E8 & D4/F4 LUTs and Block-64 Quantizer live in scar_codec_simd.c
 * ============================================================================ */

typedef struct {
    uint32_t idx;
    uint32_t exact_bits;
} ScarSpikeExactV6;

size_t scar_v6_max_encoded_bytes(size_t numel) {
    if (numel == 0u || numel > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t n_blocks = (numel + 63u) >> 6;
    if (n_blocks == 0u) n_blocks = 1u;
    uint64_t fixed_part64 = 64ULL
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * 16ULL)
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * (uint64_t)sizeof(float))
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * 3ULL * (uint64_t)sizeof(uint64_t))
        + 128ULL;
    if (fixed_part64 > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    size_t spikes_raw = 0u, spikes_aligned = 0u, total_b = 0u;
    if (scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_raw) != 0 ||
        scar_checked_align_pow2_sz(spikes_raw, 64u, &spikes_aligned) != 0 ||
        scar_checked_add_sz((size_t)fixed_part64, spikes_aligned, &total_b) != 0) {
        return 0u;
    }
    return total_b;
}

static size_t scar_v6_emit_raw_bypass_common(
    const float* src,
    size_t numel,
    int is_2d,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    if (numel == 0u || numel > 0x7FFFFFFFULL) {
        return 0u;
    }
    const uint64_t payload_off64 = is_2d ? 128ULL : 64ULL;
    const uint64_t raw_bytes64   = (uint64_t)numel * (uint64_t)sizeof(float);
    const uint64_t raw_aligned64 = SCAR_ALIGN64_U64(raw_bytes64);
    const uint64_t raw_total64   = payload_off64 + raw_aligned64;
    if (raw_total64 > (uint64_t)UINT32_MAX || raw_total64 > (uint64_t)dst_cap) {
        return 0u;
    }
    const size_t payload_off = (size_t)payload_off64;
    const size_t raw_bytes   = (size_t)raw_bytes64;
    const size_t raw_aligned = (size_t)raw_aligned64;
    const size_t raw_total   = (size_t)raw_total64;

    memcpy(dst + payload_off, src, raw_bytes);
    if (raw_aligned > raw_bytes) {
        memset(dst + payload_off + raw_bytes, 0, raw_aligned - raw_bytes);
    }

    if (is_2d) {
        ScarV6Scar2DHeader h2d;
        memset(&h2d, 0, sizeof(h2d));
        memcpy(h2d.magic2d, "SC2DSCAR", 8u);
        h2d.version2d = 3u;
        h2d.rows      = rows;
        h2d.cols      = cols;
        memcpy(dst + 64u, &h2d, sizeof(h2d));
    }

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version         = 6u;
    hdr.codec_mode      = (uint32_t)use_e8;
    hdr.num_blocks      = (uint32_t)((numel + 63u) >> 6);
    hdr.orig_numel      = (uint32_t)numel;
    hdr.num_spikes      = 0u;
    hdr.flags           = SCAR_V6_FLAG_RAW_BYPASS | (is_2d ? SCAR_V6_FLAG_2D_SCAR : 0u);
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset    = (uint32_t)payload_off;
    hdr.max_rel_err     = max_rel_err;
    hdr.scales_offset   = 0u;
    hdr.masks_offset    = 0u;
    hdr.spikes_offset   = 0u;
    scar_seal_header64_crc32(dst, raw_total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return raw_total;
}

static size_t scar_v6_emit_raw_bypass_1d(
    const float* src,
    size_t numel,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_emit_raw_bypass_common(src, numel, 0, 0u, 0u, use_e8, max_rel_err, dst, dst_cap);
}

static size_t scar_v6_emit_raw_bypass_2d_v3(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    return scar_v6_emit_raw_bypass_common(src, (size_t)numel64, 1, rows, cols, use_e8, max_rel_err, dst, dst_cap);
}

/* Parallel Block-64 workers for .scar v6 1D & SC2DSCAR v3 encode/decode (0 extra arena bytes, 0-ULP 1T == MT) */
typedef struct {
    const float*     src;
    uint8_t*         dst;
    uint8_t*         codes_ptr;
    ScarSpikeExactV6* spikes_tmp;
    size_t           numel;
    size_t           num_blocks;
    size_t           code_bytes_per_blk;
    size_t           scales_off;
    size_t           masks_off;
    int              use_e8;
    int              is_all_zero;
    int              any_nan;
    int              any_neg_zero;
    float            s1;
    float            s2;
    float            inv_s1;
    float            inv_s2;
    float            amax;
    float            max_rel_err;
} ScarV6Enc1DCtx;

static void scar_v6_enc1d_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6Enc1DCtx* ctx = (ScarV6Enc1DCtx*)user_ctx;
    size_t base_idx = blk << 6;
    size_t valid_len = ctx->numel - base_idx;
    if (valid_len > 64u) valid_len = 64u;

    float x_scaled[64];
    uint64_t zm = 0ULL;
    uint64_t nm = 0ULL;
    uint64_t nzm = 0ULL;
    double sum_sq = 0.0;

    for (size_t i = 0u; i < 64u; ++i) {
        if (i < valid_len) {
            uint32_t bits = scar_ld_u32(&ctx->src[base_idx + i]);
            uint32_t mag = bits & 0x7FFFFFFFu;
            if (mag > 0x7F800000u) {
                nm |= (1ULL << i);
                x_scaled[i] = 0.0f;
            } else if (mag == 0x7F800000u) {
                x_scaled[i] = 0.0f;
            } else if (mag == 0u) {
                zm |= (1ULL << i);
                if (bits == SCAR_IEEE_F32_NEG_ZERO_BITS) nzm |= (1ULL << i);
                x_scaled[i] = 0.0f;
            } else {
                float raw = ctx->src[base_idx + i];
                float xs = ctx->is_all_zero ? 0.0f : ((raw * ctx->s1) * ctx->s2);
                x_scaled[i] = xs;
                sum_sq += (double)xs * (double)xs;
            }
        } else {
            zm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        }
    }
    scar_st_u64(ctx->dst + ctx->masks_off + blk * sizeof(uint64_t), zm);
    if (ctx->any_nan) {
        scar_st_u64(ctx->dst + ctx->masks_off + (ctx->num_blocks + blk) * sizeof(uint64_t), nm);
    }
    if (ctx->any_neg_zero) {
        size_t nzm_plane = ctx->any_nan ? 2u : 1u;
        scar_st_u64(ctx->dst + ctx->masks_off + (nzm_plane * ctx->num_blocks + blk) * sizeof(uint64_t), nzm);
    }

    float rec_scaled[64];
    float blk_scale = 0.0f;
    if (sum_sq <= 0.0 || ctx->is_all_zero) {
        blk_scale = 0.0f;
        memset(rec_scaled, 0, sizeof(rec_scaled));
    } else {
        scar_quantize_block64_f32(
            x_scaled, ctx->use_e8, 0,
            ctx->codes_ptr + blk * ctx->code_bytes_per_blk,
            &blk_scale, rec_scaled
        );
    }
    scar_st_f32(ctx->dst + ctx->scales_off + blk * sizeof(float), blk_scale);

    for (size_t i = 0u; i < valid_len; ++i) {
        size_t flat_idx = base_idx + i;
        ctx->spikes_tmp[flat_idx].idx = UINT32_MAX;
        ctx->spikes_tmp[flat_idx].exact_bits = 0u;
        uint32_t orig_bits = scar_ld_u32(&ctx->src[flat_idx]);
        if ((nm >> i) & 1ULL) {
            if (ctx->max_rel_err < 1.0f && orig_bits != SCAR_IEEE_F32_QNAN_BITS) {
                ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
                ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
            }
            continue;
        }
        float orig = ctx->src[flat_idx];
        uint32_t mag = orig_bits & 0x7FFFFFFFu;

        float rec_val;
        if ((zm >> i) & 1ULL) {
            rec_val = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
        } else if (ctx->is_all_zero) {
            rec_val = 0.0f;
        } else {
            double rd = ((double)rec_scaled[i] * (double)ctx->inv_s1) * (double)ctx->inv_s2;
            rec_val = scar_clamp_f64_to_f32(rd);
        }

        int need_spike = 0;
        if (mag == 0x7F800000u) {
            need_spike = 1;
        } else if (ctx->max_rel_err <= 0.0f) {
            if (scar_f32_to_bits(rec_val) != orig_bits) need_spike = 1;
        } else {
            double err = fabs((double)rec_val - (double)orig);
            double ref = (ctx->amax > 0.0f) ? (double)ctx->amax : SCAR_FLT_TRUE_MIN_F64;
            if (err > (double)ctx->max_rel_err * ref) need_spike = 1;
        }
        if (need_spike) {
            ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
            ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
        }
    }
}

typedef struct {
    const float*     src;
    const float*     residual_eq;
    const uint8_t*   ta_tmp;
    const uint8_t*   tb_tmp;
    const float*     gamma_ranks;
    const float*     row_mq;
    const int16_t*   row_exp2;
    const float*     row_amax;
    const float*     col_mq;
    const int16_t*   col_exp2;
    const float*     col_amax;
    uint8_t*         codes_ptr;
    float*           scales_ptr;
    uint64_t*        zero_masks;
    uint64_t*        nan_masks;
    uint64_t*        neg_zero_masks;
    ScarSpikeExactV6* spikes_tmp;
    size_t           numel;
    size_t           code_bytes_per_blk;
    uint32_t         cols;
    uint32_t         padded_cols;
    uint32_t         blocks_per_row;
    uint32_t         eff_rank;
    int              use_e8;
    float            max_rel_err;
} ScarV6Enc2DCtx;

static inline void scar_v6_blk_geom(
    size_t blk,
    size_t numel,
    uint32_t cols,
    uint32_t padded_cols,
    uint32_t blocks_per_row,
    uint32_t* out_row,
    uint32_t* out_col0,
    size_t* out_base,
    size_t* out_valid
) {
    if (padded_cols > 0u) {
        uint32_t blk_row = (uint32_t)(blk / (size_t)blocks_per_row);
        uint32_t blk_cb  = (uint32_t)(blk - (size_t)blk_row * (size_t)blocks_per_row);
        uint32_t col0    = blk_cb << 6;
        size_t   valid   = (size_t)(cols - col0);
        if (valid > 64u) valid = 64u;
        *out_row   = blk_row;
        *out_col0  = col0;
        *out_base  = (size_t)blk_row * (size_t)cols + (size_t)col0;
        *out_valid = valid;
    } else {
        size_t base  = blk << 6;
        size_t valid = numel - base;
        if (valid > 64u) valid = 64u;
        *out_row   = 0u;
        *out_col0  = 0u;
        *out_base  = base;
        *out_valid = valid;
    }
}

static inline void scar_v6_eval_scar_blk64(
    const uint8_t* ta_ptr,
    const uint8_t* tb_ptr,
    const float* gamma_ranks_buf,
    uint32_t cols,
    uint32_t padded_cols,
    uint32_t blk_row,
    uint32_t col0,
    size_t base_idx,
    size_t valid_len,
    uint32_t scar_rank,
    int any_hi_gamma,
    float out_scar_f32[64],
    double out_scar_f64[64]
) {
    if (any_hi_gamma) {
        memset(out_scar_f64, 0, valid_len * sizeof(double));
    } else {
        memset(out_scar_f32, 0, valid_len * sizeof(float));
    }
    if (scar_rank == 0u || ta_ptr == NULL || tb_ptr == NULL) return;
    if (!any_hi_gamma) {
        if (padded_cols > 0u) {
            scar_eval_2d_ternary_scar_slice_ranks_f32(
                ta_ptr, tb_ptr, (const uint8_t*)gamma_ranks_buf,
                blk_row, col0, (uint32_t)valid_len, cols, scar_rank, out_scar_f32
            );
        } else {
            size_t pos = 0u;
            while (pos < valid_len) {
                size_t fidx = base_idx + pos;
                uint32_t row = (uint32_t)(fidx / (size_t)cols);
                uint32_t col = (uint32_t)(fidx - (size_t)row * (size_t)cols);
                uint32_t rem_row = cols - col;
                uint32_t run = (uint32_t)(valid_len - pos);
                if (run > rem_row) run = rem_row;
                scar_eval_2d_ternary_scar_slice_ranks_f32(
                    ta_ptr, tb_ptr, (const uint8_t*)gamma_ranks_buf,
                    row, col, run, cols, scar_rank, out_scar_f32 + pos
                );
                pos += run;
            }
        }
        return;
    }
    uint32_t ta_row_b = scar_ternary_row_bytes(cols);
    uint32_t tb_row_b = scar_ternary_row_bytes(scar_rank);
    for (size_t i = 0u; i < valid_len; ++i) {
        uint32_t row = (padded_cols > 0u) ? blk_row : (uint32_t)((base_idx + i) / (size_t)cols);
        uint32_t col = (padded_cols > 0u) ? (col0 + (uint32_t)i) : (uint32_t)((base_idx + i) - (size_t)row * (size_t)cols);
        const uint8_t* tb_row = tb_ptr + (size_t)row * (size_t)tb_row_b;
        double acc = 0.0;
        for (uint32_t k = 0u; k < scar_rank; ++k) {
            double bv = (double)scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0) continue;
            double av = (double)scar_unpack_ternary_elem(ta_ptr + (size_t)k * (size_t)ta_row_b, (size_t)col);
            if (av != 0.0) acc += (bv * av) * (double)gamma_ranks_buf[k];
        }
        out_scar_f64[i] = acc;
    }
}

static void scar_v6_enc2d_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6Enc2DCtx* ctx = (ScarV6Enc2DCtx*)user_ctx;
    uint32_t blk_row = 0u, col0 = 0u;
    size_t   base_idx = 0u, valid_len = 0u;
    scar_v6_blk_geom(blk, ctx->numel, ctx->cols, ctx->padded_cols, ctx->blocks_per_row,
                     &blk_row, &col0, &base_idx, &valid_len);

    float x_scaled[64];
    memset(x_scaled, 0, sizeof(x_scaled));
    uint64_t zm = 0ULL;
    uint64_t nm = 0ULL;
    uint64_t nzm = 0ULL;
    int blk_nonzero = 0;

    for (size_t i = 0u; i < valid_len; ++i) {
        uint32_t obits = scar_ld_u32(&ctx->src[base_idx + i]);
        uint32_t mag = obits & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) {
            nm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        } else if (mag == 0x7F800000u) {
            x_scaled[i] = 0.0f;
        } else if (mag == 0u) {
            zm |= (1ULL << i);
            if (obits == SCAR_IEEE_F32_NEG_ZERO_BITS) nzm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        } else {
            float rv = ctx->residual_eq[base_idx + i];
            x_scaled[i] = rv;
            if (rv != 0.0f) blk_nonzero = 1;
        }
    }
    for (size_t i = valid_len; i < 64u; ++i) zm |= (1ULL << i);
    ctx->zero_masks[blk] = zm;
    if (ctx->nan_masks != NULL) ctx->nan_masks[blk] = nm;
    if (ctx->neg_zero_masks != NULL) ctx->neg_zero_masks[blk] = nzm;

    float rec_scaled[64];
    if (!blk_nonzero) {
        ctx->scales_ptr[blk] = 0.0f;
        memset(ctx->codes_ptr + blk * ctx->code_bytes_per_blk, 0, ctx->code_bytes_per_blk);
        memset(rec_scaled, 0, sizeof(rec_scaled));
    } else {
        scar_quantize_block64_f32(
            x_scaled, ctx->use_e8, 1,
            ctx->codes_ptr + blk * ctx->code_bytes_per_blk,
            &ctx->scales_ptr[blk], rec_scaled
        );
    }

    float scar_blk[64];
    scar_v6_eval_scar_blk64(
        ctx->ta_tmp, ctx->tb_tmp, ctx->gamma_ranks, ctx->cols, ctx->padded_cols,
        blk_row, col0, base_idx, valid_len, ctx->eff_rank, 0, scar_blk, NULL
    );

    for (size_t i = 0u; i < valid_len; ++i) {
        size_t flat_idx = base_idx + i;
        ctx->spikes_tmp[flat_idx].idx = UINT32_MAX;
        ctx->spikes_tmp[flat_idx].exact_bits = 0u;
        uint32_t row = (ctx->padded_cols > 0u) ? blk_row : (uint32_t)(flat_idx / (size_t)ctx->cols);
        uint32_t col = (ctx->padded_cols > 0u) ? (col0 + (uint32_t)i) : (uint32_t)(flat_idx - (size_t)row * (size_t)ctx->cols);
        uint32_t orig_bits = scar_ld_u32(&ctx->src[flat_idx]);
        if ((nm >> i) & 1ULL) {
            if (ctx->max_rel_err < 1.0f && orig_bits != SCAR_IEEE_F32_QNAN_BITS) {
                ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
                ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
            }
            continue;
        }
        float orig = ctx->src[flat_idx];
        uint32_t mag = orig_bits & 0x7FFFFFFFu;

        float rec_val;
        if ((zm >> i) & 1ULL) {
            rec_val = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
        } else {
            double eq_val = (double)rec_scaled[i] + (double)scar_blk[i];
            rec_val = scar_unscale_bilateral_2e_f64(
                eq_val, ctx->row_mq[row], ctx->row_exp2[row], ctx->col_mq[col], ctx->col_exp2[col]
            );
        }

        int need_spike = 0;
        if (mag == 0x7F800000u) {
            need_spike = 1;
        } else if (ctx->max_rel_err <= 0.0f) {
            if (scar_f32_to_bits(rec_val) != orig_bits) need_spike = 1;
        } else {
            double err = fabs((double)rec_val - (double)orig);
            double abs_orig = fabs((double)orig);
            double col_cap = (ctx->col_amax[col] > 0.0f) ? (double)ctx->col_amax[col] : 0.0;
            double row_cap = (ctx->row_amax[row] > 0.0f) ? (double)ctx->row_amax[row] : 0.0;
            double axis_cap = (row_cap > 0.0 && col_cap > 0.0)
                ? ((row_cap < col_cap) ? row_cap : col_cap)
                : ((col_cap > 0.0) ? col_cap : row_cap);
            double local_ref = scar_scale_pow2_f64(
                (double)ctx->row_mq[row] * (double)ctx->col_mq[col],
                (int)ctx->row_exp2[row] + (int)ctx->col_exp2[col]
            );
            double elem_ref = scar_bilateral_rel_elem_ref_f64(
                abs_orig, local_ref, axis_cap, (double)ctx->max_rel_err
            );
            if (err > (double)ctx->max_rel_err * elem_ref) need_spike = 1;
        }
        if (need_spike) {
            ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
            ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
        }
    }
}

typedef struct {
    const uint8_t*  codes_ptr;
    const float*    scales_ptr;
    const uint64_t* zero_masks;
    const uint64_t* nan_masks;
    const uint64_t* neg_zero_masks;
    const uint8_t*  ta_ptr;
    const uint8_t*  tb_ptr;
    const float*    gamma_ranks_buf;
    const float*    row_mq;
    const int16_t*  row_exp2;
    const float*    col_mq;
    const int16_t*  col_exp2;
    float*          dst;
    size_t          numel;
    size_t          num_blocks;
    uint32_t        cols;
    uint32_t        padded_cols;
    uint32_t        blocks_per_row;
    uint32_t        scar_rank;
    int             is_2d;
    int             is_v3;
    int             any_hi_gamma;
    int             use_e8;
    float           v1_gamma_scar;
    float           inv_s1;
    float           inv_s2;
} ScarV6DecBlkCtx;

static void scar_v6_dec_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6DecBlkCtx* ctx = (ScarV6DecBlkCtx*)user_ctx;
    uint32_t blk_row = 0u, col0 = 0u;
    size_t   base_idx = 0u, valid_len = 0u;
    scar_v6_blk_geom(blk, ctx->numel, ctx->cols,
                     (ctx->is_2d && ctx->is_v3) ? ctx->padded_cols : 0u,
                     ctx->blocks_per_row, &blk_row, &col0, &base_idx, &valid_len);

    float buf64[64];
    double blk_post_sc = 1.0;
    float sc = ctx->scales_ptr[blk];
    const int split_sc = (fabsf(sc) > SCAR_BSCALE_SPLIT_THRESH_F32) ? 1 : 0;
    float one_sc = 1.0f;
    int64_t gather_idx = split_sc ? 0 : (int64_t)blk;
    const uint8_t* g_codes = split_sc
        ? (ctx->codes_ptr + (blk << (ctx->use_e8 ? 3u : 4u)))
        : ctx->codes_ptr;
    const float* g_scales = split_sc ? &one_sc : ctx->scales_ptr;
    const uint64_t* g_zmasks = split_sc
        ? ((ctx->zero_masks != NULL) ? (ctx->zero_masks + blk) : NULL)
        : ctx->zero_masks;
    const size_t g_nblk = split_sc ? 1u : ctx->num_blocks;
    if (ctx->use_e8) {
        scar_e8_blocks_gather_bounded_f32(g_codes, g_scales, g_zmasks, g_nblk, &gather_idx, 1u, buf64);
    } else {
        scar_d4_blocks_gather_bounded_f32(g_codes, g_scales, g_zmasks, g_nblk, &gather_idx, 1u, buf64);
    }
    if (split_sc) {
        blk_post_sc = (double)sc;
    }

    uint64_t zm  = ctx->zero_masks[blk];
    uint64_t nm  = (ctx->nan_masks != NULL) ? ctx->nan_masks[blk] : 0ULL;
    uint64_t nzm = (ctx->neg_zero_masks != NULL) ? ctx->neg_zero_masks[blk] : 0ULL;

    if (ctx->is_2d) {
        float  scar_blk[64];
        double scar_blk_f64[64];
        const uint32_t eff_padded = ctx->is_v3 ? ctx->padded_cols : 0u;
        const int use_f64 = (ctx->is_v3 && ctx->any_hi_gamma) ? 1 : 0;
        scar_v6_eval_scar_blk64(
            ctx->ta_ptr, ctx->tb_ptr, ctx->gamma_ranks_buf, ctx->cols, eff_padded,
            blk_row, col0, base_idx, valid_len, ctx->scar_rank, use_f64,
            scar_blk, scar_blk_f64
        );
        for (size_t i = 0u; i < valid_len; ++i) {
            size_t flat_idx = base_idx + i;
            uint32_t row = (eff_padded > 0u) ? blk_row : (uint32_t)(flat_idx / (size_t)ctx->cols);
            uint32_t col = (eff_padded > 0u) ? (col0 + (uint32_t)i) : (uint32_t)(flat_idx - (size_t)row * (size_t)ctx->cols);
            if ((nm >> i) & 1ULL) {
                ctx->dst[flat_idx] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
            } else if ((zm >> i) & 1ULL) {
                ctx->dst[flat_idx] = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
            } else if (ctx->is_v3) {
                double sc_val = use_f64 ? scar_blk_f64[i] : (double)scar_blk[i];
                double eq_val = (double)buf64[i] * blk_post_sc + sc_val;
                ctx->dst[flat_idx] = scar_unscale_bilateral_2e_f64(
                    eq_val, ctx->row_mq[row], ctx->row_exp2[row], ctx->col_mq[col], ctx->col_exp2[col]
                );
            } else {
                double eq_val = (double)buf64[i] * blk_post_sc + (double)scar_blk[i] * (double)ctx->v1_gamma_scar;
                ctx->dst[flat_idx] = scar_unscale_bilateral_2e_f64(
                    eq_val, 1.0f, 0, ctx->col_mq[col], ctx->col_exp2[col]
                );
            }
        }
    } else {
        for (size_t i = 0u; i < valid_len; ++i) {
            if ((nm >> i) & 1ULL) {
                ctx->dst[base_idx + i] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
            } else if ((zm >> i) & 1ULL) {
                ctx->dst[base_idx + i] = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
            } else {
                double rd = (((double)buf64[i] * blk_post_sc) * (double)ctx->inv_s1) * (double)ctx->inv_s2;
                ctx->dst[base_idx + i] = scar_clamp_f64_to_f32(rd);
            }
        }
    }
}

static inline size_t scar_v6_compact_spikes_inplace(ScarSpikeExactV6* spikes_tmp, size_t numel) {
    size_t num_spikes = 0u;
    for (size_t i = 0u; i < numel; ++i) {
        if (spikes_tmp[i].idx != UINT32_MAX) {
            spikes_tmp[num_spikes++] = spikes_tmp[i];
        }
    }
    return num_spikes;
}

size_t scar_v6_encode_f32_with_arena(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || numel == 0 || numel > 0x7FFFFFFFULL || !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    size_t worst = scar_v6_max_encoded_bytes(numel);
    if (worst == 0u) {
        return 0;
    }
    if (dst == NULL) {
        return worst;
    }
    if (dst_cap < 64u) {
        return 0;
    }

    scar_ensure_global_luts();

    const int use_e8 = (codec_mode != 0) ? 1 : 0;
    const size_t num_blocks = (numel + 63u) >> 6;
    const size_t code_bytes_per_blk = use_e8 ? 8u : 16u;
    const uint64_t raw_total64 = 64ULL + SCAR_ALIGN64_U64((uint64_t)numel * (uint64_t)sizeof(float));

    /* Global Sterbenz-Dekker 2^E power-of-two scaling across finite values */
    float amax = 0.0f;
    int any_nan = 0;
    int any_neg_zero = 0;
    for (size_t i = 0; i < numel; ++i) {
        uint32_t b = scar_f32_to_bits(src[i]);
        uint32_t mag = b & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) {
            any_nan = 1;
        } else if (b == SCAR_IEEE_F32_NEG_ZERO_BITS) {
            any_neg_zero = 1;
        } else if (mag < 0x7F800000u) {
            float av = fabsf(src[i]);
            if (av > amax) amax = av;
        }
    }

    float s1, s2, inv_s1, inv_s2;
    int e_exp = 0, is_all_zero = 0;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_all_zero);

    size_t codes_bytes = SCAR_ALIGN64(num_blocks * code_bytes_per_blk);
    size_t scales_bytes = SCAR_ALIGN64(num_blocks * sizeof(float));
    size_t mask_planes = 1u + (any_nan ? 1u : 0u) + (any_neg_zero ? 1u : 0u);
    size_t masks_words = num_blocks * mask_planes;
    size_t masks_bytes = SCAR_ALIGN64(masks_words * sizeof(uint64_t));

    size_t codes_off = 64u;
    size_t scales_off = codes_off + codes_bytes;
    size_t masks_off = scales_off + scales_bytes;
    size_t spikes_off = masks_off + masks_bytes;
    if ((uint64_t)spikes_off >= raw_total64) {
        return scar_v6_emit_raw_bypass_1d(src, numel, use_e8, max_rel_err, dst, dst_cap);
    }
    if (spikes_off > dst_cap || spikes_off > (size_t)UINT32_MAX) {
        return 0;
    }

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (numel > SIZE_MAX / sizeof(ScarSpikeExactV6)) {
        return 0;
    }
    const size_t spikes_tmp_bytes = numel * sizeof(ScarSpikeExactV6);
    if (work_arena == NULL) {
        size_t arena_cap = 0u;
        if (scar_checked_align_pow2_sz(spikes_tmp_bytes, 64u, &arena_cap) != 0 ||
            scar_scratch_arena_init(&local_arena, arena_cap) != 0) {
            return 0;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);
    ScarSpikeExactV6* spikes_tmp = (ScarSpikeExactV6*)scar_scratch_arena_alloc64(work_arena, spikes_tmp_bytes);
    if (spikes_tmp == NULL) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    memset(dst, 0, spikes_off);
    uint8_t* codes_ptr = dst + codes_off;

    ScarV6Enc1DCtx e1ctx;
    e1ctx.src                = src;
    e1ctx.dst                = dst;
    e1ctx.codes_ptr          = codes_ptr;
    e1ctx.spikes_tmp         = spikes_tmp;
    e1ctx.numel              = numel;
    e1ctx.num_blocks         = num_blocks;
    e1ctx.code_bytes_per_blk = code_bytes_per_blk;
    e1ctx.scales_off         = scales_off;
    e1ctx.masks_off          = masks_off;
    e1ctx.use_e8             = use_e8;
    e1ctx.is_all_zero        = is_all_zero;
    e1ctx.any_nan            = any_nan;
    e1ctx.any_neg_zero       = any_neg_zero;
    e1ctx.s1                 = s1;
    e1ctx.s2                 = s2;
    e1ctx.inv_s1             = inv_s1;
    e1ctx.inv_s2             = inv_s2;
    e1ctx.amax               = amax;
    e1ctx.max_rel_err        = max_rel_err;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_enc1d_blk_worker, &e1ctx);

    size_t num_spikes = scar_v6_compact_spikes_inplace(spikes_tmp, numel);

    size_t spikes_bytes = SCAR_ALIGN64(num_spikes * sizeof(ScarSpikeExactV6));
    size_t total_bytes = spikes_off + spikes_bytes;
    if ((uint64_t)total_bytes >= raw_total64) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_1d(src, numel, use_e8, max_rel_err, dst, dst_cap);
    }
    if (total_bytes > dst_cap) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    memset(dst + spikes_off, 0, spikes_bytes);
    if (num_spikes > 0) {
        memcpy(dst + spikes_off, spikes_tmp, num_spikes * sizeof(ScarSpikeExactV6));
    }
    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);

    uint32_t flags = SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_HAS_EXP2E;
    if (any_nan) {
        flags |= SCAR_V6_FLAG_NAN_MASK;
    }
    if (any_neg_zero) {
        flags |= SCAR_V6_FLAG_NEG_ZERO_MASK;
    }
    uint16_t exp_u16 = (uint16_t)(int16_t)e_exp;
    flags |= ((uint32_t)exp_u16 << 16);

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version = 6u;
    hdr.codec_mode = (uint32_t)use_e8;
    hdr.num_blocks = (uint32_t)num_blocks;
    hdr.orig_numel = (uint32_t)numel;
    hdr.num_spikes = (uint32_t)num_spikes;
    hdr.flags = flags;
    hdr.global_scale_2e = is_all_zero ? 1.0f : (inv_s1 * inv_s2);
    hdr.codes_offset = (uint32_t)codes_off;
    hdr.max_rel_err = max_rel_err;
    hdr.scales_offset = (uint32_t)scales_off;
    hdr.masks_offset = (uint32_t)masks_off;
    hdr.spikes_offset = (uint32_t)spikes_off;
    scar_seal_header64_crc32(dst, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return total_bytes;
}

size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_encode_f32_with_arena(
        src, numel, codec_mode, max_rel_err, dst, dst_cap, NULL
    );
}

static inline uint32_t scar_v6_2d_v3_padded_cols(uint32_t rows, uint32_t cols) {
    if (cols >= 16u && (cols & 63u) != 0u && cols <= 0x7FFFFFC0u) {
        uint32_t pcols = (uint32_t)SCAR_ALIGN64(cols);
        if ((uint64_t)rows * (uint64_t)pcols <= 0x7FFFFFFFULL) {
            return pcols;
        }
    }
    return 0u;
}

size_t scar_v6_max_encoded_2d_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    uint32_t padded_cols = scar_v6_2d_v3_padded_cols(rows, cols);
    uint64_t n_blocks64 = (padded_cols > 0u)
        ? ((uint64_t)rows * (uint64_t)(padded_cols >> 6))
        : ((numel64 + 63ULL) >> 6);
    if (n_blocks64 == 0ULL) n_blocks64 = 1ULL;

    uint64_t col_deq_b = SCAR_ALIGN64_U64((uint64_t)cols * 4ULL);
    uint64_t row_deq_b = SCAR_ALIGN64_U64((uint64_t)rows * 4ULL);
    uint64_t gamma_b   = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64((uint64_t)max_scar_rank * (uint64_t)sizeof(float)) : 0ULL;
    uint64_t ta_b      = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64(scar_op_ta_bytes(max_scar_rank, cols)) : 0ULL;
    uint64_t tb_b      = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64(scar_op_tb_bytes(rows, max_scar_rank)) : 0ULL;
    uint64_t fixed_part = 128ULL
        + col_deq_b + row_deq_b + gamma_b + ta_b + tb_b
        + SCAR_ALIGN64_U64(n_blocks64 * 16ULL)
        + SCAR_ALIGN64_U64(n_blocks64 * (uint64_t)sizeof(float))
        + SCAR_ALIGN64_U64(n_blocks64 * 3ULL * (uint64_t)sizeof(uint64_t))
        + 128ULL;
    if (fixed_part > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    size_t spikes_raw = 0u, spikes_aligned = 0u, total_b = 0u;
    if (scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_raw) != 0 ||
        scar_checked_align_pow2_sz(spikes_raw, 64u, &spikes_aligned) != 0 ||
        scar_checked_add_sz((size_t)fixed_part, spikes_aligned, &total_b) != 0) {
        return 0u;
    }
    return total_b;
}

size_t scar_v6_2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    size_t cols_f = 0u, rows_f = 0u, spikes_b = 0u;
    if (scar_checked_mul_sz((size_t)cols, sizeof(float), &cols_f) != 0 ||
        scar_checked_mul_sz((size_t)rows, sizeof(float), &rows_f) != 0 ||
        scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_b) != 0) {
        return 0u;
    }
    (void)spikes_b;
    size_t fit_bytes = scar_fit_2d_bilateral_scratch_bytes(rows, cols, max_scar_rank);
    if (fit_bytes == 0u) {
        return 0u;
    }
    size_t total = 0u;
    if (scar_checked_add_align64(&total, (size_t)cols * sizeof(uint16_t), NULL)  != 0 || /* col_f16 */
        scar_checked_add_align64(&total, (size_t)cols * sizeof(int16_t), NULL)   != 0 || /* col_exp2 */
        scar_checked_add_align64(&total, cols_f, NULL)                           != 0 || /* col_amax */
        scar_checked_add_align64(&total, cols_f, NULL)                           != 0 || /* col_mq */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(uint16_t), NULL)  != 0 || /* row_f16 */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(int16_t), NULL)   != 0 || /* row_exp2 */
        scar_checked_add_align64(&total, rows_f, NULL)                           != 0 || /* row_amax */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(float), NULL)     != 0 || /* row_mq */
        scar_checked_add_align64(&total, numel * sizeof(float), NULL)            != 0 || /* residual_eq */
        scar_checked_add_align64(&total, numel * sizeof(ScarSpikeExactV6), NULL) != 0) { /* spikes_tmp */
        return 0u;
    }
    if (max_scar_rank > 0u) {
        uint64_t ta_b = scar_op_ta_bytes(max_scar_rank, cols);
        uint64_t tb_b = scar_op_tb_bytes(rows, max_scar_rank);
#if SIZE_MAX < UINT64_MAX
        if (ta_b > (uint64_t)SIZE_MAX || tb_b > (uint64_t)SIZE_MAX) {
            return 0u;
        }
#endif
        if (scar_checked_add_align64(&total, (size_t)ta_b, NULL) != 0 ||
            scar_checked_add_align64(&total, (size_t)tb_b, NULL) != 0 ||
            scar_checked_add_align64(&total, (size_t)max_scar_rank * sizeof(float), NULL) != 0) {
            return 0u;
        }
    }
    size_t out_total = 0u;
    if (scar_checked_add_sz(total, fit_bytes, &out_total) != 0) {
        return 0u;
    }
    return out_total;
}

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
) {
    if (src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u ||
        !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0u;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    size_t worst = scar_v6_max_encoded_2d_bytes(rows, cols, max_scar_rank);
    if (worst == 0u) {
        return 0u;
    }
    if (dst == NULL) {
        return worst;
    }
    if (dst_cap < 128u) {
        return 0u;
    }

    scar_ensure_global_luts();

    const size_t   numel = (size_t)((uint64_t)rows * (uint64_t)cols);
    const int      use_e8 = (codec_mode != 0) ? 1 : 0;
    const uint32_t padded_cols = scar_v6_2d_v3_padded_cols(rows, cols);
    const uint32_t blocks_per_row = (padded_cols > 0u) ? (padded_cols >> 6) : 0u;
    const size_t   num_blocks = (padded_cols > 0u)
        ? ((size_t)rows * (size_t)blocks_per_row)
        : ((numel + 63u) >> 6);
    const size_t   code_bytes_per_blk = use_e8 ? 8u : 16u;

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (work_arena == NULL) {
        size_t req = scar_v6_2d_scratch_bytes(rows, cols, max_scar_rank);
        if (req == 0u || scar_scratch_arena_init(&local_arena, req) != 0) {
            return 0u;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);

    uint16_t* col_f16     = (uint16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(uint16_t));
    int16_t*  col_exp2    = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int16_t));
    float*    col_amax    = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    float*    col_mq      = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    uint16_t* row_f16     = (uint16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(uint16_t));
    int16_t*  row_exp2    = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int16_t));
    float*    row_amax    = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    float*    row_mq      = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    float*    residual_eq = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    uint8_t*  ta_tmp      = (max_scar_rank > 0u) ? (uint8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)scar_op_ta_bytes(max_scar_rank, cols)) : NULL;
    uint8_t*  tb_tmp      = (max_scar_rank > 0u) ? (uint8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)scar_op_tb_bytes(rows, max_scar_rank)) : NULL;
    float*    gamma_ranks = (max_scar_rank > 0u) ? (float*)scar_scratch_arena_alloc64(work_arena, (size_t)max_scar_rank * sizeof(float)) : NULL;
    ScarSpikeExactV6* spikes_tmp = (ScarSpikeExactV6*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(ScarSpikeExactV6));

    if (!col_f16 || !col_exp2 || !col_amax || !col_mq || !row_f16 || !row_exp2 || !row_amax || !row_mq ||
        !residual_eq || !spikes_tmp ||
        (max_scar_rank > 0u && (!ta_tmp || !tb_tmp || !gamma_ranks))) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    uint32_t eff_rank = 0u;
    if (scar_fit_2d_bilateral_scar_f32_with_arena(
            src, rows, cols, max_scar_rank,
            col_f16, col_exp2, col_amax,
            row_f16, row_exp2,
            ta_tmp, tb_tmp, gamma_ranks, &eff_rank, residual_eq, work_arena) != 0) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        if (scar_decode_bilateral_equilibration_2e_f16(col_f16[c], col_exp2[c], &col_mq[c]) != 0) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        if (scar_decode_bilateral_equilibration_2e_f16(row_f16[r], row_exp2[r], &row_mq[r]) != 0) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
    }

    int any_nan = 0;
    int any_neg_zero = 0;
    for (uint32_t r = 0u; r < rows; ++r) {
        float rm = 0.0f;
        const float* srow = src + (size_t)r * (size_t)cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t sb = scar_f32_to_bits(srow[c]);
            uint32_t mag = sb & 0x7FFFFFFFu;
            if (mag > 0x7F800000u) {
                any_nan = 1;
            } else if (sb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                any_neg_zero = 1;
            } else if (mag < 0x7F800000u) {
                float av = scar_bits_to_f32(mag);
                if (av > rm) rm = av;
            }
        }
        row_amax[r] = rm;
    }

    size_t col_deq_raw   = (size_t)cols * 4u;
    size_t col_deq_bytes = SCAR_ALIGN64(col_deq_raw);
    size_t row_deq_raw   = (size_t)rows * 4u;
    size_t row_deq_bytes = SCAR_ALIGN64(row_deq_raw);
    size_t gamma_raw     = (eff_rank > 0u) ? ((size_t)eff_rank * sizeof(float)) : 0u;
    size_t gamma_bytes   = (eff_rank > 0u) ? SCAR_ALIGN64(gamma_raw) : 0u;
    size_t ta_raw        = (eff_rank > 0u) ? (size_t)scar_op_ta_bytes(eff_rank, cols) : 0u;
    size_t tb_raw        = (eff_rank > 0u) ? (size_t)scar_op_tb_bytes(rows, eff_rank) : 0u;
    size_t ta_bytes      = (eff_rank > 0u) ? SCAR_ALIGN64(ta_raw) : 0u;
    size_t tb_bytes      = (eff_rank > 0u) ? SCAR_ALIGN64(tb_raw) : 0u;
    size_t codes_bytes   = SCAR_ALIGN64(num_blocks * code_bytes_per_blk);
    size_t scales_bytes  = SCAR_ALIGN64(num_blocks * sizeof(float));
    size_t mask_planes   = 1u + (any_nan ? 1u : 0u) + (any_neg_zero ? 1u : 0u);
    size_t masks_bytes   = SCAR_ALIGN64(num_blocks * mask_planes * sizeof(uint64_t));

    size_t cursor      = 128u;
    size_t col_deq_off = cursor; cursor += col_deq_bytes;
    size_t row_deq_off = cursor; cursor += row_deq_bytes;
    size_t gamma_off   = (eff_rank > 0u) ? cursor : 0u; cursor += gamma_bytes;
    size_t ta_off      = (eff_rank > 0u) ? cursor : 0u; cursor += ta_bytes;
    size_t tb_off      = (eff_rank > 0u) ? cursor : 0u; cursor += tb_bytes;
    size_t codes_off   = cursor; cursor += codes_bytes;
    size_t scales_off  = cursor; cursor += scales_bytes;
    size_t masks_off   = cursor; cursor += masks_bytes;
    size_t spikes_off  = cursor;
    const uint64_t raw_total64 = 128ULL + SCAR_ALIGN64_U64((uint64_t)numel * (uint64_t)sizeof(float));
    if ((uint64_t)spikes_off >= raw_total64) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_2d_v3(src, rows, cols, use_e8, max_rel_err, dst, dst_cap);
    }
    if (spikes_off > dst_cap || spikes_off > (size_t)UINT32_MAX) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    const int unaligned_dst = (((uintptr_t)dst & 7u) != 0u) ? 1 : 0;
    void* bounce_raw = NULL;
    uint8_t* work_dst = dst;
    size_t work_cap = dst_cap;
    if (unaligned_dst) {
        work_cap = (dst_cap < worst) ? dst_cap : worst;
        bounce_raw = scar_aligned_alloc64(work_cap);
        if (bounce_raw == NULL) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
        work_dst = (uint8_t*)bounce_raw;
    }

    memset(work_dst, 0, spikes_off);
    memcpy(work_dst + col_deq_off, col_f16, (size_t)cols * sizeof(uint16_t));
    memcpy(work_dst + col_deq_off + (size_t)cols * sizeof(uint16_t), col_exp2, (size_t)cols * sizeof(int16_t));
    memcpy(work_dst + row_deq_off, row_f16, (size_t)rows * sizeof(uint16_t));
    memcpy(work_dst + row_deq_off + (size_t)rows * sizeof(uint16_t), row_exp2, (size_t)rows * sizeof(int16_t));
    if (eff_rank > 0u) {
        memcpy(work_dst + gamma_off, gamma_ranks, gamma_raw);
        memcpy(work_dst + ta_off, ta_tmp, ta_raw);
        memcpy(work_dst + tb_off, tb_tmp, tb_raw);
    }

    uint8_t*  codes_ptr      = work_dst + codes_off;
    float*    scales_ptr     = (float*)(void*)(work_dst + scales_off);
    uint64_t* zero_masks     = (uint64_t*)(void*)(work_dst + masks_off);
    uint64_t* nan_masks      = any_nan ? (zero_masks + num_blocks) : NULL;
    uint64_t* neg_zero_masks = any_neg_zero ? (zero_masks + num_blocks * (any_nan ? 2u : 1u)) : NULL;

    ScarV6Enc2DCtx e2ctx;
    e2ctx.src                = src;
    e2ctx.residual_eq        = residual_eq;
    e2ctx.ta_tmp             = ta_tmp;
    e2ctx.tb_tmp             = tb_tmp;
    e2ctx.gamma_ranks        = gamma_ranks;
    e2ctx.row_mq             = row_mq;
    e2ctx.row_exp2           = row_exp2;
    e2ctx.row_amax           = row_amax;
    e2ctx.col_mq             = col_mq;
    e2ctx.col_exp2           = col_exp2;
    e2ctx.col_amax           = col_amax;
    e2ctx.codes_ptr          = codes_ptr;
    e2ctx.scales_ptr         = scales_ptr;
    e2ctx.zero_masks         = zero_masks;
    e2ctx.nan_masks          = nan_masks;
    e2ctx.neg_zero_masks     = neg_zero_masks;
    e2ctx.spikes_tmp         = spikes_tmp;
    e2ctx.numel              = numel;
    e2ctx.code_bytes_per_blk = code_bytes_per_blk;
    e2ctx.cols               = cols;
    e2ctx.padded_cols        = padded_cols;
    e2ctx.blocks_per_row     = blocks_per_row;
    e2ctx.eff_rank           = eff_rank;
    e2ctx.use_e8             = use_e8;
    e2ctx.max_rel_err        = max_rel_err;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_enc2d_blk_worker, &e2ctx);

    size_t num_spikes = scar_v6_compact_spikes_inplace(spikes_tmp, numel);

    size_t spikes_bytes = SCAR_ALIGN64(num_spikes * sizeof(ScarSpikeExactV6));
    size_t total_bytes  = spikes_off + spikes_bytes;
    if ((uint64_t)total_bytes >= raw_total64) {
        free(bounce_raw);
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_2d_v3(src, rows, cols, use_e8, max_rel_err, dst, dst_cap);
    }
    if (total_bytes > work_cap) {
        free(bounce_raw);
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    memset(work_dst + spikes_off, 0, spikes_bytes);
    if (num_spikes > 0u) {
        memcpy(work_dst + spikes_off, spikes_tmp, num_spikes * sizeof(ScarSpikeExactV6));
    }

    ScarV6Scar2DHeader h2d;
    memset(&h2d, 0, sizeof(h2d));
    memcpy(h2d.magic2d, "SC2DSCAR", 8u);
    h2d.version2d  = 3u;
    h2d.rows       = rows;
    h2d.cols       = cols;
    h2d.scar_rank  = eff_rank;
    h2d.gamma_scar = (eff_rank > 0u) ? gamma_ranks[0] : 0.0f;
    h2d.deq_offset = (uint32_t)col_deq_off;
    h2d.ta_offset  = (uint32_t)ta_off;
    h2d.tb_offset  = (uint32_t)tb_off;
    h2d.reserved[SCAR_V6_2D_V3_ROW_DEQ_IDX]     = (uint32_t)row_deq_off;
    h2d.reserved[SCAR_V6_2D_V3_GAMMA_OFF_IDX]   = (uint32_t)gamma_off;
    h2d.reserved[SCAR_V6_2D_V3_PADDED_COLS_IDX] = padded_cols;
    memcpy(work_dst + 64u, &h2d, sizeof(h2d));

    uint32_t flags = SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_HAS_EXP2E | SCAR_V6_FLAG_2D_SCAR;
    if (any_nan) {
        flags |= SCAR_V6_FLAG_NAN_MASK;
    }
    if (any_neg_zero) {
        flags |= SCAR_V6_FLAG_NEG_ZERO_MASK;
    }

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version         = 6u;
    hdr.codec_mode      = (uint32_t)use_e8;
    hdr.num_blocks      = (uint32_t)num_blocks;
    hdr.orig_numel      = (uint32_t)numel;
    hdr.num_spikes      = (uint32_t)num_spikes;
    hdr.flags           = flags;
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset    = (uint32_t)codes_off;
    hdr.max_rel_err     = max_rel_err;
    hdr.scales_offset   = (uint32_t)scales_off;
    hdr.masks_offset    = (uint32_t)masks_off;
    hdr.spikes_offset   = (uint32_t)spikes_off;
    scar_seal_header64_crc32(work_dst, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    if (unaligned_dst) {
        memcpy(dst, work_dst, total_bytes);
        free(bounce_raw);
    }

    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);
    return total_bytes;
}

size_t scar_v6_encode_2d_f32_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_encode_2d_f32_with_arena(
        src, rows, cols, codec_mode, max_scar_rank, max_rel_err, dst, dst_cap, NULL
    );
}

size_t scar_v6_decode_f32_with_arena(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || src_len < 64u) {
        return 0;
    }
    /* Law 1 Step 1: magic/version -> hdr_crc32 -> flags & codec_mode */
    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARv6\0\0", 8u) != 0 || hdr.version != 6u) {
        return 0;
    }
    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) {
        return 0;
    }
    if ((hdr.flags & 0xFF80u) != 0u) {
        return 0;
    }

    const int is_2d = ((hdr.flags & SCAR_V6_FLAG_2D_SCAR) != 0u) ? 1 : 0;
    const int is_raw_bypass = ((hdr.flags & SCAR_V6_FLAG_RAW_BYPASS) != 0u) ? 1 : 0;
    const size_t min_off = is_2d ? 128u : 64u;
    ScarV6Scar2DHeader h2d;
    memset(&h2d, 0, sizeof(h2d));
    size_t deq_bytes = 0u, row_deq_bytes = 0u, gamma_bytes = 0u, ta_bytes = 0u, tb_bytes = 0u;
    uint32_t row_deq_off = 0u, gamma_off = 0u, padded_cols = 0u, blocks_per_row = 0u;
    int is_v3 = 0;

    if (is_2d) {
        if (src_len < 128u || (hdr.flags >> 16) != 0u || hdr.global_scale_2e != 1.0f) {
            return 0;
        }
        memcpy(&h2d, src + 64u, sizeof(h2d));
        if (memcmp(h2d.magic2d, "SC2DSCAR", 8u) != 0) {
            return 0;
        }
        /* Universal dispatch: version2d == 2u is canonically owned by scar_scientific_2d.c (incl. INT4_BLK64) */
        if (h2d.version2d == 2u) {
            return scar_sci2d_decode_from_buf(src, src_len, arena, dst, dst_numel_cap, NULL, NULL);
        }
        if (h2d.version2d != 1u && h2d.version2d != 3u) {
            return 0;
        }
        is_v3 = (h2d.version2d == 3u) ? 1 : 0;
    }
    if (hdr.codec_mode > 1u) {
        return 0;
    }

    if (hdr.orig_numel == 0u || hdr.orig_numel > 0x7FFFFFFFu ||
        !scar_isfinite_f32(hdr.max_rel_err) || hdr.max_rel_err < 0.0f ||
        !scar_isfinite_f32(hdr.global_scale_2e)) {
        return 0;
    }
    size_t numel = (size_t)hdr.orig_numel;
    size_t num_blocks = (size_t)hdr.num_blocks;

    if (is_raw_bypass) {
        if (hdr.global_scale_2e != 1.0f || hdr.num_spikes != 0u ||
            hdr.scales_offset != 0u || hdr.masks_offset != 0u || hdr.spikes_offset != 0u ||
            (((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
            return 0;
        }
        if (!is_2d) {
            if (hdr.flags != SCAR_V6_FLAG_RAW_BYPASS || hdr.codes_offset != 64u) {
                return 0;
            }
        } else {
            if (!is_v3 ||
                hdr.flags != (SCAR_V6_FLAG_2D_SCAR | SCAR_V6_FLAG_RAW_BYPASS) ||
                hdr.codes_offset != 128u ||
                h2d.rows == 0u || h2d.cols == 0u ||
                (uint64_t)h2d.rows * (uint64_t)h2d.cols != (uint64_t)numel ||
                h2d.scar_rank != 0u || h2d.gamma_scar != 0.0f ||
                h2d.deq_offset != 0u || h2d.ta_offset != 0u || h2d.tb_offset != 0u) {
                return 0;
            }
            for (int ri = 0; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
        }
        uint64_t raw_bytes64 = (uint64_t)numel * (uint64_t)sizeof(float);
        uint64_t raw_aligned64 = SCAR_ALIGN64_U64(raw_bytes64);
        if (src_len < min_off || raw_aligned64 != (uint64_t)(src_len - min_off)) {
            return 0;
        }
        uint32_t calc_pay_crc = scar_crc32_compute(src + 64u, src_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) {
            return 0;
        }
        if (dst == NULL) {
            return numel;
        }
        if (dst_numel_cap < numel) {
            return 0;
        }
        memcpy(dst, src + min_off, (size_t)raw_bytes64);
        return numel;
    }

    if (!is_2d) {
        if ((((uint64_t)hdr.orig_numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
            return 0;
        }
    }

    /* Law 1 Step 2: 2D v1 / v3 header & alignment / bounds without overflow */
    if (is_2d) {
        if (h2d.rows == 0u || h2d.cols == 0u ||
            (uint64_t)h2d.rows * (uint64_t)h2d.cols != (uint64_t)numel ||
            h2d.scar_rank > 64u ||
            !scar_isfinite_f32(h2d.gamma_scar) || h2d.gamma_scar < 0.0f) {
            return 0;
        }
        if (!is_v3) {
            for (int ri = 0; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
            if ((((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
                return 0;
            }
        } else {
            for (int ri = 3; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
            row_deq_off = h2d.reserved[SCAR_V6_2D_V3_ROW_DEQ_IDX];
            gamma_off   = h2d.reserved[SCAR_V6_2D_V3_GAMMA_OFF_IDX];
            padded_cols = h2d.reserved[SCAR_V6_2D_V3_PADDED_COLS_IDX];
            if (padded_cols == 0u) {
                if ((((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
                    return 0;
                }
            } else {
                if (padded_cols != scar_v6_2d_v3_padded_cols(h2d.rows, h2d.cols)) {
                    return 0;
                }
                blocks_per_row = padded_cols >> 6;
                if ((uint64_t)h2d.rows * (uint64_t)blocks_per_row != (uint64_t)hdr.num_blocks) {
                    return 0;
                }
            }
            uint64_t rdeq64 = (uint64_t)h2d.rows * 4ULL;
            if (rdeq64 == 0ULL || rdeq64 > (uint64_t)src_len) {
                return 0;
            }
            row_deq_bytes = (size_t)rdeq64;
            if ((size_t)row_deq_off < 128u || (row_deq_off & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)row_deq_off, (uint64_t)row_deq_bytes, (uint64_t)src_len)) {
                return 0;
            }
            if (h2d.scar_rank == 0u) {
                if (gamma_off != 0u) {
                    return 0;
                }
            } else {
                uint64_t g64 = (uint64_t)h2d.scar_rank * (uint64_t)sizeof(float);
                if (g64 == 0ULL || g64 > (uint64_t)src_len) {
                    return 0;
                }
                gamma_bytes = (size_t)g64;
                if ((size_t)gamma_off < 128u || (gamma_off & 63u) != 0u ||
                    !scar_range_in_bounds_u64((uint64_t)gamma_off, (uint64_t)gamma_bytes, (uint64_t)src_len)) {
                    return 0;
                }
            }
        }
        uint64_t deq64 = (uint64_t)h2d.cols * 4ULL;
        if (deq64 == 0ULL || deq64 > (uint64_t)src_len) {
            return 0;
        }
        deq_bytes = (size_t)deq64;
        if ((size_t)h2d.deq_offset < 128u || (h2d.deq_offset & 63u) != 0u ||
            !scar_range_in_bounds_u64((uint64_t)h2d.deq_offset, (uint64_t)deq_bytes, (uint64_t)src_len)) {
            return 0;
        }
        if (h2d.scar_rank == 0u) {
            if (h2d.ta_offset != 0u || h2d.tb_offset != 0u || h2d.gamma_scar != 0.0f) {
                return 0;
            }
        } else {
            uint64_t ta64 = scar_op_ta_bytes(h2d.scar_rank, h2d.cols);
            uint64_t tb64 = scar_op_tb_bytes(h2d.rows, h2d.scar_rank);
            if (ta64 == 0ULL || tb64 == 0ULL || ta64 > (uint64_t)src_len || tb64 > (uint64_t)src_len) {
                return 0;
            }
            ta_bytes = (size_t)ta64;
            tb_bytes = (size_t)tb64;
            if ((size_t)h2d.ta_offset < 128u || (h2d.ta_offset & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)h2d.ta_offset, (uint64_t)ta_bytes, (uint64_t)src_len) ||
                (size_t)h2d.tb_offset < 128u || (h2d.tb_offset & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)h2d.tb_offset, (uint64_t)tb_bytes, (uint64_t)src_len)) {
                return 0;
            }
        }
    }

    int use_e8 = (hdr.codec_mode != 0u) ? 1 : 0;
    size_t code_bytes = num_blocks * (use_e8 ? 8u : 16u);
    size_t scale_bytes = num_blocks * sizeof(float);
    int has_nan = (hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u;
    int has_neg_zero = (hdr.flags & SCAR_V6_FLAG_NEG_ZERO_MASK) != 0u;
    size_t mask_planes = 1u + (has_nan ? 1u : 0u) + (has_neg_zero ? 1u : 0u);
    size_t mask_bytes = num_blocks * mask_planes * sizeof(uint64_t);
    size_t spike_bytes = 0u;
    if (scar_checked_mul_sz((size_t)hdr.num_spikes, sizeof(ScarSpikeExactV6), &spike_bytes) != 0) {
        return 0;
    }

    if ((size_t)hdr.codes_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.codes_offset, (uint64_t)code_bytes, (uint64_t)src_len) ||
        (size_t)hdr.scales_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.scales_offset, (uint64_t)scale_bytes, (uint64_t)src_len) ||
        (size_t)hdr.masks_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.masks_offset, (uint64_t)mask_bytes, (uint64_t)src_len) ||
        (size_t)hdr.spikes_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.spikes_offset, (uint64_t)spike_bytes, (uint64_t)src_len) ||
        (hdr.scales_offset & 3u) != 0u || (hdr.masks_offset & 7u) != 0u || (hdr.spikes_offset & 3u) != 0u) {
        return 0;
    }
    if (is_2d &&
        ((hdr.codes_offset & 63u) != 0u || (hdr.scales_offset & 63u) != 0u ||
         (hdr.masks_offset & 63u) != 0u || (hdr.spikes_offset & 63u) != 0u)) {
        return 0;
    }

    /* Law 1 Step 3: global disjointness across all header & payload spans (up to 11 spans in v3) */
    {
        ScarSpan64 v6_spans[11];
        size_t n_sp = 0u;
        v6_spans[n_sp].lo = 0ULL;                       v6_spans[n_sp].hi = 64ULL; ++n_sp;
        if (is_2d) {
            v6_spans[n_sp].lo = 64ULL;                  v6_spans[n_sp].hi = 128ULL; ++n_sp;
            v6_spans[n_sp].lo = (uint64_t)h2d.deq_offset; v6_spans[n_sp].hi = (uint64_t)h2d.deq_offset + (uint64_t)deq_bytes; ++n_sp;
            if (is_v3) {
                v6_spans[n_sp].lo = (uint64_t)row_deq_off; v6_spans[n_sp].hi = (uint64_t)row_deq_off + (uint64_t)row_deq_bytes; ++n_sp;
            }
            if (h2d.scar_rank > 0u) {
                if (is_v3) {
                    v6_spans[n_sp].lo = (uint64_t)gamma_off; v6_spans[n_sp].hi = (uint64_t)gamma_off + (uint64_t)gamma_bytes; ++n_sp;
                }
                v6_spans[n_sp].lo = (uint64_t)h2d.ta_offset; v6_spans[n_sp].hi = (uint64_t)h2d.ta_offset + (uint64_t)ta_bytes; ++n_sp;
                v6_spans[n_sp].lo = (uint64_t)h2d.tb_offset; v6_spans[n_sp].hi = (uint64_t)h2d.tb_offset + (uint64_t)tb_bytes; ++n_sp;
            }
        }
        v6_spans[n_sp].lo = (uint64_t)hdr.codes_offset;  v6_spans[n_sp].hi = (uint64_t)hdr.codes_offset + (uint64_t)code_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.scales_offset; v6_spans[n_sp].hi = (uint64_t)hdr.scales_offset + (uint64_t)scale_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.masks_offset;  v6_spans[n_sp].hi = (uint64_t)hdr.masks_offset + (uint64_t)mask_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.spikes_offset; v6_spans[n_sp].hi = (uint64_t)hdr.spikes_offset + (uint64_t)spike_bytes; ++n_sp;
        if (!scar_spans64_verify_disjoint(v6_spans, n_sp)) {
            return 0;
        }
    }

    /* Law 1 Step 4: payload_crc32 strictly after structural & disjointness checks */
    uint32_t calc_pay_crc = scar_crc32_compute(src + 64u, src_len - 64u, 0u);
    if (calc_pay_crc != hdr.payload_crc32) {
        return 0;
    }

    /* Law 1 Step 5: payload numeric & 2-bit integrity (UBSan-safe aligned loads before dst==NULL return) */
    for (size_t blk = 0u; blk < num_blocks; ++blk) {
        float sc_chk = scar_ld_f32(src + (size_t)hdr.scales_offset + blk * sizeof(float));
        if (!scar_isfinite_f32(sc_chk)) {
            return 0;
        }
        if (has_neg_zero) {
            size_t nzm_plane = has_nan ? 2u : 1u;
            uint64_t zm_chk  = scar_ld_u64(src + (size_t)hdr.masks_offset + blk * sizeof(uint64_t));
            uint64_t nzm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (nzm_plane * num_blocks + blk) * sizeof(uint64_t));
            if ((nzm_chk & ~zm_chk) != 0ULL) {
                return 0;
            }
        }
    }
    if (is_v3 && padded_cols > 0u) {
        uint32_t valid_in_last = h2d.cols - (blocks_per_row - 1u) * 64u;
        uint64_t pad_mask = ~((1ULL << valid_in_last) - 1ULL);
        size_t nzm_plane = has_nan ? 2u : 1u;
        for (uint32_t r = 0u; r < h2d.rows; ++r) {
            size_t last_blk = (size_t)r * (size_t)blocks_per_row + (size_t)(blocks_per_row - 1u);
            uint64_t zm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + last_blk * sizeof(uint64_t));
            if ((zm_chk & pad_mask) != pad_mask) {
                return 0;
            }
            if (has_nan) {
                uint64_t nm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (num_blocks + last_blk) * sizeof(uint64_t));
                if ((nm_chk & pad_mask) != 0ULL) {
                    return 0;
                }
            }
            if (has_neg_zero) {
                uint64_t nzm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (nzm_plane * num_blocks + last_blk) * sizeof(uint64_t));
                if ((nzm_chk & pad_mask) != 0ULL) {
                    return 0;
                }
            }
        }
    }

    float gamma_ranks_buf[64];
    memset(gamma_ranks_buf, 0, sizeof(gamma_ranks_buf));
    int any_hi_gamma = 0;
    if (is_2d) {
        const uint8_t* deq_f16_raw  = src + (size_t)h2d.deq_offset;
        const uint8_t* col_exp2_raw = deq_f16_raw + (size_t)h2d.cols * sizeof(uint16_t);
        for (uint32_t c = 0u; c < h2d.cols; ++c) {
            uint16_t mf16 = scar_ld_u16(deq_f16_raw  + (size_t)c * sizeof(uint16_t));
            int16_t  cexp = scar_ld_i16(col_exp2_raw + (size_t)c * sizeof(int16_t));
            int ok_eq = is_v3 ? scar_decode_bilateral_equilibration_2e_f16(mf16, cexp, NULL)
                              : scar_decode_equilibration_2e_f16(mf16, cexp, NULL, NULL, NULL);
            if (ok_eq != 0) {
                return 0;
            }
        }
        if (is_v3) {
            const uint8_t* rdeq_f16_raw = src + (size_t)row_deq_off;
            const uint8_t* row_exp2_raw = rdeq_f16_raw + (size_t)h2d.rows * sizeof(uint16_t);
            for (uint32_t r = 0u; r < h2d.rows; ++r) {
                uint16_t rf16 = scar_ld_u16(rdeq_f16_raw + (size_t)r * sizeof(uint16_t));
                int16_t  rexp = scar_ld_i16(row_exp2_raw + (size_t)r * sizeof(int16_t));
                if (scar_decode_bilateral_equilibration_2e_f16(rf16, rexp, NULL) != 0) {
                    return 0;
                }
            }
            if (h2d.scar_rank > 0u) {
                for (uint32_t k = 0u; k < h2d.scar_rank; ++k) {
                    float gk = scar_ld_f32(src + (size_t)gamma_off + (size_t)k * sizeof(float));
                    if (!scar_isfinite_f32(gk) || !(gk > 0.0f)) {
                        return 0;
                    }
                    gamma_ranks_buf[k] = gk;
                    if (gk > 1.0e36f) {
                        any_hi_gamma = 1;
                    }
                }
                if (scar_f32_to_bits(h2d.gamma_scar) != scar_f32_to_bits(gamma_ranks_buf[0])) {
                    return 0;
                }
            }
        }
        if (h2d.scar_rank > 0u) {
            if (scar_ternary_matrix_validate_2bit(src + (size_t)h2d.ta_offset, h2d.scar_rank, h2d.cols) != 0 ||
                scar_ternary_matrix_validate_2bit(src + (size_t)h2d.tb_offset, h2d.rows, h2d.scar_rank) != 0) {
                return 0;
            }
        }
    }
    for (uint32_t s = 0u; s < hdr.num_spikes; ++s) {
        ScarSpikeExactV6 sp_chk;
        memcpy(&sp_chk, src + (size_t)hdr.spikes_offset + (size_t)s * sizeof(ScarSpikeExactV6), sizeof(sp_chk));
        if ((size_t)sp_chk.idx >= numel) {
            return 0;
        }
    }
    if (dst == NULL) {
        return numel;
    }
    if (dst_numel_cap < numel) {
        return 0;
    }

    uint8_t* aligned_bounce = NULL;
    const uint8_t* work_src = src;
    if (((uintptr_t)src & 7u) != 0u) {
        void* bounce_raw = scar_aligned_alloc64(src_len);
        if (bounce_raw == NULL) {
            return 0;
        }
        aligned_bounce = (uint8_t*)bounce_raw;
        memcpy(aligned_bounce, src, src_len);
        work_src = aligned_bounce;
    }

    const uint8_t* codes_ptr = work_src + hdr.codes_offset;
    const float* scales_ptr = (const float*)(const void*)(work_src + hdr.scales_offset);
    const uint64_t* zero_masks = (const uint64_t*)(const void*)(work_src + hdr.masks_offset);
    const uint64_t* nan_masks = has_nan ? (zero_masks + num_blocks) : NULL;
    const uint64_t* neg_zero_masks = has_neg_zero ? (zero_masks + num_blocks * (has_nan ? 2u : 1u)) : NULL;
    const ScarSpikeExactV6* spikes = (const ScarSpikeExactV6*)(const void*)(work_src + hdr.spikes_offset);

    float*   col_mq       = NULL;
    int16_t* col_exp2     = NULL;
    float*   row_mq       = NULL;
    int16_t* row_exp2     = NULL;
    const uint8_t* ta_ptr = NULL;
    const uint8_t* tb_ptr = NULL;

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = NULL;
    size_t arena_mark = 0u;

    if (is_2d) {
        size_t dec_req = 0u, cols_f = 0u, rows_f = 0u;
        if (scar_checked_mul_sz((size_t)h2d.cols, sizeof(float), &cols_f) != 0 ||
            scar_checked_mul_sz((size_t)h2d.rows, sizeof(float), &rows_f) != 0 ||
            scar_checked_add_align64(&dec_req, cols_f, NULL) != 0 ||
            scar_checked_add_align64(&dec_req, (size_t)h2d.cols * sizeof(int16_t), NULL) != 0 ||
            (is_v3 && (scar_checked_add_align64(&dec_req, rows_f, NULL) != 0 ||
                       scar_checked_add_align64(&dec_req, (size_t)h2d.rows * sizeof(int16_t), NULL) != 0))) {
            free(aligned_bounce);
            return 0;
        }
        work_arena = arena;
        if (work_arena == NULL) {
            if (scar_scratch_arena_init(&local_arena, dec_req) != 0) {
                free(aligned_bounce);
                return 0;
            }
            work_arena = &local_arena;
        }
        arena_mark = scar_scratch_arena_mark(work_arena);

        col_mq   = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.cols * sizeof(float));
        col_exp2 = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.cols * sizeof(int16_t));
        if (is_v3) {
            row_mq   = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.rows * sizeof(float));
            row_exp2 = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.rows * sizeof(int16_t));
        }
        if (!col_mq || !col_exp2 || (is_v3 && (!row_mq || !row_exp2))) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            free(aligned_bounce);
            return 0;
        }
        const uint8_t* deq_f16_raw  = work_src + (size_t)h2d.deq_offset;
        const uint8_t* col_exp2_raw = deq_f16_raw + (size_t)h2d.cols * sizeof(uint16_t);
        for (uint32_t c = 0u; c < h2d.cols; ++c) {
            uint16_t mf16 = scar_ld_u16(deq_f16_raw  + (size_t)c * sizeof(uint16_t));
            int16_t  cexp = scar_ld_i16(col_exp2_raw + (size_t)c * sizeof(int16_t));
            if (is_v3) {
                (void)scar_decode_bilateral_equilibration_2e_f16(mf16, cexp, &col_mq[c]);
            } else {
                (void)scar_decode_equilibration_2e_f16(mf16, cexp, &col_mq[c], NULL, NULL);
            }
            col_exp2[c] = cexp;
        }
        if (is_v3) {
            const uint8_t* rdeq_f16_raw = work_src + (size_t)row_deq_off;
            const uint8_t* row_exp2_raw = rdeq_f16_raw + (size_t)h2d.rows * sizeof(uint16_t);
            for (uint32_t r = 0u; r < h2d.rows; ++r) {
                uint16_t rf16 = scar_ld_u16(rdeq_f16_raw + (size_t)r * sizeof(uint16_t));
                int16_t  rexp = scar_ld_i16(row_exp2_raw + (size_t)r * sizeof(int16_t));
                (void)scar_decode_bilateral_equilibration_2e_f16(rf16, rexp, &row_mq[r]);
                row_exp2[r] = rexp;
            }
        }
        if (h2d.scar_rank > 0u) {
            ta_ptr = work_src + (size_t)h2d.ta_offset;
            tb_ptr = work_src + (size_t)h2d.tb_offset;
        }
    }

    float inv_s1 = hdr.global_scale_2e;
    float inv_s2 = 1.0f;
    if (!is_2d && (hdr.flags & SCAR_V6_FLAG_HAS_EXP2E)) {
        int e_exp = (int)(int16_t)(uint16_t)(hdr.flags >> 16);
        int e1 = e_exp / 2;
        int e2 = e_exp - e1;
        inv_s1 = scar_pow2_exact_f32(e1);
        inv_s2 = scar_pow2_exact_f32(e2);
    }

    if (is_2d && !is_v3 && h2d.scar_rank > 0u) {
        for (uint32_t k = 0u; k < h2d.scar_rank; ++k) {
            gamma_ranks_buf[k] = 1.0f;
        }
    }

    ScarV6DecBlkCtx dctx;
    dctx.codes_ptr       = codes_ptr;
    dctx.scales_ptr      = scales_ptr;
    dctx.zero_masks      = zero_masks;
    dctx.nan_masks       = nan_masks;
    dctx.neg_zero_masks  = neg_zero_masks;
    dctx.ta_ptr          = ta_ptr;
    dctx.tb_ptr          = tb_ptr;
    dctx.gamma_ranks_buf = gamma_ranks_buf;
    dctx.row_mq          = row_mq;
    dctx.row_exp2        = row_exp2;
    dctx.col_mq          = col_mq;
    dctx.col_exp2        = col_exp2;
    dctx.dst             = dst;
    dctx.numel           = numel;
    dctx.num_blocks      = num_blocks;
    dctx.cols            = is_2d ? h2d.cols : 0u;
    dctx.padded_cols     = is_2d ? padded_cols : 0u;
    dctx.blocks_per_row  = is_2d ? blocks_per_row : 0u;
    dctx.scar_rank       = is_2d ? h2d.scar_rank : 0u;
    dctx.is_2d           = is_2d;
    dctx.is_v3           = is_v3;
    dctx.any_hi_gamma    = any_hi_gamma;
    dctx.use_e8          = use_e8;
    dctx.v1_gamma_scar   = is_2d ? h2d.gamma_scar : 0.0f;
    dctx.inv_s1          = inv_s1;
    dctx.inv_s2          = inv_s2;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_dec_blk_worker, &dctx);

    for (uint32_t s = 0u; s < hdr.num_spikes; ++s) {
        uint32_t idx = spikes[s].idx;
        if (idx < numel) {
            scar_st_u32(&dst[idx], spikes[s].exact_bits);
        }
    }
    if (work_arena != NULL) {
        scar_scratch_arena_release(work_arena, arena_mark);
    }
    scar_scratch_arena_free(&local_arena);
    if (aligned_bounce != NULL) {
        free(aligned_bounce);
    }
    return numel;
}

size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
) {
    return scar_v6_decode_f32_with_arena(src, src_len, dst, dst_numel_cap, NULL);
}

int scar_v6_write_file(const char* path, const float* src, size_t numel, int codec_mode, float max_rel_err) {
    if (path == NULL || src == NULL || numel == 0) return -1;
    size_t cap = scar_v6_max_encoded_bytes(numel);
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) return -1;
    size_t len = scar_v6_encode_f32_to_buf(src, numel, codec_mode, max_rel_err, buf, cap);
    if (len == 0) {
        free(buf);
        return -1;
    }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

int scar_v6_write_2d_file(
    const char* path,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err
) {
    if (path == NULL || src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u) return -1;
    size_t cap = scar_v6_max_encoded_2d_bytes(rows, cols, max_scar_rank);
    if (cap == 0u) return -1;
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) return -1;
    size_t len = scar_v6_encode_2d_f32_to_buf(src, rows, cols, codec_mode, max_scar_rank, max_rel_err, buf, cap);
    if (len == 0u) {
        free(buf);
        return -1;
    }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel) {
    if (path == NULL || out_data == NULL || out_numel == NULL) return -1;
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    size_t n = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, 0);
    if (n == 0u || n > SIZE_MAX / sizeof(float)) {
        scar_mmap_close(&mv);
        return -1;
    }
    float* arr = (float*)malloc(n * sizeof(float));
    if (arr == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    size_t dec = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, arr, n);
    scar_mmap_close(&mv);
    if (dec != n) {
        free(arr);
        return -1;
    }
    *out_data = arr;
    *out_numel = n;
    return 0;
}


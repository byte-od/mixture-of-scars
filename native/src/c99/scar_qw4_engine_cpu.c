/*
 * native/src/c99/scar_qw4_engine_cpu.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign C99 Reference Engine:
 *   - Exact Orthogonal-Adjoint Extended SC2DSCAR v2 Block-GEMV (per-tile 2^E prescaling,
 *     E8 / E8-MS / D4 / INT4-B64, FWHT-Wide 512/1024, COL_SPIKE_FP16, 2-bit & INT4_SCAR)
 *   - Strictly O(1) State (delta_bytes == 0 across arbitrary T):
 *       * Gated DeltaNet (circular conv1d + C^1 algebraic decay/gate + 2^E L2)
 *       * Transplanted Sovereign SCache MH O(1) (W_fast + SlidingRing Tsallis-1.5 +
 *         BiorthogonalDualWheel + optional .uscar v2 with < 1 ms GDPR 0x00 wipe)
 *       * Hyper-Connections (hc_count = 4 or 1) + Layer-1 PLE/Engram (SCARENG1 O(1) mmap)
 *       * MoE Top-K (K <= 8, Tsallis-1.5 sparse routing + C^1 rational gate)
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC
 *   - Zero Python, Zero JSON at runtime, 100% Post-Transformer Tsallis-1.5 / Noble-8 QMC / C^1 rational math.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_internal.h"
#include "scar_operator_core.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* ============================================================================
 * 1. Exact 2^E Normalization & Helper Primitives (Zero Ad-Hoc eps, Zero exp)
 * ============================================================================ */

static void qw4_rms_norm_2e_f32(
    const float* x,
    const float* w_opt,
    uint32_t num_groups,
    uint32_t group_dim,
    int add_one_w,
    int per_group_w,
    float* out
) {
    if (num_groups == 0u || group_dim == 0u || x == NULL || out == NULL) return;
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const float* xg = x + (size_t)g * (size_t)group_dim;
        float* yg       = out + (size_t)g * (size_t)group_dim;
        const float* wg = (w_opt != NULL) ? (per_group_w ? (w_opt + (size_t)g * (size_t)group_dim) : w_opt) : NULL;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < group_dim; ++i) {
            float ax = fabsf(scar_core_sanitize_f32(xg[i]));
            if (ax > amax) amax = ax;
        }
        float s1 = 1.0f, s2 = 1.0f, inv_s1 = 1.0f, inv_s2 = 1.0f;
        int e_exp = 0, is_zero = 1;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_zero);
        (void)inv_s1; (void)inv_s2;
        if (is_zero) {
            memset(yg, 0, (size_t)group_dim * sizeof(float));
            continue;
        }
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < group_dim; ++i) {
            double y = (double)((scar_core_sanitize_f32(xg[i]) * s1) * s2);
            sum_sq += y * y;
        }
        double mean_sq = sum_sq / (double)group_dim;
        if (!(mean_sq > 0.0) || !scar_isfinite_f64(mean_sq)) {
            memset(yg, 0, (size_t)group_dim * sizeof(float));
            continue;
        }
        double inv_rms_y = (double)scar_core_qw4_sat_inv_rms_2e_f32((float)mean_sq, e_exp);
        for (uint32_t i = 0u; i < group_dim; ++i) {
            double y = (double)((scar_core_sanitize_f32(xg[i]) * s1) * s2);
            double w = 1.0;
            if (wg != NULL) {
                double ws = (double)scar_core_sanitize_f32(wg[i]);
                w = add_one_w ? (1.0 + ws) : ws;
            }
            yg[i] = scar_clamp_f64_to_f32(y * inv_rms_y * w);
        }
    }
}

/* Wave Q: Zero-preserving 2^E saturated L2 normalization x / sqrt(||x||_2^2 + sigma_0^2) for DeltaNet Q/K heads. */
static void qw4_sat_unit_row_2e_f32(const float* in_x, float* out_y, uint32_t dim) {
    if (in_x == NULL || out_y == NULL || dim == 0u) return;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        float ax = fabsf(scar_core_sanitize_f32(in_x[i]));
        if (ax > amax) amax = ax;
    }
    float s1 = 1.0f, s2 = 1.0f, inv_s1 = 1.0f, inv_s2 = 1.0f;
    int e_exp = 0, is_zero = 1;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_zero);
    (void)inv_s1; (void)inv_s2;
    if (is_zero) {
        memset(out_y, 0, (size_t)dim * sizeof(float));
        return;
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) {
        double y = (double)((scar_core_sanitize_f32(in_x[i]) * s1) * s2);
        sum_sq += y * y;
    }
    if (!(sum_sq > 0.0) || !scar_isfinite_f64(sum_sq)) {
        memset(out_y, 0, (size_t)dim * sizeof(float));
        return;
    }
    double inv_nrm = (double)scar_core_qw4_sat_inv_rms_2e_f32((float)sum_sq, e_exp);
    for (uint32_t i = 0u; i < dim; ++i) {
        double y = (double)((scar_core_sanitize_f32(in_x[i]) * s1) * s2);
        out_y[i] = scar_clamp_f64_to_f32(y * inv_nrm);
    }
}

/* Wave Q: Component-5 Block-64 planar SO(2) head rotation on [0..rot_dim-1] (0-ULP Cody-Waite uint32 step). */
static void qw4_so2_rotate_head_u32_f32(
    float* head_vec,
    uint32_t rot_dim,
    uint32_t step_u32,
    int neg_sign,
    float base_freq
) {
    if (head_vec == NULL || rot_dim < 2u || step_u32 == 0u) return;
    const uint32_t half_r = rot_dim >> 1;
    for (uint32_t k = 0u; k < half_r; ++k) {
        float inv_f = scar_core_so2_inv_freq_base_f32(k, rot_dim, base_freq);
        float ang   = scar_core_so2_angle_u32_f32(step_u32, neg_sign, inv_f);
        float y0 = 0.0f, y1 = 0.0f;
        scar_core_so2_rotate_pair_f32(head_vec[k], head_vec[half_r + k], ang, &y0, &y1);
        head_vec[k]          = y0;
        head_vec[half_r + k] = y1;
    }
}

/* ============================================================================
 * 2. Exact Orthogonal-Adjoint Extended SC2DSCAR v2 Block-GEMV (Per-Tile 2^E)
 * ============================================================================ */

typedef struct {
    const ScarBlockViewV6* view;
    ScarGpuBlockGemvParams p;
    const float*           x_rot;         /* [padded_cols] */
    const float*           x_rot_twist;   /* [extra_planes * padded_cols] or NULL */
    const int*             tile_e;        /* [n_tiles] */
    uint32_t               blks_per_tile;
    const double*          z_scar;        /* [scar_rank] or NULL */
    int                    z_e;
    const double*          sp_x_mant;     /* [num_col_spikes] or NULL */
    const int*             sp_x_exp;      /* [num_col_spikes] or NULL */
    const float (*e8_lut)[8];
    const uint16_t*        e8h_orbs;      /* [256] or [1024] canonical E8H orbits */
    const float (*d4_lut)[4];
    float*                 out_y;         /* [rows] */
} Qw4GemvRowCtx;

static void qw4_block_gemv_row_worker(size_t chunk_idx, size_t total_chunks, void* user_ctx) {
    (void)total_chunks;
    const Qw4GemvRowCtx* ctx = (const Qw4GemvRowCtx*)user_ctx;
    const ScarBlockViewV6* view = ctx->view;
    const ScarGpuBlockGemvParams* p = &ctx->p;
    const uint32_t r = (uint32_t)chunk_idx;
    const uint32_t bpr = p->blocks_per_row;
    const uint32_t rows = p->rows;
    const uint32_t c_stride = scar_core_sci2d_code_stride(p->codec_mode);
    const int use_e8_ms   = ((p->subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1 : 0;
    const int use_i4_scar = ((p->subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;

    uint16_t rm_h = scar_ld_u16(view->row_m_f16 + (size_t)r * 2u);
    int16_t  re2  = scar_ld_i16(view->row_exp2 + (size_t)r * 2u);
    float    rm_q = 1.0f;
    if (scar_decode_bilateral_equilibration_2e_f16(rm_h, re2, &rm_q) != 0) {
        ctx->out_y[r] = 0.0f;
        return;
    }

    double row_acc = 0.0;
    const uint32_t row_blk0 = r * bpr;

    for (uint32_t cb = 0u; cb < bpr; ++cb) {
        uint32_t blk = row_blk0 + cb;
        float bscale = scar_bv6_block_scale(view, blk);
        if (!(bscale > 0.0f) || !scar_isfinite_f32(bscale)) continue;

        const uint8_t* cptr = view->codes_u8 + (size_t)blk * (size_t)c_stride;
        const float*   xblk = ctx->x_rot + (size_t)cb * 64u;
        double bdot = 0.0;

        if (p->codec_mode == SCAR_SCI2D_CODEC_INT4_BLK64) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint8_t pk = cptr[j];
                int q0 = scar_core_int4_unpack_nibble_i32((uint32_t)(pk & 0x0Fu));
                int q1 = scar_core_int4_unpack_nibble_i32((uint32_t)(pk >> 4));
                bdot += (double)q0 * (double)xblk[j * 2u] + (double)q1 * (double)xblk[j * 2u + 1u];
            }
        } else if (p->codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
            uint16_t sh16 = use_e8_ms ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint8_t code = cptr[g];
                if (code == 0u) continue;
                float smul = use_e8_ms ? scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad((uint32_t)sh16, g)) : 1.0f;
                const float* e8v = ctx->e8_lut[code];
                const float* xg  = xblk + (size_t)g * 8u;
                double gdot = 0.0;
                for (uint32_t k = 0u; k < 8u; ++k) gdot += (double)e8v[k] * (double)xg[k];
                bdot += gdot * (double)smul;
            }
        } else if (scar_core_sci2d_is_twisted_e8(p->codec_mode) != 0 && ctx->x_rot_twist != NULL) {
            const int has_rot   = scar_core_sci2d_has_rot_sel_u16(p->codec_mode);
            const int is_joint  = (p->codec_mode == SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? 1 : 0;
            const int is_triple = (p->codec_mode == SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) ? 1 : 0;
            const uint16_t rot16 = has_rot ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
            const size_t p_stride = (size_t)(bpr << 6);
            const size_t cb_off   = (size_t)cb * 64u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                const size_t g_off = cb_off + (size_t)g * 8u;
                uint8_t c1 = cptr[g];
                uint8_t c2 = cptr[8u + g];
                uint32_t m2 = scar_core_e8_ms_unpack_octad((uint32_t)rot16, g);
                if (c1 != 0u) {
                    const float* e8v = ctx->e8_lut[c1];
                    const float* xg  = (is_joint && m2 > 0u)
                        ? (ctx->x_rot_twist + (size_t)(m2 - 1u) * p_stride + g_off)
                        : (xblk + (size_t)g * 8u);
                    for (uint32_t k = 0u; k < 8u; ++k) bdot += (double)e8v[k] * (double)xg[k];
                }
                if (c2 != 0u) {
                    const float* e8v = ctx->e8_lut[c2];
                    const float* xt2 = ctx->x_rot_twist + (size_t)m2 * p_stride + g_off;
                    double d2 = 0.0;
                    for (uint32_t k = 0u; k < 8u; ++k) d2 += (double)e8v[k] * (double)xt2[k];
                    bdot += (double)SCAR_TWISTED_E8_RHO1_F32 * d2;
                }
                if (is_triple) {
                    uint8_t c3 = cptr[16u + g];
                    if (c3 != 0u) {
                        const float* e8v = ctx->e8_lut[c3];
                        const float* xt3 = ctx->x_rot_twist + p_stride + g_off;
                        double d3 = 0.0;
                        for (uint32_t k = 0u; k < 8u; ++k) d3 += (double)e8v[k] * (double)xt3[k];
                        bdot += (double)SCAR_TWISTED_E8_RHO2_F32 * d3;
                    }
                }
            }
        } else if (scar_core_sci2d_is_e8h(p->codec_mode) != 0 ||
                   scar_core_sci2d_is_e8h10(p->codec_mode) != 0) {
            const int is_10b     = scar_core_sci2d_is_e8h10(p->codec_mode);
            const int is_holo4   = (p->codec_mode == SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
            const uint16_t aux16 = (is_holo4 || is_10b) ? scar_ld_u16(view->e8_shells_u16 + (size_t)blk * 2u) : 0u;
            const uint16_t* e8h_orbs = ctx->e8h_orbs;
            const uint32_t max_oi    = is_10b ? SCAR_E8H10_MAX_ORBIT : 255u;
            const size_t p_stride    = (size_t)(bpr << 6);
            const size_t cb_off      = (size_t)cb * 64u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint32_t oi = is_10b
                    ? scar_core_e8h10_unpack_oi((uint32_t)cptr[g], (uint32_t)aux16, g)
                    : (uint32_t)cptr[g];
                if (oi == 0u || oi > max_oi) continue;
                uint32_t h4 = scar_core_e8h_unpack_h4((uint32_t)cptr[8u + (g >> 1)], g);
                uint32_t rm = is_holo4 ? scar_core_e8_ms_unpack_octad((uint32_t)aux16, g) : 0u;
                const float* xg = (rm > 0u && ctx->x_rot_twist != NULL)
                    ? (ctx->x_rot_twist + (size_t)(rm - 1u) * p_stride + cb_off + (size_t)g * 8u)
                    : (xblk + (size_t)g * 8u);
                uint32_t pk = (uint32_t)e8h_orbs[oi];
                if (pk == 0xFFFFu) continue;
                uint32_t hm = scar_core_e8h_hamming84_mask(h4);
                double gd = 0.0;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    int s = scar_core_e8h10_digit_to_signed_i32((pk >> (k * 2u)) & 3u);
                    if (((hm >> k) & 1u) != 0u) s = -s;
                    gd += (double)s * (double)xg[k];
                }
                bdot += 0.5 * gd;
            }
        } else if (p->codec_mode == SCAR_SCI2D_CODEC_D4_VQ4) {
            /* SCAR_SCI2D_CODEC_D4_VQ4 */
            for (uint32_t g = 0u; g < 16u; ++g) {
                uint8_t code = cptr[g];
                if (code == 0u) continue;
                const float* d4v = ctx->d4_lut[code];
                const float* xg  = xblk + (size_t)g * 4u;
                bdot += (double)d4v[0] * (double)xg[0] + (double)d4v[1] * (double)xg[1]
                      + (double)d4v[2] * (double)xg[2] + (double)d4v[3] * (double)xg[3];
            }
        }
        uint32_t tile_id = cb / ctx->blks_per_tile;
        row_acc += scar_scale_pow2_f64(bdot * (double)bscale, (int)re2 + ctx->tile_e[tile_id]);
    }

    /* Optional low-rank scar in unrotated Ruiz-equilibrated space */
    if (p->scar_rank > 0u && ctx->z_scar != NULL) {
        double scar_sum = 0.0;
        if (!use_i4_scar) {
            uint32_t tb_stride = scar_ternary_row_bytes(p->scar_rank);
            const uint8_t* tb_row = view->tb_2bit + (size_t)r * (size_t)tb_stride;
            for (uint32_t k = 0u; k < p->scar_rank; ++k) {
                float tb_v = scar_core_unpack_ternary_elem(tb_row[k >> 2], k & 3u);
                if (tb_v != 0.0f) scar_sum += (double)tb_v * ctx->z_scar[k];
            }
        } else {
            /* INT4_SCAR: TB is transposed [scar_rank, rows] with co-located FP16 scales */
            uint64_t tb_bpr = ((uint64_t)rows + 63ULL) >> 6;
            uint64_t tb_sc_off = scar_core_int4_blk64_scales_off(p->scar_rank, rows);
            uint32_t rblk = r >> 6;
            uint32_t rsub = r & 63u;
            for (uint32_t k = 0u; k < p->scar_rank; ++k) {
                uint64_t blk_id = (uint64_t)k * tb_bpr + (uint64_t)rblk;
                uint16_t sc_h = scar_ld_u16(view->tb_2bit + (size_t)(tb_sc_off + blk_id * 2ULL));
                if (sc_h == 0u) continue;
                uint8_t pk = view->tb_2bit[(size_t)(blk_id * 32ULL + (uint64_t)(rsub >> 1))];
                int qv = scar_core_int4_unpack_nibble_i32((rsub & 1u) ? (uint32_t)(pk >> 4) : (uint32_t)(pk & 0x0Fu));
                if (qv != 0) {
                    scar_sum += (double)qv * (double)scar_f16_bits_to_f32(sc_h) * ctx->z_scar[k];
                }
            }
        }
        row_acc += scar_scale_pow2_f64(scar_sum, (int)re2 + ctx->z_e);
    }

    /* Optional additive COL_SPIKE_FP16 in unrotated Ruiz-equilibrated space (column-major [k * rows + r]) */
    if (p->num_col_spikes > 0u && ctx->sp_x_mant != NULL && ctx->sp_x_exp != NULL) {
        for (uint32_t k = 0u; k < p->num_col_spikes; ++k) {
            uint16_t vh = scar_ld_u16(view->col_spike_vals_f16 + ((size_t)k * (size_t)rows + (size_t)r) * 2u);
            if (vh == 0u) continue;
            double v = (double)scar_f16_bits_to_f32(vh);
            row_acc += scar_scale_pow2_f64(v * ctx->sp_x_mant[k], (int)re2 + ctx->sp_x_exp[k]);
        }
    }

    ctx->out_y[r] = scar_clamp_f64_to_f32(row_acc * (double)rm_q);
}

typedef struct {
    double*  x_mant;
    int*     x_exp;
    float*   x_rot;
    float*   x_rot_twist; /* [cap_twist_planes * cap_padded_cols] for Twisted-E8 / HOLO4_E8H orthogonal duality (NULL when 0) */
    int*     tile_e;
    double*  z_scar;
    double*  sp_m;
    int*     sp_e;
    uint32_t cap_padded_cols;
    uint32_t cap_twist_planes;
    uint32_t cap_tiles;
    uint32_t cap_scar_rank;
    uint32_t cap_col_spikes;
} Qw4CpuGemvScratch;

static void qw4_cpu_gemv_scratch_free(Qw4CpuGemvScratch* sc) {
    if (sc == NULL) return;
    free(sc->x_mant); free(sc->x_exp); free(sc->x_rot); free(sc->x_rot_twist); free(sc->tile_e);
    free(sc->z_scar); free(sc->sp_m); free(sc->sp_e);
    memset(sc, 0, sizeof(*sc));
}

static int qw4_cpu_block_gemv_with_scratch_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y,
    Qw4CpuGemvScratch* scratch_opt
) {
    if (view == NULL || in_x == NULL || out_y == NULL) return -1;
    ScarGpuBlockGemvParams p;
    if (scar_sci2d_build_block_gemv_params(view, &p) != 0) return -1;

    const uint32_t rows = p.rows;
    const uint32_t cols = p.cols;
    const uint32_t bpr  = p.blocks_per_row;
    const uint32_t padded_cols = bpr << 6;
    if (scar_byte_ranges_overlap(in_x, (size_t)cols * sizeof(float), out_y, (size_t)rows * sizeof(float))) {
        return -1;
    }

    const int use_fwht_w  = ((p.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1 : 0;
    const int use_i4_scar = ((p.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1 : 0;
    const uint32_t extra_planes = scar_core_sci2d_twisted_extra_planes(p.codec_mode);
    const uint32_t tile_w = scar_core_qw4_gemv_tile_w(p.subflags2d, p.fwht_width);
    if (tile_w == 0u || (padded_cols % tile_w) != 0u) return -1;
    const uint32_t n_tiles = padded_cols / tile_w;
    const uint32_t blks_per_tile = tile_w >> 6;

    double* x_mant      = NULL;
    int*    x_exp       = NULL;
    float*  x_rot       = NULL;
    float*  x_rot_twist = NULL;
    int*    tile_e      = NULL;
    double* z_scar      = NULL;
    double* sp_m        = NULL;
    int*    sp_e        = NULL;
    int owned = 0;

    size_t twist_bytes = 0u;
    if (extra_planes > 0u &&
        scar_checked_mul3_sz((size_t)extra_planes, (size_t)padded_cols, sizeof(float), &twist_bytes) != 0) {
        return -1;
    }

    if (scratch_opt != NULL) {
        if (padded_cols > scratch_opt->cap_padded_cols ||
            n_tiles > scratch_opt->cap_tiles ||
            p.scar_rank > scratch_opt->cap_scar_rank ||
            p.num_col_spikes > scratch_opt->cap_col_spikes ||
            (extra_planes > 0u && (extra_planes > scratch_opt->cap_twist_planes || scratch_opt->x_rot_twist == NULL))) {
            return -1;
        }
        x_mant      = scratch_opt->x_mant;
        x_exp       = scratch_opt->x_exp;
        x_rot       = scratch_opt->x_rot;
        x_rot_twist = (extra_planes > 0u) ? scratch_opt->x_rot_twist : NULL;
        tile_e      = scratch_opt->tile_e;
        z_scar      = (p.scar_rank > 0u) ? scratch_opt->z_scar : NULL;
        sp_m        = (p.num_col_spikes > 0u) ? scratch_opt->sp_m : NULL;
        sp_e        = (p.num_col_spikes > 0u) ? scratch_opt->sp_e : NULL;
        memset(x_mant, 0, (size_t)padded_cols * sizeof(double));
        memset(x_exp,  0, (size_t)padded_cols * sizeof(int));
        memset(x_rot,  0, (size_t)padded_cols * sizeof(float));
        if (x_rot_twist != NULL) {
            memset(x_rot_twist, 0, twist_bytes);
        }
        memset(tile_e, 0, (size_t)n_tiles * sizeof(int));
        if (z_scar != NULL) memset(z_scar, 0, (size_t)p.scar_rank * sizeof(double));
        if (sp_m != NULL)   memset(sp_m,   0, (size_t)p.num_col_spikes * sizeof(double));
        if (sp_e != NULL)   memset(sp_e,   0, (size_t)p.num_col_spikes * sizeof(int));
    } else {
        owned       = 1;
        x_mant      = (double*)calloc(padded_cols, sizeof(double));
        x_exp       = (int*)calloc(padded_cols, sizeof(int));
        x_rot       = (float*)calloc(padded_cols, sizeof(float));
        x_rot_twist = (extra_planes > 0u) ? (float*)calloc(1u, twist_bytes) : NULL;
        tile_e      = (int*)calloc(n_tiles, sizeof(int));
        z_scar      = (p.scar_rank > 0u) ? (double*)calloc(p.scar_rank, sizeof(double)) : NULL;
        sp_m        = (p.num_col_spikes > 0u) ? (double*)calloc(p.num_col_spikes, sizeof(double)) : NULL;
        sp_e        = (p.num_col_spikes > 0u) ? (int*)calloc(p.num_col_spikes, sizeof(int)) : NULL;
        if (!x_mant || !x_exp || !x_rot || (extra_planes > 0u && !x_rot_twist) || !tile_e ||
            (p.scar_rank > 0u && !z_scar) ||
            (p.num_col_spikes > 0u && (!sp_m || !sp_e))) {
            free(x_mant); free(x_exp); free(x_rot); free(x_rot_twist); free(tile_e);
            free(z_scar); free(sp_m); free(sp_e);
            return -1;
        }
    }

    int rc = -1;
    int z_e = SCAR_QW4_EMPTY_EXP_SENTINEL;
    for (uint32_t c = 0u; c < cols; ++c) {
        uint16_t cm_h = scar_ld_u16(view->col_m_f16 + (size_t)c * 2u);
        int16_t  ce2  = scar_ld_i16(view->col_exp2 + (size_t)c * 2u);
        float    cm_q = 1.0f;
        if (scar_decode_bilateral_equilibration_2e_f16(cm_h, ce2, &cm_q) != 0) goto cleanup;
        double xv = (double)scar_core_sanitize_f32(in_x[c]) * (double)cm_q;
        if (xv != 0.0 && scar_isfinite_f64(xv)) {
            int fe = 0;
            double fm = frexp(xv, &fe);
            x_mant[c] = fm;
            x_exp[c]  = fe + (int)ce2;
            if (x_exp[c] > z_e) z_e = x_exp[c];
        }
    }
    if (z_e == SCAR_QW4_EMPTY_EXP_SENTINEL) z_e = 0;

    /* Per-tile prescaling & exact 3-branch orthogonal adjoint transform */
    const float* sci_signs64 = scar_sci_get_default_signs64();
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        uint32_t c0 = t * tile_w;
        int te = SCAR_QW4_EMPTY_EXP_SENTINEL;
        for (uint32_t i = 0u; i < tile_w; ++i) {
            if (x_mant[c0 + i] != 0.0 && x_exp[c0 + i] > te) te = x_exp[c0 + i];
        }
        if (te == SCAR_QW4_EMPTY_EXP_SENTINEL) {
            tile_e[t] = 0;
            continue;
        }
        tile_e[t] = te;
        float* xtile = x_rot + c0;
        for (uint32_t i = 0u; i < tile_w; ++i) {
            if (x_mant[c0 + i] != 0.0) {
                xtile[i] = scar_clamp_f64_to_f32(scar_scale_pow2_f64(x_mant[c0 + i], x_exp[c0 + i] - te));
            }
        }
        if (use_fwht_w) {
            for (uint32_t i = 0u; i < tile_w; ++i) {
                xtile[i] *= scar_core_rademacher0_sign(i);
            }
            if (scar_fwht_wide_inplace_f32(xtile, tile_w) != 0) goto cleanup;
        } else if (p.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
            /* E8 / E8-MS / Twisted-E8 / D4: exact adjoint (H_64/8) * (D_sci64 * x_tile) */
            scar_simd_fwht64_batch_f32(xtile, 1u, sci_signs64);
        }
        if (extra_planes > 0u && x_rot_twist != NULL) {
            const uint32_t n_octs = tile_w >> 3;
            for (uint32_t pl = 0u; pl < extra_planes; ++pl) {
                float* dst_tile = x_rot_twist + (size_t)pl * (size_t)padded_cols + (size_t)c0;
                for (uint32_t oct = 0u; oct < n_octs; ++oct) {
                    float* dst8 = dst_tile + (size_t)oct * 8u;
                    memcpy(dst8, xtile + (size_t)oct * 8u, 8u * sizeof(float));
                    scar_core_twisted_e8_butterfly_inplace_f32(pl, 1, dst8);
                }
            }
        }
    }

    /* Precompute z[k] = gamma[k] * dot(TA[k, :], x_col) ONCE in O(r * cols) */
    if (p.scar_rank > 0u) {
        if (!use_i4_scar) {
            uint32_t ta_stride = scar_ternary_row_bytes(cols);
            for (uint32_t k = 0u; k < p.scar_rank; ++k) {
                float gk = scar_bits_to_f32(scar_ld_u32(view->gamma_ranks + (size_t)k * 4u));
                const uint8_t* ta_row = view->ta_2bit + (size_t)k * (size_t)ta_stride;
                double dot = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    if (x_mant[c] == 0.0) continue;
                    float tv = scar_core_unpack_ternary_elem(ta_row[c >> 2], c & 3u);
                    if (tv != 0.0f) {
                        dot += (double)tv * scar_scale_pow2_f64(x_mant[c], x_exp[c] - z_e);
                    }
                }
                z_scar[k] = (double)gk * dot;
            }
        } else {
            uint64_t ta_sc_off = scar_core_int4_blk64_scales_off(p.scar_rank, cols);
            for (uint32_t k = 0u; k < p.scar_rank; ++k) {
                float gk = scar_bits_to_f32(scar_ld_u32(view->gamma_ranks + (size_t)k * 4u));
                double dot = 0.0;
                for (uint32_t cb = 0u; cb < bpr; ++cb) {
                    uint64_t blk_id = (uint64_t)k * (uint64_t)bpr + (uint64_t)cb;
                    uint16_t sc_h = scar_ld_u16(view->ta_2bit + (size_t)(ta_sc_off + blk_id * 2ULL));
                    if (sc_h == 0u) continue;
                    double sc = (double)scar_f16_bits_to_f32(sc_h);
                    const uint8_t* bp = view->ta_2bit + (size_t)(blk_id * 32ULL);
                    uint32_t c0 = cb << 6;
                    uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
                    double bdot = 0.0;
                    for (uint32_t i = 0u; i < valid; ++i) {
                        uint32_t c = c0 + i;
                        if (x_mant[c] == 0.0) continue;
                        uint8_t pk = bp[i >> 1];
                        int qv = scar_core_int4_unpack_nibble_i32((i & 1u) ? (uint32_t)(pk >> 4) : (uint32_t)(pk & 0x0Fu));
                        if (qv != 0) {
                            bdot += (double)qv * scar_scale_pow2_f64(x_mant[c], x_exp[c] - z_e);
                        }
                    }
                    dot += bdot * sc;
                }
                z_scar[k] = (double)gk * dot;
            }
        }
    }

    /* Gather COL_SPIKE_FP16 input columns ONCE */
    if (p.num_col_spikes > 0u) {
        for (uint32_t k = 0u; k < p.num_col_spikes; ++k) {
            uint32_t cid = scar_ld_u32(view->col_spike_ids + (size_t)k * 4u);
            if (cid >= cols) goto cleanup;
            sp_m[k] = x_mant[cid];
            sp_e[k] = x_exp[cid];
        }
    }

    scar_ensure_global_luts();
    Qw4GemvRowCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.view          = view;
    ctx.p             = p;
    ctx.x_rot         = x_rot;
    ctx.x_rot_twist   = x_rot_twist;
    ctx.tile_e        = tile_e;
    ctx.blks_per_tile = blks_per_tile;
    ctx.z_scar        = z_scar;
    ctx.z_e           = z_e;
    ctx.sp_x_mant     = sp_m;
    ctx.sp_x_exp      = sp_e;
    ctx.e8_lut        = scar_get_canonical_e8_lut();
    ctx.e8h_orbs      = (scar_core_sci2d_is_e8h10(p.codec_mode) != 0)
        ? scar_get_canonical_e8h10_orbits_u16()
        : scar_get_canonical_e8h_orbits_u16();
    ctx.d4_lut        = scar_sci_get_default_d4_lut();
    ctx.out_y         = out_y;
    scar_parallel_chunks_run((size_t)rows, 256u, qw4_block_gemv_row_worker, &ctx);
    rc = 0;

cleanup:
    if (owned) {
        free(x_mant); free(x_exp); free(x_rot); free(x_rot_twist); free(tile_e);
        free(z_scar); free(sp_m); free(sp_e);
    }
    return rc;
}

int scar_qw4_cpu_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
) {
    return qw4_cpu_block_gemv_with_scratch_f32(view, in_x, out_y, NULL);
}

/* ============================================================================
 * 3. Internal Layer Structures & Strictly O(1) Persistent State
 * ============================================================================ */

typedef struct {
    int             present;
    int             is_raw_f16;
    ScarBlockViewV6 view;
    const uint8_t*  raw_ptr;
    uint32_t        rows;
    uint32_t        cols;
} Qw4MatSlot;

typedef struct {
    int            present;
    const uint8_t* ptr;
    uint32_t       rows;
    uint32_t       cols;
} Qw4RawSlot;

typedef struct {
    int             present;
    uint32_t        num_experts;
    uint32_t        has_shared;
    uint32_t        moe_inter;
    uint32_t        sh_inter;
    Qw4MatSlot*     routed_gate_up; /* [num_experts] */
    Qw4MatSlot*     routed_down;    /* [num_experts] */
    Qw4MatSlot      shared[3];      /* 0=gate, 1=up, 2=down */
} Qw4CpuMoeSlab;

typedef struct {
    int          has_deltanet;
    int          has_scache;
    int          has_hc;
    int          has_ple;
    int          has_moe;
    uint32_t     hc_lowrank;

    /* Norms & Hyper-Connections (down/up accept RAW_FP16 or SC2D_BLOB) */
    Qw4RawSlot   input_norm;
    Qw4RawSlot   post_attn_norm;
    Qw4RawSlot   hc_attn_norm, hc_attn_inject;
    Qw4MatSlot   hc_attn_down, hc_attn_up;
    Qw4RawSlot   hc_mlp_norm,  hc_mlp_inject;
    Qw4MatSlot   hc_mlp_down,  hc_mlp_up;

    /* DeltaNet */
    Qw4MatSlot   dn_in_qkv, dn_in_z, dn_in_a, dn_in_b, dn_out_proj;
    Qw4RawSlot   dn_conv1d, dn_a_log, dn_dt_bias, dn_norm;
    uint32_t     dn_num_k_heads, dn_num_v_heads, dn_k_dim, dn_v_dim, dn_conv_k, dn_qkv_total;

    /* Transplanted QSA -> Sovereign Native GQA SCache MH O(1) */
    Qw4MatSlot   qsa_q, qsa_k, qsa_v, qsa_o;
    Qw4RawSlot   qsa_q_norm, qsa_k_norm;
    uint32_t     qsa_o_in, qsa_kv_out, qsa_has_gate;
    uint32_t     qsa_hd, qsa_n_q, qsa_n_kv, qsa_sub_d, qsa_h_kv_sub;

    /* MoE */
    Qw4RawSlot   moe_gate, moe_shared_gate;
    Qw4CpuMoeSlab moe_slab;

    /* PLE / Engram (Layer 1) */
    Qw4MatSlot   ple_key_proj, ple_value_proj;
    Qw4RawSlot   ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    uint32_t     ple_conv_k;
    uint32_t     ple_conv_dil;
    uint32_t     ple_conv_ring_len;

    /* Strictly O(1) Per-Layer Persistent State */
    float*       dn_conv_ring;    /* [dn_conv_k * dn_qkv_total] */
    uint32_t     dn_conv_pos;
    float*       dn_state_s;      /* [dn_num_v_heads * dn_k_dim * dn_v_dim] */

    float*       sc_w_fast;         /* [qsa_h_kv_sub * qsa_sub_d * qsa_sub_d] */
    float*       sc_ring_k;         /* [ring_len * qsa_kv_out] when !ring_fp16 */
    float*       sc_ring_v;         /* [ring_len * qsa_kv_out] when !ring_fp16 */
    uint16_t*    sc_ring_k_f16;     /* [ring_len * qsa_kv_out] when ring_fp16 (Law-8 safe) */
    uint16_t*    sc_ring_v_f16;     /* [ring_len * qsa_kv_out] when ring_fp16 (Law-8 safe) */
    uint32_t*    sc_ring_attn_q15;  /* [qsa_n_kv * ring_len] deterministic Q15 attention integral */
    uint32_t*    sc_ring_birth;     /* [ring_len] global birth step_idx when num_ring_banks >= 2 (else NULL) */
    uint32_t*    sc_ring_tag;       /* [ring_len] ArtifactRing tag when HAS_RING_TAG (else NULL) */
    uint32_t*    sc_ring_kv_exp;    /* [qsa_n_kv * ring_len] packed (k_exp,v_exp) when ring_fp16 (else NULL) */
    uint32_t*    sc_bank_state;     /* [4 * num_ring_banks] (rpos,rval,wc,0) when num_ring_banks >= 2 (else NULL) */
    float*       sc_sink_k;         /* [sink_len * qsa_kv_out] (NULL when sink_len == 0) */
    float*       sc_sink_v;         /* [sink_len * qsa_kv_out] (NULL when sink_len == 0) */
    uint32_t     sc_sink_count;     /* [0..sink_len] pinned attention sinks populated on eviction */
    uint32_t     sc_ring_pos;
    uint32_t     sc_ring_valid;
    uint32_t     sc_evicted;        /* 0 until first non-sink eviction drains into W_fast */
    float*       sc_biorth_k;       /* [qsa_n_kv * biorth_slots * qsa_hd] unit SO(2)-rotated keys when !biorth_fp16 */
    uint16_t*    sc_biorth_k_f16;   /* [qsa_n_kv * biorth_slots * qsa_hd] when biorth_fp16 (Law-8 safe) */
    uint32_t*    sc_biorth_knorm;   /* [qsa_n_kv * biorth_slots] packed 2^E norm (Wave 2H-1) */
    uint32_t*    sc_biorth_kv_exp;  /* [qsa_n_kv * biorth_slots] packed (k_exp,v_exp) when biorth_fp16 (else NULL) */
    float*       sc_biorth_v;       /* [qsa_n_kv * biorth_slots * qsa_hd] exact values when !biorth_fp16 */
    uint16_t*    sc_biorth_v_f16;   /* [qsa_n_kv * biorth_slots * qsa_hd] when biorth_fp16 (Law-8 safe) */
    float*       sc_biorth_ginv;    /* [qsa_n_kv * kb * b_sub * b_sub] persistent G^{-1} (Wave 2H-1) */
    uint8_t*     sc_biorth_ginv_valid; /* [qsa_n_kv * kb] G^{-1} validity flags */
    float*       sc_biorth_sal;     /* [qsa_n_kv * biorth_slots] structural salience */
    uint32_t*    sc_biorth_birth;   /* [qsa_n_kv * biorth_slots] birth step_idx */
    float*       sc_biorth_u_loo;   /* [qsa_n_kv * biorth_slots] exact ridge LOO uniqueness */
    uint32_t*    sc_biorth_attn_q15;/* [qsa_n_kv * biorth_slots] per-step Q15 hit accumulator */
    uint32_t*    sc_biorth_count;   /* [qsa_n_kv] independent slot count per KV head */
    float*       sc_span_ema;       /* [qsa_n_kv] causal FIR span momentum per KV head */
    float*       sc_drain_buf;      /* [qsa_n_kv * SCAR_QW4_RRR_DRAIN_RING_CAP * (2*qsa_hd + 2)] anchor-only RRR drain ring */
    uint32_t*    sc_drain_meta;     /* [qsa_n_kv] per-KV-head saturating count in [0..SCAR_QW4_RRR_DRAIN_RING_CAP] */
    float*       sc_hier_balls;     /* [qsa_n_kv * n_blk * (qsa_hd + 4)] Stage 2D-4 transient MasterCtrlRing balls */

    float*       ple_conv_ring;   /* [ple_conv_ring_len * ple_proj_rows] */
    uint32_t     ple_conv_pos;
} Qw4CpuLayer;

struct ScarQw4CpuEngine {
    ScarQw4EngineConfig cfg;
    ScarQw4ModelInfo    info;

    ScarMmapView        qw4_mm;
    ScarQw4View         qw4_view;

    int                 has_engram;
    ScarEngramReader    eng_reader;

    int                 has_bpe;
    ScarMmapView        bpe_mm;
    ScarBpeView         bpe_view;

    int                 has_uscar;
    ScarMmapView        uscar_mm;
    uint32_t            uscar_anchor_layer; /* UINT32_MAX if no SCache layers */
    uint32_t            uscar_drain_rr_idx; /* Round-robin drain hash slot [0..SCAR_QW4_RRR_DRAIN_RING_HASHES-1] */
    /* Transient Online-RRR packed capture buffer (NULL outside scar_qw4_cpu_uscar_remember_tokens) */
    float*              cap_rows;
    uint32_t            cap_max_obs;
    uint32_t            cap_cur_obs;
    /* Transient empirical calibration FP64 accumulators (NULL outside scar_qw4_cpu_collect_calib_stats; 0 B in state_bytes) */
    double*             cal_gu_sq;
    double*             cal_exp_mass;
    uint32_t            cap_stride_tokens;
    uint32_t            cap_step_counter;

    /* Root tensors */
    Qw4MatSlot          embed_tokens;
    Qw4RawSlot          final_norm;
    Qw4RawSlot          final_hc_norm;
    Qw4MatSlot          final_hc_down;
    Qw4MatSlot          final_hc_up;
    int                 has_final_hc;
    uint32_t            final_hc_lowrank;
    Qw4MatSlot          lm_head;

    Qw4CpuLayer*        layers;

    /* Persistent O(1) global state */
    uint64_t            init_state_bytes;
    uint64_t            cur_state_bytes;
    uint64_t            step_idx;
    uint32_t            recent_tokens[SCAR_QW4_RECENT_RING_CAP];
    uint32_t            recent_len;
    uint32_t            recent_pos;
    uint32_t            ple_tok_hist[3];
    uint32_t            bank_write_tags[SCAR_QW4_MAX_RING_BANKS]; /* Wave 2D-2 per-bank ArtifactRing active write_tag */

    /* Pre-allocated scratch (zero per-token malloc!) */
    float               hc_inj[4];    /* dedicated per-sublayer HC injection weights */
    float*              h_state;      /* [hc_count * d_model] */
    float*              h_tmp;        /* [hc_count * d_model] */
    float*              x_in;         /* [d_model] */
    float*              x_norm;       /* [d_model] */
    float*              sub_out;      /* [d_model] */
    float*              work_a;       /* [max_work] */
    float*              work_b;       /* [max_work] */
    float*              work_c;       /* [max_work] */
    float*              work_d;       /* [max_work] */
    float*              logits_buf;   /* [vocab_size] */
    float*              probs_buf;    /* [vocab_size] */
    float*              uscar_tmp;    /* [d_model] */
    float*              sc_work;         /* [d_model + 5*max_sc_kv_out + max_sc_hd + max_sc_n_kv] (zero per-token malloc!) */
    double*             sc_chol_gram;    /* [SCAR_QW4_MAX_BIORTH_SLOTS^2] heap Cholesky workspace (zero stack overflow!) */
    double*             sc_chol_rhs;     /* [SCAR_QW4_MAX_BIORTH_SLOTS] */
    double*             sc_chol_sol;     /* [SCAR_QW4_MAX_BIORTH_SLOTS] */
    float*              sc_joint_scores; /* [SCAR_QW4_MAX_JOINT_SLOTS] */
    float*              sc_joint_probs;  /* [SCAR_QW4_MAX_JOINT_SLOTS] */
    float*              dn_q_scratch;    /* [max_dn_kd] pre-allocated DeltaNet Q scratch (zero per-token malloc!) */
    float*              dn_k_scratch;    /* [max_dn_kd] pre-allocated DeltaNet K scratch (zero per-token malloc!) */
    Qw4CpuGemvScratch   gemv_scratch; /* pre-allocated Block-GEMV scratch (zero per-token malloc!) */
    uint32_t            max_work;
    uint32_t            max_dn_kd;
};

/* ============================================================================
 * 4. Strict Fail-Closed Loader & Deep Validation
 * ============================================================================ */

static int qw4_validate_raw_bytes(const ScarQw4View* qv, const ScarQw4TensorDescV1* td, uint32_t elem_bytes, Qw4RawSlot* dst) {
    if (dst->present) return -1; /* duplicate */
    uint32_t exp_kind = (elem_bytes == 4u) ? SCAR_QW4_TKIND_RAW_FP32
                      : ((elem_bytes == 2u) ? SCAR_QW4_TKIND_RAW_FP16 : SCAR_QW4_TKIND_RAW_I64);
    if (td->kind != exp_kind || !scar_u64_fits_size_t(td->byte_len)) return -1;
    const uint8_t* p = qv->base_ptr + (size_t)td->byte_offset;
    if (scar_qw4_validate_raw_tensor_bytes(p, (size_t)td->byte_len, td->rows, td->cols, td->kind) != 0) {
        return -1;
    }
    dst->present = 1;
    dst->ptr     = p;
    dst->rows    = td->rows;
    dst->cols    = td->cols;
    return 0;
}

static void qw4_track_gemv_caps(
    const Qw4MatSlot* slot,
    uint32_t* io_padded_cols,
    uint32_t* io_tiles,
    uint32_t* io_scar_rank,
    uint32_t* io_col_spikes,
    uint32_t* io_twist_planes
) {
    if (slot == NULL || !slot->present || slot->is_raw_f16) return;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(&slot->view, &gp) != 0) return;
    uint32_t pc = gp.blocks_per_row << 6;
    if (pc > *io_padded_cols) *io_padded_cols = pc;
    uint32_t nt = scar_core_qw4_gemv_num_tiles(gp.blocks_per_row, gp.subflags2d, gp.fwht_width);
    if (nt == 0u) nt = gp.blocks_per_row;
    if (nt > *io_tiles) *io_tiles = nt;
    if (gp.scar_rank > *io_scar_rank) *io_scar_rank = gp.scar_rank;
    if (gp.num_col_spikes > *io_col_spikes) *io_col_spikes = gp.num_col_spikes;
    uint32_t tp = scar_core_sci2d_twisted_extra_planes(gp.codec_mode);
    if (tp > *io_twist_planes) *io_twist_planes = tp;
}

static int qw4_bind_mat_blob(const uint8_t* blob, size_t len, uint32_t exp_rows, uint32_t exp_cols, int verify_crc, Qw4MatSlot* dst) {
    if (dst == NULL || dst->present) return -1;
    if (scar_block_view_v6_bind(blob, len, verify_crc, &dst->view) != 0) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_sci2d_build_block_gemv_params(&dst->view, &gp) != 0) return -1;
    if (exp_rows > 0u && dst->view.rows != exp_rows) return -1;
    if (exp_cols > 0u && dst->view.cols != exp_cols) return -1;
    dst->present    = 1;
    dst->is_raw_f16 = 0;
    dst->raw_ptr    = NULL;
    dst->rows       = dst->view.rows;
    dst->cols       = dst->view.cols;
    return 0;
}

/* Single-source dual SC2D_BLOB | RAW_FP16 matrix slot binder (RAW_FP16 restricted strictly to scar_qw4_sub_allows_raw_f16_mat). */
static int qw4_bind_mat_or_raw_f16(
    const ScarQw4View* qv,
    const ScarQw4TensorDescV1* td,
    uint32_t exp_rows,
    uint32_t exp_cols,
    int verify_crc,
    Qw4MatSlot* dst
) {
    if (qv == NULL || td == NULL || dst == NULL || dst->present) return -1;
    if (td->rows == 0u || td->cols == 0u) return -1;
    if (exp_rows > 0u && td->rows != exp_rows) return -1;
    if (exp_cols > 0u && td->cols != exp_cols) return -1;
    if (td->kind == SCAR_QW4_TKIND_SC2D_BLOB) {
        const uint8_t* p = qv->base_ptr + (size_t)td->byte_offset;
        return qw4_bind_mat_blob(p, (size_t)td->byte_len, td->rows, td->cols, verify_crc, dst);
    }
    if (td->kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td->sub_id)) {
        Qw4RawSlot tmp;
        memset(&tmp, 0, sizeof(tmp));
        if (qw4_validate_raw_bytes(qv, td, 2u, &tmp) != 0) return -1;
        memset(&dst->view, 0, sizeof(dst->view));
        dst->present    = 1;
        dst->is_raw_f16 = 1;
        dst->raw_ptr    = tmp.ptr;
        dst->rows       = tmp.rows;
        dst->cols       = tmp.cols;
        return 0;
    }
    return -1;
}

/* Single-source matrix-vector dispatcher supporting both SC2D_BLOB and RAW_FP16 Qw4MatSlot (aliasing-safe). */
static int qw4_mat_gemv_f32(
    const Qw4MatSlot* slot,
    const float* in_x,
    float* out_y,
    Qw4CpuGemvScratch* scratch
) {
    if (slot == NULL || !slot->present || in_x == NULL || out_y == NULL) return -1;
    if (slot->is_raw_f16) {
        size_t x_bytes = 0u, y_bytes = 0u;
        if (slot->raw_ptr == NULL ||
            scar_checked_mul_sz((size_t)slot->cols, sizeof(float), &x_bytes) != 0 ||
            scar_checked_mul_sz((size_t)slot->rows, sizeof(float), &y_bytes) != 0 ||
            scar_byte_ranges_overlap(in_x, x_bytes, out_y, y_bytes)) {
            return -1;
        }
        scar_qw4_raw_f16_matvec(slot->raw_ptr, slot->rows, slot->cols, in_x, out_y);
        return 0;
    }
    return qw4_cpu_block_gemv_with_scratch_f32(&slot->view, in_x, out_y, scratch);
}

static int qw4_bind_moe_slab_cpu(
    const uint8_t* slab_ptr,
    size_t slab_len,
    uint32_t d_model,
    uint32_t expected_E,
    int verify_crc,
    Qw4CpuMoeSlab* out_slab
) {
    if (out_slab->present) return -1;
    ScarMoeSlabHeaderV1 sh;
    if (scar_qw4_validate_moe_slab(slab_ptr, slab_len, &sh) != 0) return -1;
    if (sh.num_experts != expected_E || expected_E == 0u || expected_E > SCAR_QW4_MAX_EXPERTS) return -1;

    out_slab->routed_gate_up = (Qw4MatSlot*)calloc(expected_E, sizeof(Qw4MatSlot));
    out_slab->routed_down    = (Qw4MatSlot*)calloc(expected_E, sizeof(Qw4MatSlot));
    if (!out_slab->routed_gate_up || !out_slab->routed_down) {
        free(out_slab->routed_gate_up); free(out_slab->routed_down);
        out_slab->routed_gate_up = out_slab->routed_down = NULL;
        return -1;
    }

    const uint8_t* ep = slab_ptr + sh.entries_offset;
    uint32_t moe_inter = 0u, sh_inter = 0u;
    for (uint32_t i = 0u; i < sh.num_entries; ++i) {
        ScarMoeExpertEntry ent;
        memcpy(&ent, ep + (size_t)i * sizeof(ent), sizeof(ent));
        const uint8_t* bptr = slab_ptr + ent.rel_offset;
        if (ent.proj_kind == 0u || ent.proj_kind == 1u) {
            if (ent.expert_id >= expected_E) goto fail;
            Qw4MatSlot* dst_m = (ent.proj_kind == 0u)
                ? &out_slab->routed_gate_up[ent.expert_id]
                : &out_slab->routed_down[ent.expert_id];
            if (dst_m->present) goto fail;
            uint32_t exp_r = (ent.proj_kind == 0u) ? 0u : d_model;
            uint32_t exp_c = (ent.proj_kind == 0u) ? d_model : 0u;
            if (qw4_bind_mat_blob(bptr, ent.byte_len, exp_r, exp_c, verify_crc, dst_m) != 0 ||
                scar_qw4_validate_routed_expert_proj_dims(ent.proj_kind, dst_m->rows, dst_m->cols, d_model, &moe_inter) != 0) {
                goto fail;
            }
        } else if (ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
            if (!sh.has_shared || ent.expert_id != expected_E) goto fail;
            uint32_t si = ent.proj_kind - 2u;
            if (out_slab->shared[si].present) goto fail;
            if (scar_qw4_validate_shared_expert_blob(
                    bptr, ent.byte_len, ent.proj_kind, d_model, verify_crc,
                    &sh_inter, &out_slab->shared[si].view, NULL) != 0) {
                goto fail;
            }
            out_slab->shared[si].present    = 1;
            out_slab->shared[si].is_raw_f16 = 0;
            out_slab->shared[si].raw_ptr    = NULL;
            out_slab->shared[si].rows       = out_slab->shared[si].view.rows;
            out_slab->shared[si].cols       = out_slab->shared[si].view.cols;
        } else {
            goto fail;
        }
    }
    if (moe_inter == 0u) goto fail;
    for (uint32_t e = 0u; e < expected_E; ++e) {
        if (!out_slab->routed_gate_up[e].present || !out_slab->routed_down[e].present ||
            out_slab->routed_gate_up[e].rows != moe_inter * 2u ||
            out_slab->routed_down[e].cols != moe_inter) {
            goto fail;
        }
    }
    if (sh.has_shared) {
        if (!out_slab->shared[0].present || !out_slab->shared[1].present || !out_slab->shared[2].present ||
            sh_inter == 0u || out_slab->shared[0].rows != sh_inter ||
            out_slab->shared[1].rows != sh_inter || out_slab->shared[2].cols != sh_inter) {
            goto fail;
        }
    }
    out_slab->present     = 1;
    out_slab->num_experts = expected_E;
    out_slab->has_shared  = sh.has_shared;
    out_slab->moe_inter   = moe_inter;
    out_slab->sh_inter    = sh_inter;
    return 0;

fail:
    free(out_slab->routed_gate_up);
    free(out_slab->routed_down);
    memset(out_slab, 0, sizeof(*out_slab));
    return -1;
}

void scar_qw4_cpu_close(ScarQw4CpuEngine* eng) {
    if (eng == NULL) return;
    if (eng->layers != NULL) {
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4CpuLayer* ly = &eng->layers[l];
            free(ly->moe_slab.routed_gate_up);
            free(ly->moe_slab.routed_down);
            free(ly->dn_conv_ring);
            free(ly->dn_state_s);
            free(ly->sc_w_fast);
            free(ly->sc_ring_k);
            free(ly->sc_ring_v);
            free(ly->sc_ring_k_f16);
            free(ly->sc_ring_v_f16);
            free(ly->sc_ring_attn_q15);
            free(ly->sc_ring_birth);
            free(ly->sc_ring_tag);
            free(ly->sc_ring_kv_exp);
            free(ly->sc_bank_state);
            free(ly->sc_sink_k);
            free(ly->sc_sink_v);
            free(ly->sc_biorth_k);
            free(ly->sc_biorth_k_f16);
            free(ly->sc_biorth_knorm);
            free(ly->sc_biorth_kv_exp);
            free(ly->sc_biorth_v);
            free(ly->sc_biorth_v_f16);
            free(ly->sc_biorth_ginv);
            free(ly->sc_biorth_ginv_valid);
            free(ly->sc_biorth_sal);
            free(ly->sc_biorth_birth);
            free(ly->sc_biorth_u_loo);
            free(ly->sc_biorth_attn_q15);
            free(ly->sc_biorth_count);
            free(ly->sc_span_ema);
            free(ly->sc_drain_buf);
            free(ly->sc_drain_meta);
            free(ly->sc_hier_balls);
            free(ly->ple_conv_ring);
        }
        free(eng->layers);
    }
    free(eng->h_state); free(eng->h_tmp);
    free(eng->x_in); free(eng->x_norm); free(eng->sub_out);
    free(eng->work_a); free(eng->work_b); free(eng->work_c); free(eng->work_d);
    free(eng->logits_buf); free(eng->probs_buf); free(eng->uscar_tmp); free(eng->sc_work);
    free(eng->sc_chol_gram); free(eng->sc_chol_rhs); free(eng->sc_chol_sol);
    free(eng->sc_joint_scores); free(eng->sc_joint_probs);
    free(eng->dn_q_scratch); free(eng->dn_k_scratch);
    qw4_cpu_gemv_scratch_free(&eng->gemv_scratch);
    scar_mmap_close(&eng->uscar_mm);
    scar_mmap_close(&eng->bpe_mm);
    scar_engram_reader_close(&eng->eng_reader);
    scar_mmap_close(&eng->qw4_mm);
    free(eng);
}

int scar_qw4_cpu_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4CpuEngine** out_eng
) {
    if (qw4_path == NULL || out_eng == NULL) return -1;
    *out_eng = NULL;

    ScarQw4EngineConfig cfg;
    if (scar_qw4_validate_engine_config(cfg_opt, &cfg) != 0) return -1;

    ScarQw4CpuEngine* eng = (ScarQw4CpuEngine*)calloc(1u, sizeof(ScarQw4CpuEngine));
    if (eng == NULL) return -1;
    eng->cfg = cfg;
    scar_mmap_view_init(&eng->qw4_mm);
    scar_engram_reader_init(&eng->eng_reader);
    scar_mmap_view_init(&eng->bpe_mm);
    scar_mmap_view_init(&eng->uscar_mm);

    if (scar_mmap_open(qw4_path, 0, &eng->qw4_mm) != 0) goto fail;
    if (scar_qw4_view_bind((const uint8_t*)eng->qw4_mm.base_ptr, eng->qw4_mm.byte_len,
                           cfg.verify_crc ? 1 : 0, &eng->qw4_view) != 0) {
        goto fail;
    }
    const ScarQw4HeaderV1* h = &eng->qw4_view.hdr;
    if (h->d_model < 64u || (h->d_model & 63u) != 0u || h->num_layers == 0u || h->vocab_size == 0u) goto fail;

    scar_qw4_init_model_info_base(&eng->info, h, &cfg);

    /* Optional SCARENG1 (unified O(1) ScarEngramReader: mmap <= 64 MiB, 32 MiB F_NOCACHE 4-way cache > 64 MiB) */
    if (engram_path_opt != NULL && engram_path_opt[0] != '\0') {
        if (scar_engram_reader_open(engram_path_opt, cfg.verify_crc ? 1 : 0, &eng->eng_reader) != 0) {
            goto fail;
        }
        eng->has_engram = 1;
        eng->info.has_engram = 1u;
    }

    /* Optional SCARBPE1 */
    if (bpe_path_opt != NULL && bpe_path_opt[0] != '\0') {
        if (scar_mmap_open(bpe_path_opt, 0, &eng->bpe_mm) != 0) goto fail;
        if (scar_bpe_view_bind((const uint8_t*)eng->bpe_mm.base_ptr, eng->bpe_mm.byte_len,
                               cfg.verify_crc ? 1 : 0, &eng->bpe_view) != 0) {
            goto fail;
        }
        if (eng->bpe_view.hdr.vocab_size != h->vocab_size) goto fail;
        eng->has_bpe = 1;
    }

    /* Optional .uscar v2 (opened RW for live < 1 ms GDPR 0x00 surgical wipe!) */
    if (uscar_path_opt != NULL && uscar_path_opt[0] != '\0') {
        if (scar_mmap_open(uscar_path_opt, 1, &eng->uscar_mm) != 0) goto fail;
        if (uscar_v2_verify_full_bytes((const uint8_t*)eng->uscar_mm.base_ptr, eng->uscar_mm.byte_len) != 0) goto fail;
        UScarHeaderV2 uh;
        if (eng->uscar_mm.byte_len < sizeof(UScarHeaderV2)) goto fail;
        memcpy(&uh, eng->uscar_mm.base_ptr, sizeof(UScarHeaderV2));
        if (uh.d_world != h->d_model || uh.d_bus != h->d_model) goto fail;
        eng->has_uscar = 1;
        eng->info.has_uscar = 1u;
    }

    eng->layers = (Qw4CpuLayer*)calloc(h->num_layers, sizeof(Qw4CpuLayer));
    if (eng->layers == NULL) goto fail;

    /* Bind & deeply validate every descriptor in SCARQW41 */
    const int vc = cfg.verify_crc ? 1 : 0;
    for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
        ScarQw4TensorDescV1 td;
        if (scar_qw4_view_get_desc(&eng->qw4_view, i, &td) != 0) goto fail;
        if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
        const uint8_t* p = eng->qw4_view.base_ptr + (size_t)td.byte_offset;
        size_t blen = (size_t)td.byte_len;

        if (td.layer_idx == 0xFFFFFFFFu) {
            if (td.sub_id == SCAR_QW4_SUB_EMBED_TOKENS) {
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, h->vocab_size, h->d_model, vc, &eng->embed_tokens) != 0) goto fail;
            } else if (td.sub_id == SCAR_QW4_SUB_FINAL_NORM) {
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &eng->final_norm) != 0) goto fail;
            } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_NORM) {
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &eng->final_hc_norm) != 0) goto fail;
            } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_DOWN) {
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &eng->final_hc_down) != 0) goto fail;
            } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_UP) {
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &eng->final_hc_up) != 0) goto fail;
            } else if (td.sub_id == SCAR_QW4_SUB_LM_HEAD) {
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, h->vocab_size, h->d_model, vc, &eng->lm_head) != 0) goto fail;
            } else {
                goto fail;
            }
            continue;
        }
        if (td.layer_idx >= h->num_layers) goto fail;
        Qw4CpuLayer* ly = &eng->layers[td.layer_idx];
        switch (td.sub_id) {
            case SCAR_QW4_SUB_INPUT_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->input_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_POST_ATTN_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->post_attn_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_ATTN_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->hc_attn_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_ATTN_DOWN:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &ly->hc_attn_down) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_ATTN_UP:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &ly->hc_attn_up) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_ATTN_INJECT:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->hc_attn_inject) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_MLP_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->hc_mlp_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_MLP_DOWN:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &ly->hc_mlp_down) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_MLP_UP:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, 0u, vc, &ly->hc_mlp_up) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_HC_MLP_INJECT:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->hc_mlp_inject) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_IN_QKV:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows == 0u || td.cols != h->d_model ||
                    qw4_bind_mat_blob(p, blen, td.rows, h->d_model, vc, &ly->dn_in_qkv) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_IN_Z:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows == 0u || td.cols != h->d_model ||
                    qw4_bind_mat_blob(p, blen, td.rows, h->d_model, vc, &ly->dn_in_z) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_IN_A:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, h->d_model, vc, &ly->dn_in_a) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_IN_B:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, h->d_model, vc, &ly->dn_in_b) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_CONV1D:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->dn_conv1d) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_A_LOG:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->dn_a_log) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_DT_BIAS:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->dn_dt_bias) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->dn_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_DN_OUT_PROJ:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows != h->d_model || td.cols == 0u ||
                    qw4_bind_mat_blob(p, blen, h->d_model, td.cols, vc, &ly->dn_out_proj) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_Q_PROJ:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows == 0u || td.cols != h->d_model ||
                    qw4_bind_mat_blob(p, blen, td.rows, h->d_model, vc, &ly->qsa_q) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_K_PROJ:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, h->d_model, vc, &ly->qsa_k) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_V_PROJ:
                if (qw4_bind_mat_or_raw_f16(&eng->qw4_view, &td, 0u, h->d_model, vc, &ly->qsa_v) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_O_PROJ:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows != h->d_model || td.cols == 0u ||
                    qw4_bind_mat_blob(p, blen, h->d_model, td.cols, vc, &ly->qsa_o) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_Q_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->qsa_q_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_QSA_K_NORM:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->qsa_k_norm) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_MOE_GATE:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || td.rows != h->num_experts || td.cols != h->d_model ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->moe_gate) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_MOE_SHARED_GATE:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                    !((td.rows == 1u && td.cols == h->d_model) || (td.rows == h->d_model && td.cols == 1u)) ||
                    qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->moe_shared_gate) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_MOE_SLAB:
                if (td.kind != SCAR_QW4_TKIND_LAYER_MOE_SLAB ||
                    qw4_bind_moe_slab_cpu(p, blen, h->d_model, h->num_experts, vc, &ly->moe_slab) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_KEY_PROJ:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows == 0u || td.cols == 0u ||
                    qw4_bind_mat_blob(p, blen, td.rows, td.cols, vc, &ly->ple_key_proj) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_VALUE_PROJ:
                if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.rows != h->d_model || td.cols == 0u ||
                    qw4_bind_mat_blob(p, blen, td.rows, td.cols, vc, &ly->ple_value_proj) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_CONV1D:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || qw4_validate_raw_bytes(&eng->qw4_view, &td, 2u, &ly->ple_conv1d) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_NORM_KEY:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->ple_norm_key) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_NORM_QUERY:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->ple_norm_query) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_NORM_CONV:
                if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u || qw4_validate_raw_bytes(&eng->qw4_view, &td, 4u, &ly->ple_norm_conv) != 0) goto fail;
                break;
            case SCAR_QW4_SUB_PLE_MULTIPLIERS:
            case SCAR_QW4_SUB_PLE_HEAD_OFFSETS:
            case SCAR_QW4_SUB_PLE_HEAD_VOCABS:
                if (td.kind != SCAR_QW4_TKIND_RAW_I64 || td.rows == 0u || td.cols != 1u ||
                    td.byte_len != (uint64_t)td.rows * 8ULL) goto fail;
                break;
            default:
                goto fail;
        }
    }

    if (!eng->embed_tokens.present) goto fail;
    if (!eng->lm_head.present) {
        /* Tied embeddings fallback */
        eng->lm_head = eng->embed_tokens;
    }

    /* Validate per-layer topology & allocate strictly O(1) persistent state */
    const uint32_t D = h->d_model;
    uint32_t max_work = D * 4u;
    uint32_t max_dn_kd     = 0u;
    uint32_t max_sc_kv_out = D;
    uint32_t max_sc_hd     = 64u;
    uint32_t max_sc_n_kv   = 1u;
    uint64_t state_bytes = 0ULL;

    for (uint32_t l = 0u; l < h->num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];

        /* Hyper-Connections: strict all-or-nothing & uniform hc_count across layers (Wave 2M-3 DRY) */
        {
            int has_hc = 0;
            uint32_t r_hc = 0u;
            if (scar_qw4_validate_hc_layer_geom(
                    D, l,
                    ly->hc_attn_norm.present,   ly->hc_attn_norm.rows,
                    ly->hc_attn_down.present,   ly->hc_attn_down.rows,   ly->hc_attn_down.cols,
                    ly->hc_attn_up.present,     ly->hc_attn_up.rows,     ly->hc_attn_up.cols,
                    ly->hc_attn_inject.present, ly->hc_attn_inject.rows, ly->hc_attn_inject.cols,
                    ly->hc_mlp_norm.present,    ly->hc_mlp_norm.rows,
                    ly->hc_mlp_down.present,    ly->hc_mlp_down.rows,    ly->hc_mlp_down.cols,
                    ly->hc_mlp_up.present,      ly->hc_mlp_up.rows,      ly->hc_mlp_up.cols,
                    ly->hc_mlp_inject.present,  ly->hc_mlp_inject.rows,  ly->hc_mlp_inject.cols,
                    &eng->info.hc_count, &has_hc, &r_hc) != 0) {
                goto fail;
            }
            if (has_hc) {
                ly->has_hc = 1;
                ly->hc_lowrank = r_hc;
                if (r_hc > max_work) max_work = r_hc;
            }
        }

        /* Attention mixer: strictly DeltaNet XOR QSA->SCache MH (Wave 2M-3 DRY) */
        int qs_any = ly->qsa_q.present || ly->qsa_k.present || ly->qsa_v.present ||
                     ly->qsa_o.present || ly->qsa_q_norm.present || ly->qsa_k_norm.present;
        int has_dn = 0;
        uint32_t nk = 0u, kd = 0u, vd = 0u;
        if (scar_qw4_validate_dn_layer_geom(
                qs_any,
                ly->dn_in_qkv.present,  ly->dn_in_qkv.rows,
                ly->dn_in_z.present,    ly->dn_in_z.rows,
                ly->dn_in_a.present,    ly->dn_in_a.rows,
                ly->dn_in_b.present,    ly->dn_in_b.rows,
                ly->dn_out_proj.present,ly->dn_out_proj.cols,
                ly->dn_conv1d.present,  ly->dn_conv1d.rows, ly->dn_conv1d.cols,
                ly->dn_a_log.present,   ly->dn_a_log.rows,
                ly->dn_dt_bias.present, ly->dn_dt_bias.rows,
                ly->dn_norm.present,    ly->dn_norm.rows,
                &has_dn, &nk, &kd, &vd) != 0) {
            goto fail;
        }
        if (has_dn) {
            const uint32_t v_total = ly->dn_out_proj.cols;
            const uint32_t nv      = ly->dn_a_log.rows;
            const uint32_t ck      = ly->dn_conv1d.cols;
            const uint32_t qkv_tot = ly->dn_in_qkv.rows;
            ly->has_deltanet   = 1;
            ly->dn_num_k_heads = nk;
            ly->dn_num_v_heads = nv;
            ly->dn_k_dim       = kd;
            ly->dn_v_dim       = vd;
            ly->dn_conv_k      = ck;
            ly->dn_qkv_total   = qkv_tot;
            eng->info.deltanet_layers++;

            size_t s_elems = (size_t)nv * (size_t)vd * (size_t)kd;
            ly->dn_state_s = (float*)calloc(s_elems, sizeof(float));
            if (!ly->dn_state_s) goto fail;
            state_bytes += (uint64_t)s_elems * sizeof(float);
            if (ck > 0u) {
                size_t c_elems = (size_t)ck * (size_t)qkv_tot;
                ly->dn_conv_ring = (float*)calloc(c_elems, sizeof(float));
                if (!ly->dn_conv_ring) goto fail;
                state_bytes += (uint64_t)c_elems * sizeof(float);
            }
            if (qkv_tot > max_work) max_work = qkv_tot;
            if (v_total > max_work) max_work = v_total;
            if (kd > max_dn_kd) max_dn_kd = kd;
            if (nv > UINT32_MAX / 2u) goto fail;
            if (2u * nv > max_work) max_work = 2u * nv; /* work_c holds a_v[nv] + b_v[nv] */
        } else if (qs_any) {
            if (!ly->qsa_q.present || !ly->qsa_k.present || !ly->qsa_v.present || !ly->qsa_o.present) goto fail;
            uint32_t o_in = ly->qsa_o.cols;
            uint32_t q_out = ly->qsa_q.rows;
            uint32_t kv_out = ly->qsa_k.rows;
            uint32_t qnd = ly->qsa_q_norm.present ? ly->qsa_q_norm.rows : 0u;
            uint32_t knd = ly->qsa_k_norm.present ? ly->qsa_k_norm.rows : 0u;
            uint32_t has_gate = 0u, hd = 0u, n_q = 0u, n_kv = 0u, sub_d = 0u, h_kv_sub = 0u;
            if (scar_qw4_validate_qsa_gqa_geom(
                    D, q_out, kv_out, ly->qsa_v.rows, o_in, qnd, knd,
                    &has_gate, &hd, &n_q, &n_kv, &sub_d, &h_kv_sub) != 0) {
                goto fail;
            }

            ly->has_scache   = 1;
            ly->qsa_o_in     = o_in;
            ly->qsa_kv_out   = kv_out;
            ly->qsa_has_gate = has_gate;
            ly->qsa_hd       = hd;
            ly->qsa_n_q      = n_q;
            ly->qsa_n_kv     = n_kv;
            ly->qsa_sub_d    = sub_d;
            ly->qsa_h_kv_sub = h_kv_sub;
            ly->sc_evicted   = 0u;
            eng->info.scache_layers++;

            ScarQw4ScacheLayerSizes sc_sz;
            if (scar_qw4_calc_scache_layer_sizes(kv_out, n_kv, sub_d, &cfg, 0u, &sc_sz) != 0) {
                goto fail;
            }
            const int has_birth = scar_core_qw4_ring_aux_has_birth(cfg.num_ring_banks, cfg.ring_elastic);
            const int has_tag = scar_qw4_banks_have_supersede(cfg.ring_banks, cfg.num_ring_banks);
            const uint32_t kb = (cfg.biorth_buckets > 0u) ? cfg.biorth_buckets : 1u;
            const size_t wf_n = sc_sz.w_fast_bytes / sizeof(float);
            const size_t rg_n = (size_t)cfg.ring_len * (size_t)kv_out;
            const size_t ra_n = sc_sz.ring_attn_bytes / sizeof(uint32_t);
            const size_t sk_n = sc_sz.sink_kv_bytes / sizeof(float);
            const size_t bo_n = (size_t)cfg.biorth_slots * (size_t)kv_out;
            const size_t bs_n = sc_sz.biorth_scalar_bytes / sizeof(float);
            const size_t nkv_kb = (size_t)n_kv * (size_t)kb;
            ly->sc_w_fast          = (float*)calloc(wf_n, sizeof(float));
            if (cfg.ring_fp16) {
                ly->sc_ring_k_f16  = (uint16_t*)calloc(rg_n, sizeof(uint16_t));
                ly->sc_ring_v_f16  = (uint16_t*)calloc(rg_n, sizeof(uint16_t));
                ly->sc_ring_kv_exp = (uint32_t*)calloc(ra_n, sizeof(uint32_t));
            } else {
                ly->sc_ring_k      = (float*)calloc(rg_n, sizeof(float));
                ly->sc_ring_v      = (float*)calloc(rg_n, sizeof(float));
            }
            ly->sc_ring_attn_q15   = (uint32_t*)calloc(ra_n, sizeof(uint32_t));
            if (has_birth) {
                ly->sc_ring_birth  = (uint32_t*)calloc((size_t)cfg.ring_len, sizeof(uint32_t));
            }
            if (cfg.num_ring_banks >= 2u) {
                ly->sc_bank_state  = (uint32_t*)calloc((size_t)cfg.num_ring_banks * SCAR_QW4_SC_META_BANK_WORDS, sizeof(uint32_t));
            }
            if (has_tag) {
                ly->sc_ring_tag    = (uint32_t*)calloc((size_t)cfg.ring_len, sizeof(uint32_t));
            }
            if (sk_n > 0u) {
                ly->sc_sink_k      = (float*)calloc(sk_n, sizeof(float));
                ly->sc_sink_v      = (float*)calloc(sk_n, sizeof(float));
            }
            if (cfg.biorth_fp16) {
                ly->sc_biorth_k_f16  = (uint16_t*)calloc(bo_n, sizeof(uint16_t));
                ly->sc_biorth_v_f16  = (uint16_t*)calloc(bo_n, sizeof(uint16_t));
                ly->sc_biorth_kv_exp = (uint32_t*)calloc(bs_n, sizeof(uint32_t));
            } else {
                ly->sc_biorth_k      = (float*)calloc(bo_n, sizeof(float));
                ly->sc_biorth_v      = (float*)calloc(bo_n, sizeof(float));
            }
            ly->sc_biorth_knorm      = (uint32_t*)calloc(bs_n, sizeof(uint32_t));
            ly->sc_biorth_ginv       = (float*)calloc(sc_sz.biorth_ginv_bytes / sizeof(float), sizeof(float));
            ly->sc_biorth_ginv_valid = (uint8_t*)calloc(nkv_kb, sizeof(uint8_t));
            ly->sc_biorth_sal        = (float*)calloc(bs_n, sizeof(float));
            ly->sc_biorth_birth      = (uint32_t*)calloc(bs_n, sizeof(uint32_t));
            ly->sc_biorth_u_loo      = (float*)calloc(bs_n, sizeof(float));
            ly->sc_biorth_attn_q15   = (uint32_t*)calloc(bs_n, sizeof(uint32_t));
            ly->sc_biorth_count      = (uint32_t*)calloc(nkv_kb, sizeof(uint32_t));
            ly->sc_span_ema          = (float*)calloc(nkv_kb, sizeof(float));
            if (sc_sz.hier_balls_bytes > 0u) {
                ly->sc_hier_balls  = (float*)calloc(sc_sz.hier_balls_bytes / sizeof(float), sizeof(float));
            }
            if (!ly->sc_w_fast || !ly->sc_ring_attn_q15 ||
                (cfg.ring_fp16 ? (!ly->sc_ring_k_f16 || !ly->sc_ring_v_f16 || !ly->sc_ring_kv_exp)
                               : (!ly->sc_ring_k || !ly->sc_ring_v)) ||
                (cfg.biorth_fp16 ? (!ly->sc_biorth_k_f16 || !ly->sc_biorth_v_f16 || !ly->sc_biorth_kv_exp)
                                 : (!ly->sc_biorth_k || !ly->sc_biorth_v)) ||
                (has_birth && !ly->sc_ring_birth) ||
                (cfg.num_ring_banks >= 2u && !ly->sc_bank_state) ||
                (has_tag && !ly->sc_ring_tag) ||
                (sk_n > 0u && (!ly->sc_sink_k || !ly->sc_sink_v)) ||
                (sc_sz.hier_balls_bytes > 0u && !ly->sc_hier_balls) ||
                !ly->sc_biorth_knorm ||
                !ly->sc_biorth_ginv || !ly->sc_biorth_ginv_valid ||
                !ly->sc_biorth_sal || !ly->sc_biorth_birth || !ly->sc_biorth_u_loo ||
                !ly->sc_biorth_attn_q15 || !ly->sc_biorth_count || !ly->sc_span_ema) {
                goto fail;
            }
            state_bytes += (uint64_t)sc_sz.w_fast_bytes + 2ULL * (uint64_t)sc_sz.ring_kv_bytes +
                           (uint64_t)sc_sz.ring_aux_bytes + 2ULL * (uint64_t)sc_sz.sink_kv_bytes +
                           2ULL * (uint64_t)sc_sz.biorth_kv_bytes + (uint64_t)sc_sz.biorth_knorm_bytes +
                           4ULL * (uint64_t)sc_sz.biorth_scalar_bytes +
                           (uint64_t)sc_sz.biorth_ginv_bytes + (uint64_t)sc_sz.hier_balls_bytes +
                           (uint64_t)nkv_kb * (sizeof(float) + sizeof(uint32_t) + sizeof(uint8_t));
            if (cfg.num_ring_banks >= 2u) {
                state_bytes += (uint64_t)cfg.num_ring_banks * (uint64_t)SCAR_QW4_SC_META_BANK_WORDS * sizeof(uint32_t);
            }
            if (q_out > max_work) max_work = q_out;
            if (o_in > max_work) max_work = o_in;
            if (kv_out > max_work) max_work = kv_out;
            if (kv_out > max_sc_kv_out) max_sc_kv_out = kv_out;
            if (hd > max_sc_hd) max_sc_hd = hd;
            if (n_kv > max_sc_n_kv) max_sc_n_kv = n_kv;
        }

        /* MoE validation (Wave 2M-3 DRY: reject partial MoE or orphaned moe_shared_gate) */
        {
            int has_moe = 0;
            const int sh_ready = (ly->moe_slab.shared[0].present &&
                                  ly->moe_slab.shared[1].present &&
                                  ly->moe_slab.shared[2].present) ? 1 : 0;
            if (scar_qw4_validate_moe_layer_geom(
                    ly->moe_gate.present, ly->moe_gate.rows,
                    ly->moe_slab.present, ly->moe_slab.num_experts, h->moe_top_k,
                    ly->moe_shared_gate.present, ly->moe_slab.has_shared != 0u ? 1 : 0, sh_ready,
                    &has_moe) != 0) {
                goto fail;
            }
            if (has_moe) {
                ly->has_moe = 1;
                eng->info.moe_layers++;
                if (ly->moe_slab.moe_inter > UINT32_MAX / 2u || ly->moe_slab.sh_inter > UINT32_MAX / 2u) goto fail;
                if (ly->moe_slab.moe_inter * 2u > max_work) max_work = ly->moe_slab.moe_inter * 2u;
                if (ly->moe_slab.sh_inter * 2u > max_work) max_work = ly->moe_slab.sh_inter * 2u; /* work_b holds shared gate+up */
                if (h->num_experts > max_work) max_work = h->num_experts;
            }
        }

        /* PLE / Engram validation (reject orphaned PLE norms/conv1d & mismatched norm dims) */
        {
            uint32_t p_rows = 0u;
            if (scar_qw4_validate_ple_layer_geom(
                    D, eng->info.hc_count,
                    ly->ple_key_proj.present,   ly->ple_key_proj.rows,   ly->ple_key_proj.cols,
                    ly->ple_value_proj.present, ly->ple_value_proj.rows, ly->ple_value_proj.cols,
                    ly->ple_conv1d.present,     ly->ple_conv1d.rows,     ly->ple_conv1d.cols,
                    ly->ple_norm_key.present,   ly->ple_norm_key.rows,
                    ly->ple_norm_query.present, ly->ple_norm_query.rows,
                    ly->ple_norm_conv.present,  ly->ple_norm_conv.rows,
                    eng->has_engram,
                    eng->has_engram ? &eng->eng_reader.view.hdr : NULL,
                    &ly->has_ple, &p_rows, &ly->ple_conv_k, &ly->ple_conv_dil, &ly->ple_conv_ring_len) != 0) {
                goto fail;
            }
            if (p_rows > max_work) max_work = p_rows;
            if (ly->has_ple) {
                if (ly->ple_key_proj.cols > max_work) max_work = ly->ple_key_proj.cols;
                if (ly->ple_conv_ring_len > 0u) {
                    size_t pc_n = 0u;
                    if (scar_checked_mul_sz((size_t)ly->ple_conv_ring_len, (size_t)p_rows, &pc_n) != 0) goto fail;
                    ly->ple_conv_ring = (float*)calloc(pc_n, sizeof(float));
                    if (!ly->ple_conv_ring) goto fail;
                    state_bytes += (uint64_t)pc_n * sizeof(float);
                }
            }
        }
    }

    /* Wave D1: Identify canonical 3/4-depth anchor SCache layer & pre-allocate fixed O(1) Biorth drain ring */
    eng->uscar_anchor_layer = UINT32_MAX;
    if (eng->info.scache_layers > 0u) {
        const uint32_t anchor_ord = scar_core_qw4_uscar_anchor_sc_ord(eng->info.scache_layers);
        uint32_t cur_ord = 0u;
        for (uint32_t l = 0u; l < h->num_layers; ++l) {
            Qw4CpuLayer* ly = &eng->layers[l];
            if (!ly->has_scache) continue;
            if (cur_ord == anchor_ord) {
                eng->uscar_anchor_layer = l;
                if (eng->has_uscar) {
                    size_t dr_buf_sz = 0u, dr_meta_sz = 0u;
                    if (scar_qw4_calc_drain_ring_sizes(ly->qsa_n_kv, ly->qsa_hd, 0u, &dr_buf_sz, &dr_meta_sz) != 0) {
                        goto fail;
                    }
                    ly->sc_drain_buf  = (float*)calloc(1u, dr_buf_sz);
                    ly->sc_drain_meta = (uint32_t*)calloc(1u, dr_meta_sz);
                    if (!ly->sc_drain_buf || !ly->sc_drain_meta) goto fail;
                    state_bytes += (uint64_t)dr_buf_sz + (uint64_t)dr_meta_sz;
                }
                break;
            }
            cur_ord++;
        }
    }

    /* Validate root hyper_connection_mixer (FINAL_HC) vs final_norm AFTER hc_count is finalized! */
    if (scar_qw4_validate_final_hc(
            D, eng->info.hc_count, eng->final_norm.present,
            eng->final_hc_norm.present, eng->final_hc_norm.rows, eng->final_hc_norm.cols,
            eng->final_hc_down.present, eng->final_hc_down.rows, eng->final_hc_down.cols,
            eng->final_hc_up.present,   eng->final_hc_up.rows,   eng->final_hc_up.cols,
            &eng->has_final_hc, &eng->final_hc_lowrank) != 0) {
        goto fail;
    }
    if (eng->has_final_hc) {
        if (eng->final_hc_lowrank > max_work) max_work = eng->final_hc_lowrank;
        if (4u * D > max_work) max_work = 4u * D;
    }

    /* Compute max Block-GEMV scratch capacities across all SC2D tensors (ZERO per-token malloc!) */
    uint32_t max_pad_cols     = (uint32_t)SCAR_ALIGN64_U64(D);
    uint32_t max_tiles        = max_pad_cols >> 6;
    uint32_t max_sr           = 0u;
    uint32_t max_sp           = 0u;
    uint32_t max_twist_planes = 0u;
    qw4_track_gemv_caps(&eng->embed_tokens,  &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
    qw4_track_gemv_caps(&eng->lm_head,       &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
    qw4_track_gemv_caps(&eng->final_hc_down, &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
    qw4_track_gemv_caps(&eng->final_hc_up,   &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
    for (uint32_t l = 0u; l < h->num_layers; ++l) {
        const Qw4CpuLayer* ly = &eng->layers[l];
        qw4_track_gemv_caps(&ly->hc_attn_down,   &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->hc_attn_up,     &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->hc_mlp_down,    &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->hc_mlp_up,      &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->dn_in_qkv,      &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->dn_in_z,        &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->dn_in_a,        &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->dn_in_b,        &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->dn_out_proj,    &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->qsa_q,          &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->qsa_k,          &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->qsa_v,          &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->qsa_o,          &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->ple_key_proj,   &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        qw4_track_gemv_caps(&ly->ple_value_proj, &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
        if (ly->moe_slab.present) {
            for (uint32_t e = 0u; e < ly->moe_slab.num_experts; ++e) {
                qw4_track_gemv_caps(&ly->moe_slab.routed_gate_up[e], &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
                qw4_track_gemv_caps(&ly->moe_slab.routed_down[e],    &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
            }
            if (ly->moe_slab.has_shared) {
                for (uint32_t s = 0u; s < 3u; ++s) {
                    qw4_track_gemv_caps(&ly->moe_slab.shared[s], &max_pad_cols, &max_tiles, &max_sr, &max_sp, &max_twist_planes);
                }
            }
        }
    }

    size_t twist_scr_bytes = 0u;
    if (max_twist_planes > 0u &&
        scar_checked_mul3_sz((size_t)max_twist_planes, (size_t)max_pad_cols, sizeof(float), &twist_scr_bytes) != 0) {
        goto fail;
    }

    eng->gemv_scratch.cap_padded_cols  = max_pad_cols;
    eng->gemv_scratch.cap_twist_planes = max_twist_planes;
    eng->gemv_scratch.cap_tiles        = max_tiles;
    eng->gemv_scratch.cap_scar_rank    = max_sr;
    eng->gemv_scratch.cap_col_spikes   = max_sp;
    eng->gemv_scratch.x_mant      = (double*)calloc(max_pad_cols, sizeof(double));
    eng->gemv_scratch.x_exp       = (int*)calloc(max_pad_cols, sizeof(int));
    eng->gemv_scratch.x_rot       = (float*)calloc(max_pad_cols, sizeof(float));
    eng->gemv_scratch.x_rot_twist = (max_twist_planes > 0u) ? (float*)calloc(1u, twist_scr_bytes) : NULL;
    eng->gemv_scratch.tile_e      = (int*)calloc(max_tiles, sizeof(int));
    if (max_sr > 0u) eng->gemv_scratch.z_scar = (double*)calloc(max_sr, sizeof(double));
    if (max_sp > 0u) {
        eng->gemv_scratch.sp_m = (double*)calloc(max_sp, sizeof(double));
        eng->gemv_scratch.sp_e = (int*)calloc(max_sp, sizeof(int));
    }
    if (!eng->gemv_scratch.x_mant || !eng->gemv_scratch.x_exp ||
        !eng->gemv_scratch.x_rot  || (max_twist_planes > 0u && !eng->gemv_scratch.x_rot_twist) ||
        !eng->gemv_scratch.tile_e ||
        (max_sr > 0u && !eng->gemv_scratch.z_scar) ||
        (max_sp > 0u && (!eng->gemv_scratch.sp_m || !eng->gemv_scratch.sp_e))) {
        goto fail;
    }

    /* Pre-allocate fixed scratch buffers (zero per-token malloc!) */
    eng->max_work   = max_work;
    eng->h_state    = (float*)calloc((size_t)eng->info.hc_count * (size_t)D, sizeof(float));
    eng->h_tmp      = (float*)calloc((size_t)eng->info.hc_count * (size_t)D, sizeof(float));
    eng->x_in       = (float*)calloc(D, sizeof(float));
    eng->x_norm     = (float*)calloc(D, sizeof(float));
    eng->sub_out    = (float*)calloc(D, sizeof(float));
    eng->work_a     = (float*)calloc(max_work, sizeof(float));
    eng->work_b     = (float*)calloc(max_work, sizeof(float));
    eng->work_c     = (float*)calloc(max_work, sizeof(float));
    eng->work_d     = (float*)calloc(max_work, sizeof(float));
    eng->logits_buf = (float*)calloc(h->vocab_size, sizeof(float));
    eng->probs_buf  = (float*)calloc(h->vocab_size, sizeof(float));
    eng->uscar_tmp  = (float*)calloc(D, sizeof(float));
    size_t sc_work_n = 0u, sc_kv5 = 0u;
    if (scar_checked_mul_sz(5u, (size_t)max_sc_kv_out, &sc_kv5) != 0 ||
        scar_checked_add_sz((size_t)D, sc_kv5, &sc_work_n) != 0 ||
        scar_checked_add_sz(sc_work_n, (size_t)max_sc_hd, &sc_work_n) != 0 ||
        scar_checked_add_sz(sc_work_n, (size_t)max_sc_n_kv, &sc_work_n) != 0) {
        goto fail;
    }
    eng->sc_work         = (float*)calloc(sc_work_n, sizeof(float));
    eng->sc_chol_gram    = (double*)calloc((size_t)SCAR_QW4_MAX_BIORTH_SLOTS * (size_t)SCAR_QW4_MAX_BIORTH_SLOTS, sizeof(double));
    eng->sc_chol_rhs     = (double*)calloc(SCAR_QW4_MAX_BIORTH_SLOTS, sizeof(double));
    eng->sc_chol_sol     = (double*)calloc(SCAR_QW4_MAX_BIORTH_SLOTS, sizeof(double));
    eng->sc_joint_scores = (float*)calloc(SCAR_QW4_MAX_JOINT_SLOTS, sizeof(float));
    eng->sc_joint_probs  = (float*)calloc(SCAR_QW4_MAX_JOINT_SLOTS, sizeof(float));
    eng->max_dn_kd       = max_dn_kd;
    if (max_dn_kd > 0u) {
        size_t dn_qk_bytes = 0u;
        if (scar_checked_mul_sz((size_t)max_dn_kd, sizeof(float), &dn_qk_bytes) != 0) goto fail;
        eng->dn_q_scratch = (float*)calloc((size_t)max_dn_kd, sizeof(float));
        eng->dn_k_scratch = (float*)calloc((size_t)max_dn_kd, sizeof(float));
    }
    if (!eng->h_state || !eng->h_tmp || !eng->x_in || !eng->x_norm || !eng->sub_out ||
        !eng->work_a || !eng->work_b || !eng->work_c || !eng->work_d ||
        !eng->logits_buf || !eng->probs_buf || !eng->uscar_tmp || !eng->sc_work ||
        !eng->sc_chol_gram || !eng->sc_chol_rhs || !eng->sc_chol_sol ||
        !eng->sc_joint_scores || !eng->sc_joint_probs ||
        (max_dn_kd > 0u && (!eng->dn_q_scratch || !eng->dn_k_scratch))) {
        goto fail;
    }

    uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
        eng->has_bpe, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, h->vocab_size);
    eng->ple_tok_hist[0] = ple_pad_id;
    eng->ple_tok_hist[1] = ple_pad_id;
    eng->ple_tok_hist[2] = ple_pad_id;

    state_bytes += (uint64_t)(SCAR_QW4_RECENT_RING_CAP + 3u) * sizeof(uint32_t);
    eng->init_state_bytes = state_bytes;
    eng->cur_state_bytes  = state_bytes;
    *out_eng = eng;
    return 0;

fail:
    scar_qw4_cpu_close(eng);
    return -1;
}

static void qw4_cpu_clear_drain_ring(ScarQw4CpuEngine* eng) {
    if (eng == NULL || eng->uscar_anchor_layer >= eng->info.num_layers) return;
    Qw4CpuLayer* ly = &eng->layers[eng->uscar_anchor_layer];
    size_t dr_buf_sz = 0u, dr_meta_sz = 0u;
    if (scar_qw4_calc_drain_ring_sizes(ly->qsa_n_kv, ly->qsa_hd, 0u, &dr_buf_sz, &dr_meta_sz) != 0) return;
    if (ly->sc_drain_buf != NULL)  memset(ly->sc_drain_buf,  0, dr_buf_sz);
    if (ly->sc_drain_meta != NULL) memset(ly->sc_drain_meta, 0, dr_meta_sz);
}

int scar_qw4_cpu_reset_state(ScarQw4CpuEngine* eng) {
    if (eng == NULL) return -1;
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        if (ly->dn_state_s) {
            memset(ly->dn_state_s, 0, (size_t)ly->dn_num_v_heads * (size_t)ly->dn_k_dim * (size_t)ly->dn_v_dim * sizeof(float));
        }
        if (ly->dn_conv_ring) {
            memset(ly->dn_conv_ring, 0, (size_t)ly->dn_conv_k * (size_t)ly->dn_qkv_total * sizeof(float));
        }
        ly->dn_conv_pos = 0u;
        if (ly->sc_w_fast) {
            size_t bs_n = (size_t)ly->qsa_n_kv * (size_t)eng->cfg.biorth_slots;
            size_t bo_n = (size_t)eng->cfg.biorth_slots * (size_t)ly->qsa_kv_out;
            memset(ly->sc_w_fast, 0, (size_t)ly->qsa_kv_out * (size_t)ly->qsa_sub_d * sizeof(float));
            if (eng->cfg.ring_fp16) {
                memset(ly->sc_ring_k_f16,  0, (size_t)eng->cfg.ring_len * (size_t)ly->qsa_kv_out * sizeof(uint16_t));
                memset(ly->sc_ring_v_f16,  0, (size_t)eng->cfg.ring_len * (size_t)ly->qsa_kv_out * sizeof(uint16_t));
                memset(ly->sc_ring_kv_exp, 0, (size_t)ly->qsa_n_kv * (size_t)eng->cfg.ring_len * sizeof(uint32_t));
            } else {
                memset(ly->sc_ring_k, 0, (size_t)eng->cfg.ring_len * (size_t)ly->qsa_kv_out * sizeof(float));
                memset(ly->sc_ring_v, 0, (size_t)eng->cfg.ring_len * (size_t)ly->qsa_kv_out * sizeof(float));
            }
            memset(ly->sc_ring_attn_q15, 0, (size_t)ly->qsa_n_kv * (size_t)eng->cfg.ring_len * sizeof(uint32_t));
            if (ly->sc_ring_birth) memset(ly->sc_ring_birth, 0, (size_t)eng->cfg.ring_len * sizeof(uint32_t));
            if (ly->sc_ring_tag)   memset(ly->sc_ring_tag,   0, (size_t)eng->cfg.ring_len * sizeof(uint32_t));
            if (ly->sc_bank_state) {
                memset(ly->sc_bank_state, 0,
                       (size_t)eng->cfg.num_ring_banks * SCAR_QW4_SC_META_BANK_WORDS * sizeof(uint32_t));
            }
            if (ly->sc_sink_k) memset(ly->sc_sink_k, 0, (size_t)eng->cfg.sink_len * (size_t)ly->qsa_kv_out * sizeof(float));
            if (ly->sc_sink_v) memset(ly->sc_sink_v, 0, (size_t)eng->cfg.sink_len * (size_t)ly->qsa_kv_out * sizeof(float));
            const uint32_t kb_r  = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
            const uint32_t bsub_r = eng->cfg.biorth_slots / kb_r;
            if (eng->cfg.biorth_fp16) {
                memset(ly->sc_biorth_k_f16,  0, bo_n * sizeof(uint16_t));
                memset(ly->sc_biorth_v_f16,  0, bo_n * sizeof(uint16_t));
                memset(ly->sc_biorth_kv_exp, 0, bs_n * sizeof(uint32_t));
            } else {
                memset(ly->sc_biorth_k, 0, bo_n * sizeof(float));
                memset(ly->sc_biorth_v, 0, bo_n * sizeof(float));
            }
            memset(ly->sc_biorth_knorm, 0, bs_n * sizeof(uint32_t));
            memset(ly->sc_biorth_ginv, 0, (size_t)ly->qsa_n_kv * (size_t)kb_r * (size_t)bsub_r * (size_t)bsub_r * sizeof(float));
            memset(ly->sc_biorth_ginv_valid, 0, (size_t)ly->qsa_n_kv * (size_t)kb_r);
            memset(ly->sc_biorth_sal, 0, bs_n * sizeof(float));
            memset(ly->sc_biorth_birth, 0, bs_n * sizeof(uint32_t));
            memset(ly->sc_biorth_u_loo, 0, bs_n * sizeof(float));
            memset(ly->sc_biorth_attn_q15, 0, bs_n * sizeof(uint32_t));
            memset(ly->sc_biorth_count, 0, (size_t)ly->qsa_n_kv * (size_t)eng->cfg.biorth_buckets * sizeof(uint32_t));
            memset(ly->sc_span_ema, 0, (size_t)ly->qsa_n_kv * (size_t)eng->cfg.biorth_buckets * sizeof(float));
            if (ly->sc_hier_balls) {
                const uint32_t n_blk = scar_core_qw4_hier_num_blocks(eng->cfg.ring_len);
                const uint32_t b_str = scar_core_qw4_hier_ball_stride(ly->qsa_hd);
                memset(ly->sc_hier_balls, 0,
                       (size_t)ly->qsa_n_kv * (size_t)n_blk * (size_t)b_str * sizeof(float));
            }
        }
        ly->sc_sink_count = 0u;
        ly->sc_ring_pos = 0u;
        ly->sc_ring_valid = 0u;
        ly->sc_evicted = 0u;
        if (ly->ple_conv_ring && ly->ple_conv_ring_len > 0u) {
            memset(ly->ple_conv_ring, 0, (size_t)ly->ple_conv_ring_len * (size_t)ly->ple_key_proj.rows * sizeof(float));
        }
        ly->ple_conv_pos = 0u;
    }
    eng->step_idx   = 0u;
    memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
    (void)scar_qw4_cpu_clear_recent_tokens(eng);
    uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
        eng->has_bpe, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, eng->info.vocab_size);
    eng->ple_tok_hist[0] = ple_pad_id;
    eng->ple_tok_hist[1] = ple_pad_id;
    eng->ple_tok_hist[2] = ple_pad_id;
    qw4_cpu_clear_drain_ring(eng);
    return 0;
}

int scar_qw4_cpu_clear_recent_tokens(ScarQw4CpuEngine* eng) {
    if (eng == NULL) return -1;
    eng->recent_len = 0u;
    eng->recent_pos = 0u;
    memset(eng->recent_tokens, 0, sizeof(eng->recent_tokens));
    return 0;
}

int scar_qw4_cpu_bank_clear_mask(ScarQw4CpuEngine* eng, uint32_t bank_mask) {
    if (eng == NULL) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_clear_mask(bank_mask, nb) != 0) return -1;
    if (bank_mask == 0u) return 0;
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((bank_mask & (1u << b)) != 0u) eng->bank_write_tags[b] = 0u;
    }
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        void* rk_p = eng->cfg.ring_fp16 ? (void*)ly->sc_ring_k_f16 : (void*)ly->sc_ring_k;
        void* rv_p = eng->cfg.ring_fp16 ? (void*)ly->sc_ring_v_f16 : (void*)ly->sc_ring_v;
        if (!ly->has_scache || rk_p == NULL || rv_p == NULL) continue;
        scar_qw4_scache_clear_banks_host(
            eng->cfg.ring_banks, nb, bank_mask, eng->cfg.ring_len, ly->qsa_kv_out, ly->qsa_n_kv,
            eng->cfg.ring_fp16, rk_p, rv_p, ly->sc_ring_attn_q15, ly->sc_ring_birth,
            ly->sc_ring_tag, ly->sc_ring_kv_exp,
            ly->sc_bank_state, &ly->sc_ring_pos, &ly->sc_ring_valid);
        if (ly->sc_hier_balls != NULL) {
            const uint32_t n_blk = scar_core_qw4_hier_num_blocks(eng->cfg.ring_len);
            for (uint32_t b = 0u; b < nb; ++b) {
                if ((bank_mask & (1u << b)) != 0u) {
                    scar_qw4_hier_invalidate_bank_host(
                        ly->sc_hier_balls, ly->qsa_n_kv, n_blk, ly->qsa_hd,
                        eng->cfg.ring_banks[b].offset, eng->cfg.ring_banks[b].cap);
                }
            }
        }
    }
    return 0;
}

int scar_qw4_cpu_bank_set_tag(ScarQw4CpuEngine* eng, uint32_t bank, uint32_t tag, int supersede_before) {
    if (eng == NULL) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_set_tag(bank, tag, supersede_before, nb, eng->cfg.ring_banks) != 0) return -1;
    if (supersede_before != 0) {
        const uint32_t n_blk = scar_core_qw4_hier_num_blocks(eng->cfg.ring_len);
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4CpuLayer* ly = &eng->layers[l];
            void* rk_p = eng->cfg.ring_fp16 ? (void*)ly->sc_ring_k_f16 : (void*)ly->sc_ring_k;
            void* rv_p = eng->cfg.ring_fp16 ? (void*)ly->sc_ring_v_f16 : (void*)ly->sc_ring_v;
            if (!ly->has_scache || rk_p == NULL || rv_p == NULL) continue;
            scar_qw4_scache_compact_remove_tag_host(
                eng->cfg.ring_banks, nb, bank, tag, eng->cfg.ring_len, ly->qsa_kv_out, ly->qsa_n_kv,
                eng->cfg.ring_fp16, rk_p, rv_p, ly->sc_ring_attn_q15, ly->sc_ring_birth,
                ly->sc_ring_tag, ly->sc_ring_kv_exp, ly->sc_bank_state);
            if (ly->sc_hier_balls != NULL) {
                scar_qw4_hier_invalidate_bank_host(
                    ly->sc_hier_balls, ly->qsa_n_kv, n_blk, ly->qsa_hd,
                    eng->cfg.ring_banks[bank].offset, eng->cfg.ring_banks[bank].cap);
            }
        }
    }
    eng->bank_write_tags[bank] = tag;
    return 0;
}

int scar_qw4_cpu_get_info(const ScarQw4CpuEngine* eng, ScarQw4ModelInfo* out_info) {
    if (eng == NULL || out_info == NULL) return -1;
    *out_info = eng->info;
    return 0;
}

uint64_t scar_qw4_cpu_state_bytes(const ScarQw4CpuEngine* eng) {
    return (eng != NULL) ? eng->cur_state_bytes : 0ULL;
}

const ScarBpeView* scar_qw4_cpu_get_bpe(const ScarQw4CpuEngine* eng) {
    return (eng != NULL && eng->has_bpe) ? &eng->bpe_view : NULL;
}

int scar_qw4_cpu_gdpr_wipe_0x00(ScarQw4CpuEngine* eng, uint64_t cartridge_hash) {
    if (eng == NULL || !eng->has_uscar) return -1;
    int rc = uscar_v2_wipe_gdpr_0x00(&eng->uscar_mm, cartridge_hash);
    if (rc == 0) qw4_cpu_clear_drain_ring(eng);
    return rc;
}

int scar_qw4_cpu_uscar_get_stats(const ScarQw4CpuEngine* eng, UScarStatsV2* out_stats) {
    if (out_stats != NULL) memset(out_stats, 0, sizeof(*out_stats));
    if (eng == NULL || !eng->has_uscar || out_stats == NULL) return -1;
    return uscar_v2_get_stats(&eng->uscar_mm, out_stats);
}

int scar_qw4_cpu_uscar_remember_tokens(
    ScarQw4CpuEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
) {
    if (out_n_obs_opt != NULL) *out_n_obs_opt = 0u;
    if (eng == NULL || !eng->has_uscar || eng->uscar_anchor_layer >= eng->info.num_layers ||
        scar_qw4_validate_uscar_remember_args(
            cartridge_hash, token_ids, count, eng->info.vocab_size, ridge_lambda, horizon_kappa) != 0) {
        return -1;
    }
    const uint32_t D = eng->info.d_model;
    uint16_t r_use = 0u;
    uint32_t max_obs = 0u, stride = 1u;
    scar_qw4_uscar_plan_capture(count, r_eff, &r_use, &max_obs, &stride);
    const size_t row_f = (size_t)scar_core_qw4_uscar_cap_row_floats(D);
    size_t cap_sz = 0u;
    if (scar_checked_mul3_sz((size_t)max_obs, row_f, sizeof(float), &cap_sz) != 0) return -1;

    float* cap_rows = (float*)calloc(1u, cap_sz);
    if (cap_rows == NULL) return -1;

    int rc = -1;
    uint32_t n_obs = 0u;
    if (scar_qw4_cpu_reset_state(eng) == 0) {
        eng->cap_rows          = cap_rows;
        eng->cap_max_obs       = max_obs;
        eng->cap_cur_obs       = 0u;
        eng->cap_stride_tokens = stride;
        eng->cap_step_counter  = 0u;

        int prc = scar_qw4_cpu_prefill_tokens(
            eng, token_ids, count,
            SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR,
            NULL, NULL);
        n_obs = eng->cap_cur_obs;

        eng->cap_rows          = NULL;
        eng->cap_max_obs       = 0u;
        eng->cap_cur_obs       = 0u;
        eng->cap_stride_tokens = 1u;
        eng->cap_step_counter  = 0u;
        int reset_rc = scar_qw4_cpu_reset_state(eng);

        if (prc == 0 && n_obs > 0u && reset_rc == 0) {
            rc = scar_qw4_uscar_mint_from_cap_rows(
                &eng->uscar_mm, NULL, cap_rows, n_obs, D,
                cartridge_hash, r_use, ridge_lambda, horizon_kappa, NULL);
        }
    }

    scar_secure_zero_mem(cap_rows, cap_sz);
    free(cap_rows);
    if (rc == 0 && out_n_obs_opt != NULL) *out_n_obs_opt = n_obs;
    return rc;
}

int scar_qw4_cpu_uscar_drain_biorth(
    ScarQw4CpuEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
) {
    if (out_drained_opt != NULL) *out_drained_opt = 0u;
    if (out_hash_opt != NULL) *out_hash_opt = 0ULL;
    if (eng == NULL || !eng->has_uscar || eng->uscar_anchor_layer >= eng->info.num_layers) return -1;
    Qw4CpuLayer* ly = &eng->layers[eng->uscar_anchor_layer];
    if (ly->sc_drain_buf == NULL || ly->sc_drain_meta == NULL) return -1;

    int should_clear = 0;
    int rc = scar_qw4_drain_biorth_ring_to_uscar(
        &eng->uscar_mm, ly->sc_drain_buf, ly->sc_drain_meta,
        ly->qsa_n_kv, ly->qsa_n_q, ly->qsa_hd, eng->info.d_model,
        min_batch, &eng->uscar_drain_rr_idx, &should_clear,
        out_drained_opt, out_hash_opt);
    if (should_clear) qw4_cpu_clear_drain_ring(eng);
    return rc;
}

int scar_qw4_cpu_set_readout_params(
    ScarQw4CpuEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
) {
    if (eng == NULL) return -1;
    if (scar_qw4_validate_readout_params(inv_temp, vacuum_kappa, anti_loop_pen) != 0) return -1;
    eng->cfg.inv_temp      = inv_temp;
    eng->cfg.vacuum_kappa  = vacuum_kappa;
    eng->cfg.anti_loop_pen = anti_loop_pen;
    return 0;
}

static int qw4_cpu_build_state_bind(
    ScarQw4CpuEngine* eng,
    ScarQw4StateEngineBind* out_eb,
    ScarQw4StateLayerBind** out_layers
) {
    if (eng == NULL || out_eb == NULL || out_layers == NULL || eng->info.num_layers == 0u) return -1;
    ScarQw4StateLayerBind* lbs = (ScarQw4StateLayerBind*)calloc(eng->info.num_layers, sizeof(ScarQw4StateLayerBind));
    if (lbs == NULL) return -1;
    scar_qw4_state_bind_init_common(
        out_eb, &eng->info, &eng->cfg,
        eng->has_final_hc, eng->has_engram, eng->has_bpe,
        eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u,
        &eng->qw4_view.hdr,
        eng->has_engram ? &eng->eng_reader.view.hdr : NULL,
        scar_qw4_cpu_uscar_fingerprint(eng),
        1, /* C99 stores [nv, vd, kd] */
        &eng->step_idx, &eng->recent_len, &eng->recent_pos,
        eng->recent_tokens, eng->ple_tok_hist, lbs);

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        ScarQw4StateLayerBind* lb = &lbs[l];
        if (ly->has_deltanet) {
            lb->has_deltanet    = 1u;
            lb->dn_num_v_heads  = ly->dn_num_v_heads;
            lb->dn_k_dim        = ly->dn_k_dim;
            lb->dn_v_dim        = ly->dn_v_dim;
            lb->dn_conv_k       = ly->dn_conv_k;
            lb->dn_qkv_total    = ly->dn_qkv_total;
            lb->dn_conv_pos_ptr = &ly->dn_conv_pos;
            lb->dn_conv_ring    = ly->dn_conv_ring;
            lb->dn_state_s      = ly->dn_state_s;
        }
        if (ly->has_scache) {
            lb->has_scache         = 1u;
            lb->qsa_kv_out         = ly->qsa_kv_out;
            lb->qsa_n_kv           = ly->qsa_n_kv;
            lb->qsa_hd             = ly->qsa_hd;
            lb->qsa_sub_d          = ly->qsa_sub_d;
            lb->sc_ring_pos_ptr    = &ly->sc_ring_pos;
            lb->sc_ring_valid_ptr  = &ly->sc_ring_valid;
            lb->sc_sink_count_ptr  = &ly->sc_sink_count;
            lb->sc_evicted_ptr     = &ly->sc_evicted;
            lb->sc_w_fast          = ly->sc_w_fast;
            lb->sc_ring_k          = ly->sc_ring_k;
            lb->sc_ring_v          = ly->sc_ring_v;
            lb->sc_ring_k_f16      = ly->sc_ring_k_f16;
            lb->sc_ring_v_f16      = ly->sc_ring_v_f16;
            lb->sc_ring_attn_q15   = ly->sc_ring_attn_q15;
            lb->sc_ring_birth      = ly->sc_ring_birth;
            lb->sc_ring_tag        = ly->sc_ring_tag;
            lb->sc_ring_kv_exp     = ly->sc_ring_kv_exp;
            lb->sc_bank_state      = ly->sc_bank_state;
            lb->sc_sink_k          = ly->sc_sink_k;
            lb->sc_sink_v          = ly->sc_sink_v;
            lb->sc_biorth_k        = ly->sc_biorth_k;
            lb->sc_biorth_k_f16    = ly->sc_biorth_k_f16;
            lb->sc_biorth_knorm    = ly->sc_biorth_knorm;
            lb->sc_biorth_kv_exp   = ly->sc_biorth_kv_exp;
            lb->sc_biorth_v        = ly->sc_biorth_v;
            lb->sc_biorth_v_f16    = ly->sc_biorth_v_f16;
            lb->sc_biorth_sal      = ly->sc_biorth_sal;
            lb->sc_biorth_birth    = ly->sc_biorth_birth;
            lb->sc_biorth_u_loo    = ly->sc_biorth_u_loo;
            lb->sc_biorth_attn_q15 = ly->sc_biorth_attn_q15;
            lb->sc_biorth_count    = ly->sc_biorth_count;
            lb->sc_span_ema        = ly->sc_span_ema;
        }
        if (eng->has_engram && ly->ple_conv_ring != NULL && ly->ple_conv_ring_len > 0u) {
            lb->has_ple_conv      = 1u;
            lb->ple_conv_ring_len = ly->ple_conv_ring_len;
            lb->ple_proj_rows     = ly->ple_key_proj.rows;
            lb->ple_conv_pos_ptr  = &ly->ple_conv_pos;
            lb->ple_conv_ring     = ly->ple_conv_ring;
        }
    }
    *out_layers = lbs;
    return 0;
}

uint64_t scar_qw4_cpu_uscar_fingerprint(const ScarQw4CpuEngine* eng) {
    if (eng == NULL || !eng->has_uscar || eng->uscar_mm.base_ptr == NULL) return 0ULL;
    uint64_t fp = 0ULL;
    if (uscar_v2_compute_state_fingerprint(
            (const uint8_t*)eng->uscar_mm.base_ptr, eng->uscar_mm.byte_len, &fp) != 0) {
        return 0ULL;
    }
    return fp;
}

uint64_t scar_qw4_cpu_state_geom_hash(const ScarQw4CpuEngine* eng) {
    if (eng == NULL) return 0ULL;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind((ScarQw4CpuEngine*)eng, &eb, &lbs) != 0) return 0ULL;
    uint64_t h = scar_qw4_state_compute_geom_hash(&eb);
    free(lbs);
    return h;
}

size_t scar_qw4_cpu_state_snapshot_bytes(const ScarQw4CpuEngine* eng) {
    if (eng == NULL) return 0u;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind((ScarQw4CpuEngine*)eng, &eb, &lbs) != 0) return 0u;
    size_t n = scar_qw4_state_calc_total_bytes(&eb);
    free(lbs);
    return n;
}

int scar_qw4_cpu_save_state_mem(
    const ScarQw4CpuEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
) {
    if (out_written != NULL) *out_written = 0u;
    if (eng == NULL) return -1;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind((ScarQw4CpuEngine*)eng, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_pack_mem(&eb, dst, dst_cap, out_written);
    free(lbs);
    return rc;
}

static void qw4_cpu_rebuild_hier_balls(ScarQw4CpuEngine* eng) {
    if (eng == NULL || !eng->info.hier_prune) return;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        if (!ly->has_scache || ly->sc_hier_balls == NULL) continue;
        uint32_t brvals[SCAR_QW4_MAX_RING_BANKS];
        scar_qw4_extract_bank_rvals(nb, ly->sc_bank_state, ly->sc_ring_valid, brvals);
        const uint32_t rot_dim = scar_core_qw4_so2_eff_dim(eng->cfg.so2_phase_dim, ly->qsa_hd);
        const void* rk_p = eng->cfg.ring_fp16 ? (const void*)ly->sc_ring_k_f16 : (const void*)ly->sc_ring_k;
        scar_qw4_hier_rebuild_all_host(
            ly->sc_hier_balls, ly->qsa_n_kv, eng->cfg.ring_len, ly->qsa_hd, rot_dim,
            eng->cfg.ring_fp16, nb, eng->cfg.ring_banks, brvals, rk_p, ly->sc_ring_kv_exp, ly->qsa_kv_out);
    }
}

static void qw4_cpu_rebuild_biorth_ginv(ScarQw4CpuEngine* eng) {
    if (eng == NULL || eng->cfg.biorth_slots == 0u) return;
    const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const int is_bfp16 = (eng->cfg.biorth_fp16 != 0) ? 1 : 0;
    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        if (!ly->has_scache || ly->sc_biorth_ginv == NULL) continue;
        const void* bk_p = is_bfp16 ? (const void*)ly->sc_biorth_k_f16 : (const void*)ly->sc_biorth_k;
        (void)scar_qw4_biorth_rebuild_ginv_all_host(
            bk_p, is_bfp16, ly->sc_biorth_kv_exp,
            ly->qsa_n_kv, eng->cfg.biorth_slots, kb, ly->qsa_hd,
            ly->sc_biorth_count, NULL, ly->sc_biorth_ginv, ly->sc_biorth_u_loo,
            ly->sc_biorth_ginv_valid);
    }
}

int scar_qw4_cpu_load_state_mem(
    ScarQw4CpuEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
) {
    if (eng == NULL) return -1;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind(eng, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_unpack_mem(&eb, src, src_len, verify_crc);
    free(lbs);
    if (rc == 0 && eng->h_state != NULL) {
        memset(eng->h_state, 0, (size_t)eng->info.hc_count * (size_t)eng->info.d_model * sizeof(float));
    }
    if (rc == 0) {
        memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
        qw4_cpu_clear_drain_ring(eng);
        qw4_cpu_rebuild_hier_balls(eng);
        qw4_cpu_rebuild_biorth_ginv(eng);
    }
    return rc;
}

int scar_qw4_cpu_save_state_file(const ScarQw4CpuEngine* eng, const char* path) {
    if (eng == NULL) return -1;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind((ScarQw4CpuEngine*)eng, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_save_file_bind(&eb, path);
    free(lbs);
    return rc;
}

int scar_qw4_cpu_load_state_file(ScarQw4CpuEngine* eng, const char* path, int verify_crc) {
    if (eng == NULL) return -1;
    ScarQw4StateEngineBind eb;
    ScarQw4StateLayerBind* lbs = NULL;
    if (qw4_cpu_build_state_bind(eng, &eb, &lbs) != 0) return -1;
    int rc = scar_qw4_state_load_file_bind(&eb, path, verify_crc);
    free(lbs);
    if (rc == 0 && eng->h_state != NULL) {
        memset(eng->h_state, 0, (size_t)eng->info.hc_count * (size_t)eng->info.d_model * sizeof(float));
    }
    if (rc == 0) {
        memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
        qw4_cpu_clear_drain_ring(eng);
        qw4_cpu_rebuild_hier_balls(eng);
        qw4_cpu_rebuild_biorth_ginv(eng);
    }
    return rc;
}

/* ============================================================================
 * 5. Per-Layer Execution Kernels (DeltaNet, SCache MH O(1), MoE, PLE, HC)
 * ============================================================================ */

/* Wave L1/2H-1/2H-2: Single-KV-head Cholesky G^{-1} + exact ridge Behrens-Scharf u_loo (delegates to single-source solver). */
static int qw4_biorth_recompute_ginv_head(
    ScarQw4CpuEngine* eng,
    const void* keys_h,
    int biorth_fp16,
    const uint32_t* kv_exp_h_opt,
    uint32_t m_cnt,
    uint32_t b_sub,
    uint32_t hd,
    float* ginv_h,        /* [b_sub, b_sub] */
    float* u_loo_h        /* [m_cnt] */
) {
    return scar_qw4_biorth_recompute_ginv_head_f64(
        keys_h, biorth_fp16, kv_exp_h_opt, m_cnt, b_sub, hd,
        eng->sc_chol_gram, eng->sc_chol_rhs, eng->sc_chol_sol,
        ginv_h, u_loo_h);
}

/* Single-source ring-slot Tsallis-1.5 score helper (shared by Stage 1 & Stage 2 for 0.0-ULP parity) */
static inline float qw4_cpu_ring_slot_score_f32(
    const Qw4CpuLayer* ly,
    const float* q_tmp,
    uint32_t gs,
    uint32_t hkv,
    uint32_t hd,
    uint32_t kv_out,
    uint32_t rl,
    int is_fp16,
    double ring_scale
) {
    const size_t kv_hoff = (size_t)hkv * (size_t)hd;
    double d = 0.0;
    if (!is_fp16) {
        const float* rks = ly->sc_ring_k + (size_t)gs * (size_t)kv_out + kv_hoff;
        for (uint32_t c = 0u; c < hd; ++c) d += (double)q_tmp[c] * (double)rks[c];
    } else {
        const uint16_t* rkh = ly->sc_ring_k_f16 + (size_t)gs * (size_t)kv_out + kv_hoff;
        int ke = scar_core_qw4_ring_fp16_unpack_k_exp(ly->sc_ring_kv_exp[(size_t)hkv * (size_t)rl + gs]);
        for (uint32_t c = 0u; c < hd; ++c) {
            d += (double)q_tmp[c] * (double)scar_core_f16_bits_to_f32(rkh[c]);
        }
        d = ldexp(d, ke);
    }
    return scar_clamp_f64_to_f32(d * ring_scale);
}

static int qw4_run_scache_mh_layer(
    ScarQw4CpuEngine* eng,
    Qw4CpuLayer* ly,
    uint32_t step_flags,
    int is_anchor_layer,
    const float* x_norm,
    float* out_y,
    float* out_innov,
    uint32_t* io_uscar_hits,
    uint32_t* io_pruned_blocks
) {
    const uint32_t D        = eng->info.d_model;
    const uint32_t o_in     = ly->qsa_o_in;
    const uint32_t kv_out   = ly->qsa_kv_out;
    const uint32_t hd       = ly->qsa_hd;
    const uint32_t n_q      = ly->qsa_n_q;
    const uint32_t n_kv     = ly->qsa_n_kv;
    const uint32_t gqa_rep  = n_q / n_kv;
    const uint32_t sub_d    = ly->qsa_sub_d;
    const uint32_t h_kv_sub = ly->qsa_h_kv_sub;
    const uint32_t blk_per_h = hd / sub_d;
    const uint32_t q15_unit = scar_core_qw4_q15_unit_u32(gqa_rep);

    float* q_raw  = eng->work_a; /* [qsa_q.rows] */
    float* k_raw  = eng->work_b; /* [kv_out] */
    float* v_raw  = eng->work_c; /* [kv_out] */
    float* y_o_in = eng->work_d; /* [o_in] */

    if (qw4_mat_gemv_f32(&ly->qsa_q, x_norm, q_raw, &eng->gemv_scratch) != 0 ||
        qw4_mat_gemv_f32(&ly->qsa_k, x_norm, k_raw, &eng->gemv_scratch) != 0 ||
        qw4_mat_gemv_f32(&ly->qsa_v, x_norm, v_raw, &eng->gemv_scratch) != 0) {
        return -1;
    }

    /* De-interleave QSA q_proj per-head [n_q, 2*hd] -> [Q(o_in), gate(o_in)] out-of-place via work_d */
    if (ly->qsa_has_gate) {
        for (uint32_t h_i = 0u; h_i < n_q; ++h_i) {
            memcpy(y_o_in + (size_t)h_i * (size_t)hd,
                   q_raw + (size_t)h_i * 2u * (size_t)hd,
                   (size_t)hd * sizeof(float));
            memcpy(y_o_in + (size_t)o_in + (size_t)h_i * (size_t)hd,
                   q_raw + ((size_t)h_i * 2u + 1u) * (size_t)hd,
                   (size_t)hd * sizeof(float));
        }
        memcpy(q_raw, y_o_in, (size_t)2u * (size_t)o_in * sizeof(float));
    }

    /* Optional per-head zero-centered 2^E Q/K norm (Qwen4MoeTextRMSNorm: 1 + w, shared [hd] weight) */
    if (ly->qsa_q_norm.present) {
        qw4_rms_norm_2e_f32(q_raw, (const float*)ly->qsa_q_norm.ptr, n_q, hd, 1, 0, q_raw);
    }
    if (ly->qsa_k_norm.present) {
        qw4_rms_norm_2e_f32(k_raw, (const float*)ly->qsa_k_norm.ptr, n_kv, hd, 1, 0, k_raw);
    }

    /* Pre-allocated sc_work partitions: qu_D[D], k_phase0[kv_out], ku_kv[kv_out], pred[kv_out], k_ev_f32[kv_out], v_ev_f32[kv_out], q_tmp[hd], surp_h[n_kv] */
    float* qu_D     = eng->sc_work;
    float* k_phase0 = qu_D     + (size_t)D;
    float* ku_kv    = k_phase0 + (size_t)kv_out;
    float* pred     = ku_kv    + (size_t)kv_out;
    float* k_ev_f32 = pred     + (size_t)kv_out;
    float* v_ev_f32 = k_ev_f32 + (size_t)kv_out;
    float* q_tmp    = v_ev_f32 + (size_t)kv_out;
    float* surp_h   = q_tmp    + (size_t)hd;

    /* 1. Resolve target bank (with FREEZE_ONCE spill to Bank 0 when full & optional 2-Zone Elastic victim on Bank 0 / EPHEMERAL) */
    const uint32_t rl        = eng->cfg.ring_len;
    const uint32_t bmax      = eng->cfg.biorth_slots;
    const uint32_t kb        = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const uint32_t b_sub     = bmax / kb;
    const uint32_t sink_len  = eng->cfg.sink_len;
    const uint32_t nb        = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    const int      is_fp16   = (eng->cfg.ring_fp16 != 0) ? 1 : 0;
    const int      is_bfp16  = (eng->cfg.biorth_fp16 != 0) ? 1 : 0;
    const int      is_el     = (eng->cfg.ring_elastic != 0) ? 1 : 0;
    const int      has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    uint32_t wb              = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
    uint32_t b_off           = (nb >= 2u) ? eng->cfg.ring_banks[wb].offset : 0u;
    uint32_t b_cap           = (nb >= 2u) ? eng->cfg.ring_banks[wb].cap : rl;
    uint32_t b_pol           = (nb >= 2u) ? eng->cfg.ring_banks[wb].policy_flags
                                          : (SCAR_QW4_BANK_PROMOTE | (is_el ? SCAR_QW4_BANK_ELASTIC : 0u));
    uint32_t* bst_w          = (nb >= 2u) ? (ly->sc_bank_state + (size_t)wb * SCAR_QW4_SC_META_BANK_WORDS) : NULL;
    uint32_t rpos            = (nb >= 2u) ? bst_w[SCAR_QW4_SC_META_BANK_RPOS_OFF] : ly->sc_ring_pos;
    uint32_t rval            = (nb >= 2u) ? bst_w[SCAR_QW4_SC_META_BANK_RVAL_OFF] : ly->sc_ring_valid;
    if (nb >= 2u && (b_pol & SCAR_QW4_BANK_FREEZE_ONCE) != 0u && rval >= b_cap) {
        wb    = 0u;
        b_off = eng->cfg.ring_banks[0].offset;
        b_cap = eng->cfg.ring_banks[0].cap;
        b_pol = eng->cfg.ring_banks[0].policy_flags;
        bst_w = ly->sc_bank_state;
        rpos  = bst_w[SCAR_QW4_SC_META_BANK_RPOS_OFF];
        rval  = bst_w[SCAR_QW4_SC_META_BANK_RVAL_OFF];
    }
    const uint32_t step_u32  = (uint32_t)eng->step_idx;
    const uint32_t rot_dim   = scar_core_qw4_so2_eff_dim(eng->cfg.so2_phase_dim, hd);
    const float    so2_base  = eng->cfg.so2_base_freq;
    const int evicting_now   = (rval >= b_cap) ? 1 : 0;
    const int elastic_evict  = scar_core_qw4_bank_should_elastic_evict(
        evicting_now, wb, b_pol, ly->sc_sink_count, sink_len);
    uint32_t vslot = rpos;
    if (elastic_evict) {
        const uint32_t tail_len = scar_core_qw4_elastic_tail_len(b_cap);
        uint32_t tail_birth_floor = 0u;
        if (nb <= 1u) {
            tail_birth_floor = step_u32 - tail_len;
        } else {
            uint32_t lo = 0u, hi = step_u32;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
                uint32_t cnt = 0u;
                for (uint32_t s = 0u; s < b_cap; ++s) {
                    if (ly->sc_ring_birth[b_off + s] >= mid) cnt++;
                }
                if (cnt >= tail_len) lo = mid;
                else hi = mid - 1u;
            }
            tail_birth_floor = lo;
        }
        uint32_t best_s     = rpos;
        uint64_t best_attn  = UINT64_MAX;
        uint32_t best_birth = UINT32_MAX;
        for (uint32_t s = 0u; s < b_cap; ++s) {
            uint32_t rb = ly->sc_ring_birth[b_off + s];
            if (rb >= tail_birth_floor) continue;
            uint64_t asum = 0ULL;
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                asum += (uint64_t)ly->sc_ring_attn_q15[(size_t)hkv * (size_t)rl + (size_t)(b_off + s)];
            }
            if (asum < best_attn || (asum == best_attn && rb < best_birth)) {
                best_attn  = asum;
                best_birth = rb;
                best_s     = s;
            }
        }
        vslot = best_s;
    }
    const uint32_t gslot = b_off + vslot;

    /* 1-2. Disjoint 3-Tier Eviction BEFORE overwriting slot gslot (0.0-ULP bit-identity while rval < b_cap!) */
    float surp = 0.0f;
    if (evicting_now) {
        const float* k_old_rot = NULL;
        const float* v_old     = NULL;
        if (!is_fp16) {
            k_old_rot = ly->sc_ring_k + (size_t)gslot * (size_t)kv_out;
            v_old     = ly->sc_ring_v + (size_t)gslot * (size_t)kv_out;
        } else {
            const uint16_t* rkh = ly->sc_ring_k_f16 + (size_t)gslot * (size_t)kv_out;
            const uint16_t* rvh = ly->sc_ring_v_f16 + (size_t)gslot * (size_t)kv_out;
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                uint32_t pk = ly->sc_ring_kv_exp[(size_t)hkv * (size_t)rl + gslot];
                int ke = scar_core_qw4_ring_fp16_unpack_k_exp(pk);
                int ve = scar_core_qw4_ring_fp16_unpack_v_exp(pk);
                size_t ho = (size_t)hkv * (size_t)hd;
                for (uint32_t c = 0u; c < hd; ++c) {
                    k_ev_f32[ho + c] = scar_core_qw4_ring_fp16_decode_elem_f32(rkh[ho + c], ke);
                    v_ev_f32[ho + c] = scar_core_qw4_ring_fp16_decode_elem_f32(rvh[ho + c], ve);
                }
            }
            k_old_rot = k_ev_f32;
            v_old     = v_ev_f32;
        }
        const uint32_t evict_step = has_birth ? ly->sc_ring_birth[gslot] : ((step_u32 >= rl) ? (step_u32 - rl) : 0u);

        if (wb == 0u && ly->sc_sink_count < sink_len && ly->sc_sink_k != NULL && ly->sc_sink_v != NULL) {
            /* Pin verbatim SO(2)-rotated initial sink token from Bank 0 (disjoint from W_fast & Biorth; wrap-safe!) */
            const uint32_t sc = ly->sc_sink_count;
            memcpy(ly->sc_sink_k + (size_t)sc * (size_t)kv_out, k_old_rot, (size_t)kv_out * sizeof(float));
            memcpy(ly->sc_sink_v + (size_t)sc * (size_t)kv_out, v_old,     (size_t)kv_out * sizeof(float));
            ly->sc_sink_count = sc + 1u;
        } else if ((b_pol & SCAR_QW4_BANK_PROMOTE) != 0u) {
            /* Drain accumulated per-(head, bucket) Biorth Q15 recall hits into salience on promoting eviction (matches Metal/CUDA 6b!) */
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                for (uint32_t bk = 0u; bk < kb; ++bk) {
                    uint32_t bc_bk = ly->sc_biorth_count[(size_t)hkv * (size_t)kb + bk];
                    const size_t base = (size_t)hkv * (size_t)bmax + (size_t)bk * (size_t)b_sub;
                    for (uint32_t m = 0u; m < bc_bk; ++m) {
                        uint32_t qh_acc = ly->sc_biorth_attn_q15[base + m];
                        if (qh_acc > 0u) {
                            ly->sc_biorth_sal[base + m] = scar_core_qw4_biorth_recall_boost_f32(
                                ly->sc_biorth_sal[base + m], qh_acc, gqa_rep);
                            ly->sc_biorth_attn_q15[base + m] = 0u;
                        }
                    }
                }
            }
            /* Copy & unrotate evicted key into k_phase0 (preserving verbatim SO(2)-rotated k_old_rot!) */
            memcpy(k_phase0, k_old_rot, (size_t)kv_out * sizeof(float));
            if (rot_dim >= 2u) {
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    qw4_so2_rotate_head_u32_f32(k_phase0 + (size_t)hkv * (size_t)hd, rot_dim, evict_step, 1, so2_base);
                }
            }

            /* Normalize phase-0 k_phase0 per sub_d block into ku_kv */
            for (uint32_t b = 0u; b < h_kv_sub; ++b) {
                (void)scar_unit_row_2e_f32(k_phase0 + (size_t)b * (size_t)sub_d,
                                           ku_kv + (size_t)b * (size_t)sub_d, (int)sub_d, 0.0f);
            }

            /* Multi-Timescale Algebraic WY prediction & per-KV-head surprise surp_h[hkv] (Wave 2J-1b: full per-subblock h_kv_sub spectrum!) */
            double innov_sq = 0.0, v_sq = 0.0;
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                double h_err_sq = 0.0, h_v_sq = 0.0;
                for (uint32_t bi = 0u; bi < blk_per_h; ++bi) {
                    uint32_t b = hkv * blk_per_h + bi;
                    float alpha_b = scar_core_qw4_scache_alpha_f32(b, h_kv_sub);
                    float* W = ly->sc_w_fast + (size_t)b * (size_t)sub_d * (size_t)sub_d;
                    const float* kb_v = ku_kv + (size_t)b * (size_t)sub_d;
                    const float* vb   = v_old + (size_t)b * (size_t)sub_d;
                    float* pb = pred + (size_t)b * (size_t)sub_d;
                    for (uint32_t i = 0u; i < sub_d; ++i) {
                        const float* wr = W + (size_t)i * (size_t)sub_d;
                        double dk = 0.0;
                        for (uint32_t j = 0u; j < sub_d; ++j) dk += (double)wr[j] * (double)kb_v[j];
                        pb[i] = scar_clamp_f64_to_f32(dk * (double)alpha_b);
                    }
                    for (uint32_t i = 0u; i < sub_d; ++i) {
                        double vd = (double)scar_core_sanitize_f32(vb[i]);
                        double pd = (double)scar_core_sanitize_f32(pb[i]);
                        double err = vd - pd;
                        h_err_sq += err * err;
                        h_v_sq   += vd * vd;
                        float* wr = W + (size_t)i * (size_t)sub_d;
                        double step = (double)SCAR_QW4_WFAST_LR_F32 * err;
                        for (uint32_t j = 0u; j < sub_d; ++j) {
                            wr[j] = scar_clamp_f64_to_f32((double)alpha_b * (double)wr[j] + step * (double)kb_v[j]);
                        }
                    }
                }
                surp_h[hkv] = scar_core_clamp_unit_f32((float)(sqrt(h_err_sq) / (sqrt(h_v_sq) + 1.0)));
                innov_sq += h_err_sq;
                v_sq     += h_v_sq;
            }
            surp = scar_core_clamp_unit_f32((float)(sqrt(innov_sq) / (sqrt(v_sq) + 1.0)));

            /* Independent Per-(KV-Head, Walsh-Rademacher Bucket) Behrens-Scharf LOO BiorthogonalDualWheel admission & eviction
             * Wave 2G-2: basis on unit(k_old_rot) (prevents repeated-digit SO(2) collision), per-hkv SEMA at bucket 0,
             * multi-slot value-guarded dedup (cos_k>=0.985 && cos_v>=0.95), 5 orthogonal H_8 Walsh buckets (kb<=32),
             * and exact inverse-SO(2) unrotation on .uscar v2 RRR drain (phase-0 alignment with qu_D). */
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                const float* k_rot_h = k_old_rot + (size_t)hkv * (size_t)hd;
                const float* v_old_h = v_old     + (size_t)hkv * (size_t)hd;
                const size_t sema0   = (size_t)hkv * (size_t)kb;
                float* ku_h = pred + (size_t)hkv * (size_t)hd;
                uint32_t knorm_pk = scar_qw4_unit_row_2e_knorm_f32(k_rot_h, ku_h, hd);
                if (knorm_pk == 0u) {
                    ly->sc_span_ema[sema0] = scar_core_qw4_biorth_sal_ema_f32(0.0f, ly->sc_span_ema[sema0]);
                    continue;
                }
                const uint32_t route_c0 = scar_core_qw4_biorth_route_c_start(hd, rot_dim);
                uint32_t bk = scar_core_qw4_biorth_route_bucket_ex_f32(ku_h, route_c0, hd, kb);

                const size_t hk_idx      = (size_t)hkv * (size_t)kb + (size_t)bk;
                const size_t h_slot_base = (size_t)hkv * (size_t)bmax + (size_t)bk * (size_t)b_sub;
                const size_t h_vec_base  = h_slot_base * (size_t)hd;
                uint32_t bc = ly->sc_biorth_count[hk_idx];
                float*    bk_h     = is_bfp16 ? NULL : (ly->sc_biorth_k + h_vec_base);
                uint16_t* bk_h16   = is_bfp16 ? (ly->sc_biorth_k_f16 + h_vec_base) : NULL;
                const void* bk_ptr = is_bfp16 ? (const void*)bk_h16 : (const void*)bk_h;
                uint32_t* bkn_h    = ly->sc_biorth_knorm + h_slot_base;
                uint32_t* bke_h    = is_bfp16 ? (ly->sc_biorth_kv_exp + h_slot_base) : NULL;
                float*    bv_h     = is_bfp16 ? NULL : (ly->sc_biorth_v + h_vec_base);
                uint16_t* bv_h16   = is_bfp16 ? (ly->sc_biorth_v_f16 + h_vec_base) : NULL;
                float* ginv_h    = ly->sc_biorth_ginv  + hk_idx * (size_t)b_sub * (size_t)b_sub;
                float* bsal_h    = ly->sc_biorth_sal   + h_slot_base;
                uint32_t* bb_h   = ly->sc_biorth_birth + h_slot_base;
                float* uloo_h    = ly->sc_biorth_u_loo + h_slot_base;

                /* Wave 2H-2: Quantize-before-Gram under BIORTH_FP16 so g_vec, proj_sq & Cholesky see exact stored keys */
                int ke_cand = 0;
                if (is_bfp16) {
                    uint32_t aku = 0u;
                    for (uint32_t c = 0u; c < hd; ++c) {
                        uint32_t u = scar_f32_to_bits(ku_h[c]) & 0x7FFFFFFFu;
                        if (u > aku) aku = u;
                    }
                    ke_cand = scar_core_qw4_ring_fp16_exp_from_amax_u32(aku);
                    for (uint32_t c = 0u; c < hd; ++c) {
                        uint32_t h16 = scar_core_qw4_ring_fp16_encode_elem_u16(ku_h[c], ke_cand);
                        ku_h[c] = scar_core_qw4_ring_fp16_decode_elem_f32(h16, ke_cand);
                    }
                }

                if (bc > 0u && ly->sc_biorth_ginv_valid[hk_idx] == 0u) {
                    ly->sc_biorth_ginv_valid[hk_idx] = (uint8_t)qw4_biorth_recompute_ginv_head(
                        eng, bk_ptr, is_bfp16, bke_h, bc, b_sub, hd, ginv_h, uloo_h);
                }

                uint32_t dup_slot = UINT32_MAX;
                float    best_cos = SCAR_SCACHE_COS_INIT_F32;
                double   g_vec[SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS];
                float    nope_cos[SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS];
                uint32_t mut_mask[SCAR_QW4_BIORTH_BUCKET_MASK_WORDS] = { 0u };
                const int nope_en = scar_core_qw4_biorth_nope_enabled(hd, rot_dim);
                float ku_nope_n2 = 0.0f;
                if (nope_en) {
                    double n2d = 0.0;
                    for (uint32_t c = rot_dim; c < hd; ++c) n2d += (double)ku_h[c] * (double)ku_h[c];
                    ku_nope_n2 = (float)n2d;
                }
                for (uint32_t m = 0u; m < bc; ++m) {
                    double dk = 0.0, ndot = 0.0, mn2 = 0.0;
                    if (!is_bfp16) {
                        const float* km = bk_h + (size_t)m * (size_t)hd;
                        for (uint32_t c = 0u; c < hd; ++c) {
                            double kv = (double)km[c];
                            dk += (double)ku_h[c] * kv;
                            if (nope_en && c >= rot_dim) {
                                ndot += (double)ku_h[c] * kv;
                                mn2  += kv * kv;
                            }
                        }
                    } else {
                        const uint16_t* km16 = bk_h16 + (size_t)m * (size_t)hd;
                        int ke_m = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m]);
                        for (uint32_t c = 0u; c < hd; ++c) {
                            double kv = (double)scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)km16[c], ke_m);
                            dk += (double)ku_h[c] * kv;
                            if (nope_en && c >= rot_dim) {
                                ndot += (double)ku_h[c] * kv;
                                mn2  += kv * kv;
                            }
                        }
                    }
                    if (nope_en) {
                        float ncos = scar_core_qw4_biorth_nope_cos_score_f32((float)ndot, ku_nope_n2, (float)mn2);
                        if (ncos > 0.0f) {
                            mut_mask[m >> 5u] |= (1u << (m & 31u));
                            nope_cos[m] = ncos;
                        }
                    }
                    g_vec[m] = dk;
                    float fc = (float)dk;
                    if (fc >= SCAR_QW4_BIORTH_DEDUP_COS_F32 && fc > best_cos) {
                        float cv = is_bfp16
                            ? scar_core_qw4_vec_cos_2e_f32_f16(v_old_h, bv_h16 + (size_t)m * (size_t)hd, hd)
                            : scar_core_qw4_vec_cos_2e_f32(v_old_h, bv_h + (size_t)m * (size_t)hd, hd);
                        if (cv >= SCAR_QW4_BIORTH_DEDUP_VCOS_F32) {
                            best_cos = fc;
                            dup_slot = m;
                        }
                    }
                }
                double proj_sq = 0.0;
                if (bc > 0u) {
                    const float lam_adm = scar_core_qw4_biorth_ridge_f32(bc, hd);
                    int ginv_ok = (ly->sc_biorth_ginv_valid[hk_idx] != 0u) ? 1 : 0;
                    if (ginv_ok) {
                        double p_acc = 0.0;
                        for (uint32_t i = 0u; i < bc && ginv_ok; ++i) {
                            double row_acc = 0.0;
                            const float* gi = ginv_h + (size_t)i * (size_t)b_sub;
                            for (uint32_t j = 0u; j < bc; ++j) {
                                float gij = gi[j];
                                int elem_ok = (i == j)
                                    ? scar_core_qw4_biorth_woodbury_diag_ok_f32(gij, lam_adm)
                                    : scar_core_qw4_biorth_woodbury_offdiag_ok_f32(gij, lam_adm);
                                if (!elem_ok) { ginv_ok = 0; break; }
                                row_acc += (double)gij * g_vec[j];
                            }
                            p_acc += g_vec[i] * row_acc;
                        }
                        if (ginv_ok && scar_isfinite_f64(p_acc) &&
                            scar_core_qw4_biorth_proj_sq_ok_f32((float)p_acc)) {
                            proj_sq = p_acc;
                        } else {
                            ly->sc_biorth_ginv_valid[hk_idx] = 0u;
                            ginv_ok = 0;
                        }
                    }
                    if (!ginv_ok) {
                        float g2_max = 0.0f;
                        for (uint32_t i = 0u; i < bc; ++i) {
                            float g2_i = scar_qw4_biorth_fallback_g2_f64(g_vec[i]);
                            if (g2_i > g2_max) g2_max = g2_i;
                        }
                        proj_sq = (double)g2_max;
                    }
                }
                float r_perp_sq = scar_isfinite_f64(proj_sq)
                    ? (1.0f - scar_core_clamp_unit_f32((float)proj_sq))
                    : 0.0f;

                const uint32_t* attn_h = ly->sc_ring_attn_q15 + (size_t)hkv * (size_t)rl;
                uint32_t max_nb_q15 = scar_core_qw4_ring_nb_max_q15_u32(
                    attn_h, has_birth ? ly->sc_ring_birth : NULL, b_off, b_cap, vslot, evict_step);
                float s_attn = scar_core_qw4_attn_sat_sal_f32(
                    scar_core_qw4_ring_nb_merge_q15_u32(attn_h[gslot], max_nb_q15), gqa_rep);
                float s_base = scar_core_qw4_biorth_base_sal_f32(s_attn, surp_h[hkv]);
                float s_eff  = scar_core_qw4_biorth_sal_ema_f32(s_base, ly->sc_span_ema[sema0]);
                ly->sc_span_ema[sema0] = s_eff;

                int modified = 0;
                int displaced_full = 0;
                float displaced_score = 0.0f;
                uint32_t target_slot = UINT32_MAX;

                if (dup_slot != UINT32_MAX) {
                    /* Non-corrupting high-precision dedup: replace coherently ONLY if strictly stronger */
                    if (s_eff > bsal_h[dup_slot]) {
                        target_slot = dup_slot;
                        modified = 1;
                    }
                } else {
                    float cand_score = scar_core_qw4_biorth_cand_score_f32(r_perp_sq, s_eff);
                    if (r_perp_sq > 0.0f && cand_score >= eng->cfg.surp_thresh) {
                        /* Wave 2J-1b / 2M-2: Precision-guarded Top-1 NoPE temporal override (0.975f, 0.50x; never on rejected filler!) */
                        uint32_t best_sup_slot = UINT32_MAX;
                        float    best_sup_cos  = 0.0f;
                        if (nope_en && bc > 0u) {
                            for (uint32_t w = 0u; w < SCAR_QW4_BIORTH_BUCKET_MASK_WORDS; ++w) {
                                uint32_t wm = mut_mask[w];
                                while (wm != 0u) {
                                    uint32_t bbit = (uint32_t)__builtin_ctz(wm);
                                    wm &= (wm - 1u);
                                    uint32_t m = (w << 5u) + bbit;
                                    if (m < bc && scar_core_qw4_biorth_supersede_eligible_f32(evict_step, bb_h[m], s_eff, bsal_h[m]) != 0) {
                                        float cv = is_bfp16
                                            ? scar_core_qw4_vec_cos_2e_f32_f16(v_old_h, bv_h16 + (size_t)m * (size_t)hd, hd)
                                            : scar_core_qw4_vec_cos_2e_f32(v_old_h, bv_h + (size_t)m * (size_t)hd, hd);
                                        if (cv < SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32 && nope_cos[m] > best_sup_cos) {
                                            best_sup_cos  = nope_cos[m];
                                            best_sup_slot = m;
                                        }
                                    }
                                }
                            }
                        }
                        const uint32_t bc_old = bc;
                        if (bc < b_sub) {
                            target_slot = bc;
                            bc++;
                            ly->sc_biorth_count[hk_idx] = bc;
                            modified = 1;
                        } else {
                            uint32_t min_slot = 0u;
                            float bs0 = (best_sup_slot == 0u)
                                ? scar_core_qw4_biorth_supersede_sal_f32(bsal_h[0]) : bsal_h[0];
                            float min_score = scar_core_qw4_biorth_slot_score_f32(
                                uloo_h[0], bs0,
                                scar_core_qw4_biorth_age_factor_f32(step_u32, bb_h[0], eng->cfg.sal_decay));
                            for (uint32_t m = 1u; m < b_sub; ++m) {
                                float bsm = (m == best_sup_slot)
                                    ? scar_core_qw4_biorth_supersede_sal_f32(bsal_h[m]) : bsal_h[m];
                                float sc_m = scar_core_qw4_biorth_slot_score_f32(
                                    uloo_h[m], bsm,
                                    scar_core_qw4_biorth_age_factor_f32(step_u32, bb_h[m], eng->cfg.sal_decay));
                                if (sc_m < min_score) { min_score = sc_m; min_slot = m; }
                            }
                            if (cand_score > min_score) {
                                target_slot = min_slot;
                                /* Never drain an obsolete superseded slot into .uscar v2 (prevents zombie resurrection!) */
                                displaced_full = (min_slot == best_sup_slot) ? 0 : 1;
                                displaced_score = min_score;
                                modified = 1;
                            }
                        }
                        if (modified && best_sup_slot < bc_old && best_sup_slot != target_slot) {
                            bsal_h[best_sup_slot] = scar_core_qw4_biorth_supersede_sal_f32(bsal_h[best_sup_slot]);
                        }
                    }
                }

                if (modified && target_slot < b_sub) {
                    /* Wave D1/2G-2: Record evicted full-slot Biorth entry BEFORE overwriting (inverse-SO(2) -> phase-0 for .uscar v2!) */
                    if (displaced_full && is_anchor_layer && eng->has_uscar &&
                        (step_flags & SCAR_QW4_STEP_MUTE_USCAR) == 0u &&
                        ly->sc_drain_buf != NULL && ly->sc_drain_meta != NULL) {
                        uint32_t dcnt = ly->sc_drain_meta[hkv];
                        if (dcnt < SCAR_QW4_RRR_DRAIN_RING_CAP) {
                            const size_t rec_floats = (size_t)scar_core_qw4_rrr_drain_rec_floats(hd);
                            float* drec = ly->sc_drain_buf +
                                ((size_t)hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)dcnt) * rec_floats;
                            if (!is_bfp16) {
                                memcpy(drec,            bk_h + (size_t)target_slot * (size_t)hd, (size_t)hd * sizeof(float));
                                memcpy(drec + (size_t)hd, bv_h + (size_t)target_slot * (size_t)hd, (size_t)hd * sizeof(float));
                            } else {
                                uint32_t pk_t = bke_h[target_slot];
                                int ke_t = scar_core_qw4_ring_fp16_unpack_k_exp(pk_t);
                                int ve_t = scar_core_qw4_ring_fp16_unpack_v_exp(pk_t);
                                const uint16_t* bkt = bk_h16 + (size_t)target_slot * (size_t)hd;
                                const uint16_t* bvt = bv_h16 + (size_t)target_slot * (size_t)hd;
                                for (uint32_t c = 0u; c < hd; ++c) {
                                    drec[c]            = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)bkt[c], ke_t);
                                    drec[(size_t)hd+c] = scar_core_qw4_ring_fp16_decode_elem_f32((uint32_t)bvt[c], ve_t);
                                }
                            }
                            if (rot_dim >= 2u) {
                                qw4_so2_rotate_head_u32_f32(drec, rot_dim, bb_h[target_slot], 1, so2_base);
                            }
                            drec[2u * (size_t)hd]      = (float)bb_h[target_slot];
                            drec[2u * (size_t)hd + 1u] = displaced_score;
                            ly->sc_drain_meta[hkv] = dcnt + 1u;
                        }
                    }
                    if (!is_bfp16) {
                        memcpy(bk_h + (size_t)target_slot * (size_t)hd, ku_h, (size_t)hd * sizeof(float));
                        float* bv_dst = bv_h + (size_t)target_slot * (size_t)hd;
                        for (uint32_t c = 0u; c < hd; ++c) bv_dst[c] = scar_core_sanitize_f32(v_old_h[c]);
                    } else {
                        uint32_t av = 0u;
                        for (uint32_t c = 0u; c < hd; ++c) {
                            uint32_t uv = scar_f32_to_bits(scar_core_sanitize_f32(v_old_h[c])) & 0x7FFFFFFFu;
                            if (uv > av) av = uv;
                        }
                        int ve_cand = scar_core_qw4_ring_fp16_exp_from_amax_u32(av);
                        bke_h[target_slot] = scar_core_qw4_ring_fp16_pack_exp_u32(ke_cand, ve_cand);
                        uint16_t* bkd = bk_h16 + (size_t)target_slot * (size_t)hd;
                        uint16_t* bvd = bv_h16 + (size_t)target_slot * (size_t)hd;
                        for (uint32_t c = 0u; c < hd; ++c) {
                            bkd[c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(ku_h[c], ke_cand);
                            bvd[c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(v_old_h[c], ve_cand);
                        }
                    }
                    bkn_h[target_slot] = knorm_pk;
                    bsal_h[target_slot] = s_eff;
                    bb_h[target_slot]   = evict_step;
                    ly->sc_biorth_attn_q15[h_slot_base + target_slot] = 0u;
                    ly->sc_biorth_ginv_valid[hk_idx] = (uint8_t)qw4_biorth_recompute_ginv_head(
                        eng, bk_ptr, is_bfp16, bke_h, bc, b_sub, hd, ginv_h, uloo_h);
                }
            }
            ly->sc_evicted = 1u;
        }
    }
    if (out_innov != NULL) *out_innov = surp;

    /* 3. Write current token (SO(2)-rotated k_raw, v_raw) & reset ring_attn_q15 BEFORE causal recall */
    if (!is_fp16) {
        float* rk_w = ly->sc_ring_k + (size_t)gslot * (size_t)kv_out;
        float* rv_w = ly->sc_ring_v + (size_t)gslot * (size_t)kv_out;
        for (uint32_t c = 0u; c < kv_out; ++c) {
            rk_w[c] = scar_core_sanitize_f32(k_raw[c]);
            rv_w[c] = scar_core_sanitize_f32(v_raw[c]);
        }
        if (rot_dim >= 2u) {
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                qw4_so2_rotate_head_u32_f32(rk_w + (size_t)hkv * (size_t)hd, rot_dim, step_u32, 0, so2_base);
            }
        }
    } else {
        for (uint32_t c = 0u; c < kv_out; ++c) {
            k_ev_f32[c] = scar_core_sanitize_f32(k_raw[c]);
            v_ev_f32[c] = scar_core_sanitize_f32(v_raw[c]);
        }
        if (rot_dim >= 2u) {
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                qw4_so2_rotate_head_u32_f32(k_ev_f32 + (size_t)hkv * (size_t)hd, rot_dim, step_u32, 0, so2_base);
            }
        }
        uint16_t* rkh = ly->sc_ring_k_f16 + (size_t)gslot * (size_t)kv_out;
        uint16_t* rvh = ly->sc_ring_v_f16 + (size_t)gslot * (size_t)kv_out;
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            size_t ho = (size_t)hkv * (size_t)hd;
            uint32_t ak = 0u, av = 0u;
            for (uint32_t c = 0u; c < hd; ++c) {
                uint32_t uk = scar_f32_to_bits(k_ev_f32[ho + c]) & 0x7FFFFFFFu;
                uint32_t uv = scar_f32_to_bits(v_ev_f32[ho + c]) & 0x7FFFFFFFu;
                if (uk > ak) ak = uk;
                if (uv > av) av = uv;
            }
            int ke = scar_core_qw4_ring_fp16_exp_from_amax_u32(ak);
            int ve = scar_core_qw4_ring_fp16_exp_from_amax_u32(av);
            ly->sc_ring_kv_exp[(size_t)hkv * (size_t)rl + gslot] = scar_core_qw4_ring_fp16_pack_exp_u32(ke, ve);
            for (uint32_t c = 0u; c < hd; ++c) {
                rkh[ho + c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(k_ev_f32[ho + c], ke);
                rvh[ho + c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(v_ev_f32[ho + c], ve);
            }
        }
    }
    for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
        ly->sc_ring_attn_q15[(size_t)hkv * (size_t)rl + gslot] = 0u;
    }
    if (ly->sc_ring_tag != NULL) {
        ly->sc_ring_tag[gslot] = ((b_pol & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? eng->bank_write_tags[wb] : 0u;
    }
    const uint32_t rpos_next = (rpos + 1u) % b_cap;
    const uint32_t rval_now_b = (rval < b_cap) ? (rval + 1u) : b_cap;
    if (has_birth) {
        ly->sc_ring_birth[gslot] = step_u32;
    }
    if (nb >= 2u) {
        bst_w[SCAR_QW4_SC_META_BANK_RPOS_OFF] = rpos_next;
        bst_w[SCAR_QW4_SC_META_BANK_RVAL_OFF] = rval_now_b;
        bst_w[SCAR_QW4_SC_META_BANK_WC_OFF]   += 1u;
        if (wb == 0u) {
            ly->sc_ring_pos   = rpos_next;
            ly->sc_ring_valid = rval_now_b;
        }
    } else {
        ly->sc_ring_pos   = rpos_next;
        ly->sc_ring_valid = rval_now_b;
    }

    /* 3b. Stage 2D-4: MasterCtrlRing bounding-ball invalidation & exact sealing */
    const uint32_t n_hier_blk = (ly->sc_hier_balls != NULL) ? scar_core_qw4_hier_num_blocks(rl) : 0u;
    const uint32_t hier_stride = scar_core_qw4_hier_ball_stride(hd);
    if (n_hier_blk > 0u) {
        const uint32_t w_blk = gslot >> SCAR_QW4_HIER_BLOCK_SHIFT;
        if (w_blk < n_hier_blk) {
            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                ly->sc_hier_balls[((size_t)hkv * (size_t)n_hier_blk + (size_t)w_blk) * (size_t)hier_stride + SCAR_QW4_HIER_BALL_VALID_OFF] = 0.0f;
            }
            const uint32_t s_lo = w_blk << SCAR_QW4_HIER_BLOCK_SHIFT;
            const uint32_t s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
            if (scar_core_qw4_hier_should_seal_block(gslot, elastic_evict, s_lo, s_hi, b_off, rval_now_b) != 0) {
                const void* rk_p = is_fp16 ? (const void*)ly->sc_ring_k_f16 : (const void*)ly->sc_ring_k;
                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                    scar_qw4_hier_seal_block_host(
                        ly->sc_hier_balls, hkv, w_blk, n_hier_blk, hd, rot_dim, is_fp16,
                        rk_p, ly->sc_ring_kv_exp, kv_out, rl);
                }
            }
        }
    }

    /* 4. Native GQA Joint Competitive Tsallis-1.5 Causal Recall over [Active Banks + Pinned Sinks + Biorth] */
    uint16_t active_slots[SCAR_QW4_MAX_RING_LEN];
    uint32_t rval_tot = rval_now_b;
    uint32_t bank_rvals[SCAR_QW4_MAX_RING_BANKS];
    memset(bank_rvals, 0, sizeof(bank_rvals));
    if (nb >= 2u) {
        rval_tot = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t boff = eng->cfg.ring_banks[b].offset;
            const uint32_t brv  = ly->sc_bank_state[(size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_RVAL_OFF];
            bank_rvals[b] = brv;
            for (uint32_t j = 0u; j < brv; ++j) {
                active_slots[rval_tot++] = (uint16_t)(boff + j);
            }
        }
    } else {
        bank_rvals[0] = rval_now_b;
    }
    const double ring_scale = (double)eng->cfg.scache_ring_beta / sqrt((double)hd);
    const uint32_t sink_cnt = ly->sc_sink_count;
    float* rscores = eng->sc_joint_scores;
    float* rprobs  = eng->sc_joint_probs;

    for (uint32_t hq = 0u; hq < n_q; ++hq) {
        const uint32_t hkv = hq / gqa_rep;
        const float* qh = q_raw  + (size_t)hq * (size_t)hd; /* phase-0 untouched! */
        float* yh       = y_o_in + (size_t)hq * (size_t)hd;
        const size_t kv_hoff = (size_t)hkv * (size_t)hd;
        uint32_t bcnt_bk[SCAR_QW4_MAX_BIORTH_BUCKETS];
        uint32_t bc_tot = 0u;
        for (uint32_t bk = 0u; bk < kb; ++bk) {
            bcnt_bk[bk] = ly->sc_biorth_count[(size_t)hkv * (size_t)kb + bk];
            bc_tot += bcnt_bk[bk];
        }
        const size_t b_vbase = (size_t)hkv * (size_t)bmax * (size_t)hd;
        const uint32_t n_tot = rval_tot + sink_cnt + bc_tot;

        for (uint32_t c = 0u; c < hd; ++c) q_tmp[c] = scar_core_sanitize_f32(qh[c]);
        if (rot_dim >= 2u) {
            qw4_so2_rotate_head_u32_f32(q_tmp, rot_dim, step_u32, 0, so2_base);
        }

        /* Stage 2D-4: Check eligible sealed 32-slot blocks wholly inside a single active bank */
        uint8_t blk_elig[SCAR_QW4_HIER_MAX_BLOCKS];
        uint8_t blk_pruned[SCAR_QW4_HIER_MAX_BLOCKS];
        uint32_t n_elig_blks = 0u;
        uint32_t top_elig_blk = 0u;
        if (n_hier_blk > 0u && n_tot > 1u) {
            memset(blk_elig, 0, sizeof(blk_elig));
            memset(blk_pruned, 0, sizeof(blk_pruned));
            const float* h_balls = ly->sc_hier_balls + (size_t)hkv * (size_t)n_hier_blk * (size_t)hier_stride;
            for (uint32_t blk = 0u; blk < n_hier_blk; ++blk) {
                if (h_balls[(size_t)blk * (size_t)hier_stride + SCAR_QW4_HIER_BALL_VALID_OFF] != 1.0f) continue;
                const uint32_t s_lo = blk << SCAR_QW4_HIER_BLOCK_SHIFT;
                const uint32_t s_hi = s_lo + SCAR_QW4_HIER_BLOCK_SIZE;
                int inside_one_bank = 0;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t bo = (nb >= 2u) ? eng->cfg.ring_banks[b].offset : 0u;
                    if (s_lo >= bo && s_hi <= bo + bank_rvals[b]) {
                        inside_one_bank = 1;
                        break;
                    }
                }
                if (inside_one_bank) {
                    blk_elig[blk] = 1u;
                    top_elig_blk  = blk;
                    n_elig_blks++;
                }
            }
            /* Guarantee |S_eval| >= 32 when every ring slot would be eligible and no sinks/biorth exist */
            if (n_elig_blks > 0u &&
                n_elig_blks * SCAR_QW4_HIER_BLOCK_SIZE == rval_tot &&
                sink_cnt == 0u && bc_tot == 0u) {
                blk_elig[top_elig_blk] = 0u;
                n_elig_blks--;
            }
        }

        float zmax_eval = -SCAR_FLT_MAX_F32;
        for (uint32_t s = 0u; s < rval_tot; ++s) {
            const uint32_t gs = (nb >= 2u) ? (uint32_t)active_slots[s] : s;
            const uint32_t blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
            if (n_elig_blks > 0u && blk < n_hier_blk && blk_elig[blk]) {
                rscores[s] = -SCAR_FLT_MAX_F32;
                continue;
            }
            float sc_v = qw4_cpu_ring_slot_score_f32(ly, q_tmp, gs, hkv, hd, kv_out, rl, is_fp16, ring_scale);
            rscores[s] = sc_v;
            if (sc_v > zmax_eval) zmax_eval = sc_v;
        }
        for (uint32_t k = 0u; k < sink_cnt; ++k) {
            const float* sk = ly->sc_sink_k + (size_t)k * (size_t)kv_out + kv_hoff;
            double d = 0.0;
            for (uint32_t c = 0u; c < hd; ++c) d += (double)q_tmp[c] * (double)sk[c];
            float sc_v = scar_clamp_f64_to_f32(d * ring_scale);
            rscores[rval_tot + k] = sc_v;
            if (sc_v > zmax_eval) zmax_eval = sc_v;
        }
        const float*    bk_h   = is_bfp16 ? NULL : (ly->sc_biorth_k + b_vbase);
        const uint16_t* bk_h16 = is_bfp16 ? (ly->sc_biorth_k_f16 + b_vbase) : NULL;
        const uint32_t* bkn_h  = ly->sc_biorth_knorm + (size_t)hkv * (size_t)bmax;
        const uint32_t* bke_h  = is_bfp16 ? (ly->sc_biorth_kv_exp + (size_t)hkv * (size_t)bmax) : NULL;
        uint32_t m_lin = 0u;
        for (uint32_t bk = 0u; bk < kb; ++bk) {
            for (uint32_t lm = 0u; lm < bcnt_bk[bk]; ++lm) {
                const uint32_t m_phys = bk * b_sub + lm;
                float km = 0.0f;
                int   ke = 0;
                scar_core_qw4_knorm_unpack_f32(bkn_h[m_phys], &km, &ke);
                float sc_v = 0.0f;
                if (km > 0.0f) {
                    double d = 0.0;
                    int tot_e = ke;
                    if (!is_bfp16) {
                        const float* bkm = bk_h + (size_t)m_phys * (size_t)hd;
                        for (uint32_t c = 0u; c < hd; ++c) d += (double)q_tmp[c] * (double)bkm[c];
                    } else {
                        const uint16_t* bkm16 = bk_h16 + (size_t)m_phys * (size_t)hd;
                        int ke_m = scar_core_qw4_ring_fp16_unpack_k_exp(bke_h[m_phys]);
                        for (uint32_t c = 0u; c < hd; ++c) {
                            d += (double)q_tmp[c] * (double)scar_core_f16_bits_to_f32((uint32_t)bkm16[c]);
                        }
                        tot_e += ke_m;
                    }
                    sc_v = scar_clamp_f64_to_f32(ldexp(d * (double)km * ring_scale, tot_e));
                }
                rscores[rval_tot + sink_cnt + m_lin] = sc_v;
                if (sc_v > zmax_eval) zmax_eval = sc_v;
                m_lin++;
            }
        }

        if (n_tot == 1u) {
            rprobs[0] = 1.0f;
        } else if (n_tot > 1u) {
            uint32_t pruned_h = 0u;
            int need_stage2_bisect = 1;
            if (n_elig_blks > 0u) {
                if (scar_isfinite_f32(zmax_eval) && zmax_eval > -SCAR_CS_SAT_CEIL_F32) {
                    float tau_sub = 0.0f;
                    scar_tsallis15_probs_f32(rscores, rprobs, &tau_sub, (int)n_tot);
                    double qn2_rot = 0.0, qn2_nope = 0.0;
                    for (uint32_t c = 0u; c < hd; ++c) {
                        double qv = (double)q_tmp[c];
                        if (c < rot_dim) qn2_rot  += qv * qv;
                        else             qn2_nope += qv * qv;
                    }
                    float q_rot_n  = (float)sqrt(qn2_rot);
                    float q_nope_n = (float)sqrt(qn2_nope);
                    if (scar_isfinite_f32(q_rot_n) && scar_isfinite_f32(q_nope_n)) {
                        const float* h_balls = ly->sc_hier_balls + (size_t)hkv * (size_t)n_hier_blk * (size_t)hier_stride;
                        for (uint32_t blk = 0u; blk < n_hier_blk; ++blk) {
                            if (!blk_elig[blk]) continue;
                            const float* ball = h_balls + (size_t)blk * (size_t)hier_stride;
                            const float* cb = ball + SCAR_QW4_HIER_BALL_META_FLOATS;
                            double dc = 0.0;
                            for (uint32_t c = 0u; c < hd; ++c) dc += (double)q_tmp[c] * (double)cb[c];
                            if (!scar_isfinite_f64(dc)) continue;
                            float ub = scar_core_cs_ball_upper_bound_f32(
                                scar_clamp_f64_to_f32(dc), q_nope_n,
                                ball[SCAR_QW4_HIER_BALL_R_NOPE_OFF], q_rot_n,
                                ball[SCAR_QW4_HIER_BALL_R_ROT_OFF], ball[SCAR_QW4_HIER_BALL_CNORM_OFF],
                                (float)ring_scale);
                            if (scar_core_tsallis15_can_prune_f32(ub, tau_sub)) {
                                blk_pruned[blk] = 1u;
                                pruned_h++;
                            }
                        }
                    }
                    if (pruned_h == n_elig_blks) {
                        need_stage2_bisect = 0; /* All eligible blocks pruned: Stage-1 rprobs is 0.0-ULP exact! */
                    }
                }
                if (io_pruned_blocks != NULL) *io_pruned_blocks += pruned_h;
                if (pruned_h < n_elig_blks) {
                    for (uint32_t s = 0u; s < rval_tot; ++s) {
                        const uint32_t gs = (nb >= 2u) ? (uint32_t)active_slots[s] : s;
                        const uint32_t blk = gs >> SCAR_QW4_HIER_BLOCK_SHIFT;
                        if (blk >= n_hier_blk || !blk_elig[blk] || blk_pruned[blk]) continue;
                        rscores[s] = qw4_cpu_ring_slot_score_f32(ly, q_tmp, gs, hkv, hd, kv_out, rl, is_fp16, ring_scale);
                    }
                }
            }
            if (need_stage2_bisect) {
                float r_lam = 0.0f;
                scar_tsallis15_probs_f32(rscores, rprobs, &r_lam, (int)n_tot);
            }
        }

        float p_ns = 0.0f;
        float p_ns_32 = 0.0f;
        const uint32_t cur_slot = (ly->sc_ring_pos == 0u) ? (rl - 1u) : (ly->sc_ring_pos - 1u);
        for (uint32_t j = 0u; j < rval_tot; ++j) {
            float pr = rprobs[j];
            if (pr > 0.0f) {
                p_ns    += pr;
                p_ns_32 += pr * sqrtf(pr);
                uint32_t qv = scar_core_qw4_prob_to_q15_u32(pr, q15_unit);
                const uint32_t gs = (nb >= 2u) ? (uint32_t)active_slots[j] : j;
                uint32_t ring_age = has_birth
                    ? scar_core_qw4_ring_birth_age_u32(step_u32, ly->sc_ring_birth[gs])
                    : scar_core_qw4_ring_age_u32(cur_slot, gs, rl);
                uint32_t q_scaled = scar_core_qw4_ring_age_scale_q15_u32(qv, ring_age);
                if (q_scaled > 0u) {
                    uint32_t* dst_ra = &ly->sc_ring_attn_q15[(size_t)hkv * (size_t)rl + gs];
                    *dst_ra = scar_core_qw4_q15_sat_add_u32(*dst_ra, q_scaled);
                }
            }
        }
        m_lin = 0u;
        for (uint32_t bk = 0u; bk < kb; ++bk) {
            for (uint32_t lm = 0u; lm < bcnt_bk[bk]; ++lm) {
                float pr = rprobs[rval_tot + sink_cnt + m_lin];
                if (pr > 0.0f) {
                    p_ns    += pr;
                    p_ns_32 += pr * sqrtf(pr);
                    uint32_t qv = scar_core_qw4_prob_to_q15_u32(pr, q15_unit);
                    const uint32_t m_phys = bk * b_sub + lm;
                    uint32_t* dst_ba = &ly->sc_biorth_attn_q15[(size_t)hkv * (size_t)bmax + m_phys];
                    *dst_ba = scar_core_qw4_q15_sat_add_u32(*dst_ba, qv);
                }
                m_lin++;
            }
        }

        const float*    bv_h   = is_bfp16 ? NULL : (ly->sc_biorth_v + b_vbase);
        const uint16_t* bv_h16 = is_bfp16 ? (ly->sc_biorth_v_f16 + b_vbase) : NULL;
        for (uint32_t c = 0u; c < hd; ++c) {
            double acc = 0.0;
            for (uint32_t s = 0u; s < rval_tot; ++s) {
                float pr = rprobs[s];
                if (pr > 0.0f) {
                    const uint32_t gs = (nb >= 2u) ? (uint32_t)active_slots[s] : s;
                    if (!is_fp16) {
                        acc += (double)pr * (double)ly->sc_ring_v[(size_t)gs * (size_t)kv_out + kv_hoff + c];
                    } else {
                        int ve = scar_core_qw4_ring_fp16_unpack_v_exp(ly->sc_ring_kv_exp[(size_t)hkv * (size_t)rl + gs]);
                        uint16_t hv = ly->sc_ring_v_f16[(size_t)gs * (size_t)kv_out + kv_hoff + c];
                        acc += (double)pr * ldexp((double)scar_core_f16_bits_to_f32(hv), ve);
                    }
                }
            }
            for (uint32_t k = 0u; k < sink_cnt; ++k) {
                float pr = rprobs[rval_tot + k];
                if (pr > 0.0f) acc += (double)pr * (double)ly->sc_sink_v[(size_t)k * (size_t)kv_out + kv_hoff + c];
            }
            uint32_t ml = 0u;
            for (uint32_t bk = 0u; bk < kb; ++bk) {
                for (uint32_t lm = 0u; lm < bcnt_bk[bk]; ++lm) {
                    float pr = rprobs[rval_tot + sink_cnt + ml];
                    if (pr > 0.0f) {
                        const uint32_t m_phys = bk * b_sub + lm;
                        if (!is_bfp16) {
                            acc += (double)pr * (double)bv_h[(size_t)m_phys * (size_t)hd + c];
                        } else {
                            int ve = scar_core_qw4_ring_fp16_unpack_v_exp(bke_h[m_phys]);
                            uint16_t hv = bv_h16[(size_t)m_phys * (size_t)hd + c];
                            acc += (double)pr * ldexp((double)scar_core_f16_bits_to_f32((uint32_t)hv), ve);
                        }
                    }
                    ml++;
                }
            }
            yh[c] = scar_clamp_f64_to_f32(acc);
        }

        /* 4b. Sink-excluded Tsallis-1.5 dispersion gated W_fast associative gist (0.0 on sharp needle hit, active on global summary/sink fallback) */
        if (ly->sc_evicted != 0u) {
            float g_wf = scar_core_qw4_wfast_disp_gate_f32(p_ns, p_ns_32);
            if (g_wf > 0.0f) {
                for (uint32_t bi = 0u; bi < blk_per_h; ++bi) {
                    const uint32_t b = hkv * blk_per_h + bi;
                    const float* W = ly->sc_w_fast + (size_t)b * (size_t)sub_d * (size_t)sub_d;
                    (void)scar_unit_row_2e_f32(qh + (size_t)bi * (size_t)sub_d, q_tmp, (int)sub_d, 0.0f);
                    for (uint32_t i = 0u; i < sub_d; ++i) {
                        const float* wr = W + (size_t)i * (size_t)sub_d;
                        double dq = 0.0;
                        for (uint32_t j = 0u; j < sub_d; ++j) dq += (double)wr[j] * (double)q_tmp[j];
                        size_t idx = (size_t)bi * (size_t)sub_d + (size_t)i;
                        yh[idx] = scar_clamp_f64_to_f32((double)yh[idx] + (double)g_wf * dq);
                    }
                }
            }
        }
    }

    /* 5. Optional anchor-only .uscar v2 O(1) associative memory query & Online-RRR capture in D-dim */
    const uint32_t q_fold = scar_core_qw4_uscar_q_fold(o_in, D);
    const int mute_uscar  = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u) ? 1 : 0;
    const int do_capture  = (is_anchor_layer && eng->cap_rows != NULL) ? 1 : 0;
    if (eng->has_uscar && is_anchor_layer && (!mute_uscar || do_capture)) {
        for (uint32_t c = 0u; c < D; ++c) {
            qu_D[c] = scar_core_qw4_fold_mean_2e_f32(q_raw, c, D, o_in, q_fold);
        }
        (void)scar_unit_row_2e_f32(qu_D, qu_D, (int)D, 0.0f);
        if (do_capture) {
            if ((eng->cap_step_counter % eng->cap_stride_tokens) == 0u && eng->cap_cur_obs < eng->cap_max_obs) {
                const uint32_t oi = eng->cap_cur_obs;
                const size_t row_f = (size_t)scar_core_qw4_uscar_cap_row_floats(D);
                float* dst_row = eng->cap_rows + (size_t)oi * row_f;
                memcpy(dst_row, qu_D, (size_t)D * sizeof(float));
                float* yd = dst_row + (size_t)D;
                for (uint32_t c = 0u; c < D; ++c) {
                    yd[c] = scar_core_qw4_fold_mean_2e_f32(y_o_in, c, D, o_in, q_fold);
                }
                dst_row[2u * (size_t)D] = surp;
                eng->cap_cur_obs = oi + 1u;
            }
            eng->cap_step_counter++;
        }
        if (!mute_uscar) {
            memset(eng->uscar_tmp, 0, (size_t)D * sizeof(float));
            float max_res = 0.0f;
            uscar_v2_query_o1_cpu(&eng->uscar_mm, qu_D, 1, eng->uscar_tmp, &max_res);
            double u2 = 0.0;
            for (uint32_t c = 0u; c < D; ++c) u2 += (double)eng->uscar_tmp[c] * (double)eng->uscar_tmp[c];
            if (u2 > 1.0e-12) {
                if (io_uscar_hits != NULL) (*io_uscar_hits)++;
                for (uint32_t idx = 0u; idx < o_in; ++idx) {
                    y_o_in[idx] = scar_clamp_f64_to_f32(
                        (double)y_o_in[idx] + (double)SCAR_QW4_USCAR_INJ_SCALE_F32 * (double)eng->uscar_tmp[idx % D]);
                }
            }
        }
    }

    /* 5. Optional C^1 Q-gate on full o_in & output projection o_proj */
    if (ly->qsa_has_gate) {
        for (uint32_t idx = 0u; idx < o_in; ++idx) {
            double g = (double)scar_core_c1_logistic_f32(scar_core_sanitize_f32(q_raw[(size_t)o_in + (size_t)idx]));
            y_o_in[idx] = scar_clamp_f64_to_f32((double)y_o_in[idx] * g);
        }
    }
    return qw4_mat_gemv_f32(&ly->qsa_o, y_o_in, out_y, &eng->gemv_scratch);
}

static int qw4_run_deltanet_layer(
    ScarQw4CpuEngine* eng,
    Qw4CpuLayer* ly,
    const float* x_norm,
    float* out_y
) {
    float* qkv = eng->work_a; /* [dn_qkv_total] */
    float* z   = eng->work_b; /* [v_total] */
    float* a_v = eng->work_c; /* [nv] */
    float* b_v = eng->work_c + ly->dn_num_v_heads; /* [nv] */
    float* o_v = eng->work_d; /* [v_total] */

    if (qw4_mat_gemv_f32(&ly->dn_in_qkv, x_norm, qkv, &eng->gemv_scratch) != 0 ||
        qw4_mat_gemv_f32(&ly->dn_in_a, x_norm, a_v, &eng->gemv_scratch) != 0 ||
        qw4_mat_gemv_f32(&ly->dn_in_b, x_norm, b_v, &eng->gemv_scratch) != 0) {
        return -1;
    }
    if (ly->dn_in_z.present) {
        if (qw4_mat_gemv_f32(&ly->dn_in_z, x_norm, z, &eng->gemv_scratch) != 0) return -1;
    }

    /* Circular depthwise conv1d + C^1 algebraic gate */
    if (ly->dn_conv_k > 0u) {
        uint32_t ck = ly->dn_conv_k;
        uint32_t Q  = ly->dn_qkv_total;
        uint32_t pos = ly->dn_conv_pos;
        memcpy(ly->dn_conv_ring + (size_t)pos * (size_t)Q, qkv, (size_t)Q * sizeof(float));
        for (uint32_t c = 0u; c < Q; ++c) {
            const uint8_t* wptr = ly->dn_conv1d.ptr + (size_t)c * (size_t)ck * 2u;
            double acc = 0.0;
            for (uint32_t k = 0u; k < ck; ++k) {
                uint32_t lag  = ck - 1u - k;
                uint32_t slot = (pos >= lag) ? (pos - lag) : (pos + (ck - lag));
                float w = scar_f16_bits_to_f32(scar_ld_le16(wptr + (size_t)k * 2u));
                acc += (double)w * (double)ly->dn_conv_ring[(size_t)slot * (size_t)Q + c];
            }
            float cv = scar_clamp_f64_to_f32(acc);
            qkv[c] = scar_core_c1_x_logistic_f32(cv);
        }
        ly->dn_conv_pos = (pos + 1u) % ck;
    } else {
        for (uint32_t c = 0u; c < ly->dn_qkv_total; ++c) {
            qkv[c] = scar_core_c1_x_logistic_f32(qkv[c]);
        }
    }

    const uint32_t nk = ly->dn_num_k_heads;
    const uint32_t nv = ly->dn_num_v_heads;
    const uint32_t kd = ly->dn_k_dim;
    const uint32_t vd = ly->dn_v_dim;
    const uint32_t qk_tot = nk * kd;
    const uint32_t rep = nv / nk;
    const float* q_all = qkv;
    const float* k_all = qkv + qk_tot;
    const float* v_all = qkv + 2u * qk_tot;

    if (kd == 0u || kd > eng->max_dn_kd || eng->dn_q_scratch == NULL || eng->dn_k_scratch == NULL) {
        return -1;
    }
    float* qp = eng->dn_q_scratch;
    float* kp = eng->dn_k_scratch;
    for (uint32_t h = 0u; h < nv; ++h) {
        uint32_t kh_idx = h / rep;
        qw4_sat_unit_row_2e_f32(q_all + (size_t)kh_idx * kd, qp, kd);
        qw4_sat_unit_row_2e_f32(k_all + (size_t)kh_idx * kd, kp, kd);
        float q_scale = 1.0f / sqrtf((float)kd);
        for (uint32_t j = 0u; j < kd; ++j) qp[j] *= q_scale;
        const float* vh = v_all + (size_t)h * vd;

        float a_log = scar_bits_to_f32(scar_ld_u32(ly->dn_a_log.ptr + (size_t)h * 4u));
        float dt_b  = ly->dn_dt_bias.present ? scar_bits_to_f32(scar_ld_u32(ly->dn_dt_bias.ptr + (size_t)h * 4u)) : 0.0f;
        float alpha = 0.0f, beta = 0.0f;
        scar_core_qw4_deltanet_gates_f32(a_log, dt_b, a_v[h], b_v[h], &alpha, &beta);

        float* S = ly->dn_state_s + (size_t)h * (size_t)vd * (size_t)kd;
        float* oh = o_v + (size_t)h * vd;
        for (uint32_t i = 0u; i < vd; ++i) {
            float* sr = S + (size_t)i * (size_t)kd;
            double sk = 0.0;
            for (uint32_t j = 0u; j < kd; ++j) sk += (double)sr[j] * (double)kp[j];
            double pred_d = (alpha > 0.0f && scar_isfinite_f64(sk)) ? ((double)alpha * sk) : 0.0;
            float delta = (beta > 0.0f) ? scar_clamp_f64_to_f32((double)beta * ((double)vh[i] - pred_d)) : 0.0f;
            double sq = 0.0;
            for (uint32_t j = 0u; j < kd; ++j) {
                float nv_s = scar_clamp_f64_to_f32((double)alpha * (double)sr[j] + (double)delta * (double)kp[j]);
                sr[j] = nv_s;
                sq += (double)nv_s * (double)qp[j];
            }
            oh[i] = scar_clamp_f64_to_f32(sq);
        }
        if (ly->dn_norm.present) {
            /* Qwen4MoeTextRMSNormGated uses direct weight w (add_one_w = 0) */
            qw4_rms_norm_2e_f32(oh, (const float*)ly->dn_norm.ptr, 1u, vd, 0, 0, oh);
        }
        if (ly->dn_in_z.present) {
            /* Official output_gate_type = "sigmoid" -> pure C^1 logistic gate */
            const float* zh = z + (size_t)h * vd;
            for (uint32_t i = 0u; i < vd; ++i) {
                float zv = scar_core_sanitize_f32(zh[i]);
                oh[i] = scar_clamp_f64_to_f32((double)oh[i] * (double)scar_core_c1_logistic_f32(zv));
            }
        }
    }
    return qw4_mat_gemv_f32(&ly->dn_out_proj, o_v, out_y, &eng->gemv_scratch);
}

static int qw4_run_moe_layer(
    ScarQw4CpuEngine* eng,
    uint32_t layer_idx,
    Qw4CpuLayer* ly,
    const float* x_norm,
    float* out_y
) {
    const uint32_t D = eng->info.d_model;
    const uint32_t E = ly->moe_slab.num_experts;
    const uint32_t K = eng->info.moe_top_k;
    float* router_logits = eng->work_a; /* [E] */
    float* gu_buf        = eng->work_b; /* [2 * moe_inter] */
    float* act_buf       = eng->work_c; /* [max(moe_inter, sh_inter)] */
    float* exp_out       = eng->work_d; /* [D] */

    scar_qw4_raw_f16_matvec(ly->moe_gate.ptr, E, D, x_norm, router_logits);

    uint32_t top_ids[SCAR_MOE_MAX_TOPK];
    float    top_w[SCAR_MOE_MAX_TOPK];
    const uint32_t K_eff = scar_qw4_moe_route_topk_tsallis15_f32(router_logits, E, K, top_ids, top_w);

    if (eng->cal_gu_sq != NULL) {
        double* gsq = eng->cal_gu_sq + (size_t)layer_idx * (size_t)D;
        for (uint32_t c = 0u; c < D; ++c) {
            double xv = (double)scar_core_sanitize_f32(x_norm[c]);
            gsq[c] += xv * xv;
        }
    }
    if (eng->cal_exp_mass != NULL && eng->info.num_experts > 0u) {
        double* em = eng->cal_exp_mass + (size_t)layer_idx * (size_t)eng->info.num_experts;
        for (uint32_t k = 0u; k < K_eff; ++k) {
            float w = top_w[k];
            if (scar_isfinite_f32(w) && w > 0.0f && top_ids[k] < eng->info.num_experts) {
                em[top_ids[k]] += (double)w;
            }
        }
    }

    memset(out_y, 0, (size_t)D * sizeof(float));
    const uint32_t inter = ly->moe_slab.moe_inter;
    for (uint32_t k = 0u; k < K_eff; ++k) {
        float w = top_w[k];
        if (!(w > 0.0f)) continue;
        uint32_t eid = top_ids[k];
        if (qw4_mat_gemv_f32(&ly->moe_slab.routed_gate_up[eid], x_norm, gu_buf, &eng->gemv_scratch) != 0) return -1;
        for (uint32_t i = 0u; i < inter; ++i) {
            float g = scar_core_sanitize_f32(gu_buf[i]);
            float u = scar_core_sanitize_f32(gu_buf[inter + i]);
            act_buf[i] = scar_clamp_f64_to_f32((double)scar_core_c1_x_logistic_f32(g) * (double)u);
        }
        if (qw4_mat_gemv_f32(&ly->moe_slab.routed_down[eid], act_buf, exp_out, &eng->gemv_scratch) != 0) return -1;
        for (uint32_t c = 0u; c < D; ++c) {
            out_y[c] = scar_clamp_f64_to_f32((double)out_y[c] + (double)w * (double)exp_out[c]);
        }
    }

    /* Optional shared expert */
    if (ly->moe_slab.has_shared) {
        float sg = 1.0f;
        if (ly->moe_shared_gate.present) {
            float dot_sg = 0.0f;
            scar_qw4_raw_f16_matvec(ly->moe_shared_gate.ptr, 1u, D, x_norm, &dot_sg);
            sg = scar_core_c1_logistic_f32(dot_sg);
        }
        const uint32_t si = ly->moe_slab.sh_inter;
        if (qw4_mat_gemv_f32(&ly->moe_slab.shared[0], x_norm, gu_buf, &eng->gemv_scratch) != 0 ||
            qw4_mat_gemv_f32(&ly->moe_slab.shared[1], x_norm, gu_buf + si, &eng->gemv_scratch) != 0) {
            return -1;
        }
        for (uint32_t i = 0u; i < si; ++i) {
            float g = scar_core_sanitize_f32(gu_buf[i]);
            float u = scar_core_sanitize_f32(gu_buf[si + i]);
            act_buf[i] = scar_clamp_f64_to_f32((double)scar_core_c1_x_logistic_f32(g) * (double)u);
        }
        if (qw4_mat_gemv_f32(&ly->moe_slab.shared[2], act_buf, exp_out, &eng->gemv_scratch) != 0) return -1;
        for (uint32_t c = 0u; c < D; ++c) {
            out_y[c] = scar_clamp_f64_to_f32((double)out_y[c] + (double)sg * (double)exp_out[c]);
        }
    }
    return 0;
}

static int qw4_run_ple_engram(ScarQw4CpuEngine* eng, Qw4CpuLayer* ly, const uint32_t ple_hist[3]) {
    if (!ly->has_ple || !eng->has_engram) return 0;
    const uint32_t D  = eng->info.d_model;
    float* e_cat  = eng->work_a; /* [nh * rd] */
    float* k_ple  = eng->work_b; /* [ple_key_proj.rows] */
    float* v_ple  = eng->work_c; /* [D] */
    float* gv_buf = eng->work_d; /* [ple_key_proj.rows] */

    if (scar_qw4_decode_engram_reader_step_f32(&eng->eng_reader, ple_hist, e_cat) != 0) return -1;

    if (qw4_mat_gemv_f32(&ly->ple_key_proj, e_cat, k_ple, &eng->gemv_scratch) != 0 ||
        qw4_mat_gemv_f32(&ly->ple_value_proj, e_cat, v_ple, &eng->gemv_scratch) != 0) {
        return -1;
    }

    uint32_t pr = ly->ple_key_proj.rows;
    uint32_t n_streams = (pr == eng->info.hc_count * D) ? eng->info.hc_count : 1u;

    /* Exact Qwen4MoeTextPLELayer: grouped (1+w) norm_key & norm_query -> signed_sqrt gate -> gv -> norm_conv + dilated conv1d */
    if (ly->ple_norm_key.present) {
        qw4_rms_norm_2e_f32(k_ple, (const float*)ly->ple_norm_key.ptr, n_streams, D, 1, 1, k_ple);
    }
    const float* q_src = eng->h_state;
    if (ly->ple_norm_query.present) {
        qw4_rms_norm_2e_f32(eng->h_state, (const float*)ly->ple_norm_query.ptr, n_streams, D, 1, 1, eng->h_tmp);
        q_src = eng->h_tmp;
    }

    double inv_sqrt_d = 1.0 / sqrt((double)D);
    for (uint32_t s = 0u; s < n_streams; ++s) {
        const float* qs = q_src + (size_t)s * (size_t)D;
        const float* ks = k_ple + (size_t)s * (size_t)D;
        float* gvs      = gv_buf + (size_t)s * (size_t)D;
        double dot = 0.0;
        for (uint32_t c = 0u; c < D; ++c) {
            dot += (double)scar_core_sanitize_f32(qs[c]) * (double)scar_core_sanitize_f32(ks[c]);
        }
        float raw_g = scar_clamp_f64_to_f32(dot * inv_sqrt_d);
        float gate  = scar_core_c1_logistic_f32(scar_core_signed_sqrt_f32(raw_g));
        for (uint32_t c = 0u; c < D; ++c) {
            gvs[c] = scar_clamp_f64_to_f32((double)gate * (double)scar_core_sanitize_f32(v_ple[c]));
        }
    }

    if (ly->ple_conv_k > 0u && ly->ple_conv_ring != NULL && ly->ple_conv_ring_len > 0u) {
        float* conv_in = eng->work_a; /* e_cat is dead, size >= pr */
        if (ly->ple_norm_conv.present) {
            qw4_rms_norm_2e_f32(gv_buf, (const float*)ly->ple_norm_conv.ptr, n_streams, D, 1, 1, conv_in);
        } else {
            memcpy(conv_in, gv_buf, (size_t)pr * sizeof(float));
        }
        uint32_t ck   = ly->ple_conv_k;
        uint32_t dil  = (ly->ple_conv_dil > 0u) ? ly->ple_conv_dil : 1u;
        uint32_t rlen = ly->ple_conv_ring_len;
        uint32_t pos  = ly->ple_conv_pos % rlen;
        memcpy(ly->ple_conv_ring + (size_t)pos * (size_t)pr, conv_in, (size_t)pr * sizeof(float));
        for (uint32_t c = 0u; c < pr; ++c) {
            const uint8_t* wptr = ly->ple_conv1d.ptr + (size_t)c * (size_t)ck * 2u;
            double acc = 0.0;
            for (uint32_t k = 0u; k < ck; ++k) {
                uint32_t lag  = (ck - 1u - k) * dil;
                uint32_t slot = (pos >= lag) ? (pos - lag) : (pos + (rlen - lag));
                float w = scar_f16_bits_to_f32(scar_ld_le16(wptr + (size_t)k * 2u));
                acc += (double)w * (double)ly->ple_conv_ring[(size_t)slot * (size_t)pr + c];
            }
            float cv = scar_core_c1_x_logistic_f32(scar_clamp_f64_to_f32(acc));
            eng->h_state[c] = scar_clamp_f64_to_f32((double)eng->h_state[c] + (double)gv_buf[c] + (double)cv);
        }
        ly->ple_conv_pos = (pos + 1u) % rlen;
    } else {
        for (uint32_t c = 0u; c < pr; ++c) {
            eng->h_state[c] = scar_clamp_f64_to_f32((double)eng->h_state[c] + (double)gv_buf[c]);
        }
    }
    return 0;
}

/* Unified Qwen4MoeTextGatedResidual for ALL 81 HC blocks (attn_hc, mlp_hc, and root FINAL_HC).
 * Supports both RAW_FP16 and SC2D_BLOB (HC-INT4) on hc_down / hc_up.
 * Preserves h_state intact; outputs mixed_input[D] and optional injection_weights[4]. */
static int qw4_hc_mix_input(
    ScarQw4CpuEngine* eng,
    const Qw4RawSlot* hc_norm,
    const Qw4MatSlot* hc_down,
    const Qw4MatSlot* hc_up,
    const Qw4RawSlot* hc_inject_opt,
    uint32_t hc_lowrank,
    float* out_mixed,
    float* out_inj_opt
) {
    if (eng == NULL || hc_norm == NULL || hc_down == NULL || hc_up == NULL || out_mixed == NULL) return -1;
    const uint32_t D  = eng->info.d_model;
    const uint32_t H4 = 4u * D;
    float* h_norm  = eng->h_tmp;
    float* low     = eng->work_a;
    float* mix_raw = eng->work_c;
    qw4_rms_norm_2e_f32(eng->h_state, (const float*)hc_norm->ptr, 4u, D, 1, 1, h_norm);
    if (qw4_mat_gemv_f32(hc_down, h_norm, low, &eng->gemv_scratch) != 0) return -1;
    for (uint32_t i = 0u; i < hc_lowrank; ++i) {
        low[i] = scar_core_c1_x_logistic_f32(
            scar_clamp_f64_to_f32((double)scar_core_sanitize_f32(low[i]) * (double)SCAR_QW4_HC4_MEAN_SCALE_F32));
    }
    if (qw4_mat_gemv_f32(hc_up, low, mix_raw, &eng->gemv_scratch) != 0) return -1;
    for (uint32_t c = 0u; c < D; ++c) {
        out_mixed[c] = scar_core_qw4_hc4_contract_2e_f32(
            h_norm[0u * D + c], h_norm[1u * D + c], h_norm[2u * D + c], h_norm[3u * D + c],
            mix_raw[0u * D + c], mix_raw[1u * D + c], mix_raw[2u * D + c], mix_raw[3u * D + c]);
    }
    if (hc_inject_opt != NULL && hc_inject_opt->present && out_inj_opt != NULL) {
        float inj_raw[4];
        scar_qw4_raw_f16_matvec(hc_inject_opt->ptr, 4u, H4, h_norm, inj_raw);
        for (uint32_t s = 0u; s < 4u; ++s) {
            out_inj_opt[s] = 2.0f * scar_core_c1_logistic_f32(scar_clamp_f64_to_f32((double)inj_raw[s] * (double)SCAR_QW4_HC4_MEAN_SCALE_F32));
        }
    }
    return 0;
}

/* ============================================================================
 * 6. Full Token Step + Sovereign Tsallis-1.5 / 0xFFFFFFFFu / Noble-8 QMC Readout
 * ============================================================================ */

int scar_qw4_cpu_step_token_ex(
    ScarQw4CpuEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == NULL || token_id >= eng->info.vocab_size || eng->step_idx >= SCAR_QW4_STATE_MAX_STEP_IDX) return -1;
    if (scar_qw4_validate_step_flags_ex(step_flags, eng->cfg.num_ring_banks, out_logits_opt) != 0) return -1;
    const int skip_readout = ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u) ? 1 : 0;
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;

    /* Prepare EOS-safe 3-token PLE history (committed ONLY after step succeeds!) */
    uint32_t step_ple_hist[3];
    uint32_t commit_ple_hist[3];
    scar_qw4_ple_step_hist(
        eng->ple_tok_hist, token_id,
        eng->has_bpe, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, V,
        step_ple_hist, commit_ple_hist);

    /* 1. O(1) embed_tokens single-row decode (zero full-vocab materialization; supports RAW_FP16 & SC2D_BLOB!) */
    if (eng->embed_tokens.is_raw_f16) {
        const uint8_t* erow = eng->embed_tokens.raw_ptr + ((size_t)token_id * (size_t)D) * 2u;
        scar_unpack_le16_to_f32_sanitized(erow, D, eng->h_state);
    } else {
        const uint32_t ebpr = eng->embed_tokens.view.blocks_per_row;
        for (uint32_t cb = 0u; cb < ebpr; ++cb) {
            float blk64[64];
            if (scar_v6_read_2d_block_o1(&eng->embed_tokens.view, token_id, cb, blk64) != 0) return -1;
            uint32_t c0 = cb << 6;
            uint32_t valid = (c0 + 64u <= D) ? 64u : (D - c0);
            memcpy(eng->h_state + c0, blk64, (size_t)valid * sizeof(float));
        }
    }
    for (uint32_t s = 1u; s < eng->info.hc_count; ++s) {
        memcpy(eng->h_state + (size_t)s * (size_t)D, eng->h_state, (size_t)D * sizeof(float));
    }

    /* 2. 40-Layer Sovereign Forward Pass (DeltaNet + SCache MH O(1) + MoE + PLE + HC) */
    double innov_sum = 0.0;
    uint32_t innov_cnt = 0u;
    uint32_t uscar_hits = 0u;
    uint32_t hier_pruned_blocks = 0u;

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4CpuLayer* ly = &eng->layers[l];
        if (ly->has_ple) {
            if (qw4_run_ple_engram(eng, ly, step_ple_hist) != 0) return -1;
        }

        /* Attention / Recurrence sublayer */
        if (ly->has_deltanet || ly->has_scache) {
            if (ly->has_hc) {
                if (qw4_hc_mix_input(eng, &ly->hc_attn_norm, &ly->hc_attn_down, &ly->hc_attn_up,
                                     &ly->hc_attn_inject, ly->hc_lowrank, eng->x_in, eng->hc_inj) != 0) return -1;
            } else {
                memcpy(eng->x_in, eng->h_state, (size_t)D * sizeof(float));
            }
            if (ly->input_norm.present) {
                qw4_rms_norm_2e_f32(eng->x_in, (const float*)ly->input_norm.ptr, 1u, D, 1, 0, eng->x_norm);
            } else {
                memcpy(eng->x_norm, eng->x_in, (size_t)D * sizeof(float));
            }
            if (ly->has_deltanet) {
                if (qw4_run_deltanet_layer(eng, ly, eng->x_norm, eng->sub_out) != 0) return -1;
            } else {
                float inv = 0.0f;
                int is_anc = (l == eng->uscar_anchor_layer) ? 1 : 0;
                if (qw4_run_scache_mh_layer(eng, ly, step_flags, is_anc, eng->x_norm, eng->sub_out,
                                            &inv, &uscar_hits, &hier_pruned_blocks) != 0) return -1;
                innov_sum += (double)inv;
                innov_cnt++;
            }
            for (uint32_t s = 0u; s < eng->info.hc_count; ++s) {
                double iw = ly->has_hc ? (double)eng->hc_inj[s] : 1.0;
                float* hs = eng->h_state + (size_t)s * (size_t)D;
                for (uint32_t c = 0u; c < D; ++c) {
                    hs[c] = scar_clamp_f64_to_f32((double)hs[c] + iw * (double)eng->sub_out[c]);
                }
            }
        }

        /* MoE sublayer */
        if (ly->has_moe) {
            if (ly->has_hc) {
                if (qw4_hc_mix_input(eng, &ly->hc_mlp_norm, &ly->hc_mlp_down, &ly->hc_mlp_up,
                                     &ly->hc_mlp_inject, ly->hc_lowrank, eng->x_in, eng->hc_inj) != 0) return -1;
            } else {
                memcpy(eng->x_in, eng->h_state, (size_t)D * sizeof(float));
            }
            if (ly->post_attn_norm.present) {
                qw4_rms_norm_2e_f32(eng->x_in, (const float*)ly->post_attn_norm.ptr, 1u, D, 1, 0, eng->x_norm);
            } else {
                memcpy(eng->x_norm, eng->x_in, (size_t)D * sizeof(float));
            }
            if (qw4_run_moe_layer(eng, l, ly, eng->x_norm, eng->sub_out) != 0) return -1;
            for (uint32_t s = 0u; s < eng->info.hc_count; ++s) {
                double iw = ly->has_hc ? (double)eng->hc_inj[s] : 1.0;
                float* hs = eng->h_state + (size_t)s * (size_t)D;
                for (uint32_t c = 0u; c < D; ++c) {
                    hs[c] = scar_clamp_f64_to_f32((double)hs[c] + iw * (double)eng->sub_out[c]);
                }
            }
        }
    }

    uint32_t chosen = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    uint32_t is_vac = 0u;
    uint32_t supp   = 0u;
    float    max_p  = 0.0f;
    float    cap_m8 = 0.0f;

    if (skip_readout) {
        /* Skip FINAL_HC/final_norm/lm_head/sampler on non-final prefill tokens while committing identical O(1) state! */
        memcpy(eng->ple_tok_hist, commit_ple_hist, sizeof(eng->ple_tok_hist));
        eng->recent_tokens[eng->recent_pos] = token_id;
        eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
        if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;
    } else {
        /* 3. Root output contraction (hyper_connection_mixer OR HC collapse) + optional final_norm -> lm_head */
        if (eng->has_final_hc) {
            float* dst_out = eng->final_norm.present ? eng->x_in : eng->x_norm;
            if (qw4_hc_mix_input(eng, &eng->final_hc_norm, &eng->final_hc_down, &eng->final_hc_up,
                                 NULL, eng->final_hc_lowrank, dst_out, NULL) != 0) return -1;
            if (eng->final_norm.present) {
                qw4_rms_norm_2e_f32(eng->x_in, (const float*)eng->final_norm.ptr, 1u, D, 1, 0, eng->x_norm);
            }
        } else {
            if (eng->info.hc_count > 1u) {
                float inv_hc = 1.0f / (float)eng->info.hc_count;
                for (uint32_t c = 0u; c < D; ++c) {
                    double acc = 0.0;
                    for (uint32_t s = 0u; s < eng->info.hc_count; ++s) acc += (double)eng->h_state[s * D + c];
                    eng->x_in[c] = scar_clamp_f64_to_f32(acc * (double)inv_hc);
                }
            } else {
                memcpy(eng->x_in, eng->h_state, (size_t)D * sizeof(float));
            }
            if (eng->final_norm.present) {
                qw4_rms_norm_2e_f32(eng->x_in, (const float*)eng->final_norm.ptr, 1u, D, 1, 0, eng->x_norm);
            } else {
                memcpy(eng->x_norm, eng->x_in, (size_t)D * sizeof(float));
            }
        }
        if (qw4_mat_gemv_f32(&eng->lm_head, eng->x_norm, eng->logits_buf, &eng->gemv_scratch) != 0) return -1;
        memcpy(eng->ple_tok_hist, commit_ple_hist, sizeof(eng->ple_tok_hist));
        if (out_logits_opt != NULL) {
            memcpy(out_logits_opt, eng->logits_buf, (size_t)V * sizeof(float));
        }

        /* Update O(1) recent-token ring BEFORE sampling so the current token_id is immediately repulsed! */
        eng->recent_tokens[eng->recent_pos] = token_id;
        eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
        if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;

        /* 4. Sovereign Post-Transformer Readout: Anti-Loop + Tsallis-1.5 + Vacuum 0xFFFFFFFFu + Noble-8 QMC */
        int any_finite = 0;
        for (uint32_t i = 0u; i < V; ++i) {
            if (scar_isfinite_f32(eng->logits_buf[i])) { any_finite = 1; break; }
        }
        is_vac = 1u;

        if (any_finite) {
            const float inv_t = scar_core_qw4_sanitize_inv_temp_f32(eng->cfg.inv_temp);
            if (eng->cfg.anti_loop_pen > 0.0f) {
                /* Presence-once pre-temp repulsion: raw-logit scale invariant across --temp 0..inf */
                for (uint32_t r = 0u; r < eng->recent_len; ++r) {
                    uint32_t rt = eng->recent_tokens[r];
                    if (rt >= V) continue;
                    int seen = 0;
                    for (uint32_t p = 0u; p < r; ++p) {
                        if (eng->recent_tokens[p] == rt) { seen = 1; break; }
                    }
                    if (!seen) {
                        eng->logits_buf[rt] = scar_clamp_f64_to_f32(
                            (double)scar_core_sanitize_f32(eng->logits_buf[rt]) - (double)eng->cfg.anti_loop_pen);
                    }
                }
            }
            if (eng->cfg.reactive_anti_loop != 0) {
                uint32_t loop_next = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                uint32_t cyc_p = scar_qw4_detect_recent_cycle(eng->recent_tokens, eng->recent_len, eng->recent_pos, &loop_next);
                float r_pen = scar_qw4_reactive_pen_f32(eng->cfg.reactive_anti_loop, cyc_p, eng->cfg.anti_loop_pen);
                if (r_pen > 0.0f) {
                    uint32_t cyc_toks[SCAR_QW4_REACTIVE_MAX_PERIOD];
                    for (uint32_t k = 0u; k < cyc_p; ++k) {
                        cyc_toks[k] = eng->recent_tokens[scar_core_qw4_recent_chron_idx(eng->recent_len, eng->recent_pos, k)];
                    }
                    for (uint32_t k = 0u; k < cyc_p; ++k) {
                        uint32_t ct = cyc_toks[k];
                        if (ct >= V) continue;
                        int seen = 0;
                        for (uint32_t p = 0u; p < k; ++p) {
                            if (cyc_toks[p] == ct) { seen = 1; break; }
                        }
                        if (!seen) {
                            eng->logits_buf[ct] = scar_clamp_f64_to_f32(
                                (double)scar_core_sanitize_f32(eng->logits_buf[ct]) - (double)r_pen);
                        }
                    }
                    if (loop_next < V) {
                        eng->logits_buf[loop_next] = scar_clamp_f64_to_f32(
                            (double)scar_core_sanitize_f32(eng->logits_buf[loop_next]) - (double)r_pen);
                    }
                }
            }
            if (inv_t == 1.0f) {
                for (uint32_t i = 0u; i < V; ++i) {
                    eng->logits_buf[i] = scar_core_sanitize_f32(eng->logits_buf[i]);
                }
            } else {
                for (uint32_t i = 0u; i < V; ++i) {
                    eng->logits_buf[i] = scar_clamp_f64_to_f32(
                        (double)scar_core_sanitize_f32(eng->logits_buf[i]) * (double)inv_t);
                }
            }
            if (V > 1u) {
                float zmax_f32 = 0.0f;
                float scaled_m8 = scar_top8_cap_margin_zmax_f32(eng->logits_buf, V, &zmax_f32);
                cap_m8 = scar_core_qw4_unscale_m8_2e_f32(scaled_m8, inv_t);
                if (eng->cfg.auto_cap_gain > 0.0f) {
                    float gain = scar_core_qw4_adaptive_inv_temp_f32(1.0f, eng->cfg.auto_cap_gain, cap_m8);
                    /* Wave 2J-1b: Pre-cap_gain exact 1-pass Tsallis-1.5 vacuum guard (prevents noise sharpening from masking 0xFFFFFFFFu abstention!). */
                    if (gain != 1.0f && eng->cfg.vacuum_kappa > 0.0f) {
                        if (eng->cfg.vacuum_kappa > 1.0f) {
                            gain = 1.0f;
                        } else {
                            float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(eng->cfg.vacuum_kappa);
                            double s_vac = 0.0;
                            for (uint32_t i = 0u; i < V; ++i) {
                                s_vac += (double)scar_core_tsallis15_vac_term_f32(eng->logits_buf[i], zmax_f32, sqrt_k);
                            }
                            if (scar_core_tsallis15_vac_allows_cap_gain_f32((float)s_vac) == 0) gain = 1.0f;
                        }
                    }
                    if (gain != 1.0f) {
                        double zmax = (double)zmax_f32;
                        for (uint32_t i = 0u; i < V; ++i) {
                            eng->logits_buf[i] = scar_clamp_f64_to_f32(((double)eng->logits_buf[i] - zmax) * (double)gain);
                        }
                    }
                }
            }
            if (V == 1u) {
                eng->probs_buf[0] = 1.0f;
            } else {
                float tok_lam = 0.0f;
                scar_tsallis15_probs_f32(eng->logits_buf, eng->probs_buf, &tok_lam, (int)V);
            }
            for (uint32_t i = 0u; i < V; ++i) {
                float pr = eng->probs_buf[i];
                if (pr > 0.0f) {
                    supp++;
                    if (pr > max_p) max_p = pr;
                }
            }
            if (supp > 0u && !(max_p < eng->cfg.vacuum_kappa)) {
                float u_qmc = scar_core_noble8_qmc_u01_f32(eng->step_idx, 0, 0);
                double cdf = 0.0;
                uint32_t last_supp = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                for (uint32_t i = 0u; i < V; ++i) {
                    float pr = eng->probs_buf[i];
                    if (pr > 0.0f) {
                        last_supp = i;
                        cdf += (double)pr;
                        if (cdf >= (double)u_qmc) {
                            chosen = i;
                            break;
                        }
                    }
                }
                if (chosen == SCAR_QW4_VACUUM_TOKEN_SENTINEL) chosen = last_supp;
                is_vac = (chosen == SCAR_QW4_VACUUM_TOKEN_SENTINEL) ? 1u : 0u;
            }
        }
    }

    if (out_metrics != NULL) {
        out_metrics->chosen_token      = chosen;
        out_metrics->is_vacuum         = is_vac;
        out_metrics->support_size      = supp;
        out_metrics->uscar_hits        = uscar_hits;
        out_metrics->max_prob          = max_p;
        out_metrics->scache_innovation = (innov_cnt > 0u) ? (float)(innov_sum / (double)innov_cnt) : 0.0f;
        out_metrics->state_bytes       = eng->cur_state_bytes;
        out_metrics->delta_bytes       = (int64_t)(eng->cur_state_bytes - eng->init_state_bytes);
        out_metrics->step_idx          = eng->step_idx;
        out_metrics->batch_uscar_hits    = (uint64_t)uscar_hits;
        out_metrics->cap_margin_m8       = cap_m8;
        out_metrics->hier_pruned_blocks  = hier_pruned_blocks;
    }
    eng->step_idx++;
    return 0;
}

int scar_qw4_cpu_step_token(
    ScarQw4CpuEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_cpu_step_token_ex(eng, token_id, 0u, out_logits_opt, out_metrics);
}

int scar_qw4_cpu_prefill_tokens(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
) {
    if (eng == NULL || eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_prefill_args_ex(token_ids, count, eng->info.vocab_size, step_flags, eng->cfg.num_ring_banks, out_last_logits_opt) != 0) {
        return -1;
    }
    uint64_t batch_hits = 0ULL;
    for (uint32_t i = 0u; i < count; ++i) {
        const int is_last = (i + 1u == count) ? 1 : 0;
        const uint32_t f = is_last ? step_flags : (step_flags | SCAR_QW4_STEP_SKIP_READOUT);
        ScarQw4StepMetrics step_m;
        ScarQw4StepMetrics* mp = is_last ? out_last_metrics : (out_last_metrics != NULL ? &step_m : NULL);
        if (scar_qw4_cpu_step_token_ex(
                eng, token_ids[i], f,
                is_last ? out_last_logits_opt : NULL,
                mp) != 0) {
            return -1;
        }
        if (mp != NULL) {
            batch_hits += (uint64_t)mp->uscar_hits;
        }
    }
    if (out_last_metrics != NULL) {
        out_last_metrics->batch_uscar_hits = batch_hits;
    }
    return 0;
}

int scar_qw4_spec_verify_seq_cb(
    void* ctx,
    ScarQw4StepTokenExFn step_fn,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
) {
    if (out_n_accepted != NULL) *out_n_accepted = 0u;
    if (ctx == NULL || step_fn == NULL || token_ids == NULL || out_metrics == NULL ||
        out_n_accepted == NULL || count == 0u || count > SCAR_QW4_SPEC_MAX_BATCH) {
        return -1;
    }
    uint32_t n_acc = 0u;
    for (uint32_t b = 0u; b < count; ++b) {
        if (step_fn(ctx, token_ids[b], step_flags, NULL, &out_metrics[b]) != 0) {
            return -1;
        }
        n_acc = b + 1u;
        if (b + 1u < count) {
            if (!scar_core_qw4_spec_accept_match(
                    out_metrics[b].is_vacuum, out_metrics[b].chosen_token, token_ids[b + 1u])) {
                break;
            }
        }
    }
    *out_n_accepted = n_acc;
    return 0;
}

static int qw4_cpu_spec_step_cb(
    void* ctx,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_cpu_step_token_ex((ScarQw4CpuEngine*)ctx, token_id, step_flags, out_logits_opt, out_metrics);
}

int scar_qw4_cpu_spec_verify_tokens(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
) {
    if (out_n_accepted != NULL) *out_n_accepted = 0u;
    if (eng == NULL || eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_spec_verify_args(
            token_ids, count, eng->info.vocab_size, step_flags,
            eng->cfg.num_ring_banks, out_metrics, out_n_accepted) != 0) {
        return -1;
    }
    return scar_qw4_spec_verify_seq_cb(
        eng, qw4_cpu_spec_step_cb, token_ids, count, step_flags, out_metrics, out_n_accepted);
}

int scar_qw4_cpu_collect_calib_stats(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
) {
    if (eng == NULL) return -1;
    const uint32_t L = eng->info.num_layers;
    const uint32_t D = eng->info.d_model;
    const uint32_t E = eng->info.num_experts;
    if (scar_qw4_validate_collect_calib_args(
            token_ids, count, eng->info.vocab_size, L, D, E, out_gu_col_rms, out_exp_mass) != 0) {
        return -1;
    }
    if (scar_qw4_cpu_reset_state(eng) != 0) return -1;

    size_t gu_cnt = (size_t)L * (size_t)D;
    double* gu_sq = (double*)calloc(gu_cnt, sizeof(double));
    double* exp_m = (E > 0u) ? (double*)calloc((size_t)L * (size_t)E, sizeof(double)) : NULL;
    if (gu_sq == NULL || (E > 0u && exp_m == NULL)) {
        free(gu_sq);
        free(exp_m);
        (void)scar_qw4_cpu_reset_state(eng);
        return -1;
    }

    eng->cal_gu_sq    = gu_sq;
    eng->cal_exp_mass = exp_m;
    int rc = scar_qw4_cpu_prefill_tokens(
        eng, token_ids, count, SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR, NULL, NULL);
    eng->cal_gu_sq    = NULL;
    eng->cal_exp_mass = NULL;

    if (rc == 0) {
        const double inv_n = 1.0 / (double)count;
        for (size_t i = 0u; i < gu_cnt; ++i) {
            out_gu_col_rms[i] = scar_qw4_calib_sq_to_rms_f32(gu_sq[i], inv_n);
        }
        if (E > 0u && out_exp_mass != NULL) {
            size_t real_exp_cnt = (size_t)L * (size_t)E;
            for (size_t i = 0u; i < real_exp_cnt; ++i) {
                out_exp_mass[i] = scar_qw4_calib_mass_to_f32(exp_m[i]);
            }
        }
    }

    free(gu_sq);
    free(exp_m);
    if (scar_qw4_cpu_reset_state(eng) != 0) return -1;
    return rc;
}

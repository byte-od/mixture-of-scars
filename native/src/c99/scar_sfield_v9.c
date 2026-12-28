/*
 * native/src/c99/scar_sfield_v9.c
 *
 * Sovereign Titan .sfield.scar v9/v10 ("SCARFDv9" / "SCARFD10") Crystal-Only
 * Model Builder, Law-1 Layout/CRC32 Verifier, and 7-Axis Isometric Geodesic
 * Expander (libscar_titan, Paper 2a).
 *
 * Extracted from scar_container.c in Phase 1 so libscar_core has zero dependency
 * on libscar_titan (PPMI-1.5 seed stays strictly intra-libscar_titan).
 */

#include "scar_math_2e.h"
#include "scar_model_layout.h"
#include "scar_codec_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* Packs a float matrix [rows, cols] into 2-bit ternary [rows, (cols+3)/4] at threshold 0.68 * rms */
static void scar_quantize_and_pack_ternary_2bit(const float* src, int rows, int cols, uint8_t* dst_packed) {
    int n_bytes_row = (int)scar_ternary_row_bytes((uint32_t)cols);
    for (int r = 0; r < rows; ++r) {
        const float* row = src + (size_t)r * (size_t)cols;
        double sum2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum2 += (double)row[c] * (double)row[c];
        }
        float rms = (float)sqrt(sum2 / (double)(cols > 0 ? cols : 1));
        float thresh = SCAR_TERNARY_THRESH_RMS_COEFF * rms;
        uint8_t* p_out = dst_packed + (size_t)r * (size_t)n_bytes_row;
        for (int k = 0; k < n_bytes_row; ++k) {
            int base = k << 2;
            int8_t t0 = (base + 0 < cols) ? scar_quantize_ternary_elem(row[base + 0], thresh) : 0;
            int8_t t1 = (base + 1 < cols) ? scar_quantize_ternary_elem(row[base + 1], thresh) : 0;
            int8_t t2 = (base + 2 < cols) ? scar_quantize_ternary_elem(row[base + 2], thresh) : 0;
            int8_t t3 = (base + 3 < cols) ? scar_quantize_ternary_elem(row[base + 3], thresh) : 0;
            p_out[k] = scar_pack_ternary4(t0, t1, t2, t3);
        }
    }
}

/* Closed-form T=0 Harmonic -> Gosset E8-MultiShell (1.25 bpw) + SVD Residual 2-Bit Ternary Scar Healer */
static int scar_seed_e8_ternary_operator(
    int O,
    int I,
    int r_s,
    float tau_base,
    uint64_t seed,
    uint8_t* out_codes_u8,
    uint16_t* out_shells_u16,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_scar
) {
    if (out_codes_u8 == NULL || out_shells_u16 == NULL || O <= 0 || I <= 0 || (I & 63) != 0) {
        return -1;
    }
    scar_ensure_global_luts();
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();
    const float* signs64 = scar_get_canonical_signs64();

    float* w_unit = (float*)malloc((size_t)O * (size_t)I * sizeof(float));
    if (w_unit == NULL) {
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(w_unit, O, I, seed);

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    int n_groups8 = I >> 3;
    int n_blk64   = I >> 6;

    /* Rotate w_unit in-place to w_rot_unit = FWHT64(w_unit * signs), encode E8-MultiShell, form residual R_rot */
    for (int o = 0; o < O; ++o) {
        float* row = w_unit + (size_t)o * (size_t)I;
        scar_simd_fwht64_batch_f32(row, (size_t)n_blk64, signs64);
        uint8_t* c_row = out_codes_u8 + (size_t)o * (size_t)n_groups8;
        uint16_t* sh_row = out_shells_u16 + (size_t)o * (size_t)n_blk64;
        for (int b64 = 0; b64 < n_blk64; ++b64) {
            uint8_t sh8[8];
            for (int g8 = 0; g8 < 8; ++g8) {
                int g = (b64 << 3) + g8;
                float v8[8];
                for (int d = 0; d < 8; ++d) {
                    v8[d] = row[(g << 3) + d] * sqrt_i;
                }
                uint8_t sh2 = 0u;
                uint8_t code = scar_core_conway_sloane_encode_vec8_ms(v8, &sh2);
                c_row[g] = code;
                sh8[g8] = sh2;
                float mu = (code != 0u) ? scar_core_e8_ms_shell_mul_f32((uint32_t)sh2) : 0.0f;
                const float* lu = lut_e8[code];
                for (int d = 0; d < 8; ++d) {
                    /* Residual in rotated unit space scaled by tau_base against true MultiShell crystal */
                    row[(g << 3) + d] = tau_base * (row[(g << 3) + d] - (mu * lu[d]) * inv_sqrt_i);
                }
            }
            sh_row[b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8);
        }
    }

    *out_gamma_scar = 0.0f;
    if (r_s > 0 && out_ta_2bit != NULL && out_tb_2bit != NULL) {
        /* 2-step deterministic subspace power iteration + One-Sided Jacobi SVD on R_rot * V_basis */
        int r_eff = r_s;
        if (r_eff > O) r_eff = O;
        if (r_eff > I) r_eff = I;

        float* v_basis = (float*)malloc((size_t)r_s * (size_t)I * sizeof(float));
        float* b_proj  = (float*)malloc((size_t)O * (size_t)r_s * sizeof(float));
        double* b_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* u_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* s_f64  = (double*)malloc((size_t)r_eff * sizeof(double));
        double* vf_f64 = (double*)malloc((size_t)r_eff * (size_t)r_eff * sizeof(double));

        if (!(v_basis && b_proj && b_f64 && u_f64 && s_f64 && vf_f64)) {
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            return -1;
        }
        scar_build_harmonic_unit_frame_f32(v_basis, r_s, I, seed ^ 0x517CC1B727220A95ULL);
        for (int it = 0; it < 2; ++it) {
            /* b_proj [O, r_eff] = R_rot @ v_basis^T */
            for (int o = 0; o < O; ++o) {
                const float* r_row = w_unit + (size_t)o * (size_t)I;
                for (int k = 0; k < r_eff; ++k) {
                    b_proj[(size_t)o * (size_t)r_eff + (size_t)k] = scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
                }
            }
            /* v_basis [r_eff, I] = b_proj^T @ R_rot + MGS2 */
            for (int k = 0; k < r_eff; ++k) {
                float* vk = v_basis + (size_t)k * (size_t)I;
                memset(vk, 0, (size_t)I * sizeof(float));
                for (int o = 0; o < O; ++o) {
                    float bo = b_proj[(size_t)o * (size_t)r_eff + (size_t)k];
                    const float* r_row = w_unit + (size_t)o * (size_t)I;
                    scar_simd_axpy_f32(bo, r_row, vk, I);
                }
                for (int j = 0; j < k; ++j) {
                    const float* vj = v_basis + (size_t)j * (size_t)I;
                    float p = scar_simd_dot_f32(vk, vj, I);
                    scar_simd_axpy_f32(-p, vj, vk, I);
                }
                scar_unit_row_2e_f32(vk, vk, I, SCAR_UNIT_NORM_EPS_F32);
            }
        }
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            for (int k = 0; k < r_eff; ++k) {
                b_f64[(size_t)o * (size_t)r_eff + (size_t)k] = (double)scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
            }
        }
        scar_jacobi_svd_tall_f64(O, r_eff, b_f64, u_f64, s_f64, vf_f64);

        float* a_dir = (float*)calloc((size_t)r_s * (size_t)I, sizeof(float));
        float* b_dir = (float*)calloc((size_t)O * (size_t)r_s, sizeof(float));
        if (!(a_dir && b_dir)) {
            free(a_dir);
            free(b_dir);
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            return -1;
        }
        for (int k = 0; k < r_eff; ++k) {
            float rt_s = (float)sqrt(fmax(s_f64[k], 1e-12));
            for (int o = 0; o < O; ++o) {
                b_dir[(size_t)o * (size_t)r_s + (size_t)k] = (float)u_f64[(size_t)o * (size_t)r_eff + (size_t)k] * rt_s;
            }
            for (int c = 0; c < I; ++c) {
                double ac = 0.0;
                for (int j = 0; j < r_eff; ++j) {
                    ac += vf_f64[(size_t)j * (size_t)r_eff + (size_t)k] * (double)v_basis[(size_t)j * (size_t)I + (size_t)c];
                }
                a_dir[(size_t)k * (size_t)I + (size_t)c] = (float)ac * rt_s;
            }
        }
        scar_quantize_and_pack_ternary_2bit(a_dir, r_s, I, out_ta_2bit);
        scar_quantize_and_pack_ternary_2bit(b_dir, O, r_s, out_tb_2bit);

        /* Closed-form LS gain gamma_scar via O((O + I) * r_s^2) Gram trace + SIMD dots:
         *   num = sc_ba * <R_rot, B_t @ A_t>_F = sc_ba * sum_{o, k} B_t[o, k] * <R_rot[o], A_t[k]>
         *   den = sc_ba^2 * ||B_t @ A_t||_F^2  = sc_ba^2 * tr((B_t^T B_t) (A_t A_t^T)) */
        int r_cap = (r_s <= 256) ? r_s : 256;
        for (int k = 0; k < r_cap; ++k) {
            const uint8_t* ta_row = out_ta_2bit + (size_t)k * (size_t)scar_ternary_row_bytes((uint32_t)I);
            float* ak = a_dir + (size_t)k * (size_t)I;
            scar_unpack_ternary_row_f32(ta_row, (uint32_t)I, ak);
        }
        for (int o = 0; o < O; ++o) {
            const uint8_t* tb_row = out_tb_2bit + (size_t)o * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
            float* bo = b_dir + (size_t)o * (size_t)r_s;
            scar_unpack_ternary_row_f32(tb_row, (uint32_t)r_cap, bo);
        }
        double num = 0.0, den = 0.0;
        double sc_ba = 1.0 / sqrt((double)I * (double)r_s);
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            const float* bo = b_dir + (size_t)o * (size_t)r_s;
            for (int k = 0; k < r_cap; ++k) {
                if (bo[k] != 0.0f) {
                    double dot_ra = (double)scar_simd_dot_f32(r_row, a_dir + (size_t)k * (size_t)I, I);
                    num += sc_ba * (double)bo[k] * dot_ra;
                }
            }
        }
        for (int k = 0; k < r_cap; ++k) {
            const float* ak = a_dir + (size_t)k * (size_t)I;
            for (int j = 0; j <= k; ++j) {
                double ga = (double)scar_simd_dot_f32(ak, a_dir + (size_t)j * (size_t)I, I);
                double gb = 0.0;
                for (int o = 0; o < O; ++o) {
                    gb += (double)b_dir[(size_t)o * (size_t)r_s + (size_t)k] *
                          (double)b_dir[(size_t)o * (size_t)r_s + (size_t)j];
                }
                double term = (sc_ba * sc_ba) * ga * gb;
                den += (k == j) ? term : (2.0 * term);
            }
        }
        *out_gamma_scar = (den > 1e-12 && num > 0.0) ? (float)(num / den) : 0.05f;
        free(a_dir);
        free(b_dir);
        free(v_basis);
        free(b_proj);
        free(b_f64);
        free(u_f64);
        free(s_f64);
        free(vf_f64);
    }

    free(w_unit);
    return 0;
}

typedef struct {
    ScarTensorDescV9* descs;
    size_t count;
    size_t cap;
    uint64_t cur_offset;
} ScarDescBuilderV9;

static ScarTensorDescV9* scar_v9_reserve_desc(
    ScarDescBuilderV9* b,
    uint16_t kind,
    uint16_t layer_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    float tau_base,
    float gamma_scar,
    uint64_t byte_len,
    const char* name
) {
    if (b->count >= b->cap) return NULL;
    ScarTensorDescV9* d = &b->descs[b->count++];
    memset(d, 0, sizeof(*d));
    d->kind = kind;
    d->layer_id = layer_id;
    d->rows = rows;
    d->cols = cols;
    d->rank = rank;
    d->tau_base = tau_base;
    d->gamma_scar = gamma_scar;
    b->cur_offset = SCAR_ALIGN64_U64(b->cur_offset);
    d->byte_offset = b->cur_offset;
    d->byte_len = byte_len;
    b->cur_offset += SCAR_ALIGN64_U64(byte_len > 0 ? byte_len : 64ULL);
    if (name != NULL) {
        size_t nl = strlen(name);
        if (nl > 19u) nl = 19u;
        memcpy(d->name, name, nl);
    }
    return d;
}

typedef struct {
    uint32_t V, df, dw, db, dk, G, M, rb, rs, E, rm;
    int      want_vp, want_gu, want_bs, want_p3d, want_tri, want_p3v, want_mix;
    uint32_t golden_caps;
    uint32_t head_bus_caps;
    uint32_t out_bus_biorth_bkts;
    float    s1_g0_theta;
    float    s2_surprise_theta;
    float    vacuum_kappa;
    float    f2_coalesce_theta;
    float    mos_topk_f32;
    float    tau_qkv, tau_tri, tau_p3v, tau_flow, tau_mix;
    const uint8_t* cycle_has_mem; /* Optional [M] bitmap (m in 1..M-1) for CYCLE_MEM_QKV(m) */
} ScarV9ModelDescLayoutSpec;

static void scar_v9_reserve_model_descriptors(ScarDescBuilderV9* bld, const ScarV9ModelDescLayoutSpec* sp) {
    const uint32_t V   = sp->V;
    const uint32_t df  = sp->df;
    const uint32_t dw  = sp->dw;
    const uint32_t db  = sp->db;
    const uint32_t dk  = sp->dk;
    const uint32_t G   = sp->G;
    const uint32_t M   = sp->M;
    const uint32_t rb  = sp->rb;
    const uint32_t rs  = sp->rs;
    const uint32_t E   = sp->E;
    const uint32_t rm  = sp->rm;

    const uint32_t in_qkv  = df + dw;
    const uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    const uint32_t in_ff   = scar_model_flow_cond_cols(dw, db);
    const uint32_t out_ff  = 2u * df * rb;
    const uint32_t in_fw   = scar_model_flow_cond_cols(df, db);
    const uint32_t out_fw  = 2u * dw * rb;

    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_FORM_POLES,   V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "byte_form_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_WORLD_POLES,  V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "byte_world_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_REFLEX_POLES,      V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "reflex_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_FORM_ANCHORS,  V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "out_form_anchors");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_WORLD_ANCHORS, V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "out_world_anchors");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V,  db, sp->out_bus_biorth_bkts, 1.0f, 0.0f, (uint64_t)V * db * 4ULL, "out_bus_anchors");
    if (sp->want_vp) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,    1,  dw, 0, sp->s1_g0_theta, sp->s2_surprise_theta, (uint64_t)dw * 4ULL, "value_pole");
    }
    if (sp->want_gu) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_GOLDEN_U_LANG, SCAR_GOLDEN_SLICE_ROWS,  dw, sp->golden_caps, sp->s1_g0_theta, sp->s2_surprise_theta, (uint64_t)SCAR_GOLDEN_SLICE_ROWS * dw * 4ULL, "golden_u_lang");
    }
    if (sp->want_bs) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_BEHRENS_SCHARF, SCAR_BEHRENS_TOTAL_ROWS, dk, 0, 1.0f, 0.0f, (uint64_t)SCAR_BEHRENS_TOTAL_ROWS * dk * 4ULL, "behrens_scharf");
    }
    scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_HEAD_SCALARS,     SCAR_HS_COUNT,   1, sp->head_bus_caps, sp->vacuum_kappa, sp->f2_coalesce_theta, (uint64_t)SCAR_HS_COUNT * 4ULL, "head_scalars");
    if (sp->want_p3d) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES, SCAR_P3D_NUM_ANCHORS, dw + 3u, 0, 1.0f, 0.0f, (uint64_t)SCAR_P3D_NUM_ANCHORS * (dw + 3u) * 4ULL, "point3d_poles");
    }

    scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_BUS_QKV_E8, out_qkv, in_qkv, rs, sp->tau_qkv, 0.0f, scar_op_e8_ms_slab_bytes(out_qkv, in_qkv), "bus_qkv_e8");
    if (rs > 0u) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_A, rs, in_qkv, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_qkv), "bus_qkv_ta");
        scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_B, out_qkv, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_qkv, rs), "bus_qkv_tb");
    }

    if (sp->want_tri) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_TRI_COMPASS_E8, db, 3u * dw, rs, sp->tau_tri, 0.0f, scar_op_e8_ms_slab_bytes(db, 3u * dw), "tri_compass_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_A, rs, 3u * dw, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, 3u * dw), "tri_compass_ta");
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_B, db, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(db, rs), "tri_compass_tb");
        }
    }
    if (sp->want_p3v) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_POINT3D_VEL_E8, 64u, dw + 64u, rs, sp->tau_p3v, 0.0f, scar_op_e8_ms_slab_bytes(64u, dw + 64u), "point3d_vel_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_POINT3D_VEL_TA, rs, dw + 64u, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, dw + 64u), "point3d_vel_ta");
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_POINT3D_VEL_TB, 64u, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(64u, rs), "point3d_vel_tb");
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        char nm[32];
        snprintf(nm, sizeof(nm), "flow_f_e8_c%u", m);
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_F_E8(m), out_ff, in_ff, rs, sp->tau_flow, 0.0f, scar_op_e8_ms_slab_bytes(out_ff, in_ff), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_f_ta_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TA(m), rs, in_ff, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_ff), nm);
            snprintf(nm, sizeof(nm), "flow_f_tb_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TB(m), out_ff, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_ff, rs), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_f_p_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), E, dw, rm, 1.0f, 0.0f, (uint64_t)E * dw * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_kg_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m), 2u, E, rm, 1.0f, sp->mos_topk_f32, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_u_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df), nm);
            snprintf(nm, sizeof(nm), "mos_f_a_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), E * rm, dw + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw + db), nm);
            snprintf(nm, sizeof(nm), "mos_f_b_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df), nm);
        }

        snprintf(nm, sizeof(nm), "flow_w_e8_c%u", m);
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_W_E8(m), out_fw, in_fw, rs, sp->tau_flow, 0.0f, scar_op_e8_ms_slab_bytes(out_fw, in_fw), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_w_ta_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TA(m), rs, in_fw, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_fw), nm);
            snprintf(nm, sizeof(nm), "flow_w_tb_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TB(m), out_fw, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_fw, rs), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_w_p_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), E, df, rm, 1.0f, 0.0f, (uint64_t)E * df * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_kg_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m), 2u, E, rm, 1.0f, sp->mos_topk_f32, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_u_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw), nm);
            snprintf(nm, sizeof(nm), "mos_w_a_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), E * rm, df + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df + db), nm);
            snprintf(nm, sizeof(nm), "mos_w_b_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw), nm);
        }

        if (sp->want_mix) {
            snprintf(nm, sizeof(nm), "mix_w_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_W_E8(m), dw, df + db, rs, sp->tau_mix, 0.0f, scar_op_e8_ms_slab_bytes(dw, df + db), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mix_w_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_W_TA(m), rs, df + db, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, df + db), nm);
                snprintf(nm, sizeof(nm), "mix_w_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_W_TB(m), dw, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(dw, rs), nm);
            }
            snprintf(nm, sizeof(nm), "mix_f_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_F_E8(m), df, dw + db, rs, sp->tau_mix, 0.0f, scar_op_e8_ms_slab_bytes(df, dw + db), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mix_f_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_F_TA(m), rs, dw + db, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, dw + db), nm);
                snprintf(nm, sizeof(nm), "mix_f_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_F_TB(m), df, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(df, rs), nm);
            }
        }
        if (sp->cycle_has_mem != NULL && m > 0u && sp->cycle_has_mem[m] != 0u) {
            snprintf(nm, sizeof(nm), "mem_qkv_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m), out_qkv, in_qkv, rs, sp->tau_qkv, 0.0f, scar_op_e8_ms_slab_bytes(out_qkv, in_qkv), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mem_qkv_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m), rs, in_qkv, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_qkv), nm);
                snprintf(nm, sizeof(nm), "mem_qkv_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m), out_qkv, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_qkv, rs), nm);
            }
        }
    }
}

int scar_build_crystal_model_v9_to_alloc(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    uint8_t** out_img,
    size_t* out_total_bytes
) {
    if (out_img == NULL || out_total_bytes == NULL) return -1;
    *out_img = NULL;
    *out_total_bytes = 0u;

    ScarEngineConfig cfg;
    if (cfg_in != NULL) {
        cfg = *cfg_in;
    } else {
        scar_default_config(&cfg, 192u);
    }

    if (cfg.vocab_size > 65535u ||
        cfg.d_form > SCAR_MAX_DIM_ALIGN64 || cfg.d_world > SCAR_MAX_DIM_ALIGN64 ||
        cfg.d_bus > SCAR_MAX_DIM_ALIGN64 || cfg.d_key > SCAR_MAX_DIM_ALIGN64 ||
        cfg.num_cycles > SCAR_MAX_MACRO_CYCLES || cfg.num_subspaces > 65535u ||
        cfg.scar_rank == 0u || cfg.scar_rank > 65535u || cfg.mos_rank > 65535u || cfg.num_mos_experts > SCAR_MAX_MOS_EXPERTS ||
        !scar_isfinite_f32(cfg.rrr_rho_thresh) ||
        scar_validate_and_clamp_exec_thresholds(
            &cfg.f2_coalesce_theta, &cfg.s1_g0_theta,
            &cfg.s2_surprise_theta, &cfg.vacuum_kappa) != 0) {
        return -1;
    }
    cfg.rrr_rho_thresh = fmaxf(cfg.rrr_rho_thresh, 0.0f);

    const int is_lean = (cfg.lean_mode != 0u) ? 1 : 0;
    const int is_mh   = (cfg.enable_scache_mh != 0u) ? 1 : 0;
    const int has_3d  = (cfg.enable_point_3d != 0u) ? 1 : 0;
    uint32_t V   = (cfg.vocab_size > 0u) ? cfg.vocab_size : 256u;
    uint32_t df  = scar_model_align64_dim(cfg.d_form);
    uint32_t dw  = scar_model_align64_dim(cfg.d_world);
    uint32_t db  = scar_model_align64_dim(cfg.d_bus);
    uint32_t dk  = scar_model_align64_dim(cfg.d_key);
    uint32_t M   = (cfg.num_cycles > 0u) ? cfg.num_cycles : 1u;
    uint32_t G   = (cfg.num_subspaces > 0u) ? cfg.num_subspaces : (is_mh ? (db >> 6) : 4u);
    uint32_t l_mem = (cfg.num_mem_stages > 0u) ? cfg.num_mem_stages : 1u;
    uint32_t rb  = (cfg.base_rank > 0u) ? cfg.base_rank : (is_lean ? 4u : 8u);
    uint32_t rs  = cfg.scar_rank;
    uint32_t E   = cfg.num_mos_experts;
    uint32_t rm  = (E > 0u && cfg.mos_rank > 0u) ? cfg.mos_rank : 0u;
    uint32_t topk = (cfg.mos_top_k > 0u) ? cfg.mos_top_k : (is_lean ? 1u : 2u);
    if (topk > SCAR_MOS_MAX_TOPK) topk = SCAR_MOS_MAX_TOPK;
    if (E > 0u && topk > E) topk = E;

    if (is_mh) {
        if (is_lean || !scar_core_mh_geometry_valid(db, dk, G) || l_mem == 0u || l_mem > M) {
            return -1;
        }
    } else if (l_mem > 1u) {
        return -1;
    }

    uint32_t eff_bb = 1u;
    if (scar_validate_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets, &eff_bb) != 0) {
        return -1;
    }
    uint32_t d_max_fw = (df > dw) ? df : dw;
    if (V > 65535u || df == 0u || dw == 0u || db == 0u || dk == 0u || G == 0u || (db % G) != 0u ||
        df > SCAR_MAX_DIM_ALIGN64 || dw > SCAR_MAX_DIM_ALIGN64 || db > SCAR_MAX_DIM_ALIGN64 || dk > SCAR_MAX_DIM_ALIGN64 ||
        M > SCAR_MAX_MACRO_CYCLES || G > 65535u || rs > 65535u || E > SCAR_MAX_MOS_EXPERTS ||
        (uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d_max_fw) ||
        (E > 0u && rm > 0u && (uint64_t)E > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        return -1;
    }

    uint32_t in_qkv  = df + dw;
    uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    uint32_t in_ff   = scar_model_flow_cond_cols(dw, db);
    uint32_t out_ff  = 2u * df * rb;
    uint32_t in_fw   = scar_model_flow_cond_cols(df, db);
    uint32_t out_fw  = 2u * dw * rb;

    size_t max_descs = (size_t)scar_sfield_v9_max_descriptors(M);
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) return -1;
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    uint32_t packed_bus_caps = scar_pack_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots);
    uint32_t f2_pb = (cfg.f2_max_patch_bytes > 0u) ? cfg.f2_max_patch_bytes : (is_lean ? 1u : 8u);
    uint32_t wy_csz = (cfg.wy_chunk_size > 0u) ? cfg.wy_chunk_size : (is_lean ? 16u : 64u);
    uint32_t packed_golden_caps = scar_pack_golden_exec_caps(f2_pb, wy_csz);

    /* Pass 1: Register descriptors via single-source scar_v9_reserve_model_descriptors */
    uint8_t* cyc_mem_map = NULL;
    if (is_mh && l_mem > 1u) {
        cyc_mem_map = (uint8_t*)calloc((size_t)M, 1u);
        if (cyc_mem_map == NULL) {
            free(bld.descs);
            return -1;
        }
        for (uint32_t m = 1u; m < M; ++m) {
            if (scar_core_cycle_has_interleaved_mem(m, M, l_mem)) {
                cyc_mem_map[m] = 1u;
            }
        }
    }
    ScarV9ModelDescLayoutSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.V = V; sp.df = df; sp.dw = dw; sp.db = db; sp.dk = dk;
    sp.G = G; sp.M = M; sp.rb = rb; sp.rs = rs; sp.E = E; sp.rm = rm;
    sp.want_vp = !is_lean; sp.want_gu = 1; sp.want_bs = !is_lean;
    sp.want_p3d = has_3d; sp.want_tri = !is_lean; sp.want_p3v = has_3d; sp.want_mix = !is_lean;
    sp.golden_caps = packed_golden_caps;
    sp.head_bus_caps = packed_bus_caps;
    sp.out_bus_biorth_bkts = scar_pack_sfield_biorth_buckets(eff_bb);
    sp.s1_g0_theta = cfg.s1_g0_theta;
    sp.s2_surprise_theta = cfg.s2_surprise_theta;
    sp.vacuum_kappa = cfg.vacuum_kappa;
    sp.f2_coalesce_theta = cfg.f2_coalesce_theta;
    sp.mos_topk_f32 = (float)topk;
    sp.tau_qkv = SCAR_INIT_TAU_BUS_QKV; sp.tau_tri = SCAR_INIT_TAU_TRI_COMPASS; sp.tau_p3v = SCAR_INIT_TAU_POINT3D_VEL; sp.tau_flow = SCAR_INIT_TAU_FLOW; sp.tau_mix = SCAR_INIT_TAU_MIX;
    sp.cycle_has_mem = cyc_mem_map;
    scar_v9_reserve_model_descriptors(&bld, &sp);
    free(cyc_mem_map);
    cyc_mem_map = NULL;

    uint64_t desc_offset = 64ULL;
    uint64_t payload_offset = SCAR_ALIGN64_U64(desc_offset + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].byte_offset += payload_offset;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64_U64(payload_offset + bld.cur_offset);

    void* img_raw = scar_aligned_alloc64(total_bytes);
    if (img_raw == NULL) {
        free(bld.descs);
        return -1;
    }
    memset(img_raw, 0, total_bytes);
    uint8_t* img = (uint8_t*)img_raw;

    #define FIND_DESC(lid_val) scar_sfield_v9_find_mut_desc(bld.descs, (uint32_t)bld.count, (uint16_t)(lid_val))

    /* Seed bipartite byte poles (PPMI-1.5 if seed_utf8 given and V == 256, else pure harmonic frames) */
    ScarTensorDescV9* d_bf = FIND_DESC(SCAR_LID_BYTE_FORM_POLES);
    ScarTensorDescV9* d_bw = FIND_DESC(SCAR_LID_BYTE_WORLD_POLES);
    ScarTensorDescV9* d_rf = FIND_DESC(SCAR_LID_REFLEX_POLES);
    ScarTensorDescV9* d_of = FIND_DESC(SCAR_LID_OUT_FORM_ANCHORS);
    ScarTensorDescV9* d_ow = FIND_DESC(SCAR_LID_OUT_WORLD_ANCHORS);
    ScarTensorDescV9* d_ob = FIND_DESC(SCAR_LID_OUT_BUS_ANCHORS);

    float* p_bf = (float*)(void*)(img + d_bf->byte_offset);
    float* p_bw = (float*)(void*)(img + d_bw->byte_offset);
    float* p_rf = (float*)(void*)(img + d_rf->byte_offset);
    float* p_of = (float*)(void*)(img + d_of->byte_offset);
    float* p_ow = (float*)(void*)(img + d_ow->byte_offset);
    float* p_ob = (float*)(void*)(img + d_ob->byte_offset);

    if (V == 256u && seed_utf8 != NULL && seed_len >= 8u) {
        scar_ppmi15_bipartite_frames_c99(seed_utf8, seed_len, df, dw, p_bf, p_bw);
        /* Couple reflex & output anchors with harmonic blend */
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t c = 0; c < df; ++c) {
                p_rf[v * df + c] = 0.70f * p_bf[v * df + c] + 0.30f * p_rf[v * df + c];
            }
            scar_unit_row_2e_f32(p_rf + v * df, p_rf + v * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
        }
        memcpy(p_of, p_rf, (size_t)V * df * sizeof(float));
        memcpy(p_ow, p_bw, (size_t)V * dw * sizeof(float));
        /* Vacuum 0x00 anchor separated on its own harmonic axis */
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
        if (db == dw) {
            for (uint32_t v = 0; v < V; ++v) {
                for (uint32_t c = 0; c < db; ++c) {
                    p_ob[v * db + c] = 0.65f * p_bw[v * dw + c] + 0.35f * p_ob[v * db + c];
                }
                scar_unit_row_2e_f32(p_ob + v * db, p_ob + v * db, (int)db, SCAR_UNIT_NORM_EPS_F32);
            }
        }
    } else {
        scar_build_harmonic_unit_frame_f32(p_bf, (int)V, (int)df, 101ULL);
        scar_build_harmonic_unit_frame_f32(p_bw, (int)V, (int)dw, 211ULL);
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        scar_build_harmonic_unit_frame_f32(p_of, (int)V, (int)df, 503ULL);
        scar_build_harmonic_unit_frame_f32(p_ow, (int)V, (int)dw, 521ULL);
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
    }

    if (!is_lean) {
        ScarTensorDescV9* d_vp = FIND_DESC(SCAR_LID_VALUE_POLE);
        if (d_vp != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_vp->byte_offset), 1, (int)dw, 563ULL);
        }
    }

    {
        ScarTensorDescV9* d_gu = FIND_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (d_gu != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_gu->byte_offset), (int)SCAR_GOLDEN_SLICE_ROWS, (int)dw, 607ULL);
        }
    }

    if (!is_lean) {
        ScarTensorDescV9* d_bs = FIND_DESC(SCAR_LID_BEHRENS_SCHARF);
        if (d_bs != NULL) {
            /* Rows 8..15 = U_J (orthonormal jammer basis), Rows 0..7 = damped oblique dual U_tilde_J = SCAR_BEHRENS_INIT_DAMP_F32 * U_J */
            float* bs_ptr = (float*)(void*)(img + d_bs->byte_offset);
            float* u_tilde = bs_ptr;
            float* u_jam = bs_ptr + (size_t)SCAR_BEHRENS_RANK * dk;
            scar_build_harmonic_unit_frame_f32(u_jam, (int)SCAR_BEHRENS_RANK, (int)dk, 641ULL);
            for (uint32_t i = 0; i < SCAR_BEHRENS_RANK * dk; ++i) {
                u_tilde[i] = SCAR_BEHRENS_INIT_DAMP_F32 * u_jam[i];
            }
        }
    }

    ScarTensorDescV9* d_hs = FIND_DESC(SCAR_LID_HEAD_SCALARS);
    if (d_hs != NULL) {
        d_hs->rank = packed_bus_caps;
        float* hs = (float*)(void*)(img + d_hs->byte_offset);
        scar_head_scalar_default_v9(is_lean, hs);
    }

    if (has_3d) {
        ScarTensorDescV9* d_p3d = FIND_DESC(SCAR_LID_POINT3D_POLES);
        if (d_p3d != NULL) {
            float* p3 = (float*)(void*)(img + d_p3d->byte_offset);
            scar_build_harmonic_unit_frame_f32(p3, (int)SCAR_P3D_NUM_ANCHORS, (int)dw, 701ULL);
            float* dirs3 = p3 + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
            for (uint32_t i = 0u; i < SCAR_P3D_NUM_ANCHORS; ++i) {
                scar_core_p3d_target_crystal_dir(i, dirs3 + i * 3u);
            }
        }
    }

    /* Seed BUS_QKV (+ TRI_COMPASS when !is_lean, + POINT3D_VEL when has_3d) */
    #define E8_SHELLS_PTR(base_ptr, desc_ptr) \
        ((uint16_t*)(void*)((base_ptr) + (desc_ptr)->byte_offset + scar_op_e8_shells_offset((desc_ptr)->rows, (desc_ptr)->cols)))
    int seed_err = 0;
    {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_BUS_QKV_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL;
        if (scar_seed_e8_ternary_operator(
                (int)out_qkv, (int)in_qkv, (int)rs, de->tau_base, 1201ULL,
                img + de->byte_offset, E8_SHELLS_PTR(img, de),
                da ? (img + da->byte_offset) : NULL,
                dbb ? (img + dbb->byte_offset) : NULL,
                &de->gamma_scar
            ) != 0) {
            seed_err = 1;
        }
    }
    if (!is_lean && !seed_err) {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_TRI_COMPASS_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
        if (de != NULL) {
            if (scar_seed_e8_ternary_operator(
                    (int)db, (int)(3u * dw), (int)rs, de->tau_base, 1301ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
            }
        }
    }
    if (has_3d && !seed_err) {
        ScarTensorDescV9* dp3v = FIND_DESC(SCAR_LID_POINT3D_VEL_E8);
        ScarTensorDescV9* dp3a = (rs > 0u) ? FIND_DESC(SCAR_LID_POINT3D_VEL_TA) : NULL;
        ScarTensorDescV9* dp3b = (rs > 0u) ? FIND_DESC(SCAR_LID_POINT3D_VEL_TB) : NULL;
        if (dp3v != NULL) {
            if (scar_seed_e8_ternary_operator(
                    64, (int)(dw + 64u), (int)rs, dp3v->tau_base, 1409ULL,
                    img + dp3v->byte_offset, E8_SHELLS_PTR(img, dp3v),
                    dp3a ? (img + dp3a->byte_offset) : NULL,
                    dp3b ? (img + dp3b->byte_offset) : NULL,
                    &dp3v->gamma_scar
                ) != 0) {
                seed_err = 1;
            }
        }
    }

    /* Seed Macro-Cycles 0 .. M-1 */
    for (uint32_t m = 0; m < M && !seed_err; ++m) {
        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_F_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_ff, (int)in_ff, (int)rs, de->tau_base, 2003ULL + m * 131ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_F_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_F_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_F_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_F_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_F_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)dw, 3001ULL + m * 97ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            float kap_f0 = scar_mos_scaled_kappa_f32(dw);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = kap_f0;                      /* row 0: dimension-scaled horizon kappa */
                kg[E + e] = SCAR_MOS_SEED_T0_GAMMA;  /* row 1: specialist gain gamma */
            }
            uint32_t max_cols_f = (df > dw + db) ? df : (dw + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_f;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3109ULL + m * 71ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(dw + db), 3203ULL + m * 73ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(dw + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3307ULL + m * 79ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + dbb->byte_offset);
            free(tmp_h);
        }

        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_W_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_fw, (int)in_fw, (int)rs, de->tau_base, 4001ULL + m * 137ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_W_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_W_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_W_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_W_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_W_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)df, 5003ULL + m * 83ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            float kap_w0 = scar_mos_scaled_kappa_f32(df);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = kap_w0;
                kg[E + e] = SCAR_MOS_SEED_T0_GAMMA;
            }
            uint32_t max_cols_w = (dw > df + db) ? dw : (df + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_w;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5107ULL + m * 89ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(df + db), 5209ULL + m * 101ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(df + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5303ULL + m * 103ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + dbb->byte_offset);
            free(tmp_h);
        }

        if (!is_lean) {
            ScarTensorDescV9* dmw  = FIND_DESC(SCAR_LID_MIX_W_E8(m));
            ScarTensorDescV9* dmwa = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_W_TA(m)) : NULL;
            ScarTensorDescV9* dmwb = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_W_TB(m)) : NULL;
            ScarTensorDescV9* dmf  = FIND_DESC(SCAR_LID_MIX_F_E8(m));
            ScarTensorDescV9* dmfa = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_F_TA(m)) : NULL;
            ScarTensorDescV9* dmfb = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_F_TB(m)) : NULL;
            if (dmw != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)dw, (int)(df + db), (int)rs, dmw->tau_base, 6007ULL + m * 59ULL,
                        img + dmw->byte_offset, E8_SHELLS_PTR(img, dmw),
                        dmwa ? (img + dmwa->byte_offset) : NULL,
                        dmwb ? (img + dmwb->byte_offset) : NULL,
                        &dmw->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
            if (dmf != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)df, (int)(dw + db), (int)rs, dmf->tau_base, 6101ULL + m * 61ULL,
                        img + dmf->byte_offset, E8_SHELLS_PTR(img, dmf),
                        dmfa ? (img + dmfa->byte_offset) : NULL,
                        dmfb ? (img + dmfb->byte_offset) : NULL,
                        &dmf->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
        }
        if (m > 0u) {
            ScarTensorDescV9* dmq  = FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m));
            ScarTensorDescV9* dmqa = (rs > 0u) ? FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL;
            ScarTensorDescV9* dmqb = (rs > 0u) ? FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL;
            if (dmq != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)out_qkv, (int)in_qkv, (int)rs, dmq->tau_base, 7411ULL + m * 79ULL,
                        img + dmq->byte_offset, E8_SHELLS_PTR(img, dmq),
                        dmqa ? (img + dmqa->byte_offset) : NULL,
                        dmqb ? (img + dmqb->byte_offset) : NULL,
                        &dmq->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
        }
    }

    #undef E8_SHELLS_PTR
    #undef FIND_DESC

    if (seed_err) {
        free(img_raw);
        free(bld.descs);
        return -1;
    }

    /* Finalize per-tensor CRC32, copy descriptors to img + 64, and seal ScarFieldHeaderV9 */
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            img + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(img + desc_offset, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_SFIELD_MAGIC_V10, 8u);
    hdr.version = SCAR_SFIELD_VERSION_V10;
    hdr.flags = SCAR_SFIELD_FLAG_CRYSTAL_ONLY
              | ((E > 0u && rm > 0u) ? SCAR_SFIELD_FLAG_HAS_MOS : 0u)
              | ((E > 0u && rm > 0u && cfg.enable_mos_dual_cone != 0u) ? SCAR_SFIELD_FLAG_MOS_DUAL_CONE : 0u)
              | (has_3d ? SCAR_SFIELD_FLAG_HAS_3D : 0u)
              | (cfg.lean_mode ? SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
              | (cfg.enable_proper_time_phase ? SCAR_SFIELD_FLAG_PROPER_TIME_SO2 : 0u)
              | (is_mh ? SCAR_SFIELD_FLAG_SCACHE_MH : 0u);
    hdr.d_form = (uint16_t)df;
    hdr.d_world = (uint16_t)dw;
    hdr.d_bus = (uint16_t)db;
    hdr.d_key = (uint16_t)dk;
    hdr.num_cycles = (uint16_t)M;
    hdr.num_subspaces = (uint16_t)G;
    hdr.vocab_size = (uint16_t)V;
    hdr.scar_rank = (uint16_t)rs;
    hdr.num_descriptors = (uint32_t)bld.count;
    hdr.num_mos_experts = (E > 0u && rm > 0u) ? E : 0u;
    hdr.desc_offset = desc_offset;
    hdr.payload_offset = payload_offset;
    scar_seal_header64_crc32(img, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    free(bld.descs);

    *out_img = img;
    *out_total_bytes = total_bytes;
    return 0;
}

int scar_build_crystal_model_v9(
    const char* out_path,
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len
) {
    if (out_path == NULL) return -1;
    uint8_t* img = NULL;
    size_t total_bytes = 0u;
    if (scar_build_crystal_model_v9_to_alloc(cfg_in, seed_utf8, seed_len, &img, &total_bytes) != 0 || img == NULL) {
        return -1;
    }
    int rc = scar_write_buffer_atomic(out_path, img, total_bytes);
    free(img);
    return rc;
}

/* ============================================================================
 * 7. Sovereign Isometric Geodesic Width & Macro-Cycle Expansion (Edge -> Core)
 *    Supports both Full Multi-Organ and Scar Lean (SCAR_SFIELD_FLAG_LEAN_CORE /
 *    SCAR_SFIELD_FLAG_PROPER_TIME_SO2) containers with 0.0 w_fast_err!
 * ============================================================================ */

typedef struct {
    uint32_t src_off;
    uint32_t dst_off;
    uint32_t len;
} ScarIsoSegMap;

static void scar_copy_f32_rows_padded(
    const float* src,
    uint32_t rows,
    uint32_t cols0,
    float* dst,
    uint32_t cols1
) {
    memset(dst, 0, (size_t)rows * cols1 * sizeof(float));
    uint32_t cp = (cols0 < cols1) ? cols0 : cols1;
    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(dst + (size_t)r * cols1, src + (size_t)r * cols0, (size_t)cp * sizeof(float));
    }
}

static void scar_expand_e8_ternary_segmented(
    const uint8_t* src_base,
    const ScarTensorDescV9* s_e8,
    const ScarTensorDescV9* s_ta,
    const ScarTensorDescV9* s_tb,
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    const ScarIsoSegMap* row_segs,
    int n_row_segs,
    const ScarIsoSegMap* col_segs,
    int n_col_segs
) {
    if (s_e8 == NULL || d_e8 == NULL) return;
    uint32_t I0 = s_e8->cols;
    uint32_t I1 = d_e8->cols;
    float width_gain = sqrtf((float)I1 / (float)I0);

    d_e8->tau_base   = scar_sanitize_f32(s_e8->tau_base * width_gain);
    d_e8->gamma_scar = scar_sanitize_f32(s_e8->gamma_scar * width_gain);

    const uint8_t* sc_ptr = src_base + s_e8->byte_offset;
    const uint16_t* ssh_ptr = (const uint16_t*)(const void*)(sc_ptr + scar_op_e8_shells_offset(s_e8->rows, I0));
    uint8_t* dc_ptr = dst_base + d_e8->byte_offset;
    uint16_t* dsh_ptr = (uint16_t*)(void*)(dc_ptr + scar_op_e8_shells_offset(d_e8->rows, I1));
    uint32_t s_row_b  = I0 >> 3;
    uint32_t d_row_b  = I1 >> 3;
    uint32_t s_row_sh = I0 >> 6;
    uint32_t d_row_sh = I1 >> 6;

    for (int rs = 0; rs < n_row_segs; ++rs) {
        for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
            const uint8_t* s_row = sc_ptr + (size_t)(row_segs[rs].src_off + r) * s_row_b;
            uint8_t* d_row = dc_ptr + (size_t)(row_segs[rs].dst_off + r) * d_row_b;
            const uint16_t* s_sh = ssh_ptr + (size_t)(row_segs[rs].src_off + r) * s_row_sh;
            uint16_t* d_sh = dsh_ptr + (size_t)(row_segs[rs].dst_off + r) * d_row_sh;
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    d_row + (col_segs[cs].dst_off >> 3),
                    s_row + (col_segs[cs].src_off >> 3),
                    (size_t)(col_segs[cs].len >> 3)
                );
                if (((col_segs[cs].src_off | col_segs[cs].dst_off | col_segs[cs].len) & 63u) == 0u) {
                    memcpy(
                        d_sh + (col_segs[cs].dst_off >> 6),
                        s_sh + (col_segs[cs].src_off >> 6),
                        (size_t)(col_segs[cs].len >> 6) * sizeof(uint16_t)
                    );
                } else {
                    /* Octad-level fallback preserves shells if any segment is 8-aligned but not 64-aligned */
                    uint32_t n_oct = col_segs[cs].len >> 3;
                    for (uint32_t o8 = 0u; o8 < n_oct; ++o8) {
                        uint32_t sg = (col_segs[cs].src_off >> 3) + o8;
                        uint32_t dg = (col_segs[cs].dst_off >> 3) + o8;
                        uint32_t sv = scar_core_e8_ms_unpack_octad((uint32_t)s_sh[sg >> 3], sg & 7u);
                        uint32_t dsh_shift = (dg & 7u) * 2u;
                        d_sh[dg >> 3] = (uint16_t)((d_sh[dg >> 3] & ~(3u << dsh_shift)) | ((sv & 3u) << dsh_shift));
                    }
                }
            }
        }
    }

    if (s_ta != NULL && d_ta != NULL && s_tb != NULL && d_tb != NULL &&
        s_e8->rank > 0u && s_e8->rank <= d_ta->rows) {
        uint32_t rank = s_e8->rank;
        const uint8_t* sta = src_base + s_ta->byte_offset;
        uint8_t* dta = dst_base + d_ta->byte_offset;
        uint32_t sa_b = scar_ternary_row_bytes(I0);
        uint32_t da_b = scar_ternary_row_bytes(I1);
        for (uint32_t k = 0u; k < rank; ++k) {
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    dta + (size_t)k * da_b + (col_segs[cs].dst_off >> 2),
                    sta + (size_t)k * sa_b + (col_segs[cs].src_off >> 2),
                    (size_t)scar_ternary_row_bytes(col_segs[cs].len)
                );
            }
        }

        const uint8_t* stb = src_base + s_tb->byte_offset;
        uint8_t* dtb = dst_base + d_tb->byte_offset;
        uint32_t rb_bytes = scar_ternary_row_bytes(rank);
        uint32_t rem_r = rank & 3u;
        uint8_t tb_tail_mask = scar_ternary_tail_mask(rank);
        for (int rs = 0; rs < n_row_segs; ++rs) {
            for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
                uint8_t* drow = dtb + (size_t)(row_segs[rs].dst_off + r) * rb_bytes;
                memcpy(
                    drow,
                    stb + (size_t)(row_segs[rs].src_off + r) * rb_bytes,
                    rb_bytes
                );
                if (rem_r != 0u) {
                    drow[rb_bytes - 1u] &= tb_tail_mask;
                }
            }
        }
    }
}

/* Collinear Skew-Zero Cayley Flow Seed for new cycles m >= M0:
 * Seeds top half [0 .. rb*D) harmonically and mirrors identically into bottom half [rb*D .. 2*rb*D).
 * Day 0: u_r == v_r -> u_r v_r^T - v_r u_r^T == 0 -> exact R(dt) == I (cos == 1.0000000 across C99/Metal/CUDA).
 * Step 1 of Phase 2: tau_base = 0.12f > 0 -> symplectic Lie midpoint adjoint gives g_{v_r} = -g_{u_r} != 0! */
static int scar_seed_collinear_cayley_flow_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    uint32_t half_rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (d_e8 == NULL || half_rows == 0u || cols == 0u || d_e8->rows < 2u * half_rows) return -1;
    uint8_t* codes = dst_base + d_e8->byte_offset;
    uint16_t* shells = (uint16_t*)(void*)(codes + scar_op_e8_shells_offset(d_e8->rows, cols));
    uint8_t* ta    = (rs > 0u && d_ta != NULL) ? (dst_base + d_ta->byte_offset) : NULL;
    uint8_t* tb    = (rs > 0u && d_tb != NULL) ? (dst_base + d_tb->byte_offset) : NULL;
    float gam_top  = 0.0f;
    if (scar_seed_e8_ternary_operator((int)half_rows, (int)cols, (int)rs, SCAR_INIT_TAU_FLOW_COLLINEAR, seed, codes, shells, ta, tb, &gam_top) != 0) {
        return -1;
    }

    size_t half_code_bytes = (size_t)scar_op_e8_bytes(half_rows, cols);
    size_t half_shell_bytes = (size_t)scar_op_e8_shells_bytes(half_rows, cols);
    memcpy(codes + half_code_bytes, codes, half_code_bytes);
    memcpy((uint8_t*)shells + half_shell_bytes, shells, half_shell_bytes);
    if (tb != NULL && rs > 0u) {
        /* Anti-symmetric 2-bit ternary seed (tb_bot = -tb_top) with Day-0 gamma_scar == 0.0f:
         * - Day 0: U === V bit-for-bit -> R(dt) == I (handoff_logit_cos == 1.0000000)
         * - Phase 2: skew gradient (+dU, -dV) constructively doubles dL/d(gamma_scar) & ATLS projection! */
        size_t r_q = (size_t)scar_ternary_row_bytes(rs);
        uint8_t* tb_bot = tb + (size_t)half_rows * r_q;
        for (uint32_t o = 0u; o < half_rows; ++o) {
            const uint8_t* src_r = tb + (size_t)o * r_q;
            uint8_t* dst_r = tb_bot + (size_t)o * r_q;
            for (size_t q = 0u; q < r_q; ++q) {
                uint8_t pk = src_r[q];
                uint8_t neg_pk = 0u;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t r_idx = (uint32_t)(q << 2) + k;
                    if (r_idx < rs) {
                        uint8_t c = (uint8_t)((pk >> (k * 2u)) & 3u);
                        uint8_t nc = (c == 1u) ? 2u : ((c == 2u) ? 1u : 0u);
                        neg_pk |= (uint8_t)(nc << (k * 2u));
                    }
                }
                dst_r[q] = neg_pk;
            }
        }
    }
    (void)gam_top;
    d_e8->tau_base   = SCAR_INIT_TAU_FLOW_COLLINEAR;
    d_e8->gamma_scar = 0.0f;
    return 0;
}

/* Deterministic Zero-Gaussian harmonic 2-bit ternary scar directions (gamma_scar = 0.0f on Day 0).
 * Used when promoting Lean -> Titan or upgrading legacy rank == 0 descriptors into scarred rank = rs
 * so Day-0 handoff_logit_cos == 1.0000000 is preserved identically while Step 1 wakes gamma_scar & TA/TB! */
static int scar_seed_ternary_scar_zero_gamma(
    uint8_t* dst_ta,
    uint8_t* dst_tb,
    uint32_t rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (rs == 0u || dst_ta == NULL || dst_tb == NULL || rows == 0u || cols == 0u) return 0;
    size_t na = (size_t)rs * (size_t)cols;
    size_t nb = (size_t)rows * (size_t)rs;
    float* ta_f = (float*)malloc(na * sizeof(float));
    float* tb_f = (float*)malloc(nb * sizeof(float));
    if (ta_f == NULL || tb_f == NULL) {
        free(ta_f);
        free(tb_f);
        return -1;
    }
    scar_build_harmonic_unit_frame_f32(ta_f, (int)rs, (int)cols, seed ^ 0xA511E9B3D12C4F67ULL);
    scar_build_harmonic_unit_frame_f32(tb_f, (int)rows, (int)rs, seed ^ 0x5B2D9C41F8E7A309ULL);
    scar_quantize_and_pack_ternary_2bit(ta_f, (int)rs, (int)cols, dst_ta);
    scar_quantize_and_pack_ternary_2bit(tb_f, (int)rows, (int)rs, dst_tb);
    free(ta_f);
    free(tb_f);
    return 0;
}

/* Zero-shock Day-0 (V == 0x00 vacuum) + immediate Step-1 wakeup (Q == K harmonic, <q_h, k_h> == 1.0f)
 * seeder for newly added interleaved CYCLE_MEM_QKV(m) operators (solves trilinear dead-saddle Law 2!). */
static int scar_seed_collinear_qk_vacuum_v_mem_qkv(
    uint8_t* d_base,
    ScarTensorDescV9* de,
    ScarTensorDescV9* da,
    ScarTensorDescV9* dbb,
    uint32_t out_qkv,
    uint32_t in_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t rs,
    uint64_t seed
) {
    if (d_base == NULL || de == NULL || dk == 0u || db == 0u || in_qkv == 0u || (in_qkv & 63u) != 0u ||
        out_qkv < 2u * dk + db || de->rows < out_qkv || de->cols < in_qkv ||
        de->byte_len < scar_op_e8_ms_slab_bytes(de->rows, in_qkv)) {
        return -1;
    }
    uint8_t* codes = d_base + de->byte_offset;
    memset(codes, 0, (size_t)de->byte_len);
    uint16_t* shells = (uint16_t*)(void*)(codes + scar_op_e8_shells_offset(de->rows, in_qkv));

    size_t row_bytes  = (size_t)(in_qkv >> 3);
    size_t sh_row_u16 = (size_t)(in_qkv >> 6);
    float dummy_g = 0.0f;
    /* 1. Seed harmonic E8-MultiShell for Q rows [0..dk-1] and clone identically into K rows [dk..2*dk-1] */
    if (scar_seed_e8_ternary_operator(
            (int)dk, (int)in_qkv, 0, SCAR_INIT_TAU_BUS_QKV, seed,
            codes, shells, NULL, NULL, &dummy_g) != 0) {
        return -1;
    }
    memcpy(codes + (size_t)dk * row_bytes, codes, (size_t)dk * row_bytes);
    memcpy(shells + (size_t)dk * sh_row_u16, shells, (size_t)dk * sh_row_u16 * sizeof(uint16_t));

    /* 2. Leave V rows [2*dk..2*dk+db-1] as exact 0x00 Vacuum (Day-0 y_l == 0.0f!) */

    /* 3. Seed harmonic E8-MultiShell for beta rows [2*dk+db..out_qkv-1] */
    uint32_t beta_rows = out_qkv - (2u * dk + db);
    if (beta_rows > 0u) {
        if (scar_seed_e8_ternary_operator(
                (int)beta_rows, (int)in_qkv, 0, SCAR_INIT_TAU_BUS_QKV, seed + 17ULL,
                codes + (size_t)(2u * dk + db) * row_bytes,
                shells + (size_t)(2u * dk + db) * sh_row_u16,
                NULL, NULL, &dummy_g) != 0) {
            return -1;
        }
    }

    /* 4. Seed harmonic 2-bit TA/TB with gamma_scar = 0.0f (Day-0 zero contribution, live Step-1 wakeup!) */
    if (rs > 0u && da != NULL && dbb != NULL) {
        if (scar_seed_ternary_scar_zero_gamma(
                d_base + da->byte_offset, d_base + dbb->byte_offset,
                out_qkv, in_qkv, rs, seed + 31ULL) != 0) {
            return -1;
        }
    }
    de->tau_base   = SCAR_INIT_TAU_BUS_QKV;
    de->gamma_scar = 0.0f;
    return 0;
}

/* Seeds collinear Q_new == K_new harmonic E8 codes ONLY on newly appended heads [dk0..dk1) of an
 * already-expanded inner CYCLE_MEM_QKV(m) operator while keeping V_new [2*dk1+db0..2*dk1+db1) at 0x00 Vacuum. */
static int scar_seed_expanded_mh_inner_new_heads(
    uint8_t* codes,
    uint16_t* shells,
    uint32_t dk0,
    uint32_t dk1,
    uint32_t in_qkv1,
    uint64_t seed
) {
    if (codes == NULL || shells == NULL || dk1 <= dk0 || in_qkv1 == 0u || (in_qkv1 & 63u) != 0u) return 0;
    uint32_t dk_add = dk1 - dk0;
    size_t row_bytes  = (size_t)(in_qkv1 >> 3);
    size_t sh_row_u16 = (size_t)(in_qkv1 >> 6);
    float dummy_g = 0.0f;
    if (scar_seed_e8_ternary_operator(
            (int)dk_add, (int)in_qkv1, 0, SCAR_INIT_TAU_BUS_QKV, seed,
            codes + (size_t)dk0 * row_bytes,
            shells + (size_t)dk0 * sh_row_u16,
            NULL, NULL, &dummy_g) != 0) {
        return -1;
    }
    memcpy(codes + (size_t)(dk1 + dk0) * row_bytes,
           codes + (size_t)dk0 * row_bytes,
           (size_t)dk_add * row_bytes);
    memcpy(shells + (size_t)(dk1 + dk0) * sh_row_u16,
           shells + (size_t)dk0 * sh_row_u16,
           (size_t)dk_add * sh_row_u16 * sizeof(uint16_t));
    return 0;
}

/* Periodic-64 Block-Cayley Identity Seed for newly promoted MIX_W_E8 / MIX_F_E8:
 * Seeds 1 harmonic row per 64-row output block and replicates across [b*64 .. b*64+63],
 * plus deterministic harmonic 2-bit ternary TA/TB (when rs > 0) with Day-0 gamma_scar == 0.0f!
 * Day 0: mix_vel is constant on every 64-block -> v64 == u64 -> R_64(dt) == I_64 & H_64^2 == I_64!
 * Step 1 of Phase 2: ||mix_vel|| > 0 (tau_base = 0.40f) & non-zero TA/TB wake up all 64 rows + gamma_scar! */
static int scar_seed_periodic64_mixer_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_mix,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    uint32_t rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (d_mix == NULL || rows < 64u || cols < 64u || (rows & 63u) != 0u || (cols & 63u) != 0u ||
        d_mix->rows < rows || d_mix->cols < cols || d_mix->byte_len < scar_op_e8_ms_slab_bytes(d_mix->rows, cols)) {
        return -1;
    }
    uint32_t n_blk64 = rows >> 6;
    size_t row_bytes  = (size_t)scar_op_e8_bytes(1u, cols);
    size_t sh_row_u16 = (size_t)(cols >> 6);
    uint8_t* blk_codes = (uint8_t*)malloc((size_t)scar_op_e8_bytes(n_blk64, cols));
    uint16_t* blk_shells = (uint16_t*)malloc((size_t)scar_op_e8_shells_bytes(n_blk64, cols));
    if (blk_codes == NULL || blk_shells == NULL) {
        free(blk_codes);
        free(blk_shells);
        return -1;
    }
    float dummy_g = 0.0f;
    if (scar_seed_e8_ternary_operator((int)n_blk64, (int)cols, 0, SCAR_INIT_TAU_MIX, seed, blk_codes, blk_shells, NULL, NULL, &dummy_g) != 0) {
        free(blk_codes);
        free(blk_shells);
        return -1;
    }
    uint8_t* dst_codes = dst_base + d_mix->byte_offset;
    uint16_t* dst_shells = (uint16_t*)(void*)(dst_codes + scar_op_e8_shells_offset(d_mix->rows, cols));
    for (uint32_t b = 0u; b < n_blk64; ++b) {
        const uint8_t* src_row = blk_codes + (size_t)b * row_bytes;
        const uint16_t* src_sh = blk_shells + (size_t)b * sh_row_u16;
        for (uint32_t r = 0u; r < 64u; ++r) {
            memcpy(dst_codes + ((size_t)b * 64ULL + r) * row_bytes, src_row, row_bytes);
            memcpy(dst_shells + ((size_t)b * 64ULL + r) * sh_row_u16, src_sh, sh_row_u16 * sizeof(uint16_t));
        }
    }
    free(blk_codes);
    free(blk_shells);
    if (rs > 0u && d_ta != NULL && d_tb != NULL) {
        if (scar_seed_ternary_scar_zero_gamma(dst_base + d_ta->byte_offset, dst_base + d_tb->byte_offset, rows, cols, rs, seed) != 0) {
            return -1;
        }
        d_mix->rank = rs;
    } else {
        d_mix->rank = 0u;
    }
    d_mix->tau_base   = SCAR_INIT_TAU_MIX;
    d_mix->gamma_scar = 0.0f;
    return 0;
}

/* Collinear Skew-Zero MoS Specialist Seed for new experts e in [e_start .. E1-1]:
 * Orthogonalizes new poles against existing [0 .. e_start-1] poles, packs harmonic 2-bit u_2bit & a_2bit,
 * and sets b_2bit == u_2bit with tiny positive gamma (1e-4f on existing cycles, 0.02f on new cycles).
 * Day 0: never displaces trained top-k0 experts, and if selected in top-k1 > top-k0 gives b == u -> U z1 - V z2 == 0!
 * Step 1 of Phase 2: opposite tangent gradients g_u = -g_b != 0 immediately break collinearity! */
static int scar_seed_collinear_mos_experts(
    float* poles_f32,           /* [E1, d_cond] */
    float* kg_f32,              /* [2, E1] */
    uint8_t* u_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint8_t* a_2bit,            /* [E1 * rm, d_ab / 4] */
    uint8_t* b_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint32_t e_start,
    uint32_t E1,
    uint32_t rm,
    uint32_t d_cond,
    uint32_t d_ab,
    uint32_t d_tgt,
    float init_kappa,
    float init_gamma,
    uint64_t seed
) {
    if (e_start >= E1 || rm == 0u) return 0;
    uint32_t n_new = E1 - e_start;
    uint32_t n_rows = n_new * rm;

    float* p_tmp = (float*)malloc((size_t)E1 * (size_t)d_cond * sizeof(float));
    float* u_dir = (float*)malloc((size_t)n_rows * (size_t)d_tgt * sizeof(float));
    float* a_dir = (float*)malloc((size_t)n_rows * (size_t)d_ab  * sizeof(float));
    if (p_tmp == NULL || u_dir == NULL || a_dir == NULL) {
        free(p_tmp);
        free(u_dir);
        free(a_dir);
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(p_tmp, (int)E1, (int)d_cond, seed);
    for (uint32_t e = e_start; e < E1; ++e) {
        float* pe = poles_f32 + (size_t)e * d_cond;
        memcpy(pe, p_tmp + (size_t)e * d_cond, (size_t)d_cond * sizeof(float));
        if (e < d_cond) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0u; prev < e; ++prev) {
                    const float* pp = poles_f32 + (size_t)prev * d_cond;
                    float dp = scar_simd_dot_f32(pe, pp, (int)d_cond);
                    for (uint32_t d = 0u; d < d_cond; ++d) pe[d] -= dp * pp[d];
                }
            }
        }
        scar_unit_row_2e_f32(pe, pe, (int)d_cond, SCAR_UNIT_NORM_EPS_F32);
    }

    for (uint32_t e = e_start; e < E1; ++e) {
        kg_f32[e]      = init_kappa;
        kg_f32[E1 + e] = init_gamma;
    }

    scar_build_harmonic_unit_frame_f32(u_dir, (int)n_rows, (int)d_tgt, seed ^ 0x9E3779B97F4A7C15ULL);
    scar_build_harmonic_unit_frame_f32(a_dir, (int)n_rows, (int)d_ab,  seed ^ 0xBF58476D1CE4E5B9ULL);
    size_t u_off = (size_t)(e_start * rm) * (size_t)scar_ternary_row_bytes(d_tgt);
    size_t a_off = (size_t)(e_start * rm) * (size_t)scar_ternary_row_bytes(d_ab);
    size_t u_len = (size_t)n_rows * (size_t)scar_ternary_row_bytes(d_tgt);
    scar_quantize_and_pack_ternary_2bit(u_dir, (int)n_rows, (int)d_tgt, u_2bit + u_off);
    scar_quantize_and_pack_ternary_2bit(a_dir, (int)n_rows, (int)d_ab,  a_2bit + a_off);
    memcpy(b_2bit + u_off, u_2bit + u_off, u_len);

    free(p_tmp);
    free(u_dir);
    free(a_dir);
    return 0;
}

int scar_sfield_v9_verify_layout_bytes_ex(const uint8_t* base, size_t byte_len, int verify_crc) {
    if (base == NULL || byte_len < 128u) {
        return -5;
    }
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, base, sizeof(shdr));
    if (memcmp(shdr.magic, SCAR_SFIELD_MAGIC_V10, 8u) != 0 || shdr.version != SCAR_SFIELD_VERSION_V10) {
        return -6;
    }
    if (verify_crc) {
        if (scar_crc32_compute(&shdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u) != shdr.hdr_crc32 ||
            scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != shdr.payload_crc32) {
            return -7;
        }
    }
    if (shdr.scar_rank == 0u ||
        (shdr.flags & ~SCAR_SFIELD_FLAG_KNOWN_MASK) != 0u ||
        ((shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u &&
         ((shdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) == 0u || shdr.num_mos_experts == 0u)) ||
        shdr.desc_offset < 64ULL || (shdr.desc_offset & 7ULL) != 0ULL || shdr.desc_offset > (uint64_t)byte_len ||
        (uint64_t)shdr.num_descriptors > ((uint64_t)byte_len - shdr.desc_offset) / sizeof(ScarTensorDescV9)) {
        return -8;
    }
    uint32_t snd = shdr.num_descriptors;
    _Static_assert(sizeof(ScarSpan64) == 16u, "ScarSpan64 must be 16 bytes");
#if (SIZE_MAX / 16u) - 2u < UINT32_MAX
    if ((size_t)snd > (SIZE_MAX / sizeof(ScarSpan64)) - 2u) {
        return -9;
    }
#endif
    ScarSpan64* spans = (ScarSpan64*)malloc(((size_t)snd + 2u) * sizeof(ScarSpan64));
    if (spans == NULL) {
        return -9;
    }
    uint64_t lid_seen[1024];
    memset(lid_seen, 0, sizeof(lid_seen));
    spans[0].lo = 0ULL;
    spans[0].hi = 64ULL;
    spans[1].lo = shdr.desc_offset;
    spans[1].hi = shdr.desc_offset + (uint64_t)snd * sizeof(ScarTensorDescV9);

    for (uint32_t i = 0u; i < snd; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == 0u) {
            free(spans);
            return -9;
        }
        uint64_t bit = 1ULL << (td.layer_id & 63u);
        if ((lid_seen[td.layer_id >> 6] & bit) != 0ULL) {
            free(spans);
            return -9;
        }
        lid_seen[td.layer_id >> 6] |= bit;
        if (td.byte_offset < 64ULL ||
            (td.byte_offset & 63ULL) != 0ULL ||
            td.byte_len == 0ULL ||
            !scar_range_in_bounds_u64(td.byte_offset, td.byte_len, (uint64_t)byte_len)) {
            free(spans);
            return -9;
        }
        spans[2u + i].lo = td.byte_offset;
        spans[2u + i].hi = td.byte_offset + td.byte_len;
    }
    int disj_ok = scar_spans64_verify_disjoint(spans, (size_t)snd + 2u);
    free(spans);
    if (!disj_ok) {
        return -9;
    }
    if (verify_crc) {
        for (uint32_t i = 0u; i < snd; ++i) {
            ScarTensorDescV9 td;
            memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
            if (scar_crc32_compute(base + (size_t)td.byte_offset, (size_t)td.byte_len, 0u) != td.tensor_crc32) {
                return -9;
            }
        }
    }
    /* ADV-03: Enforce primary E8 rank >= 1, canonical 2-bit ternary codes/zero tail bits, and valid OUT_BUS_ANCHORS.rank. */
    int has_hs_desc = 0;
    uint32_t hs_desc_rank = 0u;
    int has_ob_desc = 0;
    uint32_t ob_desc_rank = 0u;
    for (uint32_t i = 0u; i < snd; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == SCAR_LID_HEAD_SCALARS) {
            has_hs_desc = 1;
            hs_desc_rank = td.rank;
        } else if (td.layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
            has_ob_desc = 1;
            ob_desc_rank = td.rank;
        }
        if (td.kind == SCAR_TKIND_E8_CODES) {
            if (td.rows == 0u || td.cols == 0u || (td.cols & 63u) != 0u) {
                return -9;
            }
            uint64_t req_slab  = scar_op_e8_ms_slab_bytes(td.rows, td.cols);
            uint64_t req_codes = scar_op_e8_bytes(td.rows, td.cols);
            if (td.byte_len < req_slab ||
                scar_e8_ms_validate_codes_le240(base + (size_t)td.byte_offset, req_codes) != 0) {
                return -9;
            }
            if (scar_sfield_v9_is_primary_e8_lid(td.layer_id) && td.rank == 0u) {
                return -9;
            }
        } else if (td.kind == SCAR_TKIND_TERN_PACKED || td.kind == SCAR_TKIND_MOS_2BIT) {
            uint64_t req_2b = (uint64_t)td.rows * (uint64_t)scar_ternary_row_bytes(td.cols);
            if (td.rows == 0u || td.cols == 0u || td.byte_len < req_2b ||
                scar_ternary_matrix_validate_2bit(base + (size_t)td.byte_offset, td.rows, td.cols) != 0) {
                return -9;
            }
        }
    }
    if (has_ob_desc) {
        if (scar_unpack_sfield_scache_caps(
                shdr.flags, has_hs_desc, hs_desc_rank, 1, ob_desc_rank, NULL, NULL, NULL) != 0) {
            return -9;
        }
    }
    if (scar_sfield_v9_reconcile_3d_presence(base + (size_t)shdr.desc_offset, snd, shdr.flags, NULL) != 0) {
        return -9;
    }
    if (scar_sfield_v9_reconcile_mh_presence(
            base + (size_t)shdr.desc_offset, snd, shdr.num_cycles, shdr.flags,
            shdr.d_bus, shdr.d_key, shdr.num_subspaces, NULL, NULL) != 0) {
        return -9;
    }
    return 0;
}

int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc) {
    return (scar_sfield_v9_verify_layout_bytes_ex(base, byte_len, verify_crc) == 0) ? 0 : -1;
}

static int scar_expand_or_promote_v9_internal(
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
    uint32_t target_num_mem_stages
) {
    if (in_path == NULL || out_path == NULL || scar_paths_may_alias(in_path, out_path)) return -1;

    ScarMmapView mv;
    if (scar_mmap_open(in_path, 0, &mv) != 0) {
        return -1;
    }
    if (mv.byte_len < 128u) {
        scar_mmap_close(&mv);
        return -1;
    }
    const uint8_t* s_base = (const uint8_t*)mv.base_ptr;
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, s_base, sizeof(shdr));

    if (((uintptr_t)s_base & 7u) != 0u ||
        scar_sfield_v9_verify_layout_bytes(s_base, mv.byte_len, 1) != 0) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_descs = (const ScarTensorDescV9*)(const void*)(s_base + shdr.desc_offset);
    uint32_t snd = shdr.num_descriptors;

    const int src_is_lean = (shdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1 : 0;
    const int out_is_lean = promote_to_titan ? 0 : src_is_lean;
    uint32_t df0 = shdr.d_form, dw0 = shdr.d_world, db0 = shdr.d_bus, dk0 = shdr.d_key, M0 = shdr.num_cycles;
    uint32_t V   = shdr.vocab_size;
    uint32_t G0  = shdr.num_subspaces;
    uint32_t rs  = shdr.scar_rank;
    uint32_t E0  = shdr.num_mos_experts;
    uint32_t E1  = (target_mos_experts >= E0 && target_mos_experts > 0u) ? target_mos_experts : E0;
    uint32_t src_is_mh = 0u, src_lmem = 1u;
    if (scar_sfield_v9_reconcile_mh_presence(
            s_descs, snd, M0, shdr.flags, db0, dk0, G0, &src_is_mh, &src_lmem) != 0) {
        scar_mmap_close(&mv);
        return -1;
    }
    if (df0 == 0u || dw0 == 0u || db0 == 0u || dk0 == 0u || M0 == 0u || V == 0u || G0 == 0u || rs == 0u ||
        (df0 & 63u) != 0u || (dw0 & 63u) != 0u || (db0 & 63u) != 0u || (dk0 & 63u) != 0u ||
        (db0 % G0) != 0u ||
        (target_d_form & 63u) != 0u || (target_d_world & 63u) != 0u ||
        (target_d_bus & 63u) != 0u || (target_d_key & 63u) != 0u ||
        target_d_form > SCAR_MAX_DIM_ALIGN64 || target_d_world > SCAR_MAX_DIM_ALIGN64 ||
        target_d_bus > SCAR_MAX_DIM_ALIGN64 || target_d_key > SCAR_MAX_DIM_ALIGN64 ||
        M0 > SCAR_MAX_MACRO_CYCLES || target_cycles > SCAR_MAX_MACRO_CYCLES || E1 > SCAR_MAX_MOS_EXPERTS) {
        scar_mmap_close(&mv);
        return -1;
    }

    ScarEngineConfig cfg_work;
    if (out_is_lean) {
        scar_lean_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    } else {
        scar_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    }
    cfg_work.vocab_size = V;
    cfg_work.d_form  = scar_model_align64_dim(target_d_form  >= df0 ? target_d_form  : df0);
    cfg_work.d_world = scar_model_align64_dim(target_d_world >= dw0 ? target_d_world : dw0);
    cfg_work.d_bus   = scar_model_align64_dim(target_d_bus   >= db0 ? target_d_bus   : db0);
    if (src_is_mh != 0u) {
        uint32_t eff_dk = (target_d_key > 0u) ? target_d_key : cfg_work.d_bus;
        if (eff_dk != cfg_work.d_bus) {
            scar_mmap_close(&mv);
            return -1;
        }
        cfg_work.d_key = cfg_work.d_bus;
    } else {
        cfg_work.d_key = scar_model_align64_dim(target_d_key >= dk0 ? target_d_key : dk0);
    }
    cfg_work.num_cycles = (target_cycles >= M0) ? target_cycles : M0;
    const uint32_t G = (src_is_mh != 0u) ? (cfg_work.d_bus >> 6) : G0;
    cfg_work.num_subspaces = G;
    cfg_work.enable_scache_mh = src_is_mh;
    uint32_t dst_lmem = src_lmem;
    if (target_num_mem_stages > 0u) {
        if (src_is_mh == 0u || target_num_mem_stages < src_lmem || target_num_mem_stages > cfg_work.num_cycles) {
            scar_mmap_close(&mv);
            return -1;
        }
        dst_lmem = target_num_mem_stages;
    }
    cfg_work.num_mem_stages = dst_lmem;
    cfg_work.scar_rank = rs;
    cfg_work.num_mos_experts = E1;
    if (cfg_work.d_form == 0u || cfg_work.d_form > SCAR_MAX_DIM_ALIGN64 ||
        cfg_work.d_world == 0u || cfg_work.d_world > SCAR_MAX_DIM_ALIGN64 ||
        cfg_work.d_bus == 0u || cfg_work.d_bus > SCAR_MAX_DIM_ALIGN64 || (cfg_work.d_bus % G) != 0u ||
        cfg_work.d_key == 0u || cfg_work.d_key > SCAR_MAX_DIM_ALIGN64 ||
        (src_is_mh != 0u && !scar_core_mh_geometry_valid(cfg_work.d_bus, cfg_work.d_key, G)) ||
        cfg_work.num_cycles > SCAR_MAX_MACRO_CYCLES || V > 65535u || G > 65535u || rs > 65535u) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_ff0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_E8(0));
    if (s_ff0 == NULL || df0 == 0u || s_ff0->rows < 2u * df0 || (s_ff0->rows % (2u * df0)) != 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    uint32_t rb = s_ff0->rows / (2u * df0);
    if (rb == 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    cfg_work.base_rank = rb;

    const int flag_has_mos   = ((shdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u) ? 1 : 0;
    const int flag_dual_cone = ((shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? 1 : 0;
    const int any_src_mos    = scar_sfield_v9_has_any_mos_desc(s_descs, snd, M0);
    if (flag_dual_cone && (!flag_has_mos || !any_src_mos || E0 == 0u)) {
        scar_mmap_close(&mv);
        return -1;
    }

    uint32_t rm = 0u;
    float saved_topk = src_is_lean ? 1.0f : 2.0f;
    if (flag_has_mos || any_src_mos || E0 > 0u) {
        const ScarTensorDescV9* s_mu0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_U(0));
        if (!flag_has_mos || E0 == 0u || s_mu0 == NULL || s_mu0->rows < E0 || (s_mu0->rows % E0) != 0u) {
            scar_mmap_close(&mv);
            return -1;
        }
        rm = s_mu0->rows / E0;
        if (rm == 0u || rm > 65535u) {
            scar_mmap_close(&mv);
            return -1;
        }
        const ScarTensorDescV9* s_mkg0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
        if (s_mkg0 != NULL) {
            saved_topk = (float)scar_sfield_v9_parse_mos_top_k(s_mkg0->gamma_scar, (uint32_t)(saved_topk + 0.5f));
        }
    } else if (E1 > 0u) {
        rm = 4u;
    }
    if (target_mos_topk > 0u && E1 > 0u) {
        uint32_t tk_clamped = target_mos_topk;
        if (tk_clamped > SCAR_MOS_MAX_TOPK) tk_clamped = SCAR_MOS_MAX_TOPK;
        if (tk_clamped > E1) tk_clamped = E1;
        saved_topk = (float)tk_clamped;
    }
    cfg_work.mos_rank = rm;
    cfg_work.mos_top_k = (uint32_t)(saved_topk + 0.5f);
    if (cfg_work.mos_top_k > SCAR_MOS_MAX_TOPK) cfg_work.mos_top_k = SCAR_MOS_MAX_TOPK;
    if (E1 > 0u && cfg_work.mos_top_k > E1) cfg_work.mos_top_k = E1;

    uint32_t df1 = cfg_work.d_form;
    uint32_t dw1 = cfg_work.d_world;
    uint32_t db1 = cfg_work.d_bus;
    uint32_t dk1 = cfg_work.d_key;
    uint32_t M1  = cfg_work.num_cycles;

    uint32_t d1_max_fw = (df1 > dw1) ? df1 : dw1;
    if ((uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d1_max_fw) ||
        (E1 > 0u && rm > 0u && (uint64_t)E1 > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        scar_mmap_close(&mv);
        return -1;
    }

    uint32_t in_ff1   = scar_model_flow_cond_cols(dw1, db1);
    uint32_t in_fw1   = scar_model_flow_cond_cols(df1, db1);

    #define SRC_DESC(lid) scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)(lid))

    const int has_vp  = (SRC_DESC(SCAR_LID_VALUE_POLE) != NULL);
    const int has_gu  = (SRC_DESC(SCAR_LID_GOLDEN_U_LANG) != NULL);
    const int has_bs  = (SRC_DESC(SCAR_LID_BEHRENS_SCHARF) != NULL);
    const int has_p3d = (SRC_DESC(SCAR_LID_POINT3D_POLES) != NULL);
    const int has_tri = (SRC_DESC(SCAR_LID_TRI_COMPASS_E8) != NULL);
    const int has_p3v = (SRC_DESC(SCAR_LID_POINT3D_VEL_E8) != NULL);
    const int has_mix = (SRC_DESC(SCAR_LID_MIX_W_E8(0)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(0)) != NULL);
    int any_mix = 0;
    for (uint32_t m_chk = 0u; m_chk < M0; ++m_chk) {
        if (SRC_DESC(SCAR_LID_MIX_W_E8(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TA(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TB(m_chk)) != NULL ||
            SRC_DESC(SCAR_LID_MIX_F_E8(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TA(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TB(m_chk)) != NULL) {
            any_mix = 1;
            break;
        }
    }

    const int want_vp  = promote_to_titan ? 1 : has_vp;
    const int want_gu  = 1; /* Mandatory GoldenSlice in 100% of models! */
    const int want_bs  = promote_to_titan ? 1 : has_bs;
    const int want_p3d = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3d));
    const int want_tri = promote_to_titan ? 1 : has_tri;
    const int want_p3v = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3v));
    const int want_mix = promote_to_titan ? 1 : (has_mix && !out_is_lean);

    {
        uint32_t in_qkv0 = df0 + dw0;
        uint32_t out_qkv0_min = 2u * dk0 + db0 + G0;
        uint32_t out_qkv0_max = scar_model_qkv_rows(dk0, db0, G0);
        uint32_t in_ff0 = scar_model_flow_cond_cols(dw0, db0);
        uint32_t in_fw0 = scar_model_flow_cond_cols(df0, db0);
        const ScarTensorDescV9* sqkv = NULL;
        int bad_src =
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BYTE_FORM_POLES,   SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BYTE_WORLD_POLES,  SCAR_TKIND_POLE_F32, V,  dw0, (uint64_t)V * dw0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_REFLEX_POLES,      SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_FORM_ANCHORS,  SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_WORLD_ANCHORS, SCAR_TKIND_POLE_F32, V,  dw0, (uint64_t)V * dw0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_BUS_ANCHORS,   SCAR_TKIND_POLE_F32, V,  db0, (uint64_t)V * db0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_HEAD_SCALARS,      SCAR_TKIND_BUF_F32,  SCAR_HS_COUNT, 1u, (uint64_t)SCAR_HS_COUNT * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_e8_scar_op(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B,
                                                out_qkv0_min, out_qkv0_max, in_qkv0, in_qkv0, rs, 1, 0, &sqkv, NULL, NULL) != 0) ||
            (sqkv->rank != rs);
        if (!bad_src) {
            /* Reject any NaN / +-Inf in all SCAR_TKIND_POLE_F32 & SCAR_TKIND_BUF_F32 source descriptors */
            for (uint32_t di = 0u; di < shdr.num_descriptors; ++di) {
                if (s_descs[di].kind == SCAR_TKIND_POLE_F32 || s_descs[di].kind == SCAR_TKIND_BUF_F32) {
                    if ((s_descs[di].byte_offset & 3ULL) != 0ULL || (s_descs[di].byte_len & 3ULL) != 0ULL) {
                        bad_src = 1;
                        break;
                    }
                    const float* fvals = (const float*)(const void*)(s_base + s_descs[di].byte_offset);
                    size_t nf = (size_t)(s_descs[di].byte_len >> 2);
                    for (size_t k = 0u; k < nf; ++k) {
                        if (!scar_isfinite_f32(fvals[k])) {
                            bad_src = 1;
                            break;
                        }
                    }
                    if (bad_src) break;
                }
            }
        }
        if (!bad_src && scar_sfield_v9_reconcile_3d_presence(s_descs, snd, shdr.flags, NULL) != 0) {
            bad_src = 1;
        }
        if (!bad_src && ((src_is_lean && any_mix) || (!src_is_lean && (!has_vp || !has_bs || !has_tri || !has_mix)))) {
            bad_src = 1;
        }
        if (!bad_src) {
            bad_src =
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_VALUE_POLE,     SCAR_TKIND_POLE_F32, 1u,  dw0,      (uint64_t)dw0 * 4ULL,          0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_GOLDEN_U_LANG,  SCAR_TKIND_BUF_F32,  SCAR_GOLDEN_SLICE_ROWS,  dw0,      (uint64_t)SCAR_GOLDEN_SLICE_ROWS * dw0 * 4ULL,             0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BEHRENS_SCHARF, SCAR_TKIND_BUF_F32,  SCAR_BEHRENS_TOTAL_ROWS, dk0,      (uint64_t)SCAR_BEHRENS_TOTAL_ROWS * dk0 * 4ULL,            0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_POINT3D_POLES,  SCAR_TKIND_POLE_F32, SCAR_P3D_NUM_ANCHORS,    dw0 + 3u, ((uint64_t)SCAR_P3D_NUM_ANCHORS * (dw0 + 3u)) * 4ULL,      0, NULL, NULL) != 0);
        }
        if (!bad_src) {
            const ScarTensorDescV9* stri = NULL;
            bad_src = (scar_sfield_v9_validate_e8_scar_op(
                s_base, mv.byte_len, s_descs, snd,
                SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B,
                db0, db0, 3u * dw0, 3u * dw0, rs, 0, 0, &stri, NULL, NULL) != 0) ||
                (stri != NULL && stri->rank != rs); /* V5-01: unconditional rank match */
        }
        if (!bad_src) {
            const ScarTensorDescV9* sp3v = NULL;
            /* Accept both legacy unscarred (rank == 0, TA/TB absent) and scarred (rank == rs > 0, TA/TB valid) */
            bad_src = (scar_sfield_v9_validate_e8_scar_op(
                s_base, mv.byte_len, s_descs, snd,
                SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB,
                64u, 64u, dw0 + 64u, dw0 + 64u, rs, 0, 0, &sp3v, NULL, NULL) != 0) ||
                (sp3v != NULL && sp3v->rank != 0u && sp3v->rank != rs);
        }
        for (uint32_t m = 0u; m < M0 && !bad_src; ++m) {
            const ScarTensorDescV9 *sff = NULL, *sfw = NULL;
            bad_src =
                (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m),
                    2u * rb * df0, 2u * rb * df0, in_ff0, in_ff0, rs, 1, 0, &sff, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m),
                    2u * rb * dw0, 2u * rb * dw0, in_fw0, in_fw0, rs, 1, 0, &sfw, NULL, NULL) != 0) ||
                (sff->rank != rs) || (sfw->rank != rs);
            if (!bad_src && E0 > 0u && rm > 0u) {
                uint32_t rm_f = 0u, rm_w = 0u;
                bad_src =
                    (scar_sfield_v9_validate_mos_bank(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                        E0, dw0, dw0 + db0, df0, &rm_f, NULL, NULL, NULL, NULL, NULL) != 0) ||
                    (scar_sfield_v9_validate_mos_bank(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                        E0, df0, df0 + db0, dw0, &rm_w, NULL, NULL, NULL, NULL, NULL) != 0) ||
                    (rm_f != rm) || (rm_w != rm);
            }
            if (!bad_src && !src_is_lean && (has_mix || SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL || SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL ||
                                             SRC_DESC(SCAR_LID_MIX_W_TA(m)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TB(m)) != NULL ||
                                             SRC_DESC(SCAR_LID_MIX_F_TA(m)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TB(m)) != NULL)) {
                const ScarTensorDescV9 *smw = NULL, *smf = NULL;
                bad_src =
                    (scar_sfield_v9_validate_e8_scar_op(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m),
                        dw0, dw0, df0 + db0, df0 + db0, rs, 1, 0, &smw, NULL, NULL) != 0) ||
                    (scar_sfield_v9_validate_e8_scar_op(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m),
                        df0, df0, dw0 + db0, dw0 + db0, rs, 1, 0, &smf, NULL, NULL) != 0) ||
                    (smw->rank != 0u && smw->rank != rs) || (smf->rank != 0u && smf->rank != rs);
            }
            if (!bad_src && m > 0u &&
                (SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)) != NULL ||
                 SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) != NULL ||
                 SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) != NULL)) {
                const ScarTensorDescV9* smq = NULL;
                bad_src = (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                    out_qkv0_min, out_qkv0_max, in_qkv0, in_qkv0, rs, 1, 0, &smq, NULL, NULL) != 0) ||
                    (smq->rank != rs);
            }
        }
        if (bad_src) {
            scar_mmap_close(&mv);
            return -1;
        }
    }

    uint32_t src_f2_pb = src_is_lean ? 1u : 8u;
    uint32_t src_wy_csz = src_is_lean ? 16u : 64u;
    float src_s1_g0 = src_is_lean ? 0.0f : 0.18f;
    float src_s2_surp = src_is_lean ? 0.32f : 0.45f;
    {
        const ScarTensorDescV9* s_hs_meta = SRC_DESC(SCAR_LID_HEAD_SCALARS);
        if (s_hs_meta != NULL && scar_isfinite_f32(s_hs_meta->gamma_scar) &&
            s_hs_meta->gamma_scar > 0.0f && s_hs_meta->gamma_scar <= 1.0f) {
            src_f2_pb = 8u;
        }
        const ScarTensorDescV9* s_vp_meta = SRC_DESC(SCAR_LID_VALUE_POLE);
        if (s_vp_meta != NULL && scar_isfinite_f32(s_vp_meta->tau_base) && s_vp_meta->tau_base >= 0.0f && s_vp_meta->tau_base <= 2.0f &&
            scar_isfinite_f32(s_vp_meta->gamma_scar) && s_vp_meta->gamma_scar >= 0.0f && s_vp_meta->gamma_scar <= 2.0f) {
            src_s1_g0 = s_vp_meta->tau_base;
            src_s2_surp = s_vp_meta->gamma_scar;
        }
        const ScarTensorDescV9* s_gu_meta = SRC_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (s_gu_meta != NULL) {
            scar_unpack_golden_exec_caps(
                s_gu_meta->rank, s_gu_meta->tau_base, s_gu_meta->gamma_scar,
                &src_f2_pb, &src_wy_csz, &src_s1_g0, &src_s2_surp
            );
        }
    }
    uint32_t src_bb = 1u;
    {
        const ScarTensorDescV9* s_hs_meta = SRC_DESC(SCAR_LID_HEAD_SCALARS);
        const ScarTensorDescV9* s_ob_meta = SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS);
        if (s_ob_meta == NULL ||
            scar_unpack_sfield_scache_caps(
                shdr.flags,
                s_hs_meta != NULL, s_hs_meta != NULL ? s_hs_meta->rank : 0u,
                1, s_ob_meta->rank,
                NULL, NULL, &src_bb) != 0) {
            scar_mmap_close(&mv);
            return -1;
        }
    }
    uint32_t dst_golden_caps = scar_pack_golden_exec_caps(src_f2_pb, src_wy_csz);

    size_t max_descs = (size_t)scar_sfield_v9_max_descriptors(M1);
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    uint8_t* dst_cyc_mem = NULL;
    if (src_is_mh != 0u && dst_lmem > 1u) {
        dst_cyc_mem = (uint8_t*)calloc((size_t)M1, 1u);
        if (dst_cyc_mem == NULL) {
            free(bld.descs);
            scar_mmap_close(&mv);
            return -1;
        }
        uint32_t placed = 1u; /* Stage 0 */
        for (uint32_t m = 1u; m < M0; ++m) {
            if (SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)) != NULL) {
                dst_cyc_mem[m] = 1u; /* Preserve exact source slot m < M0 */
                ++placed;
            }
        }
        uint32_t to_add = (dst_lmem > placed) ? (dst_lmem - placed) : 0u;
        if (to_add > 0u) {
            /* Place new zero-shock stages evenly in [M0..M1-1] first, then any unoccupied [1..M0-1] */
            uint32_t new_span = M1 - M0;
            uint32_t add_in_new = (to_add <= new_span) ? to_add : new_span;
            for (uint32_t k = 0u; k < add_in_new; ++k) {
                uint32_t m_slot = M0 + (k * new_span) / add_in_new;
                if (m_slot < M1 && dst_cyc_mem[m_slot] == 0u) {
                    dst_cyc_mem[m_slot] = 2u; /* Newly seeded zero-shock Q==K, V==0x00 */
                    --to_add;
                }
            }
            for (uint32_t m = M0; m < M1 && to_add > 0u; ++m) {
                if (dst_cyc_mem[m] == 0u) {
                    dst_cyc_mem[m] = 2u;
                    --to_add;
                }
            }
            for (uint32_t m = 1u; m < M0 && to_add > 0u; ++m) {
                if (dst_cyc_mem[m] == 0u) {
                    dst_cyc_mem[m] = 2u;
                    --to_add;
                }
            }
        }
    }

    ScarV9ModelDescLayoutSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.V = V; sp.df = df1; sp.dw = dw1; sp.db = db1; sp.dk = dk1;
    sp.G = G; sp.M = M1; sp.rb = rb; sp.rs = rs; sp.E = E1; sp.rm = rm;
    sp.want_vp = want_vp; sp.want_gu = want_gu; sp.want_bs = want_bs;
    sp.want_p3d = want_p3d; sp.want_tri = want_tri; sp.want_p3v = want_p3v; sp.want_mix = want_mix;
    sp.golden_caps = dst_golden_caps;
    sp.head_bus_caps = 0u;
    sp.s1_g0_theta = src_s1_g0;
    sp.s2_surprise_theta = src_s2_surp;
    sp.vacuum_kappa = 1.0f;
    sp.f2_coalesce_theta = 0.0f;
    sp.mos_topk_f32 = saved_topk;
    sp.tau_qkv = 0.0f; sp.tau_tri = 0.0f; sp.tau_p3v = SCAR_INIT_TAU_POINT3D_VEL; sp.tau_flow = 0.0f; sp.tau_mix = 0.0f;
    sp.cycle_has_mem = dst_cyc_mem;
    scar_v9_reserve_model_descriptors(&bld, &sp);

    uint64_t desc_off = 64ULL;
    uint64_t pay_off  = SCAR_ALIGN64_U64(desc_off + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].byte_offset += pay_off;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64_U64(pay_off + bld.cur_offset);
    void* d_raw = scar_aligned_alloc64(total_bytes);
    if (d_raw == NULL) {
        free(dst_cyc_mem);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    memset(d_raw, 0, total_bytes);
    uint8_t* d_base = (uint8_t*)d_raw;

    #define DST_DESC(lid) scar_sfield_v9_find_mut_desc(bld.descs, (uint32_t)bld.count, (uint16_t)(lid))

    /* 1. Expand Float32 Poles & Auxiliary Buffers (or seed Day-0 zero-shock Titan organs!) */
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   V, db0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   db1);
    DST_DESC(SCAR_LID_OUT_BUS_ANCHORS)->rank = (promote_to_titan && src_is_lean)
        ? scar_pack_sfield_biorth_buckets(SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS)
        : scar_pack_sfield_biorth_buckets(src_bb);
    if (want_vp) {
        if (has_vp) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), cfg_work.d_world);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = SRC_DESC(SCAR_LID_VALUE_POLE)->tau_base;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = SRC_DESC(SCAR_LID_VALUE_POLE)->gamma_scar;
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, (int)cfg_work.d_world, 563ULL);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = src_s1_g0;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = src_s2_surp;
        }
    }
    if (want_gu) {
        if (has_gu) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), SCAR_GOLDEN_SLICE_ROWS, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), cfg_work.d_world);
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), (int)SCAR_GOLDEN_SLICE_ROWS, (int)cfg_work.d_world, 607ULL);
        }
    }
    if (want_bs) {
        if (has_bs) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), SCAR_BEHRENS_TOTAL_ROWS, dk0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), dk1);
        } else {
            /* Day-0 Zero-Shock: rows 0..7 u_tilde == 0 (P_BS == I), rows 8..15 u_jam harmonic orthonormal! */
            float* bs_ptr = (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset);
            scar_build_harmonic_unit_frame_f32(bs_ptr + (size_t)SCAR_BEHRENS_RANK * dk1, (int)SCAR_BEHRENS_RANK, (int)dk1, 641ULL);
        }
    }
    memcpy(d_base + DST_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, s_base + SRC_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, (size_t)SCAR_HS_COUNT * sizeof(float));
    DST_DESC(SCAR_LID_HEAD_SCALARS)->rank       = (promote_to_titan && src_is_lean)
        ? scar_pack_sfield_bus_caps(SCAR_SFIELD_DEFAULT_RING_LEN, SCAR_SFIELD_DEFAULT_BIORTH_SLOTS)
        : SRC_DESC(SCAR_LID_HEAD_SCALARS)->rank;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->tau_base   = SRC_DESC(SCAR_LID_HEAD_SCALARS)->tau_base;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar = SRC_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar;

    if (want_p3d) {
        float* dp3 = (float*)(void*)(d_base + DST_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
        if (has_p3d) {
            const float* sp3 = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
            scar_copy_f32_rows_padded(sp3, SCAR_P3D_NUM_ANCHORS, dw0, dp3, cfg_work.d_world);
            memcpy(dp3 + (size_t)SCAR_P3D_NUM_ANCHORS * cfg_work.d_world, sp3 + (size_t)SCAR_P3D_NUM_ANCHORS * dw0, (size_t)(SCAR_P3D_NUM_ANCHORS * 3u) * sizeof(float));
        } else {
            scar_build_harmonic_unit_frame_f32(dp3, (int)SCAR_P3D_NUM_ANCHORS, (int)cfg_work.d_world, 701ULL);
            float* dirs3 = dp3 + (size_t)SCAR_P3D_NUM_ANCHORS * cfg_work.d_world;
            for (uint32_t i = 0u; i < SCAR_P3D_NUM_ANCHORS; ++i) {
                scar_core_p3d_target_crystal_dir(i, dirs3 + i * 3u);
            }
        }
    }

    /* 2. Expand BUS_QKV_E8 (+ optional TRI_COMPASS_E8, POINT3D_VEL_E8) */
    {
        ScarIsoSegMap r_qkv[4] = {
            {0u,              0u,              dk0},
            {dk0,             dk1,             dk0},
            {2u * dk0,        2u * dk1,        db0},
            {2u * dk0 + db0,  2u * dk1 + db1,  G0}
        };
        ScarIsoSegMap c_qkv[2] = {
            {0u,  0u,  df0},
            {df0, df1, dw0}
        };
        scar_expand_e8_ternary_segmented(
            s_base, SRC_DESC(SCAR_LID_BUS_QKV_E8), rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            d_base, DST_DESC(SCAR_LID_BUS_QKV_E8), rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            r_qkv, 4, c_qkv, 2
        );
    }
    if (want_tri) {
        if (has_tri) {
            ScarIsoSegMap r_tri[1] = {{0u, 0u, db0}};
            ScarIsoSegMap c_tri[3] = {
                {0u,       0u,                    dw0},
                {dw0,      cfg_work.d_world,      dw0},
                {2u * dw0, 2u * cfg_work.d_world, dw0}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                d_base, DST_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                r_tri, 1, c_tri, 3
            );
        } else {
            /* Day-0 Zero-Shock: harmonic E8/ternary directions seeded, tau_base=0, gamma_scar=0 */
            ScarTensorDescV9* de = DST_DESC(SCAR_LID_TRI_COMPASS_E8);
            ScarTensorDescV9* da = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
            ScarTensorDescV9* dbb = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
            float dummy_g = 0.0f;
            if (scar_seed_e8_ternary_operator(
                    (int)db1, (int)(3u * cfg_work.d_world), (int)rs, SCAR_INIT_TAU_TRI_COMPASS, 1301ULL,
                    d_base + de->byte_offset,
                    (uint16_t*)(void*)(d_base + de->byte_offset + scar_op_e8_shells_offset(de->rows, de->cols)),
                    da ? (d_base + da->byte_offset) : NULL,
                    dbb ? (d_base + dbb->byte_offset) : NULL,
                    &dummy_g
                ) != 0) {
                free(d_base);
                free(dst_cyc_mem);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            de->tau_base = 0.0f;
            de->gamma_scar = 0.0f;
        }
    }
    if (want_p3v) {
        ScarTensorDescV9* dp3v = DST_DESC(SCAR_LID_POINT3D_VEL_E8);
        ScarTensorDescV9* dp3a = (rs > 0u) ? DST_DESC(SCAR_LID_POINT3D_VEL_TA) : NULL;
        ScarTensorDescV9* dp3b = (rs > 0u) ? DST_DESC(SCAR_LID_POINT3D_VEL_TB) : NULL;
        if (has_p3v) {
            const ScarTensorDescV9* sp3v = SRC_DESC(SCAR_LID_POINT3D_VEL_E8);
            ScarIsoSegMap r_p3[1] = {{0u, 0u, 64u}};
            ScarIsoSegMap c_p3[2] = {
                {0u,  0u,               dw0},
                {dw0, cfg_work.d_world, 64u}
            };
            if (sp3v->rank > 0u && rs > 0u) {
                scar_expand_e8_ternary_segmented(
                    s_base, sp3v, SRC_DESC(SCAR_LID_POINT3D_VEL_TA), SRC_DESC(SCAR_LID_POINT3D_VEL_TB),
                    d_base, dp3v, dp3a, dp3b,
                    r_p3, 1, c_p3, 2
                );
            } else {
                scar_expand_e8_ternary_segmented(
                    s_base, sp3v, NULL, NULL,
                    d_base, dp3v, NULL, NULL,
                    r_p3, 1, c_p3, 2
                );
                if (rs > 0u && dp3a != NULL && dp3b != NULL) {
                    if (scar_seed_ternary_scar_zero_gamma(d_base + dp3a->byte_offset, d_base + dp3b->byte_offset,
                                                          64u, cfg_work.d_world + 64u, rs, 1409ULL) != 0) {
                        free(d_base);
                        free(dst_cyc_mem);
                        free(bld.descs);
                        scar_mmap_close(&mv);
                        return -1;
                    }
                    dp3v->rank = rs;
                    dp3v->gamma_scar = 0.0f;
                }
            }
        } else {
            if (scar_seed_e8_ternary_operator(
                    64, (int)(cfg_work.d_world + 64u), (int)rs, SCAR_INIT_TAU_POINT3D_VEL, 1409ULL,
                    d_base + dp3v->byte_offset,
                    (uint16_t*)(void*)(d_base + dp3v->byte_offset + scar_op_e8_shells_offset(dp3v->rows, dp3v->cols)),
                    dp3a ? (d_base + dp3a->byte_offset) : NULL,
                    dp3b ? (d_base + dp3b->byte_offset) : NULL,
                    &dp3v->gamma_scar
                ) != 0) {
                free(d_base);
                free(dst_cyc_mem);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            dp3v->tau_base = SCAR_INIT_TAU_POINT3D_VEL;
        }
    }

    /* 3. Expand Existing Cycles (m < M0) Isometrically; Initialize New Cycles (m >= M0) as Exact Identity */
    ScarIsoSegMap* r_flow = (ScarIsoSegMap*)malloc((size_t)2u * rb * sizeof(ScarIsoSegMap));
    if (r_flow == NULL) {
        free(d_base);
        free(dst_cyc_mem);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    int seed_err = 0;
    double sum_abs_gam_f = 0.0, sum_abs_gam_w = 0.0;
    uint32_t cnt_gam_f = 0u, cnt_gam_w = 0u;
    for (uint32_t m = 0; m < M1 && !seed_err; ++m) {
        if (m < M0) {
            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * df0;
                r_flow[j].dst_off = j * df1;
                r_flow[j].len     = df0;
            }
            ScarIsoSegMap c_ff[3] = {
                {0u,        0u,                     dw0},
                {dw0,       cfg_work.d_world,       db0},
                {dw0 + db0, cfg_work.d_world + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_ff, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_f = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_f = 0.0;
                uint32_t cyc_cnt_gam_f = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset), E0, dw0,
                        dp_f, cfg_work.d_world
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                    float mos_scale_f = sqrtf((float)(cfg_work.d_world + db1) / (float)(dw0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_f);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_f += g_abs;
                            ++cyc_cnt_gam_f;
                        }
                        sum_abs_gam_f += g_abs;
                        ++cnt_gam_f;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        const size_t df1_tb = (size_t)scar_ternary_row_bytes(df1);
                        const size_t df0_tb = (size_t)scar_ternary_row_bytes(df0);
                        const size_t wb1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world + db1);
                        const size_t wb0_tb = (size_t)scar_ternary_row_bytes(dw0 + db0);
                        const size_t dw1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world);
                        const size_t dw0_tb = (size_t)scar_ternary_row_bytes(dw0);
                        const size_t db0_tb = (size_t)scar_ternary_row_bytes(db0);
                        memcpy(du + (size_t)r * df1_tb, su + (size_t)r * df0_tb, df0_tb);
                        memcpy(db_p + (size_t)r * df1_tb, sb + (size_t)r * df0_tb, df0_tb);
                        memcpy(da + (size_t)r * wb1_tb, sa + (size_t)r * wb0_tb, dw0_tb);
                        memcpy(da + (size_t)r * wb1_tb + dw1_tb,
                               sa + (size_t)r * wb0_tb + dw0_tb, db0_tb);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_f > 0u && cyc_sum_gam_f > 0.0)
                        ? (float)(cyc_sum_gam_f / (double)cyc_cnt_gam_f)
                        : ((cnt_gam_f > 0u && sum_abs_gam_f > 0.0) ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : SCAR_MOS_EXPAND_FALLBACK_GAMMA);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                    /* Day-0 Zero-Shock: kappa = SCAR_MOS_EXPAND_DORMANT_KAPPA guarantees gate == 0.0f on existing macro-cycles m < M0 (even E0 == 0 -> E1 > 0),
                     * while storing full active_mean gamma on disk; Step 1 of training wakes kappa -> scar_mos_scaled_kappa_f32(d_cond)! */
                    float init_kap = SCAR_MOS_EXPAND_DORMANT_KAPPA;
                    if (scar_seed_collinear_mos_experts(
                            dp_f, dkg, du, da, db_p, e_copied, E1, rm,
                            cfg_work.d_world, cfg_work.d_world + db1, df1,
                            init_kap, init_gam, 8801ULL + m * 53ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * dw0;
                r_flow[j].dst_off = j * cfg_work.d_world;
                r_flow[j].len     = dw0;
            }
            ScarIsoSegMap c_fw[3] = {
                {0u,        0u,        df0},
                {df0,       df1,       db0},
                {df0 + db0, df1 + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_fw, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_w = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_w = 0.0;
                uint32_t cyc_cnt_gam_w = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset), E0, df0,
                        dp_w, df1
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                    float mos_scale_w = sqrtf((float)(df1 + db1) / (float)(df0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_w);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_w += g_abs;
                            ++cyc_cnt_gam_w;
                        }
                        sum_abs_gam_w += g_abs;
                        ++cnt_gam_w;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        const size_t dw1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world);
                        const size_t dw0_tb = (size_t)scar_ternary_row_bytes(dw0);
                        const size_t fb1_tb = (size_t)scar_ternary_row_bytes(df1 + db1);
                        const size_t fb0_tb = (size_t)scar_ternary_row_bytes(df0 + db0);
                        const size_t df1_tb = (size_t)scar_ternary_row_bytes(df1);
                        const size_t df0_tb = (size_t)scar_ternary_row_bytes(df0);
                        const size_t db0_tb = (size_t)scar_ternary_row_bytes(db0);
                        memcpy(du + (size_t)r * dw1_tb, su + (size_t)r * dw0_tb, dw0_tb);
                        memcpy(db_p + (size_t)r * dw1_tb, sb + (size_t)r * dw0_tb, dw0_tb);
                        memcpy(da + (size_t)r * fb1_tb, sa + (size_t)r * fb0_tb, df0_tb);
                        memcpy(da + (size_t)r * fb1_tb + df1_tb,
                               sa + (size_t)r * fb0_tb + df0_tb, db0_tb);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_w > 0u && cyc_sum_gam_w > 0.0)
                        ? (float)(cyc_sum_gam_w / (double)cyc_cnt_gam_w)
                        : ((cnt_gam_w > 0u && sum_abs_gam_w > 0.0) ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : SCAR_MOS_EXPAND_FALLBACK_GAMMA);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                    float init_kap = SCAR_MOS_EXPAND_DORMANT_KAPPA;
                    if (scar_seed_collinear_mos_experts(
                            dp_w, dkg, du, da, db_p, e_copied, E1, rm,
                            df1, df1 + db1, cfg_work.d_world,
                            init_kap, init_gam, 8903ULL + m * 59ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            if (want_mix) {
                ScarTensorDescV9* dmw  = DST_DESC(SCAR_LID_MIX_W_E8(m));
                ScarTensorDescV9* dmwa = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_W_TA(m)) : NULL;
                ScarTensorDescV9* dmwb = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_W_TB(m)) : NULL;
                ScarTensorDescV9* dmf  = DST_DESC(SCAR_LID_MIX_F_E8(m));
                ScarTensorDescV9* dmfa = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_F_TA(m)) : NULL;
                ScarTensorDescV9* dmfb = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_F_TB(m)) : NULL;
                if (has_mix && !src_is_lean && SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL) {
                    const ScarTensorDescV9* smw = SRC_DESC(SCAR_LID_MIX_W_E8(m));
                    const ScarTensorDescV9* smf = SRC_DESC(SCAR_LID_MIX_F_E8(m));
                    ScarIsoSegMap r_mw[1] = {{0u, 0u, dw0}};
                    ScarIsoSegMap c_mw[2] = {{0u, 0u, df0}, {df0, df1, db0}};
                    if (smw->rank > 0u && rs > 0u) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smw, SRC_DESC(SCAR_LID_MIX_W_TA(m)), SRC_DESC(SCAR_LID_MIX_W_TB(m)),
                            d_base, dmw, dmwa, dmwb,
                            r_mw, 1, c_mw, 2
                        );
                    } else {
                        scar_expand_e8_ternary_segmented(
                            s_base, smw, NULL, NULL,
                            d_base, dmw, NULL, NULL,
                            r_mw, 1, c_mw, 2
                        );
                        if (rs > 0u && dmwa != NULL && dmwb != NULL) {
                            if (scar_seed_ternary_scar_zero_gamma(d_base + dmwa->byte_offset, d_base + dmwb->byte_offset,
                                                                  cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0) {
                                seed_err = 1;
                            }
                            dmw->rank = rs;
                            dmw->gamma_scar = 0.0f;
                        }
                    }
                    ScarIsoSegMap r_mf[1] = {{0u, 0u, df0}};
                    ScarIsoSegMap c_mf[2] = {{0u, 0u, dw0}, {dw0, cfg_work.d_world, db0}};
                    if (smf->rank > 0u && rs > 0u) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smf, SRC_DESC(SCAR_LID_MIX_F_TA(m)), SRC_DESC(SCAR_LID_MIX_F_TB(m)),
                            d_base, dmf, dmfa, dmfb,
                            r_mf, 1, c_mf, 2
                        );
                    } else if (!seed_err) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smf, NULL, NULL,
                            d_base, dmf, NULL, NULL,
                            r_mf, 1, c_mf, 2
                        );
                        if (rs > 0u && dmfa != NULL && dmfb != NULL) {
                            if (scar_seed_ternary_scar_zero_gamma(d_base + dmfa->byte_offset, d_base + dmfb->byte_offset,
                                                                  df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                                seed_err = 1;
                            }
                            dmf->rank = rs;
                            dmf->gamma_scar = 0.0f;
                        }
                    }
                } else {
                    if (scar_seed_periodic64_mixer_e8(d_base, dmw, dmwa, dmwb, cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0 ||
                        scar_seed_periodic64_mixer_e8(d_base, dmf, dmfa, dmfb, df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }
        } else {
            /* New cycle m >= M0: Collinear Skew-Zero Cayley + Collinear MoS + Periodic-64 Mixer -> exact R == I on Day 0, live wakeup on Step 1! */
            if (scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                    rb * df1, in_ff1, rs, 7103ULL + m * 71ULL
                ) != 0 ||
                scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                    rb * cfg_work.d_world, in_fw1, rs, 7207ULL + m * 73ULL
                ) != 0) {
                seed_err = 1;
            }
            if (!seed_err && want_mix) {
                if (scar_seed_periodic64_mixer_e8(
                        d_base, DST_DESC(SCAR_LID_MIX_W_E8(m)),
                        rs ? DST_DESC(SCAR_LID_MIX_W_TA(m)) : NULL,
                        rs ? DST_DESC(SCAR_LID_MIX_W_TB(m)) : NULL,
                        cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0 ||
                    scar_seed_periodic64_mixer_e8(
                        d_base, DST_DESC(SCAR_LID_MIX_F_E8(m)),
                        rs ? DST_DESC(SCAR_LID_MIX_F_TA(m)) : NULL,
                        rs ? DST_DESC(SCAR_LID_MIX_F_TB(m)) : NULL,
                        df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                    seed_err = 1;
                }
            }
            if (!seed_err && E1 > 0u && rm > 0u) {
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                float init_gam_f = (cnt_gam_f > 0u && sum_abs_gam_f > 0.0)
                    ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (!scar_isfinite_f32(init_gam_f) || init_gam_f <= 0.0f) init_gam_f = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                float init_gam_w = (cnt_gam_w > 0u && sum_abs_gam_w > 0.0)
                    ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (!scar_isfinite_f32(init_gam_w) || init_gam_w <= 0.0f) init_gam_w = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset,
                        0u, E1, rm, cfg_work.d_world, cfg_work.d_world + db1, df1,
                        scar_mos_scaled_kappa_f32(cfg_work.d_world), init_gam_f, 9001ULL + m * 37ULL) != 0 ||
                    scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset,
                        0u, E1, rm, df1, df1 + db1, cfg_work.d_world,
                        scar_mos_scaled_kappa_f32(df1), init_gam_w, 9103ULL + m * 41ULL) != 0) {
                    seed_err = 1;
                }
            }
        }
        /* Interleaved CYCLE_MEM_QKV(m) isometric expansion (tag 1 = existing m < M0; tag 2 = new zero-shock Q==K, V==0) */
        if (!seed_err && dst_cyc_mem != NULL && m > 0u && dst_cyc_mem[m] != 0u) {
            ScarTensorDescV9* dmq  = DST_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m));
            ScarTensorDescV9* dmqa = rs ? DST_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL;
            ScarTensorDescV9* dmqb = rs ? DST_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL;
            if (dst_cyc_mem[m] == 1u) {
                ScarIsoSegMap r_mq[4] = {
                    {0u,             0u,             dk0},
                    {dk0,            dk1,            dk0},
                    {2u * dk0,       2u * dk1,       db0},
                    {2u * dk0 + db0, 2u * dk1 + db1, G0}
                };
                ScarIsoSegMap c_mq[2] = {
                    {0u,  0u,  df0},
                    {df0, df1, dw0}
                };
                scar_expand_e8_ternary_segmented(
                    s_base,
                    SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)),
                    rs ? SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL,
                    rs ? SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL,
                    d_base, dmq, dmqa, dmqb,
                    r_mq, 4, c_mq, 2
                );
                if (dk1 > dk0 &&
                    scar_seed_expanded_mh_inner_new_heads(
                        d_base + dmq->byte_offset,
                        (uint16_t*)(void*)(d_base + dmq->byte_offset + scar_op_e8_shells_offset(dmq->rows, dmq->cols)),
                        dk0, dk1, df1 + cfg_work.d_world, 7507ULL + m * 83ULL) != 0) {
                    seed_err = 1;
                }
            } else {
                uint32_t out_qkv1 = scar_model_qkv_rows(dk1, db1, G);
                if (scar_seed_collinear_qk_vacuum_v_mem_qkv(
                        d_base, dmq, dmqa, dmqb, out_qkv1, df1 + cfg_work.d_world,
                        dk1, db1, rs, 7603ULL + m * 89ULL) != 0) {
                    seed_err = 1;
                }
            }
        }
    }
    free(r_flow);
    free(dst_cyc_mem);
    if (seed_err) {
        free(d_base);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }

    #undef DST_DESC
    #undef SRC_DESC

    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            d_base + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(d_base + desc_off, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 dhdr;
    memset(&dhdr, 0, sizeof(dhdr));
    memcpy(dhdr.magic, SCAR_SFIELD_MAGIC_V10, 8u);
    dhdr.version = SCAR_SFIELD_VERSION_V10;
    dhdr.flags = (shdr.flags & ~((uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_3D
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_UVV
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS
                               | (uint32_t)SCAR_SFIELD_FLAG_MOS_DUAL_CONE))
               | (uint32_t)SCAR_SFIELD_FLAG_CRYSTAL_ONLY
               | (out_is_lean ? (uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
               | ((E1 > 0u && rm > 0u) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS : 0u)
               | ((E1 > 0u && rm > 0u && (shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? (uint32_t)SCAR_SFIELD_FLAG_MOS_DUAL_CONE : 0u)
               | ((want_p3d && want_p3v) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_3D : 0u);
    dhdr.d_form = (uint16_t)df1;
    dhdr.d_world = (uint16_t)cfg_work.d_world;
    dhdr.d_bus = (uint16_t)db1;
    dhdr.d_key = (uint16_t)dk1;
    dhdr.num_cycles = (uint16_t)M1;
    dhdr.num_subspaces = (uint16_t)G;
    dhdr.vocab_size = (uint16_t)V;
    dhdr.scar_rank = (uint16_t)rs;
    dhdr.num_descriptors = (uint32_t)bld.count;
    dhdr.num_mos_experts = (E1 > 0u && rm > 0u) ? E1 : 0u;
    dhdr.desc_offset = desc_off;
    dhdr.payload_offset = pay_off;
    scar_seal_header64_crc32(d_base, total_bytes, &dhdr, &dhdr.payload_crc32, &dhdr.hdr_crc32);

    free(bld.descs);
    scar_mmap_close(&mv);

    int rc = scar_write_buffer_atomic(out_path, d_base, total_bytes);
    free(d_base);
    return rc;
}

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
    uint32_t target_num_mem_stages
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        target_mos_experts, target_mos_topk, promote_to_titan, enable_3d_override, target_num_mem_stages
    );
}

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
    int enable_3d_override
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        target_mos_experts, target_mos_topk, promote_to_titan, enable_3d_override, 0u
    );
}

int scar_expand_model_v9_isometric(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 0, -1, 0u
    );
}

int scar_promote_lean_to_titan_v9(
    const char* in_lean_path,
    const char* out_titan_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_lean_path, out_titan_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 1, -1, 0u
    );
}

void scar_auto_grow_default_config(ScarAutoGrowConfig* cfg, uint32_t d_model_init, uint32_t total_steps) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));

    uint32_t d0 = (d_model_init >= 64u) ? scar_model_align64_dim(d_model_init) : 256u;
    uint32_t steps = (total_steps >= 2u) ? total_steps : 100u;
    uint32_t d1 = (d0 <= (SCAR_MAX_DIM_ALIGN64 / 2u)) ? (2u * d0) : SCAR_MAX_DIM_ALIGN64;

    cfg->d_model_init        = d0;
    cfg->lean_cycles         = 1u;
    cfg->lean_experts        = 4u;
    cfg->lean_topk           = 1u;
    cfg->base_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->scar_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->mos_rank            = 4u;
    cfg->enable_proper_time  = 0u;
    cfg->enable_point_3d     = 0;
    cfg->keep_3d_off_in_titan = 0;
    cfg->enable_mos_dual_cone = 0u;
    cfg->enable_p1_mode       = 0u;

    cfg->target_d_world      = d1;
    cfg->target_cycles       = (d1 >= 512u) ? 4u : 3u;
    cfg->target_mos_experts  = 4u * cfg->lean_experts; /* e.g., 4 -> 16 sparse specialists */
    cfg->target_mos_topk     = 2u;
    cfg->titan_vernier_bits  = 8u;
    cfg->titan_fast_rank     = 16u;

    cfg->total_steps          = steps;
    cfg->batch_size           = 32u;   /* Tuned for NVIDIA CUDA 80GB VRAM */
    cfg->seq_len              = 2048u;
    cfg->lr_e8_phase1         = 0.040f;
    cfg->lr_pole_phase1       = 0.030f;
    cfg->lr_e8_phase2         = 0.020f;
    cfg->lr_pole_phase2       = 0.015f;
    cfg->cosine_lr            = 0u;
    cfg->lr_min_scale         = 0.10f;
    uint32_t three_q_steps = (uint32_t)(((uint64_t)steps * 3ULL) / 4ULL);
    uint32_t min_s1 = (steps >= 16u) ? (steps / 4u) : ((steps >= 4u) ? 2u : 1u);
    if (min_s1 >= steps) min_s1 = (steps > 1u) ? (steps - 1u) : 1u;
    uint32_t max_s1 = (three_q_steps > min_s1) ? three_q_steps : min_s1;
    if (max_s1 >= steps) max_s1 = (steps > 1u) ? (steps - 1u) : 1u;
    if (min_s1 > max_s1) min_s1 = max_s1;
    cfg->min_lean_steps       = min_s1;
    cfg->max_lean_steps       = max_s1;
    cfg->check_every          = scar_default_ckpt_every(steps);
    cfg->voronoi_stall_thresh = 0.0025f;
    cfg->min_live_grad_norm   = 1e-3f;
    cfg->plateau_rel_tol      = 0.010f;
    cfg->frontier_scouts      = 2u;
}

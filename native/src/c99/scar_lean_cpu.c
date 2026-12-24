/*
 * native/src/c99/scar_lean_cpu.c
 *
 * Sovereign 100% Python-Free C99 SIMD 8-Stage Analytical @no_grad Trainer & Engine (Scar Lean L1..L8):
 *   - L1: Deterministic Zero-Gaussian Harmonic / PPMI-1.5 T=0 Crystal Init (reuses scar_build_crystal_model_v9_to_alloc)
 *   - L2: Causal UTF-8 ByteShockFrontEnd + wave_lags + Cached Tsallis-1.5 Reflex Sensor (0 recomputation on backward!)
 *   - L3: BUS_QKV_E8 + 1-hop k_prev + Chunkwise WY on SCache O(1) w_fast + optional USCARv2 + Zero-Preserving Sat
 *         + optional ProperTime SO(2) planar phase, caching (q_all, k_all, v_all, bet_all, w_chunk_init)
 *   - L4: Surprise-gated S1/S2/G0 Symplectic Cayley-Woodbury (dt=0.35f, Schur 2x2 + Strang) with in-generator 2-bit MoS
 *   - L5: Tri-Space Spherical Cap Readout (out_form, out_world, out_bus) + Tsallis-1.5 Fenchel-Young + Clean 0x00 Margin
 *   - L6: 1-Step (-dt, reverse_strang=1) Symplectic Lie Midpoint Adjoint + Rational C^1 Zero-STE MoS/E8 Pullback
 *         + exact -ang ProperTime SO(2) inverse when enable_proper_time_phase != 0
 *   - L7: Exact Reverse Chunkwise WY Adjoint + BUS_QKV_E8 Pullback + Cached Reflex Update + wave_lags Pole Scatter
 *   - L8: Pure Crystal Geodesic Updater (0 disposable Vernier, 0 FP32 [O,I] shadow matrix!):
 *         - Unit poles via 2^E Riemannian tangent momentum + exact sphere exponential retraction
 *         - Gosset E8 codes_u8 via Block-64 INT8 residual error-feedback momentum + FWHT-64 + Noble-8 QMC + Conway-Sloane
 *         - 2-Bit Ternary (tern_a, tern_b, MoS U/A/B) via Rational C^1 Zero-STE + INT8 residual momentum + Noble-8 QMC
 *   - 0.000000 Export Drift: shares live 64B-aligned SCARFDv9 image directly with ScarCpuEngine (logit_cos == 1.0000000!)
 *
 * Strictly Zero-PyTorch, Zero-Python, Zero-NumPy, Zero-Autograd, Zero-Gaussian.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ============================================================================
 * 1. Pure Crystal L8 Parameter & Quantized INT8 Residual Momentum Structures
 * ============================================================================ */

typedef struct {
    float*   poles;             /* Direct pointer into tr->v9_img [rows, cols] */
    float*   vel;               /* Tangent Riemannian velocity on S^{cols-1} [rows, cols] */
    float*   grad;              /* Step gradient accumulator [rows, cols] */
    uint32_t rows;
    uint32_t cols;
} ScarLeanPoleState;

typedef struct {
    ScarTensorDescV9* desc_e8;  /* Mutable descriptor inside tr->v9_img (tau_base, gamma_scar) */
    uint8_t*  codes_u8;         /* Direct pointer into tr->v9_img [O, I/8] (codes <= 240u) */
    uint16_t* shells_u16;       /* Direct pointer into tr->v9_img [O, I/64] (8x2-bit shells) */
    uint8_t*  tern_a;           /* Direct pointer into tr->v9_img [r_s, I/4] or NULL */
    uint8_t*  tern_b;           /* Direct pointer into tr->v9_img [O, r_s/4] or NULL */
    uint32_t rows;              /* O */
    uint32_t cols;              /* I (multiple of 64) */
    uint32_t rank;              /* r_s (multiple of 4 or 0) */

    /* Pure Block-64 INT8 Sigma-Delta Residual Momentum (ZERO [O, I] FP32 Shadow!) */
    int8_t*  mom_q;             /* [O * I] INT8 residual momentum in rotated E8 LUT units */
    float*   mom_sc;            /* [O * (I / 64)] Block-64 scale */
    int8_t*  mom_ta_q;          /* [r_s * I] INT8 residual momentum for tern_a */
    float*   mom_ta_sc;         /* [r_s * (I / 64)] */
    int8_t*  mom_tb_q;          /* [O * r_s] INT8 residual momentum for tern_b */
    float*   mom_tb_sc;         /* [O] */
    float*   cov_blocks;        /* [(I / 64) * 4096] Block-64 input covariance EMA */
    float*   cum_cov_blocks;    /* [(I / 64) * 4096] V1 consolidated Kalman nullspace or NULL */
} ScarLeanE8State;

typedef struct {
    ScarLeanPoleState poles;    /* [E, d_cond] */
    float*   kg_f32;            /* Direct pointer into tr->v9_img [2, E] (row0=kappa, row1=gamma) */
    float*   grad_kg;           /* [2, E] */
    uint8_t* u_2bit;            /* Direct pointer into tr->v9_img [E * r_m, d_target / 4] */
    uint8_t* a_2bit;            /* Direct pointer into tr->v9_img [E * r_m, d_ab / 4] */
    uint8_t* b_2bit;            /* Direct pointer into tr->v9_img [E * r_m, d_target / 4] */
    int8_t*  mom_u_q;           /* [E * r_m * d_target] */
    float*   mom_u_sc;          /* [E * r_m] */
    int8_t*  mom_a_q;           /* [E * r_m * d_ab] */
    float*   mom_a_sc;          /* [E * r_m] */
    int8_t*  mom_b_q;           /* [E * r_m * d_target] */
    float*   mom_b_sc;          /* [E * r_m] */
    float*   grad_u;            /* [E * r_m * d_target] step accumulator (compact rank r_m!) */
    float*   grad_a;            /* [E * r_m * d_ab] */
    float*   grad_b;            /* [E * r_m * d_target] */
    uint32_t num_experts;
    uint32_t mos_rank;
    uint32_t d_cond;
    uint32_t d_ab;
    uint32_t d_target;
} ScarLeanMosState;

typedef struct {
    ScarLeanE8State  flow_f;
    ScarLeanMosState mos_f;
    ScarLeanE8State  flow_w;
    ScarLeanMosState mos_w;
} ScarLeanCycleState;

struct ScarLeanCpuTrainer {
    ScarEngineConfig    cfg;
    uint8_t*            v9_img;         /* 64B-aligned live SCARFDv9 image */
    size_t              v9_len;
    ScarCpuEngine*      eng;            /* Live engine bound directly to v9_img (0.000000 drift!) */
    uint64_t            step_count;

    ScarLeanPoleState   byte_form_poles;
    ScarLeanPoleState   byte_world_poles;
    ScarLeanPoleState   reflex_poles;
    ScarLeanPoleState   out_form_anchors;
    ScarLeanPoleState   out_world_anchors;
    ScarLeanPoleState   out_bus_anchors;

    float*              golden_u_lang;  /* Direct pointer into v9_img [8, d_world] (mandatory GoldenSlice!) */
    float*              head_scalars;   /* Direct pointer into v9_img [16] */
    float               grad_hscalars[SCAR_HS_COUNT];

    int                 has_point_3d;   /* Optional PointScarFlow 3D in Scar Lean */
    ScarLeanPoleState   point3d_poles;  /* [16, d_world] unit poles (when has_point_3d != 0) */
    const float*        point3d_dirs3;  /* [16, 3] crystal target vertices in v9_img */
    ScarLeanE8State     point3d_vel;    /* [64, d_world + 64] velocity field (when has_point_3d != 0) */

    ScarLeanE8State     bus_qkv;
    ScarLeanCycleState* cycles;         /* [num_cycles] */
    int                 collinear_mos_woken;
};

/* ============================================================================
 * 3. Internal Allocation & Lookup Helpers
 * ============================================================================ */

static ScarTensorDescV9* scar_lean_find_mut_desc(uint8_t* base, uint16_t lid) {
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    ScarTensorDescV9* descs = (ScarTensorDescV9*)(void*)(base + hdr.desc_offset);
    return scar_sfield_v9_find_mut_desc(descs, hdr.num_descriptors, lid);
}

static int scar_lean_bind_pole(
    uint8_t* base,
    uint16_t lid,
    uint32_t rows,
    uint32_t cols,
    ScarLeanPoleState* out_p
) {
    memset(out_p, 0, sizeof(*out_p));
    ScarTensorDescV9* d = scar_lean_find_mut_desc(base, lid);
    if (d == NULL) return -1;
    out_p->poles = (float*)(void*)(base + d->byte_offset);
    out_p->rows  = rows;
    out_p->cols  = cols;
    size_t n = (size_t)rows * (size_t)cols;
    out_p->vel  = (float*)calloc(n, sizeof(float));
    out_p->grad = (float*)calloc(n, sizeof(float));
    return (out_p->vel != NULL && out_p->grad != NULL) ? 0 : -1;
}

static void scar_lean_free_pole(ScarLeanPoleState* p) {
    if (p == NULL) return;
    free(p->vel);
    free(p->grad);
    memset(p, 0, sizeof(*p));
}

static int scar_lean_bind_e8(
    uint8_t* base,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    ScarLeanE8State* out_op
) {
    memset(out_op, 0, sizeof(*out_op));
    ScarTensorDescV9* de = scar_lean_find_mut_desc(base, lid_e8);
    if (de == NULL || (de->cols & 63u) != 0u ||
        !scar_isfinite_f32(de->tau_base) || !scar_isfinite_f32(de->gamma_scar)) return -1;

    out_op->desc_e8    = de;
    out_op->codes_u8   = base + de->byte_offset;
    out_op->shells_u16 = (uint16_t*)(void*)(base + de->byte_offset + scar_op_e8_shells_offset(de->rows, de->cols));
    out_op->rows       = de->rows;
    out_op->cols     = de->cols;
    out_op->rank     = de->rank;

    size_t oi = (size_t)de->rows * (size_t)de->cols;
    size_t n_sc = (size_t)de->rows * (size_t)(de->cols >> 6);
    size_t n_cov = (size_t)(de->cols >> 6) * 4096ULL;
    out_op->mom_q      = (int8_t*)calloc(oi, sizeof(int8_t));
    out_op->mom_sc     = (float*)calloc(n_sc, sizeof(float));
    out_op->cov_blocks = (float*)calloc(n_cov, sizeof(float));
    if (out_op->mom_q == NULL || out_op->mom_sc == NULL || out_op->cov_blocks == NULL) {
        return -1;
    }

    if (de->rank > 0u && lid_ta != 0u && lid_tb != 0u) {
        ScarTensorDescV9* da = scar_lean_find_mut_desc(base, lid_ta);
        ScarTensorDescV9* db = scar_lean_find_mut_desc(base, lid_tb);
        if (da != NULL && db != NULL) {
            out_op->tern_a    = base + da->byte_offset;
            out_op->tern_b    = base + db->byte_offset;
            out_op->mom_ta_q  = (int8_t*)calloc((size_t)de->rank * de->cols, sizeof(int8_t));
            out_op->mom_ta_sc = (float*)calloc((size_t)de->rank * (de->cols >> 6), sizeof(float));
            out_op->mom_tb_q  = (int8_t*)calloc((size_t)de->rows * de->rank, sizeof(int8_t));
            out_op->mom_tb_sc = (float*)calloc(de->rows, sizeof(float));
            if (!out_op->mom_ta_q || !out_op->mom_ta_sc || !out_op->mom_tb_q || !out_op->mom_tb_sc) {
                return -1;
            }
        } else {
            out_op->rank = 0u;
        }
    }
    return 0;
}

static void scar_lean_free_e8(ScarLeanE8State* op) {
    if (op == NULL) return;
    free(op->mom_q);
    free(op->mom_sc);
    free(op->mom_ta_q);
    free(op->mom_ta_sc);
    free(op->mom_tb_q);
    free(op->mom_tb_sc);
    free(op->cov_blocks);
    free(op->cum_cov_blocks);
    memset(op, 0, sizeof(*op));
}

static int scar_lean_bind_mos(
    uint8_t* base,
    uint16_t lid_p,
    uint16_t lid_kg,
    uint16_t lid_u,
    uint16_t lid_a,
    uint16_t lid_b,
    uint32_t E,
    uint32_t rm,
    uint32_t d_cond,
    uint32_t d_ab,
    uint32_t d_target,
    ScarLeanMosState* out_m
) {
    memset(out_m, 0, sizeof(*out_m));
    if (E == 0u || rm == 0u) return 0;

    ScarTensorDescV9* dkg = scar_lean_find_mut_desc(base, lid_kg);
    ScarTensorDescV9* du  = scar_lean_find_mut_desc(base, lid_u);
    ScarTensorDescV9* da  = scar_lean_find_mut_desc(base, lid_a);
    ScarTensorDescV9* db  = scar_lean_find_mut_desc(base, lid_b);
    if (!dkg || !du || !da || !db) return 0;

    if (scar_lean_bind_pole(base, lid_p, E, d_cond, &out_m->poles) != 0) {
        return -1;
    }
    out_m->kg_f32      = (float*)(void*)(base + dkg->byte_offset);
    out_m->grad_kg     = (float*)calloc(2ULL * E, sizeof(float));
    out_m->u_2bit      = base + du->byte_offset;
    out_m->a_2bit      = base + da->byte_offset;
    out_m->b_2bit      = base + db->byte_offset;
    out_m->num_experts = E;
    out_m->mos_rank    = rm;
    out_m->d_cond      = d_cond;
    out_m->d_ab        = d_ab;
    out_m->d_target    = d_target;

    size_t erm = (size_t)E * (size_t)rm;
    out_m->mom_u_q  = (int8_t*)calloc(erm * d_target, sizeof(int8_t));
    out_m->mom_u_sc = (float*)calloc(erm, sizeof(float));
    out_m->mom_a_q  = (int8_t*)calloc(erm * d_ab, sizeof(int8_t));
    out_m->mom_a_sc = (float*)calloc(erm, sizeof(float));
    out_m->mom_b_q  = (int8_t*)calloc(erm * d_target, sizeof(int8_t));
    out_m->mom_b_sc = (float*)calloc(erm, sizeof(float));
    out_m->grad_u   = (float*)calloc(erm * d_target, sizeof(float));
    out_m->grad_a   = (float*)calloc(erm * d_ab, sizeof(float));
    out_m->grad_b   = (float*)calloc(erm * d_target, sizeof(float));

    if (!out_m->grad_kg || !out_m->mom_u_q || !out_m->mom_u_sc ||
        !out_m->mom_a_q || !out_m->mom_a_sc || !out_m->mom_b_q || !out_m->mom_b_sc ||
        !out_m->grad_u || !out_m->grad_a || !out_m->grad_b) {
        return -1;
    }
    return 0;
}

static void scar_lean_free_mos(ScarLeanMosState* m) {
    if (m == NULL) return;
    scar_lean_free_pole(&m->poles);
    free(m->grad_kg);
    free(m->mom_u_q); free(m->mom_u_sc);
    free(m->mom_a_q); free(m->mom_a_sc);
    free(m->mom_b_q); free(m->mom_b_sc);
    free(m->grad_u);  free(m->grad_a);  free(m->grad_b);
    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * 4. Lifecycle: init_from_t0, free, bus_state_init, forward_sequence, export_v9
 * ============================================================================ */

int scar_lean_cpu_init_from_t0(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    const char* uscar_path,
    ScarLeanCpuTrainer** out_tr
) {
    if (out_tr == NULL) return -1;
    *out_tr = NULL;
    scar_ensure_global_luts();

    ScarLeanCpuTrainer* tr = (ScarLeanCpuTrainer*)calloc(1u, sizeof(ScarLeanCpuTrainer));
    if (tr == NULL) return -1;

    if (cfg_in != NULL) {
        tr->cfg = *cfg_in;
    } else {
        scar_lean_default_config(&tr->cfg, 64u);
    }
    if (tr->cfg.vocab_size > 65535u ||
        tr->cfg.enable_scache_mh != 0u || tr->cfg.num_mem_stages > 1u ||
        tr->cfg.d_form > SCAR_MAX_DIM_ALIGN64 || tr->cfg.d_world > SCAR_MAX_DIM_ALIGN64 ||
        tr->cfg.d_bus > SCAR_MAX_DIM_ALIGN64 || tr->cfg.d_key > SCAR_MAX_DIM_ALIGN64 ||
        tr->cfg.num_cycles > SCAR_MAX_MACRO_CYCLES || tr->cfg.num_subspaces > 65535u ||
        tr->cfg.scar_rank == 0u || tr->cfg.scar_rank > 65535u || tr->cfg.mos_rank > 65535u || tr->cfg.num_mos_experts > SCAR_MAX_MOS_EXPERTS ||
        scar_validate_and_clamp_exec_thresholds(
            &tr->cfg.f2_coalesce_theta, &tr->cfg.s1_g0_theta, &tr->cfg.s2_surprise_theta, &tr->cfg.vacuum_kappa) != 0 ||
        !scar_isfinite_f32(tr->cfg.rrr_rho_thresh)) {
        free(tr);
        return -1;
    }
    tr->cfg.rrr_rho_thresh = fmaxf(tr->cfg.rrr_rho_thresh, 0.0f);
    tr->cfg.d_form  = scar_model_align64_dim(tr->cfg.d_form);
    tr->cfg.d_world = scar_model_align64_dim(tr->cfg.d_world);
    tr->cfg.d_bus   = scar_model_align64_dim(tr->cfg.d_bus);
    tr->cfg.d_key   = scar_model_align64_dim(tr->cfg.d_key);
    if (tr->cfg.vocab_size == 0u) tr->cfg.vocab_size = 256u;
    if (tr->cfg.num_cycles == 0u) tr->cfg.num_cycles = 1u;
    if (tr->cfg.num_subspaces == 0u) tr->cfg.num_subspaces = 4u;
    if ((tr->cfg.d_bus % tr->cfg.num_subspaces) != 0u) {
        free(tr);
        return -1;
    }
    if (tr->cfg.base_rank == 0u) tr->cfg.base_rank = 4u;
    if (tr->cfg.num_mos_experts > 0u && tr->cfg.mos_rank > 0u) {
        if (tr->cfg.mos_top_k == 0u) tr->cfg.mos_top_k = 1u;
        if (tr->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) tr->cfg.mos_top_k = SCAR_MOS_MAX_TOPK;
        if (tr->cfg.mos_top_k > tr->cfg.num_mos_experts) tr->cfg.mos_top_k = tr->cfg.num_mos_experts;
    } else {
        tr->cfg.mos_rank = 0u;
        if (tr->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) tr->cfg.mos_top_k = SCAR_MOS_MAX_TOPK;
    }
    {
        uint32_t d_max_fw = (tr->cfg.d_form > tr->cfg.d_world) ? tr->cfg.d_form : tr->cfg.d_world;
        if ((uint64_t)tr->cfg.base_rank > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d_max_fw) ||
            (tr->cfg.num_mos_experts > 0u && tr->cfg.mos_rank > 0u &&
             (uint64_t)tr->cfg.num_mos_experts > (uint64_t)INT32_MAX / (uint64_t)tr->cfg.mos_rank)) {
            free(tr);
            return -1;
        }
    }
    if (tr->cfg.wy_chunk_size == 0u || tr->cfg.wy_chunk_size > 64u) tr->cfg.wy_chunk_size = 16u;
    if (tr->cfg.f2_max_patch_bytes == 0u) tr->cfg.f2_max_patch_bytes = 1u;
    tr->cfg.ring_len = 0u;
    tr->cfg.biorth_slots = 0u;
    tr->cfg.biorth_buckets = 1u;
    tr->cfg.lean_mode = 1u;
    tr->cfg.vernier_bits = 0u;
    tr->cfg.fast_scar_rank = 0u;

    if (scar_build_crystal_model_v9_to_alloc(&tr->cfg, seed_utf8, seed_len, &tr->v9_img, &tr->v9_len) != 0 ||
        tr->v9_img == NULL) {
        scar_lean_cpu_free(tr);
        return -1;
    }

    if (scar_cpu_engine_bind_v9_image(tr->v9_img, tr->v9_len, 1, &tr->cfg, uscar_path, &tr->eng) != 0 ||
        tr->eng == NULL) {
        scar_lean_cpu_free(tr);
        return -1;
    }

    uint32_t V  = tr->cfg.vocab_size;
    uint32_t df = tr->cfg.d_form;
    uint32_t dw = tr->cfg.d_world;
    uint32_t db = tr->cfg.d_bus;
    uint32_t M  = tr->cfg.num_cycles;

    if (scar_lean_bind_pole(tr->v9_img, SCAR_LID_BYTE_FORM_POLES,   V, df, &tr->byte_form_poles) != 0 ||
        scar_lean_bind_pole(tr->v9_img, SCAR_LID_BYTE_WORLD_POLES,  V, dw, &tr->byte_world_poles) != 0 ||
        scar_lean_bind_pole(tr->v9_img, SCAR_LID_REFLEX_POLES,      V, df, &tr->reflex_poles) != 0 ||
        scar_lean_bind_pole(tr->v9_img, SCAR_LID_OUT_FORM_ANCHORS,  V, df, &tr->out_form_anchors) != 0 ||
        scar_lean_bind_pole(tr->v9_img, SCAR_LID_OUT_WORLD_ANCHORS, V, dw, &tr->out_world_anchors) != 0 ||
        scar_lean_bind_pole(tr->v9_img, SCAR_LID_OUT_BUS_ANCHORS,   V, db, &tr->out_bus_anchors) != 0) {
        scar_lean_cpu_free(tr);
        return -1;
    }

    ScarTensorDescV9* d_gu = scar_lean_find_mut_desc(tr->v9_img, SCAR_LID_GOLDEN_U_LANG);
    ScarTensorDescV9* d_hs = scar_lean_find_mut_desc(tr->v9_img, SCAR_LID_HEAD_SCALARS);
    if (d_gu == NULL || d_hs == NULL) {
        scar_lean_cpu_free(tr);
        return -1;
    }
    tr->golden_u_lang = (float*)(void*)(tr->v9_img + d_gu->byte_offset);
    tr->head_scalars  = (float*)(void*)(tr->v9_img + d_hs->byte_offset);

    if (tr->cfg.enable_point_3d != 0u) {
        if (scar_lean_bind_pole(tr->v9_img, SCAR_LID_POINT3D_POLES, SCAR_P3D_NUM_ANCHORS, dw, &tr->point3d_poles) != 0 ||
            scar_lean_bind_e8(tr->v9_img, SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB, &tr->point3d_vel) != 0) {
            scar_lean_cpu_free(tr);
            return -1;
        }
        tr->point3d_dirs3 = tr->point3d_poles.poles + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
        tr->has_point_3d  = 1;
    }

    if (scar_lean_bind_e8(tr->v9_img, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B, &tr->bus_qkv) != 0) {
        scar_lean_cpu_free(tr);
        return -1;
    }

    tr->cycles = (ScarLeanCycleState*)calloc(M, sizeof(ScarLeanCycleState));
    if (tr->cycles == NULL) {
        scar_lean_cpu_free(tr);
        return -1;
    }

    for (uint32_t m = 0u; m < M; ++m) {
        ScarLeanCycleState* cs = &tr->cycles[m];
        if (scar_lean_bind_e8(tr->v9_img, (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m), &cs->flow_f) != 0 ||
            scar_lean_bind_e8(tr->v9_img, (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m), &cs->flow_w) != 0 ||
            scar_lean_bind_mos(tr->v9_img,
                (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                tr->cfg.num_mos_experts, tr->cfg.mos_rank, dw, dw + db, df, &cs->mos_f) != 0 ||
            scar_lean_bind_mos(tr->v9_img,
                (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                tr->cfg.num_mos_experts, tr->cfg.mos_rank, df, df + db, dw, &cs->mos_w) != 0) {
            scar_lean_cpu_free(tr);
            return -1;
        }
    }

    *out_tr = tr;
    return 0;
}

void scar_lean_cpu_free(ScarLeanCpuTrainer* tr) {
    if (tr == NULL) return;
    if (tr->cycles != NULL) {
        for (uint32_t m = 0u; m < tr->cfg.num_cycles; ++m) {
            scar_lean_free_e8(&tr->cycles[m].flow_f);
            scar_lean_free_mos(&tr->cycles[m].mos_f);
            scar_lean_free_e8(&tr->cycles[m].flow_w);
            scar_lean_free_mos(&tr->cycles[m].mos_w);
        }
        free(tr->cycles);
    }
    scar_lean_free_e8(&tr->point3d_vel);
    scar_lean_free_pole(&tr->point3d_poles);
    scar_lean_free_e8(&tr->bus_qkv);
    scar_lean_free_pole(&tr->byte_form_poles);
    scar_lean_free_pole(&tr->byte_world_poles);
    scar_lean_free_pole(&tr->reflex_poles);
    scar_lean_free_pole(&tr->out_form_anchors);
    scar_lean_free_pole(&tr->out_world_anchors);
    scar_lean_free_pole(&tr->out_bus_anchors);
    scar_cpu_engine_free(tr->eng);
    free(tr->v9_img);
    free(tr);
}

int scar_lean_cpu_bus_state_init(const ScarLeanCpuTrainer* tr, uint32_t batch_size, ScarBusStateO1* out_st) {
    if (tr == NULL || tr->eng == NULL) return -1;
    return scar_cpu_bus_state_init(tr->eng, batch_size, out_st);
}

static int scar_lean_consolidate_e8_v1(ScarLeanE8State* op, float alpha_merge) {
    if (op == NULL || op->cov_blocks == NULL || op->cols < 64u) return 0;
    size_t numel = (size_t)(op->cols >> 6) * 4096ULL;
    float a = scar_core_clamp_unit_f32(alpha_merge);
    if (op->cum_cov_blocks == NULL) {
        size_t bytes = 0u;
        if (scar_checked_mul_sz(numel, sizeof(float), &bytes) != 0) return -1;
        op->cum_cov_blocks = (float*)malloc(bytes);
        if (op->cum_cov_blocks == NULL) return -1;
        memcpy(op->cum_cov_blocks, op->cov_blocks, bytes);
    } else {
        for (size_t i = 0u; i < numel; ++i) {
            op->cum_cov_blocks[i] = (1.0f - a) * op->cum_cov_blocks[i] + a * op->cov_blocks[i];
        }
    }
    return 0;
}

/* 2-pass FP64 MGS2 orthonormalizer for GoldenSlice U_lang [8, dw] with guaranteed non-collinear basis fallback */
static void scar_lean_mgs2_orthonormalize_rows8_f64(double* u_gs, uint32_t dw) {
    if (u_gs == NULL || dw == 0u) return;
    for (uint32_t l = 0u; l < SCAR_GOLDEN_SLICE_ROWS; ++l) {
        double* ul = u_gs + (size_t)l * dw;
        double amax_u = 0.0;
        for (uint32_t d = 0u; d < dw; ++d) {
            if (!scar_isfinite_f64(ul[d])) ul[d] = 0.0;
            double a = fabs(ul[d]);
            if (a > amax_u) amax_u = a;
        }
        if (amax_u > 0.0) {
            int eu = 0;
            (void)frexp(amax_u, &eu);
            for (uint32_t d = 0u; d < dw; ++d) ul[d] = ldexp(ul[d], -eu);
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t k = 0u; k < l; ++k) {
                    const double* uk = u_gs + (size_t)k * dw;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < dw; ++d) dot += ul[d] * uk[d];
                    if (!scar_isfinite_f64(dot)) dot = 0.0;
                    for (uint32_t d = 0u; d < dw; ++d) ul[d] -= dot * uk[d];
                }
            }
        }
        double tot = 0.0;
        for (uint32_t d = 0u; d < dw; ++d) {
            if (!scar_isfinite_f64(ul[d])) ul[d] = 0.0;
            tot += ul[d] * ul[d];
        }
        if (!(tot > SCAR_MGS2_ORTHO_FLOOR_SQ_F64) || !scar_isfinite_f64(tot)) {
            /* Deterministic standard-basis loop guaranteed non-collinear for l < 8 <= dw */
            for (uint32_t cand = 0u; cand <= l; ++cand) {
                memset(ul, 0, (size_t)dw * sizeof(double));
                ul[(l + cand) % dw] = 1.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint32_t k = 0u; k < l; ++k) {
                        const double* uk = u_gs + (size_t)k * dw;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < dw; ++d) dot += ul[d] * uk[d];
                        for (uint32_t d = 0u; d < dw; ++d) ul[d] -= dot * uk[d];
                    }
                }
                tot = 0.0;
                for (uint32_t d = 0u; d < dw; ++d) tot += ul[d] * ul[d];
                if (tot > SCAR_MGS2_ORTHO_FLOOR_SQ_F64 && scar_isfinite_f64(tot)) {
                    break;
                }
            }
        }
        double inv_n = scar_unit_inv_norm_f64(tot);
        if (inv_n > 0.0) {
            for (uint32_t d = 0u; d < dw; ++d) ul[d] *= inv_n;
        }
    }
}

int scar_lean_cpu_consolidate_v1_domain(ScarLeanCpuTrainer* tr, float alpha_merge) {
    if (tr == NULL) return -1;
    if (scar_lean_consolidate_e8_v1(&tr->bus_qkv, alpha_merge) != 0) return -1;
    if (tr->has_point_3d) {
        if (scar_lean_consolidate_e8_v1(&tr->point3d_vel, alpha_merge) != 0) return -1;
    }
    for (uint32_t m = 0u; m < tr->cfg.num_cycles; ++m) {
        if (scar_lean_consolidate_e8_v1(&tr->cycles[m].flow_f, alpha_merge) != 0) return -1;
        if (scar_lean_consolidate_e8_v1(&tr->cycles[m].flow_w, alpha_merge) != 0) return -1;
    }
    /* Calibrate GoldenSlice U_lang [8, dw] via 2-pass FP64 MGS2 orthonormalization matching CUDA Titan */
    if (tr->golden_u_lang != NULL) {
        uint32_t V  = tr->cfg.vocab_size;
        uint32_t dw = tr->cfg.d_world;
        double* u_gs = (double*)malloc((size_t)SCAR_GOLDEN_SLICE_ROWS * (size_t)dw * sizeof(double));
        if (u_gs == NULL) return -1;
        double beta_cal = 0.05 * (double)scar_core_clamp_unit_f32(alpha_merge);
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            const float* ul_f = tr->golden_u_lang + (size_t)l * dw;
            double* ul_d = u_gs + (size_t)l * dw;
            for (uint32_t d = 0u; d < dw; ++d) {
                double diff_sum = 0.0;
                for (uint32_t v = 1u; v < V; ++v) {
                    double ph = cos((double)SCAR_GOLDEN_CALIB_PHASE_F32 * (double)((l + 1) * (int)v));
                    diff_sum += ph * ((double)scar_sanitize_f32(tr->byte_world_poles.poles[(size_t)v * dw + d]) -
                                      (double)scar_sanitize_f32(tr->out_world_anchors.poles[(size_t)v * dw + d]));
                }
                diff_sum /= (double)((V > 1u) ? (V - 1u) : 1u);
                ul_d[d] = (1.0 - beta_cal) * (double)scar_sanitize_f32(ul_f[d]) + beta_cal * diff_sum;
            }
        }
        scar_lean_mgs2_orthonormalize_rows8_f64(u_gs, dw);
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            float* dst = tr->golden_u_lang + (size_t)l * dw;
            const double* src = u_gs + (size_t)l * dw;
            for (uint32_t d = 0u; d < dw; ++d) {
                dst[d] = scar_sanitize_f32((float)src[d]);
            }
        }
        free(u_gs);
    }
    return 0;
}

int scar_lean_cpu_point_flow_3d_infer(
    const ScarLeanCpuTrainer* tr,
    const float* z_world,
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz
) {
    if (tr == NULL || tr->eng == NULL || !tr->has_point_3d) return -1;
    return scar_cpu_point_flow_3d_infer(tr->eng, z_world, num_points, num_steps, out_xyz);
}

int scar_lean_cpu_forward_sequence(
    const ScarLeanCpuTrainer* tr,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B, uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    if (tr == NULL || tr->eng == NULL) return -1;
    return scar_cpu_forward_sequence(tr->eng, state, byte_ids, B, T, out_logits, out_probs, out_actions, out_num_pulses);
}

int scar_lean_cpu_export_v9(const ScarLeanCpuTrainer* tr, const char* out_sfield_path) {
    if (tr == NULL || tr->v9_img == NULL || tr->v9_len < 128u || out_sfield_path == NULL) {
        return -1;
    }

    /* Refresh CRC32s in-place over tr->v9_img (zero quantization/re-encoding -> 0.000000 drift!) */
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, tr->v9_img, sizeof(hdr));
    ScarTensorDescV9* descs = (ScarTensorDescV9*)(void*)(tr->v9_img + hdr.desc_offset);
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        descs[i].tensor_crc32 = scar_crc32_compute(
            tr->v9_img + descs[i].byte_offset,
            (size_t)descs[i].byte_len,
            0u
        );
    }
    scar_seal_header64_crc32(tr->v9_img, tr->v9_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    return scar_write_buffer_atomic(out_sfield_path, tr->v9_img, tr->v9_len);
}

/* ============================================================================
 * 5. Analytical Stage Helpers (Roll64 Adjoint, Fenchel-Young Tsallis-1.5,
 *    1-Step Symplectic Lie Midpoint Adjoint, MoS Rational C^1 Pullback,
 *    Reverse Chunkwise WY, and Pure Crystal L8 Geodesic Updates)
 * ============================================================================ */

static inline void scar_lean_add_rolled64(float* dst, const float* src, uint32_t D, int shift, float scale) {
    scar_add_rolled64_f32(dst, src, D, shift, scale);
}

/* Exact transpose of scar_lean_add_rolled64: <g_dst, roll(src, sh)> == <roll(g_dst, -sh), src> */
static inline void scar_lean_add_rolled64_bwd(float* g_src, const float* g_dst, uint32_t D, int shift, float scale) {
    uint32_t sh = (uint32_t)shift & 63u;
    for (uint32_t base = 0u; base < D; base += 64u) {
        for (uint32_t u = 0u; u < 64u; ++u) {
            g_src[base + u] += scale * g_dst[scar_core_rolled64_dst_col(base + u, sh)];
        }
    }
}

/* Single-source symmetric INT8 momentum row quantizer using canonical SCAR_UVV_Q8_HI_FULL (127) */
static inline void scar_lean_quant_sym_i8_row(const float* src, uint32_t n, int8_t* out_q, float* out_sc) {
    float amax = 0.0f;
    for (uint32_t k = 0u; k < n; ++k) {
        float av = fabsf(scar_sanitize_f32(src[k]));
        if (av > amax) amax = av;
    }
    const float q_hi = (float)SCAR_UVV_Q8_HI_FULL;
    float new_sc = (amax > SCAR_UNIT_NORM_EPS_F32) ? (amax / q_hi) : 0.0f;
    *out_sc = new_sc;
    if (new_sc > 0.0f) {
        float inv_sc = 1.0f / new_sc;
        for (uint32_t k = 0u; k < n; ++k) {
            float v = scar_sanitize_f32(src[k]) * inv_sc;
            out_q[k] = (int8_t)lrintf(fmaxf(-q_hi, fminf(q_hi, v)));
        }
    } else if (n > 0u) {
        memset(out_q, 0, (size_t)n);
    }
}

/* Exact Tsallis-1.5 Fenchel-Young loss from precomputed (scores, probs, lam) */
static float scar_lean_tsallis15_fy_loss(
    const float* scores,
    const float* probs,
    float lam,
    uint32_t V,
    uint32_t tgt
) {
    float zmax = -FLT_MAX;
    for (uint32_t v = 0u; v < V; ++v) {
        float sv = scar_sanitize_f32(scores[v]);
        if (sv > zmax) zmax = sv;
    }
    double u3_tot = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        float pv = fmaxf(0.0f, probs[v]);
        u3_tot += (double)pv * sqrt((double)pv);
    }
    double tau_star = (double)scar_sanitize_f32(lam) - (double)zmax;
    double z_tgt    = (double)scar_sanitize_f32(scores[tgt % V]) - (double)zmax;
    return (float)scar_tsallis15_fy_from_tau_f64(tau_star, 1.0, u3_tot, z_tgt);
}

/* Sets a single 2-bit ternary slot in packed uint8 array and returns 1 if flipped */
static inline uint32_t scar_lean_set_ternary_elem(uint8_t* packed, size_t elem_idx, int8_t t_val) {
    size_t byte_i = elem_idx >> 2;
    uint32_t sh   = (uint32_t)((elem_idx & 3u) * 2u);
    uint8_t old_c = (packed[byte_i] >> sh) & 3u;
    uint8_t new_c = (t_val > 0) ? 1u : ((t_val < 0) ? 2u : 0u);
    if (old_c == new_c) return 0u;
    packed[byte_i] = (uint8_t)((packed[byte_i] & ~(uint8_t)(3u << sh)) | (uint8_t)(new_c << sh));
    return 1u;
}

/*
 * L4 Forward MoS factor builder matching scar_append_mos_in_generator_factors in scar_engine_cpu.c 1-to-1,
 * while recording active (best_e, best_g) for the exact L6 analytical pullback!
 */
static int scar_lean_mos_fwd_factors(
    const ScarLeanMosState* mos,
    uint32_t top_k,
    const float* h_cond_pole,
    const float* cond_ab,
    int dual_cone,
    float* u_append,
    float* v_append,
    int out_best_e[SCAR_MOS_MAX_TOPK],
    float out_best_g[SCAR_MOS_MAX_TOPK]
) {
    if (mos == NULL) {
        for (uint32_t i = 0u; i < SCAR_MOS_MAX_TOPK; ++i) {
            out_best_e[i] = -1;
            out_best_g[i] = 0.0f;
        }
        return 0;
    }
    return scar_mos_append_factors_f32(
        mos->poles.poles, mos->kg_f32, mos->u_2bit, mos->a_2bit, mos->b_2bit,
        mos->num_experts, mos->mos_rank, top_k,
        h_cond_pole, mos->d_cond, cond_ab, mos->d_ab, mos->d_target,
        dual_cone, u_append, v_append, out_best_e, out_best_g
    );
}

/*
 * L6 Exact 1-Step (-dt, reverse_strang=1) Conjugate Symplectic Lie Midpoint Adjoint:
 * Reuses scar_cayley_woodbury_schur_strang_step_f32 directly per reverse Strang substep (0 solver duplication!),
 * supporting 2nd-order Palindromic Strang (2K-1 substeps with FP64 += accumulation on repeated tiles)
 * and symmetric Lie-Trotter fallback when |dt| > SCAR_CAYLEY_STRANG_MAX_DT_F32!
 */
static void scar_lean_cayley_adjoint_1step(
    float* io_x,                /* [D]: y_cur in -> reconstructed x_prev out */
    float* io_gx,               /* [D]: grad_y in -> pulled-back grad_x out */
    const float* u_cols,        /* [r_tot, D] */
    const float* v_cols,        /* [r_tot, D] */
    int D,
    int r_tot,
    float dt,
    float* gu_out,              /* [r_tot, D] */
    float* gv_out,              /* [r_tot, D] */
    float* scratch_4d           /* [4 * D] */
) {
    if (r_tot > 0 && D > 0) {
        if (gu_out != NULL) memset(gu_out, 0, (size_t)r_tot * (size_t)D * sizeof(float));
        if (gv_out != NULL) memset(gv_out, 0, (size_t)r_tot * (size_t)D * sizeof(float));
    }
    if (r_tot <= 0 || dt == 0.0f || !scar_isfinite_f32(dt) || D <= 0) {
        return;
    }
    float* x_prev = scratch_4d;
    float* gx_prv = scratch_4d + D;
    float* mid_m  = scratch_4d + 2 * D;
    float* mid_lm = scratch_4d + 3 * D;

    const int r_tile_max   = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles    = (r_tot + r_tile_max - 1) / r_tile_max;
    const int num_substeps = scar_core_cayley_strang_num_substeps(num_tiles, dt);

    for (int step = 0; step < num_substeps; ++step) {
        int t_idx = 0;
        float dt_sub = 0.0f;
        scar_core_cayley_strang_substep(num_tiles, step, 1, dt, &t_idx, &dt_sub);
        int r0 = t_idx * r_tile_max;
        int r  = r_tot - r0;
        if (r > r_tile_max) r = r_tile_max;

        const float* u_tile = u_cols + (size_t)r0 * (size_t)D;
        const float* v_tile = v_cols + (size_t)r0 * (size_t)D;
        float* gu_tile      = gu_out + (size_t)r0 * (size_t)D;
        float* gv_tile      = gv_out + (size_t)r0 * (size_t)D;

        /* Exact algebraic inverse R(-dt_sub) on both state and costate (since R(dt)^T == R(-dt)!) */
        scar_cayley_woodbury_schur_strang_step_f32(io_x,  u_tile, v_tile, D, r, -dt_sub, 0, x_prev);
        scar_cayley_woodbury_schur_strang_step_f32(io_gx, u_tile, v_tile, D, r, -dt_sub, 0, gx_prv);

        for (int d = 0; d < D; ++d) {
            mid_m[d]  = 0.5f * (io_x[d] + x_prev[d]);
            mid_lm[d] = 0.5f * (io_gx[d] + gx_prv[d]);
        }

        for (int i = 0; i < r; ++i) {
            const float* ui = u_tile + (size_t)i * (size_t)D;
            const float* vi = v_tile + (size_t)i * (size_t)D;
            float* gui      = gu_tile + (size_t)i * (size_t)D;
            float* gvi      = gv_tile + (size_t)i * (size_t)D;

            float vm  = scar_simd_dot_f32(vi, mid_m,  D);
            float vlm = scar_simd_dot_f32(vi, mid_lm, D);
            float um  = scar_simd_dot_f32(ui, mid_m,  D);
            float ulm = scar_simd_dot_f32(ui, mid_lm, D);

            for (int d = 0; d < D; ++d) {
                double dgu = -(double)dt_sub * ((double)vm * (double)mid_lm[d] - (double)vlm * (double)mid_m[d]);
                double dgv =  (double)dt_sub * ((double)um * (double)mid_lm[d] - (double)ulm * (double)mid_m[d]);
                gui[d] = scar_clamp_f64_to_f32((double)gui[d] + dgu);
                gvi[d] = scar_clamp_f64_to_f32((double)gvi[d] + dgv);
            }
        }

        memcpy(io_x,  x_prev, (size_t)D * sizeof(float));
        memcpy(io_gx, gx_prv, (size_t)D * sizeof(float));
    }
}

/* L6 Analytical MoS Pullback (accumulates into mos->grad_{u,a,b}, mos->poles.grad, mos->grad_kg, g_h_cond, g_cond_ab) */
static void scar_lean_mos_bwd_factors(
    ScarLeanMosState* mos,
    const int best_e[SCAR_MOS_MAX_TOPK],
    const float best_g[SCAR_MOS_MAX_TOPK],
    const float* h_cond_pole,
    const float* cond_ab,
    int dual_cone,
    const float* gu_mos,
    const float* gv_mos,
    float* g_h_cond_pole,
    float* g_cond_ab,
    float* scratch_target4      /* [4 * d_target] */
) {
    if (mos == NULL || mos->num_experts == 0u || mos->mos_rank == 0u) return;

    uint32_t E  = mos->num_experts;
    uint32_t rm = mos->mos_rank;
    uint32_t dtgt = mos->d_target;
    uint32_t dab  = mos->d_ab;
    float inv_sqrt_ab = 1.0f / sqrtf((float)dab);
    uint32_t u_row_bytes = scar_ternary_row_bytes(dtgt);
    uint32_t a_row_bytes = scar_ternary_row_bytes(dab);
    float a_stack[1024];
    float* a_tmp = (dab <= 1024u) ? a_stack : (float*)malloc((size_t)dab * sizeof(float));

    float* u_raw  = scratch_target4;
    float* u_unit = scratch_target4 + dtgt;
    float* b_raw  = scratch_target4 + 2u * dtgt;
    float* b_unit = scratch_target4 + 3u * dtgt;

    int r_cur = 0;
    for (int slot = 0; slot < (int)SCAR_MOS_MAX_TOPK; ++slot) {
        int e = best_e[slot];
        float gate = best_g[slot];
        if (e < 0 || gate <= 0.0f) break;
        float rt_g = sqrtf(gate);
        float d_rt_g = 0.0f;

        for (uint32_t j = 0u; j < rm; ++j) {
            size_t row_idx = (size_t)e * rm + j;
            const uint8_t* a_pk = mos->a_2bit + row_idx * a_row_bytes;
            const uint8_t* u_pk = mos->u_2bit + row_idx * u_row_bytes;
            const uint8_t* b_pk = mos->b_2bit + row_idx * u_row_bytes;

            const float* gu_j = gu_mos + (size_t)r_cur * dtgt;
            const float* gv_j = gv_mos + (size_t)r_cur * dtgt;

            float s_j = 0.0f;
            if (a_tmp != NULL) {
                scar_unpack_ternary_row_f32(a_pk, dab, a_tmp);
                s_j = scar_simd_dot_f32(cond_ab, a_tmp, (int)dab) * inv_sqrt_ab;
            } else {
                for (uint32_t c = 0u; c < dab; ++c) {
                    s_j += cond_ab[c] * scar_unpack_ternary_elem(a_pk, c);
                }
                s_j *= inv_sqrt_ab;
            }

            scar_unpack_ternary_row_f32(u_pk, dtgt, u_raw);
            scar_unpack_ternary_row_f32(b_pk, dtgt, b_raw);
            scar_unit_row_2e_f32(u_raw, u_unit, (int)dtgt, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_2e_f32(b_raw, b_unit, (int)dtgt, SCAR_UNIT_NORM_EPS_F32);

            float dot_gu_u = scar_simd_dot_f32(gu_j, u_unit, (int)dtgt);
            float dot_gv_b = scar_simd_dot_f32(gv_j, b_unit, (int)dtgt);
            d_rt_g += dot_gu_u + s_j * dot_gv_b;

            float ds_j = rt_g * dot_gv_b * inv_sqrt_ab;
            float* ga_dst = mos->grad_a + row_idx * dab;
            if (a_tmp != NULL) {
                scar_simd_axpy_f32(ds_j, a_tmp, g_cond_ab, (int)dab);
                scar_simd_axpy_f32(ds_j, cond_ab, ga_dst, (int)dab);
            } else {
                for (uint32_t c = 0u; c < dab; ++c) {
                    float a_val = scar_unpack_ternary_elem(a_pk, c);
                    g_cond_ab[c] += ds_j * a_val;
                    ga_dst[c]    += ds_j * cond_ab[c];
                }
            }

            /* Pullback unit_row_2e on u_raw and b_raw (dx_out reuses u_raw/b_raw safely after loop 2!) */
            float* gu_dst = mos->grad_u + row_idx * dtgt;
            float* gb_dst = mos->grad_b + row_idx * dtgt;
            scar_unit_row_bwd_2e_f32(u_raw, u_unit, gu_j, u_raw, (int)dtgt, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_bwd_2e_f32(b_raw, b_unit, gv_j, b_raw, (int)dtgt, SCAR_UNIT_NORM_EPS_F32);
            scar_simd_axpy_f32(rt_g, u_raw, gu_dst, (int)dtgt);
            scar_simd_axpy_f32(rt_g * s_j, b_raw, gb_dst, (int)dtgt);
            ++r_cur;
        }

        float d_gate = d_rt_g / (2.0f * fmaxf(rt_g, 1e-6f));
        const float* pole_e = mos->poles.poles + (size_t)e * mos->d_cond;
        float* g_pole_e     = mos->poles.grad  + (size_t)e * mos->d_cond;
        float raw_kap = mos->kg_f32[e];
        float raw_gam = mos->kg_f32[E + (uint32_t)e];
        float cos_sim = scar_simd_dot_f32(h_cond_pole, pole_e, (int)mos->d_cond);

        if (dual_cone != 0 && (mos->d_cond & 63u) == 0u) {
            float h_mix_st[2048], p_mix_st[2048];
            float* h_mix = (mos->d_cond <= 2048u) ? h_mix_st : (float*)malloc((size_t)mos->d_cond * sizeof(float));
            float* p_mix = (mos->d_cond <= 2048u) ? p_mix_st : (float*)malloc((size_t)mos->d_cond * sizeof(float));
            if (h_mix != NULL && p_mix != NULL) {
                memcpy(h_mix, h_cond_pole, (size_t)mos->d_cond * sizeof(float));
                for (uint32_t b64 = 0u; b64 < mos->d_cond; b64 += 64u) {
                    scar_core_mos_rmix_block64_f32(h_mix + b64);
                }
                float c1 = scar_simd_dot_f32(h_mix, pole_e, (int)mos->d_cond);
                float dg_dc0 = 0.0f, dg_dc1 = 0.0f, dg_dkap = 0.0f, dg_dgam = 0.0f;
                float g_dc = scar_core_mos_dual_cone_gate_and_deriv(
                    cos_sim, c1, raw_kap, raw_gam, &dg_dc0, &dg_dc1, &dg_dkap, &dg_dgam
                );
                if (g_dc > 0.0f) {
                    mos->grad_kg[E + (uint32_t)e] += d_gate * dg_dgam;
                    mos->grad_kg[e]               += d_gate * dg_dkap;
                    float dc0 = d_gate * dg_dc0;
                    float dc1 = d_gate * dg_dc1;
                    if (dc0 != 0.0f) {
                        scar_simd_axpy_f32(dc0, h_cond_pole, g_pole_e, (int)mos->d_cond);
                        scar_simd_axpy_f32(dc0, pole_e, g_h_cond_pole, (int)mos->d_cond);
                    }
                    if (dc1 != 0.0f) {
                        /* R_mix^T = -R_mix (exact skew-orthogonality of H_64 J_64 H_64!) */
                        scar_simd_axpy_f32(dc1, h_mix, g_pole_e, (int)mos->d_cond);
                        memcpy(p_mix, pole_e, (size_t)mos->d_cond * sizeof(float));
                        for (uint32_t b64 = 0u; b64 < mos->d_cond; b64 += 64u) {
                            scar_core_mos_rmix_block64_f32(p_mix + b64);
                        }
                        scar_simd_axpy_f32(-dc1, p_mix, g_h_cond_pole, (int)mos->d_cond);
                    }
                }
            }
            if (h_mix != NULL && h_mix != h_mix_st) free(h_mix);
            if (p_mix != NULL && p_mix != p_mix_st) free(p_mix);
        } else {
            if (!(scar_core_mos_effective_gate(cos_sim, raw_kap, raw_gam) > 0.0f)) continue;
            float kap = fminf(SCAR_MOS_KAPPA_DORMANT_CEIL, fmaxf(SCAR_MOS_KAPPA_CLAMP_LO, raw_kap));
            float gam = fminf(SCAR_MOS_GAMMA_READ_MAX, fmaxf(0.0f, raw_gam));
            float cap_val = scar_c1_cap_resonance(cos_sim, kap);
            float cap_der = scar_c1_cap_resonance_deriv(cos_sim, kap);
            float denom_k = fmaxf(1.0f - kap, SCAR_CAP_RES_DENOM_MIN_F32);
            float u_cap   = scar_core_clamp_unit_f32((cos_sim - kap) / denom_k);

            mos->grad_kg[E + (uint32_t)e] += d_gate * cap_val;
            mos->grad_kg[e]               += -d_gate * gam * cap_der * (1.0f - u_cap);

            float d_cos = d_gate * gam * cap_der;
            if (d_cos != 0.0f) {
                scar_simd_axpy_f32(d_cos, h_cond_pole, g_pole_e, (int)mos->d_cond);
                scar_simd_axpy_f32(d_cos, pole_e, g_h_cond_pole, (int)mos->d_cond);
            }
        }
    }
    if (a_tmp != NULL && a_tmp != a_stack) {
        free(a_tmp);
    }
}

/*
 * E8 + 2-Bit Ternary Input Pullback: dx [N, I] = dy [N, O] @ W_eff
 * Exact transpose of scar_simd_e8_ternary_gemm_f32:
 *   x_rot = H_64 (signs .* x)  ==>  dx = signs .* (H_64 dx_rot)!
 */
static void scar_lean_e8_ternary_input_bwd(
    const ScarLeanE8State* op,
    const float* signs_in,
    const float* dy,            /* [N, O] */
    int N,
    float* dx_out               /* [N, I] overwritten */
) {
    const int O   = (int)op->rows;
    const int I   = (int)op->cols;
    const int r_s = (int)op->rank;
    const int n_groups8 = I >> 3;
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();

    const float tau_base   = op->desc_e8->tau_base;
    const float gamma_scar = op->desc_e8->gamma_scar;
    const float scale_e8   = tau_base / sqrtf((float)I);
    const int has_scar     = (r_s > 0 && op->tern_a != NULL && op->tern_b != NULL && fabsf(gamma_scar) > 0.0f);
    const float scale_tern = has_scar ? (gamma_scar / sqrtf((float)((size_t)I * (size_t)r_s))) : 0.0f;

    float g_z_stack[256];
    float* g_z = (r_s <= 256) ? g_z_stack : (float*)malloc((size_t)r_s * sizeof(float));

    for (int n = 0; n < N; ++n) {
        const float* dy_n = dy + (size_t)n * (size_t)O;
        float* dx_n       = dx_out + (size_t)n * (size_t)I;
        memset(dx_n, 0, (size_t)I * sizeof(float));
        if (has_scar && g_z != NULL) {
            memset(g_z, 0, (size_t)r_s * sizeof(float));
        }

        for (int o = 0; o < O; ++o) {
            float gyo = scar_sanitize_f32(dy_n[o]);
            if (gyo == 0.0f) continue;

            float w_e8 = gyo * scale_e8;
            const uint8_t* c_row = op->codes_u8 + (size_t)o * (size_t)n_groups8;
            const uint16_t* sh_row = op->shells_u16 + (size_t)o * (size_t)(I >> 6);
            for (int g = 0; g < n_groups8; ++g) {
                uint8_t c = c_row[g];
                if (c != 0u) {
                    float mu = scar_core_e8_ms_shell_mul_f32(
                        scar_core_e8_ms_unpack_octad((uint32_t)sh_row[g >> 3], (uint32_t)(g & 7)));
                    float w_eff = w_e8 * mu;
                    const float* lu = lut_e8[c];
                    float* dst8 = dx_n + (g << 3);
                    for (int d = 0; d < 8; ++d) {
                        dst8[d] += w_eff * lu[d];
                    }
                }
            }

            if (has_scar && g_z != NULL) {
                const uint8_t* b_row = op->tern_b + (size_t)o * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
                float w_tn = gyo * scale_tern;
                for (int r = 0; r < r_s; ++r) {
                    g_z[r] += w_tn * scar_unpack_ternary_elem(b_row, (size_t)r);
                }
            }
        }

        if (has_scar && g_z != NULL) {
            int n_a_bytes = (int)scar_ternary_row_bytes((uint32_t)I);
            for (int r = 0; r < r_s; ++r) {
                float gzr = g_z[r];
                if (gzr == 0.0f) continue;
                const uint8_t* a_row = op->tern_a + (size_t)r * (size_t)n_a_bytes;
                for (int c = 0; c < I; ++c) {
                    dx_n[c] += gzr * scar_unpack_ternary_elem(a_row, (size_t)c);
                }
            }
        }

        /* Map dx_rot -> dx_unrot: H_64 FIRST (signs64=NULL), THEN multiply by signs_in! */
        scar_simd_fwht64_batch_f32(dx_n, (size_t)(I >> 6), NULL);
        for (int c = 0; c < I; ++c) {
            dx_n[c] *= signs_in[c];
        }
    }

    if (g_z != NULL && g_z != g_z_stack) {
        free(g_z);
    }
}

/*
 * L8 Pure Crystal Operator Update (ZERO [O,I] FP32 Shadow, ZERO Vernier!):
 * Streams row-by-row over o = 0..O-1 with a single [I]-float row scratch buffer,
 * rotates row gradient via scar_simd_fwht64_batch_f32, projects onto E8 tangent space,
 * updates Block-64 INT8 residual momentum + Noble-8 QMC + Conway-Sloane E8 encoder,
 * and updates 2-bit ternary (tern_a, tern_b) via Rational C^1 Zero-STE + QMC!
 */
/* Single-source intra-TU Block-64 V1 Kalman nullspace projection (2x in scar_lean_cpu.c) */
static void scar_lean_project_v1_nullspace_block64(const float* v1_null, float* g_vec, int n_blk64) {
    float g_tmp64[64];
    for (int b64 = 0; b64 < n_blk64; ++b64) {
        const float* pm = v1_null + (size_t)b64 * 4096ULL;
        float* gb = g_vec + (b64 << 6);
        for (int r = 0; r < 64; ++r) {
            g_tmp64[r] = scar_simd_dot_f32(pm + r * 64, gb, 64);
        }
        memcpy(gb, g_tmp64, 64u * sizeof(float));
    }
}

/* Single-source intra-TU Rational C^1 + Noble-8 QMC 2-bit ternary element update (3x in scar_lean_cpu.c) */
static float scar_lean_update_c1_ternary_elem_i8(
    uint8_t* pk_row,
    size_t elem_idx,
    int8_t mom_q,
    float old_sc,
    float step_grad,
    uint64_t seed,
    int row_id,
    int col_id,
    uint32_t* io_tern_flips
) {
    int8_t t_old = (int8_t)lrintf(scar_unpack_ternary_elem(pk_row, elem_idx));
    float m_prev = scar_sanitize_f32((float)mom_q * scar_sanitize_f32(old_sc));
    float z_eff  = (t_old != 0) ? ((float)t_old + 0.5f * m_prev) : (0.45f + fabsf(m_prev));
    float psi_p  = scar_rational_c1_ternary_psi_prime_hardened(z_eff, 0.65f, SCAR_C1_PSI_PRIME_FLOOR);
    float mv     = fmaxf(-2.0f, fminf(2.0f, 0.88f * m_prev - step_grad * psi_p));
    float qmc    = 0.22f * scar_noble8_kronecker_dither(seed, row_id, col_id);
    int8_t t_new = scar_quantize_ternary_elem((float)t_old + mv + qmc, 0.55f);
    if (t_new != t_old && mv * (float)(t_new - t_old) > 0.20f) {
        *io_tern_flips += scar_lean_set_ternary_elem(pk_row, elem_idx, t_new);
        mv -= (float)(t_new - t_old);
    }
    return mv;
}

static void scar_lean_l8_update_e8_op(
    ScarLeanE8State* op,
    const float* signs_in,
    const float* x_in,          /* [N, I] */
    const float* dy_in,         /* [N, O] */
    int N,
    float lr_e8,
    uint64_t step_seed,
    uint32_t* io_e8_flips,
    uint32_t* io_tern_flips,
    double* io_grad_sq_sum
) {
    if (op == NULL || N <= 0 || lr_e8 <= 0.0f) return;

    const int O   = (int)op->rows;
    const int I   = (int)op->cols;
    const int r_s = (int)op->rank;
    const int n_groups8 = I >> 3;
    const int n_blk64   = I >> 6;
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();

    const float tau_base   = op->desc_e8->tau_base;
    const float gamma_scar = op->desc_e8->gamma_scar;
    const float inv_sqrt_i = 1.0f / sqrtf((float)I);
    const int has_scar     = (r_s > 0 && op->tern_a != NULL && op->tern_b != NULL);
    const float scale_tern = has_scar ? (gamma_scar / sqrtf((float)((size_t)I * (size_t)r_s))) : 0.0f;

    /* Pre-rotate x_in -> x_rot [N, I] once for ternary (z_tern, gA) and allocate 1-row scratch [I] */
    float* x_rot  = (float*)malloc((size_t)N * (size_t)I * sizeof(float));
    float* g_row  = (float*)malloc((size_t)I * sizeof(float));
    float* w_lut  = (float*)malloc((size_t)I * sizeof(float));
    float* g_dir  = (float*)malloc((size_t)I * sizeof(float));
    float* z_tern = has_scar ? (float*)calloc((size_t)N * (size_t)r_s, sizeof(float)) : NULL;
    float* g_ta   = has_scar ? (float*)calloc((size_t)r_s * (size_t)I, sizeof(float)) : NULL;
    float gb_stack[256], mb_stack[256];
    float* gb_row = has_scar ? ((r_s <= 256) ? gb_stack : (float*)malloc((size_t)r_s * sizeof(float))) : NULL;
    float* mb_row = has_scar ? ((r_s <= 256) ? mb_stack : (float*)malloc((size_t)r_s * sizeof(float))) : NULL;

    if (!x_rot || !g_row || !w_lut || !g_dir || (has_scar && (!z_tern || !g_ta || !gb_row || !mb_row))) {
        free(x_rot); free(g_row); free(w_lut); free(g_dir); free(z_tern); free(g_ta);
        if (gb_row && gb_row != gb_stack) free(gb_row);
        if (mb_row && mb_row != mb_stack) free(mb_row);
        return;
    }

    /* Update Block-64 input covariance EMA & prepare optional V1 Kalman nullspace projector */
    float* v1_null = NULL;
    if (op->cov_blocks != NULL && N > 0) {
        double inv_n = 1.0 / (double)N;
        for (int b64 = 0; b64 < n_blk64; ++b64) {
            float* cb = op->cov_blocks + (size_t)b64 * 4096ULL;
            for (int r = 0; r < 64; ++r) {
                for (int c = r; c < 64; ++c) {
                    double acc = 0.0;
                    for (int n = 0; n < N; ++n) {
                        const float* xn = x_in + (size_t)n * (size_t)I + (size_t)(b64 << 6);
                        acc += (double)scar_sanitize_f32(xn[r]) * (double)scar_sanitize_f32(xn[c]);
                    }
                    double upd_d = 0.95 * (double)scar_sanitize_f32(cb[r * 64 + c]) + 0.05 * (acc * inv_n);
                    float upd = scar_clamp_f64_to_f32(upd_d);
                    cb[r * 64 + c] = upd;
                    cb[c * 64 + r] = upd;
                }
            }
        }
    }
    if (op->cum_cov_blocks != NULL) {
        v1_null = (float*)malloc((size_t)n_blk64 * 4096ULL * sizeof(float));
        if (v1_null != NULL) {
            scar_block64_nullspace_projector_from_cov_f32(op->cum_cov_blocks, (uint32_t)n_blk64, v1_null);
        }
    }

    for (int n = 0; n < N; ++n) {
        float* xr = x_rot + (size_t)n * (size_t)I;
        for (int c = 0; c < I; ++c) {
            xr[c] = scar_sanitize_f32(x_in[(size_t)n * (size_t)I + (size_t)c]);
        }
        scar_simd_fwht64_batch_f32(xr, (size_t)n_blk64, signs_in);
        if (has_scar) {
            int n_a_bytes = (int)scar_ternary_row_bytes((uint32_t)I);
            for (int r = 0; r < r_s; ++r) {
                const uint8_t* a_pk = op->tern_a + (size_t)r * (size_t)n_a_bytes;
                float acc = 0.0f;
                for (int c = 0; c < I; ++c) {
                    acc += xr[c] * scar_unpack_ternary_elem(a_pk, (size_t)c);
                }
                z_tern[(size_t)n * (size_t)r_s + (size_t)r] = acc;
            }
        }
    }

    double g_tau_accum   = 0.0;
    double g_gamma_accum = 0.0;
    const float lr_e8_c      = fminf(fmaxf(scar_sanitize_f32(lr_e8), 0.0f), 2.0f);
    const float lr_lut_step  = fminf(1.25f, 8.0f * lr_e8_c);
    const float lr_tern_step = fminf(0.85f, 5.0f * lr_e8_c);
    const float qmc_amp      = fminf(SCAR_E8_MS_L8_DITHER_MAX_F32, 4.0f * lr_e8_c);

    for (int o = 0; o < O; ++o) {
        memset(g_row, 0, (size_t)I * sizeof(float));
        int any_nz = 0;
        for (int n = 0; n < N; ++n) {
            float dyo = scar_sanitize_f32(dy_in[(size_t)n * (size_t)O + (size_t)o]);
            if (dyo != 0.0f) {
                scar_simd_axpy_f32(dyo, x_in + (size_t)n * (size_t)I, g_row, I);
                any_nz = 1;
            }
        }
        if (!any_nz) continue;

        /* Apply Block-64 V1 Kalman nullspace protection in standard space when consolidated */
        if (v1_null != NULL) {
            scar_lean_project_v1_nullspace_block64(v1_null, g_row, n_blk64);
        }

        /* Rotate row Euclidean gradient into Gosset E8 space via scar_simd_fwht64_batch_f32 */
        scar_simd_fwht64_batch_f32(g_row, (size_t)n_blk64, signs_in);

        uint8_t* c_row = op->codes_u8 + (size_t)o * (size_t)n_groups8;
        uint16_t* sh_row = op->shells_u16 + (size_t)o * (size_t)n_blk64;
        double w_n2 = 0.0;
        double gw_dot = 0.0;
        for (int g = 0; g < n_groups8; ++g) {
            uint8_t code = c_row[g];
            float mu = (code != 0u)
                ? scar_core_e8_ms_shell_mul_f32(
                      scar_core_e8_ms_unpack_octad((uint32_t)sh_row[g >> 3], (uint32_t)(g & 7)))
                : 0.0f;
            const float* lu = lut_e8[code];
            for (int d = 0; d < 8; ++d) {
                int c = (g << 3) + d;
                float wl = mu * lu[d];
                w_lut[c] = wl;
                w_n2   += (double)wl * (double)wl;
                gw_dot += (double)g_row[c] * (double)wl;
            }
        }
        g_tau_accum += (double)inv_sqrt_i * gw_dot;

        /* Exact Riemannian tangent projection <g_tan, w_lut> == 0 */
        float proj = (w_n2 > 1e-12) ? (float)(gw_dot / w_n2) : 0.0f;
        const double scale_e8 = (double)inv_sqrt_i * (double)tau_base;
        for (int c = 0; c < I; ++c) {
            float gt = g_row[c] - proj * w_lut[c];
            g_row[c] = gt;
            double gt_w = (double)gt * scale_e8;
            *io_grad_sq_sum += gt_w * gt_w;
        }

        float g_norm = scar_unit_row_2e_f32(g_row, g_dir, I, SCAR_UNIT_NORM_EPS_F32);
        float gain   = (g_norm > 0.0f) ? (lr_lut_step * sqrtf((float)I) * (g_norm / (g_norm + 1e-4f))) : 0.0f;

        /* Block-64 INT8 residual momentum + Noble-8 QMC + Conway-Sloane E8 re-encode + Sigma-Delta feedback */
        for (int b64 = 0; lr_e8_c > 0.0f && b64 < n_blk64; ++b64) {
            int8_t* mq = op->mom_q + ((size_t)o * (size_t)I + (size_t)(b64 << 6));
            float old_sc = op->mom_sc[(size_t)o * (size_t)n_blk64 + (size_t)b64];
            float m_blk[64];

            for (int k = 0; k < 64; ++k) {
                int c = (b64 << 6) + k;
                float mv = 0.90f * ((float)mq[k] * old_sc) - gain * g_dir[c];
                m_blk[k] = fmaxf(-4.0f, fminf(4.0f, scar_sanitize_f32(mv)));
            }

            uint16_t cur_sh16 = sh_row[b64];
            uint8_t sh8_new[8];
            int sh_dirty = 0;
            for (int g8 = 0; g8 < 8; ++g8) {
                int g_global = (b64 << 3) + g8;
                uint8_t old_code = c_row[g_global];
                uint8_t old_sh2  = (uint8_t)scar_core_e8_ms_unpack_octad((uint32_t)cur_sh16, (uint32_t)g8);
                sh8_new[g8] = old_sh2;
                float mu_old = (old_code != 0u) ? scar_core_e8_ms_shell_mul_f32((uint32_t)old_sh2) : 0.0f;
                const float* lu_old = lut_e8[old_code];
                float cand8[8];
                for (int d = 0; d < 8; ++d) {
                    int k = (g8 << 3) + d;
                    float qmc = qmc_amp * scar_noble8_kronecker_dither(step_seed, o, (b64 << 6) + k);
                    cand8[d] = mu_old * lu_old[d] + m_blk[k] + qmc;
                }
                uint8_t new_sh2 = 0u;
                uint8_t new_code = scar_core_conway_sloane_encode_vec8_ms(cand8, &new_sh2);
                int jumped = (new_code != old_code) || (new_code != 0u && new_sh2 != old_sh2);
                if (jumped) {
                    float mu_new = (new_code != 0u) ? scar_core_e8_ms_shell_mul_f32((uint32_t)new_sh2) : 0.0f;
                    const float* lu_new = lut_e8[new_code];
                    float align = 0.0f, jn2 = 0.0f;
                    for (int d = 0; d < 8; ++d) {
                        float jmp = mu_new * lu_new[d] - mu_old * lu_old[d];
                        align += m_blk[(g8 << 3) + d] * jmp;
                        jn2   += jmp * jmp;
                    }
                    float align_k = (new_code == old_code) ? 0.50f : 0.22f;
                    if (align > align_k * jn2) {
                        c_row[g_global] = new_code;
                        sh8_new[g8] = (new_code != 0u) ? new_sh2 : 0u;
                        sh_dirty = 1;
                        *io_e8_flips += 1u;
                        for (int d = 0; d < 8; ++d) {
                            m_blk[(g8 << 3) + d] -= (mu_new * lu_new[d] - mu_old * lu_old[d]);
                        }
                    }
                }
            }
            if (sh_dirty) {
                sh_row[b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8_new);
            }

            scar_lean_quant_sym_i8_row(
                m_blk, 64u, mq, &op->mom_sc[(size_t)o * (size_t)n_blk64 + (size_t)b64]);
        }

        /* 2-Bit Ternary factor B row update + accumulate gradient into g_ta */
        if (has_scar) {
            uint8_t* b_pk = op->tern_b + (size_t)o * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
            int8_t* mb_q  = op->mom_tb_q + (size_t)o * (size_t)r_s;
            float old_bsc = op->mom_tb_sc[o];

            double gb_sq = 0.0;
            for (int r = 0; r < r_s; ++r) {
                float b_val = scar_unpack_ternary_elem(b_pk, (size_t)r);
                double g_br_d = 0.0;
                for (int n = 0; n < N; ++n) {
                    float dyo = scar_sanitize_f32(dy_in[(size_t)n * (size_t)O + (size_t)o]);
                    if (dyo == 0.0f) continue;
                    float z_nr = scar_sanitize_f32(z_tern[(size_t)n * (size_t)r_s + (size_t)r]);
                    g_br_d += (double)dyo * (double)scale_tern * (double)z_nr;
                    g_gamma_accum += (double)dyo * (double)b_val * (double)z_nr / sqrt((double)I * (double)r_s);
                    if (b_val != 0.0f) {
                        float coeff_ta = scar_sanitize_f32(dyo * scar_sanitize_f32(scale_tern * b_val));
                        scar_simd_axpy_f32(coeff_ta, x_rot + (size_t)n * (size_t)I, g_ta + (size_t)r * (size_t)I, I);
                    }
                }
                float g_br = scar_clamp_f64_to_f32(g_br_d);
                gb_row[r] = g_br;
                gb_sq += (double)g_br * (double)g_br;
            }
            if (lr_e8 > 0.0f) {
                double gb_rms = sqrt(gb_sq / (double)(r_s > 0 ? r_s : 1) + 1e-12);
                for (int r = 0; r < r_s; ++r) {
                    float g_nrm = (gb_sq > 1e-20) ? scar_sanitize_f32((float)((double)gb_row[r] / gb_rms)) : 0.0f;
                    mb_row[r] = scar_lean_update_c1_ternary_elem_i8(
                        b_pk, (size_t)r, mb_q[r], old_bsc, lr_tern_step * g_nrm,
                        step_seed ^ 0x55ULL, o, r, io_tern_flips);
                }
                scar_lean_quant_sym_i8_row(mb_row, (uint32_t)r_s, mb_q, &op->mom_tb_sc[o]);
            }
        }
    }

    /* 2-Bit Ternary factor A rows update */
    if (has_scar && lr_e8 > 0.0f) {
        int n_a_bytes = (int)scar_ternary_row_bytes((uint32_t)I);
        for (int r = 0; r < r_s; ++r) {
            uint8_t* a_pk = op->tern_a + (size_t)r * (size_t)n_a_bytes;
            float* ga_r = g_ta + (size_t)r * (size_t)I;
            if (v1_null != NULL) {
                scar_simd_fwht64_batch_f32(ga_r, (size_t)n_blk64, NULL);
                for (int c = 0; c < I; ++c) {
                    ga_r[c] *= signs_in[c];
                }
                scar_lean_project_v1_nullspace_block64(v1_null, ga_r, n_blk64);
                scar_simd_fwht64_batch_f32(ga_r, (size_t)n_blk64, signs_in);
            }
            float ga_norm = scar_unit_row_2e_f32(ga_r, g_dir, I, SCAR_UNIT_NORM_EPS_F32);
            float gain_a  = (ga_norm > 0.0f) ? (lr_tern_step * sqrtf((float)I) * (ga_norm / (ga_norm + 1e-4f))) : 0.0f;

            for (int b64 = 0; b64 < n_blk64; ++b64) {
                int8_t* ma_q = op->mom_ta_q + ((size_t)r * (size_t)I + (size_t)(b64 << 6));
                float old_sc = op->mom_ta_sc[(size_t)r * (size_t)n_blk64 + (size_t)b64];
                float ma_blk[64];
                for (int k = 0; k < 64; ++k) {
                    int c = (b64 << 6) + k;
                    ma_blk[k] = scar_lean_update_c1_ternary_elem_i8(
                        a_pk, (size_t)c, ma_q[k], old_sc, gain_a * g_dir[c],
                        step_seed ^ 0xAAULL, r, c, io_tern_flips);
                }
                scar_lean_quant_sym_i8_row(
                    ma_blk, 64u, ma_q, &op->mom_ta_sc[(size_t)r * (size_t)n_blk64 + (size_t)b64]);
            }
        }
    }

    /* Update scalar gains tau_base and gamma_scar inside v9_img descriptor */
    if (lr_e8_c > 0.0f) {
        float g_tau_clamped = fmaxf(-2.0f, fminf(2.0f, scar_sanitize_f32((float)g_tau_accum)));
        op->desc_e8->tau_base = fmaxf(0.10f, fminf(2.50f, tau_base - 0.10f * lr_e8_c * g_tau_clamped));
        if (has_scar) {
            float g_gam_clamped = fmaxf(-2.0f, fminf(2.0f, scar_sanitize_f32((float)g_gamma_accum)));
            op->desc_e8->gamma_scar = fmaxf(0.01f, fminf(1.50f, gamma_scar - 0.10f * lr_e8_c * g_gam_clamped));
        }
    }

    free(v1_null);
    if (gb_row && gb_row != gb_stack) free(gb_row);
    if (mb_row && mb_row != mb_stack) free(mb_row);
    free(x_rot); free(g_row); free(w_lut); free(g_dir); free(z_tern); free(g_ta);
}

/* L8 Riemannian Tangent Momentum + Sphere Exponential Map Retraction on Unit Poles */
static void scar_lean_l8_update_pole_state(
    ScarLeanPoleState* p,
    float lr_pole,
    float* scratch_2d,          /* [2 * max_cols] */
    double* io_grad_sq_sum,
    float* io_max_norm_err
) {
    if (p == NULL || p->poles == NULL || p->rows == 0u || p->cols == 0u) return;

    const int D = (int)p->cols;
    float* g_dir = scratch_2d;
    float* v_dir = scratch_2d + D;

    for (uint32_t r = 0u; r < p->rows; ++r) {
        float* u   = p->poles + (size_t)r * (size_t)D;
        float* vel = p->vel   + (size_t)r * (size_t)D;
        float* g   = p->grad  + (size_t)r * (size_t)D;

        /* Project Euclidean gradient onto T_u S^{D-1}: <g_tan, u> == 0 (FP64 & NaN-safe) */
        double dot_gu = 0.0;
        for (int d = 0; d < D; ++d) {
            float gd = scar_sanitize_f32(g[d]);
            g[d] = gd;
            dot_gu += (double)gd * (double)scar_sanitize_f32(u[d]);
        }
        double g2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double gt_d = (double)g[d] - dot_gu * (double)scar_sanitize_f32(u[d]);
            float gt = scar_clamp_f64_to_f32(gt_d);
            g[d] = gt;
            g2 += (double)gt * (double)gt;
        }
        *io_grad_sq_sum += g2;

        if (lr_pole > 0.0f) {
            float lr_p = fminf(scar_sanitize_f32(lr_pole), 2.0f);
            float g_norm = scar_unit_row_2e_f32(g, g_dir, D, SCAR_UNIT_NORM_EPS_F32);
            float step_s = (g_norm > 0.0f) ? (lr_p * (g_norm / (g_norm + 5e-4f))) : 0.0f;

            double dot_vu = 0.0;
            for (int d = 0; d < D; ++d) {
                float vd = scar_sanitize_f32(vel[d]);
                vel[d] = vd;
                dot_vu += (double)vd * (double)scar_sanitize_f32(u[d]);
            }
            for (int d = 0; d < D; ++d) {
                double v_d = 0.85 * ((double)vel[d] - dot_vu * (double)scar_sanitize_f32(u[d])) - (double)step_s * (double)g_dir[d];
                vel[d] = scar_clamp_f64_to_f32(v_d);
            }

            float v_norm = scar_unit_row_2e_f32(vel, v_dir, D, SCAR_UNIT_NORM_EPS_F32);
            if (v_norm > 1e-10f) {
                float theta = fminf(v_norm, 0.45f);
                float cs = cosf(theta);
                float sn = sinf(theta);
                for (int d = 0; d < D; ++d) {
                    float u_old = u[d];
                    u[d]   = cs * u_old + sn * v_dir[d];
                    vel[d] = (theta * cs) * v_dir[d] - (theta * sn) * u_old;
                }
                scar_unit_row_2e_f32(u, u, D, SCAR_UNIT_NORM_EPS_F32);
            }
        }

        float nrm = sqrtf(scar_simd_dot_f32(u, u, D));
        float err = fabsf(nrm - 1.0f);
        if (err > *io_max_norm_err) *io_max_norm_err = err;
        memset(g, 0, (size_t)D * sizeof(float));
    }
}

/* L8 2-Bit Rational C^1 + QMC Update for a MoS Ternary Bank (u_2bit, a_2bit, b_2bit, poles, kg) */
static void scar_lean_l8_update_mos_row_2bit(
    uint8_t* pk_row,
    int8_t*  mq_row,
    float*   io_msc,
    float*   g_row,
    uint32_t cols,
    float    lr_tern,
    uint64_t seed,
    int      row_id,
    float*   g_dir_scratch,
    uint32_t* io_tern_flips,
    double*  io_grad_sq_sum
) {
    double g2 = 0.0;
    for (uint32_t c = 0u; c < cols; ++c) {
        float gv = scar_sanitize_f32(g_row[c]);
        g2 += (double)gv * (double)gv;
    }
    if (g2 <= 1e-28) {
        memset(g_row, 0, (size_t)cols * sizeof(float));
        return;
    }
    *io_grad_sq_sum += g2;
    if (lr_tern <= 0.0f) {
        memset(g_row, 0, (size_t)cols * sizeof(float));
        return;
    }

    float g_norm = scar_unit_row_2e_f32(g_row, g_dir_scratch, (int)cols, SCAR_UNIT_NORM_EPS_F32);
    float gain   = lr_tern * sqrtf((float)cols) * (g_norm / (g_norm + 1e-4f));
    float old_sc = *io_msc;

    for (uint32_t c = 0u; c < cols; ++c) {
        g_row[c] = scar_lean_update_c1_ternary_elem_i8(
            pk_row, c, mq_row[c], old_sc, gain * g_dir_scratch[c],
            seed, row_id, (int)c, io_tern_flips);
    }
    scar_lean_quant_sym_i8_row(g_row, cols, mq_row, io_msc);
    memset(g_row, 0, (size_t)cols * sizeof(float));
}

static void scar_lean_l8_update_mos_state(
    ScarLeanMosState* mos,
    float lr_e8,
    float lr_pole,
    uint64_t step_seed,
    float* scratch_vec,
    uint32_t* io_tern_flips,
    double* io_grad_sq_sum,
    float* io_max_norm_err
) {
    if (mos == NULL || mos->num_experts == 0u || mos->mos_rank == 0u) return;

    scar_lean_l8_update_pole_state(&mos->poles, lr_pole, scratch_vec, io_grad_sq_sum, io_max_norm_err);

    uint32_t E    = mos->num_experts;
    uint32_t erm  = E * mos->mos_rank;
    uint32_t dtgt = mos->d_target;
    uint32_t dab  = mos->d_ab;
    float lr_tern = fminf(0.85f, 5.0f * lr_e8);

    if (lr_pole > 0.0f) {
        float lr_p = fminf(scar_sanitize_f32(lr_pole), 2.0f);
        for (uint32_t e = 0u; e < E; ++e) {
            float gk = fmaxf(-SCAR_MOS_KG_GRAD_CLAMP, fminf(SCAR_MOS_KG_GRAD_CLAMP, scar_sanitize_f32(mos->grad_kg[e])));
            float gg = fmaxf(-SCAR_MOS_KG_GRAD_CLAMP, fminf(SCAR_MOS_KG_GRAD_CLAMP, scar_sanitize_f32(mos->grad_kg[E + e])));
            mos->kg_f32[e] = fmaxf(SCAR_MOS_KG_KAPPA_UPD_LO,
                                   fminf(SCAR_MOS_KG_KAPPA_UPD_HI,
                                         scar_sanitize_f32(mos->kg_f32[e]) - SCAR_MOS_KG_KAPPA_LR_MULT * lr_p * gk));
            mos->kg_f32[E + e] = fmaxf(SCAR_MOS_KG_GAMMA_UPD_LO,
                                       fminf(SCAR_MOS_KG_GAMMA_UPD_HI,
                                             scar_sanitize_f32(mos->kg_f32[E + e]) - SCAR_MOS_KG_GAMMA_LR_MULT * lr_p * gg));
            mos->grad_kg[e]     = 0.0f;
            mos->grad_kg[E + e] = 0.0f;
        }
    } else {
        memset(mos->grad_kg, 0, (size_t)(2u * E) * sizeof(float));
    }

    uint32_t u_row_bytes = scar_ternary_row_bytes(dtgt);
    uint32_t a_row_bytes = scar_ternary_row_bytes(dab);
    for (uint32_t r = 0u; r < erm; ++r) {
        scar_lean_l8_update_mos_row_2bit(
            mos->u_2bit + (size_t)r * u_row_bytes,
            mos->mom_u_q + (size_t)r * dtgt,
            &mos->mom_u_sc[r],
            mos->grad_u + (size_t)r * dtgt,
            dtgt, lr_tern, step_seed ^ 0x111ULL, (int)r,
            scratch_vec, io_tern_flips, io_grad_sq_sum
        );
        scar_lean_l8_update_mos_row_2bit(
            mos->a_2bit + (size_t)r * a_row_bytes,
            mos->mom_a_q + (size_t)r * dab,
            &mos->mom_a_sc[r],
            mos->grad_a + (size_t)r * dab,
            dab, lr_tern, step_seed ^ 0x222ULL, (int)r,
            scratch_vec, io_tern_flips, io_grad_sq_sum
        );
        scar_lean_l8_update_mos_row_2bit(
            mos->b_2bit + (size_t)r * u_row_bytes,
            mos->mom_b_q + (size_t)r * dtgt,
            &mos->mom_b_sc[r],
            mos->grad_b + (size_t)r * dtgt,
            dtgt, lr_tern, step_seed ^ 0x333ULL, (int)r,
            scratch_vec, io_tern_flips, io_grad_sq_sum
        );
    }
}

/* Optional @no_grad 4-Step Chamfer-OT PointScarFlow 3D Step in Scar Lean (when enable_point_3d != 0) */
static void scar_lean_train_optional_point3d_step(
    ScarLeanCpuTrainer* tr,
    const float* signs_in,
    const float* hw_p,              /* [T_pulsos, dw] post-flow semantic world vectors */
    float* ghw_p,                   /* [T_pulsos, dw] world gradient accumulator */
    const uint32_t* pulse_offsets,  /* [B + 1] */
    uint32_t B,
    float lr_e8,
    float* out_loss_3d,
    uint32_t* io_e8_jumps,
    uint32_t* io_tern_flips,
    double* io_grad_sq_sum
) {
    *out_loss_3d = 0.0f;
    if (!tr || !tr->has_point_3d || B == 0u) return;

    const uint32_t dw = tr->cfg.d_world;
    const uint32_t in_vel = dw + 64u;
    const uint32_t B_f3d = (B <= 4u) ? B : 4u;
    const uint32_t pts_per_b = 16u;
    const uint32_t n_pts = B_f3d * pts_per_b;
    const uint32_t f3d_steps = 4u;
    const float dt = 1.0f / (float)f3d_steps;

    size_t ws_fl = (size_t)B_f3d * (3ULL * dw + 2ULL * (size_t)SCAR_P3D_NUM_ANCHORS + 9ULL) +
                   (size_t)n_pts * ((size_t)(f3d_steps + 1u) * 3ULL + 3ULL + 2ULL * in_vel + (size_t)f3d_steps * 128ULL) +
                   (size_t)dw + 64ULL;
    float* ws = (float*)calloc(ws_fl, sizeof(float));
    if (!ws) return;

    float* zw_raw    = ws;
    float* zw_u      = zw_raw    + (size_t)B_f3d * dw;
    float* w_cap     = zw_u      + (size_t)B_f3d * dw;
    float* g_wcap    = w_cap     + (size_t)B_f3d * (size_t)SCAR_P3D_NUM_ANCHORS;
    float* cent      = g_wcap    + (size_t)B_f3d * (size_t)SCAR_P3D_NUM_ANCHORS;
    float* g_cent    = cent      + (size_t)B_f3d * 3u;
    float* pts_hist  = g_cent    + (size_t)B_f3d * 3u;                               /* [f3d_steps+1, n_pts, 3] */
    float* g_pt      = pts_hist  + (size_t)(f3d_steps + 1u) * (size_t)n_pts * 3u;    /* [n_pts, 3] */
    float* vin       = g_pt      + (size_t)n_pts * 3u;                               /* [n_pts, in_vel] */
    float* vout_hist = vin       + (size_t)n_pts * in_vel;                           /* [f3d_steps, n_pts, 64] */
    float* gv_hist   = vout_hist + (size_t)f3d_steps * (size_t)n_pts * 64u;          /* [f3d_steps, n_pts, 64] */
    float* dx        = gv_hist   + (size_t)f3d_steps * (size_t)n_pts * 64u;          /* [n_pts, in_vel] */
    float* gzw_u     = dx        + (size_t)n_pts * in_vel;
    float* gzr       = gzw_u     + (size_t)B_f3d * dw;

    const float* p_world = tr->point3d_poles.poles;
    const float* p_dirs3 = tr->point3d_dirs3;

    for (uint32_t b = 0u; b < B_f3d; ++b) {
        uint32_t p0 = pulse_offsets[b], p1 = pulse_offsets[b + 1u];
        uint32_t np = (p1 > p0) ? (p1 - p0) : 1u;
        float inv_np = 1.0f / (float)np;
        float* zr = zw_raw + (size_t)b * dw;
        float* zu = zw_u   + (size_t)b * dw;
        for (uint32_t p = p0; p < p1; ++p) {
            scar_simd_axpy_f32(inv_np, hw_p + (size_t)p * dw, zr, (int)dw);
        }
        scar_unit_row_2e_f32(zr, zu, (int)dw, SCAR_UNIT_NORM_EPS_F32);

        float psc[SCAR_P3D_NUM_ANCHORS];
        float* wc = w_cap + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS;
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            psc[m] = SCAR_P3D_CAP_TEMP * scar_simd_dot_f32(zu, p_world + (size_t)m * dw, (int)dw);
        }
        scar_tsallis15_probs_f32(psc, wc, NULL, (int)SCAR_P3D_NUM_ANCHORS);

        float* cb = cent + (size_t)b * 3u;
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            cb[0] += wc[m] * p_dirs3[m * 3 + 0];
            cb[1] += wc[m] * p_dirs3[m * 3 + 1];
            cb[2] += wc[m] * p_dirs3[m * 3 + 2];
        }

        for (uint32_t i = 0u; i < pts_per_b; ++i) {
            scar_core_p3d_fibonacci_s2_point(i, pts_per_b, pts_hist + ((size_t)b * pts_per_b + i) * 3u);
        }
    }

    /* Forward 4-step Polar R_+ x S^2 + Smooth Tsallis-1.5 OT integration (recording pts_hist & vout_hist) */
    for (uint32_t st = 0u; st < f3d_steps; ++st) {
        float tau = (float)st * dt;
        const float* pts_cur = pts_hist + (size_t)st * (size_t)n_pts * 3u;
        float* pts_nxt       = pts_hist + (size_t)(st + 1u) * (size_t)n_pts * 3u;
        float* vout_st       = vout_hist + (size_t)st * (size_t)n_pts * 64u;
        for (uint32_t k = 0u; k < n_pts; ++k) {
            uint32_t b = k / pts_per_b;
            const float* pt = pts_cur + (size_t)k * 3u;
            float* in_row = vin + (size_t)k * in_vel;
            memcpy(in_row, zw_u + (size_t)b * dw, dw * sizeof(float));
            float* emb64 = in_row + dw;
            scar_core_p3d_harmonic_embed64(pt[0], pt[1], pt[2], tau, emb64);
            scar_unit_row_2e_f32(emb64, emb64, 64, SCAR_UNIT_NORM_EPS_F32);
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            vin, tr->point3d_vel.codes_u8, tr->point3d_vel.shells_u16, tr->point3d_vel.tern_a, tr->point3d_vel.tern_b,
            signs_in, tr->point3d_vel.desc_e8->tau_base, tr->point3d_vel.desc_e8->gamma_scar,
            vout_st, (int)n_pts, 64, (int)in_vel, (int)tr->point3d_vel.rank
        );
        memcpy(pts_nxt, pts_cur, (size_t)n_pts * 3u * sizeof(float));
        for (uint32_t k = 0u; k < n_pts; ++k) {
            uint32_t b = k / pts_per_b;
            float* pt = pts_nxt + (size_t)k * 3u;
            const float* vf = vout_st + (size_t)k * 64u;
            const float* wc = w_cap + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS;
            const float* cb = cent  + (size_t)b * 3u;
            scar_point3d_ot_e8_step_f32(pt, vf, p_dirs3, wc, cb, dt);
        }
    }

    /* Final Chamfer-OT loss & initial terminal adjoint g_pt = dL/d(pt^{(4)}) */
    double loss_sum = 0.0;
    float inv_npts = 1.0f / (float)n_pts;
    const float* pts_final = pts_hist + (size_t)f3d_steps * (size_t)n_pts * 3u;
    for (uint32_t k = 0u; k < n_pts; ++k) {
        uint32_t b = k / pts_per_b;
        const float* pt = pts_final + (size_t)k * 3u;
        const float* wc = w_cap + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS;
        const float* cb = cent  + (size_t)b * 3u;
        float gwc_k[SCAR_P3D_NUM_ANCHORS];
        float gcen_k[3];
        loss_sum += (double)scar_p3d_terminal_ot_loss_and_grad_f32(
            pt, p_dirs3, wc, cb, inv_npts,
            g_pt + (size_t)k * 3u, gwc_k, gcen_k
        );
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            g_wcap[(size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS + (size_t)m] += gwc_k[m];
        }
        g_cent[b * 3u + 0u] += gcen_k[0];
        g_cent[b * 3u + 1u] += gcen_k[1];
        g_cent[b * 3u + 2u] += gcen_k[2];
    }
    *out_loss_3d = (float)loss_sum;

    /* Exact Full 4-Step Reverse Adjoint (st = 3 .. 0) without mutating point3d_vel weights mid-loop! */
    for (int st = (int)f3d_steps - 1; st >= 0; --st) {
        float tau = (float)st * dt;
        const float* pts_in_st = pts_hist  + (size_t)st * (size_t)n_pts * 3u;
        const float* vout_st   = vout_hist + (size_t)st * (size_t)n_pts * 64u;
        float* gv_st           = gv_hist   + (size_t)st * (size_t)n_pts * 64u;

        for (uint32_t k = 0u; k < n_pts; ++k) {
            uint32_t b = k / pts_per_b;
            float g_pt_prev[3] = {0.0f, 0.0f, 0.0f};
            scar_p3d_polar_ot_e8_step_bwd_f32(
                pts_in_st + (size_t)k * 3u,
                vout_st   + (size_t)k * 64u,
                p_dirs3,
                w_cap     + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS,
                cent      + (size_t)b * 3u,
                dt,
                g_pt      + (size_t)k * 3u,
                g_pt_prev,
                gv_st     + (size_t)k * 64u,
                g_wcap    + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS,
                g_cent    + (size_t)b * 3u
            );
            g_pt[k * 3u + 0u] = g_pt_prev[0];
            g_pt[k * 3u + 1u] = g_pt_prev[1];
            g_pt[k * 3u + 2u] = g_pt_prev[2];
        }

        scar_lean_e8_ternary_input_bwd(&tr->point3d_vel, signs_in, gv_st, (int)n_pts, dx);
        for (uint32_t k = 0u; k < n_pts; ++k) {
            uint32_t b = k / pts_per_b;
            const float* dx_k = dx + (size_t)k * in_vel;
            scar_simd_axpy_f32(0.10f, dx_k, gzw_u + (size_t)b * dw, (int)dw);
            /* Pullback dx[:, dw:dw+64] through unit_row_2e(harmonic_embed64(pt_in, tau)) into g_pt! */
            scar_p3d_harmonic_embed64_bwd_f32(pts_in_st + (size_t)k * 3u, tau, dx_k + dw, g_pt + (size_t)k * 3u);
        }
    }

    /* Pullback combined g_cent + g_wcap through Tsallis-1.5 w_cap16 into point3d_poles & zw_u */
    for (uint32_t b = 0u; b < B_f3d; ++b) {
        const float* zu = zw_u   + (size_t)b * dw;
        const float* wc = w_cap  + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS;
        const float* gwc = g_wcap + (size_t)b * (size_t)SCAR_P3D_NUM_ANCHORS;
        const float* gc  = g_cent + (size_t)b * 3u;
        float u_m[SCAR_P3D_NUM_ANCHORS];
        float sq_m[SCAR_P3D_NUM_ANCHORS];
        float sum_sq = 0.0f;
        float sum_sq_u = 0.0f;
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            if (wc[m] <= 0.0f) { u_m[m] = 0.0f; sq_m[m] = 0.0f; continue; }
            u_m[m] = gc[0] * p_dirs3[m * 3 + 0] + gc[1] * p_dirs3[m * 3 + 1] + gc[2] * p_dirs3[m * 3 + 2] + gwc[m];
            sq_m[m] = sqrtf(wc[m]);
            sum_sq += sq_m[m];
            sum_sq_u += sq_m[m] * u_m[m];
        }
        float u_bar = (sum_sq > SCAR_UNIT_NORM_EPS_F32) ? (sum_sq_u / sum_sq) : 0.0f;
        for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
            if (sq_m[m] <= 0.0f) continue;
            float gw = 0.10f * SCAR_P3D_CAP_TEMP * sq_m[m] * (u_m[m] - u_bar);
            scar_simd_axpy_f32(gw, zu, tr->point3d_poles.grad + (size_t)m * dw, (int)dw);
            scar_simd_axpy_f32(gw, p_world + (size_t)m * dw, gzw_u + (size_t)b * dw, (int)dw);
        }

        uint32_t p0 = pulse_offsets[b], p1 = pulse_offsets[b + 1u];
        uint32_t np = (p1 > p0) ? (p1 - p0) : 1u;
        float inv_np = 1.0f / (float)np;
        scar_unit_row_bwd_2e_f32(zw_raw + (size_t)b * dw, zu, gzw_u + (size_t)b * dw, gzr, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        for (uint32_t p = p0; p < p1; ++p) {
            scar_simd_axpy_f32(inv_np, gzr, ghw_p + (size_t)p * dw, (int)dw);
        }
    }

    /* Update point3d_vel across all 4 steps AFTER all 4 bwd_x calls complete (zero mid-adjoint weight mutation!) */
    for (uint32_t st = 0u; st < f3d_steps; ++st) {
        float tau = (float)st * dt;
        const float* pts_in_st = pts_hist + (size_t)st * (size_t)n_pts * 3u;
        const float* gv_st     = gv_hist  + (size_t)st * (size_t)n_pts * 64u;
        for (uint32_t k = 0u; k < n_pts; ++k) {
            uint32_t b = k / pts_per_b;
            const float* pt = pts_in_st + (size_t)k * 3u;
            float* in_row = vin + (size_t)k * in_vel;
            memcpy(in_row, zw_u + (size_t)b * dw, dw * sizeof(float));
            float* emb64 = in_row + dw;
            scar_core_p3d_harmonic_embed64(pt[0], pt[1], pt[2], tau, emb64);
            scar_unit_row_2e_f32(emb64, emb64, 64, SCAR_UNIT_NORM_EPS_F32);
        }
        scar_lean_l8_update_e8_op(
            &tr->point3d_vel, signs_in, vin, gv_st, (int)n_pts,
            lr_e8 * dt, (tr->step_count ^ 0x3D3ULL) + (uint64_t)st * 31ULL,
            io_e8_jumps, io_tern_flips, io_grad_sq_sum
        );
    }
    free(ws);
}

/* ============================================================================
 * 6. Full 8-Stage Analytical @no_grad Step (scar_lean_cpu_train_step_no_grad)
 * ============================================================================ */

static void scar_lean_wake_collinear_mos_bank(ScarLeanMosState* mb) {
    if (!mb || mb->num_experts == 0u || mb->mos_rank == 0u || mb->d_target == 0u ||
        !mb->kg_f32 || !mb->u_2bit || !mb->b_2bit) {
        return;
    }
    uint32_t E = mb->num_experts;
    double sum_act = 0.0;
    uint32_t cnt_act = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        float kap = scar_sanitize_f32(mb->kg_f32[e]);
        float g   = fabsf(scar_sanitize_f32(mb->kg_f32[E + e]));
        if (kap < 1.0f && g > SCAR_MOS_WAKE_GAMMA_THRESH) {
            sum_act += (double)g;
            ++cnt_act;
        }
    }
    if (cnt_act == 0u) {
        for (uint32_t e = 0u; e < E; ++e) {
            float g = fabsf(scar_sanitize_f32(mb->kg_f32[E + e]));
            if (g > SCAR_MOS_WAKE_GAMMA_THRESH) {
                sum_act += (double)g;
                ++cnt_act;
            }
        }
    }
    float wake_gam = (cnt_act > 0u && sum_act > 0.0) ? (float)(sum_act / (double)cnt_act) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
    if (!(wake_gam > SCAR_MOS_WAKE_GAMMA_THRESH)) wake_gam = SCAR_MOS_EXPAND_FALLBACK_GAMMA;

    size_t exp_bytes = (size_t)mb->mos_rank * (size_t)scar_ternary_row_bytes(mb->d_target);
    for (uint32_t e = 0u; e < E; ++e) {
        float kap = scar_sanitize_f32(mb->kg_f32[e]);
        float g   = scar_sanitize_f32(mb->kg_f32[E + e]);
        int need_kap_wake = (kap >= 1.0f) ? 1 : 0;
        int need_gam_wake = (g > 0.0f && g <= SCAR_MOS_WAKE_GAMMA_THRESH) ? 1 : 0;
        if (!need_kap_wake && !need_gam_wake) continue;
        if (memcmp(mb->u_2bit + (size_t)e * exp_bytes,
                   mb->b_2bit + (size_t)e * exp_bytes,
                   exp_bytes) == 0) {
            if (need_kap_wake) mb->kg_f32[e] = scar_mos_scaled_kappa_f32(mb->d_cond);
            if (need_gam_wake) mb->kg_f32[E + e] = wake_gam;
        }
    }
}

/* Advance one WY subspace state w_g [d_sub, dk] over chunk [pc, pc+clen) (reused by O(1) 12-slot ckpt) */
static void scar_lean_wy_advance_chunk_f32(
    float* w_g,
    const float* q_all_opt,
    const float* k_all,
    const float* v_all,
    const float* bet_all,
    float* wy_out_opt,
    uint32_t pc,
    uint32_t clen,
    uint32_t db,
    uint32_t dk,
    uint32_t G,
    uint32_t d_sub,
    uint32_t g
) {
    for (uint32_t c = 0u; c < clen; ++c) {
        uint32_t p = pc + c;
        const float* kc = k_all + (size_t)p * dk;
        const float* vc = v_all + (size_t)p * db;
        float bet_c = bet_all[(size_t)p * G + g];
        float gam_c = scar_core_wy_gamma_g_f32(bet_c, g, G);
        const float* qc = (q_all_opt != NULL) ? (q_all_opt + (size_t)p * dk) : NULL;
        float* yc = (wy_out_opt != NULL) ? (wy_out_opt + (size_t)p * db) : NULL;

        for (uint32_t s = 0u; s < d_sub; ++s) {
            uint32_t d_ch = scar_wy_bus_channel(db, G, d_sub, g, s);
            float* w_row  = w_g + (size_t)s * dk;
            float wk = scar_sanitize_f32(scar_simd_dot_f32(w_row, kc, (int)dk));
            float u_s = scar_sanitize_f32(bet_c * scar_sanitize_f32(vc[d_ch] - gam_c * wk));
            for (uint32_t d = 0u; d < dk; ++d) {
                w_row[d] = scar_sanitize_f32(gam_c * scar_sanitize_f32(w_row[d]) + u_s * kc[d]);
            }
            if (yc != NULL && qc != NULL) {
                yc[d_ch] = scar_sanitize_f32(scar_simd_dot_f32(w_row, qc, (int)dk));
            }
        }
    }
}

int scar_lean_cpu_train_step_no_grad(
    ScarLeanCpuTrainer* tr,
    ScarBusStateO1* state,
    const uint8_t* batch_bytes,
    const uint8_t* ooc_mask,
    uint32_t B, uint32_t T,
    float lr_e8,
    float lr_pole,
    ScarLeanStepMetrics* out_metrics
) {
    if (tr == NULL || tr->eng == NULL || batch_bytes == NULL ||
        !scar_isfinite_f32(lr_e8) || lr_e8 < 0.0f ||
        !scar_isfinite_f32(lr_pole) || lr_pole < 0.0f ||
        B == 0u || T < 2u ||
        (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX ||
        scar_bus_state_validate(&tr->cfg, state, B, 0, 0u, 0, NULL) != 0) {
        return -1;
    }

    if (!tr->collinear_mos_woken && (lr_e8 > 0.0f || lr_pole > 0.0f)) {
        for (uint32_t m = 0u; m < tr->cfg.num_cycles; ++m) {
            scar_lean_wake_collinear_mos_bank(&tr->cycles[m].mos_f);
            scar_lean_wake_collinear_mos_bank(&tr->cycles[m].mos_w);
        }
        tr->collinear_mos_woken = 1;
    }

    ScarLeanStepMetrics met;
    memset(&met, 0, sizeof(met));
    met.scache_state_bytes = state->total_allocated_bytes;

    const uint32_t V   = tr->cfg.vocab_size;
    const uint32_t df  = tr->cfg.d_form;
    const uint32_t dw  = tr->cfg.d_world;
    const uint32_t db  = tr->cfg.d_bus;
    const uint32_t dk  = tr->cfg.d_key;
    const uint32_t G   = tr->cfg.num_subspaces;
    const uint32_t M   = tr->cfg.num_cycles;
    const uint32_t rb  = tr->cfg.base_rank;
    const uint32_t rm  = tr->cfg.mos_rank;
    const uint32_t tk  = (tr->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) ? SCAR_MOS_MAX_TOPK : tr->cfg.mos_top_k;
    const uint32_t d_sub = db / G;
    const size_t   BT  = (size_t)B * (size_t)T;
    const float* signs_in = scar_cpu_engine_get_signs_in(tr->eng);
    const ScarMmapView* uscar_mv = scar_cpu_engine_get_uscar_mmap(tr->eng);

    memset(tr->grad_hscalars, 0, sizeof(tr->grad_hscalars));
    float hs_clean[SCAR_HS_COUNT];
    for (int k = 0; k < (int)SCAR_HS_COUNT; ++k) {
        hs_clean[k] = scar_sanitize_f32(tr->head_scalars[k]);
    }
    const float mix_w0 = hs_clean[SCAR_HS_MIX_FORM], mix_w1 = hs_clean[SCAR_HS_MIX_WORLD], mix_w2 = hs_clean[SCAR_HS_MIX_BUS];
    const float head_temp   = hs_clean[SCAR_HS_HEAD_TEMP];
    const float reflex_temp = hs_clean[SCAR_HS_REFLEX_TEMP];
    const float* ngram_w    = hs_clean + SCAR_HS_NGRAM_BASE;
    const float tier_w0     = hs_clean[SCAR_HS_TIER_WY];

    /* ------------------------------------------------------------------------
     * Stage L2: UTF-8 ByteShockFrontEnd + wave_lags + Cached Tsallis-1.5 Reflex
     * ------------------------------------------------------------------------ */
    static const int wave_lags[SCAR_WAVE_NUM_TAPS] = SCAR_WAVE_LAGS_INIT;

    uint8_t*  saved_recent   = (uint8_t*)calloc((size_t)B * (size_t)SCAR_RECENT_BYTES_CAP, sizeof(uint8_t));
    uint32_t* saved_rlen     = (uint32_t*)calloc(B, sizeof(uint32_t));
    float*    hf_hist_tail   = (float*)calloc((size_t)B * df, sizeof(float));
    float*    acc_f_bt       = (float*)calloc(BT * df, sizeof(float));
    float*    acc_w_bt       = (float*)calloc(BT * dw, sizeof(float));
    float*    m_span_raw_bt  = (float*)calloc(BT * dw, sizeof(float));
    float*    m_span_u_bt    = (float*)calloc(BT * dw, sizeof(float));
    float*    hw_pre_bt      = (float*)calloc(BT * dw, sizeof(float));
    float*    hf_raw         = (float*)calloc(BT * df, sizeof(float));
    float*    hw_raw         = (float*)calloc(BT * dw, sizeof(float));
    float*    r_scores_cache = (float*)calloc(BT * V, sizeof(float));
    float*    p_ref_cache    = (float*)calloc(BT * V, sizeof(float));
    float*    r_lam_cache    = (float*)calloc(BT, sizeof(float));
    uint8_t*  r_valid_cache  = (uint8_t*)calloc(BT, sizeof(uint8_t));
    float*    surprise_bt    = (float*)calloc(BT, sizeof(float));
    uint8_t*  is_break_bt    = (uint8_t*)calloc(BT, sizeof(uint8_t));
    uint32_t* byte_to_pulse  = (uint32_t*)calloc(BT, sizeof(uint32_t));
    uint32_t* pulse_offsets  = (uint32_t*)calloc((size_t)B + 1u, sizeof(uint32_t));

    if (!saved_recent || !saved_rlen || !hf_hist_tail || !acc_f_bt || !acc_w_bt ||
        !m_span_raw_bt || !m_span_u_bt || !hw_pre_bt || !hf_raw || !hw_raw ||
        !r_scores_cache || !p_ref_cache || !r_lam_cache || !r_valid_cache ||
        !surprise_bt || !is_break_bt || !byte_to_pulse || !pulse_offsets) {
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    pulse_offsets[0] = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        uint8_t* recent = state->recent_bytes + (size_t)b * (size_t)SCAR_RECENT_BYTES_CAP;
        uint32_t rlen   = state->recent_len[b];
        if (rlen > SCAR_RECENT_BYTES_CAP) rlen = SCAR_RECENT_BYTES_CAP;
        saved_rlen[b] = rlen;
        if (rlen > 0u) {
            memcpy(saved_recent + (size_t)b * (size_t)SCAR_RECENT_BYTES_CAP, recent, rlen);
            scar_frontend_reconstruct_hist_tail_f32(
                recent, rlen, tr->byte_form_poles.poles, V, df, ngram_w, hf_hist_tail + (size_t)b * df);
        }

        const uint8_t* seq = batch_bytes + (size_t)b * T;
        uint32_t prev_plen = state->f2_patch_len[b];
        float prev_s_raw   = (prev_plen > 0u) ? scar_core_clamp_unit_f32(state->f2_prev_s_raw[b]) : 0.0f;
        uint32_t patch_len = prev_plen;
        uint32_t p_cnt_b   = 0u;
        uint32_t p_base_b  = pulse_offsets[b];

        for (uint32_t t = 0u; t < T; ++t) {
            size_t bt = (size_t)b * T + t;
            int ti = (int)t;
            uint8_t tok_t = seq[t] % V;

            float* acc_f  = acc_f_bt + bt * df;
            float* acc_w  = acc_w_bt + bt * dw;
            float* hf_cur = hf_raw + bt * df;
            float* hw_cur = hw_raw + bt * dw;
            float* ms_raw = m_span_raw_bt + bt * dw;
            float* ms_u   = m_span_u_bt + bt * dw;
            float* hw_pre = hw_pre_bt + bt * dw;
            scar_frontend_wave_rep_morpheme_step_f32(
                recent, rlen, seq, ti,
                tr->byte_form_poles.poles, tr->byte_world_poles.poles, df, dw, V, ngram_w,
                acc_f, acc_w, ms_raw, ms_u, hw_pre, hf_cur, hw_cur
            );

            /* Cached Tsallis-1.5 Reflex Sensor (0 recomputation on backward!) */
            float s_raw = 1.0f;
            const float* hf_prev = (t > 0u) ? (hf_cur - df) : ((rlen > 0u) ? (hf_hist_tail + (size_t)b * df) : NULL);
            if (hf_prev != NULL) {
                float* r_sc = r_scores_cache + bt * V;
                float* p_rf = p_ref_cache + bt * V;
                for (uint32_t v = 0u; v < V; ++v) {
                    r_sc[v] = reflex_temp * scar_simd_dot_f32(hf_prev, tr->reflex_poles.poles + (size_t)v * df, (int)df);
                }
                scar_tsallis15_probs_f32(r_sc, p_rf, &r_lam_cache[bt], (int)V);
                r_valid_cache[bt] = 1u;
                s_raw = scar_core_clamp_unit_f32(1.0f - p_rf[tok_t]);
            }
            float s_fin = 0.0f;
            int brk = scar_core_f2_boundary_step_f32(
                seq[t], s_raw, t, prev_plen,
                tr->cfg.f2_coalesce_theta, tr->cfg.f2_max_patch_bytes,
                &prev_s_raw, &patch_len, &s_fin
            );
            surprise_bt[bt] = s_fin;
            is_break_bt[bt] = (uint8_t)brk;
            p_cnt_b += (uint32_t)brk;
            byte_to_pulse[bt] = p_base_b + p_cnt_b - 1u;
        }

        state->f2_prev_s_raw[b] = prev_s_raw;
        state->f2_patch_len[b]  = patch_len;
        pulse_offsets[b + 1u]   = p_base_b + p_cnt_b;

        scar_recent_bytes_push_u8(recent, &state->recent_len[b], seq, T);
    }

    const uint32_t T_pulsos = pulse_offsets[B];
    float* pf_unnorm      = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float* pw_unnorm      = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* hw_p_raw       = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* hw_gs_unnorm   = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* hf_p           = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float* hw_p           = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* hf_p_pre_flow  = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float* hw_p_pre_flow  = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* bus_p          = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* bus_sat_scale  = (float*)calloc(T_pulsos, sizeof(float));
    float* pulse_surprise = (float*)calloc(T_pulsos, sizeof(float));
    float* pulse_prop_t   = (float*)calloc(T_pulsos, sizeof(float));
    if (!pf_unnorm || !pw_unnorm || !hw_p_raw || !hw_gs_unnorm || !hf_p || !hw_p || !hf_p_pre_flow || !hw_p_pre_flow ||
        !bus_p || !bus_sat_scale || !pulse_surprise || !pulse_prop_t) {
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t span_cnt = 0u;
        uint32_t cur_p = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            size_t bt = (size_t)b * T + t;
            uint32_t p = byte_to_pulse[bt];
            float* pfu = pf_unnorm + (size_t)p * df;
            float* pwu = pw_unnorm + (size_t)p * dw;
            const float* rf = hf_raw + bt * df;
            const float* rw = hw_raw + bt * dw;
            if (is_break_bt[bt]) {
                if (span_cnt > 1u) pulse_surprise[cur_p] /= (float)span_cnt;
                memcpy(pfu, rf, df * sizeof(float));
                memcpy(pwu, rw, dw * sizeof(float));
                pulse_surprise[p] = surprise_bt[bt];
                cur_p = p;
                span_cnt = 1u;
            } else {
                for (uint32_t d = 0u; d < df; ++d) pfu[d] = SCAR_F2_POOL_DECAY_F32 * pfu[d] + rf[d];
                for (uint32_t d = 0u; d < dw; ++d) pwu[d] = SCAR_F2_POOL_DECAY_F32 * pwu[d] + rw[d];
                pulse_surprise[p] += surprise_bt[bt];
                span_cnt++;
            }
        }
        if (span_cnt > 1u) pulse_surprise[cur_p] /= (float)span_cnt;
    }
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        scar_unit_row_2e_f32(pf_unnorm + (size_t)p * df, hf_p + (size_t)p * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
        float* hwr = hw_p_raw     + (size_t)p * dw;
        float* hgs = hw_gs_unnorm + (size_t)p * dw;
        float* hwp = hw_p         + (size_t)p * dw;
        scar_unit_row_2e_f32(pw_unnorm + (size_t)p * dw, hwr, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        scar_goldenslice_project_f32(hwr, tr->golden_u_lang, dw, 0, hgs);
        scar_unit_row_2e_f32(hgs, hwp, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        memcpy(hf_p_pre_flow + (size_t)p * df, hf_p + (size_t)p * df, df * sizeof(float));
        memcpy(hw_p_pre_flow + (size_t)p * dw, hwp, dw * sizeof(float));
    }

    /* ------------------------------------------------------------------------
     * Stage L3: BUS_QKV_E8 + 1-hop k_prev + Chunkwise WY + USCARv2 + Sat + SO(2)
     *           Strictly O(1)-in-T WY checkpointing: saves only W_init [B, db, dk]
     *           and uses a fixed 12-slot 2-level sqrt(N_chunks) arena in backward!
     * ------------------------------------------------------------------------ */
    const uint32_t in_qkv  = tr->bus_qkv.cols;
    const uint32_t out_qkv = tr->bus_qkv.rows;
    const uint32_t c_sz    = (tr->cfg.wy_chunk_size > 0u && tr->cfg.wy_chunk_size <= 64u) ? tr->cfg.wy_chunk_size : 16u;
    const uint32_t kWyCkptSlotsO1 = 12u;
    size_t w_init_elems = 0u, w_ckpt_elems = 0u;
    if (scar_checked_mul3_sz((size_t)B, (size_t)db, (size_t)dk, &w_init_elems) != 0 ||
        scar_checked_mul3_sz((size_t)kWyCkptSlotsO1, (size_t)d_sub, (size_t)dk, &w_ckpt_elems) != 0) {
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    float*   x_qkv          = (float*)calloc((size_t)T_pulsos * in_qkv, sizeof(float));
    float*   y_qkv          = (float*)calloc((size_t)T_pulsos * out_qkv, sizeof(float));
    float*   q_all          = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float*   k_clean_all    = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float*   k_mix_all      = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    uint8_t* k_had_prev     = (uint8_t*)calloc(T_pulsos, sizeof(uint8_t));
    float*   k_all          = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float*   v_all          = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float*   bet_all        = (float*)calloc((size_t)T_pulsos * G, sizeof(float));
    float*   wy_out         = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float*   uscar_d        = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float*   w_init_all     = (float*)calloc(w_init_elems, sizeof(float));
    float*   w_ckpt_12      = (float*)calloc(w_ckpt_elems, sizeof(float));
    if (!x_qkv || !y_qkv || !q_all || !k_clean_all || !k_mix_all || !k_had_prev ||
        !k_all || !v_all || !bet_all || !wy_out || !uscar_d || !w_init_all || !w_ckpt_12) {
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        memcpy(x_qkv + (size_t)p * in_qkv,      hf_p + (size_t)p * df, df * sizeof(float));
        memcpy(x_qkv + (size_t)p * in_qkv + df, hw_p + (size_t)p * dw, dw * sizeof(float));
    }
    scar_simd_e8_ms_ternary_gemm_f32(
        x_qkv, tr->bus_qkv.codes_u8, tr->bus_qkv.shells_u16, tr->bus_qkv.tern_a, tr->bus_qkv.tern_b,
        signs_in, tr->bus_qkv.desc_e8->tau_base, tr->bus_qkv.desc_e8->gamma_scar,
        y_qkv, (int)T_pulsos, (int)out_qkv, (int)in_qkv, (int)tr->bus_qkv.rank
    );

    if (uscar_mv != NULL && uscar_mv->base_ptr != NULL && uscar_mv->byte_len >= sizeof(UScarHeaderV2)) {
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, uscar_mv->base_ptr, sizeof(uhdr));
        if (uhdr.d_world == dw && uhdr.d_bus == db) {
            uscar_v2_query_o1_cpu(uscar_mv, hw_p, (int)T_pulsos, uscar_d, NULL);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t p0 = pulse_offsets[b];
        uint32_t p1 = pulse_offsets[b + 1u];
        float* k_prev = state->k_prev + (size_t)b * dk;

        for (uint32_t p = p0; p < p1; ++p) {
            const float* yrow = y_qkv + (size_t)p * out_qkv;
            float* qp      = q_all + (size_t)p * dk;
            float* k_clean = k_clean_all + (size_t)p * dk;
            float* k_mix   = k_mix_all + (size_t)p * dk;
            float* kp      = k_all + (size_t)p * dk;
            float* vp      = v_all + (size_t)p * db;
            float* bp      = bet_all + (size_t)p * G;

            scar_unit_row_2e_f32(yrow, qp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_2e_f32(yrow + dk, k_clean, (int)dk, SCAR_UNIT_NORM_EPS_F32);

            if (state->has_prev_key[b]) {
                k_had_prev[p] = 1u;
                for (uint32_t d = 0u; d < dk; ++d) {
                    k_prev[d] = scar_sanitize_f32(k_prev[d]);
                    k_mix[d]  = SCAR_KEY_1HOP_CUR_W_F32 * k_clean[d];
                }
                scar_lean_add_rolled64(k_mix, k_prev, dk, (int)SCAR_KEY_1HOP_ROLL_SHIFT, SCAR_KEY_1HOP_PREV_W_F32);
                scar_unit_row_2e_f32(k_mix, kp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
            } else {
                k_had_prev[p] = 0u;
                memcpy(kp, k_clean, dk * sizeof(float));
                state->has_prev_key[b] = 1u;
            }
            memcpy(k_prev, k_clean, dk * sizeof(float));

            const float* v_raw = yrow + 2u * dk;
            (void)scar_zero_preserving_sat_vec_f32(v_raw, vp, db);

            const float* b_raw = yrow + 2u * dk + db;
            float surp = pulse_surprise[p];
            for (uint32_t g = 0u; g < G; ++g) {
                bp[g] = scar_core_wy_beta_f32(surp, b_raw[g]);
            }

            float pt_prev = scar_core_clamp_proper_time_f32(state->proper_time[b]);
            float prop_cur = scar_core_clamp_proper_time_f32(pt_prev + surp);
            state->proper_time[b] = prop_cur;
            pulse_prop_t[p] = prop_cur;

            if (tr->cfg.enable_proper_time_phase != 0u) {
                scar_proper_time_so2_rotate_block64_f32(hf_p + (size_t)p * df, df, pulse_prop_t[p]);
            }
        }

        /* Save only initial W_b^{(0)} (O(1) in T) and run forward Chunkwise WY */
        float* w_b = state->w_fast + (size_t)b * db * dk;
        for (size_t wi = 0u; wi < (size_t)db * (size_t)dk; ++wi) {
            w_b[wi] = scar_sanitize_f32(w_b[wi]);
        }
        memcpy(w_init_all + (size_t)b * db * dk, w_b, (size_t)db * dk * sizeof(float));

        for (uint32_t pc = p0; pc < p1; pc += c_sz) {
            uint32_t clen = p1 - pc;
            if (clen > c_sz) clen = c_sz;

            for (uint32_t g = 0u; g < G; ++g) {
                float* w_g = w_b + (size_t)g * d_sub * dk;
                scar_lean_wy_advance_chunk_f32(
                    w_g, q_all, k_all, v_all, bet_all, wy_out,
                    pc, clen, db, dk, G, d_sub, g
                );
            }
        }

        for (uint32_t p = p0; p < p1; ++p) {
            float* bus_dst = bus_p + (size_t)p * db;
            const float* wy_p  = wy_out + (size_t)p * db;
            const float* usc_p = uscar_d + (size_t)p * db;
            double raw_n2 = 0.0;
            for (uint32_t d = 0u; d < db; ++d) {
                float rv = scar_sanitize_f32(scar_sanitize_f32(tier_w0 * scar_sanitize_f32(wy_p[d])) + scar_sanitize_f32(usc_p[d]));
                bus_dst[d] = rv;
                raw_n2 += (double)rv * (double)rv;
            }
            float sat = (float)scar_sat_scale_from_n2_f64(raw_n2);
            bus_sat_scale[p] = sat;
            for (uint32_t d = 0u; d < db; ++d) {
                bus_dst[d] *= sat;
            }
        }
    }

    /* ------------------------------------------------------------------------
     * Stage L4: Surprise-Gated S1/S2/G0 Symplectic Cayley-Woodbury + 2-Bit MoS
     * ------------------------------------------------------------------------ */
    uint32_t* act_idx = (uint32_t*)malloc((size_t)T_pulsos * sizeof(uint32_t));
    if (!act_idx) {
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }
    uint32_t max_r_tot = rb + tk * rm + 4u;
    uint32_t max_d_fw  = (df > dw) ? df : dw;

    for (uint32_t m = 0u; m < M; ++m) {
        const ScarLeanCycleState* cs = &tr->cycles[m];
        float min_theta = (m == 0u) ? tr->cfg.s1_g0_theta : tr->cfg.s2_surprise_theta;
        uint32_t m_act = 0u;
        for (uint32_t p = 0u; p < T_pulsos; ++p) {
            if (pulse_surprise[p] >= min_theta) {
                act_idx[m_act++] = p;
            }
        }
        if (m_act == 0u) continue;

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        uint32_t in_ff  = cs->flow_f.cols, out_ff = cs->flow_f.rows;
        uint32_t in_fw  = cs->flow_w.cols, out_fw = cs->flow_w.rows;
        uint32_t max_c  = (in_ff > in_fw) ? in_ff : in_fw;
        uint32_t max_o  = (out_ff > out_fw) ? out_ff : out_fw;

        float* cond_buf = (float*)calloc((size_t)m_act * max_c, sizeof(float));
        float* gen_out  = (float*)calloc((size_t)m_act * max_o, sizeof(float));
        float* u_tot    = (float*)malloc((size_t)max_r_tot * max_d_fw * sizeof(float));
        float* v_tot    = (float*)malloc((size_t)max_r_tot * max_d_fw * sizeof(float));
        if (!cond_buf || !gen_out || !u_tot || !v_tot) {
            free(cond_buf); free(gen_out); free(u_tot); free(v_tot);
            free(act_idx);
            free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
            free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
            free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
            free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
            free(saved_recent); free(saved_rlen); free(hf_hist_tail);
            free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
            free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
            free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
            return -1;
        }

        /* FLOW_F + MOS_F */
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* cr = cond_buf + (size_t)a * in_ff;
            memcpy(cr,           hw_p + (size_t)p * dw, dw * sizeof(float));
            memcpy(cr + dw,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(cr + dw + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cs->flow_f.codes_u8, cs->flow_f.shells_u16, cs->flow_f.tern_a, cs->flow_f.tern_b,
            signs_in, cs->flow_f.desc_e8->tau_base, cs->flow_f.desc_e8->gamma_scar,
            gen_out, (int)m_act, (int)out_ff, (int)in_ff, (int)cs->flow_f.rank
        );
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* gr = gen_out + (size_t)a * out_ff;
            int r_cur = 0;
            if (scar_op_is_active(cs->flow_f.desc_e8->tau_base, cs->flow_f.rank, cs->flow_f.desc_e8->gamma_scar)) {
                for (uint32_t r = 0u; r < rb; ++r) {
                    scar_unit_row_2e_f32(gr + (size_t)r * df, u_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(gr + (size_t)(rb + r) * df, v_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int dummy_e[SCAR_MOS_MAX_TOPK]; float dummy_g[SCAR_MOS_MAX_TOPK];
            int r_mos = scar_lean_mos_fwd_factors(
                &cs->mos_f, tk, hw_p + (size_t)p * dw, cond_buf + (size_t)a * in_ff,
                (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * df, v_tot + (size_t)r_cur * df, dummy_e, dummy_g
            );
            if (r_cur + r_mos > 0) {
                scar_cayley_woodbury_schur_strang_step_f32(
                    hf_p + (size_t)p * df, u_tot, v_tot, (int)df, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT, 0, hf_p + (size_t)p * df
                );
            }
        }

        /* FLOW_W + MOS_W */
        memset(cond_buf, 0, (size_t)m_act * in_fw * sizeof(float));
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* cr = cond_buf + (size_t)a * in_fw;
            memcpy(cr,           hf_p + (size_t)p * df, df * sizeof(float));
            memcpy(cr + df,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(cr + df + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cs->flow_w.codes_u8, cs->flow_w.shells_u16, cs->flow_w.tern_a, cs->flow_w.tern_b,
            signs_in, cs->flow_w.desc_e8->tau_base, cs->flow_w.desc_e8->gamma_scar,
            gen_out, (int)m_act, (int)out_fw, (int)in_fw, (int)cs->flow_w.rank
        );
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* gr = gen_out + (size_t)a * out_fw;
            int r_cur = 0;
            if (scar_op_is_active(cs->flow_w.desc_e8->tau_base, cs->flow_w.rank, cs->flow_w.desc_e8->gamma_scar)) {
                for (uint32_t r = 0u; r < rb; ++r) {
                    scar_unit_row_2e_f32(gr + (size_t)r * dw, u_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(gr + (size_t)(rb + r) * dw, v_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int dummy_e[SCAR_MOS_MAX_TOPK]; float dummy_g[SCAR_MOS_MAX_TOPK];
            int r_mos = scar_lean_mos_fwd_factors(
                &cs->mos_w, tk, hf_p + (size_t)p * df, cond_buf + (size_t)a * in_fw,
                (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * dw, v_tot + (size_t)r_cur * dw, dummy_e, dummy_g
            );
            if (r_cur + r_mos > 0) {
                scar_cayley_woodbury_schur_strang_step_f32(
                    hw_p + (size_t)p * dw, u_tot, v_tot, (int)dw, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT, 0, hw_p + (size_t)p * dw
                );
            }
        }

        free(cond_buf); free(gen_out); free(u_tot); free(v_tot);
    }

    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        float nf = sqrtf(scar_simd_dot_f32(hf_p + (size_t)p * df, hf_p + (size_t)p * df, (int)df));
        float nw = sqrtf(scar_simd_dot_f32(hw_p + (size_t)p * dw, hw_p + (size_t)p * dw, (int)dw));
        float ef = fabsf(nf - 1.0f), ew = fabsf(nw - 1.0f);
        if (ef > met.max_norm_err) met.max_norm_err = ef;
        if (ew > met.max_norm_err) met.max_norm_err = ew;
    }

    /* ------------------------------------------------------------------------
     * Stage L5: Tri-Space Spherical Cap Head + Tsallis-1.5 Fenchel-Young + 0x00 Margin
     * ------------------------------------------------------------------------ */
    float* ghf_p   = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float* ghw_p   = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float* gbus_p  = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* ghf_raw = (float*)calloc(BT * df, sizeof(float));
    float* ghw_raw = (float*)calloc(BT * dw, sizeof(float));

    float* hf_comb_tmp = (float*)malloc(df * sizeof(float));
    float* hf_byte_tmp = (float*)malloc(df * sizeof(float));
    float* ghf_b_tmp   = (float*)malloc(df * sizeof(float));
    float* ghf_c_tmp   = (float*)malloc(df * sizeof(float));
    float* l_row       = (float*)malloc(V * sizeof(float));
    float* p_row       = (float*)malloc(V * sizeof(float));
    float* cf_vec      = (float*)malloc(V * sizeof(float));
    float* cw_vec      = (float*)malloc(V * sizeof(float));
    float* cb_vec      = (float*)malloc(V * sizeof(float));
    if (!ghf_p || !ghw_p || !gbus_p || !ghf_raw || !ghw_raw ||
        !hf_comb_tmp || !hf_byte_tmp || !ghf_b_tmp || !ghf_c_tmp ||
        !l_row || !p_row || !cf_vec || !cw_vec || !cb_vec) {
        free(hf_comb_tmp); free(hf_byte_tmp); free(ghf_b_tmp); free(ghf_c_tmp);
        free(l_row); free(p_row); free(cf_vec); free(cw_vec); free(cb_vec);
        free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
        free(act_idx);
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    const uint32_t n_pred = B * (T - 1u);
    const float inv_pred  = 1.0f / (float)(n_pred > 0u ? n_pred : 1u);
    double fy_sum  = 0.0;
    double vac_sum = 0.0;
    uint32_t ooc_cnt = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t t = 0u; t + 1u < T; ++t) {
            size_t bt = (size_t)b * T + t;
            uint32_t p = byte_to_pulse[bt];
            const float* p_hf = hf_p + (size_t)p * df;
            const float* r_hf = hf_raw + bt * df;
            const float* p_hw = hw_p + (size_t)p * dw;
            const float* p_bs = bus_p + (size_t)p * db;

            for (uint32_t d = 0u; d < df; ++d) {
                hf_comb_tmp[d] = p_hf[d] + SCAR_HEAD_HF_RAW_SKIP_W_F32 * r_hf[d];
            }
            scar_unit_row_2e_f32(hf_comb_tmp, hf_byte_tmp, (int)df, SCAR_UNIT_NORM_EPS_F32);

            float max_sup = SCAR_SCACHE_COS_INIT_F32;
            uint32_t max_sup_v = 0u;
            for (uint32_t v = 0u; v < V; ++v) {
                float cf = scar_simd_dot_f32(hf_byte_tmp, tr->out_form_anchors.poles + (size_t)v * df, (int)df);
                float cw = scar_simd_dot_f32(p_hw,        tr->out_world_anchors.poles + (size_t)v * dw, (int)dw);
                float cb = scar_simd_dot_f32(p_bs,        tr->out_bus_anchors.poles + (size_t)v * db, (int)db);
                cf_vec[v] = cf; cw_vec[v] = cw; cb_vec[v] = cb;
                float mix_sum = scar_sanitize_f32(mix_w0 * cf) + scar_sanitize_f32(mix_w1 * cw) + scar_sanitize_f32(mix_w2 * cb);
                l_row[v]  = scar_sanitize_f32(mix_sum);
                if (v > 0u) {
                    float sup = scar_core_world_support_f32(cw, cb);
                    if (sup > max_sup) {
                        max_sup   = sup;
                        max_sup_v = v;
                    }
                }
            }
            double inv_1pa_d = 1.0, dteff_dcg_d = 0.0;
            float m8_bt = scar_top8_cap_margin_f32(l_row, V);
            double t_eff_d = scar_adaptive_cap_temp_f64(head_temp, hs_clean[SCAR_HS_CAP_GAIN], m8_bt, &inv_1pa_d, &dteff_dcg_d);
            for (uint32_t v = 0u; v < V; ++v) {
                l_row[v] = scar_clamp_f64_to_f32(t_eff_d * (double)l_row[v]);
                if (!scar_isfinite_f32(l_row[v])) met.nan_inf_count += 1u;
            }

            float lam = 0.0f;
            scar_tsallis15_probs_f32(l_row, p_row, &lam, (int)V);

            uint8_t is_ooc = (ooc_mask != NULL) ? ooc_mask[bt] : 0u;
            uint32_t tgt   = is_ooc ? 0u : (uint32_t)(batch_bytes[bt + 1u] % V);

            fy_sum += (double)scar_lean_tsallis15_fy_loss(l_row, p_row, lam, V, tgt);

            memset(ghf_b_tmp, 0, df * sizeof(float));
            float* g_phw = ghw_p + (size_t)p * dw;
            float* g_pbs = gbus_p + (size_t)p * db;

            /* Full coupled m_8 adjoint with symmetric Clarke subgradient on ties */
            double dteff_dm8_d = scar_adaptive_cap_temp_dteff_dm8_f64(head_temp, hs_clean[SCAR_HS_CAP_GAIN], m8_bt);
            double s_comb_d = 0.0;
            for (uint32_t v = 0u; v < V; ++v) {
                float gl = (p_row[v] - ((v == tgt) ? 1.0f : 0.0f)) * inv_pred;
                if (gl != 0.0f) {
                    float comb_v = scar_sanitize_f32(scar_sanitize_f32(mix_w0 * cf_vec[v]) +
                                                     scar_sanitize_f32(mix_w1 * cw_vec[v]) +
                                                     scar_sanitize_f32(mix_w2 * cb_vec[v]));
                    s_comb_d += (double)gl * (double)comb_v;
                }
            }
            double alpha_m8_d = s_comb_d * dteff_dm8_d;
            uint32_t k_cap = (V < SCAR_CAP_MARGIN_TOP_K) ? V : SCAR_CAP_MARGIN_TOP_K;
            double c1_d = 0.0, ck_d = 0.0;
            uint32_t n1_tie = 0u, n_gt = 0u, n_eq = 0u;
            if (alpha_m8_d != 0.0 && k_cap > 1u && m8_bt > 0.0f) {
                float top8[SCAR_CAP_MARGIN_TOP_K];
                for (uint32_t j = 0u; j < k_cap; ++j) top8[j] = -FLT_MAX;
                for (uint32_t v = 0u; v < V; ++v) {
                    float comb_v = scar_sanitize_f32(scar_sanitize_f32(mix_w0 * cf_vec[v]) +
                                                     scar_sanitize_f32(mix_w1 * cw_vec[v]) +
                                                     scar_sanitize_f32(mix_w2 * cb_vec[v]));
                    if (comb_v > top8[k_cap - 1u]) {
                        uint32_t pos = k_cap - 1u;
                        while (pos > 0u && comb_v > top8[pos - 1u]) {
                            top8[pos] = top8[pos - 1u];
                            --pos;
                        }
                        top8[pos] = comb_v;
                    }
                }
                c1_d = (double)top8[0];
                ck_d = (double)top8[k_cap - 1u];
                for (uint32_t v = 0u; v < V; ++v) {
                    double comb_v = (double)scar_sanitize_f32(scar_sanitize_f32(mix_w0 * cf_vec[v]) +
                                                              scar_sanitize_f32(mix_w1 * cw_vec[v]) +
                                                              scar_sanitize_f32(mix_w2 * cb_vec[v]));
                    if (comb_v == c1_d) ++n1_tie;
                    if (comb_v > ck_d) ++n_gt;
                    else if (comb_v == ck_d) ++n_eq;
                }
            }

            for (uint32_t v = 0u; v < V; ++v) {
                float gl = (p_row[v] - ((v == tgt) ? 1.0f : 0.0f)) * inv_pred;
                float comb_v = scar_sanitize_f32(scar_sanitize_f32(mix_w0 * cf_vec[v]) +
                                                 scar_sanitize_f32(mix_w1 * cw_vec[v]) +
                                                 scar_sanitize_f32(mix_w2 * cb_vec[v]));
                double dm8_v = (alpha_m8_d != 0.0)
                    ? scar_top8_clarke_m8_elem_f64((double)comb_v, c1_d, ck_d, k_cap, n1_tie, n_gt, n_eq)
                    : 0.0;
                float gc_v = scar_clamp_f64_to_f32((double)gl * t_eff_d + alpha_m8_d * dm8_v);
                if (gl == 0.0f && gc_v == 0.0f) continue;

                tr->grad_hscalars[SCAR_HS_MIX_FORM]  += gc_v * cf_vec[v];
                tr->grad_hscalars[SCAR_HS_MIX_WORLD] += gc_v * cw_vec[v];
                tr->grad_hscalars[SCAR_HS_MIX_BUS]   += gc_v * cb_vec[v];
                if (gl != 0.0f) {
                    tr->grad_hscalars[SCAR_HS_HEAD_TEMP] += gl * (float)inv_1pa_d * comb_v;
                    tr->grad_hscalars[SCAR_HS_CAP_GAIN]  += gl * (float)dteff_dcg_d * comb_v;
                }

                float gvf = gc_v * mix_w0;
                float gvw = gc_v * mix_w1;
                float gvb = gc_v * mix_w2;

                scar_simd_axpy_f32(gvf, tr->out_form_anchors.poles  + (size_t)v * df, ghf_b_tmp, (int)df);
                scar_simd_axpy_f32(gvf, hf_byte_tmp, tr->out_form_anchors.grad  + (size_t)v * df, (int)df);

                scar_simd_axpy_f32(gvw, tr->out_world_anchors.poles + (size_t)v * dw, g_phw, (int)dw);
                scar_simd_axpy_f32(gvw, p_hw,        tr->out_world_anchors.grad + (size_t)v * dw, (int)dw);

                scar_simd_axpy_f32(gvb, tr->out_bus_anchors.poles   + (size_t)v * db, g_pbs, (int)db);
                scar_simd_axpy_f32(gvb, p_bs,        tr->out_bus_anchors.grad   + (size_t)v * db, (int)db);
            }

            /* Clean 0x00 out-of-cone world-support margin when ooc_mask[bt] != 0 */
            if (is_ooc) {
                ++ooc_cnt;
                if (V > 1u && max_sup_v > 0u && max_sup_v < V) {
                    float thresh = fminf(fmaxf(0.85f * scar_sanitize_f32(tr->cfg.vacuum_kappa), -SCAR_EXEC_VACUUM_KAPPA_ABS_F32), SCAR_EXEC_VACUUM_KAPPA_ABS_F32);
                    float gap    = fmaxf(0.0f, max_sup - thresh);
                    vac_sum += 0.5 * (double)gap * (double)gap;
                    if (gap > 0.0f) {
                        float d_sup = gap * inv_pred;
                        const float* aw_v = tr->out_world_anchors.poles + (size_t)max_sup_v * dw;
                        const float* ab_v = tr->out_bus_anchors.poles   + (size_t)max_sup_v * db;
                        scar_simd_axpy_f32(SCAR_VAC_WORLD_W_F32 * d_sup, aw_v, g_phw, (int)dw);
                        scar_simd_axpy_f32(SCAR_VAC_WORLD_W_F32 * d_sup, p_hw, tr->out_world_anchors.grad + (size_t)max_sup_v * dw, (int)dw);
                        scar_simd_axpy_f32(SCAR_VAC_BUS_W_F32 * d_sup, ab_v, g_pbs, (int)db);
                        scar_simd_axpy_f32(SCAR_VAC_BUS_W_F32 * d_sup, p_bs, tr->out_bus_anchors.grad   + (size_t)max_sup_v * db, (int)db);
                    }
                }
            }

            /* Optional P1 Contrastive Pull-Push when explicitly enabled */
            if (!is_ooc && tr->cfg.enable_p1_contrastive != 0u && tgt > 0u) {
                uint32_t neg_v = 0u;
                float best_neg = SCAR_SCACHE_COS_INIT_F32;
                for (uint32_t v = 1u; v < V; ++v) {
                    if (v != tgt && cw_vec[v] > best_neg) {
                        best_neg = cw_vec[v];
                        neg_v = v;
                    }
                }
                float pull_gap = fmaxf(0.0f, 0.45f - cw_vec[tgt]);
                if (pull_gap > 0.0f) {
                    float dp = -0.05f * pull_gap * inv_pred;
                    scar_simd_axpy_f32(dp, tr->out_world_anchors.poles + (size_t)tgt * dw, g_phw, (int)dw);
                    scar_simd_axpy_f32(dp, p_hw, tr->out_world_anchors.grad + (size_t)tgt * dw, (int)dw);
                }
                if (neg_v > 0u && best_neg > 0.25f) {
                    float push_gap = best_neg - 0.25f;
                    float dn = 0.05f * push_gap * inv_pred;
                    scar_simd_axpy_f32(dn, tr->out_world_anchors.poles + (size_t)neg_v * dw, g_phw, (int)dw);
                    scar_simd_axpy_f32(dn, p_hw, tr->out_world_anchors.grad + (size_t)neg_v * dw, (int)dw);
                }
            }

            scar_unit_row_bwd_2e_f32(hf_comb_tmp, hf_byte_tmp, ghf_b_tmp, ghf_c_tmp, (int)df, SCAR_UNIT_NORM_EPS_F32);
            scar_simd_axpy_f32(1.0f,  ghf_c_tmp, ghf_p + (size_t)p * df, (int)df);
            scar_simd_axpy_f32(SCAR_HEAD_HF_RAW_SKIP_W_F32, ghf_c_tmp, ghf_raw + bt * df,      (int)df);
        }
    }

    met.loss_tsallis_cap = (float)(fy_sum * (double)inv_pred);
    met.loss_vacuum_0x00 = (ooc_cnt > 0u) ? (float)(vac_sum / (double)ooc_cnt) : 0.0f;

    free(hf_comb_tmp); free(hf_byte_tmp); free(ghf_b_tmp); free(ghf_c_tmp);
    free(l_row); free(p_row); free(cf_vec); free(cw_vec); free(cb_vec);

    double grad_sq_sum = 0.0;
    const uint64_t step_seed = tr->step_count + 1ULL;

    if (tr->has_point_3d) {
        scar_lean_train_optional_point3d_step(
            tr, signs_in, hw_p, ghw_p, pulse_offsets, B, lr_e8,
            &met.loss_point_flow_3d, &met.e8_cell_transitions, &met.ternary_flips, &grad_sq_sum
        );
    }

    /* O(1)-in-M single reusable cycle workspace: update flow_w / flow_f inline as each cycle reverses! */
    uint32_t max_c_all = 1u, max_o_all = 1u;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tr->cycles[m].flow_f.cols > max_c_all) max_c_all = tr->cycles[m].flow_f.cols;
        if (tr->cycles[m].flow_w.cols > max_c_all) max_c_all = tr->cycles[m].flow_w.cols;
        if (tr->cycles[m].flow_f.rows > max_o_all) max_o_all = tr->cycles[m].flow_f.rows;
        if (tr->cycles[m].flow_w.rows > max_o_all) max_o_all = tr->cycles[m].flow_w.rows;
    }
    size_t scratch_fl = 8ULL * (size_t)max_d_fw;
    if (5ULL * (size_t)max_d_fw + (size_t)db > scratch_fl) scratch_fl = 5ULL * (size_t)max_d_fw + (size_t)db;
    if (3ULL * (size_t)dk > scratch_fl)                    scratch_fl = 3ULL * (size_t)dk;
    float* cayley_scratch = (float*)malloc(scratch_fl * sizeof(float));
    float* cond_buf       = (float*)malloc((size_t)T_pulsos * (size_t)max_c_all * sizeof(float));
    float* dgen_buf       = (float*)malloc((size_t)T_pulsos * (size_t)max_o_all * sizeof(float));
    float* gen_out        = (float*)malloc((size_t)T_pulsos * (size_t)max_o_all * sizeof(float));
    float* dcond          = (float*)malloc((size_t)T_pulsos * (size_t)max_c_all * sizeof(float));
    float* u_tot          = (float*)malloc((size_t)max_r_tot * (size_t)max_d_fw * sizeof(float));
    float* v_tot          = (float*)malloc((size_t)max_r_tot * (size_t)max_d_fw * sizeof(float));
    float* gu_tot         = (float*)malloc((size_t)max_r_tot * (size_t)max_d_fw * sizeof(float));
    float* gv_tot         = (float*)malloc((size_t)max_r_tot * (size_t)max_d_fw * sizeof(float));
    if (!cayley_scratch || !cond_buf || !dgen_buf || !gen_out || !dcond ||
        !u_tot || !v_tot || !gu_tot || !gv_tot) {
        free(cayley_scratch); free(cond_buf); free(dgen_buf); free(gen_out); free(dcond);
        free(u_tot); free(v_tot); free(gu_tot); free(gv_tot);
        free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
        free(act_idx);
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (int mi = (int)M - 1; mi >= 0; --mi) {
        uint32_t m = (uint32_t)mi;
        ScarLeanCycleState* cs = &tr->cycles[m];
        float min_theta = (m == 0u) ? tr->cfg.s1_g0_theta : tr->cfg.s2_surprise_theta;
        uint32_t m_act = 0u;
        for (uint32_t p = 0u; p < T_pulsos; ++p) {
            if (pulse_surprise[p] >= min_theta) act_idx[m_act++] = p;
        }
        if (m_act == 0u) continue;

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        uint32_t in_ff = cs->flow_f.cols, out_ff = cs->flow_f.rows;
        uint32_t in_fw = cs->flow_w.cols, out_fw = cs->flow_w.rows;

        /* 6a. Reverse FLOW_W + MOS_W (hf_p is still at post-FLOW_F value hf^{(m+1)}!) */
        memset(cond_buf, 0, (size_t)m_act * (size_t)in_fw * sizeof(float));
        memset(dgen_buf, 0, (size_t)m_act * (size_t)out_fw * sizeof(float));
        memset(gen_out,  0, (size_t)m_act * (size_t)out_fw * sizeof(float));
        memset(dcond,    0, (size_t)m_act * (size_t)in_fw * sizeof(float));

        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* cr = cond_buf + (size_t)a * in_fw;
            memcpy(cr,           hf_p + (size_t)p * df, df * sizeof(float));
            memcpy(cr + df,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(cr + df + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cs->flow_w.codes_u8, cs->flow_w.shells_u16, cs->flow_w.tern_a, cs->flow_w.tern_b,
            signs_in, cs->flow_w.desc_e8->tau_base, cs->flow_w.desc_e8->gamma_scar,
            gen_out, (int)m_act, (int)out_fw, (int)in_fw, (int)cs->flow_w.rank
        );

        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* gr = gen_out + (size_t)a * out_fw;
            float* dgr      = dgen_buf + (size_t)a * out_fw;
            int r_cur = 0;
            if (scar_op_is_active(cs->flow_w.desc_e8->tau_base, cs->flow_w.rank, cs->flow_w.desc_e8->gamma_scar)) {
                for (uint32_t r = 0u; r < rb; ++r) {
                    scar_unit_row_2e_f32(gr + (size_t)r * dw, u_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(gr + (size_t)(rb + r) * dw, v_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int best_e[SCAR_MOS_MAX_TOPK]; float best_g[SCAR_MOS_MAX_TOPK];
            int r_mos = scar_lean_mos_fwd_factors(
                &cs->mos_w, tk, hf_p + (size_t)p * df, cond_buf + (size_t)a * in_fw,
                (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * dw, v_tot + (size_t)r_cur * dw, best_e, best_g
            );
            if (r_cur + r_mos > 0) {
                scar_lean_cayley_adjoint_1step(
                    hw_p + (size_t)p * dw, ghw_p + (size_t)p * dw,
                    u_tot, v_tot, (int)dw, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT,
                    gu_tot, gv_tot, cayley_scratch
                );
                for (int r = 0; r < r_cur; ++r) {
                    scar_unit_row_bwd_2e_f32(gr + (size_t)r * dw, u_tot + (size_t)r * dw, gu_tot + (size_t)r * dw, dgr + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_bwd_2e_f32(gr + (size_t)((int)rb + r) * dw, v_tot + (size_t)r * dw, gv_tot + (size_t)r * dw, dgr + (size_t)((int)rb + r) * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                }
                if (r_mos > 0) {
                    float* g_cond_ab = cayley_scratch + 4u * max_d_fw;
                    memset(g_cond_ab, 0, (df + db) * sizeof(float));
                    scar_lean_mos_bwd_factors(
                        &cs->mos_w, best_e, best_g,
                        hf_p + (size_t)p * df, cond_buf + (size_t)a * in_fw,
                        (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                        gu_tot + (size_t)r_cur * dw, gv_tot + (size_t)r_cur * dw,
                        ghf_p + (size_t)p * df, g_cond_ab, cayley_scratch
                    );
                    scar_simd_axpy_f32(1.0f, g_cond_ab,      ghf_p + (size_t)p * df, (int)df);
                    scar_simd_axpy_f32(1.0f, g_cond_ab + df, gbus_p + (size_t)p * db, (int)db);
                }
            }
        }
        scar_lean_e8_ternary_input_bwd(&cs->flow_w, signs_in, dgen_buf, (int)m_act, dcond);
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* dc = dcond + (size_t)a * in_fw;
            scar_simd_axpy_f32(1.0f, dc,      ghf_p + (size_t)p * df, (int)df);
            scar_simd_axpy_f32(1.0f, dc + df, gbus_p + (size_t)p * db, (int)db);
        }
        scar_lean_l8_update_e8_op(
            &cs->flow_w, signs_in, cond_buf, dgen_buf, (int)m_act,
            lr_e8, step_seed ^ (0x300ULL + (uint64_t)m * 17ULL),
            &met.e8_cell_transitions, &met.ternary_flips, &grad_sq_sum
        );

        /* 6b. Reverse FLOW_F + MOS_F using reconstructed hw_p^{(m)}! */
        memset(cond_buf, 0, (size_t)m_act * (size_t)in_ff * sizeof(float));
        memset(dgen_buf, 0, (size_t)m_act * (size_t)out_ff * sizeof(float));
        memset(gen_out,  0, (size_t)m_act * (size_t)out_ff * sizeof(float));
        memset(dcond,    0, (size_t)m_act * (size_t)in_ff * sizeof(float));

        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* cr = cond_buf + (size_t)a * in_ff;
            memcpy(cr,           hw_p + (size_t)p * dw, dw * sizeof(float));
            memcpy(cr + dw,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(cr + dw + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cs->flow_f.codes_u8, cs->flow_f.shells_u16, cs->flow_f.tern_a, cs->flow_f.tern_b,
            signs_in, cs->flow_f.desc_e8->tau_base, cs->flow_f.desc_e8->gamma_scar,
            gen_out, (int)m_act, (int)out_ff, (int)in_ff, (int)cs->flow_f.rank
        );

        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* gr = gen_out + (size_t)a * out_ff;
            float* dgr      = dgen_buf + (size_t)a * out_ff;
            int r_cur = 0;
            if (scar_op_is_active(cs->flow_f.desc_e8->tau_base, cs->flow_f.rank, cs->flow_f.desc_e8->gamma_scar)) {
                for (uint32_t r = 0u; r < rb; ++r) {
                    scar_unit_row_2e_f32(gr + (size_t)r * df, u_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(gr + (size_t)(rb + r) * df, v_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int best_e[SCAR_MOS_MAX_TOPK]; float best_g[SCAR_MOS_MAX_TOPK];
            int r_mos = scar_lean_mos_fwd_factors(
                &cs->mos_f, tk, hw_p + (size_t)p * dw, cond_buf + (size_t)a * in_ff,
                (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * df, v_tot + (size_t)r_cur * df, best_e, best_g
            );
            if (r_cur + r_mos > 0) {
                scar_lean_cayley_adjoint_1step(
                    hf_p + (size_t)p * df, ghf_p + (size_t)p * df,
                    u_tot, v_tot, (int)df, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT,
                    gu_tot, gv_tot, cayley_scratch
                );
                for (int r = 0; r < r_cur; ++r) {
                    scar_unit_row_bwd_2e_f32(gr + (size_t)r * df, u_tot + (size_t)r * df, gu_tot + (size_t)r * df, dgr + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_bwd_2e_f32(gr + (size_t)((int)rb + r) * df, v_tot + (size_t)r * df, gv_tot + (size_t)r * df, dgr + (size_t)((int)rb + r) * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                }
                if (r_mos > 0) {
                    float* g_cond_ab = cayley_scratch + 4u * max_d_fw;
                    memset(g_cond_ab, 0, (dw + db) * sizeof(float));
                    scar_lean_mos_bwd_factors(
                        &cs->mos_f, best_e, best_g,
                        hw_p + (size_t)p * dw, cond_buf + (size_t)a * in_ff,
                        (tr->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                        gu_tot + (size_t)r_cur * df, gv_tot + (size_t)r_cur * df,
                        ghw_p + (size_t)p * dw, g_cond_ab, cayley_scratch
                    );
                    scar_simd_axpy_f32(1.0f, g_cond_ab,      ghw_p + (size_t)p * dw, (int)dw);
                    scar_simd_axpy_f32(1.0f, g_cond_ab + dw, gbus_p + (size_t)p * db, (int)db);
                }
            }
        }
        scar_lean_e8_ternary_input_bwd(&cs->flow_f, signs_in, dgen_buf, (int)m_act, dcond);
        for (uint32_t a = 0u; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* dc = dcond + (size_t)a * in_ff;
            scar_simd_axpy_f32(1.0f, dc,      ghw_p + (size_t)p * dw, (int)dw);
            scar_simd_axpy_f32(1.0f, dc + dw, gbus_p + (size_t)p * db, (int)db);
        }
        scar_lean_l8_update_e8_op(
            &cs->flow_f, signs_in, cond_buf, dgen_buf, (int)m_act,
            lr_e8, step_seed ^ (0x200ULL + (uint64_t)m * 17ULL),
            &met.e8_cell_transitions, &met.ternary_flips, &grad_sq_sum
        );
    }
    free(cond_buf); free(dgen_buf); free(gen_out); free(dcond);
    free(u_tot); free(v_tot); free(gu_tot); free(gv_tot);

    /* 6c. Undo Block-64 planar SO(2) ProperTime rotation (-ang) on BOTH hf_p and ghf_p when enabled! */
    if (tr->cfg.enable_proper_time_phase != 0u) {
        for (uint32_t p = 0u; p < T_pulsos; ++p) {
            float prop_t = pulse_prop_t[p];
            scar_proper_time_so2_rotate_block64_f32(hf_p  + (size_t)p * df, df, -prop_t);
            scar_proper_time_so2_rotate_block64_f32(ghf_p + (size_t)p * df, df, -prop_t);
        }
    }

    /* Verify exact O(1) symplectic inversion error against pre-flow (hf_p_pre_flow, hw_p_pre_flow) */
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        for (uint32_t d = 0u; d < df; ++d) {
            float diff = fabsf(hf_p[(size_t)p * df + d] - hf_p_pre_flow[(size_t)p * df + d]);
            if (diff > met.max_norm_err) met.max_norm_err = diff;
        }
        for (uint32_t d = 0u; d < dw; ++d) {
            float diff = fabsf(hw_p[(size_t)p * dw + d] - hw_p_pre_flow[(size_t)p * dw + d]);
            if (diff > met.max_norm_err) met.max_norm_err = diff;
        }
    }

    /* ------------------------------------------------------------------------
     * Stage L7: Exact Reverse Chunkwise WY + BUS_QKV_E8 Pullback + Cached Reflex
     *           + wave_lags Scatter into byte_form_poles / byte_world_poles
     * ------------------------------------------------------------------------ */
    float* dy_wy    = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* dq_all   = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float* dk_all   = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float* dv_all   = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* dbet_all = (float*)calloc((size_t)T_pulsos * G, sizeof(float));
    float* gy_qkv   = (float*)calloc((size_t)T_pulsos * out_qkv, sizeof(float));
    float* gx_qkv   = (float*)calloc((size_t)T_pulsos * in_qkv, sizeof(float));

    float* w_hist_chunk = (float*)malloc((size_t)(c_sz + 1u) * d_sub * dk * sizeof(float));
    float* dw_next      = (float*)malloc((size_t)d_sub * dk * sizeof(float));
    float* dw_post      = (float*)malloc((size_t)d_sub * dk * sizeof(float));
    float* wk_chunk     = (float*)malloc((size_t)c_sz * d_sub * sizeof(float));
    float* u_chunk      = (float*)malloc((size_t)c_sz * d_sub * sizeof(float));
    if (!dy_wy || !dq_all || !dk_all || !dv_all || !dbet_all || !gy_qkv || !gx_qkv ||
        !w_hist_chunk || !dw_next || !dw_post || !wk_chunk || !u_chunk) {
        free(dy_wy); free(dq_all); free(dk_all); free(dv_all); free(dbet_all); free(gy_qkv); free(gx_qkv);
        free(w_hist_chunk); free(dw_next); free(dw_post); free(wk_chunk); free(u_chunk);
        free(cayley_scratch);
        free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
        free(act_idx);
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    /* 7a. Pullback zero-preserving bus saturation -> dy_wy + Reverse Chunkwise WY */
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        const float* gbp = gbus_p + (size_t)p * db;
        const float* bp  = bus_p + (size_t)p * db;
        float* dy_p      = dy_wy + (size_t)p * db;
        scar_zero_preserving_sat_bwd_f32(NULL, (double)bus_sat_scale[p], bp, gbp, dy_p, db);
        double gh13 = (double)tr->grad_hscalars[SCAR_HS_TIER_WY];
        for (uint32_t d = 0u; d < db; ++d) {
            float g_rv = dy_p[d];
            gh13 += (double)g_rv * (double)scar_sanitize_f32(wy_out[(size_t)p * db + d]);
            dy_p[d] = scar_sanitize_f32(tier_w0 * g_rv);
        }
        tr->grad_hscalars[SCAR_HS_TIER_WY] = scar_clamp_f64_to_f32(gh13);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t p0 = pulse_offsets[b];
        uint32_t p1 = pulse_offsets[b + 1u];
        uint32_t len_b = (p1 > p0) ? (p1 - p0) : 0u;
        uint32_t n_b_chunks = (len_b + c_sz - 1u) / c_sz;

        /* Strictly O(1)-in-T 12-slot 2-level sqrt(N_chunks) checkpointing (matching Titan B2B CUDA Chunkwise WY) */
        const size_t mat_sz = (size_t)d_sub * (size_t)dk;
        float* w_cur_bg = w_ckpt_12;
        float* ckpts    = w_ckpt_12 + mat_sz;
        const uint32_t avail_ckpt = kWyCkptSlotsO1 - 1u; /* 11 slots */
        const uint32_t k_macro    = avail_ckpt / 2u;     /* 5 macro slots */
        uint32_t seg_len          = (n_b_chunks > 0u) ? ((n_b_chunks + k_macro - 1u) / k_macro) : 1u;
        if (seg_len < 1u) seg_len = 1u;
        uint32_t n_macro          = (n_b_chunks > 0u) ? ((n_b_chunks + seg_len - 1u) / seg_len) : 0u;
        uint32_t k_local          = avail_ckpt - n_macro;

        for (uint32_t g = 0u; g < G; ++g) {
            memset(dw_next, 0, mat_sz * sizeof(float));
            if (n_b_chunks == 0u) continue;
            const float* w_init_bg = w_init_all + ((size_t)b * db + (size_t)g * d_sub) * dk;
            memcpy(w_cur_bg, w_init_bg, mat_sz * sizeof(float));

            /* Level 1: Record macro-checkpoints at chunk indices m * seg_len */
            for (uint32_t c_idx = 0u; c_idx < n_b_chunks; ++c_idx) {
                if ((c_idx % seg_len) == 0u) {
                    uint32_t m_slot = c_idx / seg_len;
                    if (m_slot < n_macro) {
                        memcpy(ckpts + (size_t)m_slot * mat_sz, w_cur_bg, mat_sz * sizeof(float));
                    }
                }
                if (c_idx + 1u < n_b_chunks) {
                    uint32_t pc = p0 + c_idx * c_sz;
                    uint32_t clen = p1 - pc;
                    if (clen > c_sz) clen = c_sz;
                    scar_lean_wy_advance_chunk_f32(
                        w_cur_bg, NULL, k_all, v_all, bet_all, NULL,
                        pc, clen, db, dk, G, d_sub, g
                    );
                }
            }

            /* Level 2: Reverse sweep over macro segments m_seg = n_macro - 1 .. 0 */
            for (int m_seg = (int)n_macro - 1; m_seg >= 0; --m_seg) {
                uint32_t c_start = (uint32_t)m_seg * seg_len;
                uint32_t c_end   = c_start + seg_len;
                if (c_end > n_b_chunks) c_end = n_b_chunks;
                uint32_t seg_cnt = c_end - c_start;
                int cached_local = (k_local >= seg_cnt) ? 1 : 0;

                if (cached_local) {
                    memcpy(w_cur_bg, ckpts + (size_t)m_seg * mat_sz, mat_sz * sizeof(float));
                    for (uint32_t off = 0u; off < seg_cnt; ++off) {
                        memcpy(ckpts + (size_t)(n_macro + off) * mat_sz, w_cur_bg, mat_sz * sizeof(float));
                        if (off + 1u < seg_cnt) {
                            uint32_t pc = p0 + (c_start + off) * c_sz;
                            uint32_t clen = p1 - pc;
                            if (clen > c_sz) clen = c_sz;
                            scar_lean_wy_advance_chunk_f32(
                                w_cur_bg, NULL, k_all, v_all, bet_all, NULL,
                                pc, clen, db, dk, G, d_sub, g
                            );
                        }
                    }
                }

                for (int off = (int)seg_cnt - 1; off >= 0; --off) {
                    uint32_t ci   = c_start + (uint32_t)off;
                    uint32_t pc   = p0 + ci * c_sz;
                    uint32_t clen = p1 - pc;
                    if (clen > c_sz) clen = c_sz;

                    if (cached_local) {
                        memcpy(w_hist_chunk, ckpts + (size_t)(n_macro + (uint32_t)off) * mat_sz, mat_sz * sizeof(float));
                    } else {
                        memcpy(w_cur_bg, ckpts + (size_t)m_seg * mat_sz, mat_sz * sizeof(float));
                        for (uint32_t r_off = 0u; r_off < (uint32_t)off; ++r_off) {
                            uint32_t rpc   = p0 + (c_start + r_off) * c_sz;
                            uint32_t rclen = p1 - rpc;
                            if (rclen > c_sz) rclen = c_sz;
                            scar_lean_wy_advance_chunk_f32(
                                w_cur_bg, NULL, k_all, v_all, bet_all, NULL,
                                rpc, rclen, db, dk, G, d_sub, g
                            );
                        }
                        memcpy(w_hist_chunk, w_cur_bg, mat_sz * sizeof(float));
                    }

                for (uint32_t c = 0u; c < clen; ++c) {
                    uint32_t p = pc + c;
                    const float* kc = k_all + (size_t)p * dk;
                    const float* vc = v_all + (size_t)p * db;
                    float bet_c = bet_all[(size_t)p * G + g];
                    float gam_c = scar_core_wy_gamma_g_f32(bet_c, g, G);
                    const float* w_cur = w_hist_chunk + (size_t)c * d_sub * dk;
                    float* w_nxt       = w_hist_chunk + (size_t)(c + 1u) * d_sub * dk;

                    for (uint32_t s = 0u; s < d_sub; ++s) {
                        uint32_t d_ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                        const float* wr = w_cur + (size_t)s * dk;
                        float* wn       = w_nxt + (size_t)s * dk;
                        float wk = scar_sanitize_f32(scar_simd_dot_f32(wr, kc, (int)dk));
                        float us = scar_sanitize_f32(bet_c * scar_sanitize_f32(vc[d_ch] - gam_c * wk));
                        wk_chunk[(size_t)c * d_sub + s] = wk;
                        u_chunk[(size_t)c * d_sub + s]  = us;
                        for (uint32_t d = 0u; d < dk; ++d) {
                            wn[d] = scar_sanitize_f32(gam_c * wr[d] + us * kc[d]);
                        }
                    }
                }

                for (int c = (int)clen - 1; c >= 0; --c) {
                    uint32_t p = pc + (uint32_t)c;
                    const float* qc = q_all + (size_t)p * dk;
                    const float* kc = k_all + (size_t)p * dk;
                    const float* vc = v_all + (size_t)p * db;
                    const float* dyc = dy_wy + (size_t)p * db;
                    float* dqc = dq_all + (size_t)p * dk;
                    float* dkc = dk_all + (size_t)p * dk;
                    float* dvc = dv_all + (size_t)p * db;

                    float bet_c = bet_all[(size_t)p * G + g];
                    float slope_g = scar_core_wy_decay_slope_g_f32(g, G);
                    float gam_c = scar_core_wy_gamma_g_f32(bet_c, g, G);
                    float raw_gm_c = 1.0f - slope_g * bet_c;
                    float dgam_dbet = (raw_gm_c > SCAR_WY_GAMMA_MIN_F32 && raw_gm_c <= SCAR_WY_GAMMA_MAX_F32) ? -slope_g : 0.0f;

                    const float* w_cur = w_hist_chunk + (size_t)c * d_sub * dk;
                    const float* w_nxt = w_hist_chunk + (size_t)(c + 1) * d_sub * dk;

                    double dgam_acc = 0.0;
                    double dbet_acc = 0.0;

                    for (uint32_t s = 0u; s < d_sub; ++s) {
                        uint32_t d_ch = scar_wy_bus_channel(db, G, d_sub, g, s);
                        float dys = scar_sanitize_f32(dyc[d_ch]);
                        const float* wn = w_nxt + (size_t)s * dk;
                        const float* wr = w_cur + (size_t)s * dk;
                        float* dwp      = dw_post + (size_t)s * dk;
                        float* dwn      = dw_next + (size_t)s * dk;

                        if (dys != 0.0f) {
                            scar_simd_axpy_f32(dys, wn, dqc, (int)dk);
                            for (uint32_t d = 0u; d < dk; ++d) dqc[d] = scar_sanitize_f32(dqc[d]);
                        }
                        for (uint32_t d = 0u; d < dk; ++d) {
                            dwp[d] = scar_sanitize_f32(dwn[d] + scar_sanitize_f32(dys * qc[d]));
                        }

                        float du_s = scar_sanitize_f32(scar_simd_dot_f32(dwp, kc, (int)dk));
                        float u_s  = u_chunk[(size_t)c * d_sub + s];
                        float wk_s = wk_chunk[(size_t)c * d_sub + s];
                        if (u_s != 0.0f) {
                            scar_simd_axpy_f32(u_s, dwp, dkc, (int)dk);
                            for (uint32_t d = 0u; d < dk; ++d) dkc[d] = scar_sanitize_f32(dkc[d]);
                        }
                        dgam_acc += (double)scar_sanitize_f32(scar_simd_dot_f32(dwp, wr, (int)dk));

                        dvc[d_ch] = scar_sanitize_f32(bet_c * du_s);
                        float dwk_s = scar_sanitize_f32(-bet_c * gam_c * du_s);
                        dbet_acc += (double)du_s * (double)scar_sanitize_f32(vc[d_ch] - gam_c * wk_s);
                        dgam_acc -= (double)bet_c * (double)du_s * (double)wk_s;

                        if (dwk_s != 0.0f) {
                            scar_simd_axpy_f32(dwk_s, wr, dkc, (int)dk);
                            for (uint32_t d = 0u; d < dk; ++d) dkc[d] = scar_sanitize_f32(dkc[d]);
                        }
                        for (uint32_t d = 0u; d < dk; ++d) {
                            dwn[d] = scar_sanitize_f32(gam_c * dwp[d] + scar_sanitize_f32(dwk_s * kc[d]));
                        }
                    }

                    dbet_all[(size_t)p * G + g] = scar_sanitize_f32((float)(dbet_acc + dgam_acc * (double)dgam_dbet));
                }
                }
            }
        }

        /* 7b. Reverse 1-hop k_prev + Q/K/V/beta projections -> gy_qkv */
        float* dk_prev_carry = cayley_scratch;
        float* dk_mix_tmp    = cayley_scratch + dk;
        float* dk_clean_tmp  = cayley_scratch + 2u * dk;
        memset(dk_prev_carry, 0, dk * sizeof(float));

        for (int pi = (int)p1 - 1; pi >= (int)p0; --pi) {
            uint32_t p = (uint32_t)pi;
            const float* yrow = y_qkv + (size_t)p * out_qkv;
            float* gy = gy_qkv + (size_t)p * out_qkv;

            scar_unit_row_bwd_2e_f32(yrow, q_all + (size_t)p * dk, dq_all + (size_t)p * dk, gy, (int)dk, SCAR_UNIT_NORM_EPS_F32);

            if (k_had_prev[p]) {
                scar_unit_row_bwd_2e_f32(k_mix_all + (size_t)p * dk, k_all + (size_t)p * dk, dk_all + (size_t)p * dk, dk_mix_tmp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
                for (uint32_t d = 0u; d < dk; ++d) {
                    dk_clean_tmp[d] = dk_prev_carry[d] + SCAR_KEY_1HOP_CUR_W_F32 * dk_mix_tmp[d];
                }
                memset(dk_prev_carry, 0, dk * sizeof(float));
                scar_lean_add_rolled64_bwd(dk_prev_carry, dk_mix_tmp, dk, (int)SCAR_KEY_1HOP_ROLL_SHIFT, SCAR_KEY_1HOP_PREV_W_F32);
            } else {
                for (uint32_t d = 0u; d < dk; ++d) {
                    dk_clean_tmp[d] = dk_prev_carry[d] + dk_all[(size_t)p * dk + d];
                }
                memset(dk_prev_carry, 0, dk * sizeof(float));
            }
            scar_unit_row_bwd_2e_f32(yrow + dk, k_clean_all + (size_t)p * dk, dk_clean_tmp, gy + dk, (int)dk, SCAR_UNIT_NORM_EPS_F32);

            const float* v_raw = yrow + 2u * dk;
            const float* vp    = v_all + (size_t)p * db;
            const float* dvp   = dv_all + (size_t)p * db;
            scar_zero_preserving_sat_bwd_f32(v_raw, 0.0, vp, dvp, gy + 2u * dk, db);

            const float* b_raw = yrow + 2u * dk + db;
            double surp_d = (double)scar_core_clamp_unit_f32(pulse_surprise[p]);
            for (uint32_t g = 0u; g < G; ++g) {
                double br_d = (double)scar_sanitize_f32(b_raw[g]);
                double d1   = 1.0 + br_d * br_d;
                double dsig = (0.5 * (double)SCAR_WY_BETA_SPAN_F32) / (d1 * sqrt(d1));
                double gb   = (double)scar_sanitize_f32(dbet_all[(size_t)p * G + g]) * surp_d * dsig;
                gy[2u * dk + db + g] = scar_clamp_f64_to_f32(gb);
            }
        }
    }

    /* 7c. Pullback BUS_QKV_E8 -> gx_qkv -> (ghf_p, ghw_p) */
    scar_lean_e8_ternary_input_bwd(&tr->bus_qkv, signs_in, gy_qkv, (int)T_pulsos, gx_qkv);
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        const float* gxp = gx_qkv + (size_t)p * in_qkv;
        scar_simd_axpy_f32(1.0f, gxp,      ghf_p + (size_t)p * df, (int)df);
        scar_simd_axpy_f32(1.0f, gxp + df, ghw_p + (size_t)p * dw, (int)dw);
    }

    /* 7d. Pullback F2 compaction + analytical GoldenSlice adjoint -> (ghf_raw, ghw_raw, g_golden) */
    float*  g_pf_un  = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float*  g_pw_un  = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    double* g_golden = (tr->golden_u_lang != NULL) ? (double*)calloc((size_t)(2u * SCAR_GOLDEN_SLICE_ROWS) * (size_t)dw, sizeof(double)) : NULL;
    if (!g_pf_un || !g_pw_un || (tr->golden_u_lang != NULL && !g_golden)) {
        free(g_pf_un); free(g_pw_un); free(g_golden);
        free(dy_wy); free(dq_all); free(dk_all); free(dv_all); free(dbet_all); free(gy_qkv); free(gx_qkv);
        free(w_hist_chunk); free(dw_next); free(dw_post); free(wk_chunk); free(u_chunk);
        free(cayley_scratch);
        free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
        free(act_idx);
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        scar_unit_row_bwd_2e_f32(pf_unnorm + (size_t)p * df, hf_p_pre_flow + (size_t)p * df, ghf_p + (size_t)p * df, g_pf_un + (size_t)p * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
        float* g_gs_tmp = cayley_scratch;
        scar_unit_row_bwd_2e_f32(hw_gs_unnorm + (size_t)p * dw, hw_p_pre_flow + (size_t)p * dw, ghw_p + (size_t)p * dw, g_gs_tmp, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        if (tr->golden_u_lang != NULL) {
            const float* hw_raw_p = hw_p_raw + (size_t)p * dw;
            float proj8[SCAR_GOLDEN_SLICE_ROWS];
            float proj_h8[SCAR_GOLDEN_SLICE_ROWS];
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                const float* ul = tr->golden_u_lang + (size_t)l * dw;
                proj8[l]   = scar_simd_dot_f32(g_gs_tmp, ul, (int)dw);
                proj_h8[l] = scar_simd_dot_f32(hw_raw_p, ul, (int)dw);
            }
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                double a_h = (double)scar_sanitize_f32(proj_h8[l]);
                double a_g = (double)scar_sanitize_f32(proj8[l]);
                double* gl = g_golden + (size_t)l * dw;
                for (uint32_t d = 0u; d < dw; ++d) {
                    double gd = (double)scar_sanitize_f32(g_gs_tmp[d]);
                    double hd = (double)scar_sanitize_f32(hw_raw_p[d]);
                    gl[d] += -a_h * gd - a_g * hd;
                }
            }
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                scar_simd_axpy_f32(-proj8[l], tr->golden_u_lang + (size_t)l * dw, g_gs_tmp, (int)dw);
            }
        }
        scar_unit_row_bwd_2e_f32(pw_unnorm + (size_t)p * dw, hw_p_raw + (size_t)p * dw, g_gs_tmp, g_pw_un + (size_t)p * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        float* cf_carry = cayley_scratch;
        float* cw_carry = cayley_scratch + df;
        memset(cf_carry, 0, df * sizeof(float));
        memset(cw_carry, 0, dw * sizeof(float));
        for (int ti = (int)T - 1; ti >= 0; --ti) {
            size_t bt = (size_t)b * T + (size_t)ti;
            uint32_t p = byte_to_pulse[bt];
            if ((uint32_t)ti + 1u == T || byte_to_pulse[bt + 1u] != p) {
                memcpy(cf_carry, g_pf_un + (size_t)p * df, df * sizeof(float));
                memcpy(cw_carry, g_pw_un + (size_t)p * dw, dw * sizeof(float));
            }
            scar_simd_axpy_f32(1.0f, cf_carry, ghf_raw + bt * df, (int)df);
            scar_simd_axpy_f32(1.0f, cw_carry, ghw_raw + bt * dw, (int)dw);
            if (!is_break_bt[bt]) {
                for (uint32_t d = 0u; d < df; ++d) cf_carry[d] *= SCAR_F2_POOL_DECAY_F32;
                for (uint32_t d = 0u; d < dw; ++d) cw_carry[d] *= SCAR_F2_POOL_DECAY_F32;
            }
        }
    }
    free(g_pf_un); free(g_pw_un);

    /* 7e. Cached Tsallis-1.5 Reflex Sensor Update (0 recomputation!) */
    uint32_t ref_cnt = 0u;
    for (size_t bt = 0u; bt < BT; ++bt) {
        if (r_valid_cache[bt]) ++ref_cnt;
    }
    double ref_loss_sum = 0.0;
    if (ref_cnt > 0u) {
        float inv_ref = 1.0f / (float)ref_cnt;
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t t = 0u; t < T; ++t) {
                size_t bt = (size_t)b * T + t;
                if (!r_valid_cache[bt]) continue;
                uint8_t tok_t = batch_bytes[bt] % V;
                const float* r_sc = r_scores_cache + bt * V;
                const float* p_rf = p_ref_cache + bt * V;
                const float* hf_prev = (t > 0u) ? (hf_raw + (bt - 1u) * df) : (hf_hist_tail + (size_t)b * df);

                ref_loss_sum += (double)scar_lean_tsallis15_fy_loss(r_sc, p_rf, r_lam_cache[bt], V, tok_t);

                float* g_hf_prev = (t > 0u) ? (ghf_raw + (bt - 1u) * df) : NULL;
                for (uint32_t v = 0u; v < V; ++v) {
                    float gr = SCAR_REFLEX_LOSS_WEIGHT_F32 * inv_ref * (p_rf[v] - ((v == tok_t) ? 1.0f : 0.0f));
                    if (gr == 0.0f) continue;
                    const float* rp_v = tr->reflex_poles.poles + (size_t)v * df;
                    tr->grad_hscalars[SCAR_HS_REFLEX_TEMP] += gr * (r_sc[v] / fmaxf(reflex_temp, 1e-6f));
                    scar_simd_axpy_f32(gr * reflex_temp, hf_prev, tr->reflex_poles.grad + (size_t)v * df, (int)df);
                    if (g_hf_prev != NULL) {
                        scar_simd_axpy_f32(gr * reflex_temp, rp_v, g_hf_prev, (int)df);
                    }
                }
            }
        }
        met.loss_reflex = (float)(ref_loss_sum / (double)ref_cnt);
    }

    met.loss_total = met.loss_tsallis_cap + SCAR_REFLEX_LOSS_WEIGHT_F32 * met.loss_reflex + met.loss_vacuum_0x00 + 0.10f * met.loss_point_flow_3d;
    if (!scar_isfinite_f32(met.loss_total)) met.nan_inf_count += 1u;

    /* 7f. Scatter (ghf_raw, ghw_raw) through wave_lags, run-length, morpheme_span -> byte poles */
    float* g_acc_f  = cayley_scratch;
    float* g_hw_comb = cayley_scratch + max_d_fw;
    float* g_acc_w  = cayley_scratch + 2u * max_d_fw;
    float* g_ms_u   = cayley_scratch + 3u * max_d_fw;
    float* g_ms_raw = cayley_scratch + 4u * max_d_fw;
    float* hw_comb_tmp = cayley_scratch + 5u * max_d_fw;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint8_t* recent = saved_recent + (size_t)b * (size_t)SCAR_RECENT_BYTES_CAP;
        uint32_t rlen         = saved_rlen[b];
        const uint8_t* seq    = batch_bytes + (size_t)b * T;

        for (uint32_t t = 0u; t < T; ++t) {
            size_t bt = (size_t)b * T + t;
            int ti = (int)t;
            uint8_t tok_t = seq[t] % V;

            scar_unit_row_bwd_2e_f32(acc_f_bt + bt * df, hf_raw + bt * df, ghf_raw + bt * df, g_acc_f, (int)df, SCAR_UNIT_NORM_EPS_F32);

            const float* hw_pre = hw_pre_bt + bt * dw;
            const float* ms_u   = m_span_u_bt + bt * dw;
            for (uint32_t d = 0u; d < dw; ++d) {
                hw_comb_tmp[d] = hw_pre[d] + SCAR_MORPHEME_MIX_W_F32 * ms_u[d];
            }
            scar_unit_row_bwd_2e_f32(hw_comb_tmp, hw_raw + bt * dw, ghw_raw + bt * dw, g_hw_comb, (int)dw, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_bwd_2e_f32(acc_w_bt + bt * dw, hw_pre, g_hw_comb, g_acc_w, (int)dw, SCAR_UNIT_NORM_EPS_F32);
            for (uint32_t d = 0u; d < dw; ++d) g_ms_u[d] = SCAR_MORPHEME_MIX_W_F32 * g_hw_comb[d];
            scar_unit_row_bwd_2e_f32(m_span_raw_bt + bt * dw, ms_u, g_ms_u, g_ms_raw, (int)dw, SCAR_UNIT_NORM_EPS_F32);

            for (uint32_t k = 0u; k < SCAR_WAVE_NUM_TAPS; ++k) {
                int cb = scar_causal_byte_at(recent, rlen, seq, ti - wave_lags[k]);
                if (cb >= 0) {
                    uint8_t lk = (uint8_t)cb % V;
                    const float* pf_lk = tr->byte_form_poles.poles  + (size_t)lk * df;
                    const float* pw_lk = tr->byte_world_poles.poles + (size_t)lk * dw;
                    uint32_t sh = (k * SCAR_WAVE_ROLL_STRIDE) & 63u;
                    float g_ng = 0.0f;
                    for (uint32_t base_c = 0u; base_c < df; base_c += 64u) {
                        for (uint32_t d = 0u; d < 64u; ++d) {
                            g_ng += g_acc_f[base_c + d] * pf_lk[scar_core_rolled64_src_col(base_c + d, sh)];
                        }
                    }
                    for (uint32_t base_c = 0u; base_c < dw; base_c += 64u) {
                        for (uint32_t d = 0u; d < 64u; ++d) {
                            g_ng += g_acc_w[base_c + d] * pw_lk[scar_core_rolled64_src_col(base_c + d, sh)];
                        }
                    }
                    tr->grad_hscalars[SCAR_HS_NGRAM_BASE + k] += g_ng;
                    scar_lean_add_rolled64_bwd(tr->byte_form_poles.grad  + (size_t)lk * df, g_acc_f, df, (int)(k * SCAR_WAVE_ROLL_STRIDE), ngram_w[k]);
                    scar_lean_add_rolled64_bwd(tr->byte_world_poles.grad + (size_t)lk * dw, g_acc_w, dw, (int)(k * SCAR_WAVE_ROLL_STRIDE), ngram_w[k]);
                }
            }

            if (scar_causal_byte_at(recent, rlen, seq, ti - 1) == (int)seq[t]) {
                scar_lean_add_rolled64_bwd(tr->byte_form_poles.grad  + (size_t)tok_t * df, g_acc_f, df, (int)SCAR_WAVE_REP1_SHIFT, SCAR_WAVE_REP1_W_F32);
                scar_lean_add_rolled64_bwd(tr->byte_world_poles.grad + (size_t)tok_t * dw, g_acc_w, dw, (int)SCAR_WAVE_REP1_SHIFT, SCAR_WAVE_REP1_W_F32);
                if (scar_causal_byte_at(recent, rlen, seq, ti - 2) == (int)seq[t]) {
                    scar_lean_add_rolled64_bwd(tr->byte_form_poles.grad  + (size_t)tok_t * df, g_acc_f, df, (int)SCAR_WAVE_REP2_SHIFT, SCAR_WAVE_REP2_W_F32);
                    scar_lean_add_rolled64_bwd(tr->byte_world_poles.grad + (size_t)tok_t * dw, g_acc_w, dw, (int)SCAR_WAVE_REP2_SHIFT, SCAR_WAVE_REP2_W_F32);
                    if (scar_causal_byte_at(recent, rlen, seq, ti - 3) == (int)seq[t]) {
                        scar_lean_add_rolled64_bwd(tr->byte_form_poles.grad  + (size_t)tok_t * df, g_acc_f, df, (int)SCAR_WAVE_REP3_SHIFT, SCAR_WAVE_REP3_W_F32);
                        scar_lean_add_rolled64_bwd(tr->byte_world_poles.grad + (size_t)tok_t * dw, g_acc_w, dw, (int)SCAR_WAVE_REP3_SHIFT, SCAR_WAVE_REP3_W_F32);
                    }
                }
            }

            float dec = 1.0f;
            for (uint32_t s = 0u; s < SCAR_MORPHEME_MAX_SPAN; ++s) {
                int cb = scar_causal_byte_at(recent, rlen, seq, ti - (int)s);
                if (cb < 0) break;
                uint8_t sb = (uint8_t)cb;
                if (s > 0u && scar_is_delimiter_byte(sb)) break;
                scar_lean_add_rolled64_bwd(tr->byte_world_poles.grad + (size_t)(sb % V) * dw, g_ms_raw, dw, (int)(s * SCAR_MORPHEME_ROLL_STRIDE), dec);
                dec *= SCAR_MORPHEME_DECAY_F32;
            }
        }
    }

    /* ------------------------------------------------------------------------
     * Stage L8: Pure Crystal Geodesic Updater (0 Vernier, 0 FP32 [O,I] Shadow!)
     * ------------------------------------------------------------------------ */
    uint32_t max_vec_dim = in_qkv;
    if (db > max_vec_dim) max_vec_dim = db;
    if (tr->has_point_3d && tr->point3d_vel.cols > max_vec_dim) max_vec_dim = tr->point3d_vel.cols;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tr->cycles[m].flow_f.cols > max_vec_dim) max_vec_dim = tr->cycles[m].flow_f.cols;
        if (tr->cycles[m].flow_w.cols > max_vec_dim) max_vec_dim = tr->cycles[m].flow_w.cols;
    }
    float* l8_scratch = (float*)malloc(2ULL * max_vec_dim * sizeof(float));
    if (!l8_scratch) {
        free(g_golden);
        free(cayley_scratch);
        free(act_idx);
        free(dy_wy); free(dq_all); free(dk_all); free(dv_all); free(dbet_all); free(gy_qkv); free(gx_qkv);
        free(w_hist_chunk); free(dw_next); free(dw_post); free(wk_chunk); free(u_chunk);
        free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
        free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
        free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d); free(w_init_all); free(w_ckpt_12);
        free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
        free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
        free(saved_recent); free(saved_rlen); free(hf_hist_tail);
        free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
        free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
        free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    /* 8a. Update BUS_QKV_E8 and per-cycle MoS banks directly in v9_img (flow_w/flow_f already updated inline!) */
    scar_lean_l8_update_e8_op(
        &tr->bus_qkv, signs_in, x_qkv, gy_qkv, (int)T_pulsos,
        lr_e8, step_seed ^ 0x100ULL, &met.e8_cell_transitions, &met.ternary_flips, &grad_sq_sum
    );
    for (uint32_t m = 0u; m < M; ++m) {
        scar_lean_l8_update_mos_state(
            &tr->cycles[m].mos_f, lr_e8, lr_pole, step_seed ^ (0x400ULL + (uint64_t)m * 31ULL),
            l8_scratch, &met.ternary_flips, &grad_sq_sum, &met.max_norm_err
        );
        scar_lean_l8_update_mos_state(
            &tr->cycles[m].mos_w, lr_e8, lr_pole, step_seed ^ (0x500ULL + (uint64_t)m * 31ULL),
            l8_scratch, &met.ternary_flips, &grad_sq_sum, &met.max_norm_err
        );
    }

    /* 8b. Update Unit-Sphere Poles via 2^E Riemannian Tangent Momentum + Sphere Exponential Retraction */
    scar_lean_l8_update_pole_state(&tr->byte_form_poles,   lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    scar_lean_l8_update_pole_state(&tr->byte_world_poles,  lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    scar_lean_l8_update_pole_state(&tr->reflex_poles,      lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    scar_lean_l8_update_pole_state(&tr->out_form_anchors,  lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    scar_lean_l8_update_pole_state(&tr->out_world_anchors, lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    scar_lean_l8_update_pole_state(&tr->out_bus_anchors,   lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    if (tr->has_point_3d) {
        scar_lean_l8_update_pole_state(&tr->point3d_poles, 0.5f * lr_pole, l8_scratch, &grad_sq_sum, &met.max_norm_err);
    }

    /* 8c. Update head_scalars safely in v9_img & sync E8 scales to live ScarCpuEngine */
    if (lr_pole > 0.0f) {
        for (uint32_t i = 0u; i < SCAR_HS_COUNT; ++i) {
            tr->head_scalars[i] = scar_head_scalar_step_f32(i, tr->head_scalars[i], tr->grad_hscalars[i], lr_pole);
        }
    }

    /* 8d. Analytical GoldenSlice Stiefel Tangent Update + 2-Pass FP64 MGS2 Orthonormalization (U U^T = I_8) */
    if (tr->golden_u_lang != NULL && g_golden != NULL) {
        double* u_gs = g_golden + (size_t)SCAR_GOLDEN_SLICE_ROWS * (size_t)dw;
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            const float* ul_f = tr->golden_u_lang + (size_t)l * dw;
            double* ul_d = u_gs + (size_t)l * dw;
            double* gl_d = g_golden + (size_t)l * dw;
            for (uint32_t d = 0u; d < dw; ++d) {
                ul_d[d] = (double)scar_sanitize_f32(ul_f[d]);
                if (!scar_isfinite_f64(gl_d[d])) gl_d[d] = 0.0;
            }
        }
        double sym_gu[SCAR_GOLDEN_SLICE_ROWS][SCAR_GOLDEN_SLICE_ROWS];
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            const double* gl = g_golden + (size_t)l * dw;
            const double* ul = u_gs + (size_t)l * dw;
            for (int k = l; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
                const double* gk = g_golden + (size_t)k * dw;
                const double* uk = u_gs + (size_t)k * dw;
                double d_lk = 0.0, d_kl = 0.0;
                for (uint32_t d = 0u; d < dw; ++d) {
                    d_lk += gl[d] * uk[d];
                    d_kl += ul[d] * gk[d];
                }
                double s_lk = 0.5 * (d_lk + d_kl);
                if (!scar_isfinite_f64(s_lk)) s_lk = 0.0;
                sym_gu[l][k] = s_lk;
                sym_gu[k][l] = s_lk;
            }
        }
        double lr_gs = (lr_pole > 0.0f) ? ((double)fminf(scar_sanitize_f32(lr_pole), 2.0f) * SCAR_GOLDEN_STIEFEL_LR_SCALE_F64) : 0.0;
        /* Pass 1: project all 8 gradient rows onto T_U St(8, dw) against immutable pre-step U (zero row aliasing) */
        double amax_gt_row[SCAR_GOLDEN_SLICE_ROWS];
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            double* gl = g_golden + (size_t)l * dw;
            double amax_gt = 0.0;
            for (uint32_t d = 0u; d < dw; ++d) {
                double proj = 0.0;
                for (int k = 0; k < (int)SCAR_GOLDEN_SLICE_ROWS; ++k) {
                    proj += sym_gu[l][k] * u_gs[(size_t)k * dw + d];
                }
                double gt = gl[d] - proj;
                if (!scar_isfinite_f64(gt)) gt = 0.0;
                gl[d] = gt;
                double ag = fabs(gt);
                if (ag > amax_gt) amax_gt = ag;
            }
            amax_gt_row[l] = amax_gt;
        }
        /* Pass 2: 2^E-scaled row norm + damped tangent step into u_gs after all projections complete */
        for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
            double* gl = g_golden + (size_t)l * dw;
            double amax_gt = amax_gt_row[l];
            if (amax_gt > 0.0) {
                int e_gt = 0;
                (void)frexp(amax_gt, &e_gt);
                double row_g2_s = 0.0;
                for (uint32_t d = 0u; d < dw; ++d) {
                    double gs = ldexp(gl[d], -e_gt);
                    row_g2_s += gs * gs;
                }
                double gn_s = sqrt(row_g2_s);
                double gn = ldexp(gn_s, e_gt);
                double row_g2 = ldexp(row_g2_s, 2 * e_gt);
                if (scar_isfinite_f64(row_g2)) grad_sq_sum += row_g2;
                if (lr_gs > 0.0 && gn_s > 0.0 && (!scar_isfinite_f64(gn) || gn > 1e-12)) {
                    double damp = scar_isfinite_f64(gn) ? (gn / (gn + 5e-4)) : 1.0;
                    double step_s = lr_gs * damp;
                    double inv_gns = 1.0 / gn_s;
                    double* ul = u_gs + (size_t)l * dw;
                    for (uint32_t d = 0u; d < dw; ++d) {
                        double g_unit = ldexp(gl[d], -e_gt) * inv_gns;
                        ul[d] -= step_s * g_unit;
                    }
                }
            }
        }
        if (lr_gs > 0.0) {
            /* 2-pass FP64 MGS2 preserving exact U U^T = I_8 with deterministic basis fallback */
            scar_lean_mgs2_orthonormalize_rows8_f64(u_gs, dw);
            for (int l = 0; l < (int)SCAR_GOLDEN_SLICE_ROWS; ++l) {
                const double* ul = u_gs + (size_t)l * dw;
                float* dst = tr->golden_u_lang + (size_t)l * dw;
                for (uint32_t d = 0u; d < dw; ++d) {
                    dst[d] = scar_sanitize_f32((float)ul[d]);
                }
                float nrm = sqrtf(scar_simd_dot_f32(dst, dst, (int)dw));
                float err = fabsf(nrm - 1.0f);
                if (err > met.max_norm_err) met.max_norm_err = err;
            }
        }
    }

    scar_cpu_engine_sync_e8_scales(tr->eng);
    if (lr_e8 > 0.0f || lr_pole > 0.0f) {
        tr->step_count += 1ULL;
    }

    met.grad_norm = scar_sanitize_f32((float)sqrt(grad_sq_sum));
    if (out_metrics != NULL) {
        *out_metrics = met;
    }

    free(l8_scratch);
    free(g_golden);
    free(cayley_scratch);
    free(act_idx);
    free(dy_wy); free(dq_all); free(dk_all); free(dv_all); free(dbet_all); free(gy_qkv); free(gx_qkv);
    free(w_hist_chunk); free(dw_next); free(dw_post); free(wk_chunk); free(u_chunk);
    free(ghf_p); free(ghw_p); free(gbus_p); free(ghf_raw); free(ghw_raw);
    free(x_qkv); free(y_qkv); free(q_all); free(k_clean_all); free(k_mix_all); free(k_had_prev);
    free(k_all); free(v_all); free(bet_all); free(wy_out); free(uscar_d);
    free(w_init_all); free(w_ckpt_12);
    free(pf_unnorm); free(pw_unnorm); free(hw_p_raw); free(hw_gs_unnorm); free(hf_p); free(hw_p); free(hf_p_pre_flow); free(hw_p_pre_flow);
    free(bus_p); free(bus_sat_scale); free(pulse_surprise); free(pulse_prop_t);
    free(saved_recent); free(saved_rlen); free(hf_hist_tail);
    free(acc_f_bt); free(acc_w_bt); free(m_span_raw_bt); free(m_span_u_bt); free(hw_pre_bt);
    free(hf_raw); free(hw_raw); free(r_scores_cache); free(p_ref_cache); free(r_lam_cache);
    free(r_valid_cache); free(surprise_bt); free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);

    return 0;
}

/*
 * native/src/c99/scar_engine_cpu.c
 *
 * Sovereign Reference Crystal-Only CPU Inference Engine & PointScarFlow 3D (<= 4 MiB Workspace)
 *
 * ============================================================================================
 * CANONICAL CROSS-BACKEND PARITY SPECIFICATION (C99 SIMD <-> Apple Metal <-> NVIDIA CUDA Titan)
 * ============================================================================================
 * 1. E8 + 2-Bit Ternary Scar Operator (`scar_simd_e8_ternary_gemm_f32`):
 *    - Shared 64-periodic Rademacher signs: `signs_in[c] = scar_rademacher_sign(0ULL, c & 63)`.
 *    - Blockwise FWHT-64 rotation (`b = 0 .. I/64 - 1`):
 *        `x_rot[b*64 .. b*64+63] = (1/8.0f) * FWHT64(x_n[b*64..] * signs_in[b*64..])`
 *    - Output accumulation (`o = 0 .. O - 1`):
 *        `y_out[n, o] = (tau_base / sqrt((float)I)) * sum_{g=0}^{I/8-1} <x_rot[8g..8g+7], lut_e8[codes_u8[o, g]]>`
 *                     `+ (gamma_scar / sqrt((float)(I * max(1, r_s)))) * ((x_rot @ A_tern^T) @ B_tern^T)[o]`
 *      where `A_tern` (`[r_s, I/4]`) and `B_tern` (`[O, r_s/4]`) unpack via `00->0, 01->+1, 10->-1`.
 *
 * 2. Causal UTF-8 `ByteShockFrontEnd` + 2-Pass Physical CSR Compaction (`T -> T_pulsos`):
 *    - Single-pass causal boundary continuity via `state->recent_bytes[b, 0..63]` (`recent_len[b]`).
 *    - Multi-scale wave lags `{0, 1, 2, 3, 5, 8, 13}` weighted by `HEAD_SCALARS[6..12]`, cyclic roll
 *      `(d - 7*k) & 63` within each 64-float block.
 *    - Run-length phase harmonics: `rep1` (`t-1`, shift 5, +0.42), `rep2` (`t-2`, shift 13, +0.38),
 *      fixed `rep3` (`t-3`, shift 21, +0.34).
 *    - Delimiter-masked `morpheme_span` (`max_span = 12`, decay `0.88^s`, shift `(3*s)&63`, mix `0.28`).
 *    - Reflex surprise: `r_scores = reflex_temp * (hf_prev @ REFLEX_POLES^T)` -> `Tsallis-1.5` `p_local`,
 *      `s_raw = 1 - p_local[tok_t]`, control boost `byte <= 4 -> max(s_raw, 0.82)`, 1-step FIR `max(s_base, 0.80 * s_raw[t-1])`.
 *    - CSR compaction: `is_break = (t == 0) || (surprise >= f2_coalesce_theta) || (byte <= 4) || (patch_len >= f2_max_patch_bytes)`,
 *      causal `0.85` decay pooling into `[T_pulsos, D]` + `byte_to_pulse[B * T]`.
 *
 * 3. `SCache O(1)` Associative Bus on `T_pulsos` (`delta_bytes == 0` across all `T -> inf`):
 *    - `BUS_QKV_E8([hf_p, hw_p]) -> (q_raw [d_k], k_raw [d_k], v_raw [d_b], beta_raw [G])`.
 *    - `Behrens-Scharf` oblique clean: `u_clean = unit_2e(u - U_J^T (U_tilde_J @ u))`.
 *    - 1-hop causal key binding: `k_ctx = unit_2e(0.72 * k_clean + 0.28 * roll64(k_prev, 7))`.
 *    - `Chunkwise WY` (`wy_chunk_size = 64`) with channel retention `gamma_i = 1.0f - 0.02f * beta`.
 *    - Cached `BiorthogonalDualWheel` (`biorth_dual_keys` refreshed ONLY on shock write), `SlidingRing`,
 *      `USCARv2` O(1) lookup, `Tri-Compass + GoldenSlice` (`P_perp_lang(hw_p)`, `hw_p - h_origin`, `hw_p - h_prev`),
 *      and zero-preserving saturation `bus_p = raw * rsqrtf(1.0f + ||raw||^2)`.
 *
 * 4. `Gate G0 / S1 / S2` Symplectic `Cayley-Woodbury` Macro-Cycles (`0 .. num_cycles - 1`):
 *    - `surprise < s1_g0_theta`: Gate G0 full bypass (`0` generator GEMMs).
 *    - `s1_g0_theta <= surprise < s2_surprise_theta`: S1 runs cycle `m == 0` only.
 *    - `surprise >= s2_surprise_theta`: S2 runs all `m = 0 .. num_cycles - 1`.
 *    - Active pulses execute `FLOW_F` + in-generator `top_k` `2-bit` `MoS` -> `Schur-Strang Cayley-Woodbury`,
 *      `FLOW_W` + `MoS` -> `Cayley-Woodbury`, and reversible `FWHT-64 + BlockCayley` harmonic mixer (`MIX_W_E8`, `MIX_F_E8`).
 *
 * 5. `SphericalCapSimplexHead` Readout & `0x00` Vacuum Abstention:
 *    - `hf_b = unit_2e(hf_p[p] + 0.25f * hf_raw[b,t])`, `logits = temp * (w0*<hf_b, A_f> + w1*<hw_p, A_w> + w2*<bus_p, A_b>)`.
 *    - `probs = Tsallis-1.5(logits)`, `world_gated` `0x00` abstention when `max_{v>=1}(0.70*c_w[v] + 0.30*c_b[v]) < vacuum_kappa`.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Zero-Copy Mmap Engine Descriptors & Layer Pointers
 * ============================================================================ */

typedef struct {
    const uint8_t*  codes_u8;
    const uint16_t* shells_u16;
    const uint8_t*  tern_a;
    const uint8_t*  tern_b;
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;
    float    tau_base;
    float    gamma_scar;
} ScarE8OpView;

typedef struct {
    const float*   poles_f32;   /* [E, d_cond] */
    const float*   kg_f32;      /* [2, E]: row0 kappa, row1 gamma */
    const uint8_t* u_2bit;      /* [E * r_m, d_target / 4] */
    const uint8_t* a_2bit;      /* [E * r_m, d_in / 4] */
    const uint8_t* b_2bit;      /* [E * r_m, d_target / 4] */
    uint32_t       num_experts;
    uint32_t       mos_rank;
} ScarMosBankView;

typedef struct {
    ScarE8OpView    flow_f;
    ScarMosBankView mos_f;
    ScarE8OpView    flow_w;
    ScarMosBankView mos_w;
    ScarE8OpView    mix_w;
    ScarE8OpView    mix_f;
    ScarE8OpView    mem_qkv;
    int             has_mem_qkv;
    uint32_t        mem_stage_idx; /* 0..num_mem_stages-2 into state->w_fast_inner */
} ScarCycleView;

struct ScarCpuEngine {
    ScarEngineConfig cfg;
    ScarMmapView     sfield_mmap;
    ScarMmapView     uscar_mmap;
    int              has_uscar;
    const uint8_t*   v9_base_ptr;
    size_t           v9_byte_len;

    /* Shared 64-periodic Rademacher sign buffer [max_in_dim] */
    float*           signs_in;
    uint32_t         max_in_dim;

    /* Zero-copy float32 pole & auxiliary views inside sfield_mmap / v9_base_ptr */
    const float*     byte_form_poles;   /* [V, d_form] */
    const float*     byte_world_poles;  /* [V, d_world] */
    const float*     reflex_poles;      /* [V, d_form] */
    const float*     out_form_anchors;  /* [V, d_form] */
    const float*     out_world_anchors; /* [V, d_world] */
    const float*     out_bus_anchors;   /* [V, d_bus] */
    const float*     value_pole;        /* [1, d_world] or NULL in lean_mode */
    const float*     golden_u_lang;     /* [8, d_world] or NULL in lean_mode */
    const float*     behrens_scharf;    /* [16, d_key] or NULL in lean_mode */
    const float*     head_scalars;      /* [16] */
    const float*     point3d_poles;     /* [16 * (d_world + 3)] or NULL in lean_mode */

    /* Zero-copy E8 + 2-bit ternary operator views */
    ScarE8OpView     bus_qkv;
    ScarE8OpView     tri_compass;
    ScarE8OpView     point3d_vel;
    ScarCycleView*   cycles;            /* [num_cycles] */

    /* Per-call organ counters updated by scar_cpu_forward_sequence */
    uint64_t         last_g0_pulses;
    uint64_t         last_s1_pulses;
    uint64_t         last_s2_pulses;
    uint64_t         last_uscar_hits;
};

static int scar_bind_optional_e8_view(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t hdr_scar_rank,
    int required,
    ScarE8OpView* out_op
) {
    memset(out_op, 0, sizeof(*out_op));
    const ScarTensorDescV9 *de = NULL, *da = NULL, *db = NULL;
    if (scar_sfield_v9_validate_e8_scar_op(
            base, file_len, descs, n_descs,
            lid_e8, lid_ta, lid_tb,
            1u, 0u, 64u, 0u, hdr_scar_rank, required, 1,
            &de, &da, &db) != 0) {
        return -1;
    }
    if (de == NULL) {
        return 0;
    }
    out_op->codes_u8   = base + de->byte_offset;
    out_op->shells_u16 = (const uint16_t*)(const void*)(base + de->byte_offset + scar_op_e8_shells_offset(de->rows, de->cols));
    out_op->rows       = de->rows;
    out_op->cols       = de->cols;
    out_op->rank       = de->rank;
    out_op->tau_base   = de->tau_base;
    out_op->gamma_scar = de->gamma_scar;
    if (da != NULL && db != NULL) {
        out_op->tern_a = base + da->byte_offset;
        out_op->tern_b = base + db->byte_offset;
    }
    return 0;
}

static int scar_bind_e8_view(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t hdr_scar_rank,
    ScarE8OpView* out_op
) {
    return scar_bind_optional_e8_view(base, file_len, descs, n_descs, lid_e8, lid_ta, lid_tb, hdr_scar_rank, 1, out_op);
}

/* Cross-TU helper used by scar_cpu_engine_load_mmap & ScarLeanCpuTrainer (0.0-drift in-memory v9 sharing!) */
int scar_cpu_engine_bind_v9_image(
    const uint8_t* base,
    size_t flen,
    int verify_crc,
    const ScarEngineConfig* cfg_override,
    const char* uscar_path,
    ScarCpuEngine** out_eng
) {
    if (base == NULL || ((uintptr_t)base & 7u) != 0u || flen < 128u || out_eng == NULL) {
        return -1;
    }
    *out_eng = NULL;

    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_sfield_v9_verify_layout_bytes(base, flen, verify_crc) != 0) {
        return -1;
    }

    const ScarTensorDescV9* descs = (const ScarTensorDescV9*)(const void*)(base + hdr.desc_offset);
    uint32_t nd = hdr.num_descriptors;

    ScarCpuEngine* eng = (ScarCpuEngine*)calloc(1u, sizeof(ScarCpuEngine));
    if (eng == NULL) {
        return -1;
    }
    eng->sfield_mmap.fd = -1;
    eng->uscar_mmap.fd = -1;
    eng->v9_base_ptr = base;
    eng->v9_byte_len = flen;

    ScarSFieldV9CorePtrs core_ptrs;
    if (scar_sfield_v9_extract_config_and_core_f32(
            base, flen, &hdr, descs, nd, cfg_override, 1u, SCAR_MAX_DIM_ALIGN64, SCAR_MAX_DIM_ALIGN64, &eng->cfg, &core_ptrs) != 0) {
        scar_cpu_engine_free(eng);
        return -1;
    }
    eng->byte_form_poles   = core_ptrs.byte_form_poles;
    eng->byte_world_poles  = core_ptrs.byte_world_poles;
    eng->reflex_poles      = core_ptrs.reflex_poles;
    eng->out_form_anchors  = core_ptrs.out_form_anchors;
    eng->out_world_anchors = core_ptrs.out_world_anchors;
    eng->out_bus_anchors   = core_ptrs.out_bus_anchors;
    eng->value_pole        = core_ptrs.value_pole;
    eng->golden_u_lang     = core_ptrs.golden_u_lang;
    eng->behrens_scharf    = core_ptrs.behrens_scharf;
    eng->head_scalars      = core_ptrs.head_scalars;
    eng->point3d_poles     = core_ptrs.point3d_poles;

    const uint32_t is_lean_hdr = (hdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1u : 0u;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t M  = eng->cfg.num_cycles;
    const uint32_t G  = eng->cfg.num_subspaces;
    const int req_aux = (is_lean_hdr == 0u) ? 1 : 0;
    const int req_3d  = (eng->cfg.enable_point_3d != 0u) ? 1 : 0;

    if (scar_bind_e8_view(base, flen, descs, nd, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B, eng->cfg.scar_rank, &eng->bus_qkv) != 0 ||
        scar_bind_optional_e8_view(base, flen, descs, nd, SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B, eng->cfg.scar_rank, req_aux, &eng->tri_compass) != 0 ||
        scar_bind_optional_e8_view(base, flen, descs, nd, SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB, eng->cfg.scar_rank, req_3d, &eng->point3d_vel) != 0) {
        scar_cpu_engine_free(eng);
        return -1;
    }
    const uint32_t max_qkv_rows = scar_model_qkv_rows(dk, db, G);
    if (eng->bus_qkv.cols != df + dw ||
        eng->bus_qkv.rows < 2u * dk + db + G || eng->bus_qkv.rows > max_qkv_rows ||
        (eng->tri_compass.codes_u8 != NULL && (eng->tri_compass.cols != 3u * dw || eng->tri_compass.rows != db)) ||
        (eng->point3d_vel.codes_u8 != NULL && (eng->point3d_vel.cols != dw + 64u || eng->point3d_vel.rows != 64u ||
                                               (eng->point3d_vel.rank != 0u && eng->point3d_vel.rank != eng->cfg.scar_rank)))) {
        scar_cpu_engine_free(eng);
        return -1;
    }
    /* V5-02: hdr.scar_rank must match the primary scarred operators (BUS_QKV here, FLOW_F/FLOW_W per cycle below);
     * operators execute with de->rank, while cfg.scar_rank is re-exported by trainers. TRI_COMPASS may carry its own
     * rank (V3-10 contract, executed per-descriptor by CPU/Metal/CUDA), so it is intentionally not tied to the header. */
    if (eng->bus_qkv.rank != eng->cfg.scar_rank) {
        scar_cpu_engine_free(eng);
        return -1;
    }

    eng->cycles = (ScarCycleView*)calloc(M > 0u ? M : 1u, sizeof(ScarCycleView));
    if (eng->cycles == NULL) {
        scar_cpu_engine_free(eng);
        return -1;
    }

    uint32_t max_in = eng->bus_qkv.cols;
    if (eng->tri_compass.cols > max_in) max_in = eng->tri_compass.cols;
    if (eng->point3d_vel.cols > max_in) max_in = eng->point3d_vel.cols;

    const uint32_t max_ff_cols = scar_model_flow_cond_cols(dw, db);
    const uint32_t max_fw_cols = scar_model_flow_cond_cols(df, db);

    if (scar_sfield_v9_reconcile_mos_presence(
            descs, nd, M, hdr.flags,
            &eng->cfg.num_mos_experts, &eng->cfg.mos_rank) != 0) {
        scar_cpu_engine_free(eng);
        return -1;
    }

    uint32_t inner_mem_seen = 0u;
    for (uint32_t m = 0; m < M; ++m) {
        ScarCycleView* cv = &eng->cycles[m];
        if (scar_bind_e8_view(base, flen, descs, nd, (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m), eng->cfg.scar_rank, &cv->flow_f) != 0 ||
            scar_bind_e8_view(base, flen, descs, nd, (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m), eng->cfg.scar_rank, &cv->flow_w) != 0) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        if (req_aux) {
            if (scar_bind_e8_view(base, flen, descs, nd, (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m), eng->cfg.scar_rank, &cv->mix_w) != 0 ||
                scar_bind_e8_view(base, flen, descs, nd, (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m), eng->cfg.scar_rank, &cv->mix_f) != 0) {
                scar_cpu_engine_free(eng);
                return -1;
            }
        } else if (scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_W_E8(m)) != NULL ||
                   scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_W_TA(m)) != NULL ||
                   scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_W_TB(m)) != NULL ||
                   scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_F_E8(m)) != NULL ||
                   scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_F_TA(m)) != NULL ||
                   scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_F_TB(m)) != NULL) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        if (cv->flow_f.cols > max_in) max_in = cv->flow_f.cols;
        if (cv->flow_w.cols > max_in) max_in = cv->flow_w.cols;
        if (cv->mix_w.cols > max_in)  max_in = cv->mix_w.cols;
        if (cv->mix_f.cols > max_in)  max_in = cv->mix_f.cols;

        if (m > 0u && scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m)) != NULL) {
            if (eng->cfg.enable_scache_mh == 0u ||
                scar_bind_e8_view(
                    base, flen, descs, nd,
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                    eng->cfg.scar_rank, &cv->mem_qkv) != 0 ||
                cv->mem_qkv.cols != df + dw ||
                cv->mem_qkv.rows < 2u * dk + db + eng->cfg.num_subspaces ||
                cv->mem_qkv.rows > scar_model_qkv_rows(dk, db, eng->cfg.num_subspaces) ||
                cv->mem_qkv.rank != eng->cfg.scar_rank) {
                scar_cpu_engine_free(eng);
                return -1;
            }
            cv->has_mem_qkv = 1;
            cv->mem_stage_idx = inner_mem_seen++;
            if (cv->mem_qkv.cols > max_in) max_in = cv->mem_qkv.cols;
        }

        if ((cv->flow_f.rows % (2u * df)) != 0u || (cv->flow_w.rows % (2u * dw)) != 0u) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        uint32_t rb_f = cv->flow_f.rows / (2u * df);
        uint32_t rb_w = cv->flow_w.rows / (2u * dw);
        if (m == 0u) {
            eng->cfg.base_rank = rb_f;
        }
        if (rb_f == 0u || rb_f != rb_w || rb_f != eng->cfg.base_rank ||
            cv->flow_f.rank != eng->cfg.scar_rank || cv->flow_w.rank != eng->cfg.scar_rank || /* V5-02 */
            cv->flow_f.cols < dw + db + 4u || cv->flow_f.cols > max_ff_cols ||
            cv->flow_w.cols < df + db + 4u || cv->flow_w.cols > max_fw_cols ||
            (cv->mix_w.codes_u8 != NULL && (cv->mix_w.cols != df + db || cv->mix_w.rows != dw ||
                                            (cv->mix_w.rank != 0u && cv->mix_w.rank != eng->cfg.scar_rank))) ||
            (cv->mix_f.codes_u8 != NULL && (cv->mix_f.cols != dw + db || cv->mix_f.rows != df ||
                                            (cv->mix_f.rank != 0u && cv->mix_f.rank != eng->cfg.scar_rank)))) {
            scar_cpu_engine_free(eng);
            return -1;
        }

        if (eng->cfg.num_mos_experts > 0u) {
            uint32_t E = eng->cfg.num_mos_experts;
            uint32_t rm_f = 0u, rm_w = 0u;
            const ScarTensorDescV9 *d_pf = NULL, *d_kgf = NULL, *d_uf = NULL, *d_af = NULL, *d_bf = NULL;
            const ScarTensorDescV9 *d_pw = NULL, *d_kgw = NULL, *d_uw = NULL, *d_aw = NULL, *d_bw = NULL;
            if (scar_sfield_v9_validate_mos_bank(
                    base, flen, descs, nd,
                    (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                    (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                    (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                    E, dw, dw + db, df, &rm_f, &d_pf, &d_kgf, &d_uf, &d_af, &d_bf) != 0 ||
                scar_sfield_v9_validate_mos_bank(
                    base, flen, descs, nd,
                    (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                    (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
                    (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                    E, df, df + db, dw, &rm_w, &d_pw, &d_kgw, &d_uw, &d_aw, &d_bw) != 0 ||
                rm_f != rm_w) {
                scar_cpu_engine_free(eng);
                return -1;
            }
            if (m == 0u) {
                eng->cfg.mos_rank = rm_f;
            } else if (rm_f != eng->cfg.mos_rank) {
                scar_cpu_engine_free(eng);
                return -1;
            }
            cv->mos_f.num_experts = E;
            cv->mos_f.mos_rank    = rm_f;
            cv->mos_f.poles_f32   = (const float*)(const void*)(base + d_pf->byte_offset);
            cv->mos_f.kg_f32      = (const float*)(const void*)(base + d_kgf->byte_offset);
            cv->mos_f.u_2bit      = base + d_uf->byte_offset;
            cv->mos_f.a_2bit      = base + d_af->byte_offset;
            cv->mos_f.b_2bit      = base + d_bf->byte_offset;

            cv->mos_w.num_experts = E;
            cv->mos_w.mos_rank    = rm_w;
            cv->mos_w.poles_f32   = (const float*)(const void*)(base + d_pw->byte_offset);
            cv->mos_w.kg_f32      = (const float*)(const void*)(base + d_kgw->byte_offset);
            cv->mos_w.u_2bit      = base + d_uw->byte_offset;
            cv->mos_w.a_2bit      = base + d_aw->byte_offset;
            cv->mos_w.b_2bit      = base + d_bw->byte_offset;
        }
    }
    if (1u + inner_mem_seen != eng->cfg.num_mem_stages) {
        scar_cpu_engine_free(eng);
        return -1;
    }
    if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_rank > 0u) {
        if (eng->cfg.mos_top_k == 0u || eng->cfg.mos_top_k > 64u) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        if (eng->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) eng->cfg.mos_top_k = SCAR_MOS_MAX_TOPK;
        if (eng->cfg.mos_top_k > eng->cfg.num_mos_experts) eng->cfg.mos_top_k = eng->cfg.num_mos_experts;
    }

    eng->max_in_dim = (uint32_t)SCAR_ALIGN64((size_t)max_in);
    eng->signs_in = (float*)malloc((size_t)eng->max_in_dim * sizeof(float));
    if (eng->signs_in == NULL) {
        scar_cpu_engine_free(eng);
        return -1;
    }
    {
        const float* sg64 = scar_get_canonical_signs64();
        for (uint32_t c = 0; c < eng->max_in_dim; c += 64u) {
            memcpy(eng->signs_in + c, sg64, 64u * sizeof(float));
        }
    }

    if (uscar_path != NULL && uscar_path[0] != '\0') {
        if (scar_mmap_open(uscar_path, 0, &eng->uscar_mmap) != 0 ||
            eng->uscar_mmap.byte_len < sizeof(UScarHeaderV2) ||
            uscar_v2_verify_full_bytes((const uint8_t*)eng->uscar_mmap.base_ptr, eng->uscar_mmap.byte_len) != 0) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, eng->uscar_mmap.base_ptr, sizeof(uhdr));
        if (uhdr.d_world != eng->cfg.d_world || uhdr.d_bus != eng->cfg.d_bus) {
            scar_cpu_engine_free(eng);
            return -1;
        }
        eng->has_uscar = 1;
    }

    *out_eng = eng;
    return 0;
}

void scar_cpu_engine_sync_e8_scales(ScarCpuEngine* eng) {
    if (eng == NULL || eng->v9_base_ptr == NULL || eng->v9_byte_len < 128u) return;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, eng->v9_base_ptr, sizeof(hdr));
    const ScarTensorDescV9* descs = (const ScarTensorDescV9*)(const void*)(eng->v9_base_ptr + hdr.desc_offset);
    uint32_t nd = hdr.num_descriptors;

    const ScarTensorDescV9* dq = scar_sfield_v9_find_desc(descs, nd, SCAR_LID_BUS_QKV_E8);
    if (dq != NULL) {
        eng->bus_qkv.tau_base = dq->tau_base;
        eng->bus_qkv.gamma_scar = dq->gamma_scar;
    }
    const ScarTensorDescV9* dtri = scar_sfield_v9_find_desc(descs, nd, SCAR_LID_TRI_COMPASS_E8);
    if (dtri != NULL) {
        eng->tri_compass.tau_base = dtri->tau_base;
        eng->tri_compass.gamma_scar = dtri->gamma_scar;
    }
    const ScarTensorDescV9* dp3v = scar_sfield_v9_find_desc(descs, nd, SCAR_LID_POINT3D_VEL_E8);
    if (dp3v != NULL) {
        eng->point3d_vel.tau_base = dp3v->tau_base;
        eng->point3d_vel.gamma_scar = dp3v->gamma_scar;
    }
    for (uint32_t m = 0; m < eng->cfg.num_cycles; ++m) {
        const ScarTensorDescV9* dff = scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_FLOW_F_E8(m));
        if (dff != NULL) {
            eng->cycles[m].flow_f.tau_base = dff->tau_base;
            eng->cycles[m].flow_f.gamma_scar = dff->gamma_scar;
        }
        const ScarTensorDescV9* dfw = scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_FLOW_W_E8(m));
        if (dfw != NULL) {
            eng->cycles[m].flow_w.tau_base = dfw->tau_base;
            eng->cycles[m].flow_w.gamma_scar = dfw->gamma_scar;
        }
        const ScarTensorDescV9* dmw = scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_W_E8(m));
        if (dmw != NULL) {
            eng->cycles[m].mix_w.tau_base = dmw->tau_base;
            eng->cycles[m].mix_w.gamma_scar = dmw->gamma_scar;
        }
        const ScarTensorDescV9* dmf = scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_MIX_F_E8(m));
        if (dmf != NULL) {
            eng->cycles[m].mix_f.tau_base = dmf->tau_base;
            eng->cycles[m].mix_f.gamma_scar = dmf->gamma_scar;
        }
        if (m > 0u && eng->cycles[m].has_mem_qkv) {
            const ScarTensorDescV9* dmq = scar_sfield_v9_find_desc(descs, nd, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m));
            if (dmq != NULL) {
                eng->cycles[m].mem_qkv.tau_base = dmq->tau_base;
                eng->cycles[m].mem_qkv.gamma_scar = dmq->gamma_scar;
            }
        }
    }
}

const ScarMmapView* scar_cpu_engine_get_uscar_mmap(const ScarCpuEngine* eng) {
    return (eng != NULL && eng->has_uscar) ? &eng->uscar_mmap : NULL;
}

const float* scar_cpu_engine_get_signs_in(const ScarCpuEngine* eng) {
    return (eng != NULL) ? eng->signs_in : NULL;
}

int scar_cpu_engine_load_mmap(const char* sfield_path, const char* uscar_path, ScarCpuEngine** out_eng) {
    if (sfield_path == NULL || out_eng == NULL) {
        return -1;
    }
    *out_eng = NULL;

    ScarMmapView mv;
    if (scar_mmap_open(sfield_path, 0, &mv) != 0 || mv.byte_len < 128u) {
        scar_mmap_close(&mv);
        return -1;
    }

    ScarCpuEngine* eng = NULL;
    if (scar_cpu_engine_bind_v9_image((const uint8_t*)mv.base_ptr, mv.byte_len, 1, NULL, uscar_path, &eng) != 0 || eng == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    eng->sfield_mmap = mv;
    *out_eng = eng;
    return 0;
}

int scar_cpu_engine_get_config(const ScarCpuEngine* eng, ScarEngineConfig* out_cfg) {
    if (eng == NULL || out_cfg == NULL) return -1;
    *out_cfg = eng->cfg;
    return 0;
}

void scar_cpu_engine_free(ScarCpuEngine* eng) {
    if (eng == NULL) return;
    if (eng->has_uscar) {
        scar_mmap_close(&eng->uscar_mmap);
    }
    scar_mmap_close(&eng->sfield_mmap);
    free(eng->cycles);
    free(eng->signs_in);
    free(eng);
}

/* ============================================================================
 * 2. Strict O(1) Associative Memory Arena (delta_bytes == 0 across all T -> inf)
 * ============================================================================ */

int scar_cpu_bus_state_init(const ScarCpuEngine* eng, uint32_t batch_size, ScarBusStateO1* out_st) {
    if (eng == NULL || batch_size == 0u || out_st == NULL) {
        return -1;
    }
    memset(out_st, 0, sizeof(*out_st));

    ScarBusArenaLayout lay;
    if (scar_bus_state_compute_layout(
            &eng->cfg,
            batch_size,
            0u,
            (eng->tri_compass.codes_u8 != NULL) ? 1 : 0,
            &lay) != 0) {
        return -1;
    }

    void* arena = scar_aligned_alloc64(lay.total_bytes);
    if (arena == NULL) {
        return -1;
    }
    memset(arena, 0, lay.total_bytes);
    scar_bus_state_bind_arena(out_st, arena, 0, &lay);
    return 0;
}

void scar_cpu_bus_state_free(ScarBusStateO1* st) {
    if (st == NULL) return;
    free(st->arena_ptr);
    memset(st, 0, sizeof(*st));
}

/* ============================================================================
 * 3. Internal Stage Helpers (64-Block Roll, Behrens-Scharf, Biorth Dual Refresh,
 *    Chunkwise WY, MoS In-Generator Routing, FWHT-64 + BlockCayley Mixer)
 * ============================================================================ */

static inline void scar_add_rolled64(float* dst, const float* src, uint32_t D, int shift, float scale) {
    scar_add_rolled64_f32(dst, src, D, shift, scale);
}

/* Repairs non-finite or super-unit state vectors onto the Sterbenz 2^E unit sphere (0-ULP no-op on normal unit vectors) */
static inline float scar_sanitize_state_unit_vec_f32(float* vec, uint32_t D) {
    if (vec == NULL || D == 0u) return 0.0f;
    double n2 = 0.0;
    int all_fin = 1;
    for (uint32_t d = 0; d < D; ++d) {
        if (!scar_isfinite_f32(vec[d])) {
            all_fin = 0;
        } else {
            double v = (double)vec[d];
            n2 += v * v;
        }
    }
    if (all_fin && n2 <= (double)SCAR_STATE_UNIT_N2_MAX_F32) {
        return (float)n2;
    }
    (void)scar_unit_row_2e_f32(vec, vec, (int)D, SCAR_UNIT_NORM_EPS_F32);
    return scar_simd_dot_f32(vec, vec, (int)D);
}

/* Safe cosine against state keys/anchors: single-pass FP64-normalized cosine exact across [FLT_TRUE_MIN, FLT_MAX] and poisoned state */
static inline float scar_safe_state_cos_f32(const float* u_unit, const float* k_state, uint32_t D) {
    if (u_unit == NULL || k_state == NULL || D == 0u) return 0.0f;
    double dp = 0.0;
    double kn2 = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        double dk_v = (double)scar_sanitize_f32(k_state[d]);
        dp  += (double)scar_sanitize_f32(u_unit[d]) * dk_v;
        kn2 += dk_v * dk_v;
    }
    double inv_n = scar_unit_inv_norm_f64(kn2);
    if (inv_n == 0.0 || !scar_isfinite_f64(dp)) return 0.0f;
    return scar_clamp_f64_to_f32(dp * inv_n);
}

static inline float scar_safe_state_dot_f32(const float* u_unit, const float* v_state, uint32_t D) {
    if (u_unit == NULL || v_state == NULL || D == 0u) return 0.0f;
    double dp = 0.0;
    int all_fin = 1;
    for (uint32_t d = 0; d < D; ++d) {
        float vv = v_state[d];
        if (!scar_isfinite_f32(vv)) {
            all_fin = 0;
            vv = scar_sanitize_f32(vv);
        }
        dp += (double)scar_sanitize_f32(u_unit[d]) * (double)vv;
    }
    if (all_fin && fabs(dp) <= (double)FLT_MAX) {
        float raw = scar_simd_dot_f32(u_unit, v_state, (int)D);
        if (scar_isfinite_f32(raw)) return raw;
    }
    return scar_clamp_f64_to_f32(dp);
}

static inline void scar_axpy_sanitized_f32(float alpha, const float* x, float* y, uint32_t D) {
    if (alpha == 0.0f || x == NULL || y == NULL) return;
    for (uint32_t d = 0; d < D; ++d) {
        y[d] = scar_sanitize_f32(y[d] + scar_sanitize_f32(alpha * scar_sanitize_f32(x[d])));
    }
}

/* Behrens-Scharf oblique jammer nulling: u_clean = unit_2e(u - U_J^T (U_tilde_J @ u)) */
static void scar_behrens_scharf_clean(const float* bs_mat, uint32_t dk, const float* u_in, float* u_out) {
    const float* u_tilde = bs_mat;                                  /* [8, dk] */
    const float* u_jam   = bs_mat + (size_t)SCAR_BEHRENS_RANK * dk; /* [8, dk] */
    float coeff[SCAR_BEHRENS_RANK];
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
        coeff[k] = scar_simd_dot_f32(u_tilde + (size_t)k * dk, u_in, (int)dk);
    }
    memcpy(u_out, u_in, (size_t)dk * sizeof(float));
    for (int k = 0; k < (int)SCAR_BEHRENS_RANK; ++k) {
        if (coeff[k] != 0.0f) {
            scar_simd_axpy_f32(-coeff[k], u_jam + (size_t)k * dk, u_out, (int)dk);
        }
    }
    scar_unit_row_2e_f32(u_out, u_out, (int)dk, SCAR_UNIT_NORM_EPS_F32);
}

/* Refreshes CACHED biorth_dual_keys ONLY for bucket bkt via single-source 2^E FP64 Cholesky solver */
static void scar_refresh_biorth_bucket_duals(
    float* b_keys,
    float* b_duals,
    const uint8_t* b_valid,
    uint32_t slots_per_bkt,
    uint32_t dk,
    double* bio_chol_scratch /* [slots_per_bkt^2 + 2*slots_per_bkt] when > 64u, else NULL */
) {
    uint32_t m = slots_per_bkt;
    memset(b_duals, 0, (size_t)slots_per_bkt * dk * sizeof(float));
    if (m == 0u) return;
    if (m > 64u && bio_chol_scratch == NULL) return;

    for (uint32_t i = 0; i < m; ++i) {
        if (b_valid[i]) {
            (void)scar_sanitize_state_unit_vec_f32(b_keys + (size_t)i * dk, dk);
        }
    }
    (void)scar_biorth_refresh_duals_2e_f32(
        b_keys, b_valid, m, dk, SCAR_BIORTH_LAMBDA_DEFAULT_F64, b_duals, NULL, 0u, NULL, bio_chol_scratch
    );
}

/* Single-source SlidingRing spherical cap + Cached BiorthogonalDualWheel readout (shared across forward & Ghost-Jump) */
static void scar_readout_ring_and_biorth_f32(
    const float* qp,
    const float* r_keys,
    const float* r_vals,
    const uint8_t* r_valid,
    uint32_t rl,
    const float* b_keys,
    const float* b_duals,
    const float* b_vals,
    const uint8_t* b_val,
    uint32_t bslots,
    uint32_t dk,
    uint32_t db,
    float* ring_out,
    float* biorth_out
) {
    memset(ring_out, 0, (size_t)db * sizeof(float));
    if (rl > 0u && r_keys && r_vals && r_valid) {
        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < rl; ++r) {
            if (!r_valid[r]) continue;
            float c_sim = scar_safe_state_cos_f32(qp, r_keys + (size_t)r * dk, dk);
            float cw = scar_c1_cap_resonance(c_sim, SCAR_RING_KAPPA_F32);
            if (cw > 0.0f) {
                w_sum += cw;
                scar_axpy_sanitized_f32(cw, r_vals + (size_t)r * db, ring_out, db);
            }
        }
        if (w_sum > SCAR_RING_WSUM_EPS_F32) {
            float inv_w = 1.0f / w_sum;
            for (uint32_t d = 0u; d < db; ++d) ring_out[d] = scar_sanitize_f32(ring_out[d] * inv_w);
        }
    }

    memset(biorth_out, 0, (size_t)db * sizeof(float));
    if (bslots > 0u && b_keys && b_duals && b_vals && b_val) {
        float max_bcos = SCAR_SCACHE_COS_INIT_F32;
        for (uint32_t s = 0u; s < bslots; ++s) {
            if (!b_val[s]) continue;
            float cs = scar_safe_state_cos_f32(qp, b_keys + (size_t)s * dk, dk);
            if (cs > max_bcos) max_bcos = cs;
        }
        float h_gate = scar_core_biorth_hgate_f32(max_bcos);
        if (h_gate > 0.0f) {
            for (uint32_t s = 0u; s < bslots; ++s) {
                if (!b_val[s]) continue;
                float alpha_s = scar_safe_state_dot_f32(qp, b_duals + (size_t)s * dk, dk);
                alpha_s = scar_core_biorth_clamp_dual_f32(alpha_s) * h_gate;
                if (alpha_s > 0.0f) {
                    scar_axpy_sanitized_f32(alpha_s, b_vals + (size_t)s * db, biorth_out, db);
                }
            }
        }
    }
}

/* Exact Chunkwise WY Scan (wy_chunk_size <= 64) with channel retention gamma_i = 1.0f - 0.02f * beta:
 *   Reads causal y_c = W_g^{(c)} q_c AND updates W_g^{(c+1)} = gamma_c W_g^{(c)} + beta_c (v_c - gamma_c W_g^{(c)} k_c) k_c^T
 *   using unit lower-triangular TRSM solve over C <= 64 chunk! */
static void scar_chunkwise_wy_subspace_step(
    float* w_g,             /* [d_sub, d_k_eff] updated in-place */
    const float* q_chunk,   /* [C, dk] stride dk */
    const float* k_chunk,   /* [C, dk] stride dk */
    const float* v_chunk,   /* [C, db] stride db, slice offset g * d_sub */
    const float* beta_chunk,/* [C, G]  stride G, channel g */
    int C,
    uint32_t d_sub,
    uint32_t db,
    uint32_t dk,
    uint32_t G,
    uint32_t g,
    int is_mh,
    float* wy_out_chunk     /* [C, db] stride db, slice offset g * d_sub */
) {
    if (C <= 0) return;

    const uint32_t d_k_eff = scar_core_wy_head_key_dim(dk, is_mh);
    const uint32_t k_off   = scar_core_wy_head_key_off(g, is_mh);

    float bet[64];
    double cum_prod[65]; /* cum_prod[c] = prod_{m=0}^{c-1} gam[m] */
    cum_prod[0] = 1.0;

    for (int c = 0; c < C; ++c) {
        float b_val = beta_chunk[(size_t)c * G + g];
        bet[c] = b_val;
        float gm = scar_core_wy_gamma_ex_f32(b_val, g, G, is_mh);
        cum_prod[c + 1] = cum_prod[c] * (double)gm;
    }

    /* Unit lower-triangular WY coupling matrix M_wy[i, j] for i > j:
     * u_i = beta_i * (v_i - gamma_i * W_g^{(i)} k_i)
     * Expanding W_g^{(i)} = (prod_{m<i} gamma_m) W_0 + sum_{j<i} (prod_{m=j+1}^{i-1} gamma_m) u_j k_j^T
     * => u_i + sum_{j<i} [ beta_i * (prod_{m=j+1}^{i} gamma_m) <k_i, k_j> ] u_j
     *    = beta_i * v_i - beta_i * (prod_{m=0}^{i} gamma_m) (W_0 k_i) ! */
    float L_wy[64 * 64];
    memset(L_wy, 0, sizeof(L_wy));
    for (int i = 0; i < C; ++i) {
        L_wy[i * C + i] = 1.0f;
        for (int j = 0; j < i; ++j) {
            double decay_ij = cum_prod[i + 1] / cum_prod[j + 1]; /* prod_{m=j+1}^{i} gam[m] */
            float dot_kk = scar_simd_dot_f32(
                k_chunk + (size_t)i * dk + k_off,
                k_chunk + (size_t)j * dk + k_off,
                (int)d_k_eff);
            L_wy[i * C + j] = (float)((double)bet[i] * decay_ij * (double)dot_kk);
        }
    }

    /* Precompute W0_k [C, d_sub] = W_0 @ k_c and W0_q [C, d_sub] = W_0 @ q_c, solve TRSM for U_wy [C, d_sub] */
    float* u_wy = (float*)malloc((size_t)C * d_sub * sizeof(float));
    if (u_wy == NULL) return;

    for (int c = 0; c < C; ++c) {
        const float* kc = k_chunk + (size_t)c * dk + k_off;
        const float* qc = q_chunk + (size_t)c * dk + k_off;
        const float* v_row_c = v_chunk + (size_t)c * db;
        float* y_row_c = wy_out_chunk + (size_t)c * db;
        float* uc = u_wy + (size_t)c * d_sub;

        float g_inc_c = (float)cum_prod[c + 1];    /* prod_{m=0}^{c} gam[m] */

        for (uint32_t s = 0; s < d_sub; ++s) {
            uint32_t d_ch = scar_wy_bus_channel_ex(db, G, d_sub, g, s, is_mh);
            const float* w_row = w_g + (size_t)s * d_k_eff;
            float w0_kc = scar_sanitize_f32(scar_simd_dot_f32(w_row, kc, (int)d_k_eff));
            float w0_qc = scar_sanitize_f32(scar_simd_dot_f32(w_row, qc, (int)d_k_eff));

            float rhs_s = scar_sanitize_f32(bet[c] * scar_sanitize_f32(v_row_c[d_ch] - g_inc_c * w0_kc));
            for (int j = 0; j < c; ++j) {
                rhs_s = scar_sanitize_f32(rhs_s - L_wy[c * C + j] * u_wy[(size_t)j * d_sub + s]);
            }
            uc[s] = rhs_s;

            float y_s = scar_sanitize_f32(g_inc_c * w0_qc);
            for (int j = 0; j <= c; ++j) {
                double dec_jc = cum_prod[c + 1] / cum_prod[j + 1];
                float dot_jk = scar_simd_dot_f32(k_chunk + (size_t)j * dk + k_off, qc, (int)d_k_eff);
                y_s = scar_sanitize_f32(y_s + scar_sanitize_f32((float)dec_jc * dot_jk * u_wy[(size_t)j * d_sub + s]));
            }
            y_row_c[d_ch] = y_s;
        }
    }

    /* Commit chunk rank-C update to W_g -> W_g^{(C)} */
    float tot_decay = (float)cum_prod[C];
    for (uint32_t s = 0; s < d_sub; ++s) {
        float* w_row = w_g + (size_t)s * d_k_eff;
        for (uint32_t d = 0; d < d_k_eff; ++d) {
            w_row[d] = scar_sanitize_f32(w_row[d]) * tot_decay;
        }
        for (int j = 0; j < C; ++j) {
            float dec_j_end = (float)(cum_prod[C] / cum_prod[j + 1]);
            float coeff = scar_sanitize_f32(dec_j_end * u_wy[(size_t)j * d_sub + s]);
            if (coeff != 0.0f) {
                scar_simd_axpy_f32(coeff, k_chunk + (size_t)j * dk + k_off, w_row, (int)d_k_eff);
            }
        }
        for (uint32_t d = 0; d < d_k_eff; ++d) {
            w_row[d] = scar_sanitize_f32(w_row[d]);
        }
    }

    free(u_wy);
}

/* Unpacks 2-bit ternary specialist (U_e, A_e, B_e) and appends in-cone ranks to (u_buf, v_buf) */
static int scar_append_mos_in_generator_factors(
    const ScarMosBankView* mos,
    uint32_t top_k,
    const float* h_cond_pole,   /* [d_pole] */
    uint32_t d_pole,
    const float* cond_ab,       /* [d_ab] = [h_partner, bus_p] */
    uint32_t d_ab,
    uint32_t d_target,
    int dual_cone,
    float* u_append,            /* [top_k * r_m, d_target] */
    float* v_append             /* [top_k * r_m, d_target] */
) {
    if (mos == NULL) {
        return 0;
    }
    return scar_mos_append_factors_f32(
        mos->poles_f32, mos->kg_f32, mos->u_2bit, mos->a_2bit, mos->b_2bit,
        mos->num_experts, mos->mos_rank, top_k,
        h_cond_pole, d_pole, cond_ab, d_ab, d_target,
        dual_cone, u_append, v_append, NULL, NULL
    );
}

/* Reversible FWHT-64 + Block-64 Rank-1 Cayley Harmonic Mixer (preserves ||h||_2 == 1.0f exact) */
static void scar_apply_block_cayley_harmonic_mix(float* h_vec, const float* mix_vel, uint32_t D, float dt) {
    scar_simd_fwht64_batch_f32(h_vec, (size_t)(D >> 6), NULL);
    for (uint32_t blk = 0; blk < D; blk += 64u) {
        float u64[64];
        float v64[64];
        float nrm = scar_unit_row_2e_f32(mix_vel + blk, u64, 64, SCAR_UNIT_NORM_EPS_F32);
        if (nrm > 0.0f) {
            for (int i = 0; i < 64; ++i) {
                v64[i] = u64[(i + 63) & 63];
            }
            scar_cayley_woodbury_schur_strang_step_f32(h_vec + blk, u64, v64, 64, 1, dt, 0, h_vec + blk);
        }
    }
    scar_simd_fwht64_batch_f32(h_vec, (size_t)(D >> 6), NULL);
}

/* ============================================================================
 * 4. Reference Crystal-Only Forward Sequence (F2 CSR + SCache O(1) + S1/S2/G0 + MoS)
 *    (scar_causal_byte_at reused 100% DRY from scar_codec_internal.h)
 * ============================================================================ */

static int scar_cpu_validate_bus_state(const ScarCpuEngine* eng, const ScarBusStateO1* state, uint32_t req_B) {
    if (eng == NULL) return -1;
    return (scar_bus_state_validate(
        &eng->cfg,
        state,
        req_B,
        0,
        0u,
        (eng->tri_compass.codes_u8 != NULL) ? 1 : 0,
        NULL
    ) == 0) ? 0 : -1;
}

static int scar_cpu_forward_window(
    const ScarCpuEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,        /* [B, T] */
    uint32_t B, uint32_t T,
    float* out_logits,              /* [B, T, V] pre-cap scores */
    float* out_probs,               /* [B, T, V] Tsallis-1.5 sparse probs */
    uint8_t* out_actions,           /* [B, T] Tsallis-1.5 + Noble-8 QMC 128-bit or 0x00 vacuum abstain! */
    uint32_t* out_num_pulses        /* Physical F2 compacted T_pulsos count! */
) {
    if (byte_ids == NULL || B == 0u || T == 0u ||
        scar_cpu_validate_bus_state(eng, state, B) != 0) {
        return -1;
    }

    const uint32_t V  = eng->cfg.vocab_size;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t M  = eng->cfg.num_cycles;
    const size_t BT   = (size_t)B * (size_t)T;

    float hs_clean[SCAR_HS_COUNT];
    for (int k = 0; k < (int)SCAR_HS_COUNT; ++k) {
        hs_clean[k] = scar_sanitize_f32(eng->head_scalars[k]);
    }
    const float mix_w0 = hs_clean[SCAR_HS_MIX_FORM], mix_w1 = hs_clean[SCAR_HS_MIX_WORLD], mix_w2 = hs_clean[SCAR_HS_MIX_BUS];
    const float head_temp = hs_clean[SCAR_HS_HEAD_TEMP];
    const float reflex_temp = hs_clean[SCAR_HS_REFLEX_TEMP];
    const float* ngram_w = hs_clean + SCAR_HS_NGRAM_BASE;
    const float tier_w0 = hs_clean[SCAR_HS_TIER_WY], tier_w1 = hs_clean[SCAR_HS_TIER_RING], tier_w2 = hs_clean[SCAR_HS_TIER_BIORTH];

    /* Allocate temporary forward workspace (strictly local to call; state->arena_ptr never reallocates!) */
    float*    hf_raw        = (float*)malloc(BT * df * sizeof(float));
    float*    hw_raw        = (float*)malloc(BT * dw * sizeof(float));
    float*    surprise_bt   = (float*)malloc(BT * sizeof(float));
    uint8_t*  is_break_bt   = (uint8_t*)malloc(BT * sizeof(uint8_t));
    uint32_t* byte_to_pulse = (uint32_t*)malloc(BT * sizeof(uint32_t));
    uint32_t* pulse_offsets = (uint32_t*)malloc((size_t)(B + 1u) * sizeof(uint32_t));

    if (!hf_raw || !hw_raw || !surprise_bt || !is_break_bt || !byte_to_pulse || !pulse_offsets) {
        free(hf_raw); free(hw_raw); free(surprise_bt);
        free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    /* ------------------------------------------------------------------------
     * Stage 1: Single-Pass Causal ByteShockFrontEnd + 2-Pass CSR Compaction
     * ------------------------------------------------------------------------ */
    pulse_offsets[0] = 0u;

    float* acc_f = (float*)malloc(((df > dw ? df : dw) + 256u) * sizeof(float));
    float* acc_w = (float*)malloc(((df > dw ? df : dw) + 256u) * sizeof(float));
    float* m_span = (float*)malloc(dw * sizeof(float));
    float* r_scores = (float*)malloc((size_t)V * sizeof(float));
    float* p_local  = (float*)malloc((size_t)V * sizeof(float));
    float* hf_hist_tail = (float*)malloc(df * sizeof(float));

    if (!acc_f || !acc_w || !m_span || !r_scores || !p_local || !hf_hist_tail) {
        free(acc_f); free(acc_w); free(m_span); free(r_scores); free(p_local); free(hf_hist_tail);
        free(hf_raw); free(hw_raw); free(surprise_bt);
        free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t b = 0; b < B; ++b) {
        uint8_t* recent = state->recent_bytes + (size_t)b * (size_t)SCAR_RECENT_BYTES_CAP;
        uint32_t rlen = state->recent_len[b];
        if (rlen > SCAR_RECENT_BYTES_CAP) rlen = SCAR_RECENT_BYTES_CAP;
        const uint8_t* seq = byte_ids + (size_t)b * (size_t)T;

        /* Reconstruct hf at t = -1 from recent_bytes when continuing a causal stream */
        if (rlen > 0u) {
            scar_frontend_reconstruct_hist_tail_f32(
                recent, rlen, eng->byte_form_poles, V, df, ngram_w, hf_hist_tail);
        }

        uint32_t prev_plen = state->f2_patch_len[b];
        float prev_s_raw   = (prev_plen > 0u) ? scar_core_clamp_unit_f32(state->f2_prev_s_raw[b]) : 0.0f;
        uint32_t patch_len = prev_plen;
        uint32_t p_cnt_b = 0u;
        uint32_t p_base_b = pulse_offsets[b];

        for (uint32_t t = 0; t < T; ++t) {
            int ti = (int)t;
            uint8_t tok_t = seq[t] % V;

            float* hf_cur = hf_raw + ((size_t)b * T + t) * df;
            float* hw_cur = hw_raw + ((size_t)b * T + t) * dw;
            scar_frontend_wave_rep_morpheme_step_f32(
                recent, rlen, seq, ti,
                eng->byte_form_poles, eng->byte_world_poles, df, dw, V, ngram_w,
                acc_f, acc_w, m_span, NULL, NULL, hf_cur, hw_cur
            );

            /* Tsallis-1.5 Reflex Surprise + 0.80 FIR Closure */
            float s_raw = 1.0f;
            const float* hf_prev = (t > 0u) ? (hf_cur - df) : ((rlen > 0u) ? hf_hist_tail : NULL);
            if (hf_prev != NULL) {
                for (uint32_t v = 0; v < V; ++v) {
                    r_scores[v] = scar_sanitize_f32(reflex_temp * scar_simd_dot_f32(hf_prev, eng->reflex_poles + (size_t)v * df, (int)df));
                }
                scar_tsallis15_probs_f32(r_scores, p_local, NULL, (int)V);
                s_raw = scar_core_clamp_unit_f32(1.0f - p_local[tok_t]);
            }
            /* F2 Pass 1: Single-source 0.80 FIR Closure + Causal Pulse Boundary Detection */
            float s_fin = 0.0f;
            int brk = scar_core_f2_boundary_step_f32(
                seq[t], s_raw, t, prev_plen,
                eng->cfg.f2_coalesce_theta, eng->cfg.f2_max_patch_bytes,
                &prev_s_raw, &patch_len, &s_fin
            );
            surprise_bt[(size_t)b * T + t] = s_fin;
            is_break_bt[(size_t)b * T + t] = (uint8_t)brk;
            p_cnt_b += (uint32_t)brk;
            byte_to_pulse[(size_t)b * T + t] = p_base_b + p_cnt_b - 1u;
        }

        state->f2_prev_s_raw[b] = prev_s_raw;
        state->f2_patch_len[b]  = patch_len;
        pulse_offsets[b + 1u] = p_base_b + p_cnt_b;

        /* Update 64-byte causal boundary ring (1x pass, zero replay!) */
        scar_recent_bytes_push_u8(recent, &state->recent_len[b], seq, T);
    }

    free(acc_f); free(acc_w); free(m_span); free(r_scores); free(p_local); free(hf_hist_tail);

    const uint32_t T_pulsos = pulse_offsets[B];
    if (out_num_pulses != NULL) {
        *out_num_pulses = T_pulsos;
    }

    /* F2 Pass 2: Physical Compaction into [T_pulsos, D] */
    float*   hf_p           = (float*)calloc((size_t)T_pulsos * df, sizeof(float));
    float*   hw_p           = (float*)calloc((size_t)T_pulsos * dw, sizeof(float));
    float*   bus_p          = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float*   pulse_surprise = (float*)calloc((size_t)T_pulsos, sizeof(float));
    uint8_t* pulse_ctrl     = (uint8_t*)calloc((size_t)T_pulsos, sizeof(uint8_t));

    if (!hf_p || !hw_p || !bus_p || !pulse_surprise || !pulse_ctrl) {
        free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
        free(hf_raw); free(hw_raw); free(surprise_bt);
        free(is_break_bt); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t b = 0; b < B; ++b) {
        uint32_t span_cnt = 0u;
        uint32_t cur_p = 0u;
        for (uint32_t t = 0; t < T; ++t) {
            size_t bt = (size_t)b * T + t;
            uint32_t p = byte_to_pulse[bt];
            float* pf = hf_p + (size_t)p * df;
            float* pw = hw_p + (size_t)p * dw;
            const float* rf = hf_raw + bt * df;
            const float* rw = hw_raw + bt * dw;

            if (is_break_bt[bt]) {
                if (span_cnt > 1u) {
                    pulse_surprise[cur_p] /= (float)span_cnt;
                }
                memcpy(pf, rf, df * sizeof(float));
                memcpy(pw, rw, dw * sizeof(float));
                pulse_surprise[p] = surprise_bt[bt];
                pulse_ctrl[p] = byte_ids[bt];
                cur_p = p;
                span_cnt = 1u;
            } else {
                for (uint32_t d = 0; d < df; ++d) pf[d] = SCAR_F2_POOL_DECAY_F32 * pf[d] + rf[d];
                for (uint32_t d = 0; d < dw; ++d) pw[d] = SCAR_F2_POOL_DECAY_F32 * pw[d] + rw[d];
                pulse_surprise[p] += surprise_bt[bt];
                span_cnt++;
            }
        }
        if (span_cnt > 1u) {
            pulse_surprise[cur_p] /= (float)span_cnt;
        }
    }
    for (uint32_t p = 0; p < T_pulsos; ++p) {
        scar_unit_row_2e_f32(hf_p + (size_t)p * df, hf_p + (size_t)p * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
        float* hwp = hw_p + (size_t)p * dw;
        scar_unit_row_2e_f32(hwp, hwp, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        /* Mandatory GoldenSlice language-nullspace projection (P_perp_lang = I - U_lang^T U_lang) */
        if (eng->golden_u_lang != NULL) {
            scar_goldenslice_project_f32(hwp, eng->golden_u_lang, dw, 1, hwp);
        }
    }

    uint64_t win_g0 = 0ULL, win_s1 = 0ULL, win_s2 = 0ULL, win_uscar_hits = 0ULL;
    for (uint32_t p = 0u; p < T_pulsos; ++p) {
        float surp = pulse_surprise[p];
        if (surp < eng->cfg.s1_g0_theta) {
            ++win_g0;
        } else if (surp < eng->cfg.s2_surprise_theta) {
            ++win_s1;
        } else {
            ++win_s2;
        }
    }

    free(surprise_bt);
    free(is_break_bt);

    /* ------------------------------------------------------------------------
     * Stage 2: SCache O(1) Associative Bus on T_pulsos (delta_bytes == 0!)
     * ------------------------------------------------------------------------ */
    uint32_t in_qkv  = eng->bus_qkv.cols;
    uint32_t out_qkv = eng->bus_qkv.rows;
    const int run_tricompass =
        (eng->cfg.lean_mode == 0u &&
         eng->tri_compass.codes_u8 != NULL &&
         eng->golden_u_lang != NULL &&
         state->h_origin != NULL &&
         state->h_prev != NULL) ? 1 : 0;

    float* x_qkv   = (float*)calloc((size_t)T_pulsos * in_qkv, sizeof(float));
    float* y_qkv   = (float*)calloc((size_t)T_pulsos * out_qkv, sizeof(float));
    float* q_all   = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float* k_all   = (float*)calloc((size_t)T_pulsos * dk, sizeof(float));
    float* v_all   = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* bet_all = (float*)calloc((size_t)T_pulsos * G, sizeof(float));
    float* wy_out  = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* uscar_d = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
    float* tri_in  = run_tricompass ? (float*)calloc((size_t)T_pulsos * (3u * dw), sizeof(float)) : NULL;
    float* tri_out = (float*)calloc((size_t)T_pulsos * db, sizeof(float));

    if (!x_qkv || !y_qkv || !q_all || !k_all || !v_all || !bet_all || !wy_out || !uscar_d ||
        (run_tricompass && !tri_in) || !tri_out) {
        free(x_qkv); free(y_qkv); free(q_all); free(k_all); free(v_all);
        free(bet_all); free(wy_out); free(uscar_d); free(tri_in); free(tri_out);
        free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
        free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t p = 0; p < T_pulsos; ++p) {
        memcpy(x_qkv + (size_t)p * in_qkv,      hf_p + (size_t)p * df, df * sizeof(float));
        memcpy(x_qkv + (size_t)p * in_qkv + df, hw_p + (size_t)p * dw, dw * sizeof(float));
    }
    scar_simd_e8_ms_ternary_gemm_f32(
        x_qkv, eng->bus_qkv.codes_u8, eng->bus_qkv.shells_u16, eng->bus_qkv.tern_a, eng->bus_qkv.tern_b,
        eng->signs_in, eng->bus_qkv.tau_base, eng->bus_qkv.gamma_scar,
        y_qkv, (int)T_pulsos, (int)out_qkv, (int)in_qkv, (int)eng->bus_qkv.rank
    );

    if (eng->has_uscar && eng->uscar_mmap.base_ptr != NULL && eng->uscar_mmap.byte_len >= sizeof(UScarHeaderV2)) {
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, eng->uscar_mmap.base_ptr, sizeof(uhdr));
        if (uhdr.d_world == dw && uhdr.d_bus == db) {
            uscar_v2_query_o1_cpu(&eng->uscar_mmap, hw_p, (int)T_pulsos, uscar_d, NULL);
            for (uint32_t p = 0u; p < T_pulsos; ++p) {
                const float* ur = uscar_d + (size_t)p * db;
                double norm2 = 0.0;
                for (uint32_t d = 0u; d < db; ++d) {
                    double v = (double)ur[d];
                    norm2 += v * v;
                }
                if (norm2 > 0.0) {
                    ++win_uscar_hits;
                }
            }
        }
    }

    uint32_t d_sub = db / G;
    uint32_t rl = state->ring_len;
    uint32_t bslots = state->biorth_slots;
    uint32_t raw_bbuckets = state->biorth_buckets;
    uint32_t bbuckets = (raw_bbuckets > 0u && bslots >= raw_bbuckets) ? raw_bbuckets : 1u;
    uint32_t slots_per_bkt = (bslots > 0u) ? (bslots / bbuckets) : 0u;

    float* k_clean_tmp = (float*)malloc(dk * sizeof(float));
    float* ring_rd_tmp = (float*)malloc(db * sizeof(float));
    float* biorth_rd_tmp = (float*)malloc(db * sizeof(float));
    double* bio_chol_scratch = NULL;
    if (slots_per_bkt > 64u) {
        size_t spb = (size_t)slots_per_bkt;
        if (spb <= (SIZE_MAX / sizeof(double)) / (spb + 2u)) {
            bio_chol_scratch = (double*)malloc((spb * spb + 2u * spb) * sizeof(double));
        }
    }
    if (!k_clean_tmp || !ring_rd_tmp || !biorth_rd_tmp || (slots_per_bkt > 64u && !bio_chol_scratch)) {
        free(k_clean_tmp); free(ring_rd_tmp); free(biorth_rd_tmp); free(bio_chol_scratch);
        free(x_qkv); free(y_qkv); free(q_all); free(k_all); free(v_all);
        free(bet_all); free(wy_out); free(uscar_d); free(tri_in); free(tri_out);
        free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
        free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }

    for (uint32_t b = 0; b < B; ++b) {
        uint32_t p0 = pulse_offsets[b];
        uint32_t p1 = pulse_offsets[b + 1u];

        float* k_prev = state->k_prev + (size_t)b * dk;
        float* h_orig = run_tricompass ? (state->h_origin + (size_t)b * dw) : NULL;
        float* h_prev = run_tricompass ? (state->h_prev + (size_t)b * dw) : NULL;

        if (state->has_prev_key[b]) {
            (void)scar_sanitize_state_unit_vec_f32(k_prev, dk);
        }
        /* Check if h_origin is initialized (also repairs poisoned NaN/Inf/FLT_MAX state vectors) */
        float orig_n2 = run_tricompass ? scar_sanitize_state_unit_vec_f32(h_orig, dw) : 0.0f;
        if (run_tricompass) {
            (void)scar_sanitize_state_unit_vec_f32(h_prev, dw);
        }
        int in_prompt = (orig_n2 < SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32) ? 1 : 0;

        /* Pre-process Q, K (optional Behrens-Scharf + 1-hop causal binding), V, beta, ProperTime SO(2), and Tri-Compass */
        for (uint32_t p = p0; p < p1; ++p) {
            const float* yrow = y_qkv + (size_t)p * out_qkv;
            float* qp = q_all + (size_t)p * dk;
            float* kp = k_all + (size_t)p * dk;
            float* vp = v_all + (size_t)p * db;
            float* bp = bet_all + (size_t)p * G;

            scar_unit_row_2e_f32(yrow, qp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
            if (eng->cfg.lean_mode == 0u && eng->behrens_scharf != NULL) {
                scar_behrens_scharf_clean(eng->behrens_scharf, dk, qp, qp);
            }

            scar_unit_row_2e_f32(yrow + dk, k_clean_tmp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
            if (eng->cfg.lean_mode == 0u && eng->behrens_scharf != NULL) {
                scar_behrens_scharf_clean(eng->behrens_scharf, dk, k_clean_tmp, k_clean_tmp);
            }

            if (state->has_prev_key[b]) {
                for (uint32_t d = 0; d < dk; ++d) kp[d] = SCAR_KEY_1HOP_CUR_W_F32 * k_clean_tmp[d];
                scar_add_rolled64(kp, k_prev, dk, (int)SCAR_KEY_1HOP_ROLL_SHIFT, SCAR_KEY_1HOP_PREV_W_F32);
                scar_unit_row_2e_f32(kp, kp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
            } else {
                memcpy(kp, k_clean_tmp, dk * sizeof(float));
                state->has_prev_key[b] = 1u;
            }
            memcpy(k_prev, k_clean_tmp, dk * sizeof(float));

            /* Zero-preserving saturation on V (FP64-accumulated, immune to >1e19f float overflow) */
            const float* v_raw = yrow + 2u * dk;
            (void)scar_zero_preserving_sat_vec_f32(v_raw, vp, db);

            const float* b_raw = yrow + 2u * dk + db;
            float surp = pulse_surprise[p];
            for (uint32_t g = 0; g < G; ++g) {
                bp[g] = scar_core_wy_beta_f32(surp, b_raw[g]);
            }
            float pt_prev = scar_core_clamp_proper_time_f32(state->proper_time[b]);
            float prop_t  = scar_core_clamp_proper_time_f32(pt_prev + surp);
            state->proper_time[b] = prop_t;

            /* Optional Block-64 planar SO(2) proper-time phase rotation on hf_p[p] (AFTER x_qkv / BUS_QKV_E8!
             * Pairing (b64 + k, b64 + 32 + k) with inv_freq(k, 64) preserves exact 64->128+ isometric expansion!) */
            if (eng->cfg.enable_proper_time_phase != 0u) {
                scar_proper_time_so2_rotate_block64_f32(hf_p + (size_t)p * df, df, prop_t);
            }

            /* Tri-Compass + GoldenSlice (skipped cleanly in lean_mode or when absent!) */
            if (run_tricompass) {
                const float* hwp = hw_p + (size_t)p * dw;
                if (pulse_ctrl[p] == SCAR_CTRL_PROMPT_START_U8) {
                    memcpy(h_orig, hwp, dw * sizeof(float));
                    in_prompt = 1;
                } else if (in_prompt) {
                    for (uint32_t d = 0; d < dw; ++d) h_orig[d] += hwp[d];
                    scar_unit_row_2e_f32(h_orig, h_orig, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                    if (pulse_ctrl[p] == SCAR_CTRL_PROMPT_END_U8) {
                        in_prompt = 0;
                    }
                }

                float* t_row = tri_in + (size_t)p * (3u * dw);
                scar_tricompass_build_f32(hwp, eng->golden_u_lang, h_orig, h_prev, dw, t_row);
            }
        }

        /* Chunkwise WY scan across [p0 .. p1) in chunks of wy_chunk_size (<= 64).
         * In MH mode, build per-head unit_2e (q_wy, k_wy) per chunk while keeping q_all/k_all globally unit for Ring/Biorth! */
        const int is_mh_bus = (eng->cfg.enable_scache_mh != 0u) ? 1 : 0;
        const uint32_t wf_kdim = scar_core_wy_head_key_dim(dk, is_mh_bus);
        uint32_t c_sz = (eng->cfg.wy_chunk_size > 0u && eng->cfg.wy_chunk_size <= 64u) ? eng->cfg.wy_chunk_size : 64u;
        float* q_mh_chk = is_mh_bus ? (float*)malloc((size_t)c_sz * dk * sizeof(float)) : NULL;
        float* k_mh_chk = is_mh_bus ? (float*)malloc((size_t)c_sz * dk * sizeof(float)) : NULL;
        if (is_mh_bus && (q_mh_chk == NULL || k_mh_chk == NULL)) {
            free(q_mh_chk); free(k_mh_chk);
            free(k_clean_tmp); free(ring_rd_tmp); free(biorth_rd_tmp); free(bio_chol_scratch);
            free(x_qkv); free(y_qkv); free(q_all); free(k_all); free(v_all);
            free(bet_all); free(wy_out); free(uscar_d); free(tri_in); free(tri_out);
            free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
            free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
            return -1;
        }
        for (uint32_t pc = p0; pc < p1; pc += c_sz) {
            uint32_t clen = p1 - pc;
            if (clen > c_sz) clen = c_sz;
            const float* q_use = q_all + (size_t)pc * dk;
            const float* k_use = k_all + (size_t)pc * dk;
            if (is_mh_bus) {
                for (uint32_t c = 0u; c < clen; ++c) {
                    const float* qs = q_all + (size_t)(pc + c) * dk;
                    const float* ks = k_all + (size_t)(pc + c) * dk;
                    float* qd = q_mh_chk + (size_t)c * dk;
                    float* kd = k_mh_chk + (size_t)c * dk;
                    for (uint32_t h = 0u; h < G; ++h) {
                        scar_unit_row_2e_f32(qs + (size_t)h * SCAR_MH_HEAD_DIM, qd + (size_t)h * SCAR_MH_HEAD_DIM, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
                        scar_unit_row_2e_f32(ks + (size_t)h * SCAR_MH_HEAD_DIM, kd + (size_t)h * SCAR_MH_HEAD_DIM, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
                    }
                }
                q_use = q_mh_chk;
                k_use = k_mh_chk;
            }
            for (uint32_t g = 0; g < G; ++g) {
                float* w_g = state->w_fast + ((size_t)b * G + g) * d_sub * wf_kdim;
                scar_chunkwise_wy_subspace_step(
                    w_g,
                    q_use,
                    k_use,
                    v_all + (size_t)pc * db,
                    bet_all + (size_t)pc * G,
                    (int)clen, d_sub, db, dk, G, g, is_mh_bus,
                    wy_out + (size_t)pc * db
                );
            }
        }
        free(q_mh_chk);
        free(k_mh_chk);
    }

    /* Batch Tri-Compass E8 GEMM across all T_pulsos (skipped when run_tricompass == 0; tri_out remains 0) */
    if (run_tricompass) {
        scar_simd_e8_ms_ternary_gemm_f32(
            tri_in, eng->tri_compass.codes_u8, eng->tri_compass.shells_u16, eng->tri_compass.tern_a, eng->tri_compass.tern_b,
            eng->signs_in, eng->tri_compass.tau_base, eng->tri_compass.gamma_scar,
            tri_out, (int)T_pulsos, (int)db, (int)(3u * dw), (int)eng->tri_compass.rank
        );
    }

    /* Causal SlidingRing + Cached BiorthogonalDualWheel Read/Write + Zero-Preserving Saturation */
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t p0 = pulse_offsets[b];
        uint32_t p1 = pulse_offsets[b + 1u];

        float* r_keys = (rl > 0u && state->ring_keys) ? (state->ring_keys + (size_t)b * rl * dk) : NULL;
        float* r_vals = (rl > 0u && state->ring_vals) ? (state->ring_vals + (size_t)b * rl * db) : NULL;
        uint8_t* r_valid = (rl > 0u && state->ring_valid) ? (state->ring_valid + (size_t)b * rl) : NULL;

        float* b_keys = (bslots > 0u && state->biorth_keys) ? (state->biorth_keys + (size_t)b * bslots * dk) : NULL;
        float* b_duals = (bslots > 0u && state->biorth_dual_keys) ? (state->biorth_dual_keys + (size_t)b * bslots * dk) : NULL;
        float* b_vals = (bslots > 0u && state->biorth_vals) ? (state->biorth_vals + (size_t)b * bslots * db) : NULL;
        float* b_wanc = (bslots > 0u && state->biorth_world_anchors) ? (state->biorth_world_anchors + (size_t)b * bslots * dw) : NULL;
        float* b_sal  = (bslots > 0u && state->biorth_salience) ? (state->biorth_salience + (size_t)b * bslots) : NULL;
        uint8_t* b_val = (bslots > 0u && state->biorth_valid) ? (state->biorth_valid + (size_t)b * bslots) : NULL;

        for (uint32_t p = p0; p < p1; ++p) {
            const float* qp = q_all + (size_t)p * dk;
            const float* kp = k_all + (size_t)p * dk;
            const float* vp = v_all + (size_t)p * db;
            float surp = pulse_surprise[p];

            /* 1 & 2. SlidingRing spherical cap + Cached BiorthogonalDualWheel readout */
            scar_readout_ring_and_biorth_f32(
                qp, r_keys, r_vals, r_valid, rl,
                b_keys, b_duals, b_vals, b_val, bslots,
                dk, db, ring_rd_tmp, biorth_rd_tmp
            );

            /* 3. Causal updates to Ring & Biorthogonal Shock Bank */
            if (rl > 0u && r_keys && r_vals && r_valid && state->ring_head &&
                scar_core_ring_should_write_f32(surp, eng->cfg.s1_g0_theta, eng->cfg.enable_scache_mh != 0u)) {
                uint32_t hd = state->ring_head[b] % rl;
                memcpy(r_keys + (size_t)hd * dk, kp, dk * sizeof(float));
                memcpy(r_vals + (size_t)hd * db, vp, db * sizeof(float));
                r_valid[hd] = 1u;
                state->ring_head[b] = (hd + 1u) % rl;
            }

            if (bslots > 0u && slots_per_bkt > 0u && b_keys && b_duals && b_vals && b_wanc && b_sal && b_val &&
                surp >= eng->cfg.s2_surprise_theta) {
                /* Deterministic spherical sign-hash bucket */
                uint32_t hbits = 0u;
                for (uint32_t bit = 0; bit < SCAR_BIORTH_HASH_BITS && (bit * SCAR_BIORTH_HASH_STRIDE) < dk; ++bit) {
                    if (kp[bit * SCAR_BIORTH_HASH_STRIDE] >= 0.0f) hbits |= (1u << bit);
                }
                uint32_t bkt = hbits % bbuckets;
                uint32_t s_base = bkt * slots_per_bkt;
                uint32_t best_s = s_base;
                float min_sal = FLT_MAX;
                int found_empty = 0;
                for (uint32_t s = s_base; s < s_base + slots_per_bkt; ++s) {
                    if (!b_val[s]) {
                        if (!found_empty) {
                            best_s = s;
                            min_sal = -1.0f;
                            found_empty = 1;
                        }
                        continue;
                    }
                    float bs_v = scar_core_biorth_decay_salience_f32(b_sal[s]);
                    b_sal[s] = bs_v;
                    if (!found_empty && bs_v < min_sal) {
                        min_sal = bs_v;
                        best_s = s;
                    }
                }
                if (min_sal < surp) {
                    memcpy(b_keys + (size_t)best_s * dk, kp, dk * sizeof(float));
                    memcpy(b_vals + (size_t)best_s * db, vp, db * sizeof(float));
                    memcpy(b_wanc + (size_t)best_s * dw, hw_p + (size_t)p * dw, dw * sizeof(float));
                    b_sal[best_s] = surp;
                    b_val[best_s] = 1u;
                    /* Refresh ONLY bucket bkt's cached dual keys! */
                    scar_refresh_biorth_bucket_duals(
                        b_keys + (size_t)s_base * dk,
                        b_duals + (size_t)s_base * dk,
                        b_val + s_base,
                        slots_per_bkt,
                        dk,
                        bio_chol_scratch
                    );
                }
            }

            /* 4. Combine all SCache O(1) tiers + Tri-Compass + USCARv2 with zero-preserving saturation */
            float* bus_dst = bus_p + (size_t)p * db;
            const float* wy_p  = wy_out + (size_t)p * db;
            const float* tri_p = tri_out + (size_t)p * db;
            const float* usc_p = uscar_d + (size_t)p * db;
            double raw_n2 = 0.0;
            for (uint32_t d = 0; d < db; ++d) {
                float rv = scar_sanitize_f32(tier_w0 * scar_sanitize_f32(wy_p[d]))
                         + scar_sanitize_f32(tier_w1 * scar_sanitize_f32(ring_rd_tmp[d]))
                         + scar_sanitize_f32(tier_w2 * scar_sanitize_f32(biorth_rd_tmp[d]))
                         + (run_tricompass ? (SCAR_TRICOMPASS_BUS_MIX_F32 * scar_sanitize_f32(tri_p[d])) : 0.0f)
                         + scar_sanitize_f32(usc_p[d]);
                rv = scar_sanitize_f32(rv);
                bus_dst[d] = rv;
                raw_n2 += (double)rv * (double)rv;
            }
            float sat_scale = (float)scar_sat_scale_from_n2_f64(raw_n2);
            for (uint32_t d = 0; d < db; ++d) {
                bus_dst[d] *= sat_scale;
            }
        }
    }

    free(k_clean_tmp); free(ring_rd_tmp); free(biorth_rd_tmp); free(bio_chol_scratch);
    free(x_qkv); free(y_qkv); free(q_all); free(k_all); free(v_all);
    free(bet_all); free(wy_out); free(uscar_d); free(tri_in); free(tri_out);

    /* ------------------------------------------------------------------------
     * Stage 3: S1 / S2 / Gate G0 Active-Only Symplectic Macro-Cycles (0 .. M-1)
     * ------------------------------------------------------------------------ */
    uint32_t* act_idx = (uint32_t*)malloc((size_t)T_pulsos * sizeof(uint32_t));
    if (act_idx == NULL) {
        free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
        free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
        return -1;
    }
    uint32_t rb = eng->cfg.base_rank;
    uint32_t rm = eng->cfg.mos_rank;
    uint32_t tk = (eng->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) ? SCAR_MOS_MAX_TOPK : eng->cfg.mos_top_k;
    uint32_t max_r_tot = rb + tk * rm + 4u;
    uint32_t max_d_fw  = (df > dw) ? df : dw;

    for (uint32_t m = 0; m < M; ++m) {
        const ScarCycleView* cv = &eng->cycles[m];

        /* Optional Interleaved Multi-Head Pure-WY SCache Stage BEFORE cycle m (all T_pulsos, BEFORE m_act == 0 skip!) */
        if (cv->has_mem_qkv && state->w_fast_inner != NULL && T_pulsos > 0u) {
            const uint32_t im_in  = df + dw;
            const uint32_t im_out = cv->mem_qkv.rows;
            const uint32_t c_sz   = (eng->cfg.wy_chunk_size > 0u && eng->cfg.wy_chunk_size <= 64u) ? eng->cfg.wy_chunk_size : 64u;
            float* im_x    = (float*)malloc((size_t)T_pulsos * im_in * sizeof(float));
            float* im_yqkv = (float*)malloc((size_t)T_pulsos * im_out * sizeof(float));
            float* im_q    = (float*)malloc((size_t)T_pulsos * dk * sizeof(float));
            float* im_k    = (float*)malloc((size_t)T_pulsos * dk * sizeof(float));
            float* im_v    = (float*)malloc((size_t)T_pulsos * db * sizeof(float));
            float* im_bet  = (float*)malloc((size_t)T_pulsos * G * sizeof(float));
            float* im_wy   = (float*)calloc((size_t)T_pulsos * db, sizeof(float));
            float* im_sat  = (float*)malloc((size_t)db * sizeof(float));
            if (!im_x || !im_yqkv || !im_q || !im_k || !im_v || !im_bet || !im_wy || !im_sat) {
                free(im_x); free(im_yqkv); free(im_q); free(im_k); free(im_v); free(im_bet); free(im_wy); free(im_sat);
                free(act_idx);
                free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
                free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
                return -1;
            }
            for (uint32_t p = 0u; p < T_pulsos; ++p) {
                memcpy(im_x + (size_t)p * im_in,      hf_p + (size_t)p * df, df * sizeof(float));
                memcpy(im_x + (size_t)p * im_in + df, hw_p + (size_t)p * dw, dw * sizeof(float));
            }
            scar_simd_e8_ms_ternary_gemm_f32(
                im_x, cv->mem_qkv.codes_u8, cv->mem_qkv.shells_u16, cv->mem_qkv.tern_a, cv->mem_qkv.tern_b,
                eng->signs_in, cv->mem_qkv.tau_base, cv->mem_qkv.gamma_scar,
                im_yqkv, (int)T_pulsos, (int)im_out, (int)im_in, (int)cv->mem_qkv.rank
            );
            for (uint32_t p = 0u; p < T_pulsos; ++p) {
                const float* yrow = im_yqkv + (size_t)p * im_out;
                float* qp = im_q + (size_t)p * dk;
                float* kp = im_k + (size_t)p * dk;
                for (uint32_t h = 0u; h < G; ++h) {
                    scar_unit_row_2e_f32(yrow + (size_t)h * SCAR_MH_HEAD_DIM,      qp + (size_t)h * SCAR_MH_HEAD_DIM, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(yrow + dk + (size_t)h * SCAR_MH_HEAD_DIM, kp + (size_t)h * SCAR_MH_HEAD_DIM, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
                }
                (void)scar_zero_preserving_sat_vec_f32(yrow + 2u * dk, im_v + (size_t)p * db, db);
                const float* b_raw = yrow + 2u * dk + db;
                float surp = pulse_surprise[p];
                for (uint32_t g = 0u; g < G; ++g) {
                    im_bet[(size_t)p * G + g] = scar_core_wy_beta_f32(surp, b_raw[g]);
                }
            }
            float* w_stage = state->w_fast_inner + (size_t)cv->mem_stage_idx * (size_t)B * (size_t)db * (size_t)SCAR_MH_HEAD_DIM;
            for (uint32_t b = 0u; b < B; ++b) {
                uint32_t p0 = pulse_offsets[b];
                uint32_t p1 = pulse_offsets[b + 1u];
                for (uint32_t pc = p0; pc < p1; pc += c_sz) {
                    uint32_t clen = p1 - pc;
                    if (clen > c_sz) clen = c_sz;
                    for (uint32_t g = 0u; g < G; ++g) {
                        float* w_g = w_stage + ((size_t)b * G + g) * d_sub * SCAR_MH_HEAD_DIM;
                        scar_chunkwise_wy_subspace_step(
                            w_g,
                            im_q + (size_t)pc * dk,
                            im_k + (size_t)pc * dk,
                            im_v + (size_t)pc * db,
                            im_bet + (size_t)pc * G,
                            (int)clen, d_sub, db, dk, G, g, 1,
                            im_wy + (size_t)pc * db
                        );
                    }
                }
            }
            for (uint32_t p = 0u; p < T_pulsos; ++p) {
                (void)scar_zero_preserving_sat_vec_f32(im_wy + (size_t)p * db, im_sat, db);
                float* bp = bus_p + (size_t)p * db;
                for (uint32_t d = 0u; d < db; ++d) {
                    bp[d] = scar_sanitize_f32(bp[d] + SCAR_MH_STAGE_RES_SCALE_F32 * im_sat[d]);
                }
            }
            free(im_x); free(im_yqkv); free(im_q); free(im_k); free(im_v); free(im_bet); free(im_wy); free(im_sat);
        }

        /* Gate G0 (< s1_g0_theta) bypasses ALL cycles (0 GEMMs!);
         * S1 ([s1_g0_theta, s2_surprise_theta)) runs m == 0 only;
         * S2 (>= s2_surprise_theta) runs all m = 0 .. M-1! */
        float min_theta = (m == 0u) ? eng->cfg.s1_g0_theta : eng->cfg.s2_surprise_theta;
        uint32_t m_act = 0u;
        for (uint32_t p = 0; p < T_pulsos; ++p) {
            if (pulse_surprise[p] >= min_theta) {
                act_idx[m_act++] = p;
            }
        }
        if (m_act == 0u) {
            continue;
        }

        float tau4[4];
        scar_encode_tau4((float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);

        uint32_t in_ff  = cv->flow_f.cols;
        uint32_t out_ff = cv->flow_f.rows;
        uint32_t in_fw  = cv->flow_w.cols;
        uint32_t out_fw = cv->flow_w.rows;
        uint32_t max_cond = (in_ff > in_fw) ? in_ff : in_fw;
        uint32_t max_out  = (out_ff > out_fw) ? out_ff : out_fw;

        float* cond_buf = (float*)calloc((size_t)m_act * max_cond, sizeof(float));
        float* gen_out  = (float*)calloc((size_t)m_act * max_out, sizeof(float));
        float* u_tot    = (float*)malloc((size_t)max_r_tot * max_d_fw * sizeof(float));
        float* v_tot    = (float*)malloc((size_t)max_r_tot * max_d_fw * sizeof(float));

        if (!cond_buf || !gen_out || !u_tot || !v_tot) {
            free(cond_buf); free(gen_out); free(u_tot); free(v_tot);
            free(act_idx);
            free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
            free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
            return -1;
        }

        /* 3a. FLOW_F + In-Generator 2-bit MoS -> Symplectic Cayley-Woodbury on hf_p */
        memset(cond_buf, 0, (size_t)m_act * in_ff * sizeof(float));
        for (uint32_t a = 0; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* c_row = cond_buf + (size_t)a * in_ff;
            memcpy(c_row,           hw_p + (size_t)p * dw, dw * sizeof(float));
            memcpy(c_row + dw,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(c_row + dw + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cv->flow_f.codes_u8, cv->flow_f.shells_u16, cv->flow_f.tern_a, cv->flow_f.tern_b,
            eng->signs_in, cv->flow_f.tau_base, cv->flow_f.gamma_scar,
            gen_out, (int)m_act, (int)out_ff, (int)in_ff, (int)cv->flow_f.rank
        );

        for (uint32_t a = 0; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* g_row = gen_out + (size_t)a * out_ff;
            int r_cur = 0;
            if (scar_op_is_active(cv->flow_f.tau_base, cv->flow_f.rank, cv->flow_f.gamma_scar)) {
                for (uint32_t r = 0; r < rb; ++r) {
                    scar_unit_row_2e_f32(g_row + (size_t)r * df, u_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(g_row + (size_t)(rb + r) * df, v_tot + (size_t)r * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int r_mos = scar_append_mos_in_generator_factors(
                &cv->mos_f, tk,
                hw_p + (size_t)p * dw, dw,
                cond_buf + (size_t)a * in_ff, dw + db,
                df,
                (eng->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * df,
                v_tot + (size_t)r_cur * df
            );
            if (r_cur + r_mos > 0) {
                scar_cayley_woodbury_schur_strang_step_f32(
                    hf_p + (size_t)p * df, u_tot, v_tot, (int)df, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT, 0, hf_p + (size_t)p * df
                );
            }
        }

        /* 3b. FLOW_W + In-Generator 2-bit MoS -> Symplectic Cayley-Woodbury on hw_p */
        memset(cond_buf, 0, (size_t)m_act * in_fw * sizeof(float));
        for (uint32_t a = 0; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            float* c_row = cond_buf + (size_t)a * in_fw;
            memcpy(c_row,           hf_p + (size_t)p * df, df * sizeof(float));
            memcpy(c_row + df,      bus_p + (size_t)p * db, db * sizeof(float));
            memcpy(c_row + df + db, tau4, 4u * sizeof(float));
        }
        scar_simd_e8_ms_ternary_gemm_f32(
            cond_buf, cv->flow_w.codes_u8, cv->flow_w.shells_u16, cv->flow_w.tern_a, cv->flow_w.tern_b,
            eng->signs_in, cv->flow_w.tau_base, cv->flow_w.gamma_scar,
            gen_out, (int)m_act, (int)out_fw, (int)in_fw, (int)cv->flow_w.rank
        );

        for (uint32_t a = 0; a < m_act; ++a) {
            uint32_t p = act_idx[a];
            const float* g_row = gen_out + (size_t)a * out_fw;
            int r_cur = 0;
            if (scar_op_is_active(cv->flow_w.tau_base, cv->flow_w.rank, cv->flow_w.gamma_scar)) {
                for (uint32_t r = 0; r < rb; ++r) {
                    scar_unit_row_2e_f32(g_row + (size_t)r * dw, u_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                    scar_unit_row_2e_f32(g_row + (size_t)(rb + r) * dw, v_tot + (size_t)r * dw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                }
                r_cur = (int)rb;
            }
            int r_mos = scar_append_mos_in_generator_factors(
                &cv->mos_w, tk,
                hf_p + (size_t)p * df, df,
                cond_buf + (size_t)a * in_fw, df + db,
                dw,
                (eng->cfg.enable_mos_dual_cone != 0u) ? 1 : 0,
                u_tot + (size_t)r_cur * dw,
                v_tot + (size_t)r_cur * dw
            );
            if (r_cur + r_mos > 0) {
                scar_cayley_woodbury_schur_strang_step_f32(
                    hw_p + (size_t)p * dw, u_tot, v_tot, (int)dw, r_cur + r_mos, SCAR_CAYLEY_FLOW_DT, 0, hw_p + (size_t)p * dw
                );
            }
        }

        /* 3c. Reversible FWHT-64 + BlockCayley Harmonic Mixer (skipped in lean_mode or when absent!) */
        if (eng->cfg.lean_mode == 0u && cv->mix_w.codes_u8 != NULL &&
            scar_op_is_active(cv->mix_w.tau_base, cv->mix_w.rank, cv->mix_w.gamma_scar)) {
            for (uint32_t a = 0; a < m_act; ++a) {
                uint32_t p = act_idx[a];
                float* c_row = cond_buf + (size_t)a * (df + db);
                memcpy(c_row,      hf_p + (size_t)p * df, df * sizeof(float));
                memcpy(c_row + df, bus_p + (size_t)p * db, db * sizeof(float));
            }
            scar_simd_e8_ms_ternary_gemm_f32(
                cond_buf, cv->mix_w.codes_u8, cv->mix_w.shells_u16, cv->mix_w.tern_a, cv->mix_w.tern_b,
                eng->signs_in, cv->mix_w.tau_base, cv->mix_w.gamma_scar,
                gen_out, (int)m_act, (int)dw, (int)(df + db), (int)cv->mix_w.rank
            );
            for (uint32_t a = 0; a < m_act; ++a) {
                uint32_t p = act_idx[a];
                scar_apply_block_cayley_harmonic_mix(hw_p + (size_t)p * dw, gen_out + (size_t)a * dw, dw, SCAR_BLOCK_CAYLEY_DT_MIX);
            }
        }

        if (eng->cfg.lean_mode == 0u && cv->mix_f.codes_u8 != NULL &&
            scar_op_is_active(cv->mix_f.tau_base, cv->mix_f.rank, cv->mix_f.gamma_scar)) {
            for (uint32_t a = 0; a < m_act; ++a) {
                uint32_t p = act_idx[a];
                float* c_row = cond_buf + (size_t)a * (dw + db);
                memcpy(c_row,      hw_p + (size_t)p * dw, dw * sizeof(float));
                memcpy(c_row + dw, bus_p + (size_t)p * db, db * sizeof(float));
            }
            scar_simd_e8_ms_ternary_gemm_f32(
                cond_buf, cv->mix_f.codes_u8, cv->mix_f.shells_u16, cv->mix_f.tern_a, cv->mix_f.tern_b,
                eng->signs_in, cv->mix_f.tau_base, cv->mix_f.gamma_scar,
                gen_out, (int)m_act, (int)df, (int)(dw + db), (int)cv->mix_f.rank
            );
            for (uint32_t a = 0; a < m_act; ++a) {
                uint32_t p = act_idx[a];
                scar_apply_block_cayley_harmonic_mix(hf_p + (size_t)p * df, gen_out + (size_t)a * df, df, SCAR_BLOCK_CAYLEY_DT_MIX);
            }
        }

        free(cond_buf);
        free(gen_out);
        free(u_tot);
        free(v_tot);
    }
    free(act_idx);

    /* ------------------------------------------------------------------------
     * Stage 4: SphericalCapSimplexHead Byte Readout & 0x00 Vacuum Abstention
     * ------------------------------------------------------------------------ */
    if (out_logits || out_probs || out_actions) {
        float* hf_byte = (float*)malloc(((size_t)df + 2ULL * (size_t)V) * sizeof(float));
        if (hf_byte == NULL) {
            free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
            free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
            return -1;
        }
        float* tmp_l = hf_byte + df;
        float* tmp_p = tmp_l + V;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t t = 0; t < T; ++t) {
                size_t bt = (size_t)b * T + t;
                uint32_t p = byte_to_pulse[bt];
                const float* p_hf = hf_p + (size_t)p * df;
                const float* r_hf = hf_raw + bt * df;
                const float* p_hw = hw_p + (size_t)p * dw;
                const float* p_bs = bus_p + (size_t)p * db;

                for (uint32_t d = 0; d < df; ++d) {
                    hf_byte[d] = p_hf[d] + SCAR_HEAD_HF_RAW_SKIP_W_F32 * r_hf[d];
                }
                scar_unit_row_2e_f32(hf_byte, hf_byte, (int)df, SCAR_UNIT_NORM_EPS_F32);

                float* l_row = out_logits ? (out_logits + bt * V) : tmp_l;
                float* p_row = out_probs  ? (out_probs  + bt * V) : tmp_p;
                float max_world_support = SCAR_SCACHE_COS_INIT_F32;

                for (uint32_t v = 0; v < V; ++v) {
                    float cf = scar_simd_dot_f32(hf_byte, eng->out_form_anchors + (size_t)v * df, (int)df);
                    float cw = scar_simd_dot_f32(p_hw,    eng->out_world_anchors + (size_t)v * dw, (int)dw);
                    float cb = scar_simd_dot_f32(p_bs,    eng->out_bus_anchors + (size_t)v * db, (int)db);
                    float mix_sum = scar_sanitize_f32(mix_w0 * cf) + scar_sanitize_f32(mix_w1 * cw) + scar_sanitize_f32(mix_w2 * cb);
                    l_row[v] = scar_sanitize_f32(mix_sum);
                    if (v > 0u) {
                        float sup = scar_core_world_support_f32(cw, cb);
                        if (sup > max_world_support) max_world_support = sup;
                    }
                }
                {
                    float m8 = scar_top8_cap_margin_f32(l_row, V);
                    double t_eff = scar_adaptive_cap_temp_f64(head_temp, eng->head_scalars[SCAR_HS_CAP_GAIN], m8, NULL, NULL);
                    for (uint32_t v = 0; v < V; ++v) {
                        l_row[v] = scar_clamp_f64_to_f32(t_eff * (double)l_row[v]);
                    }
                }

                if (out_probs || out_actions) {
                    scar_tsallis15_probs_f32(l_row, p_row, NULL, (int)V);
                }

                if (out_actions) {
                    if (scar_core_vacuum_should_abstain_f32(max_world_support, eng->cfg.vacuum_kappa)) {
                        out_actions[bt] = 0u; /* Epistemic 0x00 Vacuum Abstention! */
                    } else {
                        float u_qmc = scar_core_noble8_qmc_u01_f32((uint64_t)bt, (int)V, 0);
                        uint32_t chosen_v = scar_tsallis15_select_qmc_u32(p_row, 0u, V, u_qmc);
                        out_actions[bt] = (chosen_v == 0u) ? 0u : scar_vocab_token_to_nonvac_byte(chosen_v);
                    }
                }
            }
        }
        free(hf_byte);
    }

    free(hf_p); free(hw_p); free(bus_p); free(pulse_surprise); free(pulse_ctrl);
    free(hf_raw); free(hw_raw); free(byte_to_pulse); free(pulse_offsets);
    {
        ScarCpuEngine* mut_eng = (ScarCpuEngine*)(uintptr_t)eng;
        mut_eng->last_g0_pulses  += win_g0;
        mut_eng->last_s1_pulses  += win_s1;
        mut_eng->last_s2_pulses  += win_s2;
        mut_eng->last_uscar_hits += win_uscar_hits;
    }
    return 0;
}

int scar_cpu_forward_sequence(
    const ScarCpuEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,        /* [B, T] */
    uint32_t B, uint32_t T,
    float* out_logits,              /* [B, T, V] pre-cap scores */
    float* out_probs,               /* [B, T, V] Tsallis-1.5 sparse probs */
    uint8_t* out_actions,           /* [B, T] Tsallis-1.5 + Noble-8 QMC 128-bit or 0x00 vacuum abstain! */
    uint32_t* out_num_pulses        /* Physical F2 compacted T_pulsos count! */
) {
    if (byte_ids == NULL || B == 0u || T == 0u ||
        (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX ||
        scar_cpu_validate_bus_state(eng, state, B) != 0) {
        return -1;
    }

    {
        ScarCpuEngine* mut_eng = (ScarCpuEngine*)(uintptr_t)eng;
        mut_eng->last_g0_pulses  = 0ULL;
        mut_eng->last_s1_pulses  = 0ULL;
        mut_eng->last_s2_pulses  = 0ULL;
        mut_eng->last_uscar_hits = 0ULL;
    }

    const uint32_t kMaxWindowT = 2048u;
    if (T <= kMaxWindowT) {
        return scar_cpu_forward_window(
            eng, state, byte_ids, B, T, out_logits, out_probs, out_actions, out_num_pulses
        );
    }

    const uint32_t V = eng->cfg.vocab_size;
    size_t win_bt = (size_t)B * (size_t)kMaxWindowT;
    uint8_t* win_bytes   = (uint8_t*)malloc(win_bt * sizeof(uint8_t));
    float*   win_logits  = (float*)malloc(win_bt * (size_t)V * sizeof(float));
    float*   win_probs   = (float*)malloc(win_bt * (size_t)V * sizeof(float));
    uint8_t* win_actions = (uint8_t*)malloc(win_bt * sizeof(uint8_t));
    if (!win_bytes || !win_logits || !win_probs || !win_actions) {
        free(win_bytes); free(win_logits); free(win_probs); free(win_actions);
        return -1;
    }

    uint32_t total_pulses = 0u;
    int rc = 0;
    for (uint64_t t0_64 = 0ULL; t0_64 < (uint64_t)T; t0_64 += (uint64_t)kMaxWindowT) {
        uint32_t t0 = (uint32_t)t0_64;
        uint32_t t_len = (T - t0 > kMaxWindowT) ? kMaxWindowT : (T - t0);
        for (uint32_t b = 0u; b < B; ++b) {
            memcpy(win_bytes + (size_t)b * t_len, byte_ids + (size_t)b * T + t0, t_len);
        }
        uint32_t win_pulses = 0u;
        rc = scar_cpu_forward_window(
            eng, state, win_bytes, B, t_len, win_logits, win_probs, win_actions, &win_pulses
        );
        if (rc != 0) {
            break;
        }
        total_pulses += win_pulses;
        for (uint32_t b = 0u; b < B; ++b) {
            if (out_logits) {
                memcpy(out_logits + ((size_t)b * T + t0) * V,
                       win_logits + ((size_t)b * t_len) * V,
                       (size_t)t_len * V * sizeof(float));
            }
            if (out_probs) {
                memcpy(out_probs + ((size_t)b * T + t0) * V,
                       win_probs + ((size_t)b * t_len) * V,
                       (size_t)t_len * V * sizeof(float));
            }
            if (out_actions) {
                memcpy(out_actions + (size_t)b * T + t0,
                       win_actions + (size_t)b * t_len,
                       t_len);
            }
        }
    }

    free(win_bytes);
    free(win_logits);
    free(win_probs);
    free(win_actions);
    if (rc == 0 && out_num_pulses != NULL) {
        *out_num_pulses = total_pulses;
    }
    return rc;
}

/* ============================================================================
 * 5. PointScarFlow 3D Deterministic Fibonacci S^2 -> Crystal Inference (<= 4 MiB)
 * ============================================================================ */

void scar_encode_world_prompt_f32(
    const float* byte_world_poles,
    uint32_t vocab_size,
    uint32_t d_world,
    const uint8_t* bytes,
    size_t len,
    float* out_world_unit
) {
    if (out_world_unit == NULL || d_world == 0u) {
        return;
    }
    memset(out_world_unit, 0, (size_t)d_world * sizeof(float));
    if (byte_world_poles == NULL || vocab_size == 0u || (d_world & 63u) != 0u) {
        return;
    }
    if (bytes == NULL || len == 0u) {
        scar_add_rolled64_f32(out_world_unit, byte_world_poles, d_world, 0, 1.0f);
    } else {
        float w = 1.0f;
        size_t limit = (len <= 64u) ? len : 64u;
        for (size_t k = 0u; k < limit; ++k) {
            uint32_t b = (uint32_t)bytes[len - 1u - k] % vocab_size;
            scar_add_rolled64_f32(
                out_world_unit,
                byte_world_poles + (size_t)b * (size_t)d_world,
                d_world,
                (int)((k * 5u) & 63u),
                w
            );
            w *= 0.92f;
        }
    }
    scar_unit_row_2e_f32(out_world_unit, out_world_unit, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
}

int scar_cpu_encode_world_prompt(
    const ScarCpuEngine* eng,
    const uint8_t* utf8_bytes,
    uint32_t len,
    float* out_z_world
) {
    if (eng == NULL || out_z_world == NULL) return -1;
    const uint32_t dw = eng->cfg.d_world;
    scar_encode_world_prompt_f32(
        eng->byte_world_poles, eng->cfg.vocab_size, dw, utf8_bytes, (size_t)len, out_z_world
    );
    if (eng->golden_u_lang != NULL) {
        scar_goldenslice_project_f32(out_z_world, eng->golden_u_lang, dw, 1, out_z_world);
    }
    return 0;
}

int scar_cpu_point_flow_3d_infer(
    const ScarCpuEngine* eng,
    const float* z_world,           /* [d_world] conditioning vector */
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz                  /* [num_points, 3] */
) {
    if (eng == NULL || z_world == NULL || num_points == 0u || num_steps == 0u || out_xyz == NULL ||
        eng->cfg.enable_point_3d == 0u ||
        eng->point3d_poles == NULL || eng->point3d_vel.codes_u8 == NULL) {
        return -1;
    }
#if SIZE_MAX <= UINT32_MAX * 16ULL
    if ((size_t)num_points > SIZE_MAX / (3u * sizeof(float))) {
        return -1;
    }
#endif

    const uint32_t dw = eng->cfg.d_world;
    const uint32_t in_vel = dw + 64u;
    const uint32_t tile_pts = 128u;

    /* Strict single workspace <= 4 MiB (actual size: tile_pts * (in_vel + 64) + dw < 1.1 MiB even at dw=2048!) */
    size_t ws_floats = (size_t)dw + (size_t)tile_pts * (size_t)(in_vel + 64u) + 64u;
    size_t ws_bytes = ws_floats * sizeof(float);
    if (ws_bytes > SCAR_P3D_MAX_WS_BYTES) {
        return -1;
    }

    float* ws = (float*)malloc(ws_bytes);
    if (ws == NULL) {
        return -1;
    }
    float* zw_u = ws;
    float* vel_in = zw_u + dw;
    float* vel_out = vel_in + (size_t)tile_pts * in_vel;

    scar_unit_row_2e_f32(z_world, zw_u, (int)dw, SCAR_UNIT_NORM_EPS_F32);

    /* Canonical Fibonacci sphere S^2 initialization (Zero-Gaussian!) */
    for (uint32_t i = 0; i < num_points; ++i) {
        scar_core_p3d_fibonacci_s2_point(i, num_points, out_xyz + (size_t)i * 3u);
    }

    /* Tsallis-1.5 spherical cap weights over the 16 structural 3D poles */
    const float* p_world = eng->point3d_poles;
    const float* p_dirs3 = eng->point3d_poles + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
    float pole_scores[SCAR_P3D_NUM_ANCHORS];
    float w_cap[SCAR_P3D_NUM_ANCHORS];
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        pole_scores[m] = SCAR_P3D_CAP_TEMP * scar_simd_dot_f32(zw_u, p_world + (size_t)m * dw, (int)dw);
    }
    scar_tsallis15_probs_f32(pole_scores, w_cap, NULL, (int)SCAR_P3D_NUM_ANCHORS);

    float target_centroid[3] = {0.0f, 0.0f, 0.0f};
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        target_centroid[0] += w_cap[m] * p_dirs3[m * 3 + 0];
        target_centroid[1] += w_cap[m] * p_dirs3[m * 3 + 1];
        target_centroid[2] += w_cap[m] * p_dirs3[m * 3 + 2];
    }

    float dt = 1.0f / (float)num_steps;
    for (uint32_t step = 0; step < num_steps; ++step) {
        float tau = (float)step * dt;

        for (uint64_t p0_64 = 0ULL; p0_64 < (uint64_t)num_points; p0_64 += (uint64_t)tile_pts) {
            uint32_t p0  = (uint32_t)p0_64;
            uint32_t cnt = num_points - p0;
            if (cnt > tile_pts) cnt = tile_pts;

            for (uint32_t k = 0; k < cnt; ++k) {
                const float* pt = out_xyz + (size_t)(p0 + k) * 3u;
                float* in_row = vel_in + (size_t)k * in_vel;
                memcpy(in_row, zw_u, dw * sizeof(float));

                float* emb64 = in_row + dw;
                scar_core_p3d_harmonic_embed64(pt[0], pt[1], pt[2], tau, emb64);
                scar_unit_row_2e_f32(emb64, emb64, 64, SCAR_UNIT_NORM_EPS_F32);
            }

            scar_simd_e8_ms_ternary_gemm_f32(
                vel_in, eng->point3d_vel.codes_u8, eng->point3d_vel.shells_u16, eng->point3d_vel.tern_a, eng->point3d_vel.tern_b,
                eng->signs_in, eng->point3d_vel.tau_base, eng->point3d_vel.gamma_scar,
                vel_out, (int)cnt, 64, (int)in_vel, (int)eng->point3d_vel.rank
            );

            for (uint32_t k = 0; k < cnt; ++k) {
                float* pt = out_xyz + (size_t)(p0 + k) * 3u;
                const float* vf = vel_out + (size_t)k * 64u;
                scar_point3d_ot_e8_step_f32(pt, vf, p_dirs3, w_cap, target_centroid, dt);
            }
        }
    }

    free(ws);
    return 0;
}

/* ============================================================================
 * 6. Speculative Ghost-Jump Lookahead + Repulsive Cosine Anti-Loop (< 8 MiB,
 *    Zero ScarBusStateO1 Clone, Zero ScarBusStateO1 Mutation, Zero Hot Malloc)
 * ============================================================================ */

/* ============================================================================
 * 10. Speculative Lookahead: VirtualGhostJumpDelta (S1 Frontier Scouts)
 *     Uses canonical ScarGhostArenaHeader & scar_ghost_arena_verify_header
 *     from scar_operator_core.h (Zero ScarBusStateO1 Clone/Mutation/Hot Malloc).
 * ============================================================================ */

int scar_ghost_jump_init(
    VirtualGhostJumpDelta* gj,
    uint32_t max_branches,
    uint32_t horizon_steps,
    uint32_t d_world
) {
    if (gj == NULL || max_branches == 0u || max_branches > SCAR_GHOST_MAX_BRANCHES ||
        horizon_steps == 0u || horizon_steps > SCAR_GHOST_MAX_HORIZON ||
        d_world < 64u || (d_world & 63u) != 0u || d_world > 4096u) {
        return -1;
    }
    memset(gj, 0, sizeof(*gj));

    uint32_t d_cap = (d_world >= 2048u) ? d_world : 2048u;
    size_t off = SCAR_ALIGN64(sizeof(ScarGhostArenaHeader));

    size_t o_cand     = off; off += SCAR_ALIGN64((size_t)max_branches * sizeof(uint8_t));
    size_t o_bseq     = off; off += SCAR_ALIGN64((size_t)max_branches * horizon_steps * sizeof(uint8_t));
    size_t o_pref_hw  = off; off += SCAR_ALIGN64((size_t)SCAR_GHOST_PREFIX_HIST_MAX * d_cap * sizeof(float));
    size_t o_bhw_flow = off; off += SCAR_ALIGN64((size_t)max_branches * horizon_steps * d_cap * sizeof(float));
    size_t o_bhw_raw  = off; off += SCAR_ALIGN64((size_t)max_branches * horizon_steps * d_cap * sizeof(float));
    size_t o_vdk      = off; off += SCAR_ALIGN64((size_t)(horizon_steps + 2u) * d_cap * sizeof(float));
    size_t o_vdu      = off; off += SCAR_ALIGN64((size_t)(horizon_steps + 2u) * d_cap * sizeof(float));
    size_t o_vgm      = off; off += SCAR_ALIGN64((size_t)(horizon_steps + 2u) * d_cap * sizeof(float));
    /* Work slab: 12*d_cap + 16384 caller (V<=2048 in-arena) + 55*d_cap eval_work <= 72*d_cap + 16384 */
    size_t work_floats = 72ULL * (size_t)d_cap + 16384ULL;
    size_t o_work     = off; off += SCAR_ALIGN64(work_floats * sizeof(float));

    /* Strict < 8 MiB arena footprint guarantee */
    if (off >= (8ULL * 1024ULL * 1024ULL)) {
        return -1;
    }

    void* arena = scar_aligned_alloc64(off);
    if (arena == NULL) {
        return -1;
    }
    memset(arena, 0, off);

    ScarGhostArenaHeader* hdr = (ScarGhostArenaHeader*)arena;
    hdr->magic              = SCAR_GHOST_ARENA_MAGIC;
    hdr->d_cap              = d_cap;
    hdr->max_branches       = max_branches;
    hdr->horizon_steps      = horizon_steps;
    hdr->off_cand_bytes     = o_cand;
    hdr->off_branch_seq     = o_bseq;
    hdr->off_pref_hw_raw    = o_pref_hw;
    hdr->off_branch_hw_flow = o_bhw_flow;
    hdr->off_branch_hw_raw  = o_bhw_raw;
    hdr->off_virt_dk        = o_vdk;
    hdr->off_virt_du        = o_vdu;
    hdr->off_virt_gm        = o_vgm;
    hdr->off_work_f32       = o_work;

    gj->max_branches   = max_branches;
    gj->horizon_steps  = horizon_steps;
    gj->d_world        = d_world;
    gj->byte_footprint = off;
    gj->delta_arena    = arena;
    return 0;
}

void scar_ghost_jump_free(VirtualGhostJumpDelta* gj) {
    if (gj == NULL) return;
    free(gj->delta_arena);
    memset(gj, 0, sizeof(*gj));
}

static void scar_ghost_append_recent64(uint8_t recent[SCAR_RECENT_BYTES_CAP], uint32_t* rlen_io, uint8_t b_new) {
    scar_recent_bytes_push_u8(recent, rlen_io, &b_new, 1u);
}

/* Computes single-step causal ByteShockFrontEnd (hf_raw, hw_raw) at the tail of recent64[0..rlen-1] */
static void scar_ghost_frontend_tail(
    const ScarCpuEngine* eng,
    const uint8_t recent[SCAR_RECENT_BYTES_CAP],
    uint32_t rlen,
    float* acc_f,
    float* acc_w,
    float* m_span,
    float* out_hf,
    float* out_hw
) {
    const uint32_t V  = eng->cfg.vocab_size;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    float ngram_w[SCAR_WAVE_NUM_TAPS];
    for (int k = 0; k < (int)SCAR_WAVE_NUM_TAPS; ++k) {
        ngram_w[k] = scar_sanitize_f32(eng->head_scalars[SCAR_HS_NGRAM_BASE + (uint32_t)k]);
    }

    if (rlen == 0u) {
        memset(acc_f, 0, df * sizeof(float));
        memset(acc_w, 0, dw * sizeof(float));
        scar_add_rolled64(acc_f, eng->byte_form_poles, df, 0, 1.0f);
        scar_add_rolled64(acc_w, eng->byte_world_poles, dw, 0, 1.0f);
        scar_unit_row_2e_f32(acc_f, out_hf, (int)df, SCAR_UNIT_NORM_EPS_F32);
        scar_unit_row_2e_f32(acc_w, out_hw, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        return;
    }

    scar_frontend_wave_rep_morpheme_step_f32(
        NULL, 0u, recent, (int)rlen - 1,
        eng->byte_form_poles, eng->byte_world_poles, df, dw, V, ngram_w,
        acc_f, acc_w, m_span, NULL, NULL, out_hf, out_hw
    );
}

/* Single-source Cycle-0 Ghost-Jump sliced geodesic flow step (caps rank <= SCAR_GHOST_FLOW_RANK_CAP) */
static void scar_ghost_cycle0_flow_step(
    const ScarE8OpView* flow_op,
    const float* signs_in,
    uint32_t base_rank,
    const float* h_cond,
    uint32_t d_cond,
    const float* bus_p,
    uint32_t db,
    const float tau4[4],
    float* h_target,
    uint32_t d_target,
    float* cond_buf,
    float* gen_out,
    float* u_tot,
    float* v_tot
) {
    uint32_t full_rb = flow_op->rows / (2u * d_target);
    uint32_t rb_cap  = base_rank;
    if (rb_cap > SCAR_GHOST_FLOW_RANK_CAP) rb_cap = SCAR_GHOST_FLOW_RANK_CAP;
    if (rb_cap > full_rb) rb_cap = full_rb;

    memset(cond_buf, 0, (size_t)flow_op->cols * sizeof(float));
    memcpy(cond_buf, h_cond, (size_t)d_cond * sizeof(float));
    memcpy(cond_buf + d_cond, bus_p, (size_t)db * sizeof(float));
    memcpy(cond_buf + d_cond + db, tau4, 4u * sizeof(float));
    if (rb_cap == 0u || !scar_op_is_active(flow_op->tau_base, flow_op->rank, flow_op->gamma_scar)) {
        return;
    }

    uint32_t slice_rows = rb_cap * d_target;
    size_t v_row0 = (size_t)full_rb * d_target;
    const uint8_t* v_codes = flow_op->codes_u8 + v_row0 * (size_t)(flow_op->cols >> 3);
    const uint16_t* v_shells = flow_op->shells_u16 + v_row0 * (size_t)(flow_op->cols >> 6);
    const uint8_t* v_tb = (flow_op->tern_b != NULL && flow_op->rank > 0u)
        ? (flow_op->tern_b + v_row0 * (size_t)scar_ternary_row_bytes(flow_op->rank))
        : NULL;
    scar_simd_e8_ms_ternary_gemm_f32(
        cond_buf, flow_op->codes_u8, flow_op->shells_u16, flow_op->tern_a, flow_op->tern_b,
        signs_in, flow_op->tau_base, flow_op->gamma_scar,
        gen_out, 1, (int)slice_rows, (int)flow_op->cols, (int)flow_op->rank
    );
    scar_simd_e8_ms_ternary_gemm_f32(
        cond_buf, v_codes, v_shells, flow_op->tern_a, v_tb,
        signs_in, flow_op->tau_base, flow_op->gamma_scar,
        gen_out + slice_rows, 1, (int)slice_rows, (int)flow_op->cols, (int)flow_op->rank
    );
    for (uint32_t r = 0u; r < rb_cap; ++r) {
        scar_unit_row_2e_f32(gen_out + (size_t)r * d_target, u_tot + (size_t)r * d_target, (int)d_target, SCAR_UNIT_NORM_EPS_F32);
        scar_unit_row_2e_f32(gen_out + (size_t)(rb_cap + r) * d_target, v_tot + (size_t)r * d_target, (int)d_target, SCAR_UNIT_NORM_EPS_F32);
    }
    scar_cayley_woodbury_schur_strang_step_f32(h_target, u_tot, v_tot, (int)d_target, (int)rb_cap, SCAR_CAYLEY_FLOW_DT, 0, h_target);
}

/* Read-only evaluation of one virtual pulse over const ScarBusStateO1 (b=0) + O(1) rank-n_delta virtual W_fast overlay */
static void scar_ghost_eval_virtual_step(
    const ScarCpuEngine* eng,
    const ScarBusStateO1* state,
    const float* hf_raw,            /* [df] */
    const float* hw_raw,            /* [dw] */
    float* virt_k_prev,             /* [dk] updated in virtual scratch */
    uint8_t* virt_has_kprev,
    const float* virt_h_orig,       /* [dw] */
    float* virt_h_prev,             /* [dw] updated in virtual scratch */
    const float* virt_dk,           /* [n_delta, d_cap] */
    const float* virt_du,           /* [n_delta, d_cap] */
    const float* virt_gm,           /* [n_delta, d_cap] */
    uint32_t n_delta,
    uint32_t d_cap,
    float* work,                    /* pre-allocated scratch inside gj->delta_arena */
    float* out_hf_flow,             /* [df] */
    float* out_hw_flow,             /* [dw] */
    float* out_new_dk,              /* [dk] */
    float* out_new_du,              /* [db] */
    float* out_new_gm,              /* [G] */
    float* out_logits,              /* [V] */
    float* out_probs                /* [V] */
) {
    const uint32_t V  = eng->cfg.vocab_size;
    const uint32_t df = eng->cfg.d_form;
    const uint32_t dw = eng->cfg.d_world;
    const uint32_t db = eng->cfg.d_bus;
    const uint32_t dk = eng->cfg.d_key;
    const uint32_t G  = eng->cfg.num_subspaces;
    const uint32_t d_sub = db / G;
    const float* hs = eng->head_scalars;

    float* cur = work;
    float* x_qkv    = cur; cur += 2u * d_cap;
    float* y_qkv    = cur; cur += 4u * d_cap;
    float* qp       = cur; cur += d_cap;
    float* k_clean  = cur; cur += d_cap;
    float* kp       = cur; cur += d_cap;
    float* vp       = cur; cur += d_cap;
    float* wy_y     = cur; cur += d_cap;
    float* ring_y   = cur; cur += d_cap;
    float* biorth_y = cur; cur += d_cap;
    float* uscar_y  = cur; cur += d_cap;
    float* tri_in   = cur; cur += 3u * d_cap;
    float* tri_out  = cur; cur += d_cap;
    float* bus_p    = cur; cur += d_cap;
    float* hf_byte  = cur; cur += d_cap;
    float* cond_buf = cur; cur += 3u * d_cap;
    float* gen_out  = cur; cur += (2u * SCAR_GHOST_FLOW_RANK_CAP) * d_cap;
    float* u_tot    = cur; cur += SCAR_GHOST_FLOW_RANK_CAP * d_cap;
    float* v_tot    = cur; cur += SCAR_GHOST_FLOW_RANK_CAP * d_cap;

    memcpy(out_hf_flow, hf_raw, df * sizeof(float));
    memcpy(out_hw_flow, hw_raw, dw * sizeof(float));
    /* Mandatory GoldenSlice language-nullspace projection (P_perp_lang = I - U_lang^T U_lang) */
    if (eng->golden_u_lang != NULL) {
        scar_goldenslice_project_f32(out_hw_flow, eng->golden_u_lang, dw, 1, out_hw_flow);
    }

    /* 1. BUS_QKV_E8 + Behrens-Scharf + 1-hop causal key */
    memcpy(x_qkv,      out_hf_flow, df * sizeof(float));
    memcpy(x_qkv + df, out_hw_flow, dw * sizeof(float));
    scar_simd_e8_ms_ternary_gemm_f32(
        x_qkv, eng->bus_qkv.codes_u8, eng->bus_qkv.shells_u16, eng->bus_qkv.tern_a, eng->bus_qkv.tern_b,
        eng->signs_in, eng->bus_qkv.tau_base, eng->bus_qkv.gamma_scar,
        y_qkv, 1, (int)eng->bus_qkv.rows, (int)eng->bus_qkv.cols, (int)eng->bus_qkv.rank
    );

    scar_unit_row_2e_f32(y_qkv, qp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
    if (eng->cfg.lean_mode == 0u && eng->behrens_scharf != NULL) {
        scar_behrens_scharf_clean(eng->behrens_scharf, dk, qp, qp);
    }
    scar_unit_row_2e_f32(y_qkv + dk, k_clean, (int)dk, SCAR_UNIT_NORM_EPS_F32);
    if (eng->cfg.lean_mode == 0u && eng->behrens_scharf != NULL) {
        scar_behrens_scharf_clean(eng->behrens_scharf, dk, k_clean, k_clean);
    }

    if (*virt_has_kprev) {
        for (uint32_t d = 0; d < dk; ++d) kp[d] = SCAR_KEY_1HOP_CUR_W_F32 * k_clean[d];
        scar_add_rolled64(kp, virt_k_prev, dk, (int)SCAR_KEY_1HOP_ROLL_SHIFT, SCAR_KEY_1HOP_PREV_W_F32);
        scar_unit_row_2e_f32(kp, kp, (int)dk, SCAR_UNIT_NORM_EPS_F32);
    } else {
        memcpy(kp, k_clean, dk * sizeof(float));
        *virt_has_kprev = 1u;
    }
    memcpy(virt_k_prev, k_clean, dk * sizeof(float));

    const float* v_raw = y_qkv + 2u * dk;
    (void)scar_zero_preserving_sat_vec_f32(v_raw, vp, db);

    const float* b_raw = y_qkv + 2u * dk + db;
    const float surp = SCAR_GHOST_VIRT_SURPRISE_F32;
    const int is_mh_gj = (eng->cfg.enable_scache_mh != 0u) ? 1 : 0;
    const uint32_t wf_kdim_gj = scar_core_wy_head_key_dim(dk, is_mh_gj);
    if (is_mh_gj) {
        /* Store per-head unit_2e k_mh into out_new_dk while keeping global qp intact for Ring/Biorth! */
        for (uint32_t h = 0u; h < G; ++h) {
            scar_unit_row_2e_f32(kp + (size_t)h * SCAR_MH_HEAD_DIM, out_new_dk + (size_t)h * SCAR_MH_HEAD_DIM, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
        }
    } else {
        memcpy(out_new_dk, kp, dk * sizeof(float));
    }

    if (eng->cfg.enable_proper_time_phase != 0u) {
        float pt0 = (state->proper_time != NULL) ? scar_core_clamp_proper_time_f32(state->proper_time[0]) : 0.0f;
        float prop_t = scar_core_clamp_proper_time_f32(pt0 + (float)(n_delta + 1u) * surp);
        scar_proper_time_so2_rotate_block64_f32(out_hf_flow, df, prop_t);
    }

    /* 2. Read-only W_fast + O(1) virtual rank-n_delta overlay with cumulative gamma decay (zero state mutation!) */
    float dk_dot_k[SCAR_GHOST_MAX_VIRT_DELTAS];
    float dk_dot_q[SCAR_GHOST_MAX_VIRT_DELTAS];
    uint32_t nd_use = (n_delta <= SCAR_GHOST_MAX_VIRT_DELTAS) ? n_delta : SCAR_GHOST_MAX_VIRT_DELTAS;
    float k_dot_q = 0.0f;
    if (!is_mh_gj) {
        for (uint32_t j = 0u; j < nd_use; ++j) {
            const float* dkj = virt_dk + (size_t)j * d_cap;
            dk_dot_k[j] = scar_simd_dot_f32(dkj, kp, (int)dk);
            dk_dot_q[j] = scar_simd_dot_f32(dkj, qp, (int)dk);
        }
        k_dot_q = scar_simd_dot_f32(kp, qp, (int)dk);
    }

    for (uint32_t g = 0; g < G; ++g) {
        float bet = scar_core_wy_beta_f32(surp, b_raw[g]);
        float gm  = scar_core_wy_gamma_ex_f32(bet, g, G, is_mh_gj);
        out_new_gm[g] = gm;

        float q_head_mh[SCAR_MH_HEAD_DIM];
        const float* q_g = qp;
        const float* k_g = kp;
        if (is_mh_gj) {
            uint32_t k_off = g * SCAR_MH_HEAD_DIM;
            scar_unit_row_2e_f32(qp + k_off, q_head_mh, (int)SCAR_MH_HEAD_DIM, SCAR_UNIT_NORM_EPS_F32);
            q_g = q_head_mh;
            k_g = out_new_dk + k_off;
            for (uint32_t j = 0u; j < nd_use; ++j) {
                const float* dkj_g = virt_dk + (size_t)j * d_cap + k_off;
                dk_dot_k[j] = scar_simd_dot_f32(dkj_g, k_g, (int)SCAR_MH_HEAD_DIM);
                dk_dot_q[j] = scar_simd_dot_f32(dkj_g, q_g, (int)SCAR_MH_HEAD_DIM);
            }
            k_dot_q = scar_simd_dot_f32(k_g, q_g, (int)SCAR_MH_HEAD_DIM);
        }

        float decay_j[SCAR_GHOST_MAX_VIRT_DELTAS];
        double cum_w0 = 1.0;
        for (int j = (int)nd_use - 1; j >= 0; --j) {
            decay_j[j] = (float)cum_w0;
            float gm_j = virt_gm[(size_t)j * d_cap + g];
            if (gm_j <= 0.0f) gm_j = 1.0f;
            cum_w0 *= (double)gm_j;
        }
        float decay_w0 = (float)cum_w0;

        const float* w_g = state->w_fast + (size_t)g * d_sub * wf_kdim_gj;
        for (uint32_t s = 0; s < d_sub; ++s) {
            uint32_t d_ch = scar_wy_bus_channel_ex(db, G, d_sub, g, s, is_mh_gj);
            const float* w_row = w_g + (size_t)s * wf_kdim_gj;
            float wk = scar_sanitize_f32(decay_w0 * scar_safe_state_dot_f32(k_g, w_row, wf_kdim_gj));
            float wq = scar_sanitize_f32(decay_w0 * scar_safe_state_dot_f32(q_g, w_row, wf_kdim_gj));
            for (uint32_t j = 0; j < nd_use; ++j) {
                float du_j = scar_sanitize_f32(decay_j[j] * virt_du[(size_t)j * d_cap + d_ch]);
                wk = scar_sanitize_f32(wk + du_j * dk_dot_k[j]);
                wq = scar_sanitize_f32(wq + du_j * dk_dot_q[j]);
            }
            float u_s = scar_sanitize_f32(bet * scar_sanitize_f32(vp[d_ch] - gm * wk));
            out_new_du[d_ch] = u_s;
            wy_y[d_ch] = scar_sanitize_f32(gm * wq + u_s * k_dot_q);
        }
    }

    /* 3. Read-only SlidingRing + Cached BiorthogonalDualWheel + USCARv2 + Tri-Compass */
    scar_readout_ring_and_biorth_f32(
        qp, state->ring_keys, state->ring_vals, state->ring_valid, state->ring_len,
        state->biorth_keys, state->biorth_dual_keys, state->biorth_vals, state->biorth_valid, state->biorth_slots,
        dk, db, ring_y, biorth_y
    );

    memset(uscar_y, 0, db * sizeof(float));
    if (eng->has_uscar && eng->uscar_mmap.base_ptr != NULL && eng->uscar_mmap.byte_len >= sizeof(UScarHeaderV2)) {
        UScarHeaderV2 uhdr;
        memcpy(&uhdr, eng->uscar_mmap.base_ptr, sizeof(uhdr));
        if (uhdr.d_world == dw && uhdr.d_bus == db) {
            uscar_v2_query_o1_cpu(&eng->uscar_mmap, out_hw_flow, 1, uscar_y, NULL);
        }
    }

    const int run_tricompass =
        (eng->cfg.lean_mode == 0u &&
         eng->tri_compass.codes_u8 != NULL &&
         eng->golden_u_lang != NULL &&
         virt_h_orig != NULL &&
         virt_h_prev != NULL) ? 1 : 0;
    memset(tri_out, 0, db * sizeof(float));
    if (run_tricompass) {
        scar_tricompass_build_f32(out_hw_flow, eng->golden_u_lang, virt_h_orig, virt_h_prev, dw, tri_in);

        scar_simd_e8_ms_ternary_gemm_f32(
            tri_in, eng->tri_compass.codes_u8, eng->tri_compass.shells_u16, eng->tri_compass.tern_a, eng->tri_compass.tern_b,
            eng->signs_in, eng->tri_compass.tau_base, eng->tri_compass.gamma_scar,
            tri_out, 1, (int)db, (int)(3u * dw), (int)eng->tri_compass.rank
        );
    }

    double raw_n2 = 0.0;
    float hs13 = scar_sanitize_f32(hs[SCAR_HS_TIER_WY]);
    float hs14 = scar_sanitize_f32(hs[SCAR_HS_TIER_RING]);
    float hs15 = scar_sanitize_f32(hs[SCAR_HS_TIER_BIORTH]);
    for (uint32_t d = 0; d < db; ++d) {
        float rv = scar_sanitize_f32(hs13 * scar_sanitize_f32(wy_y[d]))
                 + scar_sanitize_f32(hs14 * scar_sanitize_f32(ring_y[d]))
                 + scar_sanitize_f32(hs15 * scar_sanitize_f32(biorth_y[d]))
                 + (run_tricompass ? (SCAR_TRICOMPASS_BUS_MIX_F32 * scar_sanitize_f32(tri_out[d])) : 0.0f)
                 + scar_sanitize_f32(uscar_y[d]);
        rv = scar_sanitize_f32(rv);
        bus_p[d] = rv;
        raw_n2 += (double)rv * (double)rv;
    }
    float sat_scale = (float)scar_sat_scale_from_n2_f64(raw_n2);
    for (uint32_t d = 0; d < db; ++d) bus_p[d] *= sat_scale;

    /* 4. S1 Symplectic Cycle 0 Lookahead (fast geodesic step; two rb<=8 slices avoid gen_out HBO at base_rank>32) */
    if (eng->cfg.num_cycles > 0u) {
        const ScarCycleView* cv = &eng->cycles[0];
        float tau4[4];
        scar_encode_tau4(SCAR_CAYLEY_CYCLE_TAU_STRIDE, tau4);
        scar_ghost_cycle0_flow_step(
            &cv->flow_f, eng->signs_in, eng->cfg.base_rank,
            out_hw_flow, dw, bus_p, db, tau4,
            out_hf_flow, df, cond_buf, gen_out, u_tot, v_tot
        );
        scar_ghost_cycle0_flow_step(
            &cv->flow_w, eng->signs_in, eng->cfg.base_rank,
            out_hf_flow, df, bus_p, db, tau4,
            out_hw_flow, dw, cond_buf, gen_out, u_tot, v_tot
        );
    }

    /* 5. SphericalCapSimplexHead Readout */
    for (uint32_t d = 0; d < df; ++d) {
        hf_byte[d] = out_hf_flow[d] + SCAR_HEAD_HF_RAW_SKIP_W_F32 * hf_raw[d];
    }
    scar_unit_row_2e_f32(hf_byte, hf_byte, (int)df, SCAR_UNIT_NORM_EPS_F32);

    float hs0 = scar_sanitize_f32(hs[SCAR_HS_MIX_FORM]);
    float hs1 = scar_sanitize_f32(hs[SCAR_HS_MIX_WORLD]);
    float hs2 = scar_sanitize_f32(hs[SCAR_HS_MIX_BUS]);
    float hs3 = scar_sanitize_f32(hs[SCAR_HS_HEAD_TEMP]);
    for (uint32_t v = 0; v < V; ++v) {
        float cf = scar_simd_dot_f32(hf_byte,     eng->out_form_anchors + (size_t)v * df, (int)df);
        float cw = scar_simd_dot_f32(out_hw_flow, eng->out_world_anchors + (size_t)v * dw, (int)dw);
        float cb = scar_simd_dot_f32(bus_p,       eng->out_bus_anchors + (size_t)v * db, (int)db);
        float mix_sum = scar_sanitize_f32(hs0 * cf) + scar_sanitize_f32(hs1 * cw) + scar_sanitize_f32(hs2 * cb);
        out_logits[v] = scar_sanitize_f32(mix_sum);
    }
    {
        float m8 = scar_top8_cap_margin_f32(out_logits, V);
        double t_eff = scar_adaptive_cap_temp_f64(hs3, hs[SCAR_HS_CAP_GAIN], m8, NULL, NULL);
        for (uint32_t v = 0; v < V; ++v) {
            out_logits[v] = scar_clamp_f64_to_f32(t_eff * (double)out_logits[v]);
        }
    }
    scar_tsallis15_probs_f32(out_logits, out_probs, NULL, (int)V);
}

int scar_cpu_speculative_ghost_jump(
    const ScarCpuEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,    /* [prefix_len] for b = 0 */
    uint32_t prefix_len,
    float anti_loop_penalty,        /* Repulsive cosine penalty on cyclic attractors */
    uint8_t* out_best_branch_bytes, /* [gj->horizon_steps] */
    float* out_branch_scores        /* [gj->max_branches] */
) {
    if (scar_cpu_validate_bus_state(eng, state, 0u) != 0 || gj == NULL || gj->delta_arena == NULL ||
        gj->max_branches == 0u || gj->horizon_steps == 0u ||
        out_best_branch_bytes == NULL || out_branch_scores == NULL ||
        (prefix_len > 0u && prefix_bytes == NULL)) {
        return -1;
    }

    const uint32_t V     = eng->cfg.vocab_size;
    const uint32_t df    = eng->cfg.d_form;
    const uint32_t dw    = eng->cfg.d_world;
    const uint32_t db    = eng->cfg.d_bus;
    const uint32_t dk    = eng->cfg.d_key;
    const uint32_t G     = eng->cfg.num_subspaces;
    const uint32_t K     = gj->max_branches;
    const uint32_t H     = gj->horizon_steps;
    uint32_t min_d_cap   = 64u;
    if (df > min_d_cap) min_d_cap = df;
    if (dw > min_d_cap) min_d_cap = dw;
    if (db > min_d_cap) min_d_cap = db;
    if (dk > min_d_cap) min_d_cap = dk;
    if (G  > min_d_cap) min_d_cap = G;

    /* Single-source Law-1 validation of ScarGhostArenaHeader + all 9 slabs (10 spans, incl. off_work_f32) */
    ScarGhostArenaHeader hdr;
    if (scar_ghost_arena_verify_header(gj->delta_arena, gj->byte_footprint, K, H, min_d_cap, &hdr) != 0) {
        return -1;
    }
    const uint32_t d_cap = hdr.d_cap;
    if (d_cap > 4096u ||
        gj->d_world != dw ||
        eng->bus_qkv.cols > 2u * d_cap || eng->bus_qkv.rows > 4u * d_cap ||
        (eng->cfg.num_cycles > 0u &&
         (eng->cycles[0].flow_f.cols > 3u * d_cap || eng->cycles[0].flow_w.cols > 3u * d_cap)) ||
        V == 0u || V > 65535u) {
        return -1;
    }

    uint8_t* base = (uint8_t*)gj->delta_arena;
    uint8_t* cand_bytes     = base + hdr.off_cand_bytes;
    uint8_t* branch_seq     = base + hdr.off_branch_seq;
    float*   pref_hw_raw    = (float*)(void*)(base + hdr.off_pref_hw_raw);
    float*   branch_hw_flow = (float*)(void*)(base + hdr.off_branch_hw_flow);
    float*   branch_hw_raw  = (float*)(void*)(base + hdr.off_branch_hw_raw);
    float*   virt_dk        = (float*)(void*)(base + hdr.off_virt_dk);
    float*   virt_du        = (float*)(void*)(base + hdr.off_virt_du);
    float*   virt_gm        = (float*)(void*)(base + hdr.off_virt_gm);
    float*   work_all       = (float*)(void*)(base + hdr.off_work_f32);

    float* acc_f     = work_all;
    float* acc_w     = acc_f + d_cap;
    float* m_span    = acc_w + d_cap;
    float* hf_cur    = m_span + d_cap;
    float* hw_cur    = hf_cur + d_cap;
    float* hf_flow   = hw_cur + d_cap;
    float* hw_flow   = hf_flow + d_cap;
    float* root_kprv = hw_flow + d_cap;
    float* root_horg = root_kprv + d_cap;
    float* root_hprv = root_horg + d_cap;
    float* br_kprv   = root_hprv + d_cap;
    float* br_hprv   = br_kprv + d_cap;
    float* vp_slab   = br_hprv + d_cap;
    float* eval_work = vp_slab + 16384u;

    float* dyn_vp = NULL;
    if (V > 2048u) {
        dyn_vp = (float*)malloc(6ULL * (size_t)V * sizeof(float));
        if (dyn_vp == NULL) {
            return -1;
        }
        vp_slab = dyn_vp;
    }
    float* root_log = vp_slab;
    float* root_prb = root_log + V;
    float* step_log = root_prb + V;
    float* step_prb = step_log + V;
    float* pen_log  = step_prb + V;
    float* pen_prb  = pen_log  + V;

    /* 1. Build virtual causal recent64 + prefix world trajectory without mutating state */
    uint8_t root_recent[SCAR_RECENT_BYTES_CAP];
    uint32_t root_rlen = state->recent_len[0];
    if (root_rlen > SCAR_RECENT_BYTES_CAP) root_rlen = SCAR_RECENT_BYTES_CAP;
    if (root_rlen > 0u) {
        memcpy(root_recent, state->recent_bytes, root_rlen);
    }

    uint32_t n_pref_hist = 0u;
    uint32_t tail_start = (prefix_len > SCAR_GHOST_PREFIX_HIST_MAX) ? (prefix_len - SCAR_GHOST_PREFIX_HIST_MAX) : 0u;
    for (uint32_t i = 0u; i < prefix_len; ++i) {
        scar_ghost_append_recent64(root_recent, &root_rlen, prefix_bytes[i]);
        if (i >= tail_start) {
            scar_ghost_frontend_tail(
                eng, root_recent, root_rlen, acc_f, acc_w, m_span,
                hf_cur, pref_hw_raw + (size_t)n_pref_hist * d_cap
            );
            ++n_pref_hist;
        }
    }
    if (n_pref_hist == 0u) {
        scar_ghost_frontend_tail(eng, root_recent, root_rlen, acc_f, acc_w, m_span, hf_cur, pref_hw_raw);
        n_pref_hist = 1u;
    }
    memcpy(hw_cur, pref_hw_raw + (size_t)(n_pref_hist - 1u) * d_cap, dw * sizeof(float));

    memcpy(root_kprv, state->k_prev, dk * sizeof(float));
    uint8_t root_has_kprev = state->has_prev_key[0];
    if (root_has_kprev) {
        (void)scar_sanitize_state_unit_vec_f32(root_kprv, dk);
    }
    if (state->h_origin != NULL) {
        memcpy(root_horg, state->h_origin, dw * sizeof(float));
        if (scar_sanitize_state_unit_vec_f32(root_horg, dw) < SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32) {
            memcpy(root_horg, hw_cur, dw * sizeof(float));
        }
    } else {
        memcpy(root_horg, hw_cur, dw * sizeof(float));
    }
    float state_hprev_n2 = 0.0f;
    if (state->h_prev != NULL) {
        memcpy(root_hprv, state->h_prev, dw * sizeof(float));
        state_hprev_n2 = scar_sanitize_state_unit_vec_f32(root_hprv, dw);
    } else {
        memset(root_hprv, 0, dw * sizeof(float));
    }

    scar_ghost_eval_virtual_step(
        eng, state, hf_cur, hw_cur,
        root_kprv, &root_has_kprev, root_horg, root_hprv,
        virt_dk, virt_du, virt_gm, 0u, d_cap, eval_work,
        hf_flow, hw_flow, virt_dk, virt_du, virt_gm, root_log, root_prb
    );

    /* 2. Select top-K distinct non-vacuum candidate branch starter bytes (deduplicated on mapped uint8) */
    uint8_t used_b[256];
    memset(used_b, 0, sizeof(used_b));
    for (uint32_t b_idx = 0u; b_idx < K; ++b_idx) {
        uint32_t v_lo = (V > 1u) ? 1u : 0u;
        uint32_t best_v = ((b_idx + 1u) < V) ? (b_idx + 1u) : v_lo;
        float best_sc = -FLT_MAX;
        int found_unused = 0;
        for (uint32_t v = v_lo; v < V; ++v) {
            uint8_t cb = scar_vocab_token_to_nonvac_byte(v);
            if (used_b[cb]) continue;
            if (!found_unused || root_log[v] > best_sc) {
                best_sc = root_log[v];
                best_v = v;
                found_unused = 1;
            }
        }
        uint8_t chosen_b = scar_vocab_token_to_nonvac_byte(best_v);
        used_b[chosen_b] = 1u;
        cand_bytes[b_idx] = chosen_b;
    }
    if (K >= 2u && prefix_len >= 2u && prefix_bytes[prefix_len - 1u] == prefix_bytes[prefix_len - 2u]) {
        uint8_t rep_b = prefix_bytes[prefix_len - 1u];
        if (rep_b != 0u && !used_b[rep_b]) {
            cand_bytes[K - 1u] = rep_b;
        }
    }

    const float pen_w = scar_core_ghost_clamp_penalty_f32(anti_loop_penalty);
    const float eff_temp_pen = scar_core_ghost_temp_denom_f32(eng->head_scalars[SCAR_HS_HEAD_TEMP]);

    /* 3. Speculative rollout across K branches x H horizon steps with repulsive cosine anti-loop */
    uint32_t best_br = 0u;
    float best_br_score = -FLT_MAX;

    for (uint32_t br = 0u; br < K; ++br) {
        uint8_t br_recent[SCAR_RECENT_BYTES_CAP];
        uint32_t br_rlen = root_rlen;
        if (br_rlen > 0u) memcpy(br_recent, root_recent, br_rlen);

        memcpy(br_kprv, root_kprv, dk * sizeof(float));
        uint8_t br_has_kprev = root_has_kprev;
        memcpy(br_hprv, root_hprv, dw * sizeof(float));

        uint8_t cur_tok = cand_bytes[br];
        float cum_score = 0.0f;

        for (uint32_t s = 0u; s < H; ++s) {
            const float* prev_l = (s == 0u) ? root_log : step_log;
            const float* prev_p = (s == 0u) ? root_prb : step_prb;
            float trans_conf = scar_core_ghost_trans_conf_f32(prev_p[cur_tok % V], prev_l[cur_tok % V], eng->head_scalars[SCAR_HS_HEAD_TEMP]);

            scar_ghost_append_recent64(br_recent, &br_rlen, cur_tok);
            float* dst_hw_raw  = branch_hw_raw  + ((size_t)br * H + s) * d_cap;
            float* dst_hw_flow = branch_hw_flow + ((size_t)br * H + s) * d_cap;

            scar_ghost_frontend_tail(eng, br_recent, br_rlen, acc_f, acc_w, m_span, hf_cur, dst_hw_raw);
            scar_ghost_eval_virtual_step(
                eng, state, hf_cur, dst_hw_raw,
                br_kprv, &br_has_kprev, root_horg, br_hprv,
                virt_dk, virt_du, virt_gm, s + 1u, d_cap, eval_work,
                hf_flow, dst_hw_flow,
                virt_dk + (size_t)(s + 1u) * d_cap,
                virt_du + (size_t)(s + 1u) * d_cap,
                virt_gm + (size_t)(s + 1u) * d_cap,
                step_log, step_prb
            );

            /* Repulsive anti-loop cosine against {state->h_prev, biorth_world_anchors, prefix_hw_raw, branch history} */
            float max_loop_cos = -1.0f;
            if (state_hprev_n2 > SCAR_GHOST_HPREV_N2_MIN_F32 && state->h_prev != NULL) {
                float cs = scar_safe_state_cos_f32(dst_hw_flow, state->h_prev, dw);
                if (cs > max_loop_cos) max_loop_cos = cs;
            }
            if (state->biorth_slots > 0u && state->biorth_valid != NULL && state->biorth_world_anchors != NULL) {
                for (uint32_t bs = 0u; bs < state->biorth_slots; ++bs) {
                    if (!state->biorth_valid[bs]) continue;
                    float cs = scar_safe_state_cos_f32(dst_hw_flow, state->biorth_world_anchors + (size_t)bs * dw, dw);
                    if (cs > max_loop_cos) max_loop_cos = cs;
                }
            }
            for (uint32_t ph = 0u; ph < n_pref_hist; ++ph) {
                float cs = scar_simd_dot_f32(dst_hw_raw, pref_hw_raw + (size_t)ph * d_cap, (int)dw);
                if (cs > max_loop_cos) max_loop_cos = cs;
            }
            for (uint32_t ps = 0u; ps < s; ++ps) {
                float cs1 = scar_simd_dot_f32(dst_hw_flow, branch_hw_flow + ((size_t)br * H + ps) * d_cap, (int)dw);
                float cs2 = scar_simd_dot_f32(dst_hw_raw,  branch_hw_raw  + ((size_t)br * H + ps) * d_cap, (int)dw);
                if (cs1 > max_loop_cos) max_loop_cos = cs1;
                if (cs2 > max_loop_cos) max_loop_cos = cs2;
            }

            float val_align = (eng->cfg.lean_mode == 0u && eng->value_pole != NULL)
                ? (SCAR_GHOST_VAL_POLE_W_F32 * scar_sanitize_f32(scar_simd_dot_f32(dst_hw_flow, eng->value_pole, (int)dw)))
                : 0.0f;
            float loop_rep  = (pen_w > 0.0f)
                ? scar_sanitize_f32(pen_w * scar_c1_cap_resonance(max_loop_cos, SCAR_GHOST_LOOP_KAPPA_F32))
                : 0.0f;
            cum_score = scar_sanitize_f32(cum_score + scar_sanitize_f32(trans_conf + val_align - loop_rep));

            branch_seq[br * H + s] = cur_tok;

            if (s + 1u < H) {
                const uint32_t eff_rlen = (br_rlen <= SCAR_RECENT_BYTES_CAP) ? br_rlen : SCAR_RECENT_BYTES_CAP;
                const uint32_t v_lo = (V > 1u) ? 1u : 0u;
                const uint32_t V_nv = V - v_lo;
                for (uint32_t v = v_lo; v < V; ++v) {
                    pen_log[v - v_lo] = scar_core_ghost_penalized_score_f32(
                        step_log[v], br_recent, eff_rlen, pen_w, eff_temp_pen, v
                    );
                }
                scar_tsallis15_probs_f32(pen_log, pen_prb, NULL, (int)V_nv);
                float u_qmc = scar_core_noble8_qmc_u01_f32((uint64_t)s + 1ULL, (int)br, (int)eff_rlen);
                uint32_t next_v = v_lo + scar_tsallis15_select_qmc_u32(pen_prb, 0u, V_nv, u_qmc);
                cur_tok = scar_vocab_token_to_nonvac_byte(next_v);
            }
        }

        float avg_score = scar_sanitize_f32(cum_score / (float)H);
        out_branch_scores[br] = avg_score;
        if (br == 0u || avg_score > best_br_score) {
            best_br_score = avg_score;
            best_br = br;
        }
    }

    memcpy(out_best_branch_bytes, branch_seq + (size_t)best_br * H, H);
    free(dyn_vp);
    return 0;
}

/* ============================================================================
 * 8. Sovereign Canonical Evaluation (AGENTS.md §4.3 — Exact Tsallis-1.5 L_FY,
 *    Multi-Window O(1) SCache Streaming vs Reset, 0x00 OOC Abstention,
 *    F2 / USCARv2 Telemetry & VirtualGhostJumpDelta + O(N) Suffix Automaton LCS)
 * ============================================================================ */

void scar_canonical_eval_default_config(ScarCanonicalEvalConfig* cfg) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->backend           = SCAR_EVAL_BACKEND_AUTO;
    cfg->batch_size        = 4u;
    cfg->seq_len           = 512u;
    cfg->num_windows       = 4u;
    cfg->seed_base         = 70001ULL;
    cfg->ghost_branches    = 4u;
    cfg->ghost_horizon     = 8u;
    cfg->anti_loop_penalty = 0.35f;
}

static int scar_canonical_count_uscar_active(
    const char* uscar_path,
    uint32_t expected_d_world,
    uint32_t expected_d_bus,
    uint32_t* out_active
) {
    if (out_active == NULL) return -1;
    *out_active = 0u;
    if (uscar_path == NULL || uscar_path[0] == '\0') return 0;

    ScarMmapView umv;
    memset(&umv, 0, sizeof(umv));
    umv.fd = -1;
    if (scar_mmap_open(uscar_path, 0, &umv) != 0) {
        return -1;
    }
    const uint8_t* ubase = (const uint8_t*)umv.base_ptr;
    if (uscar_v2_verify_full_bytes(ubase, umv.byte_len) != 0) {
        scar_mmap_close(&umv);
        return -1;
    }
    UScarHeaderV2 uhdr;
    memcpy(&uhdr, ubase, sizeof(uhdr));
    if (uhdr.d_world != expected_d_world || uhdr.d_bus != expected_d_bus) {
        scar_mmap_close(&umv);
        return -1;
    }
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < uhdr.num_cartridges; ++i) {
        UScarCartridgeMeta mc;
        memcpy(&mc, ubase + (size_t)uhdr.meta_offset + (size_t)i * sizeof(UScarCartridgeMeta), sizeof(mc));
        if ((mc.flags & USCAR_FLAG_WIPED_0X00) == 0u && mc.r_eff > 0u) {
            ++active;
        }
    }
    uint64_t bkt_active_sum = 0ULL;
    for (uint32_t b = 0u; b < uhdr.num_buckets; ++b) {
        UScarBucketDirEntry bkt;
        memcpy(&bkt, ubase + (size_t)uhdr.dir_offset + (size_t)b * sizeof(UScarBucketDirEntry), sizeof(bkt));
        bkt_active_sum += (uint64_t)bkt.active_count;
    }
    scar_mmap_close(&umv);
    if (bkt_active_sum != (uint64_t)active) {
        return -1;
    }
    *out_active = active;
    return 0;
}

int scar_canonical_eval_run_backend(
    const ScarCanonicalEvalBackendOps* ops,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
) {
    if (ops == NULL || val_shard == NULL || out_rep == NULL ||
        ops->bus_state_init == NULL || ops->bus_state_free == NULL ||
        ops->forward_sequence == NULL ||
        ops->vocab_size < 2u || ops->vocab_size > 65535u ||
        ops->d_form == 0u || ops->d_world == 0u || ops->d_bus == 0u || ops->d_key == 0u) {
        return -1;
    }
    if (scar_shard_verify_mmap(val_shard) != 0) {
        return -1;
    }
    if (ref_corpus_shard != NULL && scar_shard_verify_mmap(ref_corpus_shard) != 0) {
        return -1;
    }

    ScarCanonicalEvalConfig c;
    if (cfg != NULL) {
        c = *cfg;
    } else {
        scar_canonical_eval_default_config(&c);
    }
    if (c.batch_size == 0u || c.seq_len < 2u || c.num_windows == 0u ||
        c.ghost_branches > 16u || c.ghost_horizon > 16u ||
        (c.ghost_branches > 0u && c.ghost_horizon == 0u) ||
        !scar_isfinite_f32(c.anti_loop_penalty) || c.anti_loop_penalty < 0.0f) {
        return -1;
    }

    const uint32_t B = c.batch_size;
    const uint32_t T = c.seq_len;
    const uint32_t W = c.num_windows;
    const uint32_t V = ops->vocab_size;

    uint64_t wt64 = (uint64_t)W * (uint64_t)T;
    if (wt64 > (uint64_t)UINT32_MAX) return -1;
    uint64_t bwt64 = (uint64_t)B * wt64;
    if (bwt64 > (uint64_t)INT32_MAX || (size_t)B > SIZE_MAX / (size_t)wt64) return -1;
    size_t bt = (size_t)B * (size_t)T;
    if (bt > SIZE_MAX / ((size_t)V * sizeof(float))) return -1;

    uint32_t uscar_active = 0u;
    if (scar_canonical_count_uscar_active(uscar_path, ops->d_world, ops->d_bus, &uscar_active) != 0) {
        return -1;
    }

    /* Fail-fast Ghost-Jump validation & initialization BEFORE Pass 1 */
    VirtualGhostJumpDelta gj;
    memset(&gj, 0, sizeof(gj));
    int gj_active = 0;
    if (c.ghost_branches > 0u) {
        if (ops->speculative_ghost_jump == NULL) {
            return -1;
        }
        if (ops->backend_id == SCAR_EVAL_BACKEND_CUDA) {
            if ((ops->d_form & 63u) != 0u) {
                return -1;
            }
            /* CUDA Ghost-Jump uses GPU d_seq_arena and never touches gj.delta_arena (supports arbitrary d_world!) */
            gj.max_branches   = c.ghost_branches;
            gj.horizon_steps  = c.ghost_horizon;
            gj.d_world        = ops->d_world;
            gj.byte_footprint = 0u;
            gj.delta_arena    = NULL;
        } else if (ops->backend_id == SCAR_EVAL_BACKEND_METAL) {
            if (ops->d_form > SCAR_METAL_MAX_MODEL_DIM || ops->d_world > SCAR_METAL_MAX_MODEL_DIM ||
                ops->d_bus > SCAR_METAL_MAX_MODEL_DIM || ops->d_key > SCAR_METAL_MAX_MODEL_DIM) {
                return -1;
            }
            /* Metal Ghost-Jump uses GPU gj_ws_buf and never touches gj.delta_arena */
            gj.max_branches   = c.ghost_branches;
            gj.horizon_steps  = c.ghost_horizon;
            gj.d_world        = ops->d_world;
            gj.byte_footprint = 0u;
            gj.delta_arena    = NULL;
        } else {
            uint32_t d_cap = (ops->d_world >= 2048u) ? ops->d_world : 2048u;
            if (ops->d_form > d_cap || ops->d_bus > d_cap || ops->d_key > d_cap) {
                return -1;
            }
            if (scar_ghost_jump_init(&gj, c.ghost_branches, c.ghost_horizon, ops->d_world) != 0) {
                return -1;
            }
        }
        gj_active = 1;
    }

    uint8_t* stream_bytes = (uint8_t*)malloc((size_t)bwt64);
    uint8_t* stream_ooc   = (uint8_t*)malloc((size_t)bwt64);
    uint8_t* win_bytes    = (uint8_t*)malloc(bt);
    float*   logits       = (float*)malloc(bt * (size_t)V * sizeof(float));
    float*   probs_tmp    = (float*)malloc((size_t)V * sizeof(float));
    uint8_t* actions      = (uint8_t*)malloc(bt);
    if (!stream_bytes || !stream_ooc || !win_bytes || !logits || !probs_tmp || !actions) {
        free(stream_bytes); free(stream_ooc); free(win_bytes);
        free(logits); free(probs_tmp); free(actions);
        if (gj_active) scar_ghost_jump_free(&gj);
        return -1;
    }

    if (scar_shard_sample_batch(val_shard, c.seed_base, B, (uint32_t)wt64, stream_bytes, stream_ooc) != 0) {
        free(stream_bytes); free(stream_ooc); free(win_bytes);
        free(logits); free(probs_tmp); free(actions);
        if (gj_active) scar_ghost_jump_free(&gj);
        return -1;
    }

    ScarCanonicalEvalReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.backend_used            = ops->backend_id;
    rep.vocab_size              = ops->vocab_size;
    rep.d_world                 = ops->d_world;
    rep.num_cycles              = ops->num_cycles;
    rep.num_mos_experts         = ops->num_mos_experts;
    rep.lean_mode               = ops->lean_mode;
    rep.uscar_active_cartridges = uscar_active;
    rep.zero_copy_verified      = ops->zero_copy_verified;

    double   sum_fy_stream    = 0.0;
    double   sum_fy_reset     = 0.0;
    double   sum_vac_fy       = 0.0;
    double   sum_support      = 0.0;
    uint64_t total_scored     = 0ULL;
    uint64_t in_cone_cnt      = 0ULL;
    uint64_t ooc_cnt          = 0ULL;
    uint64_t top1_stream_hits = 0ULL;
    uint64_t top1_reset_hits  = 0ULL;
    uint64_t cap_recall_hits  = 0ULL;
    uint64_t ooc_abstain_hits = 0ULL;
    uint64_t false_vac_hits   = 0ULL;
    uint64_t total_pulses     = 0ULL;
    uint64_t total_g0_pulses  = 0ULL;
    uint64_t total_s1_pulses  = 0ULL;
    uint64_t total_s2_pulses  = 0ULL;
    uint64_t total_uscar_hits = 0ULL;

    int rc = 0;

    /* Pass 1: Continuous Multi-Window O(1) SCache Streaming (delta_bytes == 0!) */
    ScarBusStateO1 st_stream;
    memset(&st_stream, 0, sizeof(st_stream));
    if (ops->bus_state_init(ops->ctx, B, &st_stream) != 0) {
        rc = -1;
    } else {
        size_t scache_base = st_stream.total_allocated_bytes;
        size_t scache_max_delta = 0u;

        for (uint32_t w = 0u; w < W; ++w) {
            for (uint32_t b = 0u; b < B; ++b) {
                size_t src_off = (size_t)b * (size_t)wt64 + (size_t)w * (size_t)T;
                memcpy(win_bytes + (size_t)b * (size_t)T, stream_bytes + src_off, (size_t)T);
            }

            uint32_t pulses_w = 0u;
            if (ops->forward_sequence(ops->ctx, &st_stream, win_bytes, B, T, logits, NULL, actions, &pulses_w) != 0) {
                rc = -1;
                break;
            }
            total_pulses += (uint64_t)pulses_w;
            if (ops->get_last_organ_counts != NULL) {
                uint64_t wg0 = 0ULL, ws1 = 0ULL, ws2 = 0ULL, wuh = 0ULL;
                ops->get_last_organ_counts(ops->ctx, &wg0, &ws1, &ws2, &wuh);
                total_g0_pulses  += wg0;
                total_s1_pulses  += ws1;
                total_s2_pulses  += ws2;
                total_uscar_hits += wuh;
            }

            size_t cur_sb = st_stream.total_allocated_bytes;
            if (w == 0u) {
                rep.scache_bytes_w1 = cur_sb;
            }
            rep.scache_bytes_wN = cur_sb;
            size_t diff_sb = (cur_sb >= scache_base) ? (cur_sb - scache_base) : (scache_base - cur_sb);
            if (diff_sb > scache_max_delta) scache_max_delta = diff_sb;

            /* Score all causal next-byte transitions including cross-window boundary t == T - 1 when w + 1 < W */
            uint32_t t_lim = (w + 1u < W) ? T : (T - 1u);
            for (uint32_t b = 0u; b < B; ++b) {
                size_t stream_win_base = (size_t)b * (size_t)wt64 + (size_t)w * (size_t)T;
                for (uint32_t t = 0u; t < t_lim; ++t) {
                    size_t idx      = (size_t)b * (size_t)T + (size_t)t;
                    size_t nxt_gidx = stream_win_base + (size_t)t + 1u;
                    uint8_t next_b   = stream_bytes[nxt_gidx];
                    uint8_t next_ooc = stream_ooc[nxt_gidx];
                    uint8_t is_ooc   = ((next_ooc != 0u) || (next_b == 0x00u)) ? 1u : 0u;
                    uint32_t tgt     = is_ooc ? 0u : (uint32_t)(next_b % V);
                    const float* z_row = logits + idx * (size_t)V;

                    uint32_t sup_cnt = 0u;
                    double lfy = scar_tsallis15_fenchel_young_loss_f64(z_row, V, tgt, probs_tmp, &sup_cnt);
                    sum_support += (double)sup_cnt;
                    ++total_scored;

                    if (is_ooc) {
                        sum_vac_fy += lfy;
                        ++ooc_cnt;
                        if (actions[idx] == 0u) ++ooc_abstain_hits;
                    } else {
                        sum_fy_stream += lfy;
                        ++in_cone_cnt;
                        uint32_t best_v = 0u;
                        float best_l = scar_sanitize_f32(z_row[0]);
                        for (uint32_t v = 1u; v < V; ++v) {
                            float lv = scar_sanitize_f32(z_row[v]);
                            if (lv > best_l) {
                                best_l = lv;
                                best_v = v;
                            }
                        }
                        if (best_v == tgt) ++top1_stream_hits;
                        if (probs_tmp[tgt] > 0.0f) ++cap_recall_hits;
                        if (tgt != 0u && actions[idx] == 0u) ++false_vac_hits;
                    }
                }
            }
        }
        rep.scache_delta_bytes = scache_max_delta;

        /* Speculative VirtualGhostJumpDelta + O(N) Suffix Automaton LCS audit (zero state mutation!).
         * Pass ONLY newly generated continuation bytes (rep.ghost_sample_utf8[0..gen_len-1]) because
         * st_stream.recent_bytes[0] ALREADY holds the last min(64, W*T) bytes of stream b = 0! */
        if (rc == 0 && gj_active) {
            uint32_t target_gen = c.ghost_horizon * 4u;
            if (target_gen > 64u) target_gen = 64u;

            uint8_t branch_out[16];
            float   branch_scores[16];
            uint32_t gen_len = 0u;
            while (gen_len < target_gen) {
                if (ops->speculative_ghost_jump(
                        ops->ctx, &st_stream, &gj,
                        rep.ghost_sample_utf8, gen_len,
                        c.anti_loop_penalty,
                        branch_out, branch_scores) != 0) {
                    rc = -1;
                    break;
                }
                uint32_t take = c.ghost_horizon;
                if (gen_len + take > target_gen) take = target_gen - gen_len;
                for (uint32_t k = 0u; k < take; ++k) {
                    rep.ghost_sample_utf8[gen_len++] = branch_out[k];
                }
            }

            if (rc == 0 && gen_len > 0u) {
                rep.ghost_gen_bytes = gen_len;
                const ScarMmapView* ref_mv = (ref_corpus_shard != NULL) ? ref_corpus_shard : val_shard;
                ScarShardHeaderV1 rhdr;
                memcpy(&rhdr, ref_mv->base_ptr, sizeof(rhdr));
                const uint8_t* ref_bytes = (const uint8_t*)ref_mv->base_ptr + (size_t)rhdr.bytes_off;
                size_t ref_len = (size_t)rhdr.total_bytes;
                if (ref_len > 64ULL * 1024ULL * 1024ULL) {
                    ref_len = 64ULL * 1024ULL * 1024ULL;
                }
                rep.ghost_max_lcs_bytes = scar_forensic_longest_common_substring_c99(
                    rep.ghost_sample_utf8, (size_t)gen_len, ref_bytes, ref_len
                );
            }
        }

        ops->bus_state_free(&st_stream);
    }

    if (gj_active) {
        scar_ghost_jump_free(&gj);
    }

    /* Pass 2: Reset-Window Baseline (identical causal targets & boundaries, isolating O(1) SCache context gain) */
    if (rc == 0) {
        for (uint32_t w = 0u; w < W; ++w) {
            ScarBusStateO1 st_reset;
            memset(&st_reset, 0, sizeof(st_reset));
            if (ops->bus_state_init(ops->ctx, B, &st_reset) != 0) {
                rc = -1;
                break;
            }
            for (uint32_t b = 0u; b < B; ++b) {
                size_t src_off = (size_t)b * (size_t)wt64 + (size_t)w * (size_t)T;
                memcpy(win_bytes + (size_t)b * (size_t)T, stream_bytes + src_off, (size_t)T);
            }
            if (ops->forward_sequence(ops->ctx, &st_reset, win_bytes, B, T, logits, NULL, NULL, NULL) != 0) {
                ops->bus_state_free(&st_reset);
                rc = -1;
                break;
            }
            ops->bus_state_free(&st_reset);

            uint32_t t_lim = (w + 1u < W) ? T : (T - 1u);
            for (uint32_t b = 0u; b < B; ++b) {
                size_t stream_win_base = (size_t)b * (size_t)wt64 + (size_t)w * (size_t)T;
                for (uint32_t t = 0u; t < t_lim; ++t) {
                    size_t idx      = (size_t)b * (size_t)T + (size_t)t;
                    size_t nxt_gidx = stream_win_base + (size_t)t + 1u;
                    uint8_t next_b   = stream_bytes[nxt_gidx];
                    uint8_t next_ooc = stream_ooc[nxt_gidx];
                    uint8_t is_ooc   = ((next_ooc != 0u) || (next_b == 0x00u)) ? 1u : 0u;
                    if (is_ooc) continue;
                    uint32_t tgt = (uint32_t)(next_b % V);
                    const float* z_row = logits + idx * (size_t)V;
                    sum_fy_reset += scar_tsallis15_fenchel_young_loss_f64(z_row, V, tgt, NULL, NULL);
                    uint32_t best_v = 0u;
                    float best_l = scar_sanitize_f32(z_row[0]);
                    for (uint32_t v = 1u; v < V; ++v) {
                        float lv = scar_sanitize_f32(z_row[v]);
                        if (lv > best_l) {
                            best_l = lv;
                            best_v = v;
                        }
                    }
                    if (best_v == tgt) ++top1_reset_hits;
                }
            }
        }
    }

    free(stream_bytes); free(stream_ooc); free(win_bytes);
    free(logits); free(probs_tmp); free(actions);

    if (rc != 0) return -1;

    rep.total_eval_bytes       = bwt64;
    rep.total_in_cone_targets  = in_cone_cnt;
    rep.total_ooc_targets      = ooc_cnt;
    rep.total_compacted_pulses = total_pulses;
    rep.loss_fy_stream         = (in_cone_cnt > 0ULL) ? (sum_fy_stream / (double)in_cone_cnt) : 0.0;
    rep.loss_fy_reset          = (in_cone_cnt > 0ULL) ? (sum_fy_reset  / (double)in_cone_cnt) : 0.0;
    rep.context_gain_fy        = rep.loss_fy_reset - rep.loss_fy_stream;
    rep.loss_vac_fy            = (ooc_cnt > 0ULL)     ? (sum_vac_fy    / (double)ooc_cnt)     : 0.0;
    rep.top1_acc_stream        = (in_cone_cnt > 0ULL) ? ((double)top1_stream_hits / (double)in_cone_cnt) : 0.0;
    rep.top1_acc_reset         = (in_cone_cnt > 0ULL) ? ((double)top1_reset_hits  / (double)in_cone_cnt) : 0.0;
    rep.cap_support_recall_stream = (in_cone_cnt > 0ULL) ? ((double)cap_recall_hits / (double)in_cone_cnt) : 0.0;
    rep.mean_support_size      = (total_scored > 0ULL) ? (sum_support / (double)total_scored) : 0.0;
    rep.ooc_abstain_recall     = (ooc_cnt > 0ULL)     ? ((double)ooc_abstain_hits / (double)ooc_cnt) : 0.0;
    rep.in_cone_false_vac_rate = (in_cone_cnt > 0ULL) ? ((double)false_vac_hits   / (double)in_cone_cnt) : 0.0;
    rep.f2_compression_ratio   = (total_pulses > 0ULL) ? ((double)bwt64 / (double)total_pulses) : 1.0;
    rep.total_g0_pulses        = total_g0_pulses;
    rep.total_s1_pulses        = total_s1_pulses;
    rep.total_s2_pulses        = total_s2_pulses;
    rep.uscar_query_hits       = total_uscar_hits;

    *out_rep = rep;
    return 0;
}

static void scar_cpu_get_last_organ_counts(
    void* ctx,
    uint64_t* out_g0_pulses,
    uint64_t* out_s1_pulses,
    uint64_t* out_s2_pulses,
    uint64_t* out_uscar_hits
) {
    const ScarCpuEngine* eng = (const ScarCpuEngine*)ctx;
    if (out_g0_pulses  != NULL) *out_g0_pulses  = (eng != NULL) ? eng->last_g0_pulses  : 0ULL;
    if (out_s1_pulses  != NULL) *out_s1_pulses  = (eng != NULL) ? eng->last_s1_pulses  : 0ULL;
    if (out_s2_pulses  != NULL) *out_s2_pulses  = (eng != NULL) ? eng->last_s2_pulses  : 0ULL;
    if (out_uscar_hits != NULL) *out_uscar_hits = (eng != NULL) ? eng->last_uscar_hits : 0ULL;
}

static int scar_cpu_eval_state_init_cb(void* ctx, uint32_t batch_size, ScarBusStateO1* out_st) {
    return scar_cpu_bus_state_init((const ScarCpuEngine*)ctx, batch_size, out_st);
}

static int scar_cpu_eval_forward_cb(
    void* ctx,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B,
    uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    return scar_cpu_forward_sequence(
        (const ScarCpuEngine*)ctx, state, byte_ids, B, T,
        out_logits, out_probs, out_actions, out_num_pulses
    );
}

static int scar_cpu_eval_ghost_cb(
    void* ctx,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes,
    float* out_branch_scores
) {
    return scar_cpu_speculative_ghost_jump(
        (const ScarCpuEngine*)ctx, state, gj, prefix_bytes, prefix_len,
        anti_loop_penalty, out_best_branch_bytes, out_branch_scores
    );
}

int scar_cpu_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
) {
    if (sfield_path == NULL || val_shard == NULL || out_rep == NULL) return -1;
    ScarCpuEngine* eng = NULL;
    if (scar_cpu_engine_load_mmap(sfield_path, uscar_path, &eng) != 0 || eng == NULL) {
        return -1;
    }
    ScarCanonicalEvalBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.backend_id             = SCAR_EVAL_BACKEND_CPU;
    ops.vocab_size             = eng->cfg.vocab_size;
    ops.d_form                 = eng->cfg.d_form;
    ops.d_world                = eng->cfg.d_world;
    ops.d_bus                  = eng->cfg.d_bus;
    ops.d_key                  = eng->cfg.d_key;
    ops.num_cycles             = eng->cfg.num_cycles;
    ops.num_mos_experts        = eng->cfg.num_mos_experts;
    ops.lean_mode              = eng->cfg.lean_mode;
    ops.zero_copy_verified     = 0;
    ops.ctx                    = eng;
    ops.bus_state_init         = scar_cpu_eval_state_init_cb;
    ops.bus_state_free         = scar_cpu_bus_state_free;
    ops.forward_sequence       = scar_cpu_eval_forward_cb;
    ops.speculative_ghost_jump = scar_cpu_eval_ghost_cb;
    ops.get_last_organ_counts  = scar_cpu_get_last_organ_counts;

    int rc = scar_canonical_eval_run_backend(&ops, uscar_path, val_shard, ref_corpus_shard, cfg, out_rep);
    scar_cpu_engine_free(eng);
    return rc;
}

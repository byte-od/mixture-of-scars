/*
 * native/include/ai/titan/scar_model_layout.h
 *
 * Canonical Shared Titan Model Layer IDs, HEAD_SCALARS Bounds, Model Config Helpers,
 * and Titan Training Schedule / Best-Checkpoint Path Derivation shared across:
 *   - C99 SIMD Reference Engine (src/ai/titan/cpu/scar_engine_cpu.c, scar_lean_cpu.c)
 *   - Apple Metal Zero-Copy Engine (src/ai/titan/metal/scar_metal_infer.mm)
 *   - NVIDIA CUDA Titan Engine & Trainer (byte-od/scar_b2b overlay)
 *
 * Guarantees cos > 0.9999 cross-backend parity on crystal_only .sfield.scar v9 containers.
 */

#ifndef SCAR_MODEL_LAYOUT_H
#define SCAR_MODEL_LAYOUT_H

#include "scar_api.h"
#include "scar_operator_core.h"

#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Canonical Tensor Layer IDs in .sfield.scar v9 (SCARFDv9)
 * ============================================================================ */

#define SCAR_LID_BYTE_FORM_POLES    100u  /* [256, d_form] float32 */
#define SCAR_LID_BYTE_WORLD_POLES   101u  /* [256, d_world] float32 */
#define SCAR_LID_REFLEX_POLES       102u  /* [256, d_form] float32 */
#define SCAR_LID_OUT_FORM_ANCHORS   103u  /* [256, d_form] float32 */
#define SCAR_LID_OUT_WORLD_ANCHORS  104u  /* [256, d_world] float32 */
#define SCAR_LID_OUT_BUS_ANCHORS    105u  /* [256, d_bus] float32 */
#define SCAR_LID_VALUE_POLE         106u  /* [1, d_world] float32 */
#define SCAR_LID_GOLDEN_U_LANG      107u  /* [8, d_world] float32 orthonormal rows */
#define SCAR_LID_BEHRENS_SCHARF     108u  /* [16, d_key] float32: rows 0..7 U_tilde_J, 8..15 U_J */
#define SCAR_LID_HEAD_SCALARS       109u  /* [16] float32: mix_w[3], temp, cap_gain, reflex_temp, ngram_w[7], tier_mix[3] */
#define SCAR_LID_POINT3D_POLES      110u  /* [16, d_world] float32 + [16, 3] target dirs */

#define SCAR_LID_BUS_QKV_E8         200u  /* E8 [out_qkv, in_qkv], in_qkv=d_f+d_w, out_qkv=((2*d_k+d_b+G+63)&~63) */
#define SCAR_LID_BUS_QKV_TERN_A     201u  /* 2-bit [r_s, in_qkv/4] */
#define SCAR_LID_BUS_QKV_TERN_B     202u  /* 2-bit [out_qkv, r_s/4] */

#define SCAR_LID_TRI_COMPASS_E8     210u  /* E8 [d_bus, 3*d_world] */
#define SCAR_LID_TRI_COMPASS_TERN_A 211u
#define SCAR_LID_TRI_COMPASS_TERN_B 212u

#define SCAR_LID_POINT3D_VEL_E8     220u  /* E8 [64, d_world + 64] for PointScarFlow 3D */
#define SCAR_LID_POINT3D_VEL_TA     221u  /* 2-bit [r_s, (d_world + 64)/4] */
#define SCAR_LID_POINT3D_VEL_TB     222u  /* 2-bit [64, (r_s + 3)/4] */

/* Per Macro-Cycle m in [0 .. num_cycles-1], base = 300 + m * 32.
 * SCAR_MAX_MACRO_CYCLES (2038u, single-source in scar_api.h) guarantees 300 + (m * 32) + 28 <= 65512 <= 65535. */
#ifndef SCAR_MAX_MOS_EXPERTS
#define SCAR_MAX_MOS_EXPERTS        65535u
#endif
#ifndef SCAR_P3D_MAX_WS_BYTES
#define SCAR_P3D_MAX_WS_BYTES       (4ULL * 1024ULL * 1024ULL)
#endif

/* Canonical model dimension alignment & operator width helpers (single source across C99/Metal/CUDA) */
SCAR_HD uint32_t scar_model_align64_dim(uint32_t d) {
    if (d >= SCAR_MAX_DIM_ALIGN64) return SCAR_MAX_DIM_ALIGN64;
    uint32_t a = (uint32_t)SCAR_ALIGN64_U64((uint64_t)d);
    if (a < 64u) a = 64u;
    return a;
}

SCAR_HD uint32_t scar_model_qkv_rows(uint32_t dk, uint32_t db, uint32_t G) {
    return scar_core_model_qkv_rows(dk, db, G);
}

SCAR_HD uint32_t scar_model_flow_cond_cols(uint32_t d_partner, uint32_t db) {
    uint64_t raw = (uint64_t)d_partner + (uint64_t)db + 4ULL;
    if (raw > (uint64_t)(UINT32_MAX - 63u)) return (UINT32_MAX & ~63u);
    return (uint32_t)SCAR_ALIGN64_U64(raw);
}

/* Single-source Law-10 checkpoint cadence: always >= 10 steps (Zero-Sync friendly) */
SCAR_HD uint32_t scar_default_ckpt_every(uint32_t total_steps) {
    return (total_steps >= 100u) ? (total_steps / 10u) : 10u;
}

/* Canonical operator tau_base / gamma_scar / MoS seeding & update constants */
#define SCAR_TAU_UPDATE_LO_CUDA          (-4.0f)
#define SCAR_TAU_UPDATE_HI_CUDA          4.0f
#define SCAR_TAU_SHELL_ABS_MAX           16.0f
#define SCAR_TAU_SADDLE_PROBE_EPS        0.05f
#define SCAR_TAU_ZERO_DEADZONE           1e-4f
#define SCAR_GAMMA_UPDATE_ABS_MAX        2.5f
#define SCAR_INIT_TAU_BUS_QKV            0.85f
#define SCAR_INIT_TAU_TRI_COMPASS        0.55f
#define SCAR_INIT_TAU_POINT3D_VEL        0.45f
#define SCAR_INIT_TAU_FLOW               0.50f
#define SCAR_INIT_TAU_FLOW_COLLINEAR     0.12f
#define SCAR_INIT_TAU_MIX                0.40f
#define SCAR_MOS_SEED_T0_KAPPA           0.12f
#define SCAR_MOS_SEED_T0_GAMMA           0.25f
#define SCAR_MOS_EXPAND_DORMANT_KAPPA    1.01f
#define SCAR_MOS_EXPAND_FALLBACK_GAMMA   0.15f
#define SCAR_MOS_WAKE_GAMMA_THRESH       1e-3f
#define SCAR_MOS_KG_KAPPA_UPD_LO         (-0.10f)
#define SCAR_MOS_KG_KAPPA_UPD_HI         0.85f
#define SCAR_MOS_KG_GAMMA_UPD_LO         0.02f
#define SCAR_MOS_KG_GAMMA_UPD_HI         2.50f
#define SCAR_MOS_KG_GRAD_CLAMP           2.0f
#define SCAR_MOS_KG_KAPPA_LR_MULT        0.15f
#define SCAR_MOS_KG_GAMMA_LR_MULT        0.25f

/* Dimension-scaled MoS cone horizon kappa (avoids 4.7-sigma dead-zone at d_cond >= 512) */
SCAR_HD float scar_mos_scaled_kappa_f32(uint32_t d_cond) {
    uint32_t d_eff = (d_cond > 0u) ? d_cond : 1u;
    float s = 0.50f / sqrtf((float)d_eff);
    return (s < SCAR_MOS_SEED_T0_KAPPA) ? s : SCAR_MOS_SEED_T0_KAPPA;
}

/* Single-source HEAD_SCALARS[0..15] seed, update bounds & execution threshold validation */
SCAR_HD void scar_head_scalar_default_v9(int is_lean, float out_hs[SCAR_HS_COUNT]) {
    for (uint32_t i = 0u; i < SCAR_HS_COUNT; ++i) {
        out_hs[i] = scar_core_default_head_scalar_f32(i, is_lean);
    }
}

SCAR_HD void scar_head_scalar_update_bounds(uint32_t idx, float* out_lo, float* out_hi, float* out_lr_mult) {
    float lo = 0.0f, hi = 2.0f, lm = 0.25f;
    if (idx <= SCAR_HS_MIX_BUS) {
        lo = 0.05f; hi = 2.50f; lm = 0.50f;
    } else if (idx == SCAR_HS_HEAD_TEMP || idx == SCAR_HS_REFLEX_TEMP) {
        lo = 0.25f; hi = 32.0f; lm = 2.00f;
    } else if (idx == SCAR_HS_CAP_GAIN) {
        lo = 0.00f; hi = SCAR_CAP_GAIN_MAX_F32; lm = 0.50f;
    } else if (idx >= SCAR_HS_NGRAM_BASE && idx < SCAR_HS_TIER_WY) {
        lo = 0.01f; hi = 2.00f; lm = 0.25f;
    } else if (idx == SCAR_HS_TIER_WY) {
        lo = 0.05f; hi = 1.50f; lm = 0.50f;
    } else {
        lo = 0.00f; hi = 1.50f; lm = 0.50f;
    }
    if (out_lo) *out_lo = lo;
    if (out_hi) *out_hi = hi;
    if (out_lr_mult) *out_lr_mult = lm;
}

/* Single-source bounded HEAD_SCALARS[0..15] analytical step shared by CUDA Titan & C99 Lean */
SCAR_HD float scar_head_scalar_step_f32(uint32_t idx, float raw_cur, float raw_grad, float raw_lr) {
    float cur = scar_core_sanitize_f32(raw_cur);
    if (idx >= SCAR_HS_COUNT) return cur;
    float lr_c = scar_core_sanitize_f32(raw_lr);
    if (lr_c > 2.0f) lr_c = 2.0f;
    if (!(lr_c > 0.0f)) return cur;
    float g = scar_core_sanitize_f32(raw_grad);
    if (g < -4.0f) g = -4.0f;
    if (g >  4.0f) g =  4.0f;
    if (scar_core_abs_f32(g) <= 1e-20f) return cur;
    float lo = 0.0f, hi = 2.0f, lr_m = 0.25f;
    scar_head_scalar_update_bounds(idx, &lo, &hi, &lr_m);
    float upd = scar_core_sanitize_f32(cur - lr_m * lr_c * g);
    if (upd < lo) upd = lo;
    if (upd > hi) upd = hi;
    return upd;
}

SCAR_HD int scar_validate_and_clamp_exec_thresholds(
    float* f2_theta,
    float* s1_theta,
    float* s2_theta,
    float* vacuum_kappa
) {
    if (f2_theta) {
        if (!scar_isfinite_f32(*f2_theta)) return -1;
        if (*f2_theta < 0.0f) *f2_theta = 0.0f;
        if (*f2_theta > SCAR_EXEC_F2_THETA_MAX_F32) *f2_theta = SCAR_EXEC_F2_THETA_MAX_F32;
    }
    if (s1_theta) {
        if (!scar_isfinite_f32(*s1_theta)) return -1;
        if (*s1_theta < 0.0f) *s1_theta = 0.0f;
        if (*s1_theta > SCAR_EXEC_GATE_THETA_MAX_F32) *s1_theta = SCAR_EXEC_GATE_THETA_MAX_F32;
    }
    if (s2_theta) {
        if (!scar_isfinite_f32(*s2_theta)) return -1;
        if (*s2_theta < 0.0f) *s2_theta = 0.0f;
        if (*s2_theta > SCAR_EXEC_GATE_THETA_MAX_F32) *s2_theta = SCAR_EXEC_GATE_THETA_MAX_F32;
    }
    if (vacuum_kappa) {
        if (!scar_isfinite_f32(*vacuum_kappa)) return -1;
        if (*vacuum_kappa < -SCAR_EXEC_VACUUM_KAPPA_ABS_F32) *vacuum_kappa = -SCAR_EXEC_VACUUM_KAPPA_ABS_F32;
        if (*vacuum_kappa >  SCAR_EXEC_VACUUM_KAPPA_ABS_F32) *vacuum_kappa =  SCAR_EXEC_VACUUM_KAPPA_ABS_F32;
    }
    return 0;
}

/* Single-source fail-closed strict execution threshold validator (zero silent clamping). */
SCAR_HD int scar_validate_exec_thresholds_strict(
    float f2_theta,
    uint32_t f2_max_patch_bytes,
    float s1_theta,
    float s2_theta
) {
    float f2_c = f2_theta, s1_c = s1_theta, s2_c = s2_theta;
    if (scar_validate_and_clamp_exec_thresholds(&f2_c, &s1_c, &s2_c, NULL) != 0) return -2;
    if (f2_c != f2_theta || s1_c != s1_theta || s2_c != s2_theta) return -2;
    if (f2_max_patch_bytes < SCAR_EXEC_F2_PATCH_BYTES_MIN || f2_max_patch_bytes > SCAR_EXEC_F2_PATCH_BYTES_MAX) return -2;
    if (s1_theta > s2_theta) return -2;
    return 0;
}
#define SCAR_CYCLE_BASE(m)          (300u + (uint32_t)(m) * 32u)
#define SCAR_LID_FLOW_F_E8(m)       (SCAR_CYCLE_BASE(m) + 0u)   /* [2*d_form*r_b, pad64(d_world+d_bus+4)] */
#define SCAR_LID_FLOW_F_TA(m)       (SCAR_CYCLE_BASE(m) + 1u)
#define SCAR_LID_FLOW_F_TB(m)       (SCAR_CYCLE_BASE(m) + 2u)
#define SCAR_LID_FLOW_F_MOS_P(m)    (SCAR_CYCLE_BASE(m) + 3u)   /* [E, d_world] float32 expert poles */
#define SCAR_LID_FLOW_F_MOS_KG(m)   (SCAR_CYCLE_BASE(m) + 4u)   /* [2, E] float32: row0 kappa, row1 gamma */
#define SCAR_LID_FLOW_F_MOS_U(m)    (SCAR_CYCLE_BASE(m) + 5u)   /* 2-bit [E * r_m, d_form / 4] */
#define SCAR_LID_FLOW_F_MOS_A(m)    (SCAR_CYCLE_BASE(m) + 6u)   /* 2-bit [E * r_m, (d_world + d_bus) / 4] */
#define SCAR_LID_FLOW_F_MOS_B(m)    (SCAR_CYCLE_BASE(m) + 7u)   /* 2-bit [E * r_m, d_form / 4] */

#define SCAR_LID_FLOW_W_E8(m)       (SCAR_CYCLE_BASE(m) + 10u)  /* [2*d_world*r_b, pad64(d_form+d_bus+4)] */
#define SCAR_LID_FLOW_W_TA(m)       (SCAR_CYCLE_BASE(m) + 11u)
#define SCAR_LID_FLOW_W_TB(m)       (SCAR_CYCLE_BASE(m) + 12u)
#define SCAR_LID_FLOW_W_MOS_P(m)    (SCAR_CYCLE_BASE(m) + 13u)  /* [E, d_form] float32 */
#define SCAR_LID_FLOW_W_MOS_KG(m)   (SCAR_CYCLE_BASE(m) + 14u)  /* [2, E] float32 */
#define SCAR_LID_FLOW_W_MOS_U(m)    (SCAR_CYCLE_BASE(m) + 15u)  /* 2-bit [E * r_m, d_world / 4] */
#define SCAR_LID_FLOW_W_MOS_A(m)    (SCAR_CYCLE_BASE(m) + 16u)  /* 2-bit [E * r_m, (d_form + d_bus) / 4] */
#define SCAR_LID_FLOW_W_MOS_B(m)    (SCAR_CYCLE_BASE(m) + 17u)  /* 2-bit [E * r_m, d_world / 4] */

/* Block-Cayley Harmonic Mixer per cycle m (FWHT-64 + BlockCayley + Unified 2-Bit Ternary Scar) */
#define SCAR_LID_MIX_W_E8(m)        (SCAR_CYCLE_BASE(m) + 20u)  /* [d_world, d_form + d_bus] */
#define SCAR_LID_MIX_F_E8(m)        (SCAR_CYCLE_BASE(m) + 21u)  /* [d_form, d_world + d_bus] */
#define SCAR_LID_MIX_W_TA(m)        (SCAR_CYCLE_BASE(m) + 22u)  /* 2-bit [r_s, (d_form + d_bus)/4] */
#define SCAR_LID_MIX_W_TB(m)        (SCAR_CYCLE_BASE(m) + 23u)  /* 2-bit [d_world, (r_s + 3)/4] */
#define SCAR_LID_MIX_F_TA(m)        (SCAR_CYCLE_BASE(m) + 24u)  /* 2-bit [r_s, (d_world + d_bus)/4] */
#define SCAR_LID_MIX_F_TB(m)        (SCAR_CYCLE_BASE(m) + 25u)  /* 2-bit [d_form, (r_s + 3)/4] */

/* Optional Interleaved Multi-Head SCache Pure-WY Stage per cycle m in [1 .. num_cycles-1] (SCAR_SFIELD_FLAG_SCACHE_MH) */
#define SCAR_LID_CYCLE_MEM_QKV_E8(m) (SCAR_CYCLE_BASE(m) + 26u) /* E8 [out_qkv, d_form + d_world] */
#define SCAR_LID_CYCLE_MEM_QKV_TA(m) (SCAR_CYCLE_BASE(m) + 27u) /* 2-bit [r_s, (d_form + d_world)/4] */
#define SCAR_LID_CYCLE_MEM_QKV_TB(m) (SCAR_CYCLE_BASE(m) + 28u) /* 2-bit [out_qkv, (r_s + 3)/4] */

/* ADV-03 single-source predicate: returns 1 for primary required E8 operators (BUS_QKV_E8,
 * FLOW_F_E8(m), FLOW_W_E8(m), CYCLE_MEM_QKV_E8(m)) that MUST carry scar_rank >= 1 on disk (AGENTS.md §4.1). */
SCAR_HD int scar_sfield_v9_is_primary_e8_lid(uint16_t lid) {
    if (lid == (uint16_t)SCAR_LID_BUS_QKV_E8) return 1;
    if (lid >= 300u) {
        uint32_t off = (uint32_t)(lid - 300u) & 31u;
        return (off == 0u || off == 10u || off == 26u) ? 1 : 0;
    }
    return 0;
}

/* ============================================================================
 * 2. Harmonic Pseudo-Time 4-Channel Encoding & WY Bus Channel Mapping
 * ============================================================================ */

SCAR_HD void scar_encode_tau4(float tau_val, float out4[4]) {
    scar_core_encode_tau4(tau_val, out4);
}

/* Canonical 16-channel cyclic subspace-to-bus channel map (preserves lossless isometric width expansion!) */
SCAR_HD uint32_t scar_wy_bus_channel(uint32_t db, uint32_t G, uint32_t d_sub, uint32_t g, uint32_t s) {
    return scar_core_wy_bus_channel(db, G, d_sub, g, s);
}

SCAR_HD uint32_t scar_wy_bus_channel_ex(uint32_t db, uint32_t G, uint32_t d_sub, uint32_t g, uint32_t s, int is_mh) {
    return scar_core_wy_bus_channel_ex(db, G, d_sub, g, s, is_mh);
}

/* Exact bijection inverse of scar_wy_bus_channel: maps bus channel b_ch -> physical w_fast row gs = g * d_sub + s */
SCAR_HD uint32_t scar_wy_subspace_row_from_channel(uint32_t db, uint32_t G, uint32_t d_sub, uint32_t b_ch) {
    if (G > 0u && G <= (db >> 4u) && (db % (16u * G)) == 0u) {
        uint32_t tile16g = 16u * G;
        uint32_t blk = b_ch / tile16g;
        uint32_t rem = b_ch - blk * tile16g;
        return (rem >> 4) * d_sub + ((blk << 4) | (rem & 15u));
    }
    return b_ch;
}

/* Single-source canonical default associative key dimension from d_model (64-aligned). */
SCAR_HD uint32_t scar_model_default_d_key(uint32_t d_model) {
    return (d_model >= 256u) ? ((d_model >> 1) & ~63u) : d_model;
}

/* Pack/unpack (ring_len, biorth_slots) in SCAR_LID_HEAD_SCALARS descriptor.rank.
 * Bit 31 (SCAR_SFIELD_BUS_CAPS_TAG) marks explicitly packed v9 descriptors so even
 * non-Lean Titan containers with ring_len == 0 or (0, 0) round-trip losslessly,
 * while untagged legacy descriptors retain 100% backward compatibility. */
#define SCAR_SFIELD_BUS_CAPS_TAG         0x80000000u
#define SCAR_SFIELD_MAX_RING_LEN         0x7FFFu
#define SCAR_SFIELD_MAX_BIORTH_SLOTS     0xFFFFu
#define SCAR_SFIELD_DEFAULT_RING_LEN     16u
#define SCAR_SFIELD_DEFAULT_BIORTH_SLOTS 16u
#define SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS 4u

SCAR_HD uint32_t scar_pack_sfield_bus_caps(uint32_t ring_len, uint32_t biorth_slots) {
    uint32_t rl = (ring_len > SCAR_SFIELD_MAX_RING_LEN) ? SCAR_SFIELD_MAX_RING_LEN : ring_len;
    uint32_t bs = (biorth_slots > SCAR_SFIELD_MAX_BIORTH_SLOTS) ? SCAR_SFIELD_MAX_BIORTH_SLOTS : biorth_slots;
    return SCAR_SFIELD_BUS_CAPS_TAG | (rl << 16) | bs;
}

SCAR_HD void scar_unpack_sfield_bus_caps(uint32_t desc_rank, uint32_t hdr_flags, uint32_t* io_ring_len, uint32_t* io_biorth_slots) {
    if ((desc_rank & SCAR_SFIELD_BUS_CAPS_TAG) != 0u || (hdr_flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) {
        *io_ring_len     = (desc_rank >> 16) & SCAR_SFIELD_MAX_RING_LEN;
        *io_biorth_slots = desc_rank & SCAR_SFIELD_MAX_BIORTH_SLOTS;
    } else if ((desc_rank >> 16) > 0u) {
        *io_ring_len     = (desc_rank >> 16) & SCAR_SFIELD_MAX_RING_LEN;
        *io_biorth_slots = desc_rank & SCAR_SFIELD_MAX_BIORTH_SLOTS;
    } else if (desc_rank > 0u) {
        *io_biorth_slots = desc_rank;
    }
}

/* Single-source fail-closed validator for SCache BiorthogonalDualWheel (biorth_slots, biorth_buckets) geometry. */
SCAR_HD int scar_validate_biorth_buckets(uint32_t biorth_slots, uint32_t biorth_buckets) {
    if (biorth_slots == 0u) {
        return (biorth_buckets <= 1u) ? 0 : -1;
    }
    if (biorth_buckets < 1u || biorth_buckets > SCAR_BIORTH_MAX_BUCKETS) return -1;
    if (biorth_buckets > biorth_slots || (biorth_slots % biorth_buckets) != 0u) return -1;
    return 0;
}

/* Single-source fail-closed validator/canonicalizer for .sfield.scar v9 SCache (ring_len, biorth_slots, biorth_buckets). */
SCAR_HD int scar_validate_sfield_bus_caps(
    uint32_t ring_len,
    uint32_t biorth_slots,
    uint32_t biorth_buckets,
    uint32_t* out_eff_bb
) {
    if (ring_len > SCAR_SFIELD_MAX_RING_LEN || biorth_slots > SCAR_SFIELD_MAX_BIORTH_SLOTS) {
        return -1;
    }
    uint32_t eff_bb = (biorth_buckets > 0u) ? biorth_buckets : 1u;
    if (scar_validate_biorth_buckets(biorth_slots, eff_bb) != 0) {
        return -1;
    }
    if (out_eff_bb != NULL) *out_eff_bb = eff_bb;
    return 0;
}

/* Pack/unpack biorth_buckets ([1..64]) in SCAR_LID_OUT_BUS_ANCHORS descriptor.rank using bit 31 tag.
 * Legacy untagged descriptors have rank == 0 -> canonicalize default against biorth_slots.
 * Returns 0 on valid descriptor, -1 on forged/contradictory rank or bucket geometry (fail-closed Law 1). */
SCAR_HD uint32_t scar_pack_sfield_biorth_buckets(uint32_t biorth_buckets) {
    uint32_t bb = (biorth_buckets < 1u) ? 1u : ((biorth_buckets > SCAR_BIORTH_MAX_BUCKETS) ? SCAR_BIORTH_MAX_BUCKETS : biorth_buckets);
    return SCAR_SFIELD_BUS_CAPS_TAG | bb;
}

SCAR_HD int scar_unpack_sfield_biorth_buckets(
    uint32_t desc_rank,
    uint32_t biorth_slots,
    uint32_t* io_biorth_buckets
) {
    if (io_biorth_buckets == NULL) return -1;
    if (desc_rank == 0u) {
        uint32_t cur = *io_biorth_buckets;
        if (biorth_slots == 0u || scar_validate_biorth_buckets(biorth_slots, cur) != 0) {
            *io_biorth_buckets = 1u;
        }
        return 0;
    }
    if ((desc_rank & SCAR_SFIELD_BUS_CAPS_TAG) == 0u) return -1;
    if ((desc_rank & 0x7FFF0000u) != 0u) return -1;
    uint32_t bb = desc_rank & SCAR_SFIELD_MAX_BIORTH_SLOTS;
    if (bb < 1u || scar_validate_biorth_buckets(biorth_slots, bb) != 0) return -1;
    *io_biorth_buckets = bb;
    return 0;
}

/* Single-source fail-closed unpacker for .sfield.scar v9 SCache (ring_len, biorth_slots, biorth_buckets). */
SCAR_HD int scar_unpack_sfield_scache_caps(
    uint32_t hdr_flags,
    int has_hs,
    uint32_t hs_desc_rank,
    int has_ob,
    uint32_t ob_desc_rank,
    uint32_t* out_ring_len,
    uint32_t* out_biorth_slots,
    uint32_t* out_biorth_buckets
) {
    const int is_lean = ((hdr_flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) ? 1 : 0;
    uint32_t rl = is_lean ? 0u : SCAR_SFIELD_DEFAULT_RING_LEN;
    uint32_t bs = is_lean ? 0u : SCAR_SFIELD_DEFAULT_BIORTH_SLOTS;
    uint32_t bb = is_lean ? 1u : SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS;
    if (has_hs) {
        scar_unpack_sfield_bus_caps(hs_desc_rank, hdr_flags, &rl, &bs);
    }
    if (has_ob) {
        if (scar_unpack_sfield_biorth_buckets(ob_desc_rank, bs, &bb) != 0) {
            return -1;
        }
    }
    if (out_ring_len != NULL)       *out_ring_len       = rl;
    if (out_biorth_slots != NULL)   *out_biorth_slots   = bs;
    if (out_biorth_buckets != NULL) *out_biorth_buckets = bb;
    return 0;
}

/* ============================================================================
 * 3. Shared Backend-Polymorphic Canonical Evaluation Driver (libscar_titan)
 * ============================================================================ */

typedef struct {
    uint32_t backend_id;
    uint32_t vocab_size;
    uint32_t d_form;
    uint32_t d_world;
    uint32_t d_bus;
    uint32_t d_key;
    uint32_t num_cycles;
    uint32_t num_mos_experts;
    uint32_t lean_mode;
    int      zero_copy_verified;
    void*    ctx;
    int  (*bus_state_init)(void* ctx, uint32_t batch_size, ScarBusStateO1* out_st);
    void (*bus_state_free)(ScarBusStateO1* st);
    int  (*forward_sequence)(
        void* ctx,
        ScarBusStateO1* state,
        const uint8_t* byte_ids,
        uint32_t B,
        uint32_t T,
        float* out_logits,
        float* out_probs,
        uint8_t* out_actions,
        uint32_t* out_num_pulses
    );
    int  (*speculative_ghost_jump)(
        void* ctx,
        const ScarBusStateO1* state,
        VirtualGhostJumpDelta* gj,
        const uint8_t* prefix_bytes,
        uint32_t prefix_len,
        float anti_loop_penalty,
        uint8_t* out_best_branch_bytes,
        float* out_branch_scores
    );
    void (*get_last_organ_counts)(
        void* ctx,
        uint64_t* out_g0_pulses,
        uint64_t* out_s1_pulses,
        uint64_t* out_s2_pulses,
        uint64_t* out_uscar_hits
    );
} ScarCanonicalEvalBackendOps;

int scar_canonical_eval_run_backend(
    const ScarCanonicalEvalBackendOps* ops,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
);

/* ============================================================================
 * 4. Titan Training Schedule, Best-Checkpoint Policy & Dual-Path Derivation
 *    (Plain static inline = implicit __host__ in CUDA; strictly isolated in ai/titan/)
 * ============================================================================ */

/* Single-source Law-10 checkpoint cadence: always >= 10 steps (Zero-Sync friendly) */
static inline uint32_t scar_cli_default_ckpt_every(uint32_t total_steps) {
    return scar_default_ckpt_every(total_steps);
}

/* Single-source AGENTS.md §4.3 best-checkpoint selection predicate (strictly finite loss_tsallis_cap >= 0) */
static inline int scar_cli_should_update_best_cap(
    float loss_tsallis_cap,
    int has_best,
    float best_loss
) {
    return (scar_isfinite_f32(loss_tsallis_cap) && loss_tsallis_cap >= 0.0f &&
            (!has_best || loss_tsallis_cap < best_loss)) ? 1 : 0;
}

/* Smooth deterministic cosine LR decay multiplier in [lr_min_scale, 1.0] (Zero-Gaussian) */
static inline float scar_cli_cosine_lr_scale(
    uint32_t step,
    uint32_t total_steps,
    int enable_cosine,
    float lr_min_scale
) {
    if (!enable_cosine || total_steps <= 1u) {
        return 1.0f;
    }
    float ms = scar_core_clamp_unit_f32(lr_min_scale);
    uint32_t s = (step >= total_steps) ? (total_steps - 1u) : step;
    double progress = (double)s / (double)(total_steps - 1u);
    double cos_val = 0.5 * (1.0 + cos(SCAR_PI_F64 * progress));
    return (float)((double)ms + (1.0 - (double)ms) * cos_val);
}

/* Smooth deterministic linear warmup (from lr_min_scale at step=0 to 1.0 at step=w) + cosine LR decay (Zero-Gaussian) */
static inline float scar_cli_warmup_cosine_lr_scale(
    uint32_t step,
    uint32_t total_steps,
    uint32_t warmup_steps,
    int enable_cosine,
    float lr_min_scale
) {
    float ms = scar_core_clamp_unit_f32(lr_min_scale);
    if (warmup_steps == 0u || total_steps <= 1u) {
        return scar_cli_cosine_lr_scale(step, total_steps, enable_cosine, ms);
    }
    uint32_t w = (warmup_steps >= total_steps) ? (total_steps - 1u) : warmup_steps;
    if (step < w) {
        double frac = (double)step / (double)w;
        return (float)((double)ms + (1.0 - (double)ms) * frac);
    }
    return scar_cli_cosine_lr_scale(step - w, total_steps - w, enable_cosine, ms);
}

/* Single-source "<stem>.sfield.scar" -> "<stem>.best.sfield.scar" path derivation (AGENTS.md §4.3) */
static inline int scar_cli_derive_best_sfield_path(
    const char* out_path,
    char* out_best,
    size_t cap
) {
    if (out_best != NULL && cap > 0u) out_best[0] = '\0';
    if (out_path == NULL || out_path[0] == '\0' || out_best == NULL || cap < 32u) {
        return -1;
    }
    const size_t plen = strlen(out_path);
    if (plen >= cap) {
        return -1;
    }
    int n = 0;
    if (plen > 12u && strcmp(out_path + plen - 12u, ".sfield.scar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.sfield.scar", (int)(plen - 12u), out_path);
    } else if (plen > 5u && strcmp(out_path + plen - 5u, ".scar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.scar", (int)(plen - 5u), out_path);
    } else {
        n = snprintf(out_best, cap, "%s.best.sfield.scar", out_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        out_best[0] = '\0';
        return -1;
    }
    return 0;
}

/* Single-source "<stem>.uscar" -> "<stem>.best.uscar" path derivation (AGENTS.md §4.3) */
static inline int scar_cli_derive_best_uscar_path(
    const char* uscar_path,
    char* out_best,
    size_t cap
) {
    if (out_best != NULL && cap > 0u) out_best[0] = '\0';
    if (uscar_path == NULL || uscar_path[0] == '\0' || out_best == NULL || cap < 16u) {
        return -1;
    }
    const size_t len = strlen(uscar_path);
    if (len >= cap) {
        return -1;
    }
    int n = 0;
    if (len > 6u && strcmp(uscar_path + len - 6u, ".uscar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.uscar", (int)(len - 6u), uscar_path);
    } else {
        n = snprintf(out_best, cap, "%s.best.uscar", uscar_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        out_best[0] = '\0';
        return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_MODEL_LAYOUT_H */

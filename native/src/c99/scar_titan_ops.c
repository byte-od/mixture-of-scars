/*
 * native/src/c99/scar_titan_ops.c
 *
 * Canonical Sovereign Titan Domain Operations (libscar_titan — Paper 2a):
 *   1. Default Titan / Lean engine configurations (scar_default_config, scar_lean_default_config)
 *   2. .sfield.scar v9 descriptor & MoS / 3D / Multi-Head SCache validators
 *   3. O(1) ScarBusStateO1 arena layout, binding & disjoint-span validation
 *   4. Mixture of Scars (MoS) factor assembly & VirtualGhostJumpDelta 10-span Law-1 verifier
 *   5. Auto-grow planner/tracker, canonical eval summary, GoldenSlice, SO(2) proper-time,
 *      Tri-Compass & ByteShockFrontEnd causal wave/morpheme primitives
 *
 * Strictly isolated inside libscar_titan (0 Titan symbols exported by libscar_core / libscar_codec / libscar_qw4).
 */

#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Canonical Default Titan Engine Configurations (Zero-Dep Pure Initializers)
 * ============================================================================ */

void scar_default_config(ScarEngineConfig* cfg, uint32_t d_model) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    d_model = scar_model_align64_dim(d_model);

    cfg->vocab_size = 256u;
    cfg->d_form = d_model;
    cfg->d_world = d_model;
    cfg->d_bus = d_model;
    cfg->d_key = scar_model_default_d_key(d_model);
    cfg->num_cycles = (d_model >= 512u) ? 4u : 3u;
    cfg->num_subspaces = 4u;
    cfg->base_rank = 8u;
    cfg->scar_rank = 8u;
    cfg->num_mos_experts = 8u;
    cfg->mos_top_k = 2u;
    cfg->mos_rank = 4u;
    cfg->wy_chunk_size = 64u;
    cfg->ring_len = SCAR_SFIELD_DEFAULT_RING_LEN;
    cfg->biorth_slots = SCAR_SFIELD_DEFAULT_BIORTH_SLOTS;
    cfg->biorth_buckets = SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS;
    cfg->f2_max_patch_bytes = 8u;
    cfg->f2_coalesce_theta = 0.25f;
    cfg->s1_g0_theta = 0.35f;
    cfg->s2_surprise_theta = 0.60f;
    cfg->vacuum_kappa = SCAR_USCAR_DEFAULT_KAPPA_F32;
    cfg->rrr_rho_thresh = 0.65f;
    cfg->vernier_bits = 4u;
    cfg->fast_scar_rank = 0u;
    cfg->lean_mode = 0u;
    cfg->enable_proper_time_phase = 0u;
    cfg->enable_p1_contrastive = 1u;
    cfg->enable_point_3d = 1u;
    cfg->enable_mos_dual_cone = 0u;
    cfg->enable_scache_mh = 0u;
    cfg->num_mem_stages = 1u;
}

void scar_lean_default_config(ScarEngineConfig* cfg, uint32_t d_model) {
    if (cfg == NULL) return;
    scar_default_config(cfg, d_model);
    cfg->num_cycles = 1u;
    cfg->base_rank = 4u;
    cfg->scar_rank = 4u;
    cfg->num_mos_experts = 4u;
    cfg->mos_top_k = 1u;
    cfg->mos_rank = 4u;
    cfg->wy_chunk_size = 16u;
    cfg->ring_len = 0u;
    cfg->biorth_slots = 0u;
    cfg->biorth_buckets = 1u;
    cfg->f2_max_patch_bytes = 1u;
    cfg->f2_coalesce_theta = 0.0f;
    cfg->s1_g0_theta = 0.0f;
    cfg->s2_surprise_theta = 0.32f;
    cfg->vacuum_kappa = 0.18f;
    cfg->vernier_bits = 0u;
    cfg->fast_scar_rank = 0u;
    cfg->lean_mode = 1u;
    cfg->enable_proper_time_phase = 0u;
    cfg->enable_p1_contrastive = 0u;
    cfg->enable_point_3d = 0u;
}

/* ============================================================================
 * 2. Single-Source .sfield.scar v9 Descriptor Validators
 * ============================================================================ */

const ScarTensorDescV9* scar_sfield_v9_find_desc(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid
) {
    if (descs == NULL || lid == 0u) {
        return NULL;
    }
    for (uint32_t i = 0u; i < n_descs; ++i) {
        if (descs[i].layer_id == lid) {
            return &descs[i];
        }
    }
    return NULL;
}

int scar_sfield_v9_validate_f32_desc(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid,
    uint16_t exp_kind,
    uint32_t min_rows,
    uint32_t min_cols,
    uint64_t min_bytes,
    int required,
    const ScarTensorDescV9** out_desc_opt,
    const float** out_ptr_opt
) {
    if (out_desc_opt != NULL) *out_desc_opt = NULL;
    if (out_ptr_opt != NULL)  *out_ptr_opt  = NULL;

    const ScarTensorDescV9* d = scar_sfield_v9_find_desc(descs, n_descs, lid);
    if (d == NULL) {
        return required ? -1 : 0;
    }
    if (base == NULL ||
        (out_ptr_opt != NULL && (((uintptr_t)base & 3u) != 0u)) ||
        d->kind != exp_kind ||
        d->rows < min_rows || d->cols < min_cols ||
        d->byte_offset < 64ULL || (d->byte_offset & 63ULL) != 0ULL ||
        (min_bytes & 3ULL) != 0ULL ||
        d->byte_len < min_bytes ||
        !scar_range_in_bounds_u64(d->byte_offset, d->byte_len, (uint64_t)file_len)) {
        return -1;
    }

    size_t n_f32 = (size_t)(min_bytes >> 2);
    const uint8_t* raw = base + (size_t)d->byte_offset;
    for (size_t i = 0u; i < n_f32; ++i) {
        float v = scar_ld_f32(raw + i * sizeof(float));
        if (!scar_isfinite_f32(v)) {
            return -1;
        }
    }

    if (out_desc_opt != NULL) *out_desc_opt = d;
    if (out_ptr_opt != NULL)  *out_ptr_opt  = (const float*)(const void*)raw;
    return 0;
}

static int scar_v9_tern_pair_ok(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* da,
    const ScarTensorDescV9* db,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank
) {
    if (base == NULL || da == NULL || db == NULL || rank == 0u || rank > 65535u) {
        return 0;
    }
    uint64_t req_ta = scar_op_ta_bytes(rank, cols);
    uint64_t req_tb = scar_op_tb_bytes(rows, rank);
    if (da->kind != SCAR_TKIND_TERN_PACKED || db->kind != SCAR_TKIND_TERN_PACKED ||
        da->rows != rank || da->cols != cols || da->rank != rank ||
        db->rows != rows || db->cols != rank || db->rank != rank ||
        da->byte_offset < 64ULL || (da->byte_offset & 63ULL) != 0ULL ||
        db->byte_offset < 64ULL || (db->byte_offset & 63ULL) != 0ULL ||
        !scar_range_in_bounds_u64(da->byte_offset, da->byte_len, (uint64_t)file_len) ||
        !scar_range_in_bounds_u64(db->byte_offset, db->byte_len, (uint64_t)file_len) ||
        da->byte_len < req_ta || db->byte_len < req_tb) {
        return 0;
    }
    if (scar_ternary_matrix_validate_2bit(base + (size_t)da->byte_offset, rank, cols) != 0 ||
        scar_ternary_matrix_validate_2bit(base + (size_t)db->byte_offset, rows, rank) != 0) {
        return 0;
    }
    return 1;
}

int scar_sfield_v9_validate_e8_scar_op(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t min_rows,
    uint32_t max_rows,
    uint32_t min_cols,
    uint32_t max_cols,
    uint32_t hdr_scar_rank,
    int required,
    int allow_dormant_tri_ta_tb,
    const ScarTensorDescV9** out_de_opt,
    const ScarTensorDescV9** out_da_opt,
    const ScarTensorDescV9** out_db_opt
) {
    if (out_de_opt != NULL) *out_de_opt = NULL;
    if (out_da_opt != NULL) *out_da_opt = NULL;
    if (out_db_opt != NULL) *out_db_opt = NULL;

    const ScarTensorDescV9* de = scar_sfield_v9_find_desc(descs, n_descs, lid_e8);
    if (de == NULL) {
        if ((lid_ta != 0u && scar_sfield_v9_find_desc(descs, n_descs, lid_ta) != NULL) ||
            (lid_tb != 0u && scar_sfield_v9_find_desc(descs, n_descs, lid_tb) != NULL)) {
            return -1;
        }
        return required ? -1 : 0;
    }

    if (base == NULL ||
        de->kind != SCAR_TKIND_E8_CODES ||
        de->rows == 0u || de->cols == 0u || (de->cols & 63u) != 0u ||
        de->rows < min_rows || (max_rows != 0u && de->rows > max_rows) ||
        de->cols < min_cols || (max_cols != 0u && de->cols > max_cols) ||
        de->rank > 65535u ||
        !scar_isfinite_f32(de->tau_base) || !scar_isfinite_f32(de->gamma_scar) ||
        de->byte_offset < 64ULL || (de->byte_offset & 63ULL) != 0ULL ||
        !scar_range_in_bounds_u64(de->byte_offset, de->byte_len, (uint64_t)file_len)) {
        return -1;
    }

    uint64_t req_slab = scar_op_e8_ms_slab_bytes(de->rows, de->cols);
    uint64_t req_codes = scar_op_e8_bytes(de->rows, de->cols);
    if (de->byte_len < req_slab ||
        scar_e8_ms_validate_codes_le240(base + (size_t)de->byte_offset, req_codes) != 0) {
        return -1;
    }

    const ScarTensorDescV9* da = (lid_ta != 0u) ? scar_sfield_v9_find_desc(descs, n_descs, lid_ta) : NULL;
    const ScarTensorDescV9* db = (lid_tb != 0u) ? scar_sfield_v9_find_desc(descs, n_descs, lid_tb) : NULL;

    /* ADV-03: Primary required operators (BUS_QKV_E8, FLOW_F_E8(m), FLOW_W_E8(m)) MUST carry rank >= 1
     * (AGENTS.md §4.1), while legacy secondary operators (TRI_COMPASS_E8, POINT3D_VEL_E8, MIX_W/F_E8)
     * remain backward-compatible with rank == 0 for historical d1024/V3-10 crystals. */
    if (scar_sfield_v9_is_primary_e8_lid(lid_e8) && de->rank == 0u) {
        return -1;
    }

    if (de->rank > 0u) {
        if (lid_ta == 0u || lid_tb == 0u ||
            !scar_v9_tern_pair_ok(base, file_len, da, db, de->rows, de->cols, de->rank)) {
            return -1;
        }
        if (out_da_opt != NULL) *out_da_opt = da;
        if (out_db_opt != NULL) *out_db_opt = db;
    } else if (da != NULL || db != NULL) {
        if (!allow_dormant_tri_ta_tb ||
            lid_e8 != (uint16_t)SCAR_LID_TRI_COMPASS_E8 ||
            hdr_scar_rank == 0u ||
            !scar_v9_tern_pair_ok(base, file_len, da, db, de->rows, de->cols, hdr_scar_rank)) {
            return -1;
        }
        /* Dormant V3-10 TRI_COMPASS TA/TB verified; out_da_opt/out_db_opt intentionally remain NULL */
    }

    if (out_de_opt != NULL) *out_de_opt = de;
    return 0;
}

int scar_sfield_v9_has_any_mos_desc(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint32_t num_cycles
) {
    if (descs == NULL || n_descs == 0u || num_cycles == 0u) return 0;
    for (uint32_t i = 0u; i < n_descs; ++i) {
        uint16_t lid = descs[i].layer_id;
        if (lid < (uint16_t)SCAR_CYCLE_BASE(0)) continue;
        uint32_t m = ((uint32_t)lid - SCAR_CYCLE_BASE(0)) >> 5;
        if (m >= num_cycles || m >= SCAR_MAX_MACRO_CYCLES) continue;
        if (lid == (uint16_t)SCAR_LID_FLOW_F_MOS_P(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m) ||
            lid == (uint16_t)SCAR_LID_FLOW_F_MOS_U(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_F_MOS_A(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_F_MOS_B(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_W_MOS_P(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m) ||
            lid == (uint16_t)SCAR_LID_FLOW_W_MOS_U(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_W_MOS_A(m)  ||
            lid == (uint16_t)SCAR_LID_FLOW_W_MOS_B(m)) {
            return 1;
        }
    }
    return 0;
}

int scar_sfield_v9_reconcile_mos_presence(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint32_t num_cycles,
    uint32_t hdr_flags,
    uint32_t* io_num_mos_experts,
    uint32_t* io_mos_rank
) {
    if (descs == NULL || io_num_mos_experts == NULL || io_mos_rank == NULL) return -1;
    const int flag_has_mos   = ((hdr_flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u) ? 1 : 0;
    const int flag_dual_cone = ((hdr_flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? 1 : 0;
    const int any_mos_desc   = scar_sfield_v9_has_any_mos_desc(descs, n_descs, num_cycles);
    if (!flag_has_mos && !any_mos_desc) {
        if (flag_dual_cone) return -1; /* Fail-closed: DUAL_CONE flag requires HAS_MOS + MoS bank */
        *io_num_mos_experts = 0u;
        *io_mos_rank        = 0u;
        return 0;
    }
    if (!flag_has_mos || *io_num_mos_experts == 0u || *io_num_mos_experts > SCAR_MAX_MOS_EXPERTS) {
        return -1;
    }
    if (flag_dual_cone && !any_mos_desc) {
        return -1;
    }
    return 0;
}

int scar_sfield_v9_reconcile_3d_presence(
    const void* descs_raw,
    uint32_t n_descs,
    uint32_t hdr_flags,
    uint32_t* out_enable_point_3d
) {
    if (out_enable_point_3d != NULL) *out_enable_point_3d = 0u;
    if (descs_raw == NULL && n_descs > 0u) return -1;
    const uint8_t* raw = (const uint8_t*)descs_raw;
    int has_poles = 0, has_vel = 0, has_ta = 0, has_tb = 0;
    uint32_t vel_rank = 0u;
    for (uint32_t i = 0u; i < n_descs; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, raw + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == SCAR_LID_POINT3D_POLES) {
            if (has_poles) return -1;
            has_poles = 1;
        } else if (td.layer_id == SCAR_LID_POINT3D_VEL_E8) {
            if (has_vel) return -1;
            has_vel  = 1;
            vel_rank = td.rank;
        } else if (td.layer_id == SCAR_LID_POINT3D_VEL_TA) {
            if (has_ta) return -1;
            has_ta = 1;
        } else if (td.layer_id == SCAR_LID_POINT3D_VEL_TB) {
            if (has_tb) return -1;
            has_tb = 1;
        }
    }
    const int flag_3d = ((hdr_flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u) ? 1 : 0;
    const int any_3d  = (has_poles || has_vel || has_ta || has_tb) ? 1 : 0;
    if (!flag_3d && !any_3d) {
        return 0;
    }
    if (!flag_3d || !has_poles || !has_vel) return -1;
    /* Preserve Gate 10d legacy unscarred 3D compat: rank == 0 forbids TA/TB; rank > 0 requires both TA and TB */
    if (vel_rank == 0u) {
        if (has_ta || has_tb) return -1;
    } else {
        if (!has_ta || !has_tb) return -1;
    }
    if (out_enable_point_3d != NULL) *out_enable_point_3d = 1u;
    return 0;
}

int scar_sfield_v9_reconcile_mh_presence(
    const void* descs_raw,
    uint32_t n_descs,
    uint32_t num_cycles,
    uint32_t hdr_flags,
    uint32_t db,
    uint32_t dk,
    uint32_t G,
    uint32_t* out_enable_mh,
    uint32_t* out_num_mem_stages
) {
    if (out_enable_mh != NULL) *out_enable_mh = 0u;
    if (out_num_mem_stages != NULL) *out_num_mem_stages = 1u;
    if (descs_raw == NULL && n_descs > 0u) return -1;

    const int flag_mh   = ((hdr_flags & SCAR_SFIELD_FLAG_SCACHE_MH) != 0u) ? 1 : 0;
    const int flag_lean = ((hdr_flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) ? 1 : 0;
    if (flag_mh) {
        if (flag_lean != 0 || num_cycles == 0u || !scar_core_mh_geometry_valid(db, dk, G)) {
            return -1;
        }
    }

    const uint8_t* raw = (const uint8_t*)descs_raw;
    uint32_t e8_cnt = 0u, ta_cnt = 0u, tb_cnt = 0u;
    for (uint32_t i = 0u; i < n_descs; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, raw + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id < 300u) continue;
        const uint32_t rel = (uint32_t)td.layer_id - 300u;
        const uint32_t off = rel & 31u;
        const uint32_t m   = rel >> 5;
        if (off < 26u || off > 28u) continue;
        if (!flag_mh || m == 0u || m >= num_cycles) {
            return -1;
        }
        /* Reject duplicate CYCLE_MEM_QKV_{E8,TA,TB}(m) layer_ids standalone (Law-1!) */
        for (uint32_t j = 0u; j < i; ++j) {
            ScarTensorDescV9 tj;
            memcpy(&tj, raw + (size_t)j * sizeof(ScarTensorDescV9), sizeof(tj));
            if (tj.layer_id == td.layer_id) return -1;
        }
        if (off == 26u) {
            if (td.rank == 0u) return -1;
            ++e8_cnt;
            /* Verify exact 1:1 (TA(m), TB(m)) completeness for this cycle m */
            const uint16_t want_ta = (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m);
            const uint16_t want_tb = (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m);
            int found_ta = 0, found_tb = 0;
            for (uint32_t j = 0u; j < n_descs; ++j) {
                ScarTensorDescV9 tj;
                memcpy(&tj, raw + (size_t)j * sizeof(ScarTensorDescV9), sizeof(tj));
                if (tj.layer_id == want_ta) found_ta = 1;
                if (tj.layer_id == want_tb) found_tb = 1;
            }
            if (!found_ta || !found_tb) return -1;
        } else {
            if (off == 27u) ++ta_cnt;
            else ++tb_cnt;
            /* Verify matching CYCLE_MEM_QKV_E8(m) exists (no orphan TA/TB!) */
            const uint16_t want_e8 = (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m);
            int found_e8 = 0;
            for (uint32_t j = 0u; j < n_descs; ++j) {
                ScarTensorDescV9 tj;
                memcpy(&tj, raw + (size_t)j * sizeof(ScarTensorDescV9), sizeof(tj));
                if (tj.layer_id == want_e8) {
                    found_e8 = 1;
                    break;
                }
            }
            if (!found_e8) return -1;
        }
    }
    if (ta_cnt != e8_cnt || tb_cnt != e8_cnt) {
        return -1;
    }
    if (num_cycles > 0u && e8_cnt >= num_cycles) {
        return -1;
    }

    if (out_enable_mh != NULL) *out_enable_mh = (uint32_t)flag_mh;
    if (out_num_mem_stages != NULL) *out_num_mem_stages = 1u + e8_cnt;
    return 0;
}

int scar_sfield_v9_validate_mos_bank(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_p,
    uint16_t lid_kg,
    uint16_t lid_u,
    uint16_t lid_a,
    uint16_t lid_b,
    uint32_t num_experts,
    uint32_t d_cond,
    uint32_t d_in,
    uint32_t d_target,
    uint32_t* out_mos_rank,
    const ScarTensorDescV9** out_dp_opt,
    const ScarTensorDescV9** out_dkg_opt,
    const ScarTensorDescV9** out_du_opt,
    const ScarTensorDescV9** out_da_opt,
    const ScarTensorDescV9** out_db_opt
) {
    if (out_mos_rank != NULL) *out_mos_rank = 0u;
    if (out_dp_opt   != NULL) *out_dp_opt   = NULL;
    if (out_dkg_opt  != NULL) *out_dkg_opt  = NULL;
    if (out_du_opt   != NULL) *out_du_opt   = NULL;
    if (out_da_opt   != NULL) *out_da_opt   = NULL;
    if (out_db_opt   != NULL) *out_db_opt   = NULL;

    if (base == NULL || descs == NULL ||
        num_experts == 0u || num_experts > SCAR_MAX_MOS_EXPERTS ||
        d_cond == 0u || d_in == 0u || d_target == 0u) {
        return -1;
    }

    const ScarTensorDescV9* dp  = NULL;
    const ScarTensorDescV9* dkg = NULL;
    if (scar_sfield_v9_validate_f32_desc(
            base, file_len, descs, n_descs, lid_p, SCAR_TKIND_POLE_F32,
            num_experts, d_cond, (uint64_t)num_experts * (uint64_t)d_cond * 4ULL,
            1, &dp, NULL) != 0 ||
        dp->cols != d_cond ||
        scar_sfield_v9_validate_f32_desc(
            base, file_len, descs, n_descs, lid_kg, SCAR_TKIND_BUF_F32,
            2u, num_experts, 2ULL * (uint64_t)num_experts * 4ULL,
            1, &dkg, NULL) != 0 ||
        !scar_isfinite_f32(dkg->gamma_scar) ||
        dkg->gamma_scar < 0.0f || dkg->gamma_scar > SCAR_MOS_GAMMA_READ_MAX) {
        return -1;
    }

    const ScarTensorDescV9* du = scar_sfield_v9_find_desc(descs, n_descs, lid_u);
    const ScarTensorDescV9* da = scar_sfield_v9_find_desc(descs, n_descs, lid_a);
    const ScarTensorDescV9* db = scar_sfield_v9_find_desc(descs, n_descs, lid_b);
    if (du == NULL || da == NULL || db == NULL ||
        du->kind != SCAR_TKIND_MOS_2BIT || da->kind != SCAR_TKIND_MOS_2BIT || db->kind != SCAR_TKIND_MOS_2BIT ||
        du->byte_offset < 64ULL || (du->byte_offset & 63ULL) != 0ULL ||
        da->byte_offset < 64ULL || (da->byte_offset & 63ULL) != 0ULL ||
        db->byte_offset < 64ULL || (db->byte_offset & 63ULL) != 0ULL ||
        !scar_range_in_bounds_u64(du->byte_offset, du->byte_len, (uint64_t)file_len) ||
        !scar_range_in_bounds_u64(da->byte_offset, da->byte_len, (uint64_t)file_len) ||
        !scar_range_in_bounds_u64(db->byte_offset, db->byte_len, (uint64_t)file_len) ||
        du->rows < num_experts || (du->rows % num_experts) != 0u) {
        return -1;
    }

    uint32_t rm = du->rows / num_experts;
    uint64_t er = (uint64_t)num_experts * (uint64_t)rm;
    if (rm == 0u || rm > 65535u || er > (uint64_t)INT32_MAX) {
        return -1;
    }

    uint64_t req_u = er * (uint64_t)scar_ternary_row_bytes(d_target);
    uint64_t req_a = er * (uint64_t)scar_ternary_row_bytes(d_in);
    if (du->cols < d_target || du->byte_len < req_u ||
        (uint64_t)da->rows != er || da->cols < d_in || da->byte_len < req_a ||
        (uint64_t)db->rows != er || db->cols < d_target || db->byte_len < req_u) {
        return -1;
    }
    if (scar_ternary_matrix_validate_2bit(base + (size_t)du->byte_offset, (uint32_t)er, d_target) != 0 ||
        scar_ternary_matrix_validate_2bit(base + (size_t)da->byte_offset, (uint32_t)er, d_in) != 0 ||
        scar_ternary_matrix_validate_2bit(base + (size_t)db->byte_offset, (uint32_t)er, d_target) != 0) {
        return -1;
    }

    if (out_mos_rank != NULL) *out_mos_rank = rm;
    if (out_dp_opt   != NULL) *out_dp_opt   = dp;
    if (out_dkg_opt  != NULL) *out_dkg_opt  = dkg;
    if (out_du_opt   != NULL) *out_du_opt   = du;
    if (out_da_opt   != NULL) *out_da_opt   = da;
    if (out_db_opt   != NULL) *out_db_opt   = db;
    return 0;
}

/* ============================================================================
 * 3. Single-Source O(1) ScarBusStateO1 Arena Layout (CPU / Metal / CUDA)
 * ============================================================================ */

int scar_bus_state_compute_layout(
    const ScarEngineConfig* cfg,
    uint32_t batch_size,
    size_t prefix_bytes,
    int has_tri_compass_op,
    ScarBusArenaLayout* out_lay
) {
    if (cfg == NULL || out_lay == NULL || batch_size == 0u ||
        cfg->d_bus == 0u || cfg->d_key == 0u || cfg->d_world == 0u ||
        (prefix_bytes & 63u) != 0u) {
        return -1;
    }
    memset(out_lay, 0, sizeof(*out_lay));

    const uint32_t B       = batch_size;
    const uint32_t db      = cfg->d_bus;
    const uint32_t dk      = cfg->d_key;
    const uint32_t dw      = cfg->d_world;
    const uint32_t G       = (cfg->num_subspaces > 0u) ? cfg->num_subspaces : 4u;
    const uint32_t rl      = cfg->ring_len;
    const uint32_t bs      = cfg->biorth_slots;
    const uint32_t raw_bbk = cfg->biorth_buckets;
    const uint32_t bbk     = (raw_bbk > 0u && bs >= raw_bbk) ? raw_bbk : 1u;
    const uint32_t is_mh   = (cfg->enable_scache_mh != 0u) ? 1u : 0u;
    const uint32_t l_mem   = (cfg->num_mem_stages > 0u) ? cfg->num_mem_stages : 1u;
    if (is_mh != 0u) {
        if (cfg->lean_mode != 0u || !scar_core_mh_geometry_valid(db, dk, G)) {
            return -1;
        }
    } else if (l_mem > 1u) {
        return -1;
    }
    if (cfg->num_cycles > 0u && l_mem > cfg->num_cycles) {
        return -1;
    }
    const uint32_t wf_kdim = scar_core_wy_head_key_dim(dk, (int)is_mh);
    const int has_ring     = (rl > 0u) ? 1 : 0;
    const int has_biorth   = (bs > 0u) ? 1 : 0;
    const int has_tri_hist = (cfg->lean_mode == 0u && has_tri_compass_op != 0) ? 1 : 0;

    out_lay->batch_size       = B;
    out_lay->d_bus            = db;
    out_lay->d_key            = dk;
    out_lay->d_world          = dw;
    out_lay->num_subspaces    = G;
    out_lay->ring_len         = rl;
    out_lay->biorth_slots     = bs;
    out_lay->biorth_buckets   = bbk;
    out_lay->enable_scache_mh = is_mh;
    out_lay->num_mem_stages   = l_mem;
    out_lay->w_fast_key_dim   = wf_kdim;
    out_lay->has_ring         = has_ring;
    out_lay->has_biorth       = has_biorth;
    out_lay->has_tri_hist     = has_tri_hist;
    out_lay->prefix_bytes     = prefix_bytes;

    size_t db_b = 0u, dk_b = 0u, dw_b = 0u, wfk_b = 0u;
    if (scar_checked_mul_sz((size_t)db, sizeof(float), &db_b) != 0 ||
        scar_checked_mul_sz((size_t)dk, sizeof(float), &dk_b) != 0 ||
        scar_checked_mul_sz((size_t)dw, sizeof(float), &dw_b) != 0 ||
        scar_checked_mul_sz((size_t)wf_kdim, sizeof(float), &wfk_b) != 0) {
        return -1;
    }

    size_t cur = prefix_bytes;
    size_t nb  = 0u;

    if (scar_checked_mul3_sz((size_t)B, (size_t)db, wfk_b, &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_w_fast) != 0) return -1;
    out_lay->off_w_fast_inner = cur;
    if (l_mem > 1u) {
        size_t nb_inner = 0u;
        if (scar_checked_mul_sz((size_t)(l_mem - 1u), nb, &nb_inner) != 0 ||
            scar_checked_add_align64(&cur, nb_inner, &out_lay->off_w_fast_inner) != 0) return -1;
    }
    if (scar_checked_mul_sz((size_t)B, dk_b, &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_k_prev) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(uint8_t), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_has_prev_key) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(float), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_proper_time) != 0) return -1;

    out_lay->off_ring_keys  = cur;
    out_lay->off_ring_vals  = cur;
    out_lay->off_ring_valid = cur;
    out_lay->off_ring_head  = cur;
    if (has_ring) {
        if (scar_checked_mul3_sz((size_t)B, (size_t)rl, dk_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_ring_keys) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)rl, db_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_ring_vals) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)rl, sizeof(uint8_t), &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_ring_valid) != 0) return -1;
        if (scar_checked_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_ring_head) != 0) return -1;
    }

    out_lay->off_biorth_keys          = cur;
    out_lay->off_biorth_dual_keys     = cur;
    out_lay->off_biorth_vals          = cur;
    out_lay->off_biorth_world_anchors = cur;
    out_lay->off_biorth_salience      = cur;
    out_lay->off_biorth_valid         = cur;
    if (has_biorth) {
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, dk_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_keys) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, dk_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_dual_keys) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, db_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_vals) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, dw_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_world_anchors) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, sizeof(float), &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_salience) != 0) return -1;
        if (scar_checked_mul3_sz((size_t)B, (size_t)bs, sizeof(uint8_t), &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_biorth_valid) != 0) return -1;
    }

    out_lay->off_h_origin = cur;
    out_lay->off_h_prev   = cur;
    if (has_tri_hist) {
        if (scar_checked_mul_sz((size_t)B, dw_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_h_origin) != 0) return -1;
        if (scar_checked_mul_sz((size_t)B, dw_b, &nb) != 0 ||
            scar_checked_add_align64(&cur, nb, &out_lay->off_h_prev) != 0) return -1;
    }

    if (scar_checked_mul_sz((size_t)B, (size_t)SCAR_RECENT_BYTES_CAP * sizeof(uint8_t), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_recent_bytes) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_recent_len) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_rrr_drain_count) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(float), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_f2_prev_s_raw) != 0) return -1;
    if (scar_checked_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_checked_add_align64(&cur, nb, &out_lay->off_f2_patch_len) != 0) return -1;

    out_lay->total_bytes = cur;
    return 0;
}

void scar_bus_state_bind_arena(
    ScarBusStateO1* out_st,
    void* arena_base,
    int on_device,
    const ScarBusArenaLayout* lay
) {
    if (out_st == NULL || lay == NULL) return;
    memset(out_st, 0, sizeof(*out_st));
    out_st->batch_size            = lay->batch_size;
    out_st->d_bus                 = lay->d_bus;
    out_st->d_key                 = lay->d_key;
    out_st->d_world               = lay->d_world;
    out_st->num_subspaces         = lay->num_subspaces;
    out_st->ring_len              = lay->ring_len;
    out_st->biorth_slots          = lay->biorth_slots;
    out_st->biorth_buckets        = lay->biorth_buckets;
    out_st->total_allocated_bytes = lay->total_bytes;
    out_st->arena_ptr             = arena_base;
    out_st->on_device             = on_device;
    out_st->enable_scache_mh      = lay->enable_scache_mh;
    out_st->num_mem_stages        = lay->num_mem_stages;

    if (arena_base == NULL) return;
    uint8_t* raw = (uint8_t*)arena_base;

    out_st->w_fast          = (float*)(void*)(raw + lay->off_w_fast);
    if (lay->num_mem_stages > 1u) {
        out_st->w_fast_inner = (float*)(void*)(raw + lay->off_w_fast_inner);
    }
    out_st->k_prev          = (float*)(void*)(raw + lay->off_k_prev);
    out_st->has_prev_key    = (uint8_t*)(void*)(raw + lay->off_has_prev_key);
    out_st->proper_time     = (float*)(void*)(raw + lay->off_proper_time);

    if (lay->has_ring) {
        out_st->ring_keys  = (float*)(void*)(raw + lay->off_ring_keys);
        out_st->ring_vals  = (float*)(void*)(raw + lay->off_ring_vals);
        out_st->ring_valid = (uint8_t*)(void*)(raw + lay->off_ring_valid);
        out_st->ring_head  = (uint32_t*)(void*)(raw + lay->off_ring_head);
    }
    if (lay->has_biorth) {
        out_st->biorth_keys          = (float*)(void*)(raw + lay->off_biorth_keys);
        out_st->biorth_dual_keys     = (float*)(void*)(raw + lay->off_biorth_dual_keys);
        out_st->biorth_vals          = (float*)(void*)(raw + lay->off_biorth_vals);
        out_st->biorth_world_anchors = (float*)(void*)(raw + lay->off_biorth_world_anchors);
        out_st->biorth_salience      = (float*)(void*)(raw + lay->off_biorth_salience);
        out_st->biorth_valid         = (uint8_t*)(void*)(raw + lay->off_biorth_valid);
    }
    if (lay->has_tri_hist) {
        out_st->h_origin = (float*)(void*)(raw + lay->off_h_origin);
        out_st->h_prev   = (float*)(void*)(raw + lay->off_h_prev);
    }

    out_st->recent_bytes    = (uint8_t*)(void*)(raw + lay->off_recent_bytes);
    out_st->recent_len      = (uint32_t*)(void*)(raw + lay->off_recent_len);
    out_st->rrr_drain_count = (uint32_t*)(void*)(raw + lay->off_rrr_drain_count);
    out_st->f2_prev_s_raw   = (float*)(void*)(raw + lay->off_f2_prev_s_raw);
    out_st->f2_patch_len    = (uint32_t*)(void*)(raw + lay->off_f2_patch_len);
}

/* ============================================================================
 * 4. Mixture of Scars (MoS) Factor Assembly & VirtualGhostJumpDelta Verifier
 * ============================================================================ */

int scar_mos_append_factors_f32(
    const float* poles_f32,
    const float* kg_f32,
    const uint8_t* u_2bit,
    const uint8_t* a_2bit,
    const uint8_t* b_2bit,
    uint32_t num_experts,
    uint32_t mos_rank,
    uint32_t top_k,
    const float* h_cond_pole,
    uint32_t d_pole,
    const float* cond_ab,
    uint32_t d_ab,
    uint32_t d_target,
    int dual_cone,
    float* u_append,
    float* v_append,
    int* out_best_e_opt,
    float* out_best_g_opt
) {
    int best_e[SCAR_MOS_MAX_TOPK];
    float best_g[SCAR_MOS_MAX_TOPK];
    for (uint32_t i = 0u; i < SCAR_MOS_MAX_TOPK; ++i) {
        best_e[i] = -1;
        best_g[i] = 0.0f;
    }
    if (out_best_e_opt != NULL) {
        memcpy(out_best_e_opt, best_e, sizeof(best_e));
    }
    if (out_best_g_opt != NULL) {
        memcpy(out_best_g_opt, best_g, sizeof(best_g));
    }
    if (poles_f32 == NULL || kg_f32 == NULL || u_2bit == NULL || a_2bit == NULL || b_2bit == NULL ||
        h_cond_pole == NULL || cond_ab == NULL || u_append == NULL || v_append == NULL ||
        num_experts == 0u || mos_rank == 0u || top_k == 0u ||
        d_pole == 0u || d_ab == 0u || d_target == 0u) {
        return 0;
    }

    uint32_t E = num_experts;
    uint32_t rm = mos_rank;
    uint32_t k_cap = (top_k <= SCAR_MOS_MAX_TOPK) ? top_k : SCAR_MOS_MAX_TOPK;
    if (k_cap > E) k_cap = E;

    const float* kappas = kg_f32;
    const float* gammas = kg_f32 + E;

    const int use_dc = (dual_cone != 0 && (d_pole & 63u) == 0u) ? 1 : 0;
    float h_mix_stack[2048];
    float* h_mix = NULL;
    if (use_dc) {
        h_mix = (d_pole <= 2048u) ? h_mix_stack : (float*)malloc((size_t)d_pole * sizeof(float));
        if (h_mix != NULL) {
            memcpy(h_mix, h_cond_pole, (size_t)d_pole * sizeof(float));
            for (uint32_t b = 0u; b < d_pole; b += 64u) {
                scar_core_mos_rmix_block64_f32(h_mix + b);
            }
        }
    }

    for (uint32_t e = 0u; e < E; ++e) {
        const float* pe = poles_f32 + (size_t)e * d_pole;
        float cos_sim = scar_simd_dot_f32(h_cond_pole, pe, (int)d_pole);
        float gate = (h_mix != NULL)
            ? scar_core_mos_dual_cone_gate(cos_sim, scar_simd_dot_f32(h_mix, pe, (int)d_pole), kappas[e], gammas[e])
            : scar_core_mos_effective_gate(cos_sim, kappas[e], gammas[e]);
        if (!(gate > 0.0f)) {
            continue; /* Exact 0.0 out-of-cone leakage! */
        }
        for (uint32_t slot = 0u; slot < k_cap; ++slot) {
            if (gate > best_g[slot]) {
                for (uint32_t sh = k_cap - 1u; sh > slot; --sh) {
                    best_g[sh] = best_g[sh - 1u];
                    best_e[sh] = best_e[sh - 1u];
                }
                best_g[slot] = gate;
                best_e[slot] = (int)e;
                break;
            }
        }
    }
    if (h_mix != NULL && h_mix != h_mix_stack) {
        free(h_mix);
    }

    if (out_best_e_opt != NULL) {
        memcpy(out_best_e_opt, best_e, sizeof(best_e));
    }
    if (out_best_g_opt != NULL) {
        memcpy(out_best_g_opt, best_g, sizeof(best_g));
    }

    int r_added = 0;
    float inv_sqrt_ab = 1.0f / sqrtf((float)d_ab);
    uint32_t u_row_bytes = scar_ternary_row_bytes(d_target);
    uint32_t a_row_bytes = scar_ternary_row_bytes(d_ab);
    float a_stack[1024];
    float* a_tmp = (d_ab <= 1024u) ? a_stack : (float*)malloc((size_t)d_ab * sizeof(float));

    for (uint32_t slot = 0u; slot < k_cap; ++slot) {
        int e = best_e[slot];
        float gate = best_g[slot];
        if (e < 0 || gate <= 0.0f) break;
        float rt_g = sqrtf(gate);

        for (uint32_t j = 0u; j < rm; ++j) {
            size_t row_idx = (size_t)e * rm + j;
            const uint8_t* a_pk = a_2bit + row_idx * a_row_bytes;
            const uint8_t* u_pk = u_2bit + row_idx * u_row_bytes;
            const uint8_t* b_pk = b_2bit + row_idx * u_row_bytes;

            double s_j_acc = 0.0;
            if (a_tmp != NULL) {
                scar_unpack_ternary_row_f32(a_pk, d_ab, a_tmp);
                for (uint32_t c = 0u; c < d_ab; ++c) {
                    s_j_acc += (double)scar_sanitize_f32(cond_ab[c]) * (double)a_tmp[c];
                }
            } else {
                for (uint32_t c = 0u; c < d_ab; ++c) {
                    s_j_acc += (double)scar_sanitize_f32(cond_ab[c]) *
                               (double)scar_unpack_ternary_elem(a_pk, c);
                }
            }
            float s_j = scar_clamp_f64_to_f32(s_j_acc * (double)inv_sqrt_ab);
            float v_scale = scar_clamp_f64_to_f32((double)rt_g * (double)s_j);

            float* u_dst = u_append + (size_t)r_added * d_target;
            float* v_dst = v_append + (size_t)r_added * d_target;
            scar_unpack_ternary_row_f32(u_pk, d_target, u_dst);
            scar_unpack_ternary_row_f32(b_pk, d_target, v_dst);
            scar_unit_row_2e_f32(u_dst, u_dst, (int)d_target, SCAR_UNIT_NORM_EPS_F32);
            scar_unit_row_2e_f32(v_dst, v_dst, (int)d_target, SCAR_UNIT_NORM_EPS_F32);
            for (uint32_t d = 0u; d < d_target; ++d) {
                u_dst[d] *= rt_g;
                v_dst[d] *= v_scale;
            }
            ++r_added;
        }
    }
    if (a_tmp != NULL && a_tmp != a_stack) {
        free(a_tmp);
    }
    return r_added;
}

int scar_ghost_arena_verify_header(
    const void* delta_arena,
    size_t byte_footprint,
    uint32_t req_branches,
    uint32_t req_horizon,
    uint32_t min_d_cap,
    ScarGhostArenaHeader* out_hdr
) {
    if (delta_arena == NULL ||
        ((uintptr_t)delta_arena & 7u) != 0u ||
        byte_footprint < sizeof(ScarGhostArenaHeader)) {
        return -1;
    }
    ScarGhostArenaHeader hdr;
    memcpy(&hdr, delta_arena, sizeof(hdr));
    if (hdr.magic != SCAR_GHOST_ARENA_MAGIC ||
        hdr.max_branches == 0u || hdr.max_branches > SCAR_GHOST_MAX_BRANCHES || hdr.max_branches < req_branches ||
        hdr.horizon_steps == 0u || hdr.horizon_steps > SCAR_GHOST_MAX_HORIZON || hdr.horizon_steps < req_horizon ||
        hdr.d_cap == 0u || (hdr.d_cap & 63u) != 0u || hdr.d_cap > SCAR_MAX_DIM_ALIGN64 || hdr.d_cap < min_d_cap) {
        return -1;
    }

    const uint64_t fp_bytes    = (uint64_t)byte_footprint;
    const uint64_t hdr_sz      = (uint64_t)sizeof(ScarGhostArenaHeader);
    const uint64_t hb_u64      = (uint64_t)hdr.max_branches;
    const uint64_t hh_u64      = (uint64_t)hdr.horizon_steps;
    const uint64_t dc_u64      = (uint64_t)hdr.d_cap;
    const uint64_t work_floats = 72ULL * dc_u64 + 16384ULL;

    const struct {
        uint64_t off;
        uint64_t nb;
        uint64_t align_mask;
    } slabs[9] = {
        { (uint64_t)hdr.off_cand_bytes,     hb_u64 * (uint64_t)sizeof(uint8_t),                 0ULL },
        { (uint64_t)hdr.off_branch_seq,     hb_u64 * hh_u64 * (uint64_t)sizeof(uint8_t),        0ULL },
        { (uint64_t)hdr.off_pref_hw_raw,    (uint64_t)SCAR_GHOST_PREFIX_HIST_MAX * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_branch_hw_flow, hb_u64 * hh_u64 * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_branch_hw_raw,  hb_u64 * hh_u64 * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_virt_dk,        (hh_u64 + 2ULL) * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_virt_du,        (hh_u64 + 2ULL) * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_virt_gm,        (hh_u64 + 2ULL) * dc_u64 * (uint64_t)sizeof(float), 3ULL },
        { (uint64_t)hdr.off_work_f32,       work_floats * (uint64_t)sizeof(float),              3ULL }
    };

    ScarSpan64 spans[10];
    spans[0].lo = 0ULL;
    spans[0].hi = hdr_sz;
    for (int si = 0; si < 9; ++si) {
        if (slabs[si].off < hdr_sz ||
            (slabs[si].off & slabs[si].align_mask) != 0ULL ||
            slabs[si].nb == 0ULL ||
            !scar_range_in_bounds_u64(slabs[si].off, slabs[si].nb, fp_bytes)) {
            return -1;
        }
        spans[si + 1].lo = slabs[si].off;
        spans[si + 1].hi = slabs[si].off + slabs[si].nb;
    }
    if (!scar_spans64_verify_disjoint(spans, 10u)) {
        return -1;
    }
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return 0;
}

/* ============================================================================
 * 5. Single-Source .sfield.scar v9 Config + Core F32 Extractor (P0-02),
 *    ScarBusStateO1 Validator (P0-14) & Auto-Grow Planner/Tracker (P0-10)
 * ============================================================================ */

ScarTensorDescV9* scar_sfield_v9_find_mut_desc(
    ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid
) {
    if (descs == NULL) return NULL;
    for (uint32_t i = 0u; i < n_descs; ++i) {
        if (descs[i].layer_id == lid) return &descs[i];
    }
    return NULL;
}

int scar_sfield_v9_extract_config_and_core_f32(
    const uint8_t* base,
    size_t file_len,
    const ScarFieldHeaderV9* hdr,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    const ScarEngineConfig* cfg_override,
    uint32_t min_vocab_size,
    uint32_t max_dim_cap,
    uint32_t max_d_key_cap,
    ScarEngineConfig* out_cfg,
    ScarSFieldV9CorePtrs* out_ptrs_opt
) {
    if (base == NULL || hdr == NULL || descs == NULL || out_cfg == NULL) {
        return -8;
    }
    if (out_ptrs_opt != NULL) {
        memset(out_ptrs_opt, 0, sizeof(*out_ptrs_opt));
    }

    const uint32_t min_v  = (min_vocab_size > 0u) ? min_vocab_size : 1u;
    const uint32_t cap_d  = (max_dim_cap > 0u) ? max_dim_cap : SCAR_MAX_DIM_ALIGN64;
    const uint32_t cap_dk = (max_d_key_cap > 0u) ? max_d_key_cap : cap_d;

    const uint32_t V  = hdr->vocab_size;
    const uint32_t df = hdr->d_form;
    const uint32_t dw = hdr->d_world;
    const uint32_t db = hdr->d_bus;
    const uint32_t dk = hdr->d_key;
    const uint32_t M  = hdr->num_cycles;
    const uint32_t G  = hdr->num_subspaces;

    if (V < min_v || V > 65535u ||
        M == 0u || M > SCAR_MAX_MACRO_CYCLES || G == 0u ||
        df == 0u || dw == 0u || db == 0u || dk == 0u ||
        (df & 63u) != 0u || (dw & 63u) != 0u || (db & 63u) != 0u || (dk & 63u) != 0u ||
        df > cap_d || dw > cap_d || db > cap_d || dk > cap_dk ||
        (db % G) != 0u) {
        return -8;
    }

    if ((hdr->flags & ~SCAR_SFIELD_FLAG_KNOWN_MASK) != 0u) {
        return -8;
    }

    const uint32_t hdr_lean = ((hdr->flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) ? 1u : 0u;
    const uint32_t hdr_pt   = ((hdr->flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) != 0u) ? 1u : 0u;
    const uint32_t hdr_dc   = ((hdr->flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? 1u : 0u;

    ScarEngineConfig cfg;
    if (cfg_override != NULL) {
        cfg = *cfg_override;
        if (hdr_lean != 0u && cfg.lean_mode == 0u) cfg.lean_mode = 1u;
        if (hdr_pt   != 0u && cfg.enable_proper_time_phase == 0u) cfg.enable_proper_time_phase = 1u;
        if (hdr_dc   != 0u && cfg.enable_mos_dual_cone == 0u) cfg.enable_mos_dual_cone = 1u;
    } else {
        if (hdr_lean != 0u) {
            scar_lean_default_config(&cfg, dw);
            cfg.ring_len           = 0u;
            cfg.biorth_slots       = 0u;
            cfg.f2_max_patch_bytes = 1u;
            cfg.f2_coalesce_theta  = 0.0f;
            cfg.s1_g0_theta        = 0.0f;
        } else {
            scar_default_config(&cfg, dw);
        }
        cfg.lean_mode                = hdr_lean;
        cfg.enable_proper_time_phase = hdr_pt;
        cfg.enable_mos_dual_cone     = hdr_dc;
    }

    uint32_t rec_3d = 0u;
    if (scar_sfield_v9_reconcile_3d_presence(descs, n_descs, hdr->flags, &rec_3d) != 0) {
        return -9;
    }
    uint32_t rec_mh = 0u, rec_lmem = 1u;
    if (scar_sfield_v9_reconcile_mh_presence(descs, n_descs, M, hdr->flags, db, dk, G, &rec_mh, &rec_lmem) != 0) {
        return -9;
    }
    if (rec_mh != 0u && cfg.lean_mode != 0u) {
        return -9;
    }

    cfg.enable_point_3d  = rec_3d;
    cfg.enable_scache_mh = rec_mh;
    cfg.num_mem_stages   = rec_lmem;
    cfg.vocab_size      = V;
    cfg.d_form          = df;
    cfg.d_world         = dw;
    cfg.d_bus           = db;
    cfg.d_key           = dk;
    cfg.num_cycles      = M;
    cfg.num_subspaces   = G;
    cfg.scar_rank       = hdr->scar_rank;
    cfg.num_mos_experts = hdr->num_mos_experts;

    const int req_aux = (hdr_lean == 0u) ? 1 : 0;
    const int req_3d  = (cfg.enable_point_3d != 0u) ? 1 : 0;

    ScarSFieldV9CorePtrs ptrs;
    memset(&ptrs, 0, sizeof(ptrs));
    const ScarTensorDescV9 *d_hs = NULL, *d_vp = NULL, *d_gu = NULL, *d_ob = NULL;
    if (scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_BYTE_FORM_POLES,   SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * 4ULL,        1,       NULL, &ptrs.byte_form_poles) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_BYTE_WORLD_POLES,  SCAR_TKIND_POLE_F32, V,   dw,      (uint64_t)V * dw * 4ULL,        1,       NULL, &ptrs.byte_world_poles) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_REFLEX_POLES,      SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * 4ULL,        1,       NULL, &ptrs.reflex_poles) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_OUT_FORM_ANCHORS,  SCAR_TKIND_POLE_F32, V,   df,      (uint64_t)V * df * 4ULL,        1,       NULL, &ptrs.out_form_anchors) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_OUT_WORLD_ANCHORS, SCAR_TKIND_POLE_F32, V,   dw,      (uint64_t)V * dw * 4ULL,        1,       NULL, &ptrs.out_world_anchors) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_OUT_BUS_ANCHORS,   SCAR_TKIND_POLE_F32, V,   db,      (uint64_t)V * db * 4ULL,        1,       &d_ob, &ptrs.out_bus_anchors) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_VALUE_POLE,        SCAR_TKIND_POLE_F32, 1u,  dw,      (uint64_t)dw * 4ULL,            req_aux, &d_vp, &ptrs.value_pole) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_GOLDEN_U_LANG,     SCAR_TKIND_BUF_F32,  SCAR_GOLDEN_SLICE_ROWS,  dw,      (uint64_t)SCAR_GOLDEN_SLICE_ROWS * dw * 4ULL,        1,       &d_gu, &ptrs.golden_u_lang) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_BEHRENS_SCHARF,    SCAR_TKIND_BUF_F32,  SCAR_BEHRENS_TOTAL_ROWS, dk,      (uint64_t)SCAR_BEHRENS_TOTAL_ROWS * dk * 4ULL,       req_aux, NULL, &ptrs.behrens_scharf) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_HEAD_SCALARS,      SCAR_TKIND_BUF_F32,  SCAR_HS_COUNT,           1u,      (uint64_t)SCAR_HS_COUNT * 4ULL,                      1,       &d_hs, &ptrs.head_scalars) != 0 ||
        scar_sfield_v9_validate_f32_desc(base, file_len, descs, n_descs, SCAR_LID_POINT3D_POLES,     SCAR_TKIND_POLE_F32, SCAR_P3D_NUM_ANCHORS,    dw + 3u, (uint64_t)SCAR_P3D_NUM_ANCHORS * (dw + 3u) * 4ULL,   req_3d,  NULL, &ptrs.point3d_poles) != 0) {
        return -9;
    }

    /* Single-source base_rank & MoS presence/rank extraction (ADV-R22-01 DRY-First) */
    const ScarTensorDescV9* d_ff0 = scar_sfield_v9_find_desc(descs, n_descs, (uint16_t)SCAR_LID_FLOW_F_E8(0));
    if (d_ff0 == NULL || d_ff0->kind != SCAR_TKIND_E8_CODES ||
        d_ff0->rows == 0u || (d_ff0->rows % (2u * df)) != 0u) {
        return -9;
    }
    cfg.base_rank = d_ff0->rows / (2u * df);

    if (scar_sfield_v9_reconcile_mos_presence(
            descs, n_descs, M, hdr->flags, &cfg.num_mos_experts, &cfg.mos_rank) != 0) {
        return -9;
    }
    if (cfg.num_mos_experts > 0u) {
        const ScarTensorDescV9* d_mu0 = scar_sfield_v9_find_desc(descs, n_descs, (uint16_t)SCAR_LID_FLOW_F_MOS_U(0));
        if (d_mu0 == NULL || d_mu0->kind != SCAR_TKIND_MOS_2BIT ||
            d_mu0->rows < cfg.num_mos_experts || (d_mu0->rows % cfg.num_mos_experts) != 0u) {
            return -9;
        }
        const uint32_t rm0 = d_mu0->rows / cfg.num_mos_experts;
        if (rm0 == 0u || rm0 > 65535u || (uint64_t)cfg.num_mos_experts * (uint64_t)rm0 > (uint64_t)INT32_MAX) {
            return -9;
        }
        cfg.mos_rank = rm0;
    } else {
        cfg.mos_rank  = 0u;
        cfg.mos_top_k = 0u;
    }

    {
        uint32_t file_ring   = 0u;
        uint32_t file_bslots = 0u;
        uint32_t file_bb     = 1u;
        if (scar_unpack_sfield_scache_caps(
                hdr->flags,
                d_hs != NULL, d_hs != NULL ? d_hs->rank : 0u,
                d_ob != NULL, d_ob != NULL ? d_ob->rank : 0u,
                &file_ring, &file_bslots, &file_bb) != 0) {
            return -9;
        }
        if (cfg_override == NULL) {
            if (d_hs != NULL) {
                if (scar_isfinite_f32(d_hs->tau_base) &&
                    d_hs->tau_base >= -SCAR_EXEC_VACUUM_KAPPA_ABS_F32 && d_hs->tau_base <= SCAR_EXEC_VACUUM_KAPPA_ABS_F32) {
                    cfg.vacuum_kappa = d_hs->tau_base;
                }
                if (scar_isfinite_f32(d_hs->gamma_scar) &&
                    d_hs->gamma_scar >= 0.0f && d_hs->gamma_scar <= SCAR_EXEC_F2_THETA_MAX_F32) {
                    cfg.f2_coalesce_theta = d_hs->gamma_scar;
                    if (d_hs->gamma_scar > 0.0f && cfg.f2_max_patch_bytes <= 1u) {
                        cfg.f2_max_patch_bytes = 8u;
                    } else if (d_hs->gamma_scar == 0.0f) {
                        cfg.f2_max_patch_bytes = 1u;
                    }
                }
                cfg.ring_len     = file_ring;
                cfg.biorth_slots = file_bslots;
            }
            if (d_ob != NULL) {
                cfg.biorth_buckets = file_bb;
            }
            if (d_vp != NULL &&
                scar_isfinite_f32(d_vp->tau_base) && d_vp->tau_base >= 0.0f && d_vp->tau_base <= SCAR_EXEC_GATE_THETA_MAX_F32 &&
                scar_isfinite_f32(d_vp->gamma_scar) && d_vp->gamma_scar > 0.0f && d_vp->gamma_scar <= SCAR_EXEC_GATE_THETA_MAX_F32) {
                cfg.s1_g0_theta       = d_vp->tau_base;
                cfg.s2_surprise_theta = d_vp->gamma_scar;
            }
            if (d_gu != NULL) {
                scar_unpack_golden_exec_caps(
                    d_gu->rank, d_gu->tau_base, d_gu->gamma_scar,
                    &cfg.f2_max_patch_bytes, &cfg.wy_chunk_size,
                    &cfg.s1_g0_theta, &cfg.s2_surprise_theta
                );
            }
            if (cfg.num_mos_experts > 0u) {
                const ScarTensorDescV9* d_fkg0 = scar_sfield_v9_find_desc(descs, n_descs, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
                if (d_fkg0 == NULL || d_fkg0->kind != SCAR_TKIND_BUF_F32 ||
                    !scar_isfinite_f32(d_fkg0->gamma_scar) ||
                    d_fkg0->gamma_scar < 0.0f || d_fkg0->gamma_scar > SCAR_MOS_GAMMA_READ_MAX) {
                    return -9;
                }
                cfg.mos_top_k = scar_sfield_v9_parse_mos_top_k(d_fkg0->gamma_scar, cfg.mos_top_k);
            }
        }
    }

    {
        uint32_t eff_bb = 1u;
        if (scar_validate_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets, &eff_bb) != 0) {
            return -8;
        }
        cfg.biorth_buckets = eff_bb;
    }

    if (scar_validate_and_clamp_exec_thresholds(
            &cfg.f2_coalesce_theta, &cfg.s1_g0_theta, &cfg.s2_surprise_theta, &cfg.vacuum_kappa) != 0) {
        return -8;
    }
    if (!scar_isfinite_f32(cfg.rrr_rho_thresh)) {
        return -8;
    }
    if (cfg.rrr_rho_thresh < 0.0f) cfg.rrr_rho_thresh = 0.0f;
    if (cfg.mos_top_k > SCAR_MOS_MAX_TOPK) cfg.mos_top_k = SCAR_MOS_MAX_TOPK;
    if (cfg.num_mos_experts > 0u) {
        if (cfg.mos_top_k == 0u) {
            return -9;
        }
        if (cfg.mos_top_k > cfg.num_mos_experts) {
            cfg.mos_top_k = cfg.num_mos_experts;
        }
    } else {
        cfg.mos_rank  = 0u;
        cfg.mos_top_k = 0u;
    }

    *out_cfg = cfg;
    if (out_ptrs_opt != NULL) {
        *out_ptrs_opt = ptrs;
    }
    return 0;
}

static int scar_bus_ptr_in_arena(
    const void* arena_raw,
    size_t prefix_bytes,
    size_t tot,
    const void* ptr,
    size_t req_b,
    size_t align_b
) {
    if (ptr == NULL || req_b > tot || prefix_bytes > tot) return 0;
    uintptr_t base_raw = (uintptr_t)arena_raw;
    uintptr_t base_lo  = base_raw + (uintptr_t)prefix_bytes;
    uintptr_t u        = (uintptr_t)ptr;
    if (base_lo < base_raw) return 0;
    if ((u & (align_b - 1u)) != 0u || u < base_lo) return 0;
    return ((size_t)(u - base_raw) <= tot - req_b) ? 1 : 0;
}

int scar_bus_state_validate(
    const ScarEngineConfig* cfg,
    const ScarBusStateO1* state,
    uint32_t req_B,
    int expected_on_device,
    size_t prefix_bytes,
    int has_tri_compass_op,
    ScarBusArenaLayout* out_lay_opt
) {
    if (cfg == NULL || state == NULL || state->arena_ptr == NULL) {
        return -1;
    }
    if (req_B > 0u && state->batch_size != req_B) return -2;

    const uint32_t B  = state->batch_size;
    const uint32_t db = state->d_bus;
    const uint32_t dk = state->d_key;
    const uint32_t dw = state->d_world;
    const uint32_t rl = state->ring_len;
    const uint32_t bs = state->biorth_slots;

    ScarBusArenaLayout lay;
    if (B == 0u || state->on_device != expected_on_device ||
        scar_bus_state_compute_layout(cfg, B, prefix_bytes, has_tri_compass_op, &lay) != 0 ||
        db != lay.d_bus || dk != lay.d_key ||
        dw != lay.d_world || state->num_subspaces != lay.num_subspaces ||
        rl != lay.ring_len || bs != lay.biorth_slots ||
        state->biorth_buckets != lay.biorth_buckets ||
        state->enable_scache_mh != lay.enable_scache_mh ||
        state->num_mem_stages != lay.num_mem_stages) {
        return -2;
    }
    if ((lay.num_mem_stages > 1u && state->w_fast_inner == NULL) ||
        (lay.num_mem_stages <= 1u && state->w_fast_inner != NULL)) {
        return -2;
    }
    if (!state->w_fast || !state->k_prev || !state->has_prev_key || !state->proper_time ||
        !state->recent_bytes || !state->recent_len || !state->rrr_drain_count ||
        !state->f2_prev_s_raw || !state->f2_patch_len) {
        return -2;
    }
    if (lay.has_tri_hist && (!state->h_origin || !state->h_prev)) {
        return -2;
    }
    if (rl > 0u && (!state->ring_keys || !state->ring_vals || !state->ring_valid || !state->ring_head)) {
        return -2;
    }
    if (bs > 0u &&
        (!state->biorth_keys || !state->biorth_dual_keys || !state->biorth_vals ||
         !state->biorth_world_anchors || !state->biorth_salience || !state->biorth_valid)) {
        return -2;
    }

    const void* ap   = state->arena_ptr;
    const size_t tot = state->total_allocated_bytes;
    const size_t eff_prefix = (prefix_bytes > 0u) ? SCAR_ALIGN64(prefix_bytes) : 0u;
    if (((uintptr_t)ap & 7u) != 0u ||
        tot > (size_t)(UINTPTR_MAX - (uintptr_t)ap) ||
        tot < lay.total_bytes || tot < eff_prefix) {
        return -3;
    }

    ScarSpan64 spans[24];
    size_t n_spans = 0u;
    if (eff_prefix > 0u) {
        spans[n_spans].lo = 0ULL;
        spans[n_spans].hi = (uint64_t)eff_prefix;
        ++n_spans;
    }
    #define SCAR_BUS_PUSH_SPAN(ptr_expr, req_len_expr) do { \
        uint64_t _lo = (uint64_t)((uintptr_t)(ptr_expr) - (uintptr_t)ap); \
        spans[n_spans].lo = _lo; \
        spans[n_spans].hi = _lo + (uint64_t)(req_len_expr); \
        ++n_spans; \
    } while (0)

    size_t db_b = 0u, dk_b = 0u, dw_b = 0u, wfk_b = 0u, brl = 0u, bbs = 0u;
    size_t req_wf = 0u, req_kp = 0u, req_ho = 0u, req_pt = 0u, req_rb = 0u, req_u32 = 0u;
    if (scar_checked_mul_sz((size_t)db, sizeof(float), &db_b) != 0 ||
        scar_checked_mul_sz((size_t)dk, sizeof(float), &dk_b) != 0 ||
        scar_checked_mul_sz((size_t)dw, sizeof(float), &dw_b) != 0 ||
        scar_checked_mul_sz((size_t)lay.w_fast_key_dim, sizeof(float), &wfk_b) != 0 ||
        scar_checked_mul_sz((size_t)B, dk_b, &req_kp) != 0 ||
        scar_checked_mul3_sz((size_t)B, (size_t)db, wfk_b, &req_wf) != 0 ||
        scar_checked_mul_sz((size_t)B, dw_b, &req_ho) != 0 ||
        scar_checked_mul_sz((size_t)B, sizeof(float), &req_pt) != 0 ||
        scar_checked_mul_sz((size_t)B, (size_t)SCAR_RECENT_BYTES_CAP * sizeof(uint8_t), &req_rb) != 0 ||
        scar_checked_mul_sz((size_t)B, sizeof(uint32_t), &req_u32) != 0 ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->w_fast,          req_wf,    4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->k_prev,          req_kp,    4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->has_prev_key,    (size_t)B, 1u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->proper_time,     req_pt,    4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->recent_bytes,    req_rb,    1u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->recent_len,      req_u32,   4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->rrr_drain_count, req_u32,   4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->f2_prev_s_raw,   req_pt,    4u) ||
        !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->f2_patch_len,    req_u32,   4u)) {
        return -3;
    }
    SCAR_BUS_PUSH_SPAN(state->w_fast,          req_wf);
    if (lay.num_mem_stages > 1u) {
        size_t req_wfi = 0u;
        if (scar_checked_mul_sz((size_t)(lay.num_mem_stages - 1u), req_wf, &req_wfi) != 0 ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->w_fast_inner, req_wfi, 4u)) {
            return -3;
        }
        SCAR_BUS_PUSH_SPAN(state->w_fast_inner, req_wfi);
    }
    SCAR_BUS_PUSH_SPAN(state->k_prev,          req_kp);
    SCAR_BUS_PUSH_SPAN(state->has_prev_key,    (size_t)B);
    SCAR_BUS_PUSH_SPAN(state->proper_time,     req_pt);
    SCAR_BUS_PUSH_SPAN(state->recent_bytes,    req_rb);
    SCAR_BUS_PUSH_SPAN(state->recent_len,      req_u32);
    SCAR_BUS_PUSH_SPAN(state->rrr_drain_count, req_u32);
    SCAR_BUS_PUSH_SPAN(state->f2_prev_s_raw,   req_pt);
    SCAR_BUS_PUSH_SPAN(state->f2_patch_len,    req_u32);

    if (rl > 0u) {
        size_t req_rk = 0u, req_rv = 0u, req_rvl = 0u;
        if (scar_checked_mul_sz((size_t)B, (size_t)rl, &brl) != 0 ||
            scar_checked_mul_sz(brl, dk_b, &req_rk) != 0 ||
            scar_checked_mul_sz(brl, db_b, &req_rv) != 0 ||
            scar_checked_mul_sz(brl, sizeof(uint8_t), &req_rvl) != 0 ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->ring_keys,  req_rk,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->ring_vals,  req_rv,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->ring_valid, req_rvl, 1u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->ring_head,  req_u32, 4u)) {
            return -3;
        }
        SCAR_BUS_PUSH_SPAN(state->ring_keys,  req_rk);
        SCAR_BUS_PUSH_SPAN(state->ring_vals,  req_rv);
        SCAR_BUS_PUSH_SPAN(state->ring_valid, req_rvl);
        SCAR_BUS_PUSH_SPAN(state->ring_head,  req_u32);
    }
    if (bs > 0u) {
        size_t req_bk = 0u, req_bv = 0u, req_bw = 0u, req_bs = 0u, req_bvl = 0u;
        if (scar_checked_mul_sz((size_t)B, (size_t)bs, &bbs) != 0 ||
            scar_checked_mul_sz(bbs, dk_b, &req_bk) != 0 ||
            scar_checked_mul_sz(bbs, db_b, &req_bv) != 0 ||
            scar_checked_mul_sz(bbs, dw_b, &req_bw) != 0 ||
            scar_checked_mul_sz(bbs, sizeof(float), &req_bs) != 0 ||
            scar_checked_mul_sz(bbs, sizeof(uint8_t), &req_bvl) != 0 ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_keys,          req_bk,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_dual_keys,     req_bk,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_vals,          req_bv,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_world_anchors, req_bw,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_salience,      req_bs,  4u) ||
            !scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->biorth_valid,         req_bvl, 1u)) {
            return -3;
        }
        SCAR_BUS_PUSH_SPAN(state->biorth_keys,          req_bk);
        SCAR_BUS_PUSH_SPAN(state->biorth_dual_keys,     req_bk);
        SCAR_BUS_PUSH_SPAN(state->biorth_vals,          req_bv);
        SCAR_BUS_PUSH_SPAN(state->biorth_world_anchors, req_bw);
        SCAR_BUS_PUSH_SPAN(state->biorth_salience,      req_bs);
        SCAR_BUS_PUSH_SPAN(state->biorth_valid,         req_bvl);
    }
    if (state->h_origin) {
        if (!scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->h_origin, req_ho, 4u)) return -3;
        SCAR_BUS_PUSH_SPAN(state->h_origin, req_ho);
    }
    if (state->h_prev) {
        if (!scar_bus_ptr_in_arena(ap, eff_prefix, tot, state->h_prev, req_ho, 4u)) return -3;
        SCAR_BUS_PUSH_SPAN(state->h_prev, req_ho);
    }
    #undef SCAR_BUS_PUSH_SPAN
    if (!scar_spans64_verify_disjoint(spans, n_spans)) {
        return -3;
    }

    if (out_lay_opt != NULL) {
        *out_lay_opt = lay;
    }
    return 0;
}

int scar_auto_grow_resolve_plan(
    const ScarAutoGrowConfig* ag,
    ScarAutoGrowPlan* out_plan
) {
    if (ag == NULL || out_plan == NULL) return -1;
    if (ag->d_model_init > SCAR_MAX_DIM_ALIGN64 || ag->target_d_world > SCAR_MAX_DIM_ALIGN64 ||
        ag->base_rank > 65535u || ag->scar_rank > 65535u || ag->mos_rank > 65535u ||
        ag->lean_cycles > SCAR_MAX_MACRO_CYCLES || ag->target_cycles > SCAR_MAX_MACRO_CYCLES ||
        ag->lean_experts > SCAR_MAX_MOS_EXPERTS || ag->target_mos_experts > SCAR_MAX_MOS_EXPERTS ||
        ag->lean_topk > 64u || ag->target_mos_topk > 64u ||
        ag->titan_fast_rank > 65535u ||
        ag->frontier_scouts > 16u ||
        ag->enable_p1_mode > 2u ||
        ag->total_steps > (uint32_t)INT32_MAX ||
        ag->min_lean_steps > (uint32_t)INT32_MAX ||
        ag->max_lean_steps > (uint32_t)INT32_MAX ||
        (ag->titan_vernier_bits != 0u && ag->titan_vernier_bits != 4u && ag->titan_vernier_bits != 8u) ||
        !scar_isfinite_f32(ag->lr_e8_phase1) || ag->lr_e8_phase1 < 0.0f ||
        !scar_isfinite_f32(ag->lr_pole_phase1) || ag->lr_pole_phase1 < 0.0f ||
        !scar_isfinite_f32(ag->lr_e8_phase2) || ag->lr_e8_phase2 < 0.0f ||
        !scar_isfinite_f32(ag->lr_pole_phase2) || ag->lr_pole_phase2 < 0.0f ||
        (ag->cosine_lr != 0u && (!scar_isfinite_f32(ag->lr_min_scale) || ag->lr_min_scale < 0.0f || ag->lr_min_scale > 1.0f)) ||
        !scar_isfinite_f32(ag->voronoi_stall_thresh) ||
        !scar_isfinite_f32(ag->plateau_rel_tol) ||
        !scar_isfinite_f32(ag->min_live_grad_norm)) {
        return -1;
    }

    uint32_t d0 = (ag->d_model_init >= 64u) ? scar_model_align64_dim(ag->d_model_init) : 256u;
    uint32_t d1 = (ag->target_d_world >= d0)
        ? scar_model_align64_dim(ag->target_d_world)
        : ((d0 <= 32736u) ? (2u * d0) : d0);
    if (d0 > SCAR_MAX_DIM_ALIGN64 || d1 > SCAR_MAX_DIM_ALIGN64) return -1;

    uint32_t dk1 = scar_model_default_d_key(d1);
    uint32_t M0  = (ag->lean_cycles > 0u) ? ag->lean_cycles : 1u;
    uint32_t M1  = (ag->target_cycles > M0)
        ? ag->target_cycles
        : ((M0 <= (SCAR_MAX_MACRO_CYCLES - 4u)) ? ((d1 >= 512u && M0 < 4u) ? 4u : ((M0 < 3u) ? 3u : M0)) : M0);
    uint32_t E0  = (ag->lean_experts > 0u) ? ag->lean_experts : 4u;
    uint32_t E1  = (ag->target_mos_experts >= E0 && ag->target_mos_experts > 0u)
        ? ag->target_mos_experts
        : ((E0 <= 16383u) ? (4u * E0) : SCAR_MAX_MOS_EXPERTS);
    uint32_t K0  = (ag->lean_topk > 0u) ? ag->lean_topk : 1u;
    uint32_t K1  = (ag->target_mos_topk > 0u) ? ag->target_mos_topk : 2u;
    uint32_t B   = (ag->batch_size > 0u) ? ag->batch_size : 32u;
    uint32_t T   = (ag->seq_len >= 2u) ? ag->seq_len : 2048u;
    uint32_t total_steps = (ag->total_steps >= 2u) ? ag->total_steps : 20u;
    uint32_t min_p1 = (ag->min_lean_steps > 0u) ? ag->min_lean_steps : ((total_steps / 4u >= 2u) ? (total_steps / 4u) : 1u);
    if (min_p1 >= total_steps) min_p1 = total_steps - 1u;
    uint32_t def_max = (uint32_t)((3ULL * (uint64_t)total_steps) / 4ULL);
    uint32_t max_p1 = (ag->max_lean_steps >= min_p1 && ag->max_lean_steps < total_steps)
        ? ag->max_lean_steps
        : ((def_max >= min_p1 && def_max < total_steps) ? def_max : (total_steps - 1u));
    uint32_t chk = (ag->check_every > 0u) ? ag->check_every : 10u;

    out_plan->d0          = d0;
    out_plan->d1          = d1;
    out_plan->dk1         = dk1;
    out_plan->M0          = M0;
    out_plan->M1          = M1;
    out_plan->E0          = E0;
    out_plan->E1          = E1;
    out_plan->K0          = K0;
    out_plan->K1          = K1;
    out_plan->batch_size  = B;
    out_plan->seq_len     = T;
    out_plan->total_steps = total_steps;
    out_plan->min_p1      = min_p1;
    out_plan->max_p1      = max_p1;
    out_plan->check_every = chk;
    return 0;
}

uint64_t scar_model_count_e8_blocks(
    const ScarEngineConfig* cfg,
    int has_tri_compass,
    int has_point_3d
) {
    if (cfg == NULL) return 1ULL;
    const uint64_t df = cfg->d_form;
    const uint64_t dw = cfg->d_world;
    const uint64_t db = cfg->d_bus;
    const uint64_t dk = cfg->d_key;
    const uint64_t G  = (cfg->num_subspaces > 0u) ? cfg->num_subspaces : 1u;
    const uint64_t M  = cfg->num_cycles;
    const uint64_t rb = (cfg->base_rank > 0u) ? cfg->base_rank : 1u;

    uint64_t blk = 0ULL;
    uint64_t qkv_r = scar_model_qkv_rows((uint32_t)dk, (uint32_t)db, (uint32_t)G);
    uint64_t l_mem = (cfg->enable_scache_mh != 0u && cfg->num_mem_stages > 1u) ? (uint64_t)cfg->num_mem_stages : 1ULL;
    blk += l_mem * ((qkv_r * (df + dw)) >> 3);
    if (has_tri_compass) {
        blk += (db * (3ULL * dw)) >> 3;
    }
    if (has_point_3d) {
        blk += (64ULL * (dw + 64ULL)) >> 3;
    }
    uint64_t ff_c = scar_model_flow_cond_cols((uint32_t)dw, (uint32_t)db);
    uint64_t fw_c = scar_model_flow_cond_cols((uint32_t)df, (uint32_t)db);
    uint64_t per_cyc = ((2ULL * df * rb) * ff_c + (2ULL * dw * rb) * fw_c) >> 3;
    if (cfg->lean_mode == 0u) {
        per_cyc += (dw * (df + db) + df * (dw + db)) >> 3;
    }
    blk += M * per_cyc;
    return (blk > 0ULL) ? blk : 1ULL;
}

uint32_t scar_auto_grow_tracker_update(
    ScarAutoGrowTracker* trk,
    uint32_t steps_executed,
    float loss_tsallis_cap,
    float grad_norm,
    uint32_t e8_transitions,
    uint64_t total_e8_blocks,
    uint32_t min_p1,
    uint32_t max_p1,
    float voronoi_thresh,
    float plateau_tol,
    float min_live_grad,
    int check_plateau_now
) {
    if (trk == NULL) return SCAR_GROW_TRIGGER_NONE;
    double denom = (total_e8_blocks > 0ULL) ? (double)total_e8_blocks : 1.0;
    float j_rate = (float)((double)e8_transitions / denom);
    if (!trk->initialized) {
        trk->ema_loss_cap  = loss_tsallis_cap;
        trk->prev_win_loss = loss_tsallis_cap;
        trk->ema_jump_rate = j_rate;
        trk->ema_grad_norm = grad_norm;
        trk->initialized   = 1;
    } else {
        trk->ema_loss_cap  = 0.70f * trk->ema_loss_cap  + 0.30f * loss_tsallis_cap;
        trk->ema_jump_rate = 0.65f * trk->ema_jump_rate + 0.35f * j_rate;
        trk->ema_grad_norm = 0.70f * trk->ema_grad_norm + 0.30f * grad_norm;
    }
    if (steps_executed < min_p1) {
        return SCAR_GROW_TRIGGER_NONE;
    }
    if (trk->ema_jump_rate < voronoi_thresh && trk->ema_grad_norm > min_live_grad) {
        return SCAR_GROW_TRIGGER_VORONOI_STALL;
    }
    if (check_plateau_now) {
        float rel_drop = (trk->prev_win_loss > 1e-6f)
            ? ((trk->prev_win_loss - trk->ema_loss_cap) / trk->prev_win_loss)
            : 1.0f;
        trk->prev_win_loss = trk->ema_loss_cap;
        if (rel_drop < plateau_tol && trk->ema_loss_cap > 1e-3f && steps_executed > min_p1) {
            return SCAR_GROW_TRIGGER_CAP_PLATEAU;
        }
    }
    if (steps_executed >= max_p1) {
        return SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET;
    }
    return SCAR_GROW_TRIGGER_NONE;
}

/* ============================================================================
 * 6. Titan Grow Labels, Canonical Eval Summary & Frontend / Geometric Primitives
 * ============================================================================ */

const char* scar_grow_trigger_str(uint32_t reason, int verbose) {
    switch (reason) {
        case SCAR_GROW_TRIGGER_VORONOI_STALL:
            return verbose
                ? "VORONOI_STALL (coarse Gosset E8 saturated under live tangent pressure)"
                : "VORONOI_STALL";
        case SCAR_GROW_TRIGGER_CAP_PLATEAU:
            return verbose
                ? "CAP_PLATEAU (Tsallis-1.5 spherical cap EMA plateau)"
                : "CAP_PLATEAU";
        case SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET:
            return verbose
                ? "MAX_LEAN_BUDGET (deterministic Stage-1 ceiling reached)"
                : "MAX_LEAN_BUDGET";
        default:
            return "NONE";
    }
}

void scar_canonical_eval_print_summary(const char* tag, const ScarCanonicalEvalReport* rep) {
    if (rep == NULL) return;
    printf("%sL_FY_stream=%.6f | L_FY_reset=%.6f (gain=%+.6f) | top1=%.2f%% | cap_rec=%.2f%% | F2=%.2fx | G0=%" PRIu64 " S1=%" PRIu64 " S2=%" PRIu64 " | USCAR=%u (hits=%" PRIu64 ") | LCS=%u/%u B | SCache_dB=%zu\n",
           (tag != NULL) ? tag : "",
           rep->loss_fy_stream, rep->loss_fy_reset, rep->context_gain_fy,
           100.0 * rep->top1_acc_stream, 100.0 * rep->cap_support_recall_stream,
           rep->f2_compression_ratio,
           rep->total_g0_pulses, rep->total_s1_pulses, rep->total_s2_pulses,
           rep->uscar_active_cartridges, rep->uscar_query_hits,
           rep->ghost_max_lcs_bytes, rep->ghost_gen_bytes, rep->scache_delta_bytes);
}

void scar_goldenslice_project_f32(
    const float* src,
    const float* u_lang,
    uint32_t d_world,
    int normalize_unit,
    float* dst
) {
    size_t nb1 = 0u;
    if (src == NULL || dst == NULL || d_world == 0u || d_world > (uint32_t)INT32_MAX ||
        scar_checked_mul_sz((size_t)d_world, sizeof(float), &nb1) != 0) {
        return;
    }
    if (u_lang != NULL) {
        size_t nb_u = 0u;
        if (scar_checked_mul_sz((size_t)SCAR_GOLDEN_SLICE_ROWS, nb1, &nb_u) != 0 ||
            scar_byte_ranges_overlap(dst, nb1, u_lang, nb_u)) {
            return;
        }
    }
    if (dst != src) {
        memmove(dst, src, nb1);
    }
    if (u_lang != NULL) {
        double proj[SCAR_GOLDEN_SLICE_ROWS];
        for (uint32_t l = 0u; l < SCAR_GOLDEN_SLICE_ROWS; ++l) {
            const float* ur = u_lang + (size_t)l * (size_t)d_world;
            double acc = 0.0;
            for (uint32_t k = 0u; k < d_world; ++k) {
                acc += (double)scar_sanitize_f32(dst[k]) * (double)scar_sanitize_f32(ur[k]);
            }
            proj[l] = acc;
        }
        for (uint32_t k = 0u; k < d_world; ++k) {
            double v = (double)scar_sanitize_f32(dst[k]);
            for (uint32_t l = 0u; l < SCAR_GOLDEN_SLICE_ROWS; ++l) {
                v -= proj[l] * (double)scar_sanitize_f32(u_lang[(size_t)l * (size_t)d_world + (size_t)k]);
            }
            dst[k] = scar_clamp_f64_to_f32(v);
        }
    } else if (normalize_unit == 0) {
        for (uint32_t k = 0u; k < d_world; ++k) {
            dst[k] = scar_sanitize_f32(dst[k]);
        }
    }
    if (normalize_unit != 0) {
        scar_unit_row_2e_f32(dst, dst, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
    }
}

void scar_proper_time_so2_rotate_block64_f32(
    float* vec,
    uint32_t dim,
    float prop_t
) {
    if (vec == NULL || dim < SCAR_PROPER_TIME_BLOCK_DIM) return;
    const uint32_t half_blk = SCAR_PROPER_TIME_BLOCK_DIM >> 1;
    const float pt = scar_core_clamp_proper_time_f32(prop_t);
    const uint32_t limit = dim - SCAR_PROPER_TIME_BLOCK_DIM;
    for (uint32_t b64 = 0u; ; b64 += SCAR_PROPER_TIME_BLOCK_DIM) {
        for (uint32_t k = 0u; k < half_blk; ++k) {
            float ang = pt * scar_proper_time_inv_freq(k, SCAR_PROPER_TIME_BLOCK_DIM);
            double c = (double)cosf(ang);
            double s = (double)sinf(ang);
            double x0 = (double)scar_sanitize_f32(vec[b64 + k]);
            double x1 = (double)scar_sanitize_f32(vec[b64 + half_blk + k]);
            vec[b64 + k]            = scar_clamp_f64_to_f32(x0 * c - x1 * s);
            vec[b64 + half_blk + k] = scar_clamp_f64_to_f32(x0 * s + x1 * c);
        }
        if (b64 > limit || limit - b64 < SCAR_PROPER_TIME_BLOCK_DIM) break;
    }
}

void scar_tricompass_build_f32(
    const float* hw,
    const float* golden_u_lang,
    const float* h_orig,
    float* h_prev_io,
    uint32_t d_world,
    float* tri_out_3dw
) {
    size_t nb1 = 0u, nb3 = 0u;
    if (hw == NULL || h_orig == NULL || h_prev_io == NULL || tri_out_3dw == NULL ||
        d_world == 0u || d_world > (uint32_t)INT32_MAX ||
        scar_checked_mul_sz((size_t)d_world, sizeof(float), &nb1) != 0 ||
        scar_checked_mul_sz(3u, nb1, &nb3) != 0) {
        return;
    }
    if (scar_byte_ranges_overlap(tri_out_3dw, nb3, hw, nb1) ||
        scar_byte_ranges_overlap(tri_out_3dw, nb3, h_orig, nb1) ||
        scar_byte_ranges_overlap(tri_out_3dw, nb3, h_prev_io, nb1)) {
        return;
    }
    if (golden_u_lang != NULL) {
        size_t nb_u = 0u;
        if (scar_checked_mul_sz((size_t)SCAR_GOLDEN_SLICE_ROWS, nb1, &nb_u) != 0 ||
            scar_byte_ranges_overlap(tri_out_3dw, nb3, golden_u_lang, nb_u)) {
            return;
        }
    }
    /* Compass 1: GoldenSlice P_perp_lang(hw) */
    scar_goldenslice_project_f32(hw, golden_u_lang, d_world, 1, tri_out_3dw);

    /* Compass 2: Delta-Origin (hw - h_orig) with singular cancellation guard */
    float* c2 = tri_out_3dw + d_world;
    for (uint32_t d = 0u; d < d_world; ++d) {
        c2[d] = scar_clamp_f64_to_f32((double)scar_sanitize_f32(hw[d]) - (double)scar_sanitize_f32(h_orig[d]));
    }
    float c2_nrm = scar_unit_row_2e_f32(c2, c2, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
    if (scar_core_tricompass_is_singular_norm_f32(c2_nrm)) {
        memset(c2, 0, (size_t)d_world * sizeof(float));
    }

    /* Compass 3: Causal Velocity (hw - h_prev) with singular cancellation guard */
    float* c3 = tri_out_3dw + 2u * (size_t)d_world;
    for (uint32_t d = 0u; d < d_world; ++d) {
        c3[d] = scar_clamp_f64_to_f32((double)scar_sanitize_f32(hw[d]) - (double)scar_sanitize_f32(h_prev_io[d]));
    }
    float c3_nrm = scar_unit_row_2e_f32(c3, c3, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
    if (scar_core_tricompass_is_singular_norm_f32(c3_nrm)) {
        memset(c3, 0, (size_t)d_world * sizeof(float));
    }
    if (h_prev_io != hw) {
        memmove(h_prev_io, hw, (size_t)d_world * sizeof(float));
    }
    for (uint32_t d = 0u; d < d_world; ++d) {
        h_prev_io[d] = scar_sanitize_f32(h_prev_io[d]);
    }
}

void scar_recent_bytes_push_u8(
    uint8_t* recent,
    uint32_t* io_rlen,
    const uint8_t* seq,
    uint32_t T
) {
    if (recent == NULL || io_rlen == NULL) return;
    uint32_t rlen = *io_rlen;
    if (rlen > SCAR_RECENT_BYTES_CAP) rlen = SCAR_RECENT_BYTES_CAP;
    if (seq == NULL || T == 0u) {
        *io_rlen = rlen;
        return;
    }
    if (T >= SCAR_RECENT_BYTES_CAP) {
        memmove(recent, seq + (size_t)(T - SCAR_RECENT_BYTES_CAP), SCAR_RECENT_BYTES_CAP);
        *io_rlen = SCAR_RECENT_BYTES_CAP;
    } else {
        uint8_t tmp[SCAR_RECENT_BYTES_CAP];
        memcpy(tmp, seq, (size_t)T);
        if (rlen <= SCAR_RECENT_BYTES_CAP - T) {
            memcpy(recent + rlen, tmp, (size_t)T);
            *io_rlen = rlen + T;
        } else {
            uint32_t keep = SCAR_RECENT_BYTES_CAP - T;
            memmove(recent, recent + (rlen - keep), (size_t)keep);
            memcpy(recent + keep, tmp, (size_t)T);
            *io_rlen = SCAR_RECENT_BYTES_CAP;
        }
    }
}

void scar_add_rolled64_f32(float* dst, const float* src, uint32_t D, int shift, float scale) {
    if (dst == NULL || src == NULL || D == 0u || (D & 63u) != 0u) {
        return;
    }
    const uint32_t sh = (uint32_t)shift & 63u;
    const double   sc = (double)scar_sanitize_f32(scale);
    const int reverse = ((uintptr_t)dst > (uintptr_t)src) ? 1 : 0;
    const uint32_t n_blks = D >> 6;
    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        const uint32_t base = (reverse ? (n_blks - 1u - bi) : bi) << 6;
        float blk[64];
        memcpy(blk, src + base, sizeof(blk));
        for (uint32_t d = 0u; d < 64u; ++d) {
            double sv = (double)scar_sanitize_f32(blk[scar_core_rolled64_src_col(d, sh)]);
            double dv = (double)scar_sanitize_f32(dst[base + d]);
            dst[base + d] = scar_clamp_f64_to_f32(dv + sc * sv);
        }
    }
}

void scar_frontend_reconstruct_hist_tail_f32(
    const uint8_t* recent,
    uint32_t rlen,
    const float* byte_form_poles,
    uint32_t vocab_size,
    uint32_t df,
    const float ngram_w[SCAR_WAVE_NUM_TAPS],
    float* out_hf_tail
) {
    size_t df_bytes = 0u;
    if (recent == NULL || byte_form_poles == NULL || ngram_w == NULL || out_hf_tail == NULL ||
        vocab_size == 0u || df == 0u || df > (uint32_t)INT32_MAX ||
        scar_checked_mul_sz((size_t)df, sizeof(float), &df_bytes) != 0) {
        return;
    }
    if (rlen > SCAR_RECENT_BYTES_CAP) rlen = SCAR_RECENT_BYTES_CAP;
    memset(out_hf_tail, 0, df_bytes);
    if (rlen == 0u) return;

    static const int wave_lags[SCAR_WAVE_NUM_TAPS] = SCAR_WAVE_LAGS_INIT;
    for (uint32_t k = 0u; k < SCAR_WAVE_NUM_TAPS; ++k) {
        int pos = -1 - wave_lags[k];
        if ((int)rlen + pos >= 0) {
            uint32_t tok = (uint32_t)recent[(uint32_t)((int)rlen + pos)] % vocab_size;
            scar_add_rolled64_f32(out_hf_tail, byte_form_poles + (size_t)tok * df, df,
                                  (int)(k * SCAR_WAVE_ROLL_STRIDE), ngram_w[k]);
        }
    }
    uint8_t b_m1 = recent[rlen - 1u];
    uint32_t tok_m1 = (uint32_t)b_m1 % vocab_size;
    if (rlen >= 2u && recent[rlen - 2u] == b_m1) {
        scar_add_rolled64_f32(out_hf_tail, byte_form_poles + (size_t)tok_m1 * df, df,
                              (int)SCAR_WAVE_REP1_SHIFT, SCAR_WAVE_REP1_W_F32);
        if (rlen >= 3u && recent[rlen - 3u] == b_m1) {
            scar_add_rolled64_f32(out_hf_tail, byte_form_poles + (size_t)tok_m1 * df, df,
                                  (int)SCAR_WAVE_REP2_SHIFT, SCAR_WAVE_REP2_W_F32);
            if (rlen >= 4u && recent[rlen - 4u] == b_m1) {
                scar_add_rolled64_f32(out_hf_tail, byte_form_poles + (size_t)tok_m1 * df, df,
                                      (int)SCAR_WAVE_REP3_SHIFT, SCAR_WAVE_REP3_W_F32);
            }
        }
    }
    scar_unit_row_2e_f32(out_hf_tail, out_hf_tail, (int)df, SCAR_UNIT_NORM_EPS_F32);
}

void scar_frontend_wave_rep_morpheme_step_f32(
    const uint8_t* recent,
    uint32_t recent_len,
    const uint8_t* seq,
    int t_pos,
    const float* byte_form_poles,
    const float* byte_world_poles,
    uint32_t d_form,
    uint32_t d_world,
    uint32_t vocab_size,
    const float ngram_w[SCAR_WAVE_NUM_TAPS],
    float* acc_f_buf,
    float* acc_w_buf,
    float* m_span_raw_buf,
    float* m_span_unit_opt,
    float* hw_pre_unit_opt,
    float* out_hf,
    float* out_hw
) {
    size_t nf_bytes = 0u, nw_bytes = 0u, fp_bytes = 0u, wp_bytes = 0u;
    if (seq == NULL || byte_form_poles == NULL || byte_world_poles == NULL || ngram_w == NULL ||
        acc_f_buf == NULL || acc_w_buf == NULL || m_span_raw_buf == NULL ||
        out_hf == NULL || out_hw == NULL ||
        d_form == 0u || d_world == 0u || d_form > (uint32_t)INT32_MAX || d_world > (uint32_t)INT32_MAX ||
        vocab_size == 0u || t_pos < 0 ||
        scar_checked_mul_sz((size_t)d_form, sizeof(float), &nf_bytes) != 0 ||
        scar_checked_mul_sz((size_t)d_world, sizeof(float), &nw_bytes) != 0 ||
        scar_checked_mul_sz((size_t)vocab_size, nf_bytes, &fp_bytes) != 0 ||
        scar_checked_mul_sz((size_t)vocab_size, nw_bytes, &wp_bytes) != 0) {
        return;
    }
    const void* w_ptrs[7] = {
        acc_f_buf, acc_w_buf, m_span_raw_buf, out_hf, out_hw,
        m_span_unit_opt, hw_pre_unit_opt
    };
    const size_t w_lens[7] = {
        nf_bytes, nw_bytes, nw_bytes, nf_bytes, nw_bytes,
        nw_bytes, nw_bytes
    };
    const size_t nw7_bytes = (size_t)SCAR_WAVE_NUM_TAPS * sizeof(float);
    const size_t seq_bytes = (size_t)t_pos + 1u;
    const uint32_t rlen = (recent != NULL)
        ? ((recent_len > SCAR_RECENT_BYTES_CAP) ? SCAR_RECENT_BYTES_CAP : recent_len)
        : 0u;
    for (size_t i = 0u; i < 7u; ++i) {
        if (w_ptrs[i] == NULL) continue;
        if (scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], byte_form_poles, fp_bytes) ||
            scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], byte_world_poles, wp_bytes) ||
            scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], ngram_w, nw7_bytes) ||
            scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], seq, seq_bytes) ||
            (rlen > 0u && scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], recent, (size_t)rlen))) {
            return;
        }
        for (size_t j = i + 1u; j < 7u; ++j) {
            if (w_ptrs[j] == NULL) continue;
            if (scar_byte_ranges_overlap(w_ptrs[i], w_lens[i], w_ptrs[j], w_lens[j])) {
                return;
            }
        }
    }
    float* ms_u   = (m_span_unit_opt != NULL) ? m_span_unit_opt : m_span_raw_buf;
    float* hw_pre = (hw_pre_unit_opt != NULL) ? hw_pre_unit_opt : out_hw;
    const uint8_t cur_b = seq[t_pos];
    const uint32_t tok_t = (uint32_t)cur_b % vocab_size;
    static const int wave_lags[SCAR_WAVE_NUM_TAPS] = SCAR_WAVE_LAGS_INIT;

    memset(acc_f_buf, 0, nf_bytes);
    memset(acc_w_buf, 0, nw_bytes);
    for (uint32_t k = 0u; k < SCAR_WAVE_NUM_TAPS; ++k) {
        int cb = scar_causal_byte_at(recent, rlen, seq, t_pos - wave_lags[k]);
        if (cb >= 0) {
            uint32_t lk = (uint32_t)cb % vocab_size;
            scar_add_rolled64_f32(acc_f_buf, byte_form_poles + (size_t)lk * d_form, d_form,
                                  (int)(k * SCAR_WAVE_ROLL_STRIDE), ngram_w[k]);
            scar_add_rolled64_f32(acc_w_buf, byte_world_poles + (size_t)lk * d_world, d_world,
                                  (int)(k * SCAR_WAVE_ROLL_STRIDE), ngram_w[k]);
        }
    }

    /* Run-Length Orthogonal Phase Harmonics (rep1: t-1, rep2: t-2, rep3: t-3) */
    if (scar_causal_byte_at(recent, rlen, seq, t_pos - 1) == (int)cur_b) {
        scar_add_rolled64_f32(acc_f_buf, byte_form_poles + (size_t)tok_t * d_form, d_form,
                              (int)SCAR_WAVE_REP1_SHIFT, SCAR_WAVE_REP1_W_F32);
        scar_add_rolled64_f32(acc_w_buf, byte_world_poles + (size_t)tok_t * d_world, d_world,
                              (int)SCAR_WAVE_REP1_SHIFT, SCAR_WAVE_REP1_W_F32);
        if (scar_causal_byte_at(recent, rlen, seq, t_pos - 2) == (int)cur_b) {
            scar_add_rolled64_f32(acc_f_buf, byte_form_poles + (size_t)tok_t * d_form, d_form,
                                  (int)SCAR_WAVE_REP2_SHIFT, SCAR_WAVE_REP2_W_F32);
            scar_add_rolled64_f32(acc_w_buf, byte_world_poles + (size_t)tok_t * d_world, d_world,
                                  (int)SCAR_WAVE_REP2_SHIFT, SCAR_WAVE_REP2_W_F32);
            if (scar_causal_byte_at(recent, rlen, seq, t_pos - 3) == (int)cur_b) {
                scar_add_rolled64_f32(acc_f_buf, byte_form_poles + (size_t)tok_t * d_form, d_form,
                                      (int)SCAR_WAVE_REP3_SHIFT, SCAR_WAVE_REP3_W_F32);
                scar_add_rolled64_f32(acc_w_buf, byte_world_poles + (size_t)tok_t * d_world, d_world,
                                      (int)SCAR_WAVE_REP3_SHIFT, SCAR_WAVE_REP3_W_F32);
            }
        }
    }

    scar_unit_row_2e_f32(acc_f_buf, out_hf, (int)d_form, SCAR_UNIT_NORM_EPS_F32);

    /* Delimiter-masked morpheme span */
    memset(m_span_raw_buf, 0, nw_bytes);
    float dec = 1.0f;
    for (uint32_t s = 0u; s < SCAR_MORPHEME_MAX_SPAN; ++s) {
        int cb = scar_causal_byte_at(recent, rlen, seq, t_pos - (int)s);
        if (cb < 0) break;
        uint8_t sb = (uint8_t)cb;
        if (s > 0u && scar_is_delimiter_byte(sb)) break;
        scar_add_rolled64_f32(m_span_raw_buf, byte_world_poles + (size_t)((uint32_t)sb % vocab_size) * d_world,
                              d_world, (int)(s * SCAR_MORPHEME_ROLL_STRIDE), dec);
        dec *= SCAR_MORPHEME_DECAY_F32;
    }

    scar_unit_row_2e_f32(m_span_raw_buf, ms_u, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
    scar_unit_row_2e_f32(acc_w_buf, hw_pre, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
    for (uint32_t d = 0u; d < d_world; ++d) {
        out_hw[d] = hw_pre[d] + SCAR_MORPHEME_MIX_W_F32 * ms_u[d];
    }
    scar_unit_row_2e_f32(out_hw, out_hw, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
}

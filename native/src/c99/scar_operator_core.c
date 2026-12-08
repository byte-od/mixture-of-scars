/*
 * native/src/c99/scar_operator_core.c
 *
 * Canonical Single-Source DRY Implementation for Unified Scar Operators (libscar_codec):
 *   1. Strict 2-bit ternary matrix validator (0b11 and trailing tail bit rejection)
 *   2. Single-source .sfield.scar v9 descriptor validators (F32, E8+Ternary, MoS)
 *      shared across CPU, Apple Metal Zero-Copy, NVIDIA CUDA 80GB, and Isometric Expander
 *   3. Deterministic Zero-Gaussian 2D equilibrated ternary scar factorizer & row evaluator
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 0. 64-Byte Aligned Bump Scratch Arena (Zero-Malloc Hot-Path Codec Reuse)
 * ============================================================================ */

static int scar_arena_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int scar_arena_add_slab(size_t* total_io, size_t bytes) {
    if (bytes > SIZE_MAX - 63u) return -1;
    size_t al = (bytes == 0u) ? 64u : SCAR_ALIGN64(bytes);
    if (al > SIZE_MAX - *total_io) return -1;
    *total_io += al;
    return 0;
}

int scar_scratch_arena_init(ScarScratchArena* arena, size_t cap_bytes) {
    if (arena == NULL || cap_bytes == 0u || cap_bytes > SIZE_MAX - 63u) {
        return -1;
    }
    memset(arena, 0, sizeof(*arena));
    size_t cap = SCAR_ALIGN64(cap_bytes);
    void* raw = NULL;
    if (posix_memalign(&raw, 64u, cap) != 0 || raw == NULL) {
        return -1;
    }
    arena->base = (uint8_t*)raw;
    arena->cap  = cap;
    arena->owned = 1;
    return 0;
}

int scar_scratch_arena_init_external(ScarScratchArena* arena, void* buf64, size_t cap_bytes) {
    if (arena == NULL || buf64 == NULL || cap_bytes == 0u ||
        (((uintptr_t)buf64 & 63u) != 0u) ||
        cap_bytes > (size_t)(UINTPTR_MAX - (uintptr_t)buf64)) {
        return -1;
    }
    memset(arena, 0, sizeof(*arena));
    arena->base  = (uint8_t*)buf64;
    arena->cap   = cap_bytes;
    arena->owned = 0;
    return 0;
}

void* scar_scratch_arena_alloc64(ScarScratchArena* arena, size_t bytes) {
    if (arena == NULL || arena->base == NULL ||
        (((uintptr_t)arena->base & 63u) != 0u) ||
        ((arena->used & 63u) != 0u) ||
        arena->used > arena->cap ||
        bytes > SIZE_MAX - 63u) {
        return NULL;
    }
    size_t al = (bytes == 0u) ? 64u : SCAR_ALIGN64(bytes);
    if (al > arena->cap || arena->used > arena->cap - al) {
        return NULL;
    }
    void* ptr = (void*)(arena->base + arena->used);
    arena->used += al;
    if (arena->used > arena->peak_used) {
        arena->peak_used = arena->used;
    }
    arena->alloc_count += 1ULL;
    return ptr;
}

void* scar_scratch_arena_calloc64(ScarScratchArena* arena, size_t count, size_t elem_size) {
    size_t total = 0u;
    if (scar_arena_mul_sz(count, elem_size, &total) != 0) {
        return NULL;
    }
    void* ptr = scar_scratch_arena_alloc64(arena, total);
    if (ptr != NULL && total > 0u) {
        memset(ptr, 0, total);
    }
    return ptr;
}

size_t scar_scratch_arena_mark(const ScarScratchArena* arena) {
    return (arena != NULL) ? arena->used : 0u;
}

void scar_scratch_arena_release(ScarScratchArena* arena, size_t mark) {
    if (arena != NULL && mark <= arena->used && ((mark & 63u) == 0u)) {
        arena->used = mark;
    }
}

void scar_scratch_arena_reset(ScarScratchArena* arena) {
    if (arena != NULL) {
        arena->used = 0u;
    }
}

void scar_scratch_arena_free(ScarScratchArena* arena) {
    if (arena == NULL) {
        return;
    }
    if (arena->owned && arena->base != NULL) {
        free(arena->base);
    }
    memset(arena, 0, sizeof(*arena));
}

/* ============================================================================
 * 1. Strict 2-Bit Ternary Matrix Validator
 * ============================================================================ */

int scar_ternary_matrix_validate_2bit(const uint8_t* packed, uint32_t rows, uint32_t logical_cols) {
    if (rows == 0u || logical_cols == 0u) {
        return 0;
    }
    if (packed == NULL) {
        return -1;
    }
    uint32_t row_bytes = scar_ternary_row_bytes(logical_cols);
    uint8_t tail_mask = scar_ternary_tail_mask(logical_cols);
    uint8_t forbidden_tail = (uint8_t)(~tail_mask);

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* row = packed + (size_t)r * (size_t)row_bytes;
        for (uint32_t b = 0u; b < row_bytes; ++b) {
            if (scar_ternary_byte_has_invalid_11(row[b])) {
                return -1;
            }
        }
        if ((row[row_bytes - 1u] & forbidden_tail) != 0u) {
            return -1;
        }
    }
    return 0;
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
        d->kind != exp_kind ||
        d->rows < min_rows || d->cols < min_cols ||
        d->byte_offset < 64ULL || (d->byte_offset & 63ULL) != 0ULL ||
        (min_bytes & 3ULL) != 0ULL ||
        d->byte_len < min_bytes ||
        d->byte_offset > (uint64_t)file_len ||
        d->byte_len > (uint64_t)file_len - d->byte_offset) {
        return -1;
    }

    size_t n_f32 = (size_t)(min_bytes >> 2);
    const uint8_t* raw = base + (size_t)d->byte_offset;
    for (size_t i = 0u; i < n_f32; ++i) {
        float v = 0.0f;
        memcpy(&v, raw + i * sizeof(float), sizeof(float));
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
        da->byte_offset > (uint64_t)file_len || da->byte_len > (uint64_t)file_len - da->byte_offset ||
        db->byte_offset > (uint64_t)file_len || db->byte_len > (uint64_t)file_len - db->byte_offset ||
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
        de->byte_offset > (uint64_t)file_len ||
        de->byte_len > (uint64_t)file_len - de->byte_offset) {
        return -1;
    }

    uint64_t req_e8 = scar_op_e8_bytes(de->rows, de->cols);
    if (de->byte_len < req_e8) {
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
        num_experts == 0u || num_experts > 65535u ||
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
        dkg->gamma_scar < 0.0f || dkg->gamma_scar > 64.0f) {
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
        du->byte_offset > (uint64_t)file_len || du->byte_len > (uint64_t)file_len - du->byte_offset ||
        da->byte_offset > (uint64_t)file_len || da->byte_len > (uint64_t)file_len - da->byte_offset ||
        db->byte_offset > (uint64_t)file_len || db->byte_len > (uint64_t)file_len - db->byte_offset ||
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
 * 3. Deterministic Zero-Gaussian 2D Equilibrated Ternary Scar Factorizer
 * ============================================================================ */

size_t scar_fit_2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    uint32_t r_cap = max_scar_rank;
    if (r_cap > rows) r_cap = rows;
    if (r_cap > cols) r_cap = cols;

    size_t total = 0u;
    size_t sz = 0u;
    if (scar_arena_mul_sz(numel, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* x_eq */
    if (scar_arena_add_slab(&total, numel) != 0) return 0u; /* nz_mask */
    if (r_cap > 0u && rows >= 2u && cols >= 2u) {
        if (scar_arena_mul_sz(numel, sizeof(float), &sz) != 0   || scar_arena_add_slab(&total, sz) != 0) return 0u; /* r_cur */
        if (scar_arena_mul_sz(numel, sizeof(int16_t), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* s_int */
        if (scar_arena_mul_sz((size_t)rows, sizeof(double), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* u_vec */
        if (scar_arena_mul_sz((size_t)cols, sizeof(double), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* v_vec */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)cols, &sz) != 0  || scar_arena_add_slab(&total, sz) != 0) return 0u; /* a_kept */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)rows, &sz) != 0  || scar_arena_add_slab(&total, sz) != 0) return 0u; /* b_kept */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)cols, &sz) != 0  || scar_arena_add_slab(&total, sz) != 0) return 0u; /* a_bak */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)rows, &sz) != 0  || scar_arena_add_slab(&total, sz) != 0) return 0u; /* b_bak */
        if (scar_arena_add_slab(&total, (size_t)cols) != 0) return 0u; /* a_best */
        if (scar_arena_add_slab(&total, (size_t)rows) != 0) return 0u; /* b_best */
        if (scar_arena_add_slab(&total, (size_t)cols) != 0) return 0u; /* a_try */
        if (scar_arena_add_slab(&total, (size_t)rows) != 0) return 0u; /* b_try */
        if (scar_arena_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* v_f32 */
    }
    return total;
}

int scar_fit_2d_equilibrated_scar_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_deq_f16,
    int16_t* out_col_exp2,
    float* out_col_amax,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    uint32_t* out_eff_rank,
    float* out_gamma_scar,
    float* out_residual_eq,
    ScarScratchArena* arena
) {
    if (src == NULL || rows == 0u || cols == 0u ||
        out_deq_f16 == NULL || out_col_exp2 == NULL ||
        out_eff_rank == NULL || out_gamma_scar == NULL || out_residual_eq == NULL) {
        return -1;
    }
    if (max_scar_rank > 64u) {
        return -1;
    }
    if (max_scar_rank > 0u && (out_ta_2bit == NULL || out_tb_2bit == NULL)) {
        return -1;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return -1;
    }
    size_t numel = (size_t)numel64;

    *out_eff_rank   = 0u;
    *out_gamma_scar = 0.0f;

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (work_arena == NULL) {
        size_t need_bytes = scar_fit_2d_scratch_bytes(rows, cols, max_scar_rank);
        if (need_bytes == 0u || scar_scratch_arena_init(&local_arena, need_bytes) != 0) {
            return -1;
        }
        work_arena = &local_arena;
    }
    size_t arena_mark = scar_scratch_arena_mark(work_arena);

    float* x_eq      = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    uint8_t* nz_mask = (uint8_t*)scar_scratch_arena_alloc64(work_arena, numel);
    if (x_eq == NULL || nz_mask == NULL) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return -1;
    }

    /* Step 1: Robust non-zero L1 per-column 2^E + FP16 equilibration (immune to 1e-45f .. FLT_MAX) */
    double base_energy = 0.0;
    size_t nnz_active  = 0u;
    for (uint32_t c = 0u; c < cols; ++c) {
        float col_amax = 0.0f;
        double sum_abs = 0.0;
        size_t cnt_nz  = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            float v = src[(size_t)r * (size_t)cols + (size_t)c];
            uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag > 0u && mag < 0x7F800000u) {
                float av = fabsf(v);
                if (av > col_amax) col_amax = av;
                sum_abs += (double)av;
                ++cnt_nz;
            }
        }
        if (out_col_amax != NULL) {
            out_col_amax[c] = col_amax;
        }

        double scale_ref_d = (cnt_nz > 0u) ? (sum_abs / (double)cnt_nz) : 0.0;
        if (scale_ref_d < (double)col_amax * 0.0625) {
            scale_ref_d = (double)col_amax * 0.0625;
        }
        if (scale_ref_d > (double)FLT_MAX) {
            scale_ref_d = (double)FLT_MAX;
        }
        float scale_ref = (float)scale_ref_d;

        uint16_t m_f16 = 0x3C00u;
        int16_t  exp2  = 0;
        float fwd_s1 = 1.0f, fwd_s2 = 1.0f, m_q = 1.0f;
        scar_equilibrate_amax_2e_f16(scale_ref, &m_f16, &exp2, &fwd_s1, &fwd_s2, &m_q);
        out_deq_f16[c]  = m_f16;
        out_col_exp2[c] = exp2;

        double inv_mq = (m_q > 0.0f) ? (1.0 / (double)m_q) : 1.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            size_t idx = (size_t)r * (size_t)cols + (size_t)c;
            float v = src[idx];
            uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag == 0u || mag >= 0x7F800000u || col_amax == 0.0f) {
                x_eq[idx] = 0.0f;
                nz_mask[idx] = 0u;
            } else {
                double eq_d = (((double)v * (double)fwd_s1) * (double)fwd_s2) * inv_mq;
                if (eq_d > 32.0)  eq_d = 32.0;
                if (eq_d < -32.0) eq_d = -32.0;
                float eq_f = (float)eq_d;
                x_eq[idx] = eq_f;
                nz_mask[idx] = 1u;
                base_energy += (double)eq_f * (double)eq_f;
                ++nnz_active;
            }
        }
    }

    uint32_t r_cap = max_scar_rank;
    if (r_cap > rows) r_cap = rows;
    if (r_cap > cols) r_cap = cols;
    if (r_cap == 0u || rows < 2u || cols < 2u || nnz_active == 0u || base_energy <= 1e-24) {
        memcpy(out_residual_eq, x_eq, numel * sizeof(float));
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    /* Step 2: Deterministic Zero-Gaussian rank-deflated 2-bit ternary scar extraction
     *         with exact joint-gamma thresholding and transactional 2-sweep ICM/ALS */
    float*   r_cur   = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    int16_t* s_int   = (int16_t*)scar_scratch_arena_calloc64(work_arena, numel, sizeof(int16_t));
    double*  u_vec   = (double*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(double));
    double*  v_vec   = (double*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(double));
    int8_t*  a_kept  = (int8_t*)scar_scratch_arena_calloc64(work_arena, (size_t)r_cap * (size_t)cols, sizeof(int8_t));
    int8_t*  b_kept  = (int8_t*)scar_scratch_arena_calloc64(work_arena, (size_t)r_cap * (size_t)rows, sizeof(int8_t));
    int8_t*  a_bak   = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)r_cap * (size_t)cols * sizeof(int8_t));
    int8_t*  b_bak   = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)r_cap * (size_t)rows * sizeof(int8_t));
    int8_t*  a_best  = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int8_t));
    int8_t*  b_best  = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int8_t));
    int8_t*  a_try   = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int8_t));
    int8_t*  b_try   = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int8_t));

    if (!r_cur || !s_int || !u_vec || !v_vec || !a_kept || !b_kept ||
        !a_bak || !b_bak || !a_best || !b_best || !a_try || !b_try) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return -1;
    }

    memcpy(r_cur, x_eq, numel * sizeof(float));

    const double kPiPhi = 3.14159265358979323846 * 1.61803398874989484820;
    const double kThresh[5] = { 0.20, 0.35, 0.50, 0.65, 0.80 };

    uint32_t eff_rank   = 0u;
    float    cur_gamma  = 0.0f;
    double   cur_err    = base_energy;
    double   dot_xs_cur = 0.0;
    double   dot_ss_cur = 0.0;

    for (uint32_t k = 0u; k < r_cap; ++k) {
        /* Harmonic Zero-Gaussian initial right vector */
        double v_n2 = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            double ang = kPiPhi * (double)(((uint64_t)(k + 1u) * (uint64_t)(c + 1u)) + 7ULL * (uint64_t)k + 1ULL);
            double vc = cos(ang);
            v_vec[c] = vc;
            v_n2 += vc * vc;
        }
        if (v_n2 <= 1e-24) break;
        double inv_vn = 1.0 / sqrt(v_n2);
        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;

        /* 6 deterministic power iterations on current residual R_cur */
        int valid_sv = 1;
        for (int it = 0; it < 6; ++it) {
            double u_n2 = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* row = r_cur + (size_t)r * (size_t)cols;
                double acc = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    acc += (double)row[c] * v_vec[c];
                }
                u_vec[r] = acc;
                u_n2 += acc * acc;
            }
            if (u_n2 <= 1e-24) {
                valid_sv = 0;
                break;
            }
            double inv_un = 1.0 / sqrt(u_n2);
            for (uint32_t r = 0u; r < rows; ++r) u_vec[r] *= inv_un;

            for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                double ur = u_vec[r];
                const float* row = r_cur + (size_t)r * (size_t)cols;
                for (uint32_t c = 0u; c < cols; ++c) {
                    v_vec[c] += ur * (double)row[c];
                }
            }
            v_n2 = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) v_n2 += v_vec[c] * v_vec[c];
            if (v_n2 <= 1e-24) {
                valid_sv = 0;
                break;
            }
            inv_vn = 1.0 / sqrt(v_n2);
            for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;
        }
        if (!valid_sv) break;

        double max_u = 0.0, max_v = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            double au = fabs(u_vec[r]);
            if (au > max_u) max_u = au;
        }
        for (uint32_t c = 0u; c < cols; ++c) {
            double av = fabs(v_vec[c]);
            if (av > max_v) max_v = av;
        }
        if (max_u <= 1e-12 || max_v <= 1e-12) break;

        /* Select asymmetric ternary threshold pair maximizing exact joint-gamma gain <X, S+d>^2 / ||S+d||^2 */
        double best_gain = (dot_ss_cur > 0.0) ? ((dot_xs_cur * dot_xs_cur) / dot_ss_cur) : 0.0;
        int found_best = 0;
        for (int ti = 0; ti < 5; ++ti) {
            double thu = kThresh[ti] * max_u;
            size_t nnz_b = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                int8_t bv = (u_vec[r] >= thu) ? 1 : ((u_vec[r] <= -thu) ? -1 : 0);
                b_try[r] = bv;
                if (bv != 0) ++nnz_b;
            }
            if (nnz_b == 0u) continue;

            for (int tj = 0; tj < 5; ++tj) {
                double thv = kThresh[tj] * max_v;
                size_t nnz_a = 0u;
                for (uint32_t c = 0u; c < cols; ++c) {
                    int8_t av = (v_vec[c] >= thv) ? 1 : ((v_vec[c] <= -thv) ? -1 : 0);
                    a_try[c] = av;
                    if (av != 0) ++nnz_a;
                }
                if (nnz_a == 0u) continue;

                double d_xd = 0.0;
                double d_sd = 0.0;
                double d_dd = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t bv = (int32_t)b_try[r];
                    if (bv == 0) continue;
                    size_t roff = (size_t)r * (size_t)cols;
                    double rx = 0.0;
                    double rs = 0.0;
                    size_t rcnt = 0u;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        int32_t av = (int32_t)a_try[c];
                        if (av == 0 || nz_mask[roff + (size_t)c] == 0u) continue;
                        rx += (double)av * (double)x_eq[roff + (size_t)c];
                        rs += (double)av * (double)s_int[roff + (size_t)c];
                        ++rcnt;
                    }
                    d_xd += (double)bv * rx;
                    d_sd += (double)bv * rs;
                    d_dd += (double)rcnt;
                }
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    double xs = dot_xs_cur + (double)sgn * d_xd;
                    double ss = dot_ss_cur + 2.0 * (double)sgn * d_sd + d_dd;
                    if (xs > 0.0 && ss > 0.0) {
                        double gain = (xs * xs) / ss;
                        if (gain > best_gain) {
                            best_gain = gain;
                            memcpy(a_best, a_try, (size_t)cols);
                            for (uint32_t r = 0u; r < rows; ++r) {
                                b_best[r] = (int8_t)(sgn * (int)b_try[r]);
                            }
                            found_best = 1;
                        }
                    }
                }
            }
        }
        if (!found_best) break;

        /* Exact closed-form shared-gamma LS evaluation on active non-zero entries */
        double dot_xs = 0.0;
        double dot_ss = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            int32_t bv = (int32_t)b_best[r];
            size_t roff = (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                size_t idx = roff + (size_t)c;
                if (nz_mask[idx] == 0u) continue;
                int32_t sc_val = (int32_t)s_int[idx] + bv * (int32_t)a_best[c];
                double sd = (double)sc_val;
                dot_xs += (double)x_eq[idx] * sd;
                dot_ss += sd * sd;
            }
        }
        if (dot_ss <= 0.0 || dot_xs <= 0.0) break;

        double gamma_new_d = dot_xs / dot_ss;
        if (!(gamma_new_d > 1e-7) || !scar_isfinite_f32((float)gamma_new_d)) break;
        float gamma_new = (float)gamma_new_d;

        /* Recompute true FP32-gamma residual energy so acceptance is strictly monotone */
        double err_new = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            int32_t bv = (int32_t)b_best[r];
            size_t roff = (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                size_t idx = roff + (size_t)c;
                if (nz_mask[idx] == 0u) continue;
                int32_t sc_val = (int32_t)s_int[idx] + bv * (int32_t)a_best[c];
                double res = (double)x_eq[idx] - (double)gamma_new * (double)sc_val;
                err_new += res * res;
            }
        }
        if (err_new >= cur_err * (1.0 - 1e-4)) {
            break;
        }

        /* Commit rank k */
        memcpy(a_kept + (size_t)eff_rank * (size_t)cols, a_best, (size_t)cols);
        memcpy(b_kept + (size_t)eff_rank * (size_t)rows, b_best, (size_t)rows);
        for (uint32_t r = 0u; r < rows; ++r) {
            int32_t bv = (int32_t)b_best[r];
            size_t roff = (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                size_t idx = roff + (size_t)c;
                s_int[idx] = (int16_t)((int32_t)s_int[idx] + bv * (int32_t)a_best[c]);
            }
        }
        ++eff_rank;
        cur_gamma  = gamma_new;
        cur_err    = err_new;
        dot_xs_cur = dot_xs;
        dot_ss_cur = dot_ss;

        /* Transactional 2-sweep Exact Closed-Form Ternary ICM/ALS refinement across [0..eff_rank-1] */
        for (int sw = 0; sw < 2; ++sw) {
            memcpy(a_bak, a_kept, (size_t)eff_rank * (size_t)cols * sizeof(int8_t));
            memcpy(b_bak, b_kept, (size_t)eff_rank * (size_t)rows * sizeof(int8_t));
            int changed = 0;

            for (uint32_t j = 0u; j < eff_rank; ++j) {
                int8_t* aj = a_kept + (size_t)j * (size_t)cols;
                int8_t* bj = b_kept + (size_t)j * (size_t)rows;

                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t bv = (int32_t)bj[r];
                    if (bv == 0) continue;
                    size_t roff = (size_t)r * (size_t)cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        s_int[roff + (size_t)c] = (int16_t)((int32_t)s_int[roff + (size_t)c] - bv * (int32_t)aj[c]);
                    }
                }

                for (uint32_t r = 0u; r < rows; ++r) {
                    size_t roff = (size_t)r * (size_t)cols;
                    double dot_r = 0.0;
                    size_t cnt_r = 0u;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        int32_t av = (int32_t)aj[c];
                        if (av == 0 || nz_mask[roff + (size_t)c] == 0u) continue;
                        double rem = (double)x_eq[roff + (size_t)c] - (double)cur_gamma * (double)s_int[roff + (size_t)c];
                        dot_r += rem * (double)av;
                        ++cnt_r;
                    }
                    double th = 0.5 * (double)cur_gamma * (double)cnt_r;
                    int8_t nbv = (cnt_r > 0u && dot_r > th) ? 1 : ((cnt_r > 0u && dot_r < -th) ? -1 : 0);
                    if (nbv != bj[r]) {
                        bj[r] = nbv;
                        changed = 1;
                    }
                }

                for (uint32_t c = 0u; c < cols; ++c) {
                    double dot_c = 0.0;
                    size_t cnt_c = 0u;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        int32_t bv = (int32_t)bj[r];
                        size_t idx = (size_t)r * (size_t)cols + (size_t)c;
                        if (bv == 0 || nz_mask[idx] == 0u) continue;
                        double rem = (double)x_eq[idx] - (double)cur_gamma * (double)s_int[idx];
                        dot_c += rem * (double)bv;
                        ++cnt_c;
                    }
                    double th = 0.5 * (double)cur_gamma * (double)cnt_c;
                    int8_t nav = (cnt_c > 0u && dot_c > th) ? 1 : ((cnt_c > 0u && dot_c < -th) ? -1 : 0);
                    if (nav != aj[c]) {
                        aj[c] = nav;
                        changed = 1;
                    }
                }

                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t bv = (int32_t)bj[r];
                    if (bv == 0) continue;
                    size_t roff = (size_t)r * (size_t)cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        s_int[roff + (size_t)c] = (int16_t)((int32_t)s_int[roff + (size_t)c] + bv * (int32_t)aj[c]);
                    }
                }
            }

            if (!changed) break;

            double rxs = 0.0;
            double rss = 0.0;
            for (size_t idx = 0u; idx < numel; ++idx) {
                if (nz_mask[idx] == 0u) continue;
                double sd = (double)s_int[idx];
                rxs += (double)x_eq[idx] * sd;
                rss += sd * sd;
            }
            int accepted = 0;
            if (rss > 0.0 && rxs > 0.0) {
                double rg_d = rxs / rss;
                if (rg_d > 1e-7 && scar_isfinite_f32((float)rg_d)) {
                    float rg = (float)rg_d;
                    double rerr = 0.0;
                    for (size_t idx = 0u; idx < numel; ++idx) {
                        if (nz_mask[idx] == 0u) continue;
                        double d = (double)x_eq[idx] - (double)rg * (double)s_int[idx];
                        rerr += d * d;
                    }
                    if (rerr < cur_err) {
                        cur_gamma  = rg;
                        cur_err    = rerr;
                        dot_xs_cur = rxs;
                        dot_ss_cur = rss;
                        accepted   = 1;
                    }
                }
            }
            if (!accepted) {
                memcpy(a_kept, a_bak, (size_t)eff_rank * (size_t)cols * sizeof(int8_t));
                memcpy(b_kept, b_bak, (size_t)eff_rank * (size_t)rows * sizeof(int8_t));
                memset(s_int, 0, numel * sizeof(int16_t));
                for (uint32_t j = 0u; j < eff_rank; ++j) {
                    const int8_t* aj = a_kept + (size_t)j * (size_t)cols;
                    const int8_t* bj = b_kept + (size_t)j * (size_t)rows;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        int32_t bv = (int32_t)bj[r];
                        if (bv == 0) continue;
                        size_t roff = (size_t)r * (size_t)cols;
                        for (uint32_t c = 0u; c < cols; ++c) {
                            s_int[roff + (size_t)c] = (int16_t)((int32_t)s_int[roff + (size_t)c] + bv * (int32_t)aj[c]);
                        }
                    }
                }
                break;
            }
        }

        for (size_t idx = 0u; idx < numel; ++idx) {
            if (nz_mask[idx] != 0u) {
                r_cur[idx] = (float)((double)x_eq[idx] - (double)cur_gamma * (double)s_int[idx]);
            } else {
                r_cur[idx] = 0.0f;
            }
        }
    }

    /* Compact out any dead rank-1 slice whose row or column ternary vector became all-zero */
    uint32_t compact_rank = 0u;
    for (uint32_t j = 0u; j < eff_rank; ++j) {
        const int8_t* aj = a_kept + (size_t)j * (size_t)cols;
        const int8_t* bj = b_kept + (size_t)j * (size_t)rows;
        int has_a = 0, has_b = 0;
        for (uint32_t c = 0u; c < cols; ++c) {
            if (aj[c] != 0) { has_a = 1; break; }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            if (bj[r] != 0) { has_b = 1; break; }
        }
        if (has_a && has_b) {
            if (compact_rank != j) {
                memcpy(a_kept + (size_t)compact_rank * (size_t)cols, aj, (size_t)cols);
                memcpy(b_kept + (size_t)compact_rank * (size_t)rows, bj, (size_t)rows);
            }
            ++compact_rank;
        }
    }
    eff_rank = compact_rank;
    if (eff_rank == 0u) {
        cur_gamma = 0.0f;
        for (size_t idx = 0u; idx < numel; ++idx) {
            r_cur[idx] = (nz_mask[idx] != 0u) ? x_eq[idx] : 0.0f;
        }
    }

    /* Step 3: Pack accepted 2-bit ternary TA [eff_rank, (cols+3)>>2] & TB [rows, (eff_rank+3)>>2] */
    if (eff_rank > 0u) {
        uint32_t ta_row_b = scar_ternary_row_bytes(cols);
        uint32_t tb_row_b = scar_ternary_row_bytes(eff_rank);
        memset(out_ta_2bit, 0, (size_t)eff_rank * (size_t)ta_row_b);
        memset(out_tb_2bit, 0, (size_t)rows * (size_t)tb_row_b);

        for (uint32_t k = 0u; k < eff_rank; ++k) {
            const int8_t* arow = a_kept + (size_t)k * (size_t)cols;
            uint8_t* dst_a = out_ta_2bit + (size_t)k * (size_t)ta_row_b;
            for (uint32_t c = 0u; c < cols; c += 4u) {
                int8_t t0 = arow[c];
                int8_t t1 = (c + 1u < cols) ? arow[c + 1u] : 0;
                int8_t t2 = (c + 2u < cols) ? arow[c + 2u] : 0;
                int8_t t3 = (c + 3u < cols) ? arow[c + 3u] : 0;
                dst_a[c >> 2] = scar_pack_ternary4(t0, t1, t2, t3);
            }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            uint8_t* dst_b = out_tb_2bit + (size_t)r * (size_t)tb_row_b;
            for (uint32_t k = 0u; k < eff_rank; k += 4u) {
                int8_t t0 = b_kept[(size_t)k * (size_t)rows + (size_t)r];
                int8_t t1 = (k + 1u < eff_rank) ? b_kept[(size_t)(k + 1u) * (size_t)rows + (size_t)r] : 0;
                int8_t t2 = (k + 2u < eff_rank) ? b_kept[(size_t)(k + 2u) * (size_t)rows + (size_t)r] : 0;
                int8_t t3 = (k + 3u < eff_rank) ? b_kept[(size_t)(k + 3u) * (size_t)rows + (size_t)r] : 0;
                dst_b[k >> 2] = scar_pack_ternary4(t0, t1, t2, t3);
            }
        }
    }

    memcpy(out_residual_eq, r_cur, numel * sizeof(float));
    *out_eff_rank   = eff_rank;
    *out_gamma_scar = (eff_rank > 0u) ? cur_gamma : 0.0f;

    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);
    return 0;
}

int scar_fit_2d_equilibrated_scar_f32(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_deq_f16,
    int16_t* out_col_exp2,
    float* out_col_amax,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    uint32_t* out_eff_rank,
    float* out_gamma_scar,
    float* out_residual_eq
) {
    return scar_fit_2d_equilibrated_scar_f32_with_arena(
        src, rows, cols, max_scar_rank,
        out_deq_f16, out_col_exp2, out_col_amax,
        out_ta_2bit, out_tb_2bit,
        out_eff_rank, out_gamma_scar, out_residual_eq,
        NULL
    );
}

void scar_eval_2d_ternary_scar_row_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    uint32_t row_idx,
    uint32_t cols,
    uint32_t eff_rank,
    float gamma_scar,
    float* out_row_f32
) {
    if (out_row_f32 == NULL || cols == 0u) {
        return;
    }
    memset(out_row_f32, 0, (size_t)cols * sizeof(float));
    if (eff_rank == 0u || !scar_isfinite_f32(gamma_scar) || gamma_scar == 0.0f ||
        ta_2bit == NULL || tb_2bit == NULL) {
        return;
    }

    uint32_t ta_row_b = scar_ternary_row_bytes(cols);
    uint32_t tb_row_b = scar_ternary_row_bytes(eff_rank);
    const uint8_t* tb_row = tb_2bit + (size_t)row_idx * (size_t)tb_row_b;

    for (uint32_t k = 0u; k < eff_rank; ++k) {
        float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
        if (bv == 0.0f) continue;
        const uint8_t* ta_row = ta_2bit + (size_t)k * (size_t)ta_row_b;
        scar_simd_add_scaled_ternary_row_f32(bv, ta_row, cols, out_row_f32);
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        float s = out_row_f32[c];
        out_row_f32[c] = (s == 0.0f) ? 0.0f : scar_clamp_f64_to_f32((double)s * (double)gamma_scar);
    }
}

size_t scar_fit_2d_bilateral_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    uint32_t r_cap = max_scar_rank;
    if (r_cap > rows) r_cap = rows;
    if (r_cap > cols) r_cap = cols;

    size_t total = 0u;
    size_t sz = 0u;
    if (scar_arena_mul_sz(numel, sizeof(float), &sz)        != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* x_eq */
    if (scar_arena_add_slab(&total, numel)                  != 0) return 0u;                                         /* nz_mask */
    if (scar_arena_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* col_mq */
    if (scar_arena_mul_sz((size_t)rows, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* row_mq */
    if (scar_arena_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* col_amax_tmp */
    if (scar_arena_mul_sz((size_t)rows, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* row_amax_tmp */

    if (r_cap > 0u && rows >= 2u && cols >= 2u) {
        if (scar_arena_mul_sz(numel, sizeof(float), &sz)          != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* r_cur */
        if (scar_arena_mul_sz((size_t)rows, sizeof(double), &sz)  != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* u_vec */
        if (scar_arena_mul_sz((size_t)cols, sizeof(double), &sz)  != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* v_vec */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)cols, &sz)   != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* a_kept */
        if (scar_arena_mul_sz((size_t)r_cap, (size_t)rows, &sz)   != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* b_kept */
        if (scar_arena_mul_sz((size_t)r_cap, sizeof(float), &sz)  != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* gamma_kept */
        if (scar_arena_add_slab(&total, (size_t)cols) != 0) return 0u; /* a_best */
        if (scar_arena_add_slab(&total, (size_t)rows) != 0) return 0u; /* b_best */
        if (scar_arena_add_slab(&total, (size_t)cols) != 0) return 0u; /* a_try */
        if (scar_arena_add_slab(&total, (size_t)rows) != 0) return 0u; /* b_try */
        if (scar_arena_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_arena_add_slab(&total, sz) != 0) return 0u; /* v_f32 */
    }
    return total;
}

int scar_fit_2d_bilateral_scar_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_col_f16,
    int16_t* out_col_exp2,
    float* out_col_amax,
    uint16_t* out_row_f16,
    int16_t* out_row_exp2,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_ranks,
    uint32_t* out_eff_rank,
    float* out_residual_eq,
    ScarScratchArena* arena
) {
    if (src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u ||
        out_col_f16 == NULL || out_col_exp2 == NULL ||
        out_row_f16 == NULL || out_row_exp2 == NULL ||
        out_eff_rank == NULL || out_residual_eq == NULL) {
        return -1;
    }
    if (max_scar_rank > 0u && (out_ta_2bit == NULL || out_tb_2bit == NULL || out_gamma_ranks == NULL)) {
        return -1;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL || numel64 > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return -1;
    }
    size_t numel = (size_t)numel64;

    *out_eff_rank = 0u;
    if (max_scar_rank > 0u) {
        memset(out_gamma_ranks, 0, (size_t)max_scar_rank * sizeof(float));
    }

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (work_arena == NULL) {
        size_t req = scar_fit_2d_bilateral_scratch_bytes(rows, cols, max_scar_rank);
        if (req == 0u || scar_scratch_arena_init(&local_arena, req) != 0) {
            return -1;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);

    float*   x_eq         = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    uint8_t* nz_mask      = (uint8_t*)scar_scratch_arena_alloc64(work_arena, numel);
    float*   col_mq       = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    float*   row_mq       = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    float*   col_amax_tmp = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    float*   row_amax_tmp = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    if (!x_eq || !nz_mask || !col_mq || !row_mq || !col_amax_tmp || !row_amax_tmp) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return -1;
    }

    /* Pre-scan raw per-row and per-column amax to detect extreme row-dominated dynamic range (ADV-01) */
    memset(col_amax_tmp, 0, (size_t)cols * sizeof(float));
    memset(row_amax_tmp, 0, (size_t)rows * sizeof(float));
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = src + (size_t)r * (size_t)cols;
        float ra = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            float v = srow[c];
            uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag > 0u && mag < 0x7F800000u) {
                float av = fabsf(v);
                if (av > ra) ra = av;
                if (av > col_amax_tmp[c]) col_amax_tmp[c] = av;
            }
        }
        row_amax_tmp[r] = ra;
    }
    if (out_col_amax != NULL) {
        memcpy(out_col_amax, col_amax_tmp, (size_t)cols * sizeof(float));
    }

    double row_max_a = 0.0, row_min_nz = DBL_MAX;
    for (uint32_t r = 0u; r < rows; ++r) {
        double a = (double)row_amax_tmp[r];
        if (a > row_max_a) row_max_a = a;
        if (a > 0.0 && a < row_min_nz) row_min_nz = a;
    }
    double col_max_a = 0.0, col_min_nz = DBL_MAX;
    for (uint32_t c = 0u; c < cols; ++c) {
        double a = (double)col_amax_tmp[c];
        if (a > col_max_a) col_max_a = a;
        if (a > 0.0 && a < col_min_nz) col_min_nz = a;
    }
    double row_spread = (row_max_a > 0.0 && row_min_nz < DBL_MAX) ? (row_max_a / row_min_nz) : 1.0;
    double col_spread = (col_max_a > 0.0 && col_min_nz < DBL_MAX) ? (col_max_a / col_min_nz) : 1.0;

    if (row_spread > 1.0e35 && row_spread > col_spread) {
        /* ADV-01 Adaptive Axis: Row-first FP64 robust L1 equilibration, then Column-second FP64 */
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)cols;
            double sum_abs = 0.0;
            uint32_t cnt_nz = 0u;
            for (uint32_t c = 0u; c < cols; ++c) {
                float v = srow[c];
                uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
                if (mag > 0u && mag < 0x7F800000u) {
                    sum_abs += (double)fabsf(v);
                    ++cnt_nz;
                }
            }
            double r_ref_d = (cnt_nz > 0u) ? (sum_abs / (double)cnt_nz) : 0.0;
            if (r_ref_d < (double)row_amax_tmp[r] * 0.0625) {
                r_ref_d = (double)row_amax_tmp[r] * 0.0625;
            }
            uint16_t rf16 = 0x3C00u;
            int16_t  rexp = 0;
            float    rmq  = 1.0f;
            scar_equilibrate_amax_2e_f64_f16(r_ref_d, &rf16, &rexp, &rmq);
            out_row_f16[r]  = rf16;
            out_row_exp2[r] = rexp;
            row_mq[r]       = rmq;
        }
        for (uint32_t c = 0u; c < cols; ++c) {
            double c_amax_eq = 0.0;
            double c_sum_eq  = 0.0;
            uint32_t c_cnt   = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (row_amax_tmp[r] == 0.0f) continue;
                float v = src[(size_t)r * (size_t)cols + (size_t)c];
                uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
                if (mag > 0u && mag < 0x7F800000u) {
                    double av_eq = ldexp((double)fabsf(v), -(int)out_row_exp2[r]) / (double)row_mq[r];
                    if (av_eq > c_amax_eq) c_amax_eq = av_eq;
                    c_sum_eq += av_eq;
                    ++c_cnt;
                }
            }
            double c_ref_d = (c_cnt > 0u) ? (c_sum_eq / (double)c_cnt) : 0.0;
            if (c_ref_d < c_amax_eq * 0.0625) {
                c_ref_d = c_amax_eq * 0.0625;
            }
            if (c_amax_eq <= 0.0 || (c_ref_d >= 0.25 && c_ref_d <= 4.0)) {
                out_col_f16[c]  = 0x3C00u;
                out_col_exp2[c] = 0;
                col_mq[c]       = 1.0f;
            } else {
                uint16_t mf16 = 0x3C00u;
                int16_t  cexp = 0;
                float    mq   = 1.0f;
                scar_equilibrate_amax_2e_f64_f16(c_ref_d, &mf16, &cexp, &mq);
                out_col_f16[c]  = mf16;
                out_col_exp2[c] = cexp;
                col_mq[c]       = mq;
            }
        }
    } else {
        /* Default Column-first FP64 robust L1 equilibration, then Row-second FP64 (zero 2^-149 bottleneck) */
        for (uint32_t c = 0u; c < cols; ++c) {
            double sum_abs = 0.0;
            uint32_t cnt_nz = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                float v = src[(size_t)r * (size_t)cols + (size_t)c];
                uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
                if (mag > 0u && mag < 0x7F800000u) {
                    sum_abs += (double)fabsf(v);
                    ++cnt_nz;
                }
            }
            double scale_ref_d = (cnt_nz > 0u) ? (sum_abs / (double)cnt_nz) : 0.0;
            if (scale_ref_d < (double)col_amax_tmp[c] * 0.0625) {
                scale_ref_d = (double)col_amax_tmp[c] * 0.0625;
            }
            uint16_t mf16 = 0x3C00u;
            int16_t  cexp = 0;
            float    mq   = 1.0f;
            scar_equilibrate_amax_2e_f64_f16(scale_ref_d, &mf16, &cexp, &mq);
            out_col_f16[c]  = mf16;
            out_col_exp2[c] = cexp;
            col_mq[c]       = mq;
        }

        /* Pass 2: Bilateral Ruiz row equilibration in FP64 with [0.25, 4.0] exact identity deadband */
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* srow = src + (size_t)r * (size_t)cols;
            double r_amax_eq = 0.0;
            double r_sum_eq  = 0.0;
            uint32_t r_cnt   = 0u;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (col_amax_tmp[c] == 0.0f) continue;
                float v = srow[c];
                uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
                if (mag > 0u && mag < 0x7F800000u) {
                    double av_eq = ldexp((double)fabsf(v), -(int)out_col_exp2[c]) / (double)col_mq[c];
                    if (av_eq > r_amax_eq) r_amax_eq = av_eq;
                    r_sum_eq += av_eq;
                    ++r_cnt;
                }
            }
            double r_ref_d = (r_cnt > 0u) ? (r_sum_eq / (double)r_cnt) : 0.0;
            if (r_ref_d < r_amax_eq * 0.0625) {
                r_ref_d = r_amax_eq * 0.0625;
            }
            if (r_amax_eq <= 0.0 || (r_ref_d >= 0.25 && r_ref_d <= 4.0)) {
                out_row_f16[r]  = 0x3C00u; /* +1.0f exact identity */
                out_row_exp2[r] = 0;
                row_mq[r]       = 1.0f;
            } else {
                uint16_t rf16 = 0x3C00u;
                int16_t  rexp = 0;
                float    rmq  = 1.0f;
                scar_equilibrate_amax_2e_f64_f16(r_ref_d, &rf16, &rexp, &rmq);
                out_row_f16[r]  = rf16;
                out_row_exp2[r] = rexp;
                row_mq[r]       = rmq;
            }
        }
    }

    /* Forward bilateral combined-exponent equilibration in FP64 (BUG-02 overflow-immune) */
    double base_energy = 0.0;
    size_t nnz_active  = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        size_t roff = (size_t)r * (size_t)cols;
        double rmq_d = (double)row_mq[r];
        int rexp = (int)out_row_exp2[r];
        for (uint32_t c = 0u; c < cols; ++c) {
            size_t idx = roff + (size_t)c;
            float v = src[idx];
            uint32_t mag = scar_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag == 0u || mag >= 0x7F800000u || col_amax_tmp[c] == 0.0f) {
                x_eq[idx]    = 0.0f;
                nz_mask[idx] = 0u;
            } else {
                int tot_e = rexp + (int)out_col_exp2[c];
                double eq_d = ldexp((double)v, -tot_e) / (rmq_d * (double)col_mq[c]);
                if (eq_d > 32.0)  eq_d = 32.0;
                if (eq_d < -32.0) eq_d = -32.0;
                float eq_f = (float)eq_d;
                x_eq[idx]    = eq_f;
                nz_mask[idx] = 1u;
                base_energy += (double)eq_f * (double)eq_f;
                ++nnz_active;
            }
        }
    }

    uint32_t r_cap = max_scar_rank;
    if (r_cap > rows) r_cap = rows;
    if (r_cap > cols) r_cap = cols;
    if (r_cap == 0u || rows < 2u || cols < 2u || nnz_active == 0u || base_energy <= 1e-24) {
        memcpy(out_residual_eq, x_eq, numel * sizeof(float));
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    int rc_ext = scar_extract_2d_deflated_ternary_ranks_f32(
        x_eq, x_eq, nz_mask,
        rows, cols, max_scar_rank,
        out_ta_2bit, out_tb_2bit, out_gamma_ranks, out_eff_rank,
        out_residual_eq, work_arena
    );

    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);
    return rc_ext;
}

static inline int scar_op_nz_is_active(const uint8_t* nz_mask_opt, const float* x_fit, size_t idx) {
    if (nz_mask_opt != NULL && nz_mask_opt[idx] == 0u) {
        return 0;
    }
    return scar_isfinite_f32(x_fit[idx]);
}

/* Fast O(16 * n) optimal 1D ternary vector quantizer maximizing (sum_{|v|>=thr}|v|)^2 / nnz */
static int scar_quantize_vec_ternary_16step_f64(
    const double* v,
    uint32_t n,
    int8_t* out_t,
    size_t* out_nnz
) {
    double amax = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double a = fabs(v[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 1e-12) || !isfinite(amax)) {
        memset(out_t, 0, (size_t)n);
        if (out_nnz) *out_nnz = 0u;
        return 0;
    }
    double best_score = 0.0;
    double best_thr = 0.25 * amax;
    for (int step = 1; step <= 16; ++step) {
        double thr = (0.05 * (double)step) * amax;
        double sum_abs = 0.0;
        size_t cnt = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            double a = fabs(v[i]);
            if (a >= thr) {
                sum_abs += a;
                ++cnt;
            }
        }
        if (cnt > 0u) {
            double score = (sum_abs * sum_abs) / (double)cnt;
            if (score > best_score) {
                best_score = score;
                best_thr = thr;
            }
        }
    }
    size_t nnz = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        double val = v[i];
        if (val >= best_thr) { out_t[i] = 1; ++nnz; }
        else if (val <= -best_thr) { out_t[i] = -1; ++nnz; }
        else { out_t[i] = 0; }
    }
    if (out_nnz) *out_nnz = nnz;
    return (nnz > 0u) ? 1 : 0;
}

int scar_extract_2d_deflated_ternary_ranks_f32(
    const float* x_fit,
    const float* x_orig_for_res_opt,
    const uint8_t* nz_mask_opt,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_ranks,
    uint32_t* out_eff_rank,
    float* out_residual_opt,
    ScarScratchArena* arena
) {
    if (x_fit == NULL || out_eff_rank == NULL ||
        rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return -1;
    }
    if (max_scar_rank > 0u &&
        (out_ta_2bit == NULL || out_tb_2bit == NULL || out_gamma_ranks == NULL)) {
        return -1;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return -1;
    }
    const size_t numel = (size_t)numel64;

    *out_eff_rank = 0u;
    if (max_scar_rank > 0u) {
        memset(out_gamma_ranks, 0, (size_t)max_scar_rank * sizeof(float));
    }

    const float* x_res_src = (x_orig_for_res_opt != NULL) ? x_orig_for_res_opt : x_fit;

    double base_energy = 0.0;
    size_t nnz_active  = 0u;
    int    has_nonfinite = 0;
    float  max_abs_fit = 0.0f;
    for (size_t idx = 0u; idx < numel; ++idx) {
        if (nz_mask_opt != NULL && nz_mask_opt[idx] == 0u) continue;
        float v = x_fit[idx];
        if (!scar_isfinite_f32(v)) {
            has_nonfinite = 1;
            continue;
        }
        float av = fabsf(v);
        if (av > max_abs_fit) max_abs_fit = av;
        base_energy += (double)v * (double)v;
        ++nnz_active;
    }

    uint32_t r_cap = max_scar_rank;
    if (r_cap > rows) r_cap = rows;
    if (r_cap > cols) r_cap = cols;
    if (r_cap == 0u || rows < 2u || cols < 2u || nnz_active == 0u || base_energy <= 1e-24) {
        if (out_residual_opt != NULL) {
            for (size_t idx = 0u; idx < numel; ++idx) {
                out_residual_opt[idx] = (scar_op_nz_is_active(nz_mask_opt, x_fit, idx) && scar_isfinite_f32(x_res_src[idx]))
                    ? x_res_src[idx]
                    : 0.0f;
            }
        }
        return 0;
    }

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (work_arena == NULL) {
        size_t req = 0u, sz = 0u;
        if (scar_arena_mul_sz(numel, sizeof(float), &sz)         != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_mul_sz((size_t)rows, sizeof(double), &sz) != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_mul_sz((size_t)cols, sizeof(double), &sz) != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_mul_sz((size_t)r_cap, (size_t)cols, &sz)  != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_mul_sz((size_t)r_cap, (size_t)rows, &sz)  != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_mul_sz((size_t)r_cap, sizeof(float), &sz) != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_arena_add_slab(&req, (size_t)cols) != 0 ||
            scar_arena_add_slab(&req, (size_t)rows) != 0 ||
            scar_arena_add_slab(&req, (size_t)cols) != 0 ||
            scar_arena_add_slab(&req, (size_t)rows) != 0 ||
            scar_arena_mul_sz((size_t)cols, sizeof(float), &sz)  != 0 || scar_arena_add_slab(&req, sz) != 0 ||
            scar_scratch_arena_init(&local_arena, req) != 0) {
            return -1;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);

    /* Step 2: Per-Rank Deflated 2-Bit Ternary Extraction (NAT-01 Rank Starvation Immune) */
    float*  r_cur      = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    double* u_vec      = (double*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(double));
    double* v_vec      = (double*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(double));
    int8_t* a_kept     = (int8_t*)scar_scratch_arena_calloc64(work_arena, (size_t)r_cap * (size_t)cols, sizeof(int8_t));
    int8_t* b_kept     = (int8_t*)scar_scratch_arena_calloc64(work_arena, (size_t)r_cap * (size_t)rows, sizeof(int8_t));
    float*  gamma_kept = (float*)scar_scratch_arena_calloc64(work_arena, (size_t)r_cap, sizeof(float));
    int8_t* a_best     = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int8_t));
    int8_t* b_best     = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int8_t));
    int8_t* a_try      = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int8_t));
    int8_t* b_try      = (int8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int8_t));
    float*  v_f32      = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));

    if (!r_cur || !u_vec || !v_vec || !a_kept || !b_kept || !gamma_kept ||
        !a_best || !b_best || !a_try || !b_try || !v_f32) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return -1;
    }

    for (size_t idx = 0u; idx < numel; ++idx) {
        r_cur[idx] = (scar_op_nz_is_active(nz_mask_opt, x_fit, idx) && scar_isfinite_f32(x_fit[idx]))
            ? x_fit[idx]
            : 0.0f;
    }
    const double kPiPhi = 3.14159265358979323846 * 1.61803398874989484820;
    const double kThresh[5] = { 0.20, 0.35, 0.50, 0.65, 0.80 };

    uint32_t eff_rank = 0u;
    double   cur_err  = base_energy;

    for (uint32_t k = 0u; k < r_cap; ++k) {
        if (cur_err <= 1e-24) break;
        double v_n2 = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            double ang = kPiPhi * (double)(((uint64_t)(k + 1u) * (uint64_t)(c + 1u)) + 7ULL * (uint64_t)k + 1ULL);
            double vc = cos(ang);
            v_vec[c] = vc;
            v_n2 += vc * vc;
        }
        if (v_n2 <= 1e-24) break;
        double inv_vn = 1.0 / sqrt(v_n2);
        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;

        int valid_sv = 1;
        if (nz_mask_opt == NULL && !has_nonfinite && max_abs_fit <= 1e15f) {
            /* Fast SIMD-assisted power iterations + 16-step 1D vector thresholding + 2-sweep 1D ALS
             * for dense/infilled scientific fields (preserves fine localized modes like LIGO chirps). */
            for (uint32_t c = 0u; c < cols; ++c) v_f32[c] = (float)v_vec[c];
            for (int it = 0; it < 4; ++it) {
                double u_n2 = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    float d = scar_simd_dot_f32(r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    double acc = isfinite(d) ? (double)d : 0.0;
                    u_vec[r] = acc;
                    u_n2 += acc * acc;
                }
                if (!(u_n2 > 1e-24)) { valid_sv = 0; break; }
                double inv_un = 1.0 / sqrt(u_n2);
                for (uint32_t r = 0u; r < rows; ++r) u_vec[r] *= inv_un;

                memset(v_f32, 0, (size_t)cols * sizeof(float));
                for (uint32_t r = 0u; r < rows; ++r) {
                    float ur = (float)u_vec[r];
                    if (ur != 0.0f) {
                        scar_simd_axpy_f32(ur, r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    }
                }
                v_n2 = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    double vc = isfinite(v_f32[c]) ? (double)v_f32[c] : 0.0;
                    v_vec[c] = vc;
                    v_n2 += vc * vc;
                }
                if (!(v_n2 > 1e-24)) { valid_sv = 0; break; }
                inv_vn = 1.0 / sqrt(v_n2);
                for (uint32_t c = 0u; c < cols; ++c) {
                    v_vec[c] *= inv_vn;
                    v_f32[c] = (float)v_vec[c];
                }
            }
            if (!valid_sv) break;

            size_t nnz_a = 0u, nnz_b = 0u;
            if (!scar_quantize_vec_ternary_16step_f64(v_vec, cols, a_best, &nnz_a)) break;
            for (int sw = 0; sw < 2; ++sw) {
                for (uint32_t c = 0u; c < cols; ++c) v_f32[c] = (float)a_best[c];
                for (uint32_t r = 0u; r < rows; ++r) {
                    float d = scar_simd_dot_f32(r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    u_vec[r] = isfinite(d) ? (double)d : 0.0;
                }
                if (!scar_quantize_vec_ternary_16step_f64(u_vec, rows, b_best, &nnz_b)) { nnz_b = 0u; break; }
                memset(v_f32, 0, (size_t)cols * sizeof(float));
                for (uint32_t r = 0u; r < rows; ++r) {
                    if (b_best[r] != 0) {
                        scar_simd_axpy_f32((float)b_best[r], r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    }
                }
                for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = isfinite(v_f32[c]) ? (double)v_f32[c] : 0.0;
                if (!scar_quantize_vec_ternary_16step_f64(v_vec, cols, a_best, &nnz_a)) { nnz_a = 0u; break; }
            }
            if (nnz_a == 0u || nnz_b == 0u) break;

            for (uint32_t c = 0u; c < cols; ++c) v_f32[c] = (float)a_best[c];
            double d_rs = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (b_best[r] != 0) {
                    float d = scar_simd_dot_f32(r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    if (isfinite(d)) d_rs += (double)b_best[r] * (double)d;
                }
            }
            if (d_rs < 0.0) {
                d_rs = -d_rs;
                for (uint32_t r = 0u; r < rows; ++r) b_best[r] = (int8_t)(-b_best[r]);
            }
            double d_ss = (double)nnz_a * (double)nnz_b;
            double best_g_d = (d_ss > 0.0) ? (d_rs / d_ss) : 0.0;
            double gain_k = best_g_d * d_rs;
            float g_k = (float)best_g_d;
            if (!scar_isfinite_f32(g_k) || !(g_k > 1e-7f) || !(gain_k > 1e-12 * base_energy)) break;

            memcpy(a_kept + (size_t)eff_rank * (size_t)cols, a_best, (size_t)cols);
            memcpy(b_kept + (size_t)eff_rank * (size_t)rows, b_best, (size_t)rows);
            gamma_kept[eff_rank] = g_k;
            ++eff_rank;
            cur_err = (cur_err > gain_k) ? (cur_err - gain_k) : 0.0;

            for (uint32_t r = 0u; r < rows; ++r) {
                if (b_best[r] != 0) {
                    scar_simd_axpy_f32(-(float)b_best[r] * g_k, v_f32, r_cur + (size_t)r * (size_t)cols, (int)cols);
                }
            }
            continue;
        }

        for (int it = 0; it < 6; ++it) {
            double u_n2 = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* row = r_cur + (size_t)r * (size_t)cols;
                double acc = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) acc += (double)row[c] * v_vec[c];
                u_vec[r] = acc;
                u_n2 += acc * acc;
            }
            if (!(u_n2 > 1e-24) || !isfinite(u_n2)) { valid_sv = 0; break; }
            double inv_un = 1.0 / sqrt(u_n2);
            for (uint32_t r = 0u; r < rows; ++r) u_vec[r] *= inv_un;

            for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                double ur = u_vec[r];
                const float* row = r_cur + (size_t)r * (size_t)cols;
                for (uint32_t c = 0u; c < cols; ++c) v_vec[c] += ur * (double)row[c];
            }
            v_n2 = 0.0;
            for (uint32_t c = 0u; c < cols; ++c) v_n2 += v_vec[c] * v_vec[c];
            if (!(v_n2 > 1e-24) || !isfinite(v_n2)) { valid_sv = 0; break; }
            inv_vn = 1.0 / sqrt(v_n2);
            for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;
        }
        if (!valid_sv) break;

        double max_u = 0.0, max_v = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) { double au = fabs(u_vec[r]); if (au > max_u) max_u = au; }
        for (uint32_t c = 0u; c < cols; ++c) { double av = fabs(v_vec[c]); if (av > max_v) max_v = av; }
        if (max_u <= 1e-12 || max_v <= 1e-12) break;

        double best_gain = 0.0;
        double best_g_d  = 0.0;
        int found_best = 0;
        for (int ti = 0; ti < 5; ++ti) {
            double thu = kThresh[ti] * max_u;
            size_t nnz_b = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                int8_t bv = (u_vec[r] >= thu) ? 1 : ((u_vec[r] <= -thu) ? -1 : 0);
                b_try[r] = bv;
                if (bv != 0) ++nnz_b;
            }
            if (nnz_b == 0u) continue;

            for (int tj = 0; tj < 5; ++tj) {
                double thv = kThresh[tj] * max_v;
                size_t nnz_a = 0u;
                for (uint32_t c = 0u; c < cols; ++c) {
                    int8_t av = (v_vec[c] >= thv) ? 1 : ((v_vec[c] <= -thv) ? -1 : 0);
                    a_try[c] = av;
                    if (av != 0) ++nnz_a;
                }
                if (nnz_a == 0u) continue;

                double d_rs = 0.0;
                double d_ss = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t bv = (int32_t)b_try[r];
                    if (bv == 0) continue;
                    size_t roff = (size_t)r * (size_t)cols;
                    double row_dot = 0.0;
                    size_t rcnt = 0u;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        int32_t av = (int32_t)a_try[c];
                        if (av == 0 || !scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                        row_dot += (double)av * (double)r_cur[roff + (size_t)c];
                        ++rcnt;
                    }
                    d_rs += (double)bv * row_dot;
                    d_ss += (double)rcnt;
                }
                if (d_ss > 0.0 && fabs(d_rs) > 0.0) {
                    double gain = (d_rs * d_rs) / d_ss;
                    if (gain > best_gain) {
                        best_gain = gain;
                        int sgn = (d_rs >= 0.0) ? 1 : -1;
                        best_g_d = fabs(d_rs) / d_ss;
                        memcpy(a_best, a_try, (size_t)cols);
                        for (uint32_t r = 0u; r < rows; ++r) {
                            b_best[r] = (int8_t)(sgn * (int)b_try[r]);
                        }
                        found_best = 1;
                    }
                }
            }
        }
        if (!found_best || !scar_isfinite_f32((float)best_g_d) || !((float)best_g_d > 1e-7f)) break;

        float g_k = (float)best_g_d;
        double new_err = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            int32_t bv = (int32_t)b_best[r];
            size_t roff = (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (!scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                double rv = (double)r_cur[roff + (size_t)c] - (double)g_k * (double)(bv * (int32_t)a_best[c]);
                new_err += rv * rv;
            }
        }
        if (!(new_err < cur_err * 0.999)) break;

        memcpy(a_kept + (size_t)eff_rank * (size_t)cols, a_best, (size_t)cols);
        memcpy(b_kept + (size_t)eff_rank * (size_t)rows, b_best, (size_t)rows);
        gamma_kept[eff_rank] = g_k;
        ++eff_rank;
        cur_err = new_err;

        for (uint32_t r = 0u; r < rows; ++r) {
            int32_t bv = (int32_t)b_best[r];
            if (bv == 0) continue;
            size_t roff = (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                if (scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c) && a_best[c] != 0) {
                    r_cur[roff + (size_t)c] = scar_clamp_f64_to_f32(
                        (double)r_cur[roff + (size_t)c] - (double)g_k * (double)(bv * (int32_t)a_best[c])
                    );
                }
            }
        }
    }

    /* Transactional cyclic per-rank ALS/ICM refinement (zero extra numel buffers) */
    if (eff_rank > 0u) {
        const int max_sweeps = (nz_mask_opt == NULL && !has_nonfinite) ? 1 : 2;
        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            int any_improved = 0;
            for (uint32_t j = 0u; j < eff_rank; ++j) {
                int8_t* aj = a_kept + (size_t)j * (size_t)cols;
                int8_t* bj = b_kept + (size_t)j * (size_t)rows;
                double gj_old = (double)gamma_kept[j];
                if (!(gamma_kept[j] > 1e-7f)) continue;

                /* Update b_try given (aj, gj_old) against R_without_j = r_cur + gj_old * bj * aj^T */
                size_t nnz_b = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    size_t roff = (size_t)r * (size_t)cols;
                    int32_t b_old = (int32_t)bj[r];
                    double dot_r = 0.0;
                    uint32_t cnt_r = 0u;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        int32_t av = (int32_t)aj[c];
                        if (av == 0 || !scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                        double rw = (double)r_cur[roff + (size_t)c] + gj_old * (double)(b_old * av);
                        dot_r += rw * (double)av;
                        ++cnt_r;
                    }
                    double th = 0.5 * gj_old * (double)cnt_r;
                    int8_t nbv = (cnt_r > 0u && dot_r > th) ? 1 : ((cnt_r > 0u && dot_r < -th) ? -1 : 0);
                    b_try[r] = nbv;
                    if (nbv != 0) ++nnz_b;
                }
                if (nnz_b == 0u) continue;

                /* Update a_try given (b_try, gj_old) against R_without_j */
                size_t nnz_a = 0u;
                for (uint32_t c = 0u; c < cols; ++c) {
                    int32_t a_old = (int32_t)aj[c];
                    double dot_c = 0.0;
                    uint32_t cnt_c = 0u;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        int32_t bv = (int32_t)b_try[r];
                        size_t idx = (size_t)r * (size_t)cols + (size_t)c;
                        if (bv == 0 || !scar_op_nz_is_active(nz_mask_opt, x_fit, idx)) continue;
                        double rw = (double)r_cur[idx] + gj_old * (double)((int32_t)bj[r] * a_old);
                        dot_c += rw * (double)bv;
                        ++cnt_c;
                    }
                    double th = 0.5 * gj_old * (double)cnt_c;
                    int8_t nav = (cnt_c > 0u && dot_c > th) ? 1 : ((cnt_c > 0u && dot_c < -th) ? -1 : 0);
                    a_try[c] = nav;
                    if (nav != 0) ++nnz_a;
                }
                if (nnz_a == 0u) continue;

                /* Optimal positive gamma_j for (b_try, a_try) against R_without_j */
                double d_rs = 0.0, d_ss = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t bv = (int32_t)b_try[r];
                    if (bv == 0) continue;
                    int32_t b_old = (int32_t)bj[r];
                    size_t roff = (size_t)r * (size_t)cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        int32_t av = (int32_t)a_try[c];
                        if (av == 0 || !scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                        double rw = (double)r_cur[roff + (size_t)c] + gj_old * (double)(b_old * (int32_t)aj[c]);
                        d_rs += rw * (double)(bv * av);
                        d_ss += 1.0;
                    }
                }
                if (!(d_ss > 0.0 && d_rs > 0.0)) continue;
                double gj_new_d = d_rs / d_ss;
                if (!scar_isfinite_f32((float)gj_new_d) || !((float)gj_new_d > 1e-7f)) continue;
                float gj_new = (float)gj_new_d;

                /* Transactional exact error check over affected entries only */
                double old_local = 0.0, new_local = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) {
                    int32_t b_old = (int32_t)bj[r];
                    int32_t b_new = (int32_t)b_try[r];
                    if (b_old == 0 && b_new == 0) continue;
                    size_t roff = (size_t)r * (size_t)cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        if (!scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                        int32_t p_old = b_old * (int32_t)aj[c];
                        int32_t p_new = b_new * (int32_t)a_try[c];
                        if (p_old == 0 && p_new == 0) continue;
                        double r_old = (double)r_cur[roff + (size_t)c];
                        double r_new = r_old + gj_old * (double)p_old - (double)gj_new * (double)p_new;
                        old_local += r_old * r_old;
                        new_local += r_new * r_new;
                    }
                }
                if (new_local < old_local) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        int32_t b_old = (int32_t)bj[r];
                        int32_t b_new = (int32_t)b_try[r];
                        if (b_old == 0 && b_new == 0) continue;
                        size_t roff = (size_t)r * (size_t)cols;
                        for (uint32_t c = 0u; c < cols; ++c) {
                            if (!scar_op_nz_is_active(nz_mask_opt, x_fit, roff + (size_t)c)) continue;
                            int32_t p_old = b_old * (int32_t)aj[c];
                            int32_t p_new = b_new * (int32_t)a_try[c];
                            if (p_old == 0 && p_new == 0) continue;
                            r_cur[roff + (size_t)c] = scar_clamp_f64_to_f32(
                                (double)r_cur[roff + (size_t)c] +
                                gj_old * (double)p_old -
                                (double)gj_new * (double)p_new
                            );
                        }
                    }
                    memcpy(aj, a_try, (size_t)cols);
                    memcpy(bj, b_try, (size_t)rows);
                    gamma_kept[j] = gj_new;
                    cur_err -= (old_local - new_local);
                    if (cur_err < 0.0) cur_err = 0.0;
                    any_improved = 1;
                }
            }
            if (!any_improved) break;
        }
    }

    /* Compact dead slices and sort descending by gamma_kept */
    uint32_t compact_rank = 0u;
    for (uint32_t j = 0u; j < eff_rank; ++j) {
        const int8_t* aj = a_kept + (size_t)j * (size_t)cols;
        const int8_t* bj = b_kept + (size_t)j * (size_t)rows;
        int has_a = 0, has_b = 0;
        for (uint32_t c = 0u; c < cols; ++c) { if (aj[c] != 0) { has_a = 1; break; } }
        for (uint32_t r = 0u; r < rows; ++r) { if (bj[r] != 0) { has_b = 1; break; } }
        if (has_a && has_b && gamma_kept[j] > 1e-7f && scar_isfinite_f32(gamma_kept[j])) {
            if (compact_rank != j) {
                memcpy(a_kept + (size_t)compact_rank * (size_t)cols, aj, (size_t)cols);
                memcpy(b_kept + (size_t)compact_rank * (size_t)rows, bj, (size_t)rows);
                gamma_kept[compact_rank] = gamma_kept[j];
            }
            ++compact_rank;
        }
    }
    eff_rank = compact_rank;

    for (uint32_t i = 0u; i + 1u < eff_rank; ++i) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < eff_rank; ++j) {
            if (gamma_kept[j] > gamma_kept[best]) best = j;
        }
        if (best != i) {
            float tg = gamma_kept[i]; gamma_kept[i] = gamma_kept[best]; gamma_kept[best] = tg;
            memcpy(a_try, a_kept + (size_t)i * (size_t)cols, (size_t)cols);
            memcpy(a_kept + (size_t)i * (size_t)cols, a_kept + (size_t)best * (size_t)cols, (size_t)cols);
            memcpy(a_kept + (size_t)best * (size_t)cols, a_try, (size_t)cols);
            memcpy(b_try, b_kept + (size_t)i * (size_t)rows, (size_t)rows);
            memcpy(b_kept + (size_t)i * (size_t)rows, b_kept + (size_t)best * (size_t)rows, (size_t)rows);
            memcpy(b_kept + (size_t)best * (size_t)rows, b_try, (size_t)rows);
        }
    }

    if (eff_rank > 0u) {
        uint32_t ta_row_b = scar_ternary_row_bytes(cols);
        uint32_t tb_row_b = scar_ternary_row_bytes(eff_rank);
        memset(out_ta_2bit, 0, (size_t)eff_rank * (size_t)ta_row_b);
        memset(out_tb_2bit, 0, (size_t)rows * (size_t)tb_row_b);
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            out_gamma_ranks[k] = gamma_kept[k];
            const int8_t* arow = a_kept + (size_t)k * (size_t)cols;
            uint8_t* dst_a = out_ta_2bit + (size_t)k * (size_t)ta_row_b;
            for (uint32_t c = 0u; c < cols; c += 4u) {
                int8_t t0 = arow[c];
                int8_t t1 = (c + 1u < cols) ? arow[c + 1u] : 0;
                int8_t t2 = (c + 2u < cols) ? arow[c + 2u] : 0;
                int8_t t3 = (c + 3u < cols) ? arow[c + 3u] : 0;
                dst_a[c >> 2] = scar_pack_ternary4(t0, t1, t2, t3);
            }
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            uint8_t* dst_b = out_tb_2bit + (size_t)r * (size_t)tb_row_b;
            for (uint32_t k = 0u; k < eff_rank; k += 4u) {
                int8_t t0 = b_kept[(size_t)k * (size_t)rows + (size_t)r];
                int8_t t1 = (k + 1u < eff_rank) ? b_kept[(size_t)(k + 1u) * (size_t)rows + (size_t)r] : 0;
                int8_t t2 = (k + 2u < eff_rank) ? b_kept[(size_t)(k + 2u) * (size_t)rows + (size_t)r] : 0;
                int8_t t3 = (k + 3u < eff_rank) ? b_kept[(size_t)(k + 3u) * (size_t)rows + (size_t)r] : 0;
                dst_b[k >> 2] = scar_pack_ternary4(t0, t1, t2, t3);
            }
        }
        if (out_residual_opt != NULL) {
            /* Recompute exact residual from x_res_src and final compacted/sorted factors (zero drift) */
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = 0.0;
                for (uint32_t k = 0u; k < eff_rank; ++k) {
                    int32_t bv = (int32_t)b_kept[(size_t)k * (size_t)rows + (size_t)r];
                    if (bv == 0) continue;
                    double bg = (double)bv * (double)gamma_kept[k];
                    const int8_t* ak = a_kept + (size_t)k * (size_t)cols;
                    for (uint32_t c = 0u; c < cols; ++c) {
                        if (ak[c] != 0) v_vec[c] += bg * (double)ak[c];
                    }
                }
                size_t roff = (size_t)r * (size_t)cols;
                for (uint32_t c = 0u; c < cols; ++c) {
                    size_t idx = roff + (size_t)c;
                    out_residual_opt[idx] = (scar_op_nz_is_active(nz_mask_opt, x_fit, idx) && scar_isfinite_f32(x_res_src[idx]))
                        ? scar_clamp_f64_to_f32((double)x_res_src[idx] - v_vec[c])
                        : 0.0f;
                }
            }
        }
    } else if (out_residual_opt != NULL) {
        for (size_t idx = 0u; idx < numel; ++idx) {
            out_residual_opt[idx] = (scar_op_nz_is_active(nz_mask_opt, x_fit, idx) && scar_isfinite_f32(x_res_src[idx]))
                ? x_res_src[idx]
                : 0.0f;
        }
    }

    *out_eff_rank = eff_rank;

    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);
    return 0;
}

void scar_eval_2d_ternary_scar_row_ranks_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    const float* gamma_ranks,
    uint32_t row_idx,
    uint32_t cols,
    uint32_t eff_rank,
    float* out_row_f32
) {
    if (out_row_f32 == NULL || cols == 0u) {
        return;
    }
    memset(out_row_f32, 0, (size_t)cols * sizeof(float));
    if (eff_rank == 0u || ta_2bit == NULL || tb_2bit == NULL || gamma_ranks == NULL) {
        return;
    }

    int any_hi = 0;
    double sum_abs_g = 0.0;
    for (uint32_t k = 0u; k < eff_rank; ++k) {
        float gk = gamma_ranks[k];
        if (!scar_isfinite_f32(gk)) {
            any_hi = 1;
            break;
        }
        sum_abs_g += fabs((double)gk);
        if (sum_abs_g > 1.0e37) {
            any_hi = 1;
            break;
        }
    }
    uint32_t ta_row_b = scar_ternary_row_bytes(cols);
    uint32_t tb_row_b = scar_ternary_row_bytes(eff_rank);
    const uint8_t* tb_row = tb_2bit + (size_t)row_idx * (size_t)tb_row_b;

    if (!any_hi) {
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            float gk = gamma_ranks[k];
            if (gk == 0.0f) continue;
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            const uint8_t* ta_row = ta_2bit + (size_t)k * (size_t)ta_row_b;
            scar_simd_add_scaled_ternary_row_f32(bv * gk, ta_row, cols, out_row_f32);
        }
        return;
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            float gk = scar_sanitize_f32(gamma_ranks[k]);
            if (gk == 0.0f) continue;
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            float av = scar_unpack_ternary_elem(ta_2bit + (size_t)k * (size_t)ta_row_b, (size_t)c);
            acc += (double)(bv * av) * (double)gk;
        }
        out_row_f32[c] = (acc == 0.0) ? 0.0f : scar_clamp_f64_to_f32(acc);
    }
}

/* ============================================================================
 * 4. Single-Source O(1) ScarBusStateO1 Arena Layout (CPU / Metal / CUDA)
 * ============================================================================ */

static int scar_bus_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int scar_bus_mul3_sz(size_t a, size_t b, size_t c, size_t* out) {
    size_t ab = 0u;
    if (scar_bus_mul_sz(a, b, &ab) != 0) return -1;
    return scar_bus_mul_sz(ab, c, out);
}

static int scar_bus_push_slab(size_t* cur, size_t bytes, size_t* out_off) {
    *out_off = *cur;
    if (bytes == 0u) return 0;
    if (bytes > SIZE_MAX - 63u) return -1;
    size_t al = SCAR_ALIGN64(bytes);
    if (al > SIZE_MAX - *cur) return -1;
    *cur += al;
    return 0;
}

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
    const int has_ring     = (rl > 0u) ? 1 : 0;
    const int has_biorth   = (bs > 0u) ? 1 : 0;
    const int has_tri_hist = (cfg->lean_mode == 0u && has_tri_compass_op != 0) ? 1 : 0;

    out_lay->batch_size     = B;
    out_lay->d_bus          = db;
    out_lay->d_key          = dk;
    out_lay->d_world        = dw;
    out_lay->num_subspaces  = G;
    out_lay->ring_len       = rl;
    out_lay->biorth_slots   = bs;
    out_lay->biorth_buckets = bbk;
    out_lay->has_ring       = has_ring;
    out_lay->has_biorth     = has_biorth;
    out_lay->has_tri_hist   = has_tri_hist;
    out_lay->prefix_bytes   = prefix_bytes;

    size_t db_b = 0u, dk_b = 0u, dw_b = 0u;
    if (scar_bus_mul_sz((size_t)db, sizeof(float), &db_b) != 0 ||
        scar_bus_mul_sz((size_t)dk, sizeof(float), &dk_b) != 0 ||
        scar_bus_mul_sz((size_t)dw, sizeof(float), &dw_b) != 0) {
        return -1;
    }

    size_t cur = prefix_bytes;
    size_t nb  = 0u;

    if (scar_bus_mul3_sz((size_t)B, (size_t)db, dk_b, &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_w_fast) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, dk_b, &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_k_prev) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(uint8_t), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_has_prev_key) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(float), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_proper_time) != 0) return -1;

    out_lay->off_ring_keys  = cur;
    out_lay->off_ring_vals  = cur;
    out_lay->off_ring_valid = cur;
    out_lay->off_ring_head  = cur;
    if (has_ring) {
        if (scar_bus_mul3_sz((size_t)B, (size_t)rl, dk_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_ring_keys) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)rl, db_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_ring_vals) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)rl, sizeof(uint8_t), &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_ring_valid) != 0) return -1;
        if (scar_bus_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_ring_head) != 0) return -1;
    }

    out_lay->off_biorth_keys          = cur;
    out_lay->off_biorth_dual_keys     = cur;
    out_lay->off_biorth_vals          = cur;
    out_lay->off_biorth_world_anchors = cur;
    out_lay->off_biorth_salience      = cur;
    out_lay->off_biorth_valid         = cur;
    if (has_biorth) {
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, dk_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_keys) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, dk_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_dual_keys) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, db_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_vals) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, dw_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_world_anchors) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, sizeof(float), &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_salience) != 0) return -1;
        if (scar_bus_mul3_sz((size_t)B, (size_t)bs, sizeof(uint8_t), &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_biorth_valid) != 0) return -1;
    }

    out_lay->off_h_origin = cur;
    out_lay->off_h_prev   = cur;
    if (has_tri_hist) {
        if (scar_bus_mul_sz((size_t)B, dw_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_h_origin) != 0) return -1;
        if (scar_bus_mul_sz((size_t)B, dw_b, &nb) != 0 ||
            scar_bus_push_slab(&cur, nb, &out_lay->off_h_prev) != 0) return -1;
    }

    if (scar_bus_mul_sz((size_t)B, 64u * sizeof(uint8_t), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_recent_bytes) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_recent_len) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_rrr_drain_count) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(float), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_f2_prev_s_raw) != 0) return -1;
    if (scar_bus_mul_sz((size_t)B, sizeof(uint32_t), &nb) != 0 ||
        scar_bus_push_slab(&cur, nb, &out_lay->off_f2_patch_len) != 0) return -1;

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

    if (arena_base == NULL) return;
    uint8_t* raw = (uint8_t*)arena_base;

    out_st->w_fast          = (float*)(void*)(raw + lay->off_w_fast);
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
 * 5. Canonical In-Place FP64 SPD Cholesky Linear Solver (A x = b)
 * ============================================================================ */

int scar_spd_cholesky_solve_f64(
    double* a_mat,
    const double* b_rhs,
    double* x_out,
    uint32_t n
) {
    if (n == 0u || a_mat == NULL || b_rhs == NULL || x_out == NULL) {
        return -1;
    }
    const size_t ns = (size_t)n;
    if (ns > SIZE_MAX / ns) {
        return -1;
    }

    double max_diag = 0.0;
    for (size_t i = 0u; i < ns; ++i) {
        if (!isfinite(b_rhs[i])) {
            return -1;
        }
        double di = a_mat[i * ns + i];
        if (!isfinite(di) || !(di > 0.0)) {
            return -1;
        }
        if (di > max_diag) {
            max_diag = di;
        }
        for (size_t j = 0u; j < i; ++j) {
            if (!isfinite(a_mat[i * ns + j])) {
                return -1;
            }
        }
    }

    const double diag_floor = fmax(DBL_MIN, 1e-12 * max_diag);
    for (size_t i = 0u; i < ns; ++i) {
        for (size_t j = 0u; j <= i; ++j) {
            double sum = a_mat[i * ns + j];
            for (size_t k = 0u; k < j; ++k) {
                sum -= a_mat[i * ns + k] * a_mat[j * ns + k];
            }
            if (i == j) {
                if (!isfinite(sum) || !(sum > diag_floor)) {
                    return -1;
                }
                a_mat[i * ns + i] = sqrt(sum);
            } else {
                double v = sum / a_mat[j * ns + j];
                if (!isfinite(v)) {
                    return -1;
                }
                a_mat[i * ns + j] = v;
            }
        }
    }

    for (size_t i = 0u; i < ns; ++i) {
        double s = b_rhs[i];
        for (size_t k = 0u; k < i; ++k) {
            s -= a_mat[i * ns + k] * x_out[k];
        }
        double y = s / a_mat[i * ns + i];
        if (!isfinite(y)) {
            return -1;
        }
        x_out[i] = y;
    }

    for (size_t ii = ns; ii > 0u; --ii) {
        size_t i = ii - 1u;
        double s = x_out[i];
        for (size_t k = i + 1u; k < ns; ++k) {
            s -= a_mat[k * ns + i] * x_out[k];
        }
        double x = s / a_mat[i * ns + i];
        if (!isfinite(x)) {
            return -1;
        }
        x_out[i] = x;
    }
    return 0;
}

/* ============================================================================
 * 6. Single-Source VirtualGhostJumpDelta Arena 10-Span Law-1 Verifier (ADV-04)
 * ============================================================================ */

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
        hdr.max_branches == 0u || hdr.max_branches > 64u || hdr.max_branches < req_branches ||
        hdr.horizon_steps == 0u || hdr.horizon_steps > 32u || hdr.horizon_steps < req_horizon ||
        hdr.d_cap == 0u || (hdr.d_cap & 63u) != 0u || hdr.d_cap > 65472u || hdr.d_cap < min_d_cap) {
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
        { (uint64_t)hdr.off_pref_hw_raw,    16ULL * dc_u64 * (uint64_t)sizeof(float),           3ULL },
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
            slabs[si].off > fp_bytes ||
            slabs[si].nb > fp_bytes - slabs[si].off) {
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

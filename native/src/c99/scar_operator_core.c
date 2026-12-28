/*
 * native/src/c99/scar_operator_core.c
 *
 * Canonical Single-Source DRY Implementation for Unified Scar Operators (libscar_codec):
 *   1. Strict 2-bit ternary matrix validator (0b11 and trailing tail bit rejection)
 *   2. Single-source .sfield.scar v9 descriptor validators (F32, E8+Ternary, MoS)
 *      shared across CPU, Apple Metal Zero-Copy, NVIDIA CUDA 80GB, and Isometric Expander
 *   3. Deterministic Zero-Gaussian 2D equilibrated ternary scar factorizer & row evaluator
 */

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#elif defined(__unix__) || defined(__linux__)
#include <pthread.h>
#endif

/* ============================================================================
 * 0a. Sovereign Multi-Core Chunk Dispatcher (Apple GCD / POSIX pthreads, 0 malloc)
 * ============================================================================ */

static uint32_t g_scar_parallel_override = 0u; /* 0 = auto/env, >=1 = programmatic cap */
static int      g_scar_parallel_env_cap  = -1; /* -1 = uninit, 0 = unset, >=1 = SCAR_NUM_THREADS */
static int      g_scar_parallel_ncpu     = 0;  /* 0 = uninit, >=1 = online CPUs (clamped <= 16) */

#if defined(__GNUC__) || defined(__clang__)
static __thread int g_scar_in_parallel_worker = 0;
#else
static int g_scar_in_parallel_worker = 0;
#endif

uint32_t scar_parallel_set_max_threads(uint32_t max_threads) {
    if (max_threads > SCAR_PARALLEL_MAX_WORKERS) {
        max_threads = SCAR_PARALLEL_MAX_WORKERS;
    }
    return __atomic_exchange_n(&g_scar_parallel_override, max_threads, __ATOMIC_RELAXED);
}

uint32_t scar_parallel_get_max_threads(void) {
    uint32_t ov = __atomic_load_n(&g_scar_parallel_override, __ATOMIC_RELAXED);
    if (ov > 0u) return ov;

    int env_cap = __atomic_load_n(&g_scar_parallel_env_cap, __ATOMIC_RELAXED);
    if (env_cap < 0) {
        int parsed = 0;
        const char* s = getenv("SCAR_NUM_THREADS");
        if (s != NULL && s[0] != '\0') {
            char* endp = NULL;
            long v = strtol(s, &endp, 10);
            if (endp != s && *endp == '\0' && v >= 1L) {
                if (v > (long)SCAR_PARALLEL_MAX_WORKERS) v = (long)SCAR_PARALLEL_MAX_WORKERS;
                parsed = (int)v;
            }
        }
        __atomic_store_n(&g_scar_parallel_env_cap, parsed, __ATOMIC_RELAXED);
        env_cap = parsed;
    }
    if (env_cap > 0) return (uint32_t)env_cap;

    int ncpu = __atomic_load_n(&g_scar_parallel_ncpu, __ATOMIC_RELAXED);
    if (ncpu <= 0) {
#ifdef _SC_NPROCESSORS_ONLN
        long c = sysconf(_SC_NPROCESSORS_ONLN);
#else
        long c = 4L;
#endif
        ncpu = (c > 1L)
            ? (int)((c > (long)SCAR_PARALLEL_MAX_WORKERS) ? (long)SCAR_PARALLEL_MAX_WORKERS : c)
            : 1;
        __atomic_store_n(&g_scar_parallel_ncpu, ncpu, __ATOMIC_RELAXED);
    }
    return (uint32_t)ncpu;
}

#if !defined(__APPLE__) && (defined(__unix__) || defined(__linux__))
typedef struct {
    ScarParallelChunkFn fn;
    void*               user_ctx;
    size_t              start_idx;
    size_t              end_idx;
    size_t              total_chunks;
} ScarPthreadRange;

static void* scar_pthread_worker(void* arg) {
    ScarPthreadRange* r = (ScarPthreadRange*)arg;
    int prev_in = g_scar_in_parallel_worker;
    g_scar_in_parallel_worker = 1;
    for (size_t i = r->start_idx; i < r->end_idx; ++i) {
        r->fn(i, r->total_chunks, r->user_ctx);
    }
    g_scar_in_parallel_worker = prev_in;
    return NULL;
}
#endif

void scar_parallel_chunks_run(size_t total_chunks, size_t min_chunks_for_mt, ScarParallelChunkFn fn, void* user_ctx) {
    if (fn == NULL || total_chunks == 0u) return;
    if (min_chunks_for_mt < 2u) min_chunks_for_mt = 2u;
    uint32_t max_t = scar_parallel_get_max_threads();
    if (total_chunks < min_chunks_for_mt || max_t <= 1u || g_scar_in_parallel_worker != 0) {
        for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
        return;
    }
#if defined(__APPLE__)
    uint32_t ov = __atomic_load_n(&g_scar_parallel_override, __ATOMIC_RELAXED);
    int env_cap = __atomic_load_n(&g_scar_parallel_env_cap, __ATOMIC_RELAXED);
    size_t n_stripes = (ov == 0u && env_cap <= 0) ? ((size_t)max_t * 4u) : (size_t)max_t;
    if (n_stripes > total_chunks) n_stripes = total_chunks;
    if (n_stripes <= 1u) {
        for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
        return;
    }
    size_t base_step = total_chunks / n_stripes;
    size_t rem = total_chunks % n_stripes;
    dispatch_apply(n_stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
        size_t s = w * base_step + ((w < rem) ? w : rem);
        size_t e = s + base_step + ((w < rem) ? 1u : 0u);
        int prev_in = g_scar_in_parallel_worker;
        g_scar_in_parallel_worker = 1;
        for (size_t i = s; i < e; ++i) {
            fn(i, total_chunks, user_ctx);
        }
        g_scar_in_parallel_worker = prev_in;
    });
#elif defined(__unix__) || defined(__linux__)
    size_t n_threads = (size_t)max_t;
    if (n_threads > SCAR_PARALLEL_MAX_WORKERS) n_threads = SCAR_PARALLEL_MAX_WORKERS;
    if (n_threads > total_chunks) n_threads = total_chunks;
    if (n_threads <= 1u) {
        for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
        return;
    }
    pthread_t tids[SCAR_PARALLEL_MAX_WORKERS];
    uint8_t started[SCAR_PARALLEL_MAX_WORKERS];
    memset(started, 0, sizeof(started));
    ScarPthreadRange ranges[SCAR_PARALLEL_MAX_WORKERS];
    size_t base_step = total_chunks / n_threads;
    size_t rem = total_chunks % n_threads;
    size_t cur = 0u;
    for (size_t t = 0u; t < n_threads; ++t) {
        size_t len = base_step + (t < rem ? 1u : 0u);
        ranges[t].fn = fn;
        ranges[t].user_ctx = user_ctx;
        ranges[t].start_idx = cur;
        ranges[t].end_idx = cur + len;
        ranges[t].total_chunks = total_chunks;
        cur += len;
        if (t + 1u < n_threads) {
            if (pthread_create(&tids[t], NULL, scar_pthread_worker, &ranges[t]) == 0) {
                started[t] = 1u;
            } else {
                scar_pthread_worker(&ranges[t]);
            }
        }
    }
    scar_pthread_worker(&ranges[n_threads - 1u]);
    for (size_t t = 0u; t + 1u < n_threads; ++t) {
        if (started[t]) pthread_join(tids[t], NULL);
    }
#else
    for (size_t i = 0u; i < total_chunks; ++i) fn(i, total_chunks, user_ctx);
#endif
}

/* ============================================================================
 * 0. 64-Byte Aligned Allocation & Bump Scratch Arena (Zero-Malloc Hot-Path Reuse)
 * ============================================================================ */

void* scar_aligned_alloc64(size_t byte_len) {
    size_t sz = 64u;
    if (byte_len > 0u && scar_checked_align_pow2_sz(byte_len, 64u, &sz) != 0) {
        return NULL;
    }
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

void* scar_aligned_alloc_page(size_t byte_len) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0L && (((size_t)ps & ((size_t)ps - 1u)) == 0u)) ? (size_t)ps : 4096u;
    if (page_sz < 64u) page_sz = 4096u;
    size_t al = 0u;
    size_t req = (byte_len > 0u) ? byte_len : page_sz;
    if (scar_checked_align_pow2_sz(req, page_sz, &al) != 0) {
        return NULL;
    }
    void* ptr = NULL;
    if (posix_memalign(&ptr, page_sz, al) != 0) {
        return NULL;
    }
    return ptr;
}

int scar_scratch_arena_init(ScarScratchArena* arena, size_t cap_bytes) {
    size_t cap = 0u;
    if (arena == NULL || cap_bytes == 0u || scar_checked_align_pow2_sz(cap_bytes, 64u, &cap) != 0) {
        return -1;
    }
    memset(arena, 0, sizeof(*arena));
    void* raw = scar_aligned_alloc64(cap);
    if (raw == NULL) {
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
        arena->used > arena->cap) {
        return NULL;
    }
    size_t al = 64u;
    if (bytes > 0u && scar_checked_align_pow2_sz(bytes, 64u, &al) != 0) {
        return NULL;
    }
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
    if (scar_checked_mul_sz(count, elem_size, &total) != 0) {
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

int scar_e8_ms_validate_codes_le240(const uint8_t* codes, uint64_t n_bytes) {
    if (codes == NULL && n_bytes > 0ULL) return -1;
    for (uint64_t i = 0ULL; i < n_bytes; ++i) {
        if (codes[i] > 240u) {
            return -1;
        }
    }
    return 0;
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
    if (scar_checked_mul_sz(numel, sizeof(float), &sz) != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* x_eq */
    if (scar_checked_add_align64(&total, numel, NULL) != 0) return 0u; /* nz_mask */
    if (r_cap > 0u && rows >= 2u && cols >= 2u) {
        if (scar_checked_mul_sz(numel, sizeof(float), &sz) != 0           || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* r_cur */
        if (scar_checked_mul_sz(numel, sizeof(int16_t), &sz) != 0         || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* s_int */
        if (scar_checked_mul_sz((size_t)rows, sizeof(double), &sz) != 0   || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* u_vec */
        if (scar_checked_mul_sz((size_t)cols, sizeof(double), &sz) != 0   || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* v_vec */
        if (scar_checked_mul_sz((size_t)r_cap, (size_t)cols, &sz) != 0    || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* a_kept */
        if (scar_checked_mul_sz((size_t)r_cap, (size_t)rows, &sz) != 0    || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* b_kept */
        if (scar_checked_mul_sz((size_t)r_cap, (size_t)cols, &sz) != 0    || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* a_bak */
        if (scar_checked_mul_sz((size_t)r_cap, (size_t)rows, &sz) != 0    || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* b_bak */
        if (scar_checked_add_align64(&total, (size_t)cols, NULL) != 0) return 0u; /* a_best */
        if (scar_checked_add_align64(&total, (size_t)rows, NULL) != 0) return 0u; /* b_best */
        if (scar_checked_add_align64(&total, (size_t)cols, NULL) != 0) return 0u; /* a_try */
        if (scar_checked_add_align64(&total, (size_t)rows, NULL) != 0) return 0u; /* b_try */
        if (scar_checked_mul_sz((size_t)cols, sizeof(float), &sz) != 0    || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* v_f32 */
    }
    return total;
}

/* Shared internal helpers for 2D deflated ternary scar extraction (zero-Gaussian harmonic seed,
 * FP64 power iteration, and 2-bit TA/TB packing). */
static int scar_init_harmonic_unit_vec_f64(double* v_vec, uint32_t cols, uint32_t rank_idx) {
    const double kPiPhi = SCAR_PI_F64 * SCAR_GOLDEN_PHI_F64;
    double v_n2 = 0.0;
    for (uint32_t c = 0u; c < cols; ++c) {
        double ang = kPiPhi * (double)(((uint64_t)(rank_idx + 1u) * (uint64_t)(c + 1u)) + 7ULL * (uint64_t)rank_idx + 1ULL);
        double vc = cos(ang);
        v_vec[c] = vc;
        v_n2 += vc * vc;
    }
    double inv_vn = scar_safe_inv_sqrt_f64(v_n2, 1e-24, 1);
    if (inv_vn == 0.0) return 0;
    for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;
    return 1;
}

static inline size_t scar_threshold_vec_ternary_i8(
    const double* vec,
    uint32_t len,
    double thr,
    int8_t* out
) {
    size_t nnz = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        int8_t q = (vec[i] >= thr) ? 1 : ((vec[i] <= -thr) ? -1 : 0);
        out[i] = q;
        if (q != 0) ++nnz;
    }
    return nnz;
}

static int scar_power_iter_2d_dominant_vec_f64(
    const float* r_cur,
    uint32_t rows,
    uint32_t cols,
    int n_iters,
    double* u_vec,
    double* v_vec
) {
    for (int it = 0; it < n_iters; ++it) {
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
        double inv_un = scar_safe_inv_sqrt_f64(u_n2, 1e-24, 1);
        if (inv_un == 0.0) return 0;
        for (uint32_t r = 0u; r < rows; ++r) u_vec[r] *= inv_un;

        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            double ur = u_vec[r];
            const float* row = r_cur + (size_t)r * (size_t)cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                v_vec[c] += ur * (double)row[c];
            }
        }
        double v_n2 = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) v_n2 += v_vec[c] * v_vec[c];
        double inv_vn = scar_safe_inv_sqrt_f64(v_n2, 1e-24, 1);
        if (inv_vn == 0.0) return 0;
        for (uint32_t c = 0u; c < cols; ++c) v_vec[c] *= inv_vn;
    }
    return 1;
}

static void scar_pack_2d_ta_tb_2bit_from_signs(
    const int8_t* a_kept,
    const int8_t* b_kept,
    uint32_t rows,
    uint32_t cols,
    uint32_t eff_rank,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit
) {
    if (eff_rank == 0u) return;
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

/* Single-source ternary grid thresholds for 5x5 asymmetric scar search */
static const double kScarTernaryGridThresh[5] = { 0.20, 0.35, 0.50, 0.65, 0.80 };

/* Single-source scratch arena byte budget for scar_extract_2d_deflated_ternary_ranks_f32 */
static int scar_extract_2d_deflated_scratch_add_bytes(
    size_t* total_io,
    size_t numel,
    uint32_t rows,
    uint32_t cols,
    uint32_t r_cap
) {
    size_t sz = 0u;
    if (scar_checked_mul_sz(numel, sizeof(float), &sz)          != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* r_cur */
    if (scar_checked_mul_sz((size_t)rows, sizeof(double), &sz)  != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* u_vec */
    if (scar_checked_mul_sz((size_t)cols, sizeof(double), &sz)  != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* v_vec */
    if (scar_checked_mul_sz((size_t)r_cap, (size_t)cols, &sz)   != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* a_kept */
    if (scar_checked_mul_sz((size_t)r_cap, (size_t)rows, &sz)   != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* b_kept */
    if (scar_checked_mul_sz((size_t)r_cap, sizeof(float), &sz)  != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* gamma_kept */
    if (scar_checked_add_align64(total_io, (size_t)cols, NULL)  != 0) return -1; /* a_best */
    if (scar_checked_add_align64(total_io, (size_t)rows, NULL)  != 0) return -1; /* b_best */
    if (scar_checked_add_align64(total_io, (size_t)cols, NULL)  != 0) return -1; /* a_try */
    if (scar_checked_add_align64(total_io, (size_t)rows, NULL)  != 0) return -1; /* b_try */
    if (scar_checked_mul_sz((size_t)cols, sizeof(float), &sz)   != 0 || scar_checked_add_align64(total_io, sz, NULL) != 0) return -1; /* v_f32 */
    return 0;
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

        uint16_t m_f16 = SCAR_FP16_ONE_BITS;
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

    uint32_t eff_rank   = 0u;
    float    cur_gamma  = 0.0f;
    double   cur_err    = base_energy;
    double   dot_xs_cur = 0.0;
    double   dot_ss_cur = 0.0;

    for (uint32_t k = 0u; k < r_cap; ++k) {
        if (!scar_init_harmonic_unit_vec_f64(v_vec, cols, k)) break;
        if (!scar_power_iter_2d_dominant_vec_f64(r_cur, rows, cols, 6, u_vec, v_vec)) break;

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
            double thu = kScarTernaryGridThresh[ti] * max_u;
            if (scar_threshold_vec_ternary_i8(u_vec, rows, thu, b_try) == 0u) continue;

            for (int tj = 0; tj < 5; ++tj) {
                double thv = kScarTernaryGridThresh[tj] * max_v;
                if (scar_threshold_vec_ternary_i8(v_vec, cols, thv, a_try) == 0u) continue;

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
    scar_pack_2d_ta_tb_2bit_from_signs(a_kept, b_kept, rows, cols, eff_rank, out_ta_2bit, out_tb_2bit);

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
    if (scar_checked_mul_sz(numel, sizeof(float), &sz)        != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* x_eq */
    if (scar_checked_add_align64(&total, numel, NULL)         != 0) return 0u;                                                     /* nz_mask */
    if (scar_checked_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* col_mq */
    if (scar_checked_mul_sz((size_t)rows, sizeof(float), &sz) != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* row_mq */
    if (scar_checked_mul_sz((size_t)cols, sizeof(float), &sz) != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* col_amax_tmp */
    if (scar_checked_mul_sz((size_t)rows, sizeof(float), &sz) != 0 || scar_checked_add_align64(&total, sz, NULL) != 0) return 0u; /* row_amax_tmp */

    if (r_cap > 0u && rows >= 2u && cols >= 2u) {
        if (scar_extract_2d_deflated_scratch_add_bytes(&total, numel, rows, cols, r_cap) != 0) return 0u;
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

    if (row_spread > SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64 && row_spread > col_spread) {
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
            scar_sci2d_ruiz_equilibrate_elem_f64(r_ref_d, 0, &out_row_f16[r], &out_row_exp2[r], &row_mq[r]);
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
                    double av_eq = scar_scale_pow2_f64((double)fabsf(v), -(int)out_row_exp2[r]) / (double)row_mq[r];
                    if (av_eq > c_amax_eq) c_amax_eq = av_eq;
                    c_sum_eq += av_eq;
                    ++c_cnt;
                }
            }
            double c_ref_d = (c_cnt > 0u) ? (c_sum_eq / (double)c_cnt) : 0.0;
            if (c_ref_d < c_amax_eq * 0.0625) {
                c_ref_d = c_amax_eq * 0.0625;
            }
            scar_sci2d_ruiz_equilibrate_elem_f64(c_ref_d, 1, &out_col_f16[c], &out_col_exp2[c], &col_mq[c]);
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
            scar_sci2d_ruiz_equilibrate_elem_f64(scale_ref_d, 0, &out_col_f16[c], &out_col_exp2[c], &col_mq[c]);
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
                    double av_eq = scar_scale_pow2_f64((double)fabsf(v), -(int)out_col_exp2[c]) / (double)col_mq[c];
                    if (av_eq > r_amax_eq) r_amax_eq = av_eq;
                    r_sum_eq += av_eq;
                    ++r_cnt;
                }
            }
            double r_ref_d = (r_cnt > 0u) ? (r_sum_eq / (double)r_cnt) : 0.0;
            if (r_ref_d < r_amax_eq * 0.0625) {
                r_ref_d = r_amax_eq * 0.0625;
            }
            scar_sci2d_ruiz_equilibrate_elem_f64(r_ref_d, 1, &out_row_f16[r], &out_row_exp2[r], &row_mq[r]);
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
                double eq_d = scar_scale_pow2_f64((double)v, -tot_e) / (rmq_d * (double)col_mq[c]);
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
    if (!(amax > 1e-12) || !scar_isfinite_f64(amax)) {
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

/* Parallel row/stripe workers for scar_extract_2d_deflated_ternary_ranks_f32 (100% bit-exact 1T == MT) */
typedef struct {
    const float*   r_cur;
    const float*   x_fit;
    const float*   x_res_src;
    const uint8_t* nz_mask_opt;
    const float*   v_f32;
    const double*  u_vec_ro;
    const int8_t*  b_vec_ro;
    const int8_t*  a_vec_ro;
    const int8_t*  a_try_ro;
    const int8_t*  b_try_ro;
    const int8_t*  a_kept;
    const int8_t*  b_kept;
    const float*   gamma_kept;
    float*         r_cur_mut;
    float*         v_f32_mut;
    double*        u_vec_mut;
    int8_t*        b_try_mut;
    int8_t*        a_try_mut;
    float*         out_residual_mut;
    uint32_t       rows;
    uint32_t       cols;
    uint32_t       eff_rank;
    float          g_k;
    double         gj_old;
    float          gj_new;
    int            use_i8_weights;
} ScarOpExtractMtCtx;

static void scar_op_dot_rows_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    float d = scar_simd_dot_f32(ctx->r_cur + r_sz * (size_t)ctx->cols, ctx->v_f32, (int)ctx->cols);
    ctx->u_vec_mut[r_sz] = scar_isfinite_f32(d) ? (double)d : 0.0;
}

static void scar_op_axpy_cols_worker(size_t stripe_idx, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    uint32_t c0 = (uint32_t)(stripe_idx << 6);
    if (c0 >= ctx->cols) return;
    uint32_t len = (c0 + 64u <= ctx->cols) ? 64u : (ctx->cols - c0);
    float* dst = ctx->v_f32_mut + c0;
    memset(dst, 0, (size_t)len * sizeof(float));
    for (uint32_t r = 0u; r < ctx->rows; ++r) {
        float w = ctx->use_i8_weights ? (float)ctx->b_vec_ro[r] : (float)ctx->u_vec_ro[r];
        if (w != 0.0f) {
            scar_simd_axpy_f32(w, ctx->r_cur + (size_t)r * (size_t)ctx->cols + c0, dst, (int)len);
        }
    }
}

static void scar_op_deflate_rows_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    if (ctx->b_vec_ro[r_sz] != 0) {
        scar_simd_axpy_f32(
            -(float)ctx->b_vec_ro[r_sz] * ctx->g_k,
            ctx->v_f32,
            ctx->r_cur_mut + r_sz * (size_t)ctx->cols,
            (int)ctx->cols
        );
    }
}

static void scar_op_als_b_rows_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    uint32_t cols = ctx->cols;
    size_t roff = r_sz * (size_t)cols;
    int32_t b_old = (int32_t)ctx->b_vec_ro[r_sz];
    double dot_r = 0.0;
    uint32_t cnt_r = 0u;
    for (uint32_t c = 0u; c < cols; ++c) {
        int32_t av = (int32_t)ctx->a_vec_ro[c];
        if (av == 0 || !scar_op_nz_is_active(ctx->nz_mask_opt, ctx->x_fit, roff + (size_t)c)) continue;
        double rw = (double)ctx->r_cur[roff + (size_t)c] + ctx->gj_old * (double)(b_old * av);
        dot_r += rw * (double)av;
        ++cnt_r;
    }
    double th = 0.5 * ctx->gj_old * (double)cnt_r;
    ctx->b_try_mut[r_sz] = (cnt_r > 0u && dot_r > th) ? 1 : ((cnt_r > 0u && dot_r < -th) ? -1 : 0);
}

static void scar_op_als_a_cols_worker(size_t stripe_idx, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    uint32_t c0 = (uint32_t)(stripe_idx << 6);
    if (c0 >= ctx->cols) return;
    uint32_t c1 = (c0 + 64u <= ctx->cols) ? (c0 + 64u) : ctx->cols;
    for (uint32_t c = c0; c < c1; ++c) {
        int32_t a_old = (int32_t)ctx->a_vec_ro[c];
        double dot_c = 0.0;
        uint32_t cnt_c = 0u;
        for (uint32_t r = 0u; r < ctx->rows; ++r) {
            int32_t bv = (int32_t)ctx->b_try_ro[r];
            size_t idx = (size_t)r * (size_t)ctx->cols + (size_t)c;
            if (bv == 0 || !scar_op_nz_is_active(ctx->nz_mask_opt, ctx->x_fit, idx)) continue;
            double rw = (double)ctx->r_cur[idx] + ctx->gj_old * (double)((int32_t)ctx->b_vec_ro[r] * a_old);
            dot_c += rw * (double)bv;
            ++cnt_c;
        }
        double th = 0.5 * ctx->gj_old * (double)cnt_c;
        ctx->a_try_mut[c] = (cnt_c > 0u && dot_c > th) ? 1 : ((cnt_c > 0u && dot_c < -th) ? -1 : 0);
    }
}

static void scar_op_als_commit_rows_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    int32_t b_old = (int32_t)ctx->b_vec_ro[r_sz];
    int32_t b_new = (int32_t)ctx->b_try_ro[r_sz];
    if (b_old == 0 && b_new == 0) return;
    uint32_t cols = ctx->cols;
    size_t roff = r_sz * (size_t)cols;
    for (uint32_t c = 0u; c < cols; ++c) {
        if (!scar_op_nz_is_active(ctx->nz_mask_opt, ctx->x_fit, roff + (size_t)c)) continue;
        int32_t p_old = b_old * (int32_t)ctx->a_vec_ro[c];
        int32_t p_new = b_new * (int32_t)ctx->a_try_ro[c];
        if (p_old == 0 && p_new == 0) continue;
        ctx->r_cur_mut[roff + (size_t)c] = scar_clamp_f64_to_f32(
            (double)ctx->r_cur_mut[roff + (size_t)c] +
            ctx->gj_old * (double)p_old -
            (double)ctx->gj_new * (double)p_new
        );
    }
}

static void scar_op_final_res_rows_worker(size_t r_sz, size_t total, void* user_ctx) {
    (void)total;
    ScarOpExtractMtCtx* ctx = (ScarOpExtractMtCtx*)user_ctx;
    uint32_t r = (uint32_t)r_sz;
    uint32_t cols = ctx->cols;
    size_t roff = (size_t)r * (size_t)cols;
    for (uint32_t c0 = 0u; c0 < cols; c0 += 64u) {
        uint32_t tile = (c0 + 64u <= cols) ? 64u : (cols - c0);
        double acc[64];
        memset(acc, 0, (size_t)tile * sizeof(double));
        for (uint32_t k = 0u; k < ctx->eff_rank; ++k) {
            int32_t bv = (int32_t)ctx->b_kept[(size_t)k * (size_t)ctx->rows + (size_t)r];
            if (bv == 0) continue;
            double bg = (double)bv * (double)ctx->gamma_kept[k];
            const int8_t* ak = ctx->a_kept + (size_t)k * (size_t)cols + c0;
            for (uint32_t j = 0u; j < tile; ++j) {
                if (ak[j] != 0) acc[j] += bg * (double)ak[j];
            }
        }
        for (uint32_t j = 0u; j < tile; ++j) {
            size_t idx = roff + (size_t)(c0 + j);
            ctx->out_residual_mut[idx] = (scar_op_nz_is_active(ctx->nz_mask_opt, ctx->x_fit, idx) &&
                                          scar_isfinite_f32(ctx->x_res_src[idx]))
                ? scar_clamp_f64_to_f32((double)ctx->x_res_src[idx] - acc[j])
                : 0.0f;
        }
    }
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
        size_t req = 0u;
        if (scar_extract_2d_deflated_scratch_add_bytes(&req, numel, rows, cols, r_cap) != 0 ||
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

    uint32_t eff_rank = 0u;
    double   cur_err  = base_energy;
    const int use_mt  = (numel >= 16384u) ? 1 : 0;
    const size_t col_stripes = ((size_t)cols + 63u) >> 6;
    ScarOpExtractMtCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.r_cur            = r_cur;
    mctx.r_cur_mut        = r_cur;
    mctx.x_fit            = x_fit;
    mctx.x_res_src        = x_res_src;
    mctx.nz_mask_opt      = nz_mask_opt;
    mctx.v_f32            = v_f32;
    mctx.v_f32_mut        = v_f32;
    mctx.u_vec_ro         = u_vec;
    mctx.u_vec_mut        = u_vec;
    mctx.a_kept           = a_kept;
    mctx.b_kept           = b_kept;
    mctx.gamma_kept       = gamma_kept;
    mctx.b_try_mut        = b_try;
    mctx.a_try_mut        = a_try;
    mctx.b_try_ro         = b_try;
    mctx.a_try_ro         = a_try;
    mctx.out_residual_mut = out_residual_opt;
    mctx.rows             = rows;
    mctx.cols             = cols;

    for (uint32_t k = 0u; k < r_cap; ++k) {
        if (cur_err <= 1e-24) break;
        if (!scar_init_harmonic_unit_vec_f64(v_vec, cols, k)) break;

        int valid_sv = 1;
        if (nz_mask_opt == NULL && !has_nonfinite && max_abs_fit <= 1e15f) {
            /* Fast SIMD-assisted power iterations + 16-step 1D vector thresholding + 2-sweep 1D ALS
             * for dense/infilled scientific fields (preserves fine localized modes like LIGO chirps). */
            for (uint32_t c = 0u; c < cols; ++c) v_f32[c] = (float)v_vec[c];
            for (int it = 0; it < 4; ++it) {
                scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_dot_rows_worker, &mctx);
                double u_n2 = 0.0;
                for (uint32_t r = 0u; r < rows; ++r) u_n2 += u_vec[r] * u_vec[r];
                double inv_un = scar_safe_inv_sqrt_f64(u_n2, 1e-24, 1);
                if (inv_un == 0.0) { valid_sv = 0; break; }
                for (uint32_t r = 0u; r < rows; ++r) u_vec[r] *= inv_un;

                mctx.use_i8_weights = 0;
                scar_parallel_chunks_run(col_stripes, use_mt ? 4u : SIZE_MAX, scar_op_axpy_cols_worker, &mctx);
                double v_n2 = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    double vc = scar_isfinite_f32(v_f32[c]) ? (double)v_f32[c] : 0.0;
                    v_vec[c] = vc;
                    v_n2 += vc * vc;
                }
                double inv_vn = scar_safe_inv_sqrt_f64(v_n2, 1e-24, 1);
                if (inv_vn == 0.0) { valid_sv = 0; break; }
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
                scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_dot_rows_worker, &mctx);
                if (!scar_quantize_vec_ternary_16step_f64(u_vec, rows, b_best, &nnz_b)) { nnz_b = 0u; break; }
                mctx.use_i8_weights = 1;
                mctx.b_vec_ro = b_best;
                scar_parallel_chunks_run(col_stripes, use_mt ? 4u : SIZE_MAX, scar_op_axpy_cols_worker, &mctx);
                for (uint32_t c = 0u; c < cols; ++c) v_vec[c] = scar_isfinite_f32(v_f32[c]) ? (double)v_f32[c] : 0.0;
                if (!scar_quantize_vec_ternary_16step_f64(v_vec, cols, a_best, &nnz_a)) { nnz_a = 0u; break; }
            }
            if (nnz_a == 0u || nnz_b == 0u) break;

            for (uint32_t c = 0u; c < cols; ++c) v_f32[c] = (float)a_best[c];
            double d_rs = 0.0;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (b_best[r] != 0) {
                    float d = scar_simd_dot_f32(r_cur + (size_t)r * (size_t)cols, v_f32, (int)cols);
                    if (scar_isfinite_f32(d)) d_rs += (double)b_best[r] * (double)d;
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

            mctx.b_vec_ro = b_best;
            mctx.g_k      = g_k;
            scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_deflate_rows_worker, &mctx);
            continue;
        }

        if (!scar_power_iter_2d_dominant_vec_f64(r_cur, rows, cols, 6, u_vec, v_vec)) break;

        double max_u = 0.0, max_v = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) { double au = fabs(u_vec[r]); if (au > max_u) max_u = au; }
        for (uint32_t c = 0u; c < cols; ++c) { double av = fabs(v_vec[c]); if (av > max_v) max_v = av; }
        if (max_u <= 1e-12 || max_v <= 1e-12) break;

        double best_gain = 0.0;
        double best_g_d  = 0.0;
        int found_best = 0;
        for (int ti = 0; ti < 5; ++ti) {
            double thu = kScarTernaryGridThresh[ti] * max_u;
            if (scar_threshold_vec_ternary_i8(u_vec, rows, thu, b_try) == 0u) continue;

            for (int tj = 0; tj < 5; ++tj) {
                double thv = kScarTernaryGridThresh[tj] * max_v;
                if (scar_threshold_vec_ternary_i8(v_vec, cols, thv, a_try) == 0u) continue;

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
                mctx.a_vec_ro = aj;
                mctx.b_vec_ro = bj;
                mctx.gj_old   = gj_old;
                scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_als_b_rows_worker, &mctx);
                size_t nnz_b = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    if (b_try[r] != 0) ++nnz_b;
                }
                if (nnz_b == 0u) continue;

                /* Update a_try given (b_try, gj_old) against R_without_j */
                scar_parallel_chunks_run(col_stripes, use_mt ? 4u : SIZE_MAX, scar_op_als_a_cols_worker, &mctx);
                size_t nnz_a = 0u;
                for (uint32_t c = 0u; c < cols; ++c) {
                    if (a_try[c] != 0) ++nnz_a;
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
                    mctx.gj_new = gj_new;
                    scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_als_commit_rows_worker, &mctx);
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
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            out_gamma_ranks[k] = gamma_kept[k];
        }
        scar_pack_2d_ta_tb_2bit_from_signs(a_kept, b_kept, rows, cols, eff_rank, out_ta_2bit, out_tb_2bit);
        if (out_residual_opt != NULL) {
            /* Recompute exact residual from x_res_src and final compacted/sorted factors (zero drift) */
            mctx.eff_rank = eff_rank;
            scar_parallel_chunks_run((size_t)rows, use_mt ? 32u : SIZE_MAX, scar_op_final_res_rows_worker, &mctx);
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

void scar_eval_2d_ternary_scar_slice_ranks_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    const uint8_t* gamma_ranks_bytes,
    uint32_t row_idx,
    uint32_t col_start,
    uint32_t slice_len,
    uint32_t cols,
    uint32_t eff_rank,
    float* out_slice_f32
) {
    if (out_slice_f32 == NULL || slice_len == 0u) {
        return;
    }
    memset(out_slice_f32, 0, (size_t)slice_len * sizeof(float));
    if (eff_rank == 0u || ta_2bit == NULL || tb_2bit == NULL || gamma_ranks_bytes == NULL || col_start >= cols) {
        return;
    }
    uint32_t valid = (slice_len <= cols - col_start) ? slice_len : (cols - col_start);
    if (valid == 0u) {
        return;
    }

    int any_hi = 0;
    double sum_abs_g = 0.0;
    for (uint32_t k = 0u; k < eff_rank; ++k) {
        float gk = scar_ld_f32(gamma_ranks_bytes + (size_t)k * sizeof(float));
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
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            float gk = scar_ld_f32(gamma_ranks_bytes + (size_t)k * sizeof(float));
            float w = bv * gk;
            if (w == 0.0f) continue;
            const uint8_t* ta_row = ta_2bit + (size_t)k * (size_t)ta_row_b;
            if ((col_start & 3u) == 0u) {
                scar_simd_add_scaled_ternary_row_f32(w, ta_row + (col_start >> 2), valid, out_slice_f32);
            } else {
                for (uint32_t j = 0u; j < valid; ++j) {
                    float av = scar_unpack_ternary_elem(ta_row, (size_t)(col_start + j));
                    if (av != 0.0f) out_slice_f32[j] += w * av;
                }
            }
        }
        return;
    }
    for (uint32_t j = 0u; j < valid; ++j) {
        double acc = 0.0;
        uint32_t c = col_start + j;
        for (uint32_t k = 0u; k < eff_rank; ++k) {
            float bv = scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0f) continue;
            float gk = scar_sanitize_f32(scar_ld_f32(gamma_ranks_bytes + (size_t)k * sizeof(float)));
            if (gk == 0.0f) continue;
            float av = scar_unpack_ternary_elem(ta_2bit + (size_t)k * (size_t)ta_row_b, (size_t)c);
            if (av != 0.0f) acc += (double)(bv * av) * (double)gk;
        }
        out_slice_f32[j] = (acc == 0.0) ? 0.0f : scar_clamp_f64_to_f32(acc);
    }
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
    scar_eval_2d_ternary_scar_slice_ranks_f32(
        ta_2bit, tb_2bit, (const uint8_t*)gamma_ranks,
        row_idx, 0u, cols, cols, eff_rank, out_row_f32
    );
}

/* ============================================================================
 * 4. Single-Source O(1) ScarBusStateO1 Arena Layout (CPU / Metal / CUDA)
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
 * 5. Canonical In-Place FP64 SPD Cholesky Linear Solver (A x = b)
 * ============================================================================ */

int scar_spd_cholesky_factor_f64(
    double* a_mat,
    uint32_t n,
    double diag_floor_abs,
    int clamp_floor
) {
    if (n == 0u || a_mat == NULL || !scar_isfinite_f64(diag_floor_abs) || diag_floor_abs <= 0.0) {
        return -1;
    }
    const size_t ns = (size_t)n;
    if (ns > SIZE_MAX / ns) {
        return -1;
    }
    const double clamp_sqrt = sqrt(diag_floor_abs);
    for (size_t i = 0u; i < ns; ++i) {
        for (size_t j = 0u; j <= i; ++j) {
            double sum = a_mat[i * ns + j];
            if (!scar_isfinite_f64(sum)) {
                return -1;
            }
            for (size_t k = 0u; k < j; ++k) {
                sum -= a_mat[i * ns + k] * a_mat[j * ns + k];
            }
            if (i == j) {
                if (!scar_isfinite_f64(sum)) {
                    return -1;
                }
                if (!(sum > diag_floor_abs)) {
                    if (!clamp_floor) {
                        return -1;
                    }
                    a_mat[i * ns + i] = clamp_sqrt;
                } else {
                    a_mat[i * ns + i] = sqrt(sum);
                }
            } else {
                double v = sum / a_mat[j * ns + j];
                if (!scar_isfinite_f64(v)) {
                    return -1;
                }
                a_mat[i * ns + j] = v;
            }
        }
    }
    return 0;
}

int scar_spd_cholesky_solve_from_L_f64(
    const double* L_mat,
    const double* b_rhs,
    double* x_out,
    uint32_t n
) {
    if (n == 0u || L_mat == NULL || b_rhs == NULL || x_out == NULL) {
        return -1;
    }
    const size_t ns = (size_t)n;
    if (ns > SIZE_MAX / ns) {
        return -1;
    }
    for (size_t i = 0u; i < ns; ++i) {
        double s = b_rhs[i];
        if (!scar_isfinite_f64(s)) {
            return -1;
        }
        for (size_t k = 0u; k < i; ++k) {
            s -= L_mat[i * ns + k] * x_out[k];
        }
        double diag = L_mat[i * ns + i];
        if (!scar_isfinite_f64(diag) || !(diag > 0.0)) {
            return -1;
        }
        double y = s / diag;
        if (!scar_isfinite_f64(y)) {
            return -1;
        }
        x_out[i] = y;
    }
    for (size_t ii = ns; ii > 0u; --ii) {
        size_t i = ii - 1u;
        double s = x_out[i];
        for (size_t k = i + 1u; k < ns; ++k) {
            s -= L_mat[k * ns + i] * x_out[k];
        }
        double x = s / L_mat[i * ns + i];
        if (!scar_isfinite_f64(x)) {
            return -1;
        }
        x_out[i] = x;
    }
    return 0;
}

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
        if (!scar_isfinite_f64(b_rhs[i])) {
            return -1;
        }
        double di = a_mat[i * ns + i];
        if (!scar_isfinite_f64(di) || !(di > 0.0)) {
            return -1;
        }
        if (di > max_diag) {
            max_diag = di;
        }
        for (size_t j = 0u; j < i; ++j) {
            if (!scar_isfinite_f64(a_mat[i * ns + j])) {
                return -1;
            }
        }
    }

    const double diag_floor = fmax(DBL_MIN, 1e-12 * max_diag);
    if (scar_spd_cholesky_factor_f64(a_mat, n, diag_floor, 0) != 0) {
        return -1;
    }
    return scar_spd_cholesky_solve_from_L_f64(a_mat, b_rhs, x_out, n);
}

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
 * 7. Single-Source .sfield.scar v9 Config + Core F32 Extractor (P0-02),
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
 * 8. Shared Monotonic Timing, Grow Labels, v9 Header Peek, Path Aliasing & Atomic File
 * ============================================================================ */

double scar_monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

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

int scar_cli_check_output_regular_or_enoent(
    const char* prog_tag,
    const char* flag_name,
    const char* out_path
) {
    const char* tag  = (prog_tag != NULL) ? prog_tag : "Error:";
    const char* flag = (flag_name != NULL) ? flag_name : "output";
    if (out_path == NULL || out_path[0] == '\0') {
        fprintf(stderr, "%s missing output path for %s\n", tag, flag);
        return -1;
    }
    if (scar_dst_path_reject_nonreg(out_path) != 0) {
        int saved_err = errno;
        if (saved_err == EINVAL) {
            fprintf(stderr, "%s %s '%s' exists and is not a regular file\n", tag, flag, out_path);
        } else {
            fprintf(stderr, "%s cannot stat %s '%s' (errno=%d)\n", tag, flag, out_path, saved_err);
        }
        return -1;
    }
    return 0;
}

int scar_cli_check_path_aliasing(
    const char* prog_tag,
    const char* const* out_names,
    const char* const* out_paths,
    size_t n_out,
    const char* const* in_names,
    const char* const* in_paths,
    size_t n_in
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    for (size_t oi = 0u; oi < n_out; ++oi) {
        const char* op = (out_paths != NULL) ? out_paths[oi] : NULL;
        const char* on = (out_names != NULL && out_names[oi] != NULL) ? out_names[oi] : "output";
        if (op == NULL || op[0] == '\0') continue;
        for (size_t oj = oi + 1u; oj < n_out; ++oj) {
            const char* op2 = out_paths[oj];
            const char* on2 = (out_names != NULL && out_names[oj] != NULL) ? out_names[oj] : "output";
            if (op2 == NULL || op2[0] == '\0') continue;
            if (scar_paths_may_alias(op, op2)) {
                fprintf(stderr, "%s output paths %s ('%s') and %s ('%s') must not alias\n",
                        tag, on, op, on2, op2);
                return -1;
            }
        }
        for (size_t ii = 0u; ii < n_in; ++ii) {
            const char* ip = (in_paths != NULL) ? in_paths[ii] : NULL;
            const char* in = (in_names != NULL && in_names[ii] != NULL) ? in_names[ii] : "input";
            if (ip == NULL || ip[0] == '\0') continue;
            if (scar_paths_may_alias(op, ip)) {
                fprintf(stderr, "%s output %s ('%s') must not alias input %s ('%s')\n",
                        tag, on, op, in, ip);
                return -1;
            }
        }
    }
    return 0;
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

int scar_atomic_file_open(ScarAtomicFile* af, const char* dst_path, const char* fdopen_mode) {
    if (af == NULL) return -1;
    memset(af, 0, sizeof(*af));
    if (dst_path == NULL || dst_path[0] == '\0') return -1;
    size_t dlen = strlen(dst_path);
    size_t tcap = 0u;
    if (scar_checked_add_sz(dlen, 64u, &tcap) != 0) return -1;
    char* tbuf = (char*)malloc(tcap);
    if (tbuf == NULL) return -1;
    int fd = scar_open_unique_tmp_fd(dst_path, tbuf, tcap);
    if (fd < 0) {
        free(tbuf);
        return -1;
    }
    FILE* fp = fdopen(fd, (fdopen_mode != NULL && fdopen_mode[0] != '\0') ? fdopen_mode : "wb");
    if (fp == NULL) {
        close(fd);
        unlink(tbuf);
        free(tbuf);
        return -1;
    }
    af->fp       = fp;
    af->tmp_path = tbuf;
    af->dst_path = dst_path;
    return 0;
}

int scar_atomic_file_commit(ScarAtomicFile* af) {
    if (af == NULL || af->fp == NULL || af->tmp_path == NULL || af->dst_path == NULL) {
        if (af != NULL) scar_atomic_file_abort(af);
        return -1;
    }
    int io_err   = ferror(af->fp) ? -1 : 0;
    int flush_rc = (io_err == 0) ? fflush(af->fp) : -1;
    int sync_rc  = (flush_rc == 0) ? fsync(fileno(af->fp)) : -1;
    int close_rc = fclose(af->fp);
    af->fp = NULL;
    int rc = -1;
    if (io_err == 0 && flush_rc == 0 && sync_rc == 0 && close_rc == 0 &&
        rename(af->tmp_path, af->dst_path) == 0) {
        rc = 0;
    } else {
        unlink(af->tmp_path);
    }
    free(af->tmp_path);
    memset(af, 0, sizeof(*af));
    return rc;
}

void scar_atomic_file_abort(ScarAtomicFile* af) {
    if (af == NULL) return;
    if (af->fp != NULL) {
        fclose(af->fp);
        af->fp = NULL;
    }
    if (af->tmp_path != NULL) {
        unlink(af->tmp_path);
        free(af->tmp_path);
        af->tmp_path = NULL;
    }
    af->dst_path = NULL;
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

void scar_block64_nullspace_projector_from_cov_f32(
    const float* cov_blocks,
    uint32_t num_blocks,
    float* out_null_mats
) {
    if (cov_blocks == NULL || out_null_mats == NULL || num_blocks == 0u) return;
    double a_mat[64u * 64u];
    double rhs[64u];
    double sol[64u];

    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const float* cb = cov_blocks + (size_t)b * 4096u;
        float* pb = out_null_mats + (size_t)b * 4096u;

        float amax = 0.0f;
        for (uint32_t i = 0u; i < 4096u; ++i) {
            float v = scar_core_abs_f32(scar_sanitize_f32(cb[i]));
            if (v > amax) amax = v;
        }
        float s1 = 1.0f, s2 = 1.0f, inv_s1 = 1.0f, inv_s2 = 1.0f;
        int e_exp = 0, is_zero = 1;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_zero);
        (void)inv_s1;
        (void)inv_s2;
        (void)e_exp;

        double tr_raw = 0.0;
        for (uint32_t i = 0u; i < 64u; ++i) {
            double di = (double)scar_sanitize_f32(cb[i * 64u + i]);
            if (di > 0.0) tr_raw += di;
        }
        if (is_zero || !(tr_raw > SCAR_V1_NULLSPACE_TRACE_EPS_F64)) {
            memset(pb, 0, sizeof(float) * 4096u);
            for (uint32_t i = 0u; i < 64u; ++i) pb[i * 64u + i] = 1.0f;
            continue;
        }

        double tr_sc = 0.0;
        double amax_sc = 0.0;
        for (uint32_t i = 0u; i < 64u; ++i) {
            for (uint32_t j = 0u; j <= i; ++j) {
                double cij = (double)scar_sanitize_f32(cb[i * 64u + j]) * (double)s1 * (double)s2;
                double cji = (double)scar_sanitize_f32(cb[j * 64u + i]) * (double)s1 * (double)s2;
                double sym = 0.5 * (cij + cji);
                if (i == j) {
                    if (sym < 0.0) sym = 0.0;
                    tr_sc += sym;
                }
                double asym = fabs(sym);
                if (asym > amax_sc) amax_sc = asym;
                a_mat[i * 64u + j] = sym;
                a_mat[j * 64u + i] = sym;
            }
        }

        double lambda_sc = SCAR_V1_NULLSPACE_RIDGE_ALPHA_F64 * (tr_sc / 64.0);
        if (!(lambda_sc > 0.0)) lambda_sc = 1e-6 * ((amax_sc > 0.0) ? amax_sc : 1.0);
        for (uint32_t i = 0u; i < 64u; ++i) {
            a_mat[i * 64u + i] += lambda_sc;
        }

        const double diag_floor = fmax(DBL_MIN, 1e-12 * (amax_sc + lambda_sc));
        if (scar_spd_cholesky_factor_f64(a_mat, 64u, diag_floor, 0) != 0) {
            /* Fallback: diagonal Tikhonov on prescaled positive diagonal */
            memset(pb, 0, sizeof(float) * 4096u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                double di = (double)scar_sanitize_f32(cb[i * 64u + i]) * (double)s1 * (double)s2;
                if (di < 0.0) di = 0.0;
                pb[i * 64u + i] = (float)(lambda_sc / (di + lambda_sc));
            }
            continue;
        }

        for (uint32_t col = 0u; col < 64u; ++col) {
            memset(rhs, 0, sizeof(rhs));
            rhs[col] = lambda_sc;
            if (scar_spd_cholesky_solve_from_L_f64(a_mat, rhs, sol, 64u) != 0) {
                memset(pb, 0, sizeof(float) * 4096u);
                for (uint32_t i = 0u; i < 64u; ++i) pb[i * 64u + i] = 1.0f;
                break;
            }
            for (uint32_t row = 0u; row < 64u; ++row) {
                pb[row * 64u + col] = scar_clamp_f64_to_f32(sol[row]);
            }
        }
    }
}

/* ============================================================================
 * 3. Linear-Time Suffix Automaton O(|corpus| + |gen|) Forensic LCS Detector
 * ============================================================================ */

typedef struct {
    uint32_t to;
    int32_t  next_edge;
    uint8_t  ch;
} ScarSamEdge;

typedef struct {
    uint32_t*    len;
    int32_t*     link;
    int32_t*     head_edge;
    ScarSamEdge* edges;
    uint64_t*    ht_keys;    /* ((uint64_t)state << 9) | ((uint64_t)ch << 1) | 1ULL (0 = empty) */
    uint32_t*    ht_vals;
    size_t       ht_mask;
    uint32_t     num_states;
    uint32_t     num_edges;
    int32_t      last;
} ScarSuffixAutomaton;

static inline size_t scar_sam_hash(uint64_t key, size_t mask) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 33;
    return (size_t)h & mask;
}

static inline int32_t scar_sam_get_edge(const ScarSuffixAutomaton* sam, uint32_t st, uint8_t ch) {
    uint64_t key = ((uint64_t)st << 9) | ((uint64_t)ch << 1) | 1ULL;
    size_t slot = scar_sam_hash(key, sam->ht_mask);
    for (;;) {
        uint64_t k = sam->ht_keys[slot];
        if (k == key) {
            return (int32_t)sam->ht_vals[slot];
        }
        if (k == 0ULL) {
            return -1;
        }
        slot = (slot + 1u) & sam->ht_mask;
    }
}

static inline void scar_sam_set_edge(ScarSuffixAutomaton* sam, uint32_t st, uint8_t ch, uint32_t target) {
    uint64_t key = ((uint64_t)st << 9) | ((uint64_t)ch << 1) | 1ULL;
    size_t slot = scar_sam_hash(key, sam->ht_mask);
    for (;;) {
        uint64_t k = sam->ht_keys[slot];
        if (k == key) {
            sam->ht_vals[slot] = target;
            /* Also update linked list entry for state st */
            for (int32_t e = sam->head_edge[st]; e >= 0; e = sam->edges[e].next_edge) {
                if (sam->edges[e].ch == ch) {
                    sam->edges[e].to = target;
                    break;
                }
            }
            return;
        }
        if (k == 0ULL) {
            sam->ht_keys[slot] = key;
            sam->ht_vals[slot] = target;
            uint32_t e_idx = sam->num_edges++;
            sam->edges[e_idx].to = target;
            sam->edges[e_idx].ch = ch;
            sam->edges[e_idx].next_edge = sam->head_edge[st];
            sam->head_edge[st] = (int32_t)e_idx;
            return;
        }
        slot = (slot + 1u) & sam->ht_mask;
    }
}

static void scar_sam_extend(ScarSuffixAutomaton* sam, uint8_t c) {
    uint32_t cur = sam->num_states++;
    sam->len[cur] = sam->len[sam->last] + 1u;
    sam->head_edge[cur] = -1;

    int32_t p = sam->last;
    while (p >= 0 && scar_sam_get_edge(sam, (uint32_t)p, c) < 0) {
        scar_sam_set_edge(sam, (uint32_t)p, c, cur);
        p = sam->link[p];
    }
    if (p < 0) {
        sam->link[cur] = 0;
    } else {
        uint32_t q = (uint32_t)scar_sam_get_edge(sam, (uint32_t)p, c);
        if (sam->len[p] + 1u == sam->len[q]) {
            sam->link[cur] = (int32_t)q;
        } else {
            uint32_t clone = sam->num_states++;
            sam->len[clone] = sam->len[p] + 1u;
            sam->link[clone] = sam->link[q];
            sam->head_edge[clone] = -1;
            for (int32_t e = sam->head_edge[q]; e >= 0; e = sam->edges[e].next_edge) {
                scar_sam_set_edge(sam, clone, sam->edges[e].ch, sam->edges[e].to);
            }
            while (p >= 0 && scar_sam_get_edge(sam, (uint32_t)p, c) == (int32_t)q) {
                scar_sam_set_edge(sam, (uint32_t)p, c, clone);
                p = sam->link[p];
            }
            sam->link[q] = (int32_t)clone;
            sam->link[cur] = (int32_t)clone;
        }
    }
    sam->last = (int32_t)cur;
}

uint32_t scar_forensic_longest_common_substring_c99(
    const uint8_t* generated,
    size_t gen_len,
    const uint8_t* corpus,
    size_t corpus_len
) {
    if (generated == NULL || corpus == NULL || gen_len == 0u || corpus_len == 0u) {
        return 0u;
    }

    /* Build SAM on the shorter sequence and stream the longer sequence in O(1) extra space! */
    const uint8_t* s_build = (gen_len <= corpus_len) ? generated : corpus;
    size_t n_build = (gen_len <= corpus_len) ? gen_len : corpus_len;
    const uint8_t* s_query = (gen_len <= corpus_len) ? corpus : generated;
    size_t n_query = (gen_len <= corpus_len) ? corpus_len : gen_len;

    if (n_build > 0x1FFFFFFFULL) {
        n_build = 0x1FFFFFFFULL;
    }

    size_t max_states = 2u * n_build + 2u;
    size_t max_edges  = 3u * n_build + 8u;
    if (max_edges > SIZE_MAX / 2u) {
        return 0u;
    }
    size_t ht_cap = 16u;
    while (ht_cap < max_edges * 2u) {
        if (ht_cap > SIZE_MAX / 2u) {
            return 0u;
        }
        ht_cap <<= 1;
    }

    ScarSuffixAutomaton sam;
    memset(&sam, 0, sizeof(sam));
    sam.len       = (uint32_t*)malloc(max_states * sizeof(uint32_t));
    sam.link      = (int32_t*)malloc(max_states * sizeof(int32_t));
    sam.head_edge = (int32_t*)malloc(max_states * sizeof(int32_t));
    sam.edges     = (ScarSamEdge*)malloc(max_edges * sizeof(ScarSamEdge));
    sam.ht_keys   = (uint64_t*)calloc(ht_cap, sizeof(uint64_t));
    sam.ht_vals   = (uint32_t*)malloc(ht_cap * sizeof(uint32_t));
    sam.ht_mask   = ht_cap - 1u;

    if (!sam.len || !sam.link || !sam.head_edge || !sam.edges || !sam.ht_keys || !sam.ht_vals) {
        free(sam.len); free(sam.link); free(sam.head_edge);
        free(sam.edges); free(sam.ht_keys); free(sam.ht_vals);
        return 0u;
    }

    sam.num_states = 1u;
    sam.num_edges = 0u;
    sam.len[0] = 0u;
    sam.link[0] = -1;
    sam.head_edge[0] = -1;
    sam.last = 0;

    for (size_t i = 0; i < n_build; ++i) {
        scar_sam_extend(&sam, s_build[i]);
    }

    uint32_t v = 0u;
    uint32_t cur_l = 0u;
    uint32_t best_l = 0u;
    for (size_t i = 0; i < n_query; ++i) {
        uint8_t c = s_query[i];
        int32_t nxt = scar_sam_get_edge(&sam, v, c);
        while (v != 0u && nxt < 0) {
            v = (uint32_t)sam.link[v];
            cur_l = sam.len[v];
            nxt = scar_sam_get_edge(&sam, v, c);
        }
        if (nxt >= 0) {
            v = (uint32_t)nxt;
            ++cur_l;
        }
        if (cur_l > best_l) {
            best_l = cur_l;
        }
    }

    free(sam.len);
    free(sam.link);
    free(sam.head_edge);
    free(sam.edges);
    free(sam.ht_keys);
    free(sam.ht_vals);
    return best_l;
}

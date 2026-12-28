/*
 * native/src/c99/scar_operator_core.c
 *
 * Canonical Single-Source DRY Core Implementation (libscar_core — 0 Titan symbols):
 *   1. Multi-core chunk dispatcher & strict 2-bit ternary / E8-MS code validators
 *   2. Deterministic Zero-Gaussian 2D equilibrated ternary scar factorizer & row evaluator
 *   3. In-place FP64 SPD Cholesky solver, Block-64 Kalman V1 nullspace projector,
 *      monotonic clock, CLI path aliasing / atomic file helpers & Suffix Automaton LCS
 *   (Titan .sfield.scar v9, ScarBusStateO1, MoS, Ghost-Jump & Frontend ops live in scar_titan_ops.c.)
 */

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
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
 * 2. Canonical E8-MultiShell Code Validator (shared by Codec & Titan)
 * ============================================================================ */

int scar_e8_ms_validate_codes_le240(const uint8_t* codes, uint64_t n_bytes) {
    if (codes == NULL && n_bytes > 0ULL) return -1;
    for (uint64_t i = 0ULL; i < n_bytes; ++i) {
        if (codes[i] > 240u) {
            return -1;
        }
    }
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
 * 4. Canonical In-Place FP64 SPD Cholesky Linear Solver (A x = b)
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

/* ============================================================================
 * 5. Shared Monotonic Timing, Path Aliasing & Atomic File Helpers
 * ============================================================================ */

double scar_monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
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
 * 6. Linear-Time Suffix Automaton O(|corpus| + |gen|) Forensic LCS Detector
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

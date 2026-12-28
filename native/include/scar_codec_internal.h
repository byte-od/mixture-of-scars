/*
 * native/include/scar_codec_internal.h
 *
 * Single-Source Internal C ABI Prototypes for libscar_codec
 * Shared across C99/C11, Apple Metal host (.mm), NVIDIA CUDA host (.cu), and CLIs.
 * Eliminates loose per-file `extern` declarations across native/.
 */

#ifndef SCAR_CODEC_INTERNAL_H
#define SCAR_CODEC_INTERNAL_H

#include "scar_model_layout.h"
#include "scar_operator_core.h"
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 0. Alignment-Safe Load/Store, Overflow-Safe Size/Arena & Shared Micro-Helpers
 * ============================================================================ */

#ifndef SCAR_NOINLINE
#if defined(__GNUC__) || defined(__clang__)
#define SCAR_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define SCAR_NOINLINE __declspec(noinline)
#else
#define SCAR_NOINLINE
#endif
#endif

static inline int scar_checked_add_sz(size_t a, size_t b, size_t* out) {
    if (out == NULL) return -1;
    if (b > SIZE_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static inline int scar_checked_add_u64(uint64_t* acc, uint64_t v) {
    if (acc == NULL || v > UINT64_MAX - *acc) return -1;
    *acc += v;
    return 0;
}

static inline int scar_checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (out == NULL) return -1;
    if (a != 0ULL && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline int scar_checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) {
    uint64_t t = 0ULL;
    if (scar_checked_mul_u64(a, b, &t) != 0) return -1;
    return scar_checked_mul_u64(t, c, out);
}

static inline int scar_checked_align_pow2_u64(uint64_t n, uint64_t align_pow2, uint64_t* out) {
    if (out == NULL || align_pow2 == 0ULL || (align_pow2 & (align_pow2 - 1ULL)) != 0ULL) return -1;
    uint64_t mask = align_pow2 - 1ULL;
    if (n > UINT64_MAX - mask) return -1;
    *out = (n + mask) & ~mask;
    return 0;
}

static inline int scar_u64_fits_size_t(uint64_t v) {
#if SIZE_MAX < UINT64_MAX
    return (v <= (uint64_t)SIZE_MAX) ? 1 : 0;
#else
    (void)v;
    return 1;
#endif
}

static inline int scar_range_in_bounds_u64(uint64_t off, uint64_t len, uint64_t file_len) {
    return (off <= file_len && len <= (file_len - off)) ? 1 : 0;
}

/* Single-source FNV-1a 64-bit + splitmix64 byte-slice hash (triple-safe for (tokens, route_ids, route_tags) keys) */
static inline uint64_t scar_hash_bytes_fnv1a64_triple(
    const uint8_t* a,
    size_t alen,
    const uint8_t* b,
    size_t blen,
    const uint8_t* c,
    size_t clen
) {
    uint64_t h = 0xCBF29CE484222325ULL;
    if (a != NULL) {
        for (size_t i = 0u; i < alen; ++i) {
            h ^= (uint64_t)a[i];
            h *= 0x100000001B3ULL;
        }
    }
    if (b != NULL) {
        for (size_t i = 0u; i < blen; ++i) {
            h ^= (uint64_t)b[i];
            h *= 0x100000001B3ULL;
        }
    }
    if (c != NULL) {
        for (size_t i = 0u; i < clen; ++i) {
            h ^= (uint64_t)c[i];
            h *= 0x100000001B3ULL;
        }
    }
    return scar_core_splitmix64(h);
}

static inline uint64_t scar_hash_bytes_fnv1a64(const uint8_t* p, size_t len) {
    return scar_hash_bytes_fnv1a64_triple(p, len, NULL, 0u, NULL, 0u);
}

/* Wave 2D-2 DRY: Deterministic non-zero 32-bit FNV1a tag for ArtifactRing file/path superseding. */
static inline uint32_t scar_hash_bytes_fnv1a32_nonzero(const uint8_t* p, size_t len) {
    if (p == NULL || len == 0u) return 0u;
    uint64_t h = scar_hash_bytes_fnv1a64(p, len);
    uint32_t t = (uint32_t)(h ^ (h >> 32));
    return (t != 0u) ? t : 1u;
}

static inline int scar_checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (out == NULL) return -1;
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline int scar_checked_mul3_sz(size_t a, size_t b, size_t c, size_t* out) {
    size_t ab = 0u;
    if (scar_checked_mul_sz(a, b, &ab) != 0) return -1;
    return scar_checked_mul_sz(ab, c, out);
}

#ifndef SCAR_ALIGN32
#if defined(__cplusplus)
#define SCAR_ALIGN32 alignas(32)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SCAR_ALIGN32 _Alignas(32)
#elif defined(__GNUC__) || defined(__clang__)
#define SCAR_ALIGN32 __attribute__((aligned(32)))
#else
#define SCAR_ALIGN32
#endif
#endif

static inline int scar_checked_align_pow2_sz(size_t n, size_t align_pow2, size_t* out) {
    if (out == NULL || align_pow2 == 0u || (align_pow2 & (align_pow2 - 1u)) != 0u) return -1;
    size_t mask = align_pow2 - 1u;
    size_t tmp = 0u;
    if (scar_checked_add_sz(n, mask, &tmp) != 0) return -1;
    *out = tmp & ~mask;
    return 0;
}

static inline int scar_checked_add_align64(size_t* cur_io, size_t bytes, size_t* out_off) {
    if (cur_io == NULL) return -1;
    size_t al = 64u;
    if (bytes > 0u && scar_checked_align_pow2_sz(bytes, 64u, &al) != 0) return -1;
    if (al > SIZE_MAX - *cur_io) return -1;
    if (out_off != NULL) *out_off = *cur_io;
    *cur_io += al;
    return 0;
}

/* Overflow-safe page-aligned heap allocator (exact page multiple, safe for Metal bytesNoCopy; free() with free()) */
void* scar_aligned_alloc_page(size_t byte_len);

static inline int scar_arena_has_room(const ScarScratchArena* arena, size_t need) {
    if (arena == NULL || arena->base == NULL) return 0;
    size_t aoff = 0u;
    if (scar_checked_align_pow2_sz(arena->used, 64u, &aoff) != 0) return 0;
    return (aoff <= arena->cap && (arena->cap - aoff) >= need) ? 1 : 0;
}

static inline uint16_t scar_ld_u16(const void* p) {
    uint16_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int16_t scar_ld_i16(const void* p) {
    int16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t scar_ld_u32(const void* p) {
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t scar_ld_u64(const void* p) {
    uint64_t v = 0ULL;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float scar_ld_f32(const void* p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void scar_st_u16(void* p, uint16_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void scar_st_u32(void* p, uint32_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void scar_st_u64(void* p, uint64_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void scar_st_f32(void* p, float v) {
    memcpy(p, &v, sizeof(v));
}

static inline uint16_t scar_ld_be16(const uint8_t* p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline int16_t scar_ld_be_i16(const uint8_t* p) {
    uint16_t u = scar_ld_be16(p);
    int16_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint32_t scar_ld_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline int32_t scar_ld_be_i32(const uint8_t* p) {
    uint32_t u = scar_ld_be32(p);
    int32_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint64_t scar_ld_be64(const uint8_t* p) {
    return ((uint64_t)scar_ld_be32(p) << 32) | (uint64_t)scar_ld_be32(p + 4u);
}

static inline int64_t scar_ld_be_i64(const uint8_t* p) {
    uint64_t u = scar_ld_be64(p);
    int64_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint16_t scar_ld_le16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline int16_t scar_ld_le_i16(const uint8_t* p) {
    uint16_t u = scar_ld_le16(p);
    int16_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint32_t scar_ld_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline int32_t scar_ld_le_i32(const uint8_t* p) {
    uint32_t u = scar_ld_le32(p);
    int32_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint64_t scar_ld_le64(const uint8_t* p) {
    return (uint64_t)scar_ld_le32(p) | ((uint64_t)scar_ld_le32(p + 4u) << 32);
}

static inline int64_t scar_ld_le_i64(const uint8_t* p) {
    uint64_t u = scar_ld_le64(p);
    int64_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline void scar_st_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8)  & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static inline void scar_st_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void scar_st_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8)  & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void scar_st_le64(uint8_t* p, uint64_t v) {
    for (unsigned i = 0u; i < 8u; ++i) {
        p[i] = (uint8_t)((v >> (i * 8u)) & 0xFFULL);
    }
}

/* Single-source POSIX read/pread/write chunk ceiling (256 MiB: avoids macOS Darwin EINVAL on >= 2 GiB I/O while keeping
 * <= 256 MiB LayerMoESlab F_NOCACHE prefetches in 1 contiguous NVMe DMA syscall). */
#define SCAR_POSIX_IO_MAX_CHUNK ((size_t)1u << 28)

static inline void scar_pack_f32_to_le16_finite_bytes(const float* src, size_t count, uint8_t* dst) {
    for (size_t i = 0u; i < count; ++i) {
        scar_st_le16(dst + i * 2u, (uint16_t)scar_core_f32_to_f16_finite_bits(src[i]));
    }
}

static inline void scar_unpack_le16_to_f32(const uint8_t* src, size_t count, float* dst) {
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = scar_f16_bits_to_f32(scar_ld_le16(src + i * 2u));
    }
}

static inline void scar_unpack_le16_to_f32_sanitized(const uint8_t* src, size_t count, float* dst) {
    for (size_t i = 0u; i < count; ++i) {
        dst[i] = scar_core_f16_bits_to_f32_finite((uint32_t)scar_ld_le16(src + i * 2u));
    }
}

static inline void scar_pack_f32_to_le32_sanitized_bytes(const float* src, size_t count, uint8_t* dst) {
    for (size_t i = 0u; i < count; ++i) {
        scar_st_le32(dst + i * 4u, scar_f32_to_bits(scar_core_sanitize_f32(src[i])));
    }
}

/* ============================================================================
 * Single-Source POPCNT Sparse Bitmask Primitives (shared by SC2DSCAR v2 & SCARNDv1)
 * ============================================================================ */

static inline uint64_t scar_popcnt_prefix_lookup(
    const uint8_t* dir_u64,
    const uint8_t* prefix_u32,
    const uint8_t* words_u64,
    uint32_t dir_words,
    uint32_t active_cnt,
    uint32_t blk_idx
) {
    if (dir_u64 == NULL || prefix_u32 == NULL || words_u64 == NULL || active_cnt == 0u) {
        return 0ULL;
    }
    uint32_t w = blk_idx >> 6;
    if (w >= dir_words) return 0ULL;
    uint64_t slot = 0ULL;
    if (!scar_core_popcnt_dir_slot_u64(
            scar_ld_u64(dir_u64 + (size_t)w * 8u),
            scar_ld_u32(prefix_u32 + (size_t)w * 4u),
            blk_idx & 63u, active_cnt, &slot)) {
        return 0ULL;
    }
    return scar_ld_u64(words_u64 + (size_t)slot * 8u);
}

static inline size_t scar_popcnt_reserve_section(
    size_t* off_io,
    uint32_t dir_words,
    uint32_t active_blocks
) {
    if (active_blocks == 0u) return 0u;
    size_t sec_off = *off_io;
    *off_io += (size_t)SCAR_ALIGN64_U64(scar_popcnt_section_bytes_u64(dir_words, active_blocks));
    return sec_off;
}

static inline void scar_popcnt_write_section(
    uint8_t* sec_dst,
    const uint64_t* block_words,
    uint32_t num_blocks,
    uint32_t dir_words,
    uint32_t active_cnt
) {
    scar_st_u32(sec_dst + 0u, active_cnt);
    scar_st_u32(sec_dst + 4u, dir_words);
    uint8_t* p_dir = sec_dst + 8u;
    uint8_t* p_wds = p_dir + (size_t)dir_words * 8u;
    uint8_t* p_prf = p_wds + (size_t)active_cnt * 8u;
    uint32_t running = 0u;
    for (uint32_t w = 0u; w < dir_words; ++w) {
        scar_st_u32(p_prf + (size_t)w * 4u, running);
        uint64_t dw = 0ULL;
        for (uint32_t b = 0u; b < 64u; ++b) {
            uint64_t blk64 = ((uint64_t)w << 6) + (uint64_t)b;
            if (blk64 >= (uint64_t)num_blocks) break;
            if (block_words[blk64] != 0ULL) {
                dw |= (1ULL << b);
                scar_st_u64(p_wds + (size_t)running * 8u, block_words[blk64]);
                ++running;
            }
        }
        scar_st_u64(p_dir + (size_t)w * 8u, dw);
    }
}

static inline int scar_popcnt_validate_section(
    const uint8_t* base,
    size_t byte_len,
    uint32_t sec_off,
    uint32_t dir_words,
    uint32_t num_blocks,
    uint32_t* out_active,
    ScarSpan64* spans,
    size_t* n_spans_io
) {
    uint32_t active = 0u;
    uint64_t sec_bytes = 0ULL;
    if (scar_popcnt_validate_header_bounds(base, byte_len, sec_off, dir_words, num_blocks,
                                           &active, &sec_bytes) != 0) {
        return -1;
    }
    if (out_active != NULL) *out_active = active;
    spans[(*n_spans_io)++] = (ScarSpan64){(uint64_t)sec_off, (uint64_t)sec_off + sec_bytes};
    return 0;
}

static inline int scar_popcnt_validate_dir_strict(
    const uint8_t* sec_ptr,
    uint32_t dir_words,
    uint32_t active_cnt,
    uint32_t num_blocks
) {
    const uint8_t* p_dir = sec_ptr + 8u;
    const uint8_t* p_prf = p_dir + (size_t)dir_words * 8u + (size_t)active_cnt * 8u;
    uint64_t running = 0ULL;
    for (uint32_t w = 0u; w < dir_words; ++w) {
        uint32_t stored_pref = scar_ld_u32(p_prf + (size_t)w * 4u);
        if ((uint64_t)stored_pref != running) return -1;
        uint64_t dw = scar_ld_u64(p_dir + (size_t)w * 8u);
        if (w + 1u == dir_words) {
            uint32_t rem = num_blocks & 63u;
            if (rem != 0u) {
                uint64_t valid_mask = (1ULL << rem) - 1ULL;
                if ((dw & ~valid_mask) != 0ULL) return -1;
            }
        }
        running += scar_popcnt_u64(dw);
    }
    return (running == (uint64_t)active_cnt) ? 0 : -1;
}

/* Single-source 64-byte container header CRC32 sealing (payload_crc32 + 60B hdr_crc32 + 64B copy).
 * Fail-closed: ignores invalid pointers or total_len < 64u without OOB reads/writes; safe for in-place/overlapping dst & hdr_64b. */
static inline void scar_seal_header64_crc32(
    uint8_t* dst,
    size_t total_len,
    void* hdr_64b,
    uint32_t* hdr_payload_crc32,
    uint32_t* hdr_crc32
) {
    if (dst == NULL || hdr_64b == NULL || hdr_payload_crc32 == NULL || hdr_crc32 == NULL || total_len < 64u) {
        return;
    }
    *hdr_payload_crc32 = (total_len > 64u) ? scar_crc32_compute(dst + 64u, total_len - 64u, 0u) : 0u;
    *hdr_crc32 = scar_crc32_compute(hdr_64b, 60u, 0u);
    if (dst != (uint8_t*)hdr_64b) {
        memmove(dst, hdr_64b, 64u);
    }
}

/* Single-source causal lookback byte helper across current window + recent_bytes[<=64]:
 * cur_pos >= 0 reads seq[cur_pos]; cur_pos < 0 reads recent_bytes[recent_len + cur_pos], or -1 if OOB. */
static inline int scar_causal_byte_at(
    const uint8_t* recent_bytes,
    uint32_t recent_len,
    const uint8_t* seq,
    int cur_pos
) {
    if (cur_pos >= 0) {
        return (int)seq[cur_pos];
    }
    int hist_idx = (int)recent_len + cur_pos;
    if (recent_bytes != NULL && hist_idx >= 0 && hist_idx < (int)recent_len) {
        return (int)recent_bytes[hist_idx];
    }
    return -1;
}

void* scar_aligned_alloc64(size_t byte_len);
int   scar_cmp_f64_asc(const void* a, const void* b);
double scar_monotonic_seconds(void);
static inline double scar_monotonic_ms(void) {
    return scar_monotonic_seconds() * 1000.0;
}
const char* scar_grow_trigger_str(uint32_t reason, int verbose);
int scar_cli_check_output_regular_or_enoent(
    const char* prog_tag,
    const char* flag_name,
    const char* out_path
);
int scar_cli_check_path_aliasing(
    const char* prog_tag,
    const char* const* out_names,
    const char* const* out_paths,
    size_t n_out,
    const char* const* in_names,
    const char* const* in_paths,
    size_t n_in
);
void scar_canonical_eval_print_summary(const char* tag, const ScarCanonicalEvalReport* rep);

typedef struct {
    FILE*       fp;
    char*       tmp_path;
    const char* dst_path;
} ScarAtomicFile;

int  scar_atomic_file_open(ScarAtomicFile* af, const char* dst_path, const char* fdopen_mode);
int  scar_atomic_file_commit(ScarAtomicFile* af);
void scar_atomic_file_abort(ScarAtomicFile* af);

/* ============================================================================
 * 1. SIMD LUTs, Dot/AXPY, Fast Conway-Sloane E8 & Tall Jacobi-SVD
 * ============================================================================ */

void scar_ensure_global_luts(void);
const float (*scar_get_canonical_e8_lut(void))[8];
const uint16_t* scar_get_canonical_e8h_orbits_u16(void);
const uint16_t* scar_get_canonical_e8h10_orbits_u16(void);

/* Single-source bit-exact 24-op 8-point FWHT for RM(1,3) [8,4,4] antipodal inner search
 * (PERM={7,4,5,2,6,1,0,3} matches scar_core_e8h_hamming84_mask(0..7) with 0 ULP error). */
static inline void scar_e8h_rm13_fwht8_f64(const double z[8], double out_t[8]) {
    double a0 = z[7] + z[4], a1 = z[7] - z[4];
    double a2 = z[5] + z[2], a3 = z[5] - z[2];
    double a4 = z[6] + z[1], a5 = z[6] - z[1];
    double a6 = z[0] + z[3], a7 = z[0] - z[3];
    double b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    double b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    out_t[0] = b0 + b4; out_t[1] = b1 + b5; out_t[2] = b2 + b6; out_t[3] = b3 + b7;
    out_t[4] = b0 - b4; out_t[5] = b1 - b5; out_t[6] = b2 - b6; out_t[7] = b3 - b7;
}
const float (*scar_get_d4_lut256(void))[4];
const float*  scar_get_canonical_signs64(void);
const float (*scar_sci_get_default_d4_lut(void))[4];
const float*  scar_sci_get_default_signs64(void);
float scar_simd_dot_f32(const float* a, const float* b, int n);
void scar_simd_axpy_f32(float alpha, const float* x, float* y, int n);
uint8_t scar_conway_sloane_encode_vec8_fast(const float x_raw[8]);
uint8_t scar_conway_sloane_encode_vec8_ms_fast(const float x_raw[8], uint8_t* out_shell2);
typedef struct {
    SCAR_ALIGN32 float lx[256];
    SCAR_ALIGN32 float ly[256];
    SCAR_ALIGN32 float lz[256];
    SCAR_ALIGN32 float lw[256];
    SCAR_ALIGN32 float half_n2[256];
    float max_lut_abs;
    float min_nz_lut_abs;
} ScarD4LutSoA;

const ScarD4LutSoA* scar_sci_get_default_d4_soa(void);

void scar_pack_d4_lut_soa(
    const float d4_lut[256][4],
    const float d4_half_n2_opt[256],
    ScarD4LutSoA* out_soa
);
uint8_t scar_encode_d4_vec4_soa(const float x[4], const ScarD4LutSoA* soa);
uint8_t scar_encode_d4_vec4(const float x[4]);
void scar_quantize_block64_f32(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    uint8_t* out_codes,
    float* out_scale,
    float out_rec[64]
);
/* Parameterized single-source Block-64 quantizer (CHG-02 DRY: shared by core .scar v6 & SC2DSCAR v2):
 *   d4_soa_opt == NULL -> canonical g_scar_d4_soa; non-NULL -> self-consistent pre-packed SoA D4 LUT
 *   (both search and dual-LS read from d4_soa_opt, structurally preventing dual-LUT mismatch & NaN leaks).
 *   signs64_opt == NULL -> canonical FWHT signs.
 *   biorthogonal != 0 -> coupled dual-LS scale refinement.
 *   post_scale_rec != 0 -> CHG-05 post-butterfly scaling (FWHT-64 + signs64 then multiply by sc_opt,
 *                          matching SC2DSCAR v2 / Metal / CUDA 0-ULP without subnormal erasure). */
void scar_quantize_block64_custom_soa_f32(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    int biorthogonal,
    int post_scale_rec,
    const ScarD4LutSoA* d4_soa_opt,
    const float* signs64_opt,
    uint8_t* out_codes,
    float* out_scale,
    float out_rec[64]
);
void scar_quantize_block64_custom_f32(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    int biorthogonal,
    int post_scale_rec,
    const float (*d4_lut_opt)[4],
    const float* d4_half_n2_opt,
    const float* signs64_opt,
    uint8_t* out_codes,
    float* out_scale,
    float out_rec[64]
);
/* Paper 0 Theorem 2(3): Gosset E8-MultiShell 0-ULP Block-64 quantizer & bounded SIMD gather
 * (1.25 bpp = 8B E8 root codes in [0..240] + 2B packed 2-bit dyadic radial shells {0.50, 0.8125, 1.125, 1.625}). */
void scar_quantize_block64_e8_ms_f32(
    const float x_in[64],
    int biorthogonal,
    int post_scale_rec,
    const float* signs64_opt,
    uint8_t out_codes8[8],
    uint16_t* out_shells16,
    float* out_scale,
    float out_rec[64]
);
/* Raw-domain Block-64 quantizer (apply_fwht64 == 0) for FWHT_WIDE 512/1024 pre-rotated tiles. */
void scar_quantize_block64_direct_f32(
    const float x_in[64],
    int use_e8,
    int use_multishell,
    int biorthogonal,
    const ScarD4LutSoA* d4_soa_opt,
    uint8_t* out_codes,
    uint16_t* out_shells16_opt,
    float* out_scale,
    float out_rec[64]
);
void scar_e8_ms_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const uint16_t* shells16_u16,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
);
void scar_unpack_ternary_row_f32(
    const uint8_t* packed,
    uint32_t cols,
    float* out_f32
);
void scar_simd_add_scaled_ternary_row_f32(
    float alpha,
    const uint8_t* packed_row,
    uint32_t cols,
    float* acc_f32
);
/* Unified per-row 2^E-equilibrated FP64 SPD Cholesky dual pole solver:
 *   Solves (Q Q^T + lambda I) Y = Q where P_i = 2^{e_i} Q_i (||Q_i||_2 in [1, 2)),
 *   then writes duals_out[i] = 2^{-e_i} Y_i (and optional chol_out [m, chol_stride], self_gains_out [m]).
 *   Exact 0-ULP identical to unscaled solver when ||P_i||_2 == 1, while immune to 1e-20 vs 1e+20 mixed exponents! */
int scar_biorth_refresh_duals_2e_f32(
    const float* poles,
    const uint8_t* active_mask,
    uint32_t m,
    uint32_t dim,
    double lambda_reg,
    float* duals_out,
    float* chol_out,
    uint32_t chol_stride,
    float* self_gains_out,
    double* scratch_f64 /* NULL when m <= 64, else >= (m*m + 2*m) doubles */
);
void scar_jacobi_svd_tall_f64(
    int rows,
    int cols,
    const double* w_in,
    double* u_out,
    double* s_out,
    double* v_out
);

/* Symmetric FP64 Jacobi eigensolver on n x n row-major symmetric matrix a_in_out (clobbered):
 *   Outputs descending eigenvalues evals_out[n] and column-major-by-eigenvector evecs_out[n*n]
 *   (element [row * n + eig_idx] is component `row` of eigenvector `eig_idx`). */
void scar_sym_jacobi_eig_f64(
    uint32_t n,
    double* a_in_out,
    double* evals_out,
    double* evecs_out
);

/* Shared perceptual rolling byte-wave accumulation & world-prompt encoding (CPU engine / Lean / CLI) */
void scar_add_rolled64_f32(float* dst, const float* src, uint32_t D, int shift, float scale);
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
);
void scar_encode_world_prompt_f32(
    const float* byte_world_poles,
    uint32_t vocab_size,
    uint32_t d_world,
    const uint8_t* bytes,
    size_t len,
    float* out_world_unit
);

/* Canonical SZR6 v1 flag bits (v2 uses SCAR_ZND_FLAG_* in scar_scientific_codec.h, where bit 0/1 are swapped) */
#define SCAR_SZR6_V1_FLAG_AUTH  1u
#define SCAR_SZR6_V1_FLAG_RAW   2u

/* Inspects an SZR6 container buffer: returns 1 for v1 (<f4 32B hdr), 2 for v2 (N-D 64B hdr), 0 if invalid. */
static inline int scar_szr6_inspect_version(const uint8_t* src, size_t src_len) {
    if (src == NULL || src_len < 32u || memcmp(src, "SZR6", 4u) != 0) return 0;
    if (memcmp(src + 4u, "<f4\0\0\0\0\0", 8u) == 0) return 1;
    if (src_len >= 64u && scar_ld_u16(src + 4u) == 2u) return 2;
    return 0;
}

/* Cross-delegation hooks between SZR6 v1 (scar_zarr3_codec.c) and SZR6 v2 (scar_scientific_nd_zarr.c) */
size_t scar_zarr3_decode_f32_v1_internal(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
);
size_t scar_zarr3_nd_decode_f32_contiguous_internal(
    const uint8_t* src,
    size_t src_len,
    ScarScratchArena* arena_opt,
    float* dst,
    size_t dst_numel_cap
);

/* ============================================================================
 * 2. Robust EINTR-Safe I/O & Container Verification / Codec Internals
 * ============================================================================ */

int scar_write_all_fd(int fd, const void* buf, size_t len);
int scar_read_exact_fd(int fd, void* dst, size_t len);
int scar_pread_exact_fd(int fd, void* dst, size_t len, uint64_t off64, uint64_t file_len);
int scar_fd_enable_direct_nocache(int fd);
int scar_verify_eof_fd(int fd);
int scar_dst_path_reject_nonreg(const char* dst_path);
int scar_open_regular_fd(const char* path, int writable, uint64_t* out_size);
int scar_open_regular_nofollow_at_fd(int dir_fd, const char* rel_name, int require_single_link, uint64_t* out_size);
int scar_open_regular_nofollow_fd(const char* path, uint64_t* out_size);
int scar_read_regular_file_bounded_ex(
    const char* path,
    size_t min_bytes,
    size_t max_bytes,
    int nofollow,
    uint8_t** out_buf,
    size_t* out_len
);
int scar_read_regular_file_bounded(
    const char* path,
    size_t min_bytes,
    size_t max_bytes,
    uint8_t** out_buf,
    size_t* out_len
);
/* Length-bounded byte-substring search (safe on non-NUL-terminated buffers, zero strstr/strlen).
 * Returns pointer to first match in [hay, hay + hay_len), or NULL if needle_len == 0 or not found. */
static inline const uint8_t* scar_find_bytes(
    const void* hay,
    size_t hay_len,
    const void* needle,
    size_t needle_len
) {
    if (hay == NULL || needle == NULL || needle_len == 0u || hay_len < needle_len) return NULL;
    const uint8_t* h = (const uint8_t*)hay;
    const uint8_t* n = (const uint8_t*)needle;
    size_t limit = hay_len - needle_len;
    uint8_t first = n[0];
    for (size_t i = 0u; i <= limit; ++i) {
        if (h[i] == first && memcmp(h + i, n, needle_len) == 0) {
            return h + i;
        }
    }
    return NULL;
}
FILE* scar_fopen_regular_ro(const char* path);
int scar_file_is_absent_enoent(const char* path);
int scar_paths_may_alias(const char* a, const char* b);
int scar_path_in_dir_may_alias(const char* out_path, const char* dir_path);
int scar_open_unique_tmp_fd(const char* dst_path, char* out_tmp_path, size_t tmp_cap);
int scar_write_buffer_atomic(const char* dst_path, const void* data, size_t byte_len);
int scar_write_buffer_atomic_excl(
    const char* dst_path,
    const void* data,
    size_t byte_len,
    uint64_t* out_dev,
    uint64_t* out_ino
);
int scar_copy_file_atomic(const char* src_path, const char* dst_path);

size_t scar_v6_max_encoded_bytes(size_t numel);
size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
);
size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
);
int scar_v6_write_file(
    const char* path,
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err
);
int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel);

/* Granular .sfield.scar v9 layout/CRC verifier:
 *   0  = OK
 *  -5  = NULL base or byte_len < 128
 *  -6  = magic/version mismatch
 *  -7  = hdr_crc32 or payload_crc32 mismatch (when verify_crc != 0)
 *  -8  = desc_offset alignment or descriptor table bounds invalid
 *  -9  = descriptor layer_id == 0, duplicate layer_id (O(N) bitset), tensor bounds/alignment,
 *        non-disjoint spans, or tensor_crc32 mismatch (when verify_crc != 0) */
int scar_sfield_v9_verify_layout_bytes_ex(const uint8_t* base, size_t byte_len, int verify_crc);
int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc);
int scar_stel_verify_bytes(const uint8_t* base, size_t byte_len);

int scar_build_crystal_model_v9_to_alloc(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    uint8_t** out_img,
    size_t* out_total_bytes
);

/* ============================================================================
 * 3. USCARv2 Host Helpers (Single Source shared with CUDA/Metal/Scientific)
 * ============================================================================ */

uint32_t uscar_v2_compute_slot_crc(
    const uint8_t* base,
    const UScarCartridgeMeta* mc,
    uint32_t dw,
    uint32_t db
);

int uscar_v2_validate_cartridge_slot(
    const uint8_t* base,
    size_t file_len,
    const UScarHeaderV2* hdr,
    const UScarCartridgeMeta* mc,
    int verify_crc,
    size_t* out_slot_off,
    size_t* out_slot_len
);

/* Single-source Law-10 fail-closed USCARv2 dimension verifier / optional creator:
 *   require_writable:  1 = open RW (rejects read-only 0444), 0 = open RO
 *   create_if_missing: >0 = create on ENOENT, 0 = allow missing (deferred), <0 = fail on ENOENT
 *   Returns: 0 = OK, -4 = existing valid USCARv2 has mismatched (d_world, d_bus), -1 = error */
int uscar_v2_create_file_excl(
    const char* path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint16_t max_rank,
    uint64_t* out_dev,
    uint64_t* out_ino
);

int uscar_v2_verify_or_create_for_dim(
    const char* uscar_path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint32_t max_rank,
    int require_writable,
    int create_if_missing
);

void uscar_v2_refresh_bucket_duals(
    uint8_t* base,
    const UScarHeaderV2* hdr,
    UScarBucketDirEntry* bkt
);

int uscar_v2_build_bucket_centroids_e8(
    uint32_t num_buckets,
    uint32_t d_world,
    uint8_t* out_ce8
);

int uscar_v2_verify_header_crc_bytes(
    const uint8_t* base,
    size_t byte_len,
    UScarHeaderV2* out_hdr
);

/* ============================================================================
 * 4. Reference CPU Engine Image Binding & Helpers (used by scar_lean_cpu.c)
 * ============================================================================ */

int scar_cpu_engine_bind_v9_image(
    const uint8_t* base,
    size_t flen,
    int verify_crc,
    const ScarEngineConfig* cfg_override,
    const char* uscar_path,
    ScarCpuEngine** out_eng
);
void scar_cpu_engine_sync_e8_scales(ScarCpuEngine* eng);
const ScarMmapView* scar_cpu_engine_get_uscar_mmap(const ScarCpuEngine* eng);
const float* scar_cpu_engine_get_signs_in(const ScarCpuEngine* eng);

/* ============================================================================
 * 5. Round P5: Single-Source SC2DSCAR v2 & SCARNDv1 Encode Backend Hooks
 *    (Zero duplication of Ruiz, spike selection, container packing & dual CRC32
 *     across C11 CPU, Apple Metal Zero-Copy and NVIDIA CUDA Zero-Sync)
 * ============================================================================ */

typedef struct {
    void* user_ctx;
    /* Optional pure-GPU fast-path for max_scar_rank == 0 && !use_adaptive_d4_lut:
     * Executes Classify+Infill -> Ruiz -> Pad64 -> Block-64 Quantize -> Optional RecBits on GPU.
     * Returns 0 on success (filling all output pointers & counts), non-zero to fall back/abort. */
    int (*encode_r0_fast)(
        void* user_ctx,
        const float* src,
        uint32_t rows,
        uint32_t cols,
        uint32_t bpr,
        uint32_t codec_mode,
        int biorthogonal,
        int preserve_exact_zeros,
        int need_rec_bits,
        int allow_block_mean,
        uint8_t* out_block_is_g0,
        uint64_t* out_block_zmask,
        uint64_t* out_block_nzero,
        uint64_t* out_block_nan,
        uint16_t* out_row_m_f16,
        int16_t* out_row_exp2,
        float* out_row_m_q,
        double* out_row_amax_raw,
        uint16_t* out_col_m_f16,
        int16_t* out_col_exp2,
        float* out_col_m_q,
        double* out_col_amax_raw,
        uint8_t* out_codes,
        float* out_scales,
        uint16_t* out_block_means_f16,
        uint8_t* out_rec_bits_bytes_opt,
        uint32_t* out_partial_z_blocks,
        uint32_t* out_neg_zero_blocks,
        uint32_t* out_nan_blocks,
        int* out_use_block_mean
    );
    /* Optional GPU batch Block-64 quantizer for max_scar_rank > 0 (Pass 1 & Pass 2):
     * Handles cols % 64 != 0 mean padding, optional BLOCK_MEAN_F16 centering, G0 sentinel (-1.0f),
     * custom adaptive D4 LUT & post-butterfly pure-AC rec. */
    int (*quantize_padded_2d)(
        void* user_ctx,
        const float* x_res_eq,
        uint32_t rows,
        uint32_t cols,
        uint32_t bpr,
        uint32_t codec_mode,
        int biorthogonal,
        const float (*d4_lut_opt)[4],
        const uint8_t* block_is_g0,
        const uint64_t* block_zmask,
        const uint64_t* block_nan,
        int use_block_mean,
        uint8_t* out_codes,
        float* out_scales,
        uint16_t* out_block_means_f16_opt,
        float* out_rec_res_eq
    );
} ScarSci2DEncBackendOps;

size_t scar_sci2d_encode_with_backend(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const void* cfg_in_sci2d,       /* const ScarSci2DConfig* */
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap,
    const ScarSci2DEncBackendOps* gpu_ops_opt
);

/* Single-source Block-64 centering / mean-tail-padding helper (delegates FP16 quant & DC gate to scar_operator_core.h) */
static inline uint32_t scar_sci2d_prep_block64_f32(
    const float* src_row_c0,
    uint32_t valid,
    uint64_t skip_mask,
    int use_block_mean,
    uint16_t* out_mean_f16_opt,
    float* out_mu_q_opt,
    float out_blk64[64]
) {
    double sum = 0.0;
    double tot_e = 0.0;
    uint32_t cnt = 0u;
    for (uint32_t j = 0u; j < valid; ++j) {
        if (((skip_mask >> j) & 1ULL) != 0ULL) continue;
        double v = (double)src_row_c0[j];
        if (scar_isfinite_f64(v)) {
            sum += v;
            tot_e += v * v;
            ++cnt;
        }
    }
    double mu_d = (cnt > 0u) ? (sum / (double)cnt) : 0.0;
    if (use_block_mean) {
        float mu_q = 0.0f;
        uint16_t mu_h = scar_sci2d_quant_mean_f16(mu_d, &mu_q);
        if (mu_h != 0u && !scar_sci2d_blkmean_eval_dc_f64(sum, tot_e, cnt, mu_h, NULL)) {
            mu_h = 0u;
            mu_q = 0.0f;
        }
        if (out_mean_f16_opt != NULL) *out_mean_f16_opt = mu_h;
        if (out_mu_q_opt != NULL)     *out_mu_q_opt     = mu_q;
        for (uint32_t j = 0u; j < valid; ++j) {
            out_blk64[j] = (((skip_mask >> j) & 1ULL) != 0ULL)
                ? 0.0f
                : scar_clamp_f64_to_f32((double)src_row_c0[j] - (double)mu_q);
        }
        if (valid < 64u) memset(out_blk64 + valid, 0, (size_t)(64u - valid) * sizeof(float));
    } else {
        if (out_mean_f16_opt != NULL) *out_mean_f16_opt = 0u;
        if (out_mu_q_opt != NULL)     *out_mu_q_opt     = 0.0f;
        float pad_f = scar_clamp_f64_to_f32(mu_d);
        for (uint32_t j = 0u; j < valid; ++j) {
            out_blk64[j] = (((skip_mask >> j) & 1ULL) != 0ULL) ? pad_f : src_row_c0[j];
        }
        for (uint32_t j = valid; j < 64u; ++j) out_blk64[j] = pad_f;
    }
    return cnt;
}

/* Single-source 2D <-> padded [num_blocks * 64] packing helpers (DRY shared by Metal & CUDA r>0 GPU encode) */
static inline void scar_sci2d_pack_padded64_from_2d(
    const float* x_res_eq,
    const uint8_t* block_is_g0,
    const uint64_t* block_zmask,
    const uint64_t* block_nan,
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    int use_block_mean,
    uint16_t* out_block_means_f16_opt,
    float* out_pad_in
) {
    const uint32_t padded_cols = bpr << 6;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* srow = x_res_eq + (size_t)r * (size_t)cols;
        float* prow = out_pad_in + (size_t)r * (size_t)padded_cols;
        for (uint32_t cb = 0u; cb < bpr; ++cb) {
            uint32_t blk   = r * bpr + cb;
            uint32_t c0    = cb << 6;
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            if (block_is_g0[blk] != 0u) {
                memset(prow + c0, 0, 64u * sizeof(float));
                if (out_block_means_f16_opt != NULL) out_block_means_f16_opt[blk] = 0u;
            } else {
                uint64_t skip = ((block_zmask != NULL) ? block_zmask[blk] : 0ULL) |
                                ((block_nan != NULL) ? block_nan[blk] : 0ULL);
                (void)scar_sci2d_prep_block64_f32(
                    srow + c0, valid, skip, use_block_mean,
                    (out_block_means_f16_opt != NULL) ? &out_block_means_f16_opt[blk] : NULL,
                    NULL, prow + c0
                );
            }
        }
    }
}

static inline void scar_sci2d_unpack_padded64_to_2d(
    const float* pad_rec,
    const uint8_t* block_is_g0,
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    uint32_t codec_mode,
    uint8_t* io_codes,
    float* io_scales,
    float* out_rec_res_eq
) {
    const uint32_t padded_cols = bpr << 6;
    const size_t   code_stride = (size_t)scar_core_sci2d_code_stride(codec_mode);
    if (code_stride == 0u) return;
    for (uint32_t r = 0u; r < rows; ++r) {
        float* drow = out_rec_res_eq + (size_t)r * (size_t)cols;
        const float* prow = pad_rec + (size_t)r * (size_t)padded_cols;
        for (uint32_t cb = 0u; cb < bpr; ++cb) {
            uint32_t blk   = r * bpr + cb;
            uint32_t c0    = cb << 6;
            uint32_t valid = (c0 + 64u <= cols) ? 64u : (cols - c0);
            if (block_is_g0[blk] != 0u) {
                io_scales[blk] = SCAR_SCI2D_G0_SCALE_SENTINEL;
                memset(io_codes + (size_t)blk * code_stride, 0, code_stride);
                memset(drow + c0, 0, (size_t)valid * sizeof(float));
            } else {
                memcpy(drow + c0, prow + c0, (size_t)valid * sizeof(float));
            }
        }
    }
}

typedef struct {
    void* user_ctx;
    /* Optional GPU 3D spectral Gram G[d0, d0] = W @ W^T (masked by zfiber, scaled by gs1*gs2) */
    int (*gram_3d)(
        void* user_ctx,
        const float* work_3d,
        const uint64_t* zfiber_opt,
        uint32_t d0,
        uint32_t m_spatial,
        uint32_t step_m,
        float gs1,
        float gs2,
        double* out_gram_d0xd0
    );
    /* Optional GPU 3D Tucker projection: emap[k_spec, m_spatial] = U_spec^T @ work_3d */
    int (*project_3d)(
        void* user_ctx,
        const float* work_3d,
        const float* u_spec,
        uint32_t d0,
        uint32_t m_spatial,
        uint32_t k_spec,
        float* out_emap
    );
    /* Optional GPU SC2DSCAR v2 encode of eigenmaps [k_spec*d1, d2_flat] */
    size_t (*encode_2d)(
        void* user_ctx,
        const float* emap,
        uint32_t rows,
        uint32_t cols,
        const void* cfg_sci2d,
        uint8_t* dst,
        size_t dst_cap
    );
    /* Optional GPU SC2DSCAR v2 decode of eigenmaps (only called when 3D spikes/tolerances active) */
    int (*decode_2d)(
        void* user_ctx,
        const uint8_t* sc2d_blob,
        size_t sc2d_len,
        float* out_emap_rec,
        size_t emap_numel
    );
} ScarNdEncBackendOps;

size_t scar_nd_encode_with_backend(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const void* cfg_in_nd,          /* const ScarNDConfig* */
    ScarScratchArena* arena_opt,
    uint8_t* dst,
    size_t dst_cap,
    const ScarNdEncBackendOps* gpu_ops_opt
);

/* ============================================================================
 * 6. Bounded RFC-8259 JSON Micro-Lexer (External Ingestion & Wire Boundaries)
 *    Implemented in scar_safetensors.c; shared by safetensors headers,
 *    tokenizer.json -> SCARBPE1, scar-qw4-convert (index.json / config.json),
 *    and the external OpenAI HTTP/1.1 wire adapter in scar_qw4_agent.c.
 *    Zero JSON in core binary containers, inference engines, or Makefile.physics.
 * ============================================================================ */

typedef struct {
    const uint8_t* ptr;
    size_t         len;
    size_t         pos;
} ScarJsonCursor;

void scar_json_skip_ws(ScarJsonCursor* j);
int  scar_json_parse_string(
    ScarJsonCursor* j,
    char* out_buf,
    size_t out_cap,
    size_t* out_len_opt,
    int allow_nul
);
int  scar_json_parse_u64(ScarJsonCursor* j, uint64_t* out_val);
int  scar_json_parse_i64(ScarJsonCursor* j, int64_t* out_val);
int  scar_json_parse_f64(ScarJsonCursor* j, double* out_val);
int  scar_json_parse_bool(ScarJsonCursor* j, int* out_val);
int  scar_json_parse_null(ScarJsonCursor* j);
int  scar_json_skip_value(ScarJsonCursor* j, int depth);
/* Escapes raw bytes into JSON string interior (without surrounding quotes).
 * Pass dst == NULL to query exact required length (excluding NUL).
 * Returns written/required byte count, or SIZE_MAX on overflow/insufficient dst_cap. */
size_t scar_json_escape_bytes(
    const uint8_t* src,
    size_t src_len,
    char* dst,
    size_t dst_cap
);

/* Volatile-store memory wipe immune to -O3/LTO dead-store elimination (Law-8/10, NULL/0-safe). */
static inline void scar_secure_zero_mem(void* p, size_t n) {
    if (p == NULL || n == 0u) return;
    volatile uint8_t* vp = (volatile uint8_t*)p;
    for (size_t i = 0u; i < n; ++i) {
        vp[i] = (uint8_t)0u;
    }
}

/* ============================================================================
 * 7. Single-Source SCARQW4S O(1) State Snapshot Pack/Unpack Adapter
 *    Shared identically by C99 (scar_qw4_engine_cpu.c), Apple Metal
 *    (scar_qw4_metal.mm), and CUDA (scar_qw4_cuda.cu). Canonical dn_state_s
 *    layout is [nv, kd, vd].
 * ============================================================================ */

typedef struct {
    uint32_t  has_deltanet;
    uint32_t  has_scache;
    uint32_t  has_ple_conv;
    uint32_t  dn_num_v_heads;
    uint32_t  dn_k_dim;
    uint32_t  dn_v_dim;
    uint32_t  dn_conv_k;
    uint32_t  dn_qkv_total;
    uint32_t* dn_conv_pos_ptr;
    float*    dn_conv_ring;      /* [dn_conv_k * dn_qkv_total] */
    float*    dn_state_s;        /* [nv * kd * vd] (or [nv * vd * kd] when dn_state_transposed != 0) */

    uint32_t  qsa_kv_out;
    uint32_t  qsa_n_kv;
    uint32_t  qsa_hd;
    uint32_t  qsa_sub_d;
    uint32_t* sc_ring_pos_ptr;
    uint32_t* sc_ring_valid_ptr;
    uint32_t* sc_sink_count_ptr;
    uint32_t* sc_evicted_ptr;
    float*    sc_w_fast;         /* [qsa_kv_out * qsa_sub_d] */
    float*    sc_ring_k;         /* [ring_len * qsa_kv_out] when !RING_FP16 (else NULL) */
    float*    sc_ring_v;         /* [ring_len * qsa_kv_out] when !RING_FP16 (else NULL) */
    uint16_t* sc_ring_k_f16;     /* [ring_len * qsa_kv_out] when RING_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint16_t* sc_ring_v_f16;     /* [ring_len * qsa_kv_out] when RING_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint32_t* sc_ring_attn_q15;  /* [qsa_n_kv * ring_len] (on GPU, tail holds birth/tag/kv_exp) */
    uint32_t* sc_ring_birth;     /* [ring_len] when num_ring_banks >= 2 (else NULL) */
    uint32_t* sc_ring_tag;       /* [ring_len] when HAS_RING_TAG (else NULL) */
    uint32_t* sc_ring_kv_exp;    /* [qsa_n_kv * ring_len] packed (k_exp,v_exp) when RING_FP16 (else NULL) */
    uint32_t* sc_bank_state;     /* CPU direct [4 * num_ring_banks]: (rpos,rval,wc,flags) when K>=2 & sc_meta_buf==NULL */
    float*    sc_sink_k;         /* [sink_len * qsa_kv_out] or NULL when sink_len == 0 */
    float*    sc_sink_v;         /* [sink_len * qsa_kv_out] or NULL when sink_len == 0 */
    float*    sc_biorth_k;       /* [biorth_slots * qsa_kv_out] unit SO(2)-rotated keys when !BIORTH_FP16 (else NULL) */
    uint16_t* sc_biorth_k_f16;   /* [biorth_slots * qsa_kv_out] when BIORTH_FP16 (Law-8 strict-aliasing safe, else NULL) */
    uint32_t* sc_biorth_knorm;   /* [qsa_n_kv * biorth_slots] packed 2^E norm (Wave 2H-1; GPU tail holds kv_exp when BIORTH_FP16) */
    uint32_t* sc_biorth_kv_exp;  /* [qsa_n_kv * biorth_slots] packed (k_exp,v_exp) when BIORTH_FP16 (else NULL) */
    float*    sc_biorth_v;       /* [biorth_slots * qsa_kv_out] when !BIORTH_FP16 (else NULL) */
    uint16_t* sc_biorth_v_f16;   /* [biorth_slots * qsa_kv_out] when BIORTH_FP16 (Law-8 strict-aliasing safe, else NULL) */
    float*    sc_biorth_sal;     /* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_birth;   /* [qsa_n_kv * biorth_slots] */
    float*    sc_biorth_u_loo;   /* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_attn_q15;/* [qsa_n_kv * biorth_slots] */
    uint32_t* sc_biorth_count;   /* [qsa_n_kv] (direct on C99; NULL if sc_meta_buf != NULL on Metal) */
    float*    sc_span_ema;       /* [qsa_n_kv] (direct on C99; NULL if sc_meta_buf != NULL on Metal) */
    uint32_t* sc_meta_buf;       /* Metal unified uint32_t[8 + 4*qsa_n_kv], NULL on C99 */
    uint32_t  sc_meta_u32_len;

    uint32_t  ple_conv_ring_len;
    uint32_t  ple_proj_rows;
    uint32_t* ple_conv_pos_ptr;
    float*    ple_conv_ring;     /* [ple_conv_ring_len * ple_proj_rows] */
} ScarQw4StateLayerBind;

typedef struct {
    uint32_t  d_model;
    uint32_t  num_layers;
    uint32_t  vocab_size;
    uint32_t  num_experts;
    uint32_t  moe_top_k;
    uint32_t  hc_count;
    uint32_t  has_final_hc;
    uint32_t  deltanet_layers;
    uint32_t  scache_layers;
    uint32_t  has_engram;
    uint32_t  ple_pad_id;
    uint32_t  ring_len;
    uint32_t  biorth_slots;
    uint32_t  sink_len;
    uint32_t  num_ring_banks;    /* 1..8 (SCARQW4S v2 | BIORTH_SLIM mandatory from Wave 2H-1) */
    uint32_t  biorth_buckets;    /* 1 in 2D-0..2; 1|2|4 in 2D-3; 1|2|4|8 in 2E-2; 1|2|4|8|16|32 in 2G-2 */
    uint32_t  state_v2_flags;    /* Wave 2H-1: BIORTH_SLIM mandatory + optional RING_FP16|RING_ELASTIC|HAS_RING_TAG */
    ScarQw4RingBankSpec ring_banks[SCAR_QW4_MAX_RING_BANKS];
    uint32_t  so2_phase_dim;
    float     so2_base_freq;
    float     scache_ring_beta;
    float     sal_decay;
    float     surp_thresh;
    uint32_t  qw4_hdr_crc32;
    uint32_t  qw4_payload_crc32;
    uint64_t  qw4_total_bytes;
    uint32_t  qw4_num_descriptors;
    uint32_t  eng_hdr_crc32;
    uint32_t  eng_payload_crc32;
    uint64_t  uscar_fingerprint;   /* 0 when detached; live uscar_v2_compute_state_fingerprint when mounted */
    int       dn_state_transposed; /* 1 on C99 ([nv,vd,kd]); 0 on Metal ([nv,kd,vd]) */
    uint64_t* step_idx_ptr;
    uint32_t* recent_len_ptr;
    uint32_t* recent_pos_ptr;
    uint32_t* recent_tokens;     /* [SCAR_QW4_RECENT_RING_CAP] */
    uint32_t* ple_tok_hist;      /* [3] */
    const ScarQw4StateLayerBind* layers; /* [num_layers] */
} ScarQw4StateEngineBind;

/* Wave 2D-0 DRY: Copy ScarQw4RingBankSpec[0..num_banks-1] directly into GPU d_sc_meta bank_spec tail
 * (ScarQw4RingBankSpec is static_assert'd to 16B == SCAR_QW4_SC_META_BANK_WORDS * sizeof(uint32_t)). */
static inline void scar_qw4_write_bank_specs_to_meta(
    uint32_t* meta_buf,
    uint32_t n_kv,
    uint32_t num_buckets,
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks
) {
    if (meta_buf == NULL || banks == NULL || num_banks < 2u || num_banks > SCAR_QW4_MAX_RING_BANKS) return;
    uint32_t so = scar_core_qw4_sc_meta_bank_spec_off(n_kv, num_buckets, num_banks, 0u);
    memcpy(meta_buf + so, banks, (size_t)num_banks * sizeof(ScarQw4RingBankSpec));
}

uint64_t scar_qw4_state_compute_geom_hash(const ScarQw4StateEngineBind* eb);
size_t   scar_qw4_state_calc_total_bytes(const ScarQw4StateEngineBind* eb);
int      scar_qw4_state_pack_mem(
    const ScarQw4StateEngineBind* eb,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int      scar_qw4_state_unpack_mem(
    const ScarQw4StateEngineBind* eb,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
);
int      scar_qw4_state_save_file_bind(const ScarQw4StateEngineBind* eb, const char* path);
int      scar_qw4_state_load_file_bind(const ScarQw4StateEngineBind* eb, const char* path, int verify_crc);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_CODEC_INTERNAL_H */

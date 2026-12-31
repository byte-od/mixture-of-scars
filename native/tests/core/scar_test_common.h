/*
 * native/tests/scar_test_common.h
 *
 * Single-Source Shared Test Utilities for native/tests/ (C11, C++20, ObjC++ ARC, CUDA C++20):
 *   - Unifies monotonic timing, float32 finiteness & FP64 cosine helpers,
 *     canonical .sfield.scar v9 CRC32 resealing, layer_id lookup, and 2-bit ternary validation
 *     (delegating strictly to canonical libscar_codec / scar_cli_args.h / scar_operator_core.h).
 *   - ZERO mirror structs: always instantiates canonical headers from native/include/.
 */

#ifndef SCAR_TEST_COMMON_H
#define SCAR_TEST_COMMON_H

#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_containers.h"
#include "scar_math_2e.h"
#include "scar_operator_core.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SCAR_TEST_CHECK_TRUE
#define SCAR_TEST_CHECK_TRUE(cond, msg)                                                    \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)
#endif

static inline double scar_test_now_ms(void) {
    return scar_monotonic_ms();
}

static inline int scar_test_all_finite_f32(const float* x, size_t n) {
    if (x == NULL) return (n == 0u) ? 1 : 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(x[i])) return 0;
    }
    return 1;
}

/* NaN/Inf-propagating max: NEVER swallows NaN like IEEE fmax/fmaxf or `if (v > cur)` */
static inline double scar_test_fmax_nan_prop_f64(double cur, double val) {
    if (!scar_isfinite_f64(cur) || !scar_isfinite_f64(val)) {
        return (double)scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
    }
    return (val > cur) ? val : cur;
}

static inline float scar_test_fmax_nan_prop_f32(float cur, float val) {
    if (!scar_isfinite_f32(cur) || !scar_isfinite_f32(val)) {
        return scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
    }
    return (val > cur) ? val : cur;
}

/* NaN-safe non-negative bounded error check: returns 1 iff val, tol finite and 0 <= val <= tol */
static inline int scar_test_err_within_f64(double val, double tol) {
    return (scar_isfinite_f64(val) && scar_isfinite_f64(tol) &&
            val >= 0.0 && tol >= 0.0 && val <= tol) ? 1 : 0;
}

/* Single-source CLI executable resolver for out-of-tree CMake (SCAR_TEST_BIN_DIR), build_san, and build/ */
static inline const char* scar_test_find_cli_bin(const char* const* cands, size_t n_cands) {
    if (cands == NULL) return NULL;
#if !defined(_WIN32)
    {
        const char* env_dir = getenv("SCAR_TEST_BIN_DIR");
        if (env_dir != NULL && env_dir[0] != '\0') {
            static char s_cli_ring[8][512];
            static unsigned s_cli_slot = 0u;
            const char* base = NULL;
            for (size_t i = 0u; i < n_cands; ++i) {
                if (cands[i] != NULL && cands[i][0] != '\0') {
                    const char* slash = strrchr(cands[i], '/');
                    base = (slash != NULL) ? (slash + 1) : cands[i];
                    break;
                }
            }
            if (base == NULL || base[0] == '\0') return NULL;
            char* dst = s_cli_ring[s_cli_slot & 7u];
            s_cli_slot = (s_cli_slot + 1u) & 7u;
            int n = snprintf(dst, 512u, "%s/%s", env_dir, base);
            struct stat st;
            if (n > 0 && (size_t)n < 512u &&
                stat(dst, &st) == 0 && S_ISREG(st.st_mode) && access(dst, X_OK) == 0) {
                return dst;
            }
            return NULL; /* Fail-closed: never fall back to stale Makefile build/ when SCAR_TEST_BIN_DIR is set */
        }
    }
    for (size_t i = 0u; i < n_cands; ++i) {
        struct stat st;
        if (cands[i] != NULL && stat(cands[i], &st) == 0 &&
            S_ISREG(st.st_mode) && access(cands[i], X_OK) == 0) {
            return cands[i];
        }
    }
#else
    (void)n_cands;
#endif
    return NULL;
}

/* Fail-closed negative CLI exit check: rejects SIGSEGV/SIGABRT and shell 126/127 */
static inline int scar_test_cli_rejected_cleanly(int sys_rc) {
#if !defined(_WIN32)
    return (sys_rc != -1 && WIFEXITED(sys_rc) &&
            WEXITSTATUS(sys_rc) > 0 && WEXITSTATUS(sys_rc) < 126) ? 1 : 0;
#else
    return (sys_rc != 0) ? 1 : 0;
#endif
}

/* Wave D1 fail-closed V1-delta test selector (Gate 4B/5B in verify_native_gates.sh):
 *   returns  0 when SCAR_TEST_V1_DELTA is unset, empty, or "0" (run 100% full suite);
 *   returns  1 strictly when SCAR_TEST_V1_DELTA=="1" AND both compile/runtime SCAR_ENABLE_V1==1;
 *   returns -1 (fail-closed) when "1" is requested on a V1=0 build or on any invalid value. */
static inline int scar_test_v1_delta_mode(void) {
    const char* v = getenv("SCAR_TEST_V1_DELTA");
    if (v == NULL || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        return 0;
    }
    if (v[0] == '1' && v[1] == '\0') {
        if (scar_core_v1_enabled() == 1 && scar_runtime_v1_enabled() == 1) {
            return 1;
        }
        return -1;
    }
    return -1;
}

static inline float scar_test_cos_f32(const float* a, const float* b, size_t n) {
    return (float)scar_cosine_similarity_f32_f64(a, b, n);
}

/* Strict parity cosine: returns -1.0 on any non-finite element, 1.0 when both vectors are ~0 */
static inline double scar_test_cos_strict_f64(const float* a, const float* b, size_t n) {
    if (a == NULL || b == NULL) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        if (!scar_isfinite_f64(va) || !scar_isfinite_f64(vb)) return -1.0;
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= SCAR_UNIT_NORM_SQ_EPS_F64 && nb <= SCAR_UNIT_NORM_SQ_EPS_F64) return 1.0;
    if (na <= SCAR_UNIT_NORM_SQ_EPS_F64 || nb <= SCAR_UNIT_NORM_SQ_EPS_F64) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static inline void scar_test_reseal_v9_hdr_payload_only(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(ScarFieldHeaderV9)) return;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    scar_seal_header64_crc32(base, file_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
}

static inline void scar_test_reseal_v9_crcs(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(ScarFieldHeaderV9)) return;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.desc_offset >= (uint64_t)sizeof(ScarFieldHeaderV9) &&
        hdr.desc_offset <= (uint64_t)file_len &&
        (uint64_t)hdr.num_descriptors <= ((uint64_t)file_len - hdr.desc_offset) / sizeof(ScarTensorDescV9)) {
        for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
            size_t doff = (size_t)hdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9);
            ScarTensorDescV9 d;
            memcpy(&d, base + doff, sizeof(d));
            if (d.byte_offset >= (uint64_t)sizeof(ScarFieldHeaderV9) &&
                d.byte_offset <= (uint64_t)file_len &&
                d.byte_len <= (uint64_t)file_len - d.byte_offset) {
                d.tensor_crc32 = scar_crc32_compute(
                    base + (size_t)d.byte_offset, (size_t)d.byte_len, 0u
                );
                memcpy(base + doff, &d, sizeof(d));
            }
        }
    }
    scar_test_reseal_v9_hdr_payload_only(base, file_len);
}

static inline void scar_test_reseal_v6_crcs(uint8_t* blob, size_t blob_len) {
    if (blob == NULL || blob_len < sizeof(ScarContainerHeaderV6)) return;
    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    scar_seal_header64_crc32(blob, blob_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
}

static inline void scar_test_reseal_uscar_v2_crcs(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(UScarHeaderV2)) return;
    UScarHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    scar_seal_header64_crc32(base, file_len, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
}

static inline int scar_test_v9_has_lid(const ScarTensorDescV9* ds, uint32_t nd, uint16_t lid) {
    return (scar_sfield_v9_find_desc(ds, nd, lid) != NULL) ? 1 : 0;
}

static inline int scar_test_check_2bit_ternary(const uint8_t* buf, uint32_t rows, uint32_t cols) {
    return (scar_ternary_matrix_validate_2bit(buf, rows, cols) == 0) ? 1 : 0;
}

/* Single-source M5.6 scientific GPU/Metal/CUDA test fixture builders (DRY shared by Gate T18 & Gate 11.8) */
static inline void scar_test_fill_m56_decode_matrix(float* mat, uint32_t R, uint32_t C) {
    if (mat == NULL || R == 0u || C == 0u) return;
    memset(mat, 0, (size_t)R * (size_t)C * sizeof(float));
    /* Row 0 stays exact 0.0f (Gate G0); rows 1..R-1 harmonic + low-rank */
    for (uint32_t r = 1u; r < R; ++r) {
        for (uint32_t c = 0u; c < C; ++c) {
            mat[(size_t)r * C + c] = ((r < (R >> 1)) ? 2.0f : -2.0f) * cosf(0.09f * (float)c)
                                   + 0.5f * sinf(0.17f * (float)r + 0.05f * (float)c);
        }
    }
    if (R > 1u && C > 3u)   mat[1u * C + 3u]    = scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);
    if (R > 2u && C > 67u)  mat[2u * C + 67u]   = scar_bits_to_f32(0x7FC02468u); /* qNaN */
    if (R > 3u && C > 129u) mat[3u * C + 129u]  = scar_bits_to_f32(0x7F8000A1u); /* sNaN */
    if (R > 15u && C > 130u) mat[15u * C + 130u] = 315.75f; /* spike in trailing partial block */
    if (R > 33u && C > 12u)  mat[33u * C + 12u]  = -290.5f;
}

static inline void scar_test_fill_m56_quant_blocks16(float* in_blk) {
    if (in_blk == NULL) return;
    memset(in_blk, 0, 16u * 64u * sizeof(float));
    /* Block 0: exact zeros (Gate G0); Blocks 1..9: normal harmonic; Blocks 10..15: IEEE-754 extremes */
    for (size_t b = 1u; b <= 9u; ++b) {
        for (size_t j = 0u; j < 64u; ++j) {
            in_blk[b * 64u + j] = (float)b * (sinf(0.29f * (float)(j + b)) + 0.6f * cosf(0.53f * (float)j));
        }
    }
    for (size_t j = 0u; j < 64u; ++j) {
        float w = sinf(0.31f * (float)j) + 0.5f * cosf(0.73f * (float)j);
        in_blk[10u * 64u + j] = 1e-42f * w;
        in_blk[11u * 64u + j] = 1e-34f * w;
        in_blk[12u * 64u + j] = 1e+28f * w;
        in_blk[13u * 64u + j] = (j & 1u) ? FLT_MAX : -FLT_MAX;
        in_blk[14u * 64u + j] = (j == 0u) ? (float)NAN : ((j == 1u) ? (float)INFINITY : w);
        in_blk[15u * 64u + j] = (j == 0u) ? -(float)INFINITY : scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);
    }
}

static inline void scar_test_build_m56_oblique_basis(
    uint32_t Dp,
    uint32_t Rp,
    float* u_j,
    float* u_tilde_j
) {
    if (u_j == NULL || u_tilde_j == NULL || Dp == 0u || Rp == 0u) return;
    for (uint32_t k = 0u; k < Rp; ++k) {
        double n2 = 0.0;
        for (uint32_t d = 0u; d < Dp; ++d) {
            float v = cosf(0.19f * (float)(k + 1u) * (float)d + 0.37f * (float)k);
            u_j[(size_t)d * Rp + k] = v;
            u_tilde_j[(size_t)d * Rp + k] = 0.85f * v + 0.15f * sinf(0.23f * (float)d + 0.11f * (float)k);
            n2 += (double)v * (double)v;
        }
        float inv = (float)scar_safe_inv_sqrt_f64(n2, 1e-12, 1);
        for (uint32_t d = 0u; d < Dp; ++d) {
            u_j[(size_t)d * Rp + k] *= inv;
            u_tilde_j[(size_t)d * Rp + k] *= inv;
        }
    }
}

static inline void scar_test_fill_m56_oblique_frames(float* x_in, uint32_t Dp, uint32_t Tp) {
    if (x_in == NULL || Dp == 0u || Tp == 0u) return;
    for (uint32_t d = 0u; d < Dp; ++d) {
        for (uint32_t t = 0u; t < Tp; ++t) {
            float v = sinf(0.13f * (float)d + 0.07f * (float)t) + 0.4f * cosf(0.29f * (float)t);
            if (t == 0u)      v *= 1e-40f;
            else if (t == 1u) v *= 1e+35f;
            else if (t == 2u) v = (d == 0u) ? FLT_MAX : ((d == 1u) ? (float)NAN : -FLT_MAX);
            else if (t == 3u) v = scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS);
            x_in[(size_t)d * Tp + t] = v;
        }
    }
}

/* Single-source P4 3D SCARNDv1 + SZR6 v2 (14-dtype LE/BE) test fixtures (DRY shared by T19 & Gate 11.12) */
static inline void scar_test_fill_p4_nd_cube_and_spikes(
    float* cube,
    uint32_t d0,
    uint32_t d1,
    uint32_t d2,
    uint32_t sp_idx[4],
    uint32_t sp_bits[4]
) {
    if (cube == NULL || d0 == 0u || d1 == 0u || d2 == 0u) return;
    const size_t m_sp = (size_t)d1 * (size_t)d2;
    const size_t total = (size_t)d0 * m_sp;
    memset(cube, 0, total * sizeof(float));
    /* Rows 0..5 stay exact +0.0f across all slices (coastal zero-fibers) */
    for (uint32_t t = 0u; t < d0; ++t) {
        for (uint32_t y = (d1 > 6u) ? 6u : 0u; y < d1; ++y) {
            for (uint32_t x = 0u; x < d2; ++x) {
                cube[(size_t)t * m_sp + (size_t)y * (size_t)d2 + (size_t)x] =
                    3.0f + 2.0f * cosf(0.39f * (float)t) * sinf(0.11f * (float)y + 0.05f * (float)x)
                    + 0.4f * sinf(0.78f * (float)t + 0.07f * (float)x);
            }
        }
    }
    const uint32_t idx_local[4] = {
        (uint32_t)((size_t)(3u  % d0) * m_sp + (size_t)(10u % d1) * (size_t)d2 + (size_t)(17u % d2)),
        (uint32_t)((size_t)(7u  % d0) * m_sp + (size_t)(15u % d1) * (size_t)d2 + (size_t)(63u % d2)),
        (uint32_t)((size_t)(11u % d0) * m_sp + (size_t)(22u % d1) * (size_t)d2 + (size_t)(99u % d2)),
        (uint32_t)((size_t)(14u % d0) * m_sp + (size_t)(29u % d1) * (size_t)d2 + (size_t)(5u  % d2))
    };
    const uint32_t bits_local[4] = {
        0x7F800001u,                   /* sNaN payload */
        SCAR_IEEE_F32_NEG_ZERO_BITS,   /* -0.0f */
        scar_f32_to_bits(-4321.25f),
        scar_f32_to_bits(9876.5f)
    };
    for (int s = 0; s < 4; ++s) {
        scar_st_u32(&cube[idx_local[s]], bits_local[s]);
        if (sp_idx  != NULL) sp_idx[s]  = idx_local[s];
        if (sp_bits != NULL) sp_bits[s] = bits_local[s];
    }
}

static inline void scar_test_fill_p4_szr6_dtype_buf(
    uint8_t* dst,
    size_t n_elems,
    uint32_t dt_code,
    int big_endian
) {
    if (dst == NULL || n_elems == 0u) return;
    const size_t esz = (size_t)scar_core_zarr_dtype_elem_bytes(dt_code);
    if (esz == 0u) return;
    for (size_t i = 0u; i < n_elems; ++i) {
        uint8_t le[16];
        memset(le, 0, sizeof(le));
        const double w = sin(0.11 * (double)i) + 0.35 * cos(0.07 * (double)i);
        switch (dt_code) {
            case SCAR_ZARR_DT_BOOL: le[0] = (i % 3u == 0u) ? 1u : 0u; break;
            case SCAR_ZARR_DT_I8:   { int8_t   v = (i == 0u) ? INT8_MIN  : ((i == 1u) ? INT8_MAX  : (int8_t)(40.0 * w)); memcpy(le, &v, 1u); break; }
            case SCAR_ZARR_DT_U8:   le[0] = (i == 0u) ? 0u : ((i == 1u) ? 255u : (uint8_t)(120.0 + 80.0 * w)); break;
            case SCAR_ZARR_DT_I16:  { int16_t  v = (i == 0u) ? INT16_MIN : ((i == 1u) ? INT16_MAX : (int16_t)(9000.0 * w)); memcpy(le, &v, 2u); break; }
            case SCAR_ZARR_DT_U16:  { uint16_t v = (i == 1u) ? UINT16_MAX : (uint16_t)(30000.0 + 15000.0 * w); memcpy(le, &v, 2u); break; }
            case SCAR_ZARR_DT_I32:  { int32_t  v = (i == 0u) ? INT32_MIN : ((i == 1u) ? INT32_MAX : (int32_t)(500000.0 * w)); memcpy(le, &v, 4u); break; }
            case SCAR_ZARR_DT_U32:  { uint32_t v = (i == 1u) ? UINT32_MAX : (uint32_t)(1000000.0 + 400000.0 * w); memcpy(le, &v, 4u); break; }
            case SCAR_ZARR_DT_I64:  { int64_t  v = (i == 0u) ? INT64_MIN : ((i == 1u) ? INT64_MAX : (int64_t)(1000000000LL * (int64_t)(100.0 * w))); memcpy(le, &v, 8u); break; }
            case SCAR_ZARR_DT_U64:  { uint64_t v = (i == 1u) ? UINT64_MAX : (uint64_t)(100000000000ULL + (uint64_t)((i + 1u) * 777777ULL)); memcpy(le, &v, 8u); break; }
            case SCAR_ZARR_DT_F16:  { uint16_t h = (i == 0u) ? 0x8000u : ((i == 1u) ? 0x7C00u : scar_f32_to_f16_bits((float)(5.0 * w))); scar_st_u16(le, h); break; }
            case SCAR_ZARR_DT_F32:  {
                uint32_t b = (i == 0u) ? SCAR_IEEE_F32_NEG_ZERO_BITS : ((i == 1u) ? 0x7F800001u : scar_f32_to_bits((float)(10.0 * w)));
                scar_st_u32(le, b);
                break;
            }
            case SCAR_ZARR_DT_F64:  {
                double v = ((i < 16u) ? 1e-120 : 1e+120) * (1.0 + 0.3 * w);
                uint64_t b = (i == 1u) ? 0x7FF0000000000001ULL : scar_f64_to_bits(v);
                scar_st_u64(le, b);
                break;
            }
            case SCAR_ZARR_DT_C64:  {
                scar_st_f32(le, (float)(3.0 * w));
                scar_st_f32(le + 4u, (float)(2.0 * cos(0.13 * (double)i)));
                break;
            }
            case SCAR_ZARR_DT_C128: {
                double r = 1e-25 * (1.0 + 0.2 * w), im = 1e-25 * (0.5 + 0.2 * cos(0.13 * (double)i));
                scar_st_u64(le, scar_f64_to_bits(r));
                scar_st_u64(le + 8u, scar_f64_to_bits(im));
                break;
            }
            default: break;
        }
        uint8_t* dst_e = dst + i * esz;
        if (esz == 1u) {
            dst_e[0] = le[0];
        } else if (dt_code == SCAR_ZARR_DT_C64) {
            scar_st_u32(dst_e,      scar_core_maybe_bswap32(scar_ld_u32(le),      big_endian));
            scar_st_u32(dst_e + 4u, scar_core_maybe_bswap32(scar_ld_u32(le + 4u), big_endian));
        } else if (dt_code == SCAR_ZARR_DT_C128) {
            scar_st_u64(dst_e,      scar_core_maybe_bswap64(scar_ld_u64(le),      big_endian));
            scar_st_u64(dst_e + 8u, scar_core_maybe_bswap64(scar_ld_u64(le + 8u), big_endian));
        } else if (esz == 2u) {
            scar_st_u16(dst_e, (uint16_t)scar_core_maybe_bswap16_u32(scar_ld_u16(le), big_endian));
        } else if (esz == 4u) {
            scar_st_u32(dst_e, scar_core_maybe_bswap32(scar_ld_u32(le), big_endian));
        } else {
            scar_st_u64(dst_e, scar_core_maybe_bswap64(scar_ld_u64(le), big_endian));
        }
    }
}

/* Single-source P5 adversarial SC2DSCAR v2 test matrix (shared by Metal T20 & CUDA Gate 11.13):
 * plants coastal zeros, -0.0f, +qNaN, sNaN (0x7F800001), +-Inf, 0x00000003u subnormal (~4.2e-45f),
 * pure Gate G0 row, 18-decade 1e-12 vs 1e+6 rows, and deterministic Zero-Gaussian harmonic field. */
static inline void scar_test_fill_p5_sci2d_adversarial_field(
    float* dst,
    uint32_t rows,
    uint32_t cols
) {
    if (dst == NULL || rows == 0u || cols == 0u) return;
    for (uint32_t r = 0u; r < rows; ++r) {
        float* row = dst + (size_t)r * (size_t)cols;
        if (r == 1u) {
            for (uint32_t c = 0u; c < cols; ++c) {
                uint32_t b = ((c & 7u) == 0u) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
                scar_st_u32(&row[c], b);
            }
            continue;
        }
        float scale = 1.0f;
        if (r == 2u) scale = 1.0e-12f;
        else if (r == 3u) scale = 1.0e+6f;
        for (uint32_t c = 0u; c < cols; ++c) {
            float v = scale * (1.25f * sinf(0.07f * (float)r + 0.11f * (float)c) +
                               0.65f * cosf(0.19f * (float)c - 0.05f * (float)r));
            row[c] = v;
        }
        if (r == 0u && cols >= 16u) {
            scar_st_u32(&row[0], 0x00000000u);
            scar_st_u32(&row[1], SCAR_IEEE_F32_NEG_ZERO_BITS);
            scar_st_u32(&row[2], SCAR_IEEE_F32_QNAN_BITS);
            scar_st_u32(&row[3], 0x7F800001u); /* sNaN payload */
            scar_st_u32(&row[4], 0x7F800000u); /* +Inf */
            scar_st_u32(&row[5], 0xFF800000u); /* -Inf */
            scar_st_u32(&row[6], 0x00000003u); /* ~4.2e-45f subnormal */
            scar_st_u32(&row[7], 0x00000000u);
        }
    }
}

/* Single-source P5-R2 compressible lossless adversarial matrix (shared by Metal T20 & CUDA Gate 11.13):
 * Exercises Challenger Exploit A (rm_f16 != 1 && cm_f16 != 1 single-rounding 0-ULP vs FP64) AND
 * Exploit B (2^-17 vs +FLT_MAX -> subnormal bscale ~2^-148 with zero FP32 truncation) while staying
 * strictly compressed (RAW_BYPASS == 0) via 29 Gate G0 rows. */
static inline void scar_test_fill_p5_compressible_lossless_field(
    float* dst,
    uint32_t rows,
    uint32_t cols
) {
    if (dst == NULL || rows < 4u || cols < 128u) return;
    memset(dst, 0, (size_t)rows * (size_t)cols * sizeof(float));
    dst[0] = ldexpf(1.0f, -17);
    for (uint32_t c = 64u; c < cols; ++c) dst[c] = FLT_MAX;
    for (uint32_t c = 0u; c < cols; ++c) {
        dst[(size_t)cols + c] = FLT_MAX;
        dst[(size_t)2u * cols + c] = 1.37f * sinf(0.13f * (float)c) + 0.71f * cosf(0.29f * (float)c);
    }
}

/* Single-source P5-R2 all-subnormal 1e-42f 3D cube (shared by Metal T20 & CUDA Gate 11.13 — Challenger #1) */
static inline void scar_test_fill_p5_subnormal_3d_cube(
    float* dst,
    uint32_t d0,
    uint32_t d1,
    uint32_t d2
) {
    if (dst == NULL || d0 == 0u || d1 == 0u || d2 == 0u) return;
    const size_t m_sp = (size_t)d1 * (size_t)d2;
    for (uint32_t t = 0u; t < d0; ++t) {
        for (uint32_t y = 0u; y < d1; ++y) {
            for (uint32_t x = 0u; x < d2; ++x) {
                dst[(size_t)t * m_sp + (size_t)y * (size_t)d2 + x] =
                    1.0e-42f * (1.0f + 0.5f * cosf(0.45f * (float)t + 0.11f * (float)x));
            }
        }
    }
}

/* Single-source atomic .npy v1/v2/v3 test writer (shared by test_c99_phase0 & test_scar_scientific_adversarial) */
static inline int scar_test_write_npy_file(
    const char* path,
    uint8_t ver_major,
    uint8_t ver_minor,
    const char* hdr_dict,
    const uint8_t* payload,
    size_t payload_len
) {
    if (path == NULL || hdr_dict == NULL) return -1;
    if (payload_len > 0u && payload == NULL) return -1;
    size_t dict_len = strlen(hdr_dict);
    if ((ver_major == 1u && dict_len > 65535u) || (ver_major != 1u && dict_len > (size_t)UINT32_MAX)) return -1;
    size_t prefix = (ver_major == 1u) ? 10u : 12u;
    size_t hdr_total = 0u, total = 0u;
    if (scar_checked_add_sz(prefix, dict_len, &hdr_total) != 0 ||
        scar_checked_add_sz(hdr_total, payload_len, &total) != 0) {
        return -1;
    }
    uint8_t* buf = (uint8_t*)malloc(total);
    if (!buf) return -1;
    memcpy(buf, "\x93NUMPY", 6u);
    buf[6] = ver_major;
    buf[7] = ver_minor;
    if (ver_major == 1u) {
        scar_st_le16(buf + 8u, (uint16_t)dict_len);
    } else {
        scar_st_le32(buf + 8u, (uint32_t)dict_len);
    }
    memcpy(buf + prefix, hdr_dict, dict_len);
    if (payload_len > 0u && payload != NULL) {
        memcpy(buf + prefix + dict_len, payload, payload_len);
    }
    int rc = scar_write_buffer_atomic(path, buf, total);
    free(buf);
    return rc;
}

static inline int scar_test_write_npy_f32(
    const char* path,
    const char* shape_tuple,
    const float* vals,
    size_t n
) {
    size_t pay_len = 0u;
    if (path == NULL || shape_tuple == NULL || vals == NULL || n == 0u ||
        scar_checked_mul_sz(n, 4u, &pay_len) != 0) {
        return -1;
    }
    char hdr[160];
    int hn = snprintf(hdr, sizeof(hdr), "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }   \n", shape_tuple);
    if (hn <= 0 || (size_t)hn >= sizeof(hdr)) return -1;
    uint8_t* pay = (uint8_t*)malloc(pay_len);
    if (!pay) return -1;
    for (size_t i = 0u; i < n; ++i) {
        uint32_t u = scar_ld_u32(&vals[i]);
        scar_st_le32(pay + i * 4u, u);
    }
    int rc = scar_test_write_npy_file(path, 1u, 0u, hdr, pay, pay_len);
    free(pay);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_TEST_COMMON_H */

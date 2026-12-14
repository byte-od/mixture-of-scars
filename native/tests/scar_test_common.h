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
#include <string.h>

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

static inline double scar_test_wall_sec(void) {
    return scar_monotonic_seconds();
}

static inline int scar_test_all_finite_f32(const float* x, size_t n) {
    if (x == NULL) return (n == 0u) ? 1 : 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!scar_isfinite_f32(x[i])) return 0;
    }
    return 1;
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
    if (na <= 1e-30 && nb <= 1e-30) return 1.0;
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static inline void scar_test_reseal_v9_hdr_payload_only(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(ScarFieldHeaderV9)) return;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    hdr.payload_crc32 = scar_crc32_compute(base + 64u, file_len - 64u, 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
}

static inline void scar_test_reseal_v9_crcs(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(ScarFieldHeaderV9)) return;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.desc_offset >= 64ULL && hdr.desc_offset <= (uint64_t)file_len &&
        (uint64_t)hdr.num_descriptors <= ((uint64_t)file_len - hdr.desc_offset) / sizeof(ScarTensorDescV9)) {
        for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
            size_t doff = (size_t)hdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9);
            ScarTensorDescV9 d;
            memcpy(&d, base + doff, sizeof(d));
            if (d.byte_offset >= 64ULL &&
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
    hdr.payload_crc32 = scar_crc32_compute(blob + sizeof(ScarContainerHeaderV6), blob_len - sizeof(ScarContainerHeaderV6), 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
    memcpy(blob, &hdr, sizeof(hdr));
}

static inline void scar_test_reseal_uscar_v2_crcs(uint8_t* base, size_t file_len) {
    if (base == NULL || file_len < sizeof(UScarHeaderV2)) return;
    UScarHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    hdr.payload_crc32 = scar_crc32_compute(base + 64u, file_len - 64u, 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(UScarHeaderV2, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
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

#ifdef __cplusplus
}
#endif

#endif /* SCAR_TEST_COMMON_H */

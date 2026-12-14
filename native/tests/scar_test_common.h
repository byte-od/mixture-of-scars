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

#ifdef __cplusplus
}
#endif

#endif /* SCAR_TEST_COMMON_H */

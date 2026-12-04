/*
 * native/src/c99/scar_zarr3_codec.c
 *
 * Standalone Zero-Dependency Zarr v3 Bytes-to-Bytes C Codec ("SZR6"):
 *   - Authenticated SZR6 wrapper header (dtype "<f4", ndim, shape, flags, CRC32)
 *   - Backed by .scar v6 (Sterbenz-Dekker 2^E + Gosset E8 / D4 VQ4 + uint64 Zero/NaN masks + 0-ULP spikes)
 *   - Universal anti-bloat raw chunk fallback (_ZFLAG_RAW_CHUNK) when incompressible in lossless mode
 */

#include "scar_api.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SCAR_ZFLAG_AUTH_V64  1u
#define SCAR_ZFLAG_RAW_CHUNK 2u

/* Internal .scar v6 helpers defined in scar_container.c */
extern size_t scar_v6_max_encoded_bytes(size_t numel);
extern size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
);
extern size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
);

/*
 * SZR6 1D <f4 binary prefix layout (exact 32 bytes, matching scar_codec/zarr_codec.py):
 *   [0..3]   magic "SZR6"
 *   [4..11]  dtype "<f4\0\0\0\0\0"
 *   [12..15] uint32_t ndim = 1
 *   [16..23] uint64_t shape0 = numel
 *   [24..27] uint32_t zflags
 *   [28..31] uint32_t wrap_crc32 (CRC32 over [0..27] chained with [32..EOF))
 */
static void scar_szr6_pack_prefix(uint8_t prefix28[28], uint64_t numel, uint32_t zflags) {
    memset(prefix28, 0, 28u);
    memcpy(prefix28 + 0, "SZR6", 4u);
    memcpy(prefix28 + 4, "<f4", 3u);
    uint32_t ndim = 1u;
    memcpy(prefix28 + 12, &ndim, sizeof(uint32_t));
    memcpy(prefix28 + 16, &numel, sizeof(uint64_t));
    memcpy(prefix28 + 24, &zflags, sizeof(uint32_t));
}

size_t scar_zarr3_encode_f32(
    const float* src,
    size_t numel,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    if (src == NULL || numel == 0 || !scar_isfinite_f32(max_rel_err)) {
        return 0;
    }
    if (numel > (SIZE_MAX - 32u) / sizeof(float)) {
        return 0;
    }
    size_t raw_bytes = numel * sizeof(float);
    int use_raw = (numel > 0x7FFFFFFFULL) ? 1 : 0;

    if (dst == NULL) {
        if (use_raw) {
            return 32u + raw_bytes;
        }
        size_t v6_worst = scar_v6_max_encoded_bytes(numel);
        if (v6_worst == 0u || v6_worst > SIZE_MAX - 32u) {
            return 0;
        }
        return 32u + ((v6_worst > raw_bytes) ? v6_worst : raw_bytes);
    }
    if (dst_cap <= 32u) {
        return 0;
    }

    uint8_t* tmp_v6 = NULL;
    size_t v6_len = 0u;
    if (!use_raw) {
        size_t v6_worst = scar_v6_max_encoded_bytes(numel);
        if (v6_worst == 0u) {
            use_raw = 1;
        } else {
            tmp_v6 = (uint8_t*)malloc(v6_worst);
            if (tmp_v6 == NULL) {
                return 0;
            }
            v6_len = scar_v6_encode_f32_to_buf(src, numel, use_e8 ? 1 : 0, max_rel_err, tmp_v6, v6_worst);
        }

        /* Universal anti-bloat guarantee in lossless mode (or if numel > uint32 cap / uint32 offset limit) */
        if (v6_len == 0 || (max_rel_err <= 0.0f && v6_len >= raw_bytes)) {
            use_raw = 1;
        }
    }

    size_t body_len = use_raw ? raw_bytes : v6_len;
    if (body_len > dst_cap - 32u) {
        free(tmp_v6);
        return 0;
    }

    uint32_t zflags = SCAR_ZFLAG_AUTH_V64 | (use_raw ? SCAR_ZFLAG_RAW_CHUNK : 0u);
    uint8_t prefix28[28];
    scar_szr6_pack_prefix(prefix28, (uint64_t)numel, zflags);

    const uint8_t* body_src = use_raw ? (const uint8_t*)(const void*)src : tmp_v6;
    uint32_t crc_meta = scar_crc32_compute(prefix28, 28u, 0u);
    uint32_t wrap_crc = scar_crc32_compute(body_src, body_len, crc_meta);

    memcpy(dst, prefix28, 28u);
    memcpy(dst + 28u, &wrap_crc, sizeof(uint32_t));
    memcpy(dst + 32u, body_src, body_len);

    free(tmp_v6);
    return 32u + body_len;
}

size_t scar_zarr3_decode_f32(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
) {
    if (src == NULL || src_len <= 32u) {
        return 0;
    }
    if (memcmp(src, "SZR6", 4u) != 0 || memcmp(src + 4u, "<f4\0\0\0\0\0", 8u) != 0) {
        return 0;
    }

    uint32_t ndim = 0u;
    memcpy(&ndim, src + 12u, sizeof(uint32_t));
    if (ndim == 0u || ndim > 8u) {
        return 0;
    }
    size_t meta_len = 16u + (size_t)ndim * sizeof(uint64_t) + sizeof(uint32_t);
    if (meta_len + sizeof(uint32_t) > src_len) {
        return 0;
    }

    uint64_t total_numel = 1ULL;
    for (uint32_t d = 0; d < ndim; ++d) {
        uint64_t dim_d = 0ULL;
        memcpy(&dim_d, src + 16u + (size_t)d * sizeof(uint64_t), sizeof(uint64_t));
        if (dim_d == 0ULL || dim_d > (1ULL << 34) / total_numel) {
            return 0;
        }
        total_numel *= dim_d;
    }
    if (total_numel > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return 0;
    }

    uint32_t zflags = 0u;
    uint32_t stored_crc = 0u;
    memcpy(&zflags, src + 16u + (size_t)ndim * sizeof(uint64_t), sizeof(uint32_t));
    memcpy(&stored_crc, src + meta_len, sizeof(uint32_t));

    const uint8_t* body = src + meta_len + sizeof(uint32_t);
    size_t body_len = src_len - (meta_len + sizeof(uint32_t));

    uint32_t calc_crc = scar_crc32_compute(body, body_len, scar_crc32_compute(src, meta_len, 0u));
    if (calc_crc != stored_crc) {
        return 0;
    }

    if ((zflags & SCAR_ZFLAG_RAW_CHUNK) != 0u) {
        size_t req_raw = (size_t)total_numel * sizeof(float);
        if (body_len != req_raw) {
            return 0;
        }
        if (dst == NULL) {
            return (size_t)total_numel;
        }
        if (dst_numel_cap < (size_t)total_numel) {
            return 0;
        }
        memcpy(dst, body, req_raw);
        return (size_t)total_numel;
    }

    size_t inner_n = scar_v6_decode_f32_from_buf(body, body_len, NULL, 0u);
    if (inner_n == 0u || inner_n != (size_t)total_numel) {
        return 0;
    }
    if (dst == NULL) {
        return inner_n;
    }
    if (dst_numel_cap < inner_n) {
        return 0;
    }
    return scar_v6_decode_f32_from_buf(body, body_len, dst, inner_n);
}

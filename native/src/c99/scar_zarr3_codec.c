/*
 * native/src/c99/scar_zarr3_codec.c
 *
 * Standalone Zero-Dependency Zarr v3 Bytes-to-Bytes C Codec ("SZR6"):
 *   - Authenticated SZR6 wrapper header (dtype "<f4", ndim, shape, flags, CRC32)
 *   - Backed by .scar v6 (Sterbenz-Dekker 2^E + Gosset E8 / D4 VQ4 + uint64 Zero/NaN masks + 0-ULP spikes)
 *   - Universal anti-bloat raw chunk fallback (_ZFLAG_RAW_CHUNK) when incompressible in lossless mode
 */

#include "scar_codec_internal.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SCAR_ZFLAG_AUTH_V64  1u
#define SCAR_ZFLAG_RAW_CHUNK 2u

/*
 * SZR6 1D <f4 binary prefix layout (exact 32 bytes, matching legacy/packages/scar_codec/zarr_codec.py):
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
    if (src == NULL || numel == 0 || !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    if ((uint64_t)numel > (1ULL << 34) || numel > (SIZE_MAX - 32u) / sizeof(float)) {
        return 0;
    }
    size_t raw_bytes = numel * sizeof(float);
    int use_raw = (numel > 0x7FFFFFFFULL) ? 1 : 0;

    if (dst == NULL) {
        return 32u + raw_bytes;
    }
    if (dst_cap <= 32u) {
        return 0;
    }

    size_t avail = dst_cap - 32u;
    size_t v6_len = 0u;
    if (!use_raw && raw_bytes > 1u) {
        /* Zero-bounce direct encode into dst + 32u capped at min(avail, raw_bytes - 1u):
         * any output >= raw_bytes triggers universal anti-bloat RAW_CHUNK fallback with 0 tmp_v6 malloc! */
        size_t v6_cap = (raw_bytes - 1u < avail) ? (raw_bytes - 1u) : avail;
        if (v6_cap >= 64u) {
            v6_len = scar_v6_encode_f32_to_buf(
                src, numel, use_e8 ? 1 : 0, max_rel_err, dst + 32u, v6_cap
            );
        }
        if (v6_len == 0u || v6_len >= raw_bytes) {
            use_raw = 1;
        }
    } else {
        use_raw = 1;
    }

    size_t body_len = use_raw ? raw_bytes : v6_len;
    if (body_len > avail) {
        return 0;
    }
    if (use_raw) {
        memcpy(dst + 32u, src, raw_bytes);
    }

    uint32_t zflags = SCAR_ZFLAG_AUTH_V64 | (use_raw ? SCAR_ZFLAG_RAW_CHUNK : 0u);
    uint8_t prefix28[28];
    scar_szr6_pack_prefix(prefix28, (uint64_t)numel, zflags);

    uint32_t crc_meta = scar_crc32_compute(prefix28, 28u, 0u);
    uint32_t wrap_crc = scar_crc32_compute(dst + 32u, body_len, crc_meta);

    memcpy(dst, prefix28, 28u);
    memcpy(dst + 28u, &wrap_crc, sizeof(uint32_t));
    return 32u + body_len;
}

static void scar_szr6_pack_prefix_2d(uint8_t prefix36[36], uint64_t rows, uint64_t cols, uint32_t zflags) {
    memset(prefix36, 0, 36u);
    memcpy(prefix36 + 0,  "SZR6", 4u);
    memcpy(prefix36 + 4,  "<f4",  3u);
    uint32_t ndim = 2u;
    memcpy(prefix36 + 12, &ndim,   sizeof(uint32_t));
    memcpy(prefix36 + 16, &rows,   sizeof(uint64_t));
    memcpy(prefix36 + 24, &cols,   sizeof(uint64_t));
    memcpy(prefix36 + 32, &zflags, sizeof(uint32_t));
}

size_t scar_zarr3_encode_2d_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u ||
        !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > (1ULL << 34) || numel64 > (uint64_t)((SIZE_MAX - 40u) / sizeof(float))) {
        return 0;
    }
    size_t numel = (size_t)numel64;
    size_t raw_bytes = numel * sizeof(float);
    int use_raw = (numel64 > 0x7FFFFFFFULL) ? 1 : 0;

    if (dst == NULL) {
        return 40u + raw_bytes;
    }
    if (dst_cap <= 40u) {
        return 0;
    }

    size_t avail = dst_cap - 40u;
    size_t v6_len = 0u;
    if (!use_raw && raw_bytes > 1u) {
        /* Zero-bounce direct 2D encode into dst + 40u capped at min(avail, raw_bytes - 1u) */
        size_t v6_cap = (raw_bytes - 1u < avail) ? (raw_bytes - 1u) : avail;
        if (v6_cap >= 128u) {
            v6_len = scar_v6_encode_2d_f32_with_arena(
                src, rows, cols, use_e8 ? 1 : 0, max_scar_rank, max_rel_err,
                dst + 40u, v6_cap, arena
            );
        }
        if (v6_len == 0u || v6_len >= raw_bytes) {
            use_raw = 1;
        }
    } else {
        use_raw = 1;
    }

    size_t body_len = use_raw ? raw_bytes : v6_len;
    if (body_len > avail) {
        return 0;
    }
    if (use_raw) {
        memcpy(dst + 40u, src, raw_bytes);
    }

    uint32_t zflags = SCAR_ZFLAG_AUTH_V64 | (use_raw ? SCAR_ZFLAG_RAW_CHUNK : 0u);
    uint8_t prefix36[36];
    scar_szr6_pack_prefix_2d(prefix36, (uint64_t)rows, (uint64_t)cols, zflags);

    uint32_t crc_meta = scar_crc32_compute(prefix36, 36u, 0u);
    uint32_t wrap_crc = scar_crc32_compute(dst + 40u, body_len, crc_meta);

    memcpy(dst, prefix36, 36u);
    memcpy(dst + 36u, &wrap_crc, sizeof(uint32_t));
    return 40u + body_len;
}

size_t scar_zarr3_encode_2d_f32(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_zarr3_encode_2d_f32_with_arena(
        src, rows, cols, use_e8, max_scar_rank, max_rel_err, dst, dst_cap, NULL
    );
}

size_t scar_zarr3_decode_f32_v1_internal(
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
    if (meta_len + sizeof(uint32_t) >= src_len) {
        return 0;
    }

    uint64_t total_numel = 1ULL;
    uint64_t dim0 = 0ULL, dim1 = 0ULL;
    for (uint32_t d = 0; d < ndim; ++d) {
        uint64_t dim_d = 0ULL;
        memcpy(&dim_d, src + 16u + (size_t)d * sizeof(uint64_t), sizeof(uint64_t));
        if (dim_d == 0ULL || dim_d > (1ULL << 34) / total_numel) {
            return 0;
        }
        if (d == 0u) dim0 = dim_d;
        else if (d == 1u) dim1 = dim_d;
        total_numel *= dim_d;
    }
    if (total_numel > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return 0;
    }

    uint32_t zflags = 0u;
    uint32_t stored_crc = 0u;
    memcpy(&zflags, src + 16u + (size_t)ndim * sizeof(uint64_t), sizeof(uint32_t));
    memcpy(&stored_crc, src + meta_len, sizeof(uint32_t));
    if ((zflags & ~(SCAR_ZFLAG_AUTH_V64 | SCAR_ZFLAG_RAW_CHUNK)) != 0u ||
        (zflags & SCAR_ZFLAG_AUTH_V64) == 0u) {
        return 0;
    }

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
    ScarContainerHeaderV6 inner_hdr;
    memcpy(&inner_hdr, body, sizeof(inner_hdr));
    if ((inner_hdr.flags & SCAR_V6_FLAG_2D_SCAR) != 0u) {
        if (ndim != 2u || body_len < 128u) {
            return 0;
        }
        ScarV6Scar2DHeader inner_2d;
        memcpy(&inner_2d, body + 64u, sizeof(inner_2d));
        if ((uint64_t)inner_2d.rows != dim0 || (uint64_t)inner_2d.cols != dim1) {
            return 0;
        }
    }
    if (dst == NULL) {
        return inner_n;
    }
    if (dst_numel_cap < inner_n) {
        return 0;
    }
    return scar_v6_decode_f32_from_buf(body, body_len, dst, inner_n);
}

size_t scar_zarr3_decode_f32(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
) {
    if (src == NULL || src_len <= 32u || memcmp(src, "SZR6", 4u) != 0) {
        return 0;
    }
    if (src_len >= 64u && memcmp(src + 4u, "<f4\0\0\0\0\0", 8u) != 0) {
        uint16_t ver_v2 = 0u;
        memcpy(&ver_v2, src + 4u, sizeof(ver_v2));
        if (ver_v2 == 2u) {
            return scar_zarr3_nd_decode_f32_contiguous_internal(src, src_len, NULL, dst, dst_numel_cap);
        }
    }
    return scar_zarr3_decode_f32_v1_internal(src, src_len, dst, dst_numel_cap);
}

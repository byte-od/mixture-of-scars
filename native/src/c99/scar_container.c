/*
 * native/src/c99/scar_container.c
 *
 * 64-Byte Aligned Zero-JSON / Zero-Pickle Binary Containers + Hardware/Table CRC32 + POSIX mmap:
 *   1. scar_crc32_compute (IEEE 802.3 0xEDB88320, ARMv8 CRC32 intrinsics + 256-entry table)
 *   2. scar_mmap_open / scar_mmap_close (MAP_SHARED writable / MAP_PRIVATE read-only)
 *   3. .scar v6 ("SCARv6\0\0") Sterbenz-Dekker 2^E + Gosset E8 / D4 VQ4 + uint64 Zero/NaN masks + 0-ULP spikes
 *   4. .stel ("SCARTEL1") Parameterized telemetry ring (unbounded num_layers & num_mos_experts)
 *   5. scar_default_config & scar_build_crystal_model_v9 (64B-aligned "SCARFDv9" crystal_only builder from T=0)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif

#include "scar_math_2e.h"
#include "scar_model_layout.h"

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* Internal cross-TU helpers in libscar_codec */
extern void scar_ensure_global_luts(void);
extern const float (*scar_get_canonical_e8_lut(void))[8];
extern uint8_t scar_conway_sloane_encode_vec8_fast(const float x_raw[8]);
extern float scar_simd_dot_f32(const float* a, const float* b, int n);
extern void scar_jacobi_svd_tall_f64(int rows, int cols, const double* w_in, double* u_out, double* s_out, double* v_out);

/* ============================================================================
 * 1. IEEE 802.3 CRC32 (0xEDB88320) — Hardware ARMv8 CRC32 or 256-Entry Table
 * ============================================================================ */

#if !defined(__ARM_FEATURE_CRC32)
static uint32_t g_crc32_lut[8][256];
static int g_crc32_state = 0; /* 0 = uninit, 1 = building, 2 = ready */

static void scar_init_crc32_lut(void) {
    if (__atomic_load_n(&g_crc32_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_crc32_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            }
            g_crc32_lut[0][i] = c;
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = g_crc32_lut[0][i];
            for (int k = 1; k < 8; ++k) {
                c = g_crc32_lut[0][c & 0xFFu] ^ (c >> 8);
                g_crc32_lut[k][i] = c;
            }
        }
        __atomic_store_n(&g_crc32_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_crc32_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}
#endif

uint32_t scar_crc32_compute(const void* data, size_t len, uint32_t seed) {
    if (data == NULL || len == 0) {
        return seed;
    }
    uint32_t crc = ~seed;
    const uint8_t* p = (const uint8_t*)data;

#if defined(__ARM_FEATURE_CRC32)
    /* IEEE 802.3 polynomial 0xEDB88320 hardware instructions (__crc32d/w/h/b) */
    while (len >= 8u) {
        uint64_t v64;
        memcpy(&v64, p, sizeof(uint64_t));
        crc = __crc32d(crc, v64);
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t v32;
        memcpy(&v32, p, sizeof(uint32_t));
        crc = __crc32w(crc, v32);
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t v16;
        memcpy(&v16, p, sizeof(uint16_t));
        crc = __crc32h(crc, v16);
        p += 2u;
        len -= 2u;
    }
    if (len >= 1u) {
        crc = __crc32b(crc, *p);
    }
#else
    /* Slicing-by-8 IEEE 802.3 CRC32 (~4.5 GB/s on little-endian x86_64) */
    scar_init_crc32_lut();
    while (len >= 8u) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4u);
        memcpy(&hi, p + 4u, 4u);
        lo ^= crc;
        crc = g_crc32_lut[7][lo & 0xFFu] ^
              g_crc32_lut[6][(lo >> 8) & 0xFFu] ^
              g_crc32_lut[5][(lo >> 16) & 0xFFu] ^
              g_crc32_lut[4][(lo >> 24) & 0xFFu] ^
              g_crc32_lut[3][hi & 0xFFu] ^
              g_crc32_lut[2][(hi >> 8) & 0xFFu] ^
              g_crc32_lut[1][(hi >> 16) & 0xFFu] ^
              g_crc32_lut[0][(hi >> 24) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ g_crc32_lut[0][(crc ^ p[i]) & 0xFFu];
    }
#endif
    return ~crc;
}

/* ============================================================================
 * 2. POSIX Zero-Copy Mmap Helper
 * ============================================================================ */

int scar_mmap_open(const char* path, int writable, ScarMmapView* out_view) {
    if (path == NULL || out_view == NULL) {
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));
    out_view->fd = -1;

    int oflags = writable ? O_RDWR : O_RDONLY;
    int fd = open(path, oflags);
    if (fd < 0) {
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }

    size_t sz = (size_t)st.st_size;
    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    int mflags = writable ? MAP_SHARED : MAP_PRIVATE;
    void* ptr = mmap(NULL, sz, prot, mflags, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return -1;
    }

    out_view->base_ptr = ptr;
    out_view->byte_len = sz;
    out_view->fd = fd;
    out_view->writable = writable ? 1 : 0;
    return 0;
}

void scar_mmap_close(ScarMmapView* view) {
    if (view == NULL) {
        return;
    }
    if (view->base_ptr != NULL && view->base_ptr != MAP_FAILED && view->byte_len > 0) {
        if (view->writable) {
            msync(view->base_ptr, view->byte_len, MS_SYNC);
        }
        munmap(view->base_ptr, view->byte_len);
    }
    if (view->fd >= 0) {
        close(view->fd);
    }
    memset(view, 0, sizeof(*view));
    view->fd = -1;
}

const char* scar_resolve_tmpdir(void) {
    const char* env_test = getenv("SCAR_TEST_TMPDIR");
    if (env_test != NULL && env_test[0] != '\0') {
        (void)mkdir(env_test, 0755);
        return env_test;
    }
    if (access("/tmp", W_OK) == 0) {
        return "/tmp";
    }
    const char* env_sys = getenv("TMPDIR");
    if (env_sys != NULL && env_sys[0] != '\0' && access(env_sys, W_OK) == 0) {
        return env_sys;
    }
    (void)mkdir("build", 0755);
    (void)mkdir("build/test_tmp", 0755);
    if (access("build/test_tmp", W_OK) == 0) {
        return "build/test_tmp";
    }
    return ".";
}

int scar_make_tmp_path(char* out_path, size_t out_cap, const char* filename) {
    if (out_path == NULL || out_cap < 4u || filename == NULL || filename[0] == '\0') {
        return -1;
    }
    while (*filename == '/') {
        ++filename;
    }
    if (filename[0] == '\0') {
        return -1;
    }
    const char* dir = scar_resolve_tmpdir();
    size_t dlen = strlen(dir);
    while (dlen > 1u && dir[dlen - 1u] == '/') {
        --dlen;
    }
    size_t flen = strlen(filename);
    if (dlen >= out_cap || flen >= out_cap - dlen - 1u) {
        out_path[0] = '\0';
        return -1;
    }
    memcpy(out_path, dir, dlen);
    out_path[dlen] = '/';
    memcpy(out_path + dlen + 1u, filename, flen + 1u);
    return 0;
}

int scar_fmt_tmp_path(char* out_path, size_t out_cap, const char* fmt, ...) {
    if (out_path == NULL || out_cap < 4u || fmt == NULL) {
        return -1;
    }
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    if (n <= 0 || (size_t)n >= sizeof(name)) {
        out_path[0] = '\0';
        return -1;
    }
    return scar_make_tmp_path(out_path, out_cap, name);
}

int scar_write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t nw = write(fd, p, rem);
        if (nw <= 0) return -1;
        p += (size_t)nw;
        rem -= (size_t)nw;
    }
    return 0;
}

/* ============================================================================
 * 3. Canonical D4 / F4 24-Cell 4D VQ4 LUT [256][4] (Zero-Gaussian)
 * ============================================================================ */

static float g_d4_lut256[256][4];
static int g_d4_state = 0; /* 0 = uninit, 1 = building, 2 = ready */

static void scar_ensure_d4_lut256(void) {
    if (__atomic_load_n(&g_d4_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_d4_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        memset(g_d4_lut256, 0, sizeof(g_d4_lut256));
        /* Index 0: Vacuum (0,0,0,0) */
        int idx = 1;
        /* 1..240: 24-cell minimal vectors across 5 log-spaced concentric shells (32x intra-block dynamic range) */
        static const float shells[5] = {0.08f, 0.22f, 0.55f, 1.25f, 2.60f};
        for (int sh = 0; sh < 5 && idx < 256; ++sh) {
            float sc = shells[sh];
            /* 24 D4 roots: two +-1 * sc, two 0 */
            for (int i = 0; i < 4 && idx < 256; ++i) {
                for (int j = i + 1; j < 4 && idx < 256; ++j) {
                    for (int s0 = -1; s0 <= 1 && idx < 256; s0 += 2) {
                        for (int s1 = -1; s1 <= 1 && idx < 256; s1 += 2) {
                            g_d4_lut256[idx][i] = (float)s0 * sc;
                            g_d4_lut256[idx][j] = (float)s1 * sc;
                            ++idx;
                        }
                    }
                }
            }
            /* 16 spinors (+-0.7071 * sc)^4 and 8 axes (+-1.4142 * sc, 0, 0, 0) */
            for (int m = 0; m < 16 && idx < 256; ++m) {
                for (int d = 0; d < 4; ++d) {
                    g_d4_lut256[idx][d] = ((m >> d) & 1) ? (-0.70710678f * sc) : (0.70710678f * sc);
                }
                ++idx;
            }
            for (int d = 0; d < 4 && idx < 256; ++d) {
                g_d4_lut256[idx][d] = 1.41421356f * sc;
                ++idx;
                if (idx < 256) {
                    g_d4_lut256[idx][d] = -1.41421356f * sc;
                    ++idx;
                }
            }
        }
        while (idx < 256) {
            double ph = 0.618033988749895 * (double)idx;
            for (int d = 0; d < 4; ++d) {
                g_d4_lut256[idx][d] = (float)cos(6.283185307179586 * (ph * (double)(d + 1)));
            }
            ++idx;
        }
        __atomic_store_n(&g_d4_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_d4_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}

static uint8_t scar_encode_d4_vec4(const float x[4]) {
    scar_ensure_d4_lut256();
    float best_d2 = FLT_MAX;
    uint8_t best_c = 0u;
    for (int c = 0; c < 256; ++c) {
        float d0 = x[0] - g_d4_lut256[c][0];
        float d1 = x[1] - g_d4_lut256[c][1];
        float d2 = x[2] - g_d4_lut256[c][2];
        float d3 = x[3] - g_d4_lut256[c][3];
        float dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        if (dist2 < best_d2) {
            best_d2 = dist2;
            best_c = (uint8_t)c;
        }
    }
    return best_c;
}

/* ============================================================================
 * 4. .scar v6 Block Codec Container ("SCARv6\0\0") Serialize & Deserialize
 * ============================================================================ */

#define SCAR_V6_FLAG_ZERO_MASK 0x01u
#define SCAR_V6_FLAG_NAN_MASK  0x02u
#define SCAR_V6_FLAG_F32_SPIKE 0x04u
#define SCAR_V6_FLAG_HAS_EXP2E 0x08u

typedef struct {
    uint32_t idx;
    uint32_t exact_bits;
} ScarSpikeExactV6;

size_t scar_v6_max_encoded_bytes(size_t numel) {
    if (numel == 0u || numel > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t n_blocks = (numel + 63u) >> 6;
    if (n_blocks == 0u) n_blocks = 1u;
    size_t fixed_part = 64u
        + SCAR_ALIGN64(n_blocks * 16u)
        + SCAR_ALIGN64(n_blocks * sizeof(float))
        + SCAR_ALIGN64(n_blocks * 2u * sizeof(uint64_t))
        + 128u;
    if (fixed_part > (size_t)UINT32_MAX) {
        return 0u;
    }
    if (numel > (SIZE_MAX - fixed_part - 63u) / sizeof(ScarSpikeExactV6)) {
        return 0u;
    }
    return fixed_part + SCAR_ALIGN64(numel * sizeof(ScarSpikeExactV6));
}

size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    if (src == NULL || numel == 0 || numel > 0x7FFFFFFFULL || !scar_isfinite_f32(max_rel_err)) {
        return 0;
    }
    size_t worst = scar_v6_max_encoded_bytes(numel);
    if (worst == 0u) {
        return 0;
    }
    if (dst == NULL) {
        return worst;
    }
    if (dst_cap < 64u) {
        return 0;
    }

    scar_ensure_global_luts();
    scar_ensure_d4_lut256();
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();

    const int use_e8 = (codec_mode != 0) ? 1 : 0;
    const size_t num_blocks = (numel + 63u) >> 6;
    const size_t code_bytes_per_blk = use_e8 ? 8u : 16u;

    /* Global Sterbenz-Dekker 2^E power-of-two scaling across finite values */
    float amax = 0.0f;
    int any_nan = 0;
    for (size_t i = 0; i < numel; ++i) {
        uint32_t b = scar_f32_to_bits(src[i]);
        uint32_t mag = b & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) {
            any_nan = 1;
        } else if (mag < 0x7F800000u) {
            float av = fabsf(src[i]);
            if (av > amax) amax = av;
        }
    }

    float s1, s2, inv_s1, inv_s2;
    int e_exp = 0, is_all_zero = 0;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_all_zero);

    size_t codes_bytes = SCAR_ALIGN64(num_blocks * code_bytes_per_blk);
    size_t scales_bytes = SCAR_ALIGN64(num_blocks * sizeof(float));
    size_t masks_words = num_blocks * (any_nan ? 2u : 1u);
    size_t masks_bytes = SCAR_ALIGN64(masks_words * sizeof(uint64_t));

    size_t codes_off = 64u;
    size_t scales_off = codes_off + codes_bytes;
    size_t masks_off = scales_off + scales_bytes;
    size_t spikes_off = masks_off + masks_bytes;
    if (spikes_off > dst_cap || spikes_off > (size_t)UINT32_MAX) {
        return 0;
    }

    const int unaligned_dst = (((uintptr_t)dst & 7u) != 0u) ? 1 : 0;
    void* bounce_raw = NULL;
    uint8_t* work_dst = dst;
    size_t work_cap = dst_cap;
    if (unaligned_dst) {
        work_cap = (dst_cap < worst) ? dst_cap : worst;
        if (posix_memalign(&bounce_raw, 64u, work_cap) != 0 || bounce_raw == NULL) {
            return 0;
        }
        work_dst = (uint8_t*)bounce_raw;
    }

    memset(work_dst, 0, spikes_off);
    uint8_t* codes_ptr = work_dst + codes_off;
    float* scales_ptr = (float*)(void*)(work_dst + scales_off);
    uint64_t* zero_masks = (uint64_t*)(void*)(work_dst + masks_off);
    uint64_t* nan_masks = any_nan ? (zero_masks + num_blocks) : NULL;

    ScarSpikeExactV6* spikes_tmp = (ScarSpikeExactV6*)malloc(numel * sizeof(ScarSpikeExactV6));
    if (spikes_tmp == NULL) {
        free(bounce_raw);
        return 0;
    }
    size_t num_spikes = 0;

    for (size_t blk = 0; blk < num_blocks; ++blk) {
        size_t base_idx = blk << 6;
        size_t valid_len = numel - base_idx;
        if (valid_len > 64u) valid_len = 64u;

        float x_scaled[64];
        uint64_t zm = 0ULL;
        uint64_t nm = 0ULL;
        double sum_sq = 0.0;

        for (size_t i = 0; i < 64u; ++i) {
            if (i < valid_len) {
                float raw = src[base_idx + i];
                uint32_t bits = scar_f32_to_bits(raw);
                uint32_t mag = bits & 0x7FFFFFFFu;
                if (mag > 0x7F800000u) {
                    nm |= (1ULL << i);
                    x_scaled[i] = 0.0f;
                } else if (mag == 0x7F800000u) {
                    /* +-Inf handled via exact spike */
                    x_scaled[i] = 0.0f;
                } else if (mag == 0u) {
                    zm |= (1ULL << i);
                    x_scaled[i] = 0.0f;
                } else {
                    float xs = is_all_zero ? 0.0f : ((raw * s1) * s2);
                    x_scaled[i] = xs;
                    sum_sq += (double)xs * (double)xs;
                }
            } else {
                zm |= (1ULL << i);
                x_scaled[i] = 0.0f;
            }
        }
        zero_masks[blk] = zm;
        if (nan_masks != NULL) {
            nan_masks[blk] = nm;
        }

        float rec_scaled[64];
        if (sum_sq <= 0.0 || is_all_zero) {
            scales_ptr[blk] = 0.0f;
            memset(rec_scaled, 0, sizeof(rec_scaled));
        } else if (use_e8) {
            float z_rot[64];
            memcpy(z_rot, x_scaled, sizeof(z_rot));
            scar_simd_fwht64_batch_f32(z_rot, 1u, NULL);

            float max_z = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float az = fabsf(z_rot[i]);
                if (az > max_z) max_z = az;
            }
            float sc_init = (max_z > 1e-30f) ? (max_z / 3.67695526f) : 1.0f;
            float inv_sc = 1.0f / sc_init;

            uint8_t* c8 = codes_ptr + (blk << 3);
            float u_hat[64];
            double dot_zu = 0.0, dot_uu = 0.0;
            for (int g = 0; g < 8; ++g) {
                float v8[8];
                for (int d = 0; d < 8; ++d) {
                    v8[d] = z_rot[(g << 3) + d] * inv_sc;
                }
                uint8_t code = scar_conway_sloane_encode_vec8_fast(v8);
                c8[g] = code;
                const float* lu = lut_e8[code];
                for (int d = 0; d < 8; ++d) {
                    u_hat[(g << 3) + d] = lu[d];
                    dot_zu += (double)z_rot[(g << 3) + d] * (double)lu[d];
                    dot_uu += (double)lu[d] * (double)lu[d];
                }
            }
            float sc_opt = (dot_uu > 0.0 && dot_zu > 0.0) ? (float)(dot_zu / dot_uu) : 0.0f;
            scales_ptr[blk] = sc_opt;
            if (sc_opt == 0.0f) {
                memset(c8, 0, 8u);
                memset(rec_scaled, 0, sizeof(rec_scaled));
            } else {
                for (int i = 0; i < 64; ++i) rec_scaled[i] = u_hat[i] * sc_opt;
                scar_simd_fwht64_batch_f32(rec_scaled, 1u, NULL);
            }
        } else {
            /* Codec mode 0: Canonical D4 / F4 24-cell VQ4 (16 bytes per 64-float block) */
            float z_rot[64];
            memcpy(z_rot, x_scaled, sizeof(z_rot));
            scar_simd_fwht64_batch_f32(z_rot, 1u, NULL);

            float max_z = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float az = fabsf(z_rot[i]);
                if (az > max_z) max_z = az;
            }
            float sc_init = (max_z > 1e-30f) ? (max_z / 3.67695526f) : 1.0f;
            float inv_sc = 1.0f / sc_init;

            uint8_t* c16 = codes_ptr + (blk << 4);
            float u_hat[64];
            double dot_zu = 0.0, dot_uu = 0.0;
            for (int g = 0; g < 16; ++g) {
                float v4[4];
                for (int d = 0; d < 4; ++d) v4[d] = z_rot[(g << 2) + d] * inv_sc;
                uint8_t code = scar_encode_d4_vec4(v4);
                c16[g] = code;
                const float* lu = g_d4_lut256[code];
                for (int d = 0; d < 4; ++d) {
                    u_hat[(g << 2) + d] = lu[d];
                    dot_zu += (double)z_rot[(g << 2) + d] * (double)lu[d];
                    dot_uu += (double)lu[d] * (double)lu[d];
                }
            }
            float sc_opt = (dot_uu > 0.0 && dot_zu > 0.0) ? (float)(dot_zu / dot_uu) : 0.0f;
            scales_ptr[blk] = sc_opt;
            if (sc_opt == 0.0f) {
                memset(c16, 0, 16u);
                memset(rec_scaled, 0, sizeof(rec_scaled));
            } else {
                for (int i = 0; i < 64; ++i) rec_scaled[i] = u_hat[i] * sc_opt;
                scar_simd_fwht64_batch_f32(rec_scaled, 1u, NULL);
            }
        }

        /* Reconstruct physical values & emit exact 0-ULP / bounded-error spikes */
        for (size_t i = 0; i < valid_len; ++i) {
            if ((nm >> i) & 1ULL) {
                continue;
            }
            float orig = src[base_idx + i];
            uint32_t orig_bits = scar_f32_to_bits(orig);
            uint32_t mag = orig_bits & 0x7FFFFFFFu;

            float rec_val;
            if ((zm >> i) & 1ULL) {
                rec_val = 0.0f;
            } else if (is_all_zero) {
                rec_val = 0.0f;
            } else {
                /* Clamp in FP64 before casting so overshoot near +-FLT_MAX never overflows */
                double rd = ((double)rec_scaled[i] * (double)inv_s1) * (double)inv_s2;
                if (rd > (double)FLT_MAX) rd = (double)FLT_MAX;
                else if (rd < -(double)FLT_MAX) rd = -(double)FLT_MAX;
                rec_val = (float)rd;
            }

            int need_spike = 0;
            if (mag == 0x7F800000u) {
                need_spike = 1; /* +-Inf */
            } else if (max_rel_err <= 0.0f) {
                if (scar_f32_to_bits(rec_val) != orig_bits) {
                    need_spike = 1;
                }
            } else {
                double err = fabs((double)rec_val - (double)orig);
                double ref = (amax > 0.0f) ? (double)amax : 1.0;
                if (err > (double)max_rel_err * ref) {
                    need_spike = 1;
                }
            }

            if (need_spike) {
                spikes_tmp[num_spikes].idx = (uint32_t)(base_idx + i);
                spikes_tmp[num_spikes].exact_bits = orig_bits;
                ++num_spikes;
            }
        }
    }

    size_t spikes_bytes = SCAR_ALIGN64(num_spikes * sizeof(ScarSpikeExactV6));
    size_t total_bytes = spikes_off + spikes_bytes;
    if (total_bytes > work_cap) {
        free(spikes_tmp);
        free(bounce_raw);
        return 0;
    }

    memset(work_dst + spikes_off, 0, spikes_bytes);
    if (num_spikes > 0) {
        memcpy(work_dst + spikes_off, spikes_tmp, num_spikes * sizeof(ScarSpikeExactV6));
    }
    free(spikes_tmp);

    uint32_t flags = SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_HAS_EXP2E;
    if (any_nan) {
        flags |= SCAR_V6_FLAG_NAN_MASK;
    }
    uint16_t exp_u16 = (uint16_t)(int16_t)e_exp;
    flags |= ((uint32_t)exp_u16 << 16);

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version = 6u;
    hdr.codec_mode = (uint32_t)use_e8;
    hdr.num_blocks = (uint32_t)num_blocks;
    hdr.orig_numel = (uint32_t)numel;
    hdr.num_spikes = (uint32_t)num_spikes;
    hdr.flags = flags;
    hdr.global_scale_2e = is_all_zero ? 1.0f : (inv_s1 * inv_s2);
    hdr.codes_offset = (uint32_t)codes_off;
    hdr.max_rel_err = max_rel_err;
    hdr.scales_offset = (uint32_t)scales_off;
    hdr.masks_offset = (uint32_t)masks_off;
    hdr.spikes_offset = (uint32_t)spikes_off;
    hdr.payload_crc32 = scar_crc32_compute(work_dst + 64u, total_bytes - 64u, 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);

    memcpy(work_dst, &hdr, sizeof(hdr));
    if (unaligned_dst) {
        memcpy(dst, work_dst, total_bytes);
        free(bounce_raw);
    }
    return total_bytes;
}

size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
) {
    if (src == NULL || src_len < 64u) {
        return 0;
    }
    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARv6\0\0", 8u) != 0 || hdr.version != 6u) {
        return 0;
    }
    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) {
        return 0;
    }
    uint32_t calc_pay_crc = scar_crc32_compute(src + 64u, src_len - 64u, 0u);
    if (calc_pay_crc != hdr.payload_crc32) {
        return 0;
    }

    size_t numel = (size_t)hdr.orig_numel;
    size_t num_blocks = (size_t)hdr.num_blocks;
    if (numel == 0 || ((numel + 63u) >> 6) != num_blocks ||
        !scar_isfinite_f32(hdr.max_rel_err) || !scar_isfinite_f32(hdr.global_scale_2e)) {
        return 0;
    }

    int use_e8 = (hdr.codec_mode != 0u) ? 1 : 0;
    size_t code_bytes = num_blocks * (use_e8 ? 8u : 16u);
    size_t scale_bytes = num_blocks * sizeof(float);
    int has_nan = (hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u;
    size_t mask_bytes = num_blocks * (has_nan ? 2u : 1u) * sizeof(uint64_t);
    size_t spike_bytes = (size_t)hdr.num_spikes * sizeof(ScarSpikeExactV6);

    if ((size_t)hdr.codes_offset < 64u || (size_t)hdr.codes_offset > src_len || code_bytes > src_len - (size_t)hdr.codes_offset ||
        (size_t)hdr.scales_offset < 64u || (size_t)hdr.scales_offset > src_len || scale_bytes > src_len - (size_t)hdr.scales_offset ||
        (size_t)hdr.masks_offset < 64u || (size_t)hdr.masks_offset > src_len || mask_bytes > src_len - (size_t)hdr.masks_offset ||
        (size_t)hdr.spikes_offset < 64u || (size_t)hdr.spikes_offset > src_len || spike_bytes > src_len - (size_t)hdr.spikes_offset ||
        (hdr.scales_offset & 3u) != 0u || (hdr.masks_offset & 7u) != 0u || (hdr.spikes_offset & 3u) != 0u) {
        return 0;
    }
    {
        ScarSpan64 v6_spans[5];
        v6_spans[0].lo = 0ULL;                       v6_spans[0].hi = 64ULL;
        v6_spans[1].lo = (uint64_t)hdr.codes_offset;  v6_spans[1].hi = (uint64_t)hdr.codes_offset + (uint64_t)code_bytes;
        v6_spans[2].lo = (uint64_t)hdr.scales_offset; v6_spans[2].hi = (uint64_t)hdr.scales_offset + (uint64_t)scale_bytes;
        v6_spans[3].lo = (uint64_t)hdr.masks_offset;  v6_spans[3].hi = (uint64_t)hdr.masks_offset + (uint64_t)mask_bytes;
        v6_spans[4].lo = (uint64_t)hdr.spikes_offset; v6_spans[4].hi = (uint64_t)hdr.spikes_offset + (uint64_t)spike_bytes;
        if (!scar_spans64_verify_disjoint(v6_spans, 5u)) {
            return 0;
        }
    }
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        float sc_chk = 0.0f;
        memcpy(&sc_chk, src + (size_t)hdr.scales_offset + blk * sizeof(float), sizeof(float));
        if (!scar_isfinite_f32(sc_chk)) {
            return 0;
        }
    }
    if (dst == NULL) {
        return numel;
    }
    if (dst_numel_cap < numel) {
        return 0;
    }

    uint8_t* aligned_bounce = NULL;
    const uint8_t* work_src = src;
    if (((uintptr_t)src & 7u) != 0u) {
        void* bounce_raw = NULL;
        if (posix_memalign(&bounce_raw, 64u, src_len) != 0 || bounce_raw == NULL) {
            return 0;
        }
        aligned_bounce = (uint8_t*)bounce_raw;
        memcpy(aligned_bounce, src, src_len);
        work_src = aligned_bounce;
    }

    const uint8_t* codes_ptr = work_src + hdr.codes_offset;
    const float* scales_ptr = (const float*)(const void*)(work_src + hdr.scales_offset);
    const uint64_t* zero_masks = (const uint64_t*)(const void*)(work_src + hdr.masks_offset);
    const uint64_t* nan_masks = has_nan ? (zero_masks + num_blocks) : NULL;
    const ScarSpikeExactV6* spikes = (const ScarSpikeExactV6*)(const void*)(work_src + hdr.spikes_offset);

    float inv_s1 = hdr.global_scale_2e;
    float inv_s2 = 1.0f;
    if (hdr.flags & SCAR_V6_FLAG_HAS_EXP2E) {
        int e_exp = (int)(int16_t)(uint16_t)(hdr.flags >> 16);
        int e1 = e_exp / 2;
        int e2 = e_exp - e1;
        inv_s1 = scar_pow2_exact_f32(e1);
        inv_s2 = scar_pow2_exact_f32(e2);
    }

    scar_ensure_d4_lut256();

    for (size_t blk = 0; blk < num_blocks; ++blk) {
        size_t base_idx = blk << 6;
        size_t valid_len = numel - base_idx;
        if (valid_len > 64u) valid_len = 64u;

        float buf64[64];
        double blk_post_sc = 1.0;
        if (use_e8) {
            float sc = scales_ptr[blk];
            if (fabsf(sc) > 1e35f) {
                float one_sc = 1.0f;
                int64_t zero_idx = 0;
                scar_e8_blocks_gather_f32(
                    codes_ptr + (blk << 3),
                    &one_sc,
                    (zero_masks != NULL) ? (zero_masks + blk) : NULL,
                    &zero_idx,
                    1u,
                    buf64
                );
                blk_post_sc = (double)sc;
            } else {
                int64_t b_idx = (int64_t)blk;
                scar_e8_blocks_gather_f32(codes_ptr, scales_ptr, zero_masks, &b_idx, 1u, buf64);
            }
        } else {
            float sc = scales_ptr[blk];
            uint64_t zm = zero_masks[blk];
            if (sc == 0.0f || zm == ~0ULL) {
                memset(buf64, 0, sizeof(buf64));
            } else {
                int post_sc = (fabsf(sc) > 1e35f) ? 1 : 0;
                float sc_pre = post_sc ? 1.0f : sc;
                if (post_sc) blk_post_sc = (double)sc;
                const uint8_t* c16 = codes_ptr + (blk << 4);
                for (int g = 0; g < 16; ++g) {
                    const float* lu = g_d4_lut256[c16[g]];
                    for (int d = 0; d < 4; ++d) {
                        buf64[(g << 2) + d] = lu[d] * sc_pre;
                    }
                }
                scar_simd_fwht64_batch_f32(buf64, 1u, NULL);
                if (zm != 0ULL) {
                    for (int i = 0; i < 64; ++i) {
                        if ((zm >> i) & 1ULL) buf64[i] = 0.0f;
                    }
                }
            }
        }

        uint64_t zm = zero_masks[blk];
        uint64_t nm = (nan_masks != NULL) ? nan_masks[blk] : 0ULL;
        for (size_t i = 0; i < valid_len; ++i) {
            if ((nm >> i) & 1ULL) {
                dst[base_idx + i] = scar_bits_to_f32(0x7FC00000u);
            } else if ((zm >> i) & 1ULL) {
                dst[base_idx + i] = 0.0f;
            } else {
                double rd = (((double)buf64[i] * blk_post_sc) * (double)inv_s1) * (double)inv_s2;
                if (rd > (double)FLT_MAX) rd = (double)FLT_MAX;
                else if (rd < -(double)FLT_MAX) rd = -(double)FLT_MAX;
                dst[base_idx + i] = (float)rd;
            }
        }
    }

    for (uint32_t s = 0; s < hdr.num_spikes; ++s) {
        uint32_t idx = spikes[s].idx;
        if (idx < numel) {
            dst[idx] = scar_bits_to_f32(spikes[s].exact_bits);
        }
    }
    if (aligned_bounce != NULL) {
        free(aligned_bounce);
    }
    return numel;
}

int scar_v6_write_file(const char* path, const float* src, size_t numel, int codec_mode, float max_rel_err) {
    if (path == NULL || src == NULL || numel == 0) return -1;
    size_t cap = scar_v6_max_encoded_bytes(numel);
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) return -1;
    size_t len = scar_v6_encode_f32_to_buf(src, numel, codec_mode, max_rel_err, buf, cap);
    if (len == 0) {
        free(buf);
        return -1;
    }
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        free(buf);
        return -1;
    }
    int rc = scar_write_all_fd(fd, buf, len);
    close(fd);
    free(buf);
    return rc;
}

int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel) {
    if (path == NULL || out_data == NULL || out_numel == NULL) return -1;
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    size_t n = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, 0);
    if (n == 0) {
        scar_mmap_close(&mv);
        return -1;
    }
    float* arr = (float*)malloc(n * sizeof(float));
    if (arr == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    size_t dec = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, arr, n);
    scar_mmap_close(&mv);
    if (dec != n) {
        free(arr);
        return -1;
    }
    *out_data = arr;
    *out_numel = n;
    return 0;
}

/* ============================================================================
 * 5. .stel ("SCARTEL1") Parameterized Binary Telemetry Ring Helper
 * ============================================================================ */

static int scar_stel_validate_layout(const ScarTelemetryHeaderV1* hdr, size_t byte_len) {
    if (hdr == NULL || byte_len < 64u) {
        return -1;
    }
    if (memcmp(hdr->magic, "SCARTEL1", 8u) != 0 || hdr->version != 1u || hdr->ring_capacity == 0u ||
        hdr->write_head >= hdr->ring_capacity ||
        (hdr->total_steps_logged == 0ULL && hdr->write_head != 0u)) {
        return -1;
    }
    if (scar_crc32_compute(hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u) != hdr->hdr_crc32) {
        return -1;
    }
    if (hdr->frames_offset < 64ULL || hdr->frames_offset > (uint64_t)byte_len ||
        (hdr->frames_offset & 7ULL) != 0ULL || (hdr->frame_stride_bytes & 7u) != 0u) {
        return -1;
    }
#if SIZE_MAX < UINT64_MAX
    if ((uint64_t)hdr->num_layers > (uint64_t)SIZE_MAX - 16ULL ||
        (uint64_t)hdr->num_mos_experts > (uint64_t)SIZE_MAX - 16ULL - (uint64_t)hdr->num_layers) {
        return -1;
    }
#endif
    size_t n_floats = 16u + (size_t)hdr->num_layers + (size_t)hdr->num_mos_experts;
    if (n_floats > (SIZE_MAX - sizeof(uint64_t)) / sizeof(float)) {
        return -1;
    }
    size_t min_frame = sizeof(uint64_t) + n_floats * sizeof(float);
    size_t stride = (size_t)hdr->frame_stride_bytes;
    if (stride < min_frame) {
        return -1;
    }
    if ((size_t)hdr->ring_capacity > (byte_len - (size_t)hdr->frames_offset) / stride) {
        return -1;
    }
    return 0;
}

int scar_stel_verify_bytes(const uint8_t* base, size_t byte_len) {
    if (base == NULL || byte_len < 64u) {
        return -1;
    }
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, byte_len) != 0) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    return 0;
}

int scar_stel_create_file(
    const char* path,
    uint32_t ring_capacity,
    uint32_t num_layers,
    uint32_t num_mos_experts
) {
    if (path == NULL || ring_capacity == 0u) {
        return -1;
    }
    if ((uint64_t)num_layers > (uint64_t)UINT32_MAX - 16ULL ||
        (uint64_t)num_mos_experts > (uint64_t)UINT32_MAX - 16ULL - (uint64_t)num_layers) {
        return -1;
    }
    size_t n_floats = 16u + (size_t)num_layers + (size_t)num_mos_experts;
    if (n_floats > (SIZE_MAX - sizeof(uint64_t) - 63u) / sizeof(float)) {
        return -1;
    }
    size_t raw_frame = sizeof(uint64_t) + n_floats * sizeof(float);
    size_t stride_sz = SCAR_ALIGN64(raw_frame);
    if (stride_sz > (size_t)UINT32_MAX) {
        return -1;
    }
    uint32_t stride = (uint32_t)stride_sz;
    uint64_t frames_off = 64ULL;
    if ((size_t)ring_capacity > (SIZE_MAX - (size_t)frames_off) / stride_sz) {
        return -1;
    }
    size_t total_bytes = (size_t)frames_off + (size_t)ring_capacity * stride_sz;

    uint8_t* img = (uint8_t*)calloc(1u, total_bytes);
    if (img == NULL) return -1;

    ScarTelemetryHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARTEL1", 8u);
    hdr.version = 1u;
    hdr.ring_capacity = ring_capacity;
    hdr.num_layers = num_layers;
    hdr.num_mos_experts = num_mos_experts;
    hdr.total_steps_logged = 0ULL;
    hdr.write_head = 0u;
    hdr.frame_stride_bytes = stride;
    hdr.frames_offset = frames_off;
    hdr.payload_crc32 = scar_crc32_compute(img + 64u, total_bytes - 64u, 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
    memcpy(img, &hdr, sizeof(hdr));

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        free(img);
        return -1;
    }
    int rc = scar_write_all_fd(fd, img, total_bytes);
    close(fd);
    free(img);
    return rc;
}

int scar_stel_append_frame(
    ScarMmapView* stel_mmap,
    uint64_t step_idx,
    const float scalars16[16],
    const float* layer_vals,
    const float* mos_vals
) {
    if (stel_mmap == NULL || stel_mmap->base_ptr == NULL || !stel_mmap->writable ||
        stel_mmap->byte_len < 64u || ((uintptr_t)stel_mmap->base_ptr & 7u) != 0u) {
        return -1;
    }
    uint8_t* base = (uint8_t*)stel_mmap->base_ptr;
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, stel_mmap->byte_len) != 0) {
        return -1;
    }

    uint32_t slot = hdr.write_head % hdr.ring_capacity;
    size_t slot_len = (size_t)hdr.frame_stride_bytes;
    size_t slot_off = (size_t)hdr.frames_offset + (size_t)slot * slot_len;
    uint8_t* fp = base + slot_off;

    uint32_t h_old = ~scar_crc32_compute(fp, slot_len, 0xFFFFFFFFu);

    memset(fp, 0, slot_len);
    memcpy(fp, &step_idx, sizeof(uint64_t));
    float* fvals = (float*)(void*)(fp + sizeof(uint64_t));
    if (scalars16 != NULL) {
        memcpy(fvals, scalars16, 16u * sizeof(float));
    }
    if (layer_vals != NULL && hdr.num_layers > 0u) {
        memcpy(fvals + 16u, layer_vals, (size_t)hdr.num_layers * sizeof(float));
    }
    if (mos_vals != NULL && hdr.num_mos_experts > 0u) {
        memcpy(fvals + 16u + hdr.num_layers, mos_vals, (size_t)hdr.num_mos_experts * sizeof(float));
    }

    uint32_t h_new = ~scar_crc32_compute(fp, slot_len, 0xFFFFFFFFu);
    size_t trailing = stel_mmap->byte_len - (slot_off + slot_len);

    hdr.write_head = (slot + 1u) % hdr.ring_capacity;
    hdr.total_steps_logged += 1ULL;
    hdr.payload_crc32 ^= scar_crc32_shift_zeros(h_old ^ h_new, trailing);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
    return 0;
}

int scar_stel_read_latest(
    const ScarMmapView* stel_mmap,
    uint64_t* out_step,
    float out_scalars16[16],
    float* out_layers,
    float* out_mos
) {
    if (stel_mmap == NULL || stel_mmap->base_ptr == NULL ||
        stel_mmap->byte_len < 64u || ((uintptr_t)stel_mmap->base_ptr & 7u) != 0u) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)stel_mmap->base_ptr;
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, stel_mmap->byte_len) != 0 || hdr.total_steps_logged == 0ULL) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, stel_mmap->byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    uint32_t wh = hdr.write_head % hdr.ring_capacity;
    uint32_t prev_slot = (wh == 0u) ? (hdr.ring_capacity - 1u) : (wh - 1u);
    const uint8_t* fp = base + hdr.frames_offset + (size_t)prev_slot * (size_t)hdr.frame_stride_bytes;
    if (out_step != NULL) memcpy(out_step, fp, sizeof(uint64_t));
    const float* fvals = (const float*)(const void*)(fp + sizeof(uint64_t));
    if (out_scalars16 != NULL) memcpy(out_scalars16, fvals, 16u * sizeof(float));
    if (out_layers != NULL && hdr.num_layers > 0u) {
        memcpy(out_layers, fvals + 16u, (size_t)hdr.num_layers * sizeof(float));
    }
    if (out_mos != NULL && hdr.num_mos_experts > 0u) {
        memcpy(out_mos, fvals + 16u + hdr.num_layers, (size_t)hdr.num_mos_experts * sizeof(float));
    }
    return 0;
}

/* ============================================================================
 * 6. Default Configuration & Deterministic T=0 .sfield.scar v9 Model Builder
 * ============================================================================ */

void scar_default_config(ScarEngineConfig* cfg, uint32_t d_model) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    if (d_model < 64u) d_model = 64u;
    if (d_model > 65472u) d_model = 65472u;
    d_model = (d_model + 63u) & ~63u;

    cfg->vocab_size = 256u;
    cfg->d_form = d_model;
    cfg->d_world = d_model;
    cfg->d_bus = d_model;
    cfg->d_key = (d_model >= 256u) ? ((d_model >> 1) & ~63u) : d_model;
    cfg->num_cycles = (d_model >= 512u) ? 4u : 3u;
    cfg->num_subspaces = 4u;
    cfg->base_rank = 8u;
    cfg->scar_rank = 8u;
    cfg->num_mos_experts = 8u;
    cfg->mos_top_k = 2u;
    cfg->mos_rank = 4u;
    cfg->wy_chunk_size = 64u;
    cfg->ring_len = 16u;
    cfg->biorth_slots = 16u;
    cfg->biorth_buckets = 4u;
    cfg->f2_max_patch_bytes = 8u;
    cfg->f2_coalesce_theta = 0.32f;
    cfg->s1_g0_theta = 0.18f;
    cfg->s2_surprise_theta = 0.45f;
    cfg->vacuum_kappa = 0.15f;
    cfg->rrr_rho_thresh = 0.65f;
    cfg->vernier_bits = 4u;
    cfg->fast_scar_rank = 0u;
    cfg->lean_mode = 0u;
    cfg->enable_proper_time_phase = 0u;
    cfg->enable_p1_contrastive = 1u;
    cfg->enable_point_3d = 1u;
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

/* Packs a float matrix [rows, cols] into 2-bit ternary [rows, (cols+3)/4] at threshold 0.68 * rms */
static void scar_quantize_and_pack_ternary_2bit(const float* src, int rows, int cols, uint8_t* dst_packed) {
    int n_bytes_row = (cols + 3) >> 2;
    for (int r = 0; r < rows; ++r) {
        const float* row = src + (size_t)r * (size_t)cols;
        double sum2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum2 += (double)row[c] * (double)row[c];
        }
        float rms = (float)sqrt(sum2 / (double)(cols > 0 ? cols : 1));
        float thresh = 0.68f * rms;
        uint8_t* p_out = dst_packed + (size_t)r * (size_t)n_bytes_row;
        for (int k = 0; k < n_bytes_row; ++k) {
            int base = k << 2;
            int8_t t0 = (base + 0 < cols) ? scar_quantize_ternary_elem(row[base + 0], thresh) : 0;
            int8_t t1 = (base + 1 < cols) ? scar_quantize_ternary_elem(row[base + 1], thresh) : 0;
            int8_t t2 = (base + 2 < cols) ? scar_quantize_ternary_elem(row[base + 2], thresh) : 0;
            int8_t t3 = (base + 3 < cols) ? scar_quantize_ternary_elem(row[base + 3], thresh) : 0;
            p_out[k] = scar_pack_ternary4(t0, t1, t2, t3);
        }
    }
}

/* Closed-form T=0 Harmonic -> Gosset E8 + SVD Residual 2-Bit Ternary Scar Healer */
static int scar_seed_e8_ternary_operator(
    int O,
    int I,
    int r_s,
    float tau_base,
    uint64_t seed,
    uint8_t* out_codes_u8,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_scar
) {
    scar_ensure_global_luts();
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();

    float* w_unit = (float*)malloc((size_t)O * (size_t)I * sizeof(float));
    float* signs = (float*)malloc((size_t)I * sizeof(float));
    if (w_unit == NULL || signs == NULL) {
        free(w_unit);
        free(signs);
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(w_unit, O, I, seed);
    for (int c = 0; c < I; ++c) {
        signs[c] = scar_rademacher_sign(0ULL, c & 63);
    }

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    int n_groups8 = I >> 3;

    /* Rotate w_unit in-place to w_rot_unit = FWHT64(w_unit * signs), encode E8, form residual R_rot */
    for (int o = 0; o < O; ++o) {
        float* row = w_unit + (size_t)o * (size_t)I;
        scar_simd_fwht64_batch_f32(row, (size_t)(I >> 6), signs);
        uint8_t* c_row = out_codes_u8 + (size_t)o * (size_t)n_groups8;
        for (int g = 0; g < n_groups8; ++g) {
            float v8[8];
            for (int d = 0; d < 8; ++d) {
                v8[d] = row[(g << 3) + d] * sqrt_i;
            }
            uint8_t code = scar_conway_sloane_encode_vec8_fast(v8);
            c_row[g] = code;
            const float* lu = lut_e8[code];
            for (int d = 0; d < 8; ++d) {
                /* Residual in rotated unit space scaled by tau_base */
                row[(g << 3) + d] = tau_base * (row[(g << 3) + d] - lu[d] * inv_sqrt_i);
            }
        }
    }

    *out_gamma_scar = 0.0f;
    if (r_s > 0 && out_ta_2bit != NULL && out_tb_2bit != NULL) {
        /* 2-step deterministic subspace power iteration + One-Sided Jacobi SVD on R_rot * V_basis */
        int r_eff = r_s;
        if (r_eff > O) r_eff = O;
        if (r_eff > I) r_eff = I;

        float* v_basis = (float*)malloc((size_t)r_s * (size_t)I * sizeof(float));
        float* b_proj  = (float*)malloc((size_t)O * (size_t)r_s * sizeof(float));
        double* b_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* u_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* s_f64  = (double*)malloc((size_t)r_eff * sizeof(double));
        double* vf_f64 = (double*)malloc((size_t)r_eff * (size_t)r_eff * sizeof(double));

        if (!(v_basis && b_proj && b_f64 && u_f64 && s_f64 && vf_f64)) {
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            free(signs);
            return -1;
        }
        scar_build_harmonic_unit_frame_f32(v_basis, r_s, I, seed ^ 0x517CC1B727220A95ULL);
        for (int it = 0; it < 2; ++it) {
            /* b_proj [O, r_eff] = R_rot @ v_basis^T */
            for (int o = 0; o < O; ++o) {
                const float* r_row = w_unit + (size_t)o * (size_t)I;
                for (int k = 0; k < r_eff; ++k) {
                    b_proj[(size_t)o * (size_t)r_eff + (size_t)k] = scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
                }
            }
            /* v_basis [r_eff, I] = b_proj^T @ R_rot + MGS2 */
            for (int k = 0; k < r_eff; ++k) {
                float* vk = v_basis + (size_t)k * (size_t)I;
                memset(vk, 0, (size_t)I * sizeof(float));
                for (int o = 0; o < O; ++o) {
                    float bo = b_proj[(size_t)o * (size_t)r_eff + (size_t)k];
                    const float* r_row = w_unit + (size_t)o * (size_t)I;
                    for (int c = 0; c < I; ++c) vk[c] += bo * r_row[c];
                }
                for (int j = 0; j < k; ++j) {
                    const float* vj = v_basis + (size_t)j * (size_t)I;
                    float p = scar_simd_dot_f32(vk, vj, I);
                    for (int c = 0; c < I; ++c) vk[c] -= p * vj[c];
                }
                scar_unit_row_2e_f32(vk, vk, I, 1e-12f);
            }
        }
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            for (int k = 0; k < r_eff; ++k) {
                b_f64[(size_t)o * (size_t)r_eff + (size_t)k] = (double)scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
            }
        }
        scar_jacobi_svd_tall_f64(O, r_eff, b_f64, u_f64, s_f64, vf_f64);

        float* a_dir = (float*)calloc((size_t)r_s * (size_t)I, sizeof(float));
        float* b_dir = (float*)calloc((size_t)O * (size_t)r_s, sizeof(float));
        if (!(a_dir && b_dir)) {
            free(a_dir);
            free(b_dir);
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            free(signs);
            return -1;
        }
        for (int k = 0; k < r_eff; ++k) {
            float rt_s = (float)sqrt(fmax(s_f64[k], 1e-12));
            for (int o = 0; o < O; ++o) {
                b_dir[(size_t)o * (size_t)r_s + (size_t)k] = (float)u_f64[(size_t)o * (size_t)r_eff + (size_t)k] * rt_s;
            }
            for (int c = 0; c < I; ++c) {
                double ac = 0.0;
                for (int j = 0; j < r_eff; ++j) {
                    ac += vf_f64[(size_t)j * (size_t)r_eff + (size_t)k] * (double)v_basis[(size_t)j * (size_t)I + (size_t)c];
                }
                a_dir[(size_t)k * (size_t)I + (size_t)c] = (float)ac * rt_s;
            }
        }
        scar_quantize_and_pack_ternary_2bit(a_dir, r_s, I, out_ta_2bit);
        scar_quantize_and_pack_ternary_2bit(b_dir, O, r_s, out_tb_2bit);

        /* Closed-form LS gain gamma_scar via O((O + I) * r_s^2) Gram trace + SIMD dots:
         *   num = sc_ba * <R_rot, B_t @ A_t>_F = sc_ba * sum_{o, k} B_t[o, k] * <R_rot[o], A_t[k]>
         *   den = sc_ba^2 * ||B_t @ A_t||_F^2  = sc_ba^2 * tr((B_t^T B_t) (A_t A_t^T)) */
        int r_cap = (r_s <= 256) ? r_s : 256;
        for (int k = 0; k < r_cap; ++k) {
            const uint8_t* ta_row = out_ta_2bit + (size_t)k * (size_t)((I + 3) >> 2);
            float* ak = a_dir + (size_t)k * (size_t)I;
            for (int c = 0; c < I; ++c) {
                ak[c] = scar_unpack_ternary_elem(ta_row, (size_t)c);
            }
        }
        for (int o = 0; o < O; ++o) {
            const uint8_t* tb_row = out_tb_2bit + (size_t)o * (size_t)((r_s + 3) >> 2);
            float* bo = b_dir + (size_t)o * (size_t)r_s;
            for (int k = 0; k < r_cap; ++k) {
                bo[k] = scar_unpack_ternary_elem(tb_row, (size_t)k);
            }
        }
        double num = 0.0, den = 0.0;
        double sc_ba = 1.0 / sqrt((double)I * (double)r_s);
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            const float* bo = b_dir + (size_t)o * (size_t)r_s;
            for (int k = 0; k < r_cap; ++k) {
                if (bo[k] != 0.0f) {
                    double dot_ra = (double)scar_simd_dot_f32(r_row, a_dir + (size_t)k * (size_t)I, I);
                    num += sc_ba * (double)bo[k] * dot_ra;
                }
            }
        }
        for (int k = 0; k < r_cap; ++k) {
            const float* ak = a_dir + (size_t)k * (size_t)I;
            for (int j = 0; j <= k; ++j) {
                double ga = (double)scar_simd_dot_f32(ak, a_dir + (size_t)j * (size_t)I, I);
                double gb = 0.0;
                for (int o = 0; o < O; ++o) {
                    gb += (double)b_dir[(size_t)o * (size_t)r_s + (size_t)k] *
                          (double)b_dir[(size_t)o * (size_t)r_s + (size_t)j];
                }
                double term = (sc_ba * sc_ba) * ga * gb;
                den += (k == j) ? term : (2.0 * term);
            }
        }
        *out_gamma_scar = (den > 1e-12 && num > 0.0) ? (float)(num / den) : 0.05f;
        free(a_dir);
        free(b_dir);
        free(v_basis);
        free(b_proj);
        free(b_f64);
        free(u_f64);
        free(s_f64);
        free(vf_f64);
    }

    free(w_unit);
    free(signs);
    return 0;
}

typedef struct {
    ScarTensorDescV9* descs;
    size_t count;
    size_t cap;
    uint64_t cur_offset;
} ScarDescBuilderV9;

static ScarTensorDescV9* scar_v9_reserve_desc(
    ScarDescBuilderV9* b,
    uint16_t kind,
    uint16_t layer_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    float tau_base,
    float gamma_scar,
    uint64_t byte_len,
    const char* name
) {
    if (b->count >= b->cap) return NULL;
    ScarTensorDescV9* d = &b->descs[b->count++];
    memset(d, 0, sizeof(*d));
    d->kind = kind;
    d->layer_id = layer_id;
    d->rows = rows;
    d->cols = cols;
    d->rank = rank;
    d->tau_base = tau_base;
    d->gamma_scar = gamma_scar;
    b->cur_offset = SCAR_ALIGN64(b->cur_offset);
    d->byte_offset = b->cur_offset;
    d->byte_len = byte_len;
    b->cur_offset += SCAR_ALIGN64(byte_len > 0 ? byte_len : 64ULL);
    if (name != NULL) {
        size_t nl = strlen(name);
        if (nl > 19u) nl = 19u;
        memcpy(d->name, name, nl);
    }
    return d;
}

static ScarTensorDescV9* scar_v9_find_mut_desc(ScarDescBuilderV9* b, uint16_t lid_val) {
    for (size_t k = 0u; k < b->count; ++k) {
        if (b->descs[k].layer_id == lid_val) {
            return &b->descs[k];
        }
    }
    return NULL;
}

int scar_build_crystal_model_v9_to_alloc(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    uint8_t** out_img,
    size_t* out_total_bytes
) {
    if (out_img == NULL || out_total_bytes == NULL) return -1;
    *out_img = NULL;
    *out_total_bytes = 0u;

    ScarEngineConfig cfg;
    if (cfg_in != NULL) {
        cfg = *cfg_in;
    } else {
        scar_default_config(&cfg, 192u);
    }

    if (cfg.vocab_size > 65535u ||
        cfg.d_form > 65472u || cfg.d_world > 65472u ||
        cfg.d_bus > 65472u || cfg.d_key > 65472u ||
        cfg.num_cycles > SCAR_MAX_MACRO_CYCLES || cfg.num_subspaces > 65535u ||
        cfg.scar_rank > 65535u || cfg.mos_rank > 65535u || cfg.num_mos_experts > 65535u ||
        !scar_isfinite_f32(cfg.f2_coalesce_theta) ||
        !scar_isfinite_f32(cfg.s1_g0_theta) ||
        !scar_isfinite_f32(cfg.s2_surprise_theta) ||
        !scar_isfinite_f32(cfg.vacuum_kappa) ||
        !scar_isfinite_f32(cfg.rrr_rho_thresh)) {
        return -1;
    }
    cfg.f2_coalesce_theta = fminf(fmaxf(cfg.f2_coalesce_theta, 0.0f), 1.0f);
    cfg.s1_g0_theta       = fminf(fmaxf(cfg.s1_g0_theta, 0.0f), 2.0f);
    cfg.s2_surprise_theta = fminf(fmaxf(cfg.s2_surprise_theta, 0.0f), 2.0f);
    cfg.vacuum_kappa      = fminf(fmaxf(cfg.vacuum_kappa, -2.0f), 2.0f);
    cfg.rrr_rho_thresh    = fmaxf(cfg.rrr_rho_thresh, 0.0f);

    const int is_lean = (cfg.lean_mode != 0u) ? 1 : 0;
    const int has_3d  = (!is_lean || cfg.enable_point_3d != 0u) ? 1 : 0;
    uint32_t V   = (cfg.vocab_size > 0u) ? cfg.vocab_size : 256u;
    uint32_t df  = ((cfg.d_form > 0u ? cfg.d_form : 64u) + 63u) & ~63u;
    uint32_t dw  = ((cfg.d_world > 0u ? cfg.d_world : 64u) + 63u) & ~63u;
    uint32_t db  = ((cfg.d_bus > 0u ? cfg.d_bus : 64u) + 63u) & ~63u;
    uint32_t dk  = ((cfg.d_key > 0u ? cfg.d_key : 64u) + 63u) & ~63u;
    uint32_t M   = (cfg.num_cycles > 0u) ? cfg.num_cycles : 1u;
    uint32_t G   = (cfg.num_subspaces > 0u) ? cfg.num_subspaces : 4u;
    uint32_t rb  = (cfg.base_rank > 0u) ? cfg.base_rank : (is_lean ? 4u : 8u);
    uint32_t rs  = cfg.scar_rank;
    uint32_t E   = cfg.num_mos_experts;
    uint32_t rm  = (E > 0u && cfg.mos_rank > 0u) ? cfg.mos_rank : 0u;
    uint32_t topk = (cfg.mos_top_k > 0u) ? cfg.mos_top_k : (is_lean ? 1u : 2u);
    if (topk > 4u) topk = 4u;
    if (E > 0u && topk > E) topk = E;

    uint32_t d_max_fw = (df > dw) ? df : dw;
    if (V > 65535u || df == 0u || dw == 0u || db == 0u || dk == 0u || G == 0u || (db % G) != 0u ||
        df > 65472u || dw > 65472u || db > 65472u || dk > 65472u ||
        M > SCAR_MAX_MACRO_CYCLES || G > 65535u || rs > 65535u || E > 65535u ||
        (uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d_max_fw) ||
        (E > 0u && rm > 0u && (uint64_t)E > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        return -1;
    }

    uint32_t in_qkv  = df + dw;
    uint32_t out_qkv = (2u * dk + db + G + 63u) & ~63u;
    uint32_t in_ff   = (dw + db + 4u + 63u) & ~63u;
    uint32_t out_ff  = 2u * df * rb;
    uint32_t in_fw   = (df + db + 4u + 63u) & ~63u;
    uint32_t out_fw  = 2u * dw * rb;

    size_t max_descs = 32u + (size_t)M * 20u;
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) return -1;
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    uint32_t packed_bus_caps = scar_pack_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots);
    uint32_t f2_pb = (cfg.f2_max_patch_bytes > 0u) ? cfg.f2_max_patch_bytes : (is_lean ? 1u : 8u);
    uint32_t wy_csz = (cfg.wy_chunk_size > 0u) ? cfg.wy_chunk_size : (is_lean ? 16u : 64u);
    uint32_t packed_golden_caps = scar_pack_golden_exec_caps(f2_pb, wy_csz);

    /* Pass 1: Register descriptors (GOLDEN_U_LANG is MANDATORY in 100% of models; 3D is optional in Lean!) */
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_FORM_POLES,   V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "byte_form_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_WORLD_POLES,  V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "byte_world_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_REFLEX_POLES,      V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "reflex_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_FORM_ANCHORS,  V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "out_form_anchors");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_WORLD_ANCHORS, V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "out_world_anchors");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V,  db, 0, 1.0f, 0.0f, (uint64_t)V * db * 4ULL, "out_bus_anchors");
    if (!is_lean) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,    1,  dw, 0, cfg.s1_g0_theta, cfg.s2_surprise_theta, (uint64_t)dw * 4ULL, "value_pole");
    }
    scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_GOLDEN_U_LANG,     8,  dw, packed_golden_caps, cfg.s1_g0_theta, cfg.s2_surprise_theta, 8ULL * dw * 4ULL, "golden_u_lang");
    if (!is_lean) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_BEHRENS_SCHARF,16, dk, 0, 1.0f, 0.0f, 16ULL * dk * 4ULL,       "behrens_scharf");
    }
    scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_HEAD_SCALARS,     16,   1, packed_bus_caps, cfg.vacuum_kappa, cfg.f2_coalesce_theta, 16ULL * 4ULL, "head_scalars");
    if (has_3d) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES, 16, dw + 3u, 0, 1.0f, 0.0f, 16ULL * (dw + 3u) * 4ULL, "point3d_poles");
    }

    scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_BUS_QKV_E8, out_qkv, in_qkv, rs, 0.85f, 0.0f, (uint64_t)out_qkv * (in_qkv >> 3), "bus_qkv_e8");
    if (rs > 0u) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_A, rs, in_qkv, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_qkv + 3u) >> 2), "bus_qkv_ta");
        scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_B, out_qkv, rs, rs, 0.0f, 0.0f, (uint64_t)out_qkv * ((rs + 3u) >> 2), "bus_qkv_tb");
    }

    if (!is_lean) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_TRI_COMPASS_E8, db, 3u * dw, rs, 0.55f, 0.0f, (uint64_t)db * ((3u * dw) >> 3), "tri_compass_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_A, rs, 3u * dw, rs, 0.0f, 0.0f, (uint64_t)rs * (((3u * dw) + 3u) >> 2), "tri_compass_ta");
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_B, db, rs, rs, 0.0f, 0.0f, (uint64_t)db * ((rs + 3u) >> 2), "tri_compass_tb");
        }
    }
    if (has_3d) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_POINT3D_VEL_E8, 64u, dw + 64u, 0u, 0.45f, 0.0f, 64ULL * ((dw + 64u) >> 3), "point3d_vel_e8");
    }

    for (uint32_t m = 0; m < M; ++m) {
        char nm[32];
        snprintf(nm, sizeof(nm), "flow_f_e8_c%u", m);
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_F_E8(m), out_ff, in_ff, rs, 0.50f, 0.0f, (uint64_t)out_ff * (in_ff >> 3), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_f_ta_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TA(m), rs, in_ff, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_ff + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "flow_f_tb_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TB(m), out_ff, rs, rs, 0.0f, 0.0f, (uint64_t)out_ff * ((rs + 3u) >> 2), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_f_p_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), E, dw, rm, 1.0f, 0.0f, (uint64_t)E * dw * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_kg_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m), 2u, E, rm, 1.0f, (float)topk, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_u_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * ((df + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_f_a_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), E * rm, dw + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * (((dw + db) + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_f_b_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * ((df + 3u) >> 2), nm);
        }

        snprintf(nm, sizeof(nm), "flow_w_e8_c%u", m);
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_W_E8(m), out_fw, in_fw, rs, 0.50f, 0.0f, (uint64_t)out_fw * (in_fw >> 3), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_w_ta_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TA(m), rs, in_fw, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_fw + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "flow_w_tb_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TB(m), out_fw, rs, rs, 0.0f, 0.0f, (uint64_t)out_fw * ((rs + 3u) >> 2), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_w_p_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), E, df, rm, 1.0f, 0.0f, (uint64_t)E * df * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_kg_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m), 2u, E, rm, 1.0f, (float)topk, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_u_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * ((dw + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_w_a_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), E * rm, df + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * (((df + db) + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_w_b_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * ((dw + 3u) >> 2), nm);
        }

        if (!is_lean) {
            snprintf(nm, sizeof(nm), "mix_w_e8_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_W_E8(m), dw, df + db, 0u, 0.40f, 0.0f, (uint64_t)dw * ((df + db) >> 3), nm);
            snprintf(nm, sizeof(nm), "mix_f_e8_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_F_E8(m), df, dw + db, 0u, 0.40f, 0.0f, (uint64_t)df * ((dw + db) >> 3), nm);
        }
    }

    uint64_t desc_offset = 64ULL;
    uint64_t payload_offset = SCAR_ALIGN64(desc_offset + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].byte_offset += payload_offset;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64(payload_offset + bld.cur_offset);

    void* img_raw = NULL;
    if (posix_memalign(&img_raw, 64u, total_bytes) != 0 || img_raw == NULL) {
        free(bld.descs);
        return -1;
    }
    memset(img_raw, 0, total_bytes);
    uint8_t* img = (uint8_t*)img_raw;

    #define FIND_DESC(lid_val) scar_v9_find_mut_desc(&bld, (uint16_t)(lid_val))

    /* Seed bipartite byte poles (PPMI-1.5 if seed_utf8 given and V == 256, else pure harmonic frames) */
    ScarTensorDescV9* d_bf = FIND_DESC(SCAR_LID_BYTE_FORM_POLES);
    ScarTensorDescV9* d_bw = FIND_DESC(SCAR_LID_BYTE_WORLD_POLES);
    ScarTensorDescV9* d_rf = FIND_DESC(SCAR_LID_REFLEX_POLES);
    ScarTensorDescV9* d_of = FIND_DESC(SCAR_LID_OUT_FORM_ANCHORS);
    ScarTensorDescV9* d_ow = FIND_DESC(SCAR_LID_OUT_WORLD_ANCHORS);
    ScarTensorDescV9* d_ob = FIND_DESC(SCAR_LID_OUT_BUS_ANCHORS);

    float* p_bf = (float*)(void*)(img + d_bf->byte_offset);
    float* p_bw = (float*)(void*)(img + d_bw->byte_offset);
    float* p_rf = (float*)(void*)(img + d_rf->byte_offset);
    float* p_of = (float*)(void*)(img + d_of->byte_offset);
    float* p_ow = (float*)(void*)(img + d_ow->byte_offset);
    float* p_ob = (float*)(void*)(img + d_ob->byte_offset);

    if (V == 256u && seed_utf8 != NULL && seed_len >= 8u) {
        scar_ppmi15_bipartite_frames_c99(seed_utf8, seed_len, df, dw, p_bf, p_bw);
        /* Couple reflex & output anchors with harmonic blend */
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t c = 0; c < df; ++c) {
                p_rf[v * df + c] = 0.70f * p_bf[v * df + c] + 0.30f * p_rf[v * df + c];
            }
            scar_unit_row_2e_f32(p_rf + v * df, p_rf + v * df, (int)df, 1e-12f);
        }
        memcpy(p_of, p_rf, (size_t)V * df * sizeof(float));
        memcpy(p_ow, p_bw, (size_t)V * dw * sizeof(float));
        /* Vacuum 0x00 anchor separated on its own harmonic axis */
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
        if (db == dw) {
            for (uint32_t v = 0; v < V; ++v) {
                for (uint32_t c = 0; c < db; ++c) {
                    p_ob[v * db + c] = 0.65f * p_bw[v * dw + c] + 0.35f * p_ob[v * db + c];
                }
                scar_unit_row_2e_f32(p_ob + v * db, p_ob + v * db, (int)db, 1e-12f);
            }
        }
    } else {
        scar_build_harmonic_unit_frame_f32(p_bf, (int)V, (int)df, 101ULL);
        scar_build_harmonic_unit_frame_f32(p_bw, (int)V, (int)dw, 211ULL);
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        scar_build_harmonic_unit_frame_f32(p_of, (int)V, (int)df, 503ULL);
        scar_build_harmonic_unit_frame_f32(p_ow, (int)V, (int)dw, 521ULL);
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
    }

    if (!is_lean) {
        ScarTensorDescV9* d_vp = FIND_DESC(SCAR_LID_VALUE_POLE);
        if (d_vp != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_vp->byte_offset), 1, (int)dw, 563ULL);
        }
    }

    {
        ScarTensorDescV9* d_gu = FIND_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (d_gu != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_gu->byte_offset), 8, (int)dw, 607ULL);
        }
    }

    if (!is_lean) {
        ScarTensorDescV9* d_bs = FIND_DESC(SCAR_LID_BEHRENS_SCHARF);
        if (d_bs != NULL) {
            /* Rows 8..15 = U_J (orthonormal jammer basis), Rows 0..7 = damped oblique dual U_tilde_J = 0.15 * U_J */
            float* bs_ptr = (float*)(void*)(img + d_bs->byte_offset);
            float* u_tilde = bs_ptr;
            float* u_jam = bs_ptr + 8u * dk;
            scar_build_harmonic_unit_frame_f32(u_jam, 8, (int)dk, 641ULL);
            for (uint32_t i = 0; i < 8u * dk; ++i) {
                u_tilde[i] = 0.15f * u_jam[i];
            }
        }
    }

    ScarTensorDescV9* d_hs = FIND_DESC(SCAR_LID_HEAD_SCALARS);
    if (d_hs != NULL) {
        d_hs->rank = packed_bus_caps;
        float* hs = (float*)(void*)(img + d_hs->byte_offset);
        /* mix_w[3], temp, cap_gain, reflex_temp, ngram_w[7], tier_mix[3] */
        hs[0] = 0.22f; hs[1] = 0.22f; hs[2] = 0.56f;
        hs[3] = 10.0f;
        hs[4] = 0.35f;
        hs[5] = 8.0f;
        hs[6] = 0.40f; hs[7] = 0.20f; hs[8] = 0.13f; hs[9] = 0.10f; hs[10] = 0.07f; hs[11] = 0.06f; hs[12] = 0.04f;
        if (is_lean) {
            hs[13] = 1.0f; hs[14] = 0.0f; hs[15] = 0.0f;
        } else {
            hs[13] = 0.50f; hs[14] = 0.25f; hs[15] = 0.25f;
        }
    }

    if (has_3d) {
        ScarTensorDescV9* d_p3d = FIND_DESC(SCAR_LID_POINT3D_POLES);
        if (d_p3d != NULL) {
            float* p3 = (float*)(void*)(img + d_p3d->byte_offset);
            scar_build_harmonic_unit_frame_f32(p3, 16, (int)dw, 701ULL);
            float* dirs3 = p3 + 16u * dw;
            const float two_pi = 6.283185307179586f;
            for (int i = 0; i < 16; ++i) {
                float y = 1.0f - 2.0f * ((float)i + 0.5f) / 16.0f;
                float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
                float th = two_pi * fmodf((float)i * 0.61803398875f, 1.0f);
                /* Deformed target crystal vertices (octahedral/icosahedral modulation on S^2) */
                float rad = 0.85f + 0.30f * cosf(3.0f * th);
                dirs3[i * 3 + 0] = rad * r * cosf(th);
                dirs3[i * 3 + 1] = rad * y;
                dirs3[i * 3 + 2] = rad * r * sinf(th);
            }
        }
    }

    /* Seed BUS_QKV (+ TRI_COMPASS when !is_lean, + POINT3D_VEL when has_3d) */
    int seed_err = 0;
    {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_BUS_QKV_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL;
        if (scar_seed_e8_ternary_operator(
                (int)out_qkv, (int)in_qkv, (int)rs, de->tau_base, 1201ULL,
                img + de->byte_offset,
                da ? (img + da->byte_offset) : NULL,
                dbb ? (img + dbb->byte_offset) : NULL,
                &de->gamma_scar
            ) != 0) {
            seed_err = 1;
        }
    }
    if (!is_lean && !seed_err) {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_TRI_COMPASS_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
        if (de != NULL) {
            if (scar_seed_e8_ternary_operator(
                    (int)db, (int)(3u * dw), (int)rs, de->tau_base, 1301ULL,
                    img + de->byte_offset,
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
            }
        }
    }
    if (has_3d && !seed_err) {
        ScarTensorDescV9* dp3v = FIND_DESC(SCAR_LID_POINT3D_VEL_E8);
        if (dp3v != NULL) {
            float dummy_g = 0.0f;
            if (scar_seed_e8_ternary_operator(64, (int)(dw + 64u), 0, dp3v->tau_base, 1409ULL, img + dp3v->byte_offset, NULL, NULL, &dummy_g) != 0) {
                seed_err = 1;
            }
        }
    }

    /* Seed Macro-Cycles 0 .. M-1 */
    for (uint32_t m = 0; m < M && !seed_err; ++m) {
        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_F_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_ff, (int)in_ff, (int)rs, de->tau_base, 2003ULL + m * 131ULL,
                    img + de->byte_offset,
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_F_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_F_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_F_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_F_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_F_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)dw, 3001ULL + m * 97ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = 0.12f;      /* row 0: horizon kappa */
                kg[E + e] = 0.25f;  /* row 1: specialist gain gamma */
            }
            uint32_t max_cols_f = (df > dw + db) ? df : (dw + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_f;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3109ULL + m * 71ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(dw + db), 3203ULL + m * 73ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(dw + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3307ULL + m * 79ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + dbb->byte_offset);
            free(tmp_h);
        }

        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_W_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_fw, (int)in_fw, (int)rs, de->tau_base, 4001ULL + m * 137ULL,
                    img + de->byte_offset,
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_W_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_W_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_W_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_W_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_W_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)df, 5003ULL + m * 83ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = 0.12f;
                kg[E + e] = 0.25f;
            }
            uint32_t max_cols_w = (dw > df + db) ? dw : (df + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_w;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5107ULL + m * 89ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(df + db), 5209ULL + m * 101ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(df + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5303ULL + m * 103ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + dbb->byte_offset);
            free(tmp_h);
        }

        if (!is_lean) {
            ScarTensorDescV9* dmw = FIND_DESC(SCAR_LID_MIX_W_E8(m));
            ScarTensorDescV9* dmf = FIND_DESC(SCAR_LID_MIX_F_E8(m));
            float dummy_g = 0.0f;
            if (dmw != NULL) {
                if (scar_seed_e8_ternary_operator((int)dw, (int)(df + db), 0, dmw->tau_base, 6007ULL + m * 59ULL, img + dmw->byte_offset, NULL, NULL, &dummy_g) != 0) {
                    seed_err = 1;
                    break;
                }
            }
            if (dmf != NULL) {
                if (scar_seed_e8_ternary_operator((int)df, (int)(dw + db), 0, dmf->tau_base, 6101ULL + m * 61ULL, img + dmf->byte_offset, NULL, NULL, &dummy_g) != 0) {
                    seed_err = 1;
                    break;
                }
            }
        }
    }

    #undef FIND_DESC

    if (seed_err) {
        free(img_raw);
        free(bld.descs);
        return -1;
    }

    /* Finalize per-tensor CRC32, copy descriptors to img + 64, and seal ScarFieldHeaderV9 */
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            img + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(img + desc_offset, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARFDv9", 8u);
    hdr.version = 9u;
    hdr.flags = SCAR_SFIELD_FLAG_CRYSTAL_ONLY
              | ((E > 0u && rm > 0u) ? SCAR_SFIELD_FLAG_HAS_MOS : 0u)
              | (has_3d ? SCAR_SFIELD_FLAG_HAS_3D : 0u)
              | (cfg.lean_mode ? SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
              | (cfg.enable_proper_time_phase ? SCAR_SFIELD_FLAG_PROPER_TIME_SO2 : 0u);
    hdr.d_form = (uint16_t)df;
    hdr.d_world = (uint16_t)dw;
    hdr.d_bus = (uint16_t)db;
    hdr.d_key = (uint16_t)dk;
    hdr.num_cycles = (uint16_t)M;
    hdr.num_subspaces = (uint16_t)G;
    hdr.vocab_size = (uint16_t)V;
    hdr.scar_rank = (uint16_t)rs;
    hdr.num_descriptors = (uint32_t)bld.count;
    hdr.num_mos_experts = (E > 0u && rm > 0u) ? E : 0u;
    hdr.desc_offset = desc_offset;
    hdr.payload_offset = payload_offset;
    hdr.payload_crc32 = scar_crc32_compute(img + 64u, total_bytes - 64u, 0u);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
    memcpy(img, &hdr, sizeof(hdr));

    free(bld.descs);

    *out_img = img;
    *out_total_bytes = total_bytes;
    return 0;
}

int scar_build_crystal_model_v9(
    const char* out_path,
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len
) {
    if (out_path == NULL) return -1;
    uint8_t* img = NULL;
    size_t total_bytes = 0u;
    if (scar_build_crystal_model_v9_to_alloc(cfg_in, seed_utf8, seed_len, &img, &total_bytes) != 0 || img == NULL) {
        return -1;
    }
    int fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        free(img);
        return -1;
    }
    int rc = scar_write_all_fd(fd, img, total_bytes);
    close(fd);
    free(img);
    return rc;
}

/* ============================================================================
 * 7. Sovereign Isometric Geodesic Width & Macro-Cycle Expansion (Edge -> Core)
 *    Supports both Full Multi-Organ and Scar Lean (SCAR_SFIELD_FLAG_LEAN_CORE /
 *    SCAR_SFIELD_FLAG_PROPER_TIME_SO2) containers with 0.0 w_fast_err!
 * ============================================================================ */

typedef struct {
    uint32_t src_off;
    uint32_t dst_off;
    uint32_t len;
} ScarIsoSegMap;

static const ScarTensorDescV9* scar_v9_find_const_desc(const ScarTensorDescV9* descs, uint32_t n, uint16_t lid) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (descs[i].layer_id == lid) return &descs[i];
    }
    return NULL;
}

static void scar_copy_f32_rows_padded(
    const float* src,
    uint32_t rows,
    uint32_t cols0,
    float* dst,
    uint32_t cols1
) {
    memset(dst, 0, (size_t)rows * cols1 * sizeof(float));
    uint32_t cp = (cols0 < cols1) ? cols0 : cols1;
    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(dst + (size_t)r * cols1, src + (size_t)r * cols0, (size_t)cp * sizeof(float));
    }
}

static void scar_expand_e8_ternary_segmented(
    const uint8_t* src_base,
    const ScarTensorDescV9* s_e8,
    const ScarTensorDescV9* s_ta,
    const ScarTensorDescV9* s_tb,
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    const ScarIsoSegMap* row_segs,
    int n_row_segs,
    const ScarIsoSegMap* col_segs,
    int n_col_segs
) {
    if (s_e8 == NULL || d_e8 == NULL) return;
    uint32_t I0 = s_e8->cols;
    uint32_t I1 = d_e8->cols;
    float width_gain = sqrtf((float)I1 / (float)I0);

    d_e8->tau_base   = scar_sanitize_f32(s_e8->tau_base * width_gain);
    d_e8->gamma_scar = scar_sanitize_f32(s_e8->gamma_scar * width_gain);

    const uint8_t* sc_ptr = src_base + s_e8->byte_offset;
    uint8_t* dc_ptr = dst_base + d_e8->byte_offset;
    uint32_t s_row_b = I0 >> 3;
    uint32_t d_row_b = I1 >> 3;

    for (int rs = 0; rs < n_row_segs; ++rs) {
        for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
            const uint8_t* s_row = sc_ptr + (size_t)(row_segs[rs].src_off + r) * s_row_b;
            uint8_t* d_row = dc_ptr + (size_t)(row_segs[rs].dst_off + r) * d_row_b;
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    d_row + (col_segs[cs].dst_off >> 3),
                    s_row + (col_segs[cs].src_off >> 3),
                    (size_t)(col_segs[cs].len >> 3)
                );
            }
        }
    }

    if (s_ta != NULL && d_ta != NULL && s_tb != NULL && d_tb != NULL &&
        s_e8->rank > 0u && s_e8->rank <= d_ta->rows) {
        uint32_t rank = s_e8->rank;
        const uint8_t* sta = src_base + s_ta->byte_offset;
        uint8_t* dta = dst_base + d_ta->byte_offset;
        uint32_t sa_b = (I0 + 3u) >> 2;
        uint32_t da_b = (I1 + 3u) >> 2;
        for (uint32_t k = 0u; k < rank; ++k) {
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    dta + (size_t)k * da_b + (col_segs[cs].dst_off >> 2),
                    sta + (size_t)k * sa_b + (col_segs[cs].src_off >> 2),
                    (size_t)((col_segs[cs].len + 3u) >> 2)
                );
            }
        }

        const uint8_t* stb = src_base + s_tb->byte_offset;
        uint8_t* dtb = dst_base + d_tb->byte_offset;
        uint32_t rb_bytes = (rank + 3u) >> 2;
        for (int rs = 0; rs < n_row_segs; ++rs) {
            for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
                memcpy(
                    dtb + (size_t)(row_segs[rs].dst_off + r) * rb_bytes,
                    stb + (size_t)(row_segs[rs].src_off + r) * rb_bytes,
                    rb_bytes
                );
            }
        }
    }
}

/* Collinear Skew-Zero Cayley Flow Seed for new cycles m >= M0:
 * Seeds top half [0 .. rb*D) harmonically and mirrors identically into bottom half [rb*D .. 2*rb*D).
 * Day 0: u_r == v_r -> u_r v_r^T - v_r u_r^T == 0 -> exact R(dt) == I (cos == 1.0000000 across C99/Metal/CUDA).
 * Step 1 of Phase 2: tau_base = 0.12f > 0 -> symplectic Lie midpoint adjoint gives g_{v_r} = -g_{u_r} != 0! */
static int scar_seed_collinear_cayley_flow_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    uint32_t half_rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (d_e8 == NULL || half_rows == 0u || cols == 0u) return -1;
    uint8_t* codes = dst_base + d_e8->byte_offset;
    uint8_t* ta    = (rs > 0u && d_ta != NULL) ? (dst_base + d_ta->byte_offset) : NULL;
    uint8_t* tb    = (rs > 0u && d_tb != NULL) ? (dst_base + d_tb->byte_offset) : NULL;
    float gam_top  = 0.0f;
    if (scar_seed_e8_ternary_operator((int)half_rows, (int)cols, (int)rs, 0.12f, seed, codes, ta, tb, &gam_top) != 0) {
        return -1;
    }

    size_t half_code_bytes = (size_t)half_rows * (size_t)(cols >> 3);
    memcpy(codes + half_code_bytes, codes, half_code_bytes);
    if (tb != NULL && rs > 0u) {
        /* Anti-symmetric 2-bit ternary seed (tb_bot = -tb_top) with Day-0 gamma_scar == 0.0f:
         * - Day 0: U === V bit-for-bit -> R(dt) == I (handoff_logit_cos == 1.0000000)
         * - Phase 2: skew gradient (+dU, -dV) constructively doubles dL/d(gamma_scar) & ATLS projection! */
        size_t r_q = (size_t)((rs + 3u) >> 2);
        uint8_t* tb_bot = tb + (size_t)half_rows * r_q;
        for (uint32_t o = 0u; o < half_rows; ++o) {
            const uint8_t* src_r = tb + (size_t)o * r_q;
            uint8_t* dst_r = tb_bot + (size_t)o * r_q;
            for (size_t q = 0u; q < r_q; ++q) {
                uint8_t pk = src_r[q];
                uint8_t neg_pk = 0u;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t r_idx = (uint32_t)(q << 2) + k;
                    if (r_idx < rs) {
                        uint8_t c = (uint8_t)((pk >> (k * 2u)) & 3u);
                        uint8_t nc = (c == 1u) ? 2u : ((c == 2u) ? 1u : 0u);
                        neg_pk |= (uint8_t)(nc << (k * 2u));
                    }
                }
                dst_r[q] = neg_pk;
            }
        }
    }
    (void)gam_top;
    d_e8->tau_base   = 0.12f;
    d_e8->gamma_scar = 0.0f;
    return 0;
}

/* Periodic-64 Block-Cayley Identity Seed for newly promoted MIX_W_E8 / MIX_F_E8:
 * Seeds 1 harmonic row per 64-row output block and replicates across [b*64 .. b*64+63].
 * Day 0: mix_vel is constant on every 64-block -> v64 == u64 -> R_64(dt) == I_64 & H_64^2 == I_64!
 * Step 1 of Phase 2: ||mix_vel|| > 0 (tau_base = 0.40f) -> all 64 rows wake up with distinct frequency gradients! */
static int scar_seed_periodic64_mixer_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_mix,
    uint32_t rows,
    uint32_t cols,
    uint64_t seed
) {
    if (d_mix == NULL || rows < 64u || cols < 64u) return -1;
    uint32_t n_blk64 = rows >> 6;
    size_t row_bytes = (size_t)(cols >> 3);
    uint8_t* blk_codes = (uint8_t*)malloc((size_t)n_blk64 * row_bytes);
    if (blk_codes == NULL) {
        return -1;
    }
    float dummy_g = 0.0f;
    if (scar_seed_e8_ternary_operator((int)n_blk64, (int)cols, 0, 0.40f, seed, blk_codes, NULL, NULL, &dummy_g) != 0) {
        free(blk_codes);
        return -1;
    }
    uint8_t* dst_codes = dst_base + d_mix->byte_offset;
    for (uint32_t b = 0u; b < n_blk64; ++b) {
        const uint8_t* src_row = blk_codes + (size_t)b * row_bytes;
        for (uint32_t r = 0u; r < 64u; ++r) {
            memcpy(dst_codes + ((size_t)b * 64ULL + r) * row_bytes, src_row, row_bytes);
        }
    }
    free(blk_codes);
    d_mix->tau_base   = 0.40f;
    d_mix->gamma_scar = 0.0f;
    return 0;
}

/* Collinear Skew-Zero MoS Specialist Seed for new experts e in [e_start .. E1-1]:
 * Orthogonalizes new poles against existing [0 .. e_start-1] poles, packs harmonic 2-bit u_2bit & a_2bit,
 * and sets b_2bit == u_2bit with tiny positive gamma (1e-4f on existing cycles, 0.02f on new cycles).
 * Day 0: never displaces trained top-k0 experts, and if selected in top-k1 > top-k0 gives b == u -> U z1 - V z2 == 0!
 * Step 1 of Phase 2: opposite tangent gradients g_u = -g_b != 0 immediately break collinearity! */
static int scar_seed_collinear_mos_experts(
    float* poles_f32,           /* [E1, d_cond] */
    float* kg_f32,              /* [2, E1] */
    uint8_t* u_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint8_t* a_2bit,            /* [E1 * rm, d_ab / 4] */
    uint8_t* b_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint32_t e_start,
    uint32_t E1,
    uint32_t rm,
    uint32_t d_cond,
    uint32_t d_ab,
    uint32_t d_tgt,
    float init_kappa,
    float init_gamma,
    uint64_t seed
) {
    if (e_start >= E1 || rm == 0u) return 0;
    uint32_t n_new = E1 - e_start;
    uint32_t n_rows = n_new * rm;

    float* p_tmp = (float*)malloc((size_t)E1 * (size_t)d_cond * sizeof(float));
    float* u_dir = (float*)malloc((size_t)n_rows * (size_t)d_tgt * sizeof(float));
    float* a_dir = (float*)malloc((size_t)n_rows * (size_t)d_ab  * sizeof(float));
    if (p_tmp == NULL || u_dir == NULL || a_dir == NULL) {
        free(p_tmp);
        free(u_dir);
        free(a_dir);
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(p_tmp, (int)E1, (int)d_cond, seed);
    for (uint32_t e = e_start; e < E1; ++e) {
        float* pe = poles_f32 + (size_t)e * d_cond;
        memcpy(pe, p_tmp + (size_t)e * d_cond, (size_t)d_cond * sizeof(float));
        if (e < d_cond) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0u; prev < e; ++prev) {
                    const float* pp = poles_f32 + (size_t)prev * d_cond;
                    float dp = scar_simd_dot_f32(pe, pp, (int)d_cond);
                    for (uint32_t d = 0u; d < d_cond; ++d) pe[d] -= dp * pp[d];
                }
            }
        }
        scar_unit_row_2e_f32(pe, pe, (int)d_cond, 1e-12f);
    }

    for (uint32_t e = e_start; e < E1; ++e) {
        kg_f32[e]      = init_kappa;
        kg_f32[E1 + e] = init_gamma;
    }

    scar_build_harmonic_unit_frame_f32(u_dir, (int)n_rows, (int)d_tgt, seed ^ 0x9E3779B97F4A7C15ULL);
    scar_build_harmonic_unit_frame_f32(a_dir, (int)n_rows, (int)d_ab,  seed ^ 0xBF58476D1CE4E5B9ULL);
    size_t u_off = (size_t)(e_start * rm) * (size_t)((d_tgt + 3u) >> 2);
    size_t a_off = (size_t)(e_start * rm) * (size_t)((d_ab  + 3u) >> 2);
    size_t u_len = (size_t)n_rows * (size_t)((d_tgt + 3u) >> 2);
    scar_quantize_and_pack_ternary_2bit(u_dir, (int)n_rows, (int)d_tgt, u_2bit + u_off);
    scar_quantize_and_pack_ternary_2bit(a_dir, (int)n_rows, (int)d_ab,  a_2bit + a_off);
    memcpy(b_2bit + u_off, u_2bit + u_off, u_len);

    free(p_tmp);
    free(u_dir);
    free(a_dir);
    return 0;
}

int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc) {
    if (base == NULL || byte_len < 128u) {
        return -1;
    }
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, base, sizeof(shdr));
    if (memcmp(shdr.magic, "SCARFDv9", 8u) != 0 || shdr.version != 9u) {
        return -1;
    }
    if (verify_crc) {
        if (scar_crc32_compute(&shdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u) != shdr.hdr_crc32 ||
            scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != shdr.payload_crc32) {
            return -1;
        }
    }
    if (shdr.desc_offset < 64ULL || (shdr.desc_offset & 7ULL) != 0ULL || shdr.desc_offset > (uint64_t)byte_len ||
        (uint64_t)shdr.num_descriptors > ((uint64_t)byte_len - shdr.desc_offset) / sizeof(ScarTensorDescV9)) {
        return -1;
    }
    uint32_t snd = shdr.num_descriptors;
    _Static_assert(sizeof(ScarSpan64) == 16u, "ScarSpan64 must be 16 bytes");
#if (SIZE_MAX / 16u) - 2u < UINT32_MAX
    if ((size_t)snd > (SIZE_MAX / sizeof(ScarSpan64)) - 2u) {
        return -1;
    }
#endif
    ScarSpan64* spans = (ScarSpan64*)malloc(((size_t)snd + 2u) * sizeof(ScarSpan64));
    if (spans == NULL) {
        return -1;
    }
    uint64_t lid_seen[1024];
    memset(lid_seen, 0, sizeof(lid_seen));
    spans[0].lo = 0ULL;
    spans[0].hi = 64ULL;
    spans[1].lo = shdr.desc_offset;
    spans[1].hi = shdr.desc_offset + (uint64_t)snd * sizeof(ScarTensorDescV9);

    for (uint32_t i = 0u; i < snd; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == 0u) {
            free(spans);
            return -1;
        }
        uint64_t bit = 1ULL << (td.layer_id & 63u);
        if ((lid_seen[td.layer_id >> 6] & bit) != 0ULL) {
            free(spans);
            return -1;
        }
        lid_seen[td.layer_id >> 6] |= bit;
        if (td.byte_offset < 64ULL ||
            (td.byte_offset & 63ULL) != 0ULL ||
            td.byte_len == 0ULL ||
            td.byte_offset > (uint64_t)byte_len ||
            td.byte_len > (uint64_t)byte_len - td.byte_offset) {
            free(spans);
            return -1;
        }
        spans[2u + i].lo = td.byte_offset;
        spans[2u + i].hi = td.byte_offset + td.byte_len;
    }
    int disj_ok = scar_spans64_verify_disjoint(spans, (size_t)snd + 2u);
    free(spans);
    if (!disj_ok) {
        return -1;
    }
    if (verify_crc) {
        for (uint32_t i = 0u; i < snd; ++i) {
            ScarTensorDescV9 td;
            memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
            if (scar_crc32_compute(base + (size_t)td.byte_offset, (size_t)td.byte_len, 0u) != td.tensor_crc32) {
                return -1;
            }
        }
    }
    return 0;
}

static int scar_expand_or_promote_v9_internal(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override
) {
    if (in_path == NULL || out_path == NULL) return -1;

    ScarMmapView mv;
    if (scar_mmap_open(in_path, 0, &mv) != 0) {
        return -1;
    }
    if (mv.byte_len < 128u) {
        scar_mmap_close(&mv);
        return -1;
    }
    const uint8_t* s_base = (const uint8_t*)mv.base_ptr;
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, s_base, sizeof(shdr));

    if (((uintptr_t)s_base & 7u) != 0u ||
        scar_sfield_v9_verify_layout_bytes(s_base, mv.byte_len, 1) != 0) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_descs = (const ScarTensorDescV9*)(const void*)(s_base + shdr.desc_offset);
    uint32_t snd = shdr.num_descriptors;

    const int src_is_lean = (shdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1 : 0;
    const int out_is_lean = promote_to_titan ? 0 : src_is_lean;
    uint32_t df0 = shdr.d_form, dw0 = shdr.d_world, db0 = shdr.d_bus, dk0 = shdr.d_key, M0 = shdr.num_cycles;
    uint32_t V   = shdr.vocab_size;
    uint32_t G   = shdr.num_subspaces;
    uint32_t rs  = shdr.scar_rank;
    uint32_t E0  = shdr.num_mos_experts;
    uint32_t E1  = (target_mos_experts >= E0 && target_mos_experts > 0u) ? target_mos_experts : E0;
    if (df0 == 0u || dw0 == 0u || db0 == 0u || dk0 == 0u || M0 == 0u || V == 0u || G == 0u ||
        (df0 & 63u) != 0u || (dw0 & 63u) != 0u || (db0 & 63u) != 0u || (dk0 & 63u) != 0u ||
        (db0 % G) != 0u ||
        (target_d_form & 63u) != 0u || (target_d_world & 63u) != 0u ||
        (target_d_bus & 63u) != 0u || (target_d_key & 63u) != 0u ||
        target_d_form > 65472u || target_d_world > 65472u ||
        target_d_bus > 65472u || target_d_key > 65472u ||
        M0 > SCAR_MAX_MACRO_CYCLES || target_cycles > SCAR_MAX_MACRO_CYCLES || E1 > 65535u) {
        scar_mmap_close(&mv);
        return -1;
    }

    ScarEngineConfig cfg_work;
    if (out_is_lean) {
        scar_lean_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    } else {
        scar_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    }
    cfg_work.vocab_size = V;
    cfg_work.d_form  = ((target_d_form  >= df0 ? target_d_form  : df0) + 63u) & ~63u;
    cfg_work.d_world = ((target_d_world >= dw0 ? target_d_world : dw0) + 63u) & ~63u;
    cfg_work.d_bus   = ((target_d_bus   >= db0 ? target_d_bus   : db0) + 63u) & ~63u;
    cfg_work.d_key   = ((target_d_key   >= dk0 ? target_d_key   : dk0) + 63u) & ~63u;
    cfg_work.num_cycles = (target_cycles >= M0) ? target_cycles : M0;
    cfg_work.num_subspaces = G;
    cfg_work.scar_rank = rs;
    cfg_work.num_mos_experts = E1;
    if (cfg_work.d_form == 0u || cfg_work.d_form > 65472u ||
        cfg_work.d_world == 0u || cfg_work.d_world > 65472u ||
        cfg_work.d_bus == 0u || cfg_work.d_bus > 65472u || (cfg_work.d_bus % G) != 0u ||
        cfg_work.d_key == 0u || cfg_work.d_key > 65472u ||
        cfg_work.num_cycles > SCAR_MAX_MACRO_CYCLES || V > 65535u || G > 65535u || rs > 65535u) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_ff0 = scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_E8(0));
    if (s_ff0 == NULL || df0 == 0u || s_ff0->rows < 2u * df0 || (s_ff0->rows % (2u * df0)) != 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    uint32_t rb = s_ff0->rows / (2u * df0);
    if (rb == 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    cfg_work.base_rank = rb;

    const int flag_has_mos = ((shdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u) ? 1 : 0;
    int any_src_mos = 0;
    for (uint32_t m = 0u; m < M0; ++m) {
        if (scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m)) != NULL ||
            scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m)) != NULL) {
            any_src_mos = 1;
            break;
        }
    }

    uint32_t rm = 0u;
    float saved_topk = src_is_lean ? 1.0f : 2.0f;
    if (flag_has_mos || any_src_mos || E0 > 0u) {
        const ScarTensorDescV9* s_mu0 = scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_U(0));
        if (!flag_has_mos || E0 == 0u || s_mu0 == NULL || s_mu0->rows < E0 || (s_mu0->rows % E0) != 0u) {
            scar_mmap_close(&mv);
            return -1;
        }
        rm = s_mu0->rows / E0;
        if (rm == 0u || rm > 65535u) {
            scar_mmap_close(&mv);
            return -1;
        }
        const ScarTensorDescV9* s_mkg0 = scar_v9_find_const_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
        if (s_mkg0 != NULL && scar_isfinite_f32(s_mkg0->gamma_scar) &&
            s_mkg0->gamma_scar >= 1.0f && s_mkg0->gamma_scar <= 64.0f) {
            saved_topk = fminf(s_mkg0->gamma_scar, 4.0f);
        }
    } else if (E1 > 0u) {
        rm = 4u;
    }
    if (target_mos_topk > 0u && E1 > 0u) {
        uint32_t tk_clamped = target_mos_topk;
        if (tk_clamped > 4u) tk_clamped = 4u;
        if (tk_clamped > E1) tk_clamped = E1;
        saved_topk = (float)tk_clamped;
    }
    cfg_work.mos_rank = rm;
    cfg_work.mos_top_k = (uint32_t)(saved_topk + 0.5f);
    if (cfg_work.mos_top_k > 4u) cfg_work.mos_top_k = 4u;
    if (E1 > 0u && cfg_work.mos_top_k > E1) cfg_work.mos_top_k = E1;

    uint32_t df1 = cfg_work.d_form;
    uint32_t dw1 = cfg_work.d_world;
    uint32_t db1 = cfg_work.d_bus;
    uint32_t dk1 = cfg_work.d_key;
    uint32_t M1  = cfg_work.num_cycles;

    uint32_t d1_max_fw = (df1 > dw1) ? df1 : dw1;
    if ((uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d1_max_fw) ||
        (E1 > 0u && rm > 0u && (uint64_t)E1 > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        scar_mmap_close(&mv);
        return -1;
    }

    uint32_t in_qkv1  = df1 + dw1;
    uint32_t out_qkv1 = (2u * dk1 + db1 + G + 63u) & ~63u;
    uint32_t in_ff1   = (dw1 + db1 + 4u + 63u) & ~63u;
    uint32_t out_ff1  = 2u * df1 * rb;
    uint32_t in_fw1   = (df1 + db1 + 4u + 63u) & ~63u;
    uint32_t out_fw1  = 2u * dw1 * rb;

    #define SRC_DESC(lid) scar_v9_find_const_desc(s_descs, snd, (uint16_t)(lid))

    const int has_vp  = (SRC_DESC(SCAR_LID_VALUE_POLE) != NULL);
    const int has_gu  = (SRC_DESC(SCAR_LID_GOLDEN_U_LANG) != NULL);
    const int has_bs  = (SRC_DESC(SCAR_LID_BEHRENS_SCHARF) != NULL);
    const int has_p3d = (SRC_DESC(SCAR_LID_POINT3D_POLES) != NULL);
    const int has_tri = (SRC_DESC(SCAR_LID_TRI_COMPASS_E8) != NULL);
    const int has_p3v = (SRC_DESC(SCAR_LID_POINT3D_VEL_E8) != NULL);
    const int has_mix = (SRC_DESC(SCAR_LID_MIX_W_E8(0)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(0)) != NULL);

    const int want_vp  = promote_to_titan ? 1 : has_vp;
    const int want_gu  = 1; /* Mandatory GoldenSlice in 100% of models! */
    const int want_bs  = promote_to_titan ? 1 : has_bs;
    const int want_p3d = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3d));
    const int want_tri = promote_to_titan ? 1 : has_tri;
    const int want_p3v = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3v));
    const int want_mix = promote_to_titan ? 1 : (has_mix && !out_is_lean);

    #define DESC_OK(d_ptr, min_bytes) ((d_ptr) != NULL && (d_ptr)->byte_len >= (uint64_t)(min_bytes))
    {
        uint32_t in_qkv0 = df0 + dw0;
        uint32_t out_qkv0_min = 2u * dk0 + db0 + G;
        uint32_t in_ff0 = (dw0 + db0 + 4u + 63u) & ~63u;
        uint32_t in_fw0 = (df0 + db0 + 4u + 63u) & ~63u;
        const ScarTensorDescV9* sqkv = SRC_DESC(SCAR_LID_BUS_QKV_E8);
        #define E8_SCALES_OK(d) ((d) != NULL && scar_isfinite_f32((d)->tau_base) && scar_isfinite_f32((d)->gamma_scar))
        int bad_src =
            !DESC_OK(SRC_DESC(SCAR_LID_BYTE_FORM_POLES),   (uint64_t)V * df0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_BYTE_WORLD_POLES),  (uint64_t)V * dw0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_REFLEX_POLES),      (uint64_t)V * df0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_OUT_FORM_ANCHORS),  (uint64_t)V * df0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_OUT_WORLD_ANCHORS), (uint64_t)V * dw0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS),   (uint64_t)V * db0 * 4ULL) ||
            !DESC_OK(SRC_DESC(SCAR_LID_HEAD_SCALARS),      16ULL * 4ULL) ||
            !E8_SCALES_OK(sqkv) || sqkv->rows < out_qkv0_min || sqkv->rows > ((out_qkv0_min + 63u) & ~63u) || sqkv->cols != in_qkv0 ||
            !DESC_OK(sqkv, (uint64_t)sqkv->rows * (in_qkv0 >> 3));
        if (!bad_src) {
            /* Reject any NaN / +-Inf in all SCAR_TKIND_POLE_F32 & SCAR_TKIND_BUF_F32 source descriptors */
            for (uint32_t di = 0u; di < shdr.num_descriptors; ++di) {
                if (s_descs[di].kind == SCAR_TKIND_POLE_F32 || s_descs[di].kind == SCAR_TKIND_BUF_F32) {
                    if ((s_descs[di].byte_offset & 3ULL) != 0ULL || (s_descs[di].byte_len & 3ULL) != 0ULL) {
                        bad_src = 1;
                        break;
                    }
                    const float* fvals = (const float*)(const void*)(s_base + s_descs[di].byte_offset);
                    size_t nf = (size_t)(s_descs[di].byte_len >> 2);
                    for (size_t k = 0u; k < nf; ++k) {
                        if (!scar_isfinite_f32(fvals[k])) {
                            bad_src = 1;
                            break;
                        }
                    }
                    if (bad_src) break;
                }
            }
        }
        if (!bad_src) {
            const ScarTensorDescV9* d_hs0 = SRC_DESC(SCAR_LID_HEAD_SCALARS);
            const float* hs0 = (const float*)(const void*)(s_base + d_hs0->byte_offset);
            for (int k = 0; k < 16; ++k) {
                if (!scar_isfinite_f32(hs0[k])) { bad_src = 1; break; }
            }
        }
        /* V5-01: descriptor rank must equal hdr.scar_rank unconditionally.
         * With rs == 0 a descriptor carrying rank > 0 would otherwise skip this check and
         * the trained TERN_A/TERN_B scars would be silently dropped by the rewrite below. */
        if (!bad_src && sqkv->rank != rs) {
            bad_src = 1;
        }
        if (!bad_src && rs > 0u) {
            const ScarTensorDescV9* sqkv_ta = SRC_DESC(SCAR_LID_BUS_QKV_TERN_A);
            const ScarTensorDescV9* sqkv_tb = SRC_DESC(SCAR_LID_BUS_QKV_TERN_B);
            bad_src = !DESC_OK(sqkv_ta, (uint64_t)sqkv->rank * ((in_qkv0 + 3u) >> 2)) ||
                      !DESC_OK(sqkv_tb, (uint64_t)sqkv->rows * ((sqkv->rank + 3u) >> 2));
        }
        if (!bad_src && (has_p3d != has_p3v || ((shdr.flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u && (!has_p3d || !has_p3v)))) {
            bad_src = 1;
        }
        if (!bad_src && has_vp)  bad_src = !DESC_OK(SRC_DESC(SCAR_LID_VALUE_POLE), (uint64_t)dw0 * 4ULL);
        if (!bad_src && has_gu)  bad_src = !DESC_OK(SRC_DESC(SCAR_LID_GOLDEN_U_LANG), 8ULL * dw0 * 4ULL);
        if (!bad_src && has_bs)  bad_src = !DESC_OK(SRC_DESC(SCAR_LID_BEHRENS_SCHARF), 16ULL * dk0 * 4ULL);
        if (!bad_src && has_p3d) bad_src = !DESC_OK(SRC_DESC(SCAR_LID_POINT3D_POLES), (16ULL * dw0 + 48ULL) * 4ULL);
        if (!bad_src && has_tri) {
            const ScarTensorDescV9* stri = SRC_DESC(SCAR_LID_TRI_COMPASS_E8);
            bad_src = !E8_SCALES_OK(stri) || !DESC_OK(stri, (uint64_t)db0 * ((3u * dw0) >> 3)) || stri->rows != db0 || stri->cols != 3u * dw0 ||
                      stri->rank != rs; /* V5-01: unconditional rank match */
            if (!bad_src && rs > 0u) {
                const ScarTensorDescV9* stri_ta = SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_A);
                const ScarTensorDescV9* stri_tb = SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_B);
                bad_src = !DESC_OK(stri_ta, (uint64_t)stri->rank * (((3u * dw0) + 3u) >> 2)) ||
                          !DESC_OK(stri_tb, (uint64_t)db0 * ((stri->rank + 3u) >> 2));
            }
        }
        if (!bad_src && has_p3v) {
            const ScarTensorDescV9* sp3v = SRC_DESC(SCAR_LID_POINT3D_VEL_E8);
            /* V5-01: POINT3D_VEL has no ternary scars (rank must be 0, as in every loader) */
            bad_src = !E8_SCALES_OK(sp3v) || !DESC_OK(sp3v, 64ULL * ((dw0 + 64u) >> 3)) || sp3v->rows != 64u || sp3v->cols != dw0 + 64u ||
                      sp3v->rank != 0u;
        }
        for (uint32_t m = 0u; m < M0 && !bad_src; ++m) {
            const ScarTensorDescV9* sff = SRC_DESC(SCAR_LID_FLOW_F_E8(m));
            const ScarTensorDescV9* sfw = SRC_DESC(SCAR_LID_FLOW_W_E8(m));
            bad_src = !E8_SCALES_OK(sff) || !DESC_OK(sff, (uint64_t)(2u * rb * df0) * (in_ff0 >> 3)) || sff->rows != 2u * rb * df0 || sff->cols != in_ff0 ||
                      !E8_SCALES_OK(sfw) || !DESC_OK(sfw, (uint64_t)(2u * rb * dw0) * (in_fw0 >> 3)) || sfw->rows != 2u * rb * dw0 || sfw->cols != in_fw0 ||
                      sff->rank != rs || sfw->rank != rs; /* V5-01: unconditional rank match */
            if (!bad_src && rs > 0u) {
                const ScarTensorDescV9* sff_ta = SRC_DESC(SCAR_LID_FLOW_F_TA(m));
                const ScarTensorDescV9* sff_tb = SRC_DESC(SCAR_LID_FLOW_F_TB(m));
                const ScarTensorDescV9* sfw_ta = SRC_DESC(SCAR_LID_FLOW_W_TA(m));
                const ScarTensorDescV9* sfw_tb = SRC_DESC(SCAR_LID_FLOW_W_TB(m));
                bad_src = !DESC_OK(sff_ta, (uint64_t)sff->rank * ((in_ff0 + 3u) >> 2)) ||
                          !DESC_OK(sff_tb, (uint64_t)(2u * rb * df0) * ((sff->rank + 3u) >> 2)) ||
                          !DESC_OK(sfw_ta, (uint64_t)sfw->rank * ((in_fw0 + 3u) >> 2)) ||
                          !DESC_OK(sfw_tb, (uint64_t)(2u * rb * dw0) * ((sfw->rank + 3u) >> 2));
            }
            if (!bad_src && E0 > 0u && rm > 0u) {
                const ScarTensorDescV9* mf_kg = SRC_DESC(SCAR_LID_FLOW_F_MOS_KG(m));
                const ScarTensorDescV9* mf_u  = SRC_DESC(SCAR_LID_FLOW_F_MOS_U(m));
                const ScarTensorDescV9* mf_a  = SRC_DESC(SCAR_LID_FLOW_F_MOS_A(m));
                const ScarTensorDescV9* mf_b  = SRC_DESC(SCAR_LID_FLOW_F_MOS_B(m));
                const ScarTensorDescV9* mw_kg = SRC_DESC(SCAR_LID_FLOW_W_MOS_KG(m));
                const ScarTensorDescV9* mw_u  = SRC_DESC(SCAR_LID_FLOW_W_MOS_U(m));
                const ScarTensorDescV9* mw_a  = SRC_DESC(SCAR_LID_FLOW_W_MOS_A(m));
                const ScarTensorDescV9* mw_b  = SRC_DESC(SCAR_LID_FLOW_W_MOS_B(m));
                bad_src = !DESC_OK(SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m)), (uint64_t)E0 * dw0 * 4ULL) ||
                          !DESC_OK(mf_kg, 2ULL * E0 * 4ULL) ||
                          !scar_isfinite_f32(mf_kg->gamma_scar) || mf_kg->gamma_scar < 0.0f || mf_kg->gamma_scar > 64.0f ||
                          !DESC_OK(mf_u, (uint64_t)(E0 * rm) * ((df0 + 3u) >> 2)) || mf_u->rows != E0 * rm ||
                          !DESC_OK(mf_a, (uint64_t)(E0 * rm) * (((dw0 + db0) + 3u) >> 2)) || mf_a->rows != E0 * rm ||
                          !DESC_OK(mf_b, (uint64_t)(E0 * rm) * ((df0 + 3u) >> 2)) || mf_b->rows != E0 * rm ||
                          !DESC_OK(SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m)), (uint64_t)E0 * df0 * 4ULL) ||
                          !DESC_OK(mw_kg, 2ULL * E0 * 4ULL) ||
                          !scar_isfinite_f32(mw_kg->gamma_scar) || mw_kg->gamma_scar < 0.0f || mw_kg->gamma_scar > 64.0f ||
                          !DESC_OK(mw_u, (uint64_t)(E0 * rm) * ((dw0 + 3u) >> 2)) || mw_u->rows != E0 * rm ||
                          !DESC_OK(mw_a, (uint64_t)(E0 * rm) * (((df0 + db0) + 3u) >> 2)) || mw_a->rows != E0 * rm ||
                          !DESC_OK(mw_b, (uint64_t)(E0 * rm) * ((dw0 + 3u) >> 2)) || mw_b->rows != E0 * rm;
                if (!bad_src) {
                    const float* fkg0 = (const float*)(const void*)(s_base + mf_kg->byte_offset);
                    const float* wkg0 = (const float*)(const void*)(s_base + mw_kg->byte_offset);
                    for (size_t k = 0u; k < 2ULL * (size_t)E0; ++k) {
                        if (!scar_isfinite_f32(fkg0[k]) || !scar_isfinite_f32(wkg0[k])) {
                            bad_src = 1;
                            break;
                        }
                    }
                }
            }
            if (!bad_src && !src_is_lean && (has_mix || SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL || SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL)) {
                const ScarTensorDescV9* smw = SRC_DESC(SCAR_LID_MIX_W_E8(m));
                const ScarTensorDescV9* smf = SRC_DESC(SCAR_LID_MIX_F_E8(m));
                bad_src = !E8_SCALES_OK(smw) || !DESC_OK(smw, (uint64_t)dw0 * ((df0 + db0) >> 3)) || smw->rows != dw0 || smw->cols != df0 + db0 ||
                          !E8_SCALES_OK(smf) || !DESC_OK(smf, (uint64_t)df0 * ((dw0 + db0) >> 3)) || smf->rows != df0 || smf->cols != dw0 + db0 ||
                          smw->rank != 0u || smf->rank != 0u; /* V5-01: MIX_* carry no ternary scars */
            }
        }
        #undef E8_SCALES_OK
        if (bad_src) {
            scar_mmap_close(&mv);
            return -1;
        }
    }
    #undef DESC_OK

    uint32_t src_f2_pb = src_is_lean ? 1u : 8u;
    uint32_t src_wy_csz = src_is_lean ? 16u : 64u;
    float src_s1_g0 = src_is_lean ? 0.0f : 0.18f;
    float src_s2_surp = src_is_lean ? 0.32f : 0.45f;
    {
        const ScarTensorDescV9* s_hs_meta = SRC_DESC(SCAR_LID_HEAD_SCALARS);
        if (s_hs_meta != NULL && scar_isfinite_f32(s_hs_meta->gamma_scar) &&
            s_hs_meta->gamma_scar > 0.0f && s_hs_meta->gamma_scar <= 1.0f) {
            src_f2_pb = 8u;
        }
        const ScarTensorDescV9* s_vp_meta = SRC_DESC(SCAR_LID_VALUE_POLE);
        if (s_vp_meta != NULL && scar_isfinite_f32(s_vp_meta->tau_base) && s_vp_meta->tau_base >= 0.0f && s_vp_meta->tau_base <= 2.0f &&
            scar_isfinite_f32(s_vp_meta->gamma_scar) && s_vp_meta->gamma_scar >= 0.0f && s_vp_meta->gamma_scar <= 2.0f) {
            src_s1_g0 = s_vp_meta->tau_base;
            src_s2_surp = s_vp_meta->gamma_scar;
        }
        const ScarTensorDescV9* s_gu_meta = SRC_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (s_gu_meta != NULL) {
            scar_unpack_golden_exec_caps(
                s_gu_meta->rank, s_gu_meta->tau_base, s_gu_meta->gamma_scar,
                &src_f2_pb, &src_wy_csz, &src_s1_g0, &src_s2_surp
            );
        }
    }
    uint32_t dst_golden_caps = scar_pack_golden_exec_caps(src_f2_pb, src_wy_csz);

    size_t max_descs = 32u + (size_t)M1 * 20u;
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_FORM_POLES,   V,  df1, 0, 1.0f, 0.0f, (uint64_t)V * df1 * 4ULL, "byte_form_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_WORLD_POLES,  V,  dw1, 0, 1.0f, 0.0f, (uint64_t)V * dw1 * 4ULL, "byte_world_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_REFLEX_POLES,      V,  df1, 0, 1.0f, 0.0f, (uint64_t)V * df1 * 4ULL, "reflex_poles");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_FORM_ANCHORS,  V,  df1, 0, 1.0f, 0.0f, (uint64_t)V * df1 * 4ULL, "out_form_anchors");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_WORLD_ANCHORS, V,  dw1, 0, 1.0f, 0.0f, (uint64_t)V * dw1 * 4ULL, "out_world_anchors");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V,  db1, 0, 1.0f, 0.0f, (uint64_t)V * db1 * 4ULL, "out_bus_anchors");
    if (want_vp)  scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,     1,  dw1, 0, src_s1_g0, src_s2_surp, (uint64_t)dw1 * 4ULL,     "value_pole");
    if (want_gu)  scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_GOLDEN_U_LANG,  8,  dw1, dst_golden_caps, src_s1_g0, src_s2_surp, 8ULL * dw1 * 4ULL,        "golden_u_lang");
    if (want_bs)  scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_BEHRENS_SCHARF, 16, dk1, 0, 1.0f, 0.0f, 16ULL * dk1 * 4ULL,       "behrens_scharf");
    scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  SCAR_LID_HEAD_SCALARS,     16,    1, 0, 1.0f, 0.0f, 16ULL * 4ULL,             "head_scalars");
    if (want_p3d) scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES,  16, cfg_work.d_world + 3u, 0, 1.0f, 0.0f, 16ULL * (cfg_work.d_world + 3u) * 4ULL, "point3d_poles");

    scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_BUS_QKV_E8, out_qkv1, in_qkv1, rs, 0.0f, 0.0f, (uint64_t)out_qkv1 * (in_qkv1 >> 3), "bus_qkv_e8");
    if (rs > 0u) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_A, rs, in_qkv1, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_qkv1 + 3u) >> 2), "bus_qkv_ta");
        scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_B, out_qkv1, rs, rs, 0.0f, 0.0f, (uint64_t)out_qkv1 * ((rs + 3u) >> 2), "bus_qkv_tb");
    }

    if (want_tri) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_TRI_COMPASS_E8, db1, 3u * cfg_work.d_world, rs, 0.0f, 0.0f, (uint64_t)db1 * ((3u * cfg_work.d_world) >> 3), "tri_compass_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_A, rs, 3u * cfg_work.d_world, rs, 0.0f, 0.0f, (uint64_t)rs * (((3u * cfg_work.d_world) + 3u) >> 2), "tri_compass_ta");
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_B, db1, rs, rs, 0.0f, 0.0f, (uint64_t)db1 * ((rs + 3u) >> 2), "tri_compass_tb");
        }
    }
    if (want_p3v) {
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, SCAR_LID_POINT3D_VEL_E8, 64u, cfg_work.d_world + 64u, 0u, 0.45f, 0.0f, 64ULL * ((cfg_work.d_world + 64u) >> 3), "point3d_vel_e8");
    }

    for (uint32_t m = 0; m < M1; ++m) {
        char nm[32];
        snprintf(nm, sizeof(nm), "flow_f_e8_c%u", m);
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_F_E8(m), out_ff1, in_ff1, rs, 0.0f, 0.0f, (uint64_t)out_ff1 * (in_ff1 >> 3), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_f_ta_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TA(m), rs, in_ff1, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_ff1 + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "flow_f_tb_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TB(m), out_ff1, rs, rs, 0.0f, 0.0f, (uint64_t)out_ff1 * ((rs + 3u) >> 2), nm);
        }
        if (E1 > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_f_p_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), E1, cfg_work.d_world, rm, 1.0f, 0.0f, (uint64_t)E1 * cfg_work.d_world * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_kg_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m), 2u, E1, rm, 1.0f, saved_topk, 2ULL * E1 * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_u_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), E1 * rm, df1, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * ((df1 + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_f_a_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), E1 * rm, cfg_work.d_world + db1, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * (((cfg_work.d_world + db1) + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_f_b_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m), E1 * rm, df1, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * ((df1 + 3u) >> 2), nm);
        }

        snprintf(nm, sizeof(nm), "flow_w_e8_c%u", m);
        scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_W_E8(m), out_fw1, in_fw1, rs, 0.0f, 0.0f, (uint64_t)out_fw1 * (in_fw1 >> 3), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_w_ta_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TA(m), rs, in_fw1, rs, 0.0f, 0.0f, (uint64_t)rs * ((in_fw1 + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "flow_w_tb_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TB(m), out_fw1, rs, rs, 0.0f, 0.0f, (uint64_t)out_fw1 * ((rs + 3u) >> 2), nm);
        }
        if (E1 > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_w_p_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), E1, df1, rm, 1.0f, 0.0f, (uint64_t)E1 * df1 * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_kg_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m), 2u, E1, rm, 1.0f, saved_topk, 2ULL * E1 * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_u_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), E1 * rm, cfg_work.d_world, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * ((cfg_work.d_world + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_w_a_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), E1 * rm, df1 + db1, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * (((df1 + db1) + 3u) >> 2), nm);
            snprintf(nm, sizeof(nm), "mos_w_b_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m), E1 * rm, cfg_work.d_world, rm, 1.0f, 0.0f, (uint64_t)(E1 * rm) * ((cfg_work.d_world + 3u) >> 2), nm);
        }

        if (want_mix) {
            snprintf(nm, sizeof(nm), "mix_w_e8_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_W_E8(m), cfg_work.d_world, df1 + db1, 0u, 0.0f, 0.0f, (uint64_t)cfg_work.d_world * ((df1 + db1) >> 3), nm);
            snprintf(nm, sizeof(nm), "mix_f_e8_c%u", m);
            scar_v9_reserve_desc(&bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_F_E8(m), df1, cfg_work.d_world + db1, 0u, 0.0f, 0.0f, (uint64_t)df1 * ((cfg_work.d_world + db1) >> 3), nm);
        }
    }

    uint64_t desc_off = 64ULL;
    uint64_t pay_off  = SCAR_ALIGN64(desc_off + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].byte_offset += pay_off;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64(pay_off + bld.cur_offset);
    void* d_raw = NULL;
    if (posix_memalign(&d_raw, 64u, total_bytes) != 0 || d_raw == NULL) {
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    memset(d_raw, 0, total_bytes);
    uint8_t* d_base = (uint8_t*)d_raw;

    #define DST_DESC(lid) scar_v9_find_mut_desc(&bld, (uint16_t)(lid))

    /* 1. Expand Float32 Poles & Auxiliary Buffers (or seed Day-0 zero-shock Titan organs!) */
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   V, db0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   db1);
    if (want_vp) {
        if (has_vp) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), cfg_work.d_world);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = SRC_DESC(SCAR_LID_VALUE_POLE)->tau_base;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = SRC_DESC(SCAR_LID_VALUE_POLE)->gamma_scar;
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, (int)cfg_work.d_world, 563ULL);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = src_s1_g0;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = src_s2_surp;
        }
    }
    if (want_gu) {
        if (has_gu) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), 8, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), cfg_work.d_world);
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), 8, (int)cfg_work.d_world, 607ULL);
        }
    }
    if (want_bs) {
        if (has_bs) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), 16, dk0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), dk1);
        } else {
            /* Day-0 Zero-Shock: rows 0..7 u_tilde == 0 (P_BS == I), rows 8..15 u_jam harmonic orthonormal! */
            float* bs_ptr = (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset);
            scar_build_harmonic_unit_frame_f32(bs_ptr + 8u * dk1, 8, (int)dk1, 641ULL);
        }
    }
    memcpy(d_base + DST_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, s_base + SRC_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, 16u * sizeof(float));
    DST_DESC(SCAR_LID_HEAD_SCALARS)->rank       = (promote_to_titan && src_is_lean)
        ? scar_pack_sfield_bus_caps(16u, 16u)
        : SRC_DESC(SCAR_LID_HEAD_SCALARS)->rank;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->tau_base   = SRC_DESC(SCAR_LID_HEAD_SCALARS)->tau_base;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar = SRC_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar;

    if (want_p3d) {
        float* dp3 = (float*)(void*)(d_base + DST_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
        if (has_p3d) {
            const float* sp3 = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
            scar_copy_f32_rows_padded(sp3, 16u, dw0, dp3, cfg_work.d_world);
            memcpy(dp3 + 16u * cfg_work.d_world, sp3 + 16u * dw0, 48u * sizeof(float));
        } else {
            scar_build_harmonic_unit_frame_f32(dp3, 16, (int)cfg_work.d_world, 701ULL);
            float* dirs3 = dp3 + 16u * cfg_work.d_world;
            const float two_pi = 6.283185307179586f;
            for (int i = 0; i < 16; ++i) {
                float y = 1.0f - 2.0f * ((float)i + 0.5f) / 16.0f;
                float r = sqrtf(fmaxf(0.0f, 1.0f - y * y));
                float th = two_pi * fmodf((float)i * 0.61803398875f, 1.0f);
                float rad = 0.85f + 0.30f * cosf(3.0f * th);
                dirs3[i * 3 + 0] = rad * r * cosf(th);
                dirs3[i * 3 + 1] = rad * y;
                dirs3[i * 3 + 2] = rad * r * sinf(th);
            }
        }
    }

    /* 2. Expand BUS_QKV_E8 (+ optional TRI_COMPASS_E8, POINT3D_VEL_E8) */
    {
        ScarIsoSegMap r_qkv[4] = {
            {0u,              0u,              dk0},
            {dk0,             dk1,             dk0},
            {2u * dk0,        2u * dk1,        db0},
            {2u * dk0 + db0,  2u * dk1 + db1,  G}
        };
        ScarIsoSegMap c_qkv[2] = {
            {0u,  0u,  df0},
            {df0, df1, dw0}
        };
        scar_expand_e8_ternary_segmented(
            s_base, SRC_DESC(SCAR_LID_BUS_QKV_E8), rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            d_base, DST_DESC(SCAR_LID_BUS_QKV_E8), rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            r_qkv, 4, c_qkv, 2
        );
    }
    if (want_tri) {
        if (has_tri) {
            ScarIsoSegMap r_tri[1] = {{0u, 0u, db0}};
            ScarIsoSegMap c_tri[3] = {
                {0u,       0u,                    dw0},
                {dw0,      cfg_work.d_world,      dw0},
                {2u * dw0, 2u * cfg_work.d_world, dw0}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                d_base, DST_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                r_tri, 1, c_tri, 3
            );
        } else {
            /* Day-0 Zero-Shock: harmonic E8/ternary directions seeded, tau_base=0, gamma_scar=0 */
            ScarTensorDescV9* de = DST_DESC(SCAR_LID_TRI_COMPASS_E8);
            ScarTensorDescV9* da = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
            ScarTensorDescV9* dbb = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
            float dummy_g = 0.0f;
            if (scar_seed_e8_ternary_operator(
                    (int)db1, (int)(3u * cfg_work.d_world), (int)rs, 0.55f, 1301ULL,
                    d_base + de->byte_offset,
                    da ? (d_base + da->byte_offset) : NULL,
                    dbb ? (d_base + dbb->byte_offset) : NULL,
                    &dummy_g
                ) != 0) {
                free(d_base);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            de->tau_base = 0.0f;
            de->gamma_scar = 0.0f;
        }
    }
    if (want_p3v) {
        if (has_p3v) {
            ScarIsoSegMap r_p3[1] = {{0u, 0u, 64u}};
            ScarIsoSegMap c_p3[2] = {
                {0u,  0u,               dw0},
                {dw0, cfg_work.d_world, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_POINT3D_VEL_E8), NULL, NULL,
                d_base, DST_DESC(SCAR_LID_POINT3D_VEL_E8), NULL, NULL,
                r_p3, 1, c_p3, 2
            );
        } else {
            ScarTensorDescV9* dp3v = DST_DESC(SCAR_LID_POINT3D_VEL_E8);
            float dummy_g = 0.0f;
            if (scar_seed_e8_ternary_operator(64, (int)(cfg_work.d_world + 64u), 0, 0.45f, 1409ULL, d_base + dp3v->byte_offset, NULL, NULL, &dummy_g) != 0) {
                free(d_base);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            dp3v->tau_base = 0.45f;
        }
    }

    /* 3. Expand Existing Cycles (m < M0) Isometrically; Initialize New Cycles (m >= M0) as Exact Identity */
    ScarIsoSegMap* r_flow = (ScarIsoSegMap*)malloc((size_t)2u * rb * sizeof(ScarIsoSegMap));
    if (r_flow == NULL) {
        free(d_base);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    int seed_err = 0;
    double sum_abs_gam_f = 0.0, sum_abs_gam_w = 0.0;
    uint32_t cnt_gam_f = 0u, cnt_gam_w = 0u;
    for (uint32_t m = 0; m < M1 && !seed_err; ++m) {
        if (m < M0) {
            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * df0;
                r_flow[j].dst_off = j * df1;
                r_flow[j].len     = df0;
            }
            ScarIsoSegMap c_ff[3] = {
                {0u,        0u,                     dw0},
                {dw0,       cfg_work.d_world,       db0},
                {dw0 + db0, cfg_work.d_world + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_ff, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_f = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_f = 0.0;
                uint32_t cyc_cnt_gam_f = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset), E0, dw0,
                        dp_f, cfg_work.d_world
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                    float mos_scale_f = sqrtf((float)(cfg_work.d_world + db1) / (float)(dw0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_f);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_f += g_abs;
                            ++cyc_cnt_gam_f;
                        }
                        sum_abs_gam_f += g_abs;
                        ++cnt_gam_f;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        memcpy(du + (size_t)r * ((df1 + 3u) >> 2), su + (size_t)r * ((df0 + 3u) >> 2), (df0 + 3u) >> 2);
                        memcpy(db_p + (size_t)r * ((df1 + 3u) >> 2), sb + (size_t)r * ((df0 + 3u) >> 2), (df0 + 3u) >> 2);
                        memcpy(da + (size_t)r * (((cfg_work.d_world + db1) + 3u) >> 2), sa + (size_t)r * (((dw0 + db0) + 3u) >> 2), (dw0 + 3u) >> 2);
                        memcpy(da + (size_t)r * (((cfg_work.d_world + db1) + 3u) >> 2) + ((cfg_work.d_world + 3u) >> 2),
                               sa + (size_t)r * (((dw0 + db0) + 3u) >> 2) + ((dw0 + 3u) >> 2), (db0 + 3u) >> 2);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_f > 0u && cyc_sum_gam_f > 0.0)
                        ? (float)(cyc_sum_gam_f / (double)cyc_cnt_gam_f)
                        : ((cnt_gam_f > 0u && sum_abs_gam_f > 0.0) ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : 0.15f);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = 0.15f;
                    /* Day-0 Zero-Shock: kappa = 1.01f guarantees gate == 0.0f on existing macro-cycles m < M0 (even E0 == 0 -> E1 > 0),
                     * while storing full active_mean gamma on disk; Step 1 of training wakes kappa -> 0.15f! */
                    float init_kap = 1.01f;
                    if (scar_seed_collinear_mos_experts(
                            dp_f, dkg, du, da, db_p, e_copied, E1, rm,
                            cfg_work.d_world, cfg_work.d_world + db1, df1,
                            init_kap, init_gam, 8801ULL + m * 53ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * dw0;
                r_flow[j].dst_off = j * cfg_work.d_world;
                r_flow[j].len     = dw0;
            }
            ScarIsoSegMap c_fw[3] = {
                {0u,        0u,        df0},
                {df0,       df1,       db0},
                {df0 + db0, df1 + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_fw, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_w = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_w = 0.0;
                uint32_t cyc_cnt_gam_w = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset), E0, df0,
                        dp_w, df1
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                    float mos_scale_w = sqrtf((float)(df1 + db1) / (float)(df0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_w);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_w += g_abs;
                            ++cyc_cnt_gam_w;
                        }
                        sum_abs_gam_w += g_abs;
                        ++cnt_gam_w;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        memcpy(du + (size_t)r * ((cfg_work.d_world + 3u) >> 2), su + (size_t)r * ((dw0 + 3u) >> 2), (dw0 + 3u) >> 2);
                        memcpy(db_p + (size_t)r * ((cfg_work.d_world + 3u) >> 2), sb + (size_t)r * ((dw0 + 3u) >> 2), (dw0 + 3u) >> 2);
                        memcpy(da + (size_t)r * (((df1 + db1) + 3u) >> 2), sa + (size_t)r * (((df0 + db0) + 3u) >> 2), (df0 + 3u) >> 2);
                        memcpy(da + (size_t)r * (((df1 + db1) + 3u) >> 2) + ((df1 + 3u) >> 2),
                               sa + (size_t)r * (((df0 + db0) + 3u) >> 2) + ((df0 + 3u) >> 2), (db0 + 3u) >> 2);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_w > 0u && cyc_sum_gam_w > 0.0)
                        ? (float)(cyc_sum_gam_w / (double)cyc_cnt_gam_w)
                        : ((cnt_gam_w > 0u && sum_abs_gam_w > 0.0) ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : 0.15f);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = 0.15f;
                    float init_kap = 1.01f;
                    if (scar_seed_collinear_mos_experts(
                            dp_w, dkg, du, da, db_p, e_copied, E1, rm,
                            df1, df1 + db1, cfg_work.d_world,
                            init_kap, init_gam, 8903ULL + m * 59ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            if (want_mix) {
                if (has_mix && !src_is_lean && SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL) {
                    ScarIsoSegMap r_mw[1] = {{0u, 0u, dw0}};
                    ScarIsoSegMap c_mw[2] = {{0u, 0u, df0}, {df0, df1, db0}};
                    scar_expand_e8_ternary_segmented(
                        s_base, SRC_DESC(SCAR_LID_MIX_W_E8(m)), NULL, NULL,
                        d_base, DST_DESC(SCAR_LID_MIX_W_E8(m)), NULL, NULL,
                        r_mw, 1, c_mw, 2
                    );
                    ScarIsoSegMap r_mf[1] = {{0u, 0u, df0}};
                    ScarIsoSegMap c_mf[2] = {{0u, 0u, dw0}, {dw0, cfg_work.d_world, db0}};
                    scar_expand_e8_ternary_segmented(
                        s_base, SRC_DESC(SCAR_LID_MIX_F_E8(m)), NULL, NULL,
                        d_base, DST_DESC(SCAR_LID_MIX_F_E8(m)), NULL, NULL,
                        r_mf, 1, c_mf, 2
                    );
                } else {
                    if (scar_seed_periodic64_mixer_e8(d_base, DST_DESC(SCAR_LID_MIX_W_E8(m)), cfg_work.d_world, df1 + db1, 6007ULL + m * 59ULL) != 0 ||
                        scar_seed_periodic64_mixer_e8(d_base, DST_DESC(SCAR_LID_MIX_F_E8(m)), df1, cfg_work.d_world + db1, 6101ULL + m * 61ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }
        } else {
            /* New cycle m >= M0: Collinear Skew-Zero Cayley + Collinear MoS + Periodic-64 Mixer -> exact R == I on Day 0, live wakeup on Step 1! */
            if (scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                    rb * df1, in_ff1, rs, 7103ULL + m * 71ULL
                ) != 0 ||
                scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                    rb * cfg_work.d_world, in_fw1, rs, 7207ULL + m * 73ULL
                ) != 0) {
                seed_err = 1;
            }
            if (!seed_err && want_mix) {
                if (scar_seed_periodic64_mixer_e8(d_base, DST_DESC(SCAR_LID_MIX_W_E8(m)), cfg_work.d_world, df1 + db1, 6007ULL + m * 59ULL) != 0 ||
                    scar_seed_periodic64_mixer_e8(d_base, DST_DESC(SCAR_LID_MIX_F_E8(m)), df1, cfg_work.d_world + db1, 6101ULL + m * 61ULL) != 0) {
                    seed_err = 1;
                }
            }
            if (!seed_err && E1 > 0u && rm > 0u) {
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                float init_gam_f = (cnt_gam_f > 0u && sum_abs_gam_f > 0.0)
                    ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : 0.15f;
                if (!scar_isfinite_f32(init_gam_f) || init_gam_f <= 0.0f) init_gam_f = 0.15f;
                float init_gam_w = (cnt_gam_w > 0u && sum_abs_gam_w > 0.0)
                    ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : 0.15f;
                if (!scar_isfinite_f32(init_gam_w) || init_gam_w <= 0.0f) init_gam_w = 0.15f;
                if (scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset,
                        0u, E1, rm, cfg_work.d_world, cfg_work.d_world + db1, df1,
                        0.15f, init_gam_f, 9001ULL + m * 37ULL) != 0 ||
                    scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset,
                        0u, E1, rm, df1, df1 + db1, cfg_work.d_world,
                        0.15f, init_gam_w, 9103ULL + m * 41ULL) != 0) {
                    seed_err = 1;
                }
            }
        }
    }
    free(r_flow);
    if (seed_err) {
        free(d_base);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }

    #undef DST_DESC
    #undef SRC_DESC

    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            d_base + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(d_base + desc_off, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 dhdr;
    memset(&dhdr, 0, sizeof(dhdr));
    memcpy(dhdr.magic, "SCARFDv9", 8u);
    dhdr.version = 9u;
    dhdr.flags = (shdr.flags & ~((uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_3D
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_UVV
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS))
               | (uint32_t)SCAR_SFIELD_FLAG_CRYSTAL_ONLY
               | (out_is_lean ? (uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
               | ((E1 > 0u && rm > 0u) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS : 0u)
               | ((want_p3d && want_p3v) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_3D : 0u);
    dhdr.d_form = (uint16_t)df1;
    dhdr.d_world = (uint16_t)cfg_work.d_world;
    dhdr.d_bus = (uint16_t)db1;
    dhdr.d_key = (uint16_t)dk1;
    dhdr.num_cycles = (uint16_t)M1;
    dhdr.num_subspaces = (uint16_t)G;
    dhdr.vocab_size = (uint16_t)V;
    dhdr.scar_rank = (uint16_t)rs;
    dhdr.num_descriptors = (uint32_t)bld.count;
    dhdr.num_mos_experts = (E1 > 0u && rm > 0u) ? E1 : 0u;
    dhdr.desc_offset = desc_off;
    dhdr.payload_offset = pay_off;
    dhdr.payload_crc32 = scar_crc32_compute(d_base + 64u, total_bytes - 64u, 0u);
    dhdr.hdr_crc32 = scar_crc32_compute(&dhdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u);
    memcpy(d_base, &dhdr, sizeof(dhdr));

    free(bld.descs);
    scar_mmap_close(&mv);

    int fd = open(out_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        free(d_base);
        return -1;
    }
    int rc = scar_write_all_fd(fd, d_base, total_bytes);
    close(fd);
    free(d_base);
    return rc;
}

int scar_promote_and_grow_v9(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        target_mos_experts, target_mos_topk, promote_to_titan, enable_3d_override
    );
}

int scar_expand_model_v9_isometric(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 0, -1
    );
}

int scar_promote_lean_to_titan_v9(
    const char* in_lean_path,
    const char* out_titan_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_lean_path, out_titan_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 1, -1
    );
}

void scar_auto_grow_default_config(ScarAutoGrowConfig* cfg, uint32_t d_model_init, uint32_t total_steps) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));

    uint32_t d_clamped = (d_model_init > 65472u) ? 65472u : d_model_init;
    uint32_t d0 = (d_clamped >= 64u) ? ((d_clamped + 63u) & ~63u) : 256u;
    if (d0 > 65472u) d0 = 65472u;
    uint32_t steps = (total_steps >= 4u) ? total_steps : 100u;
    uint32_t d1 = (d0 <= 32736u) ? (2u * d0) : 65472u;

    cfg->d_model_init        = d0;
    cfg->lean_cycles         = 1u;
    cfg->lean_experts        = 4u;
    cfg->lean_topk           = 1u;
    cfg->base_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->scar_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->mos_rank            = 4u;
    cfg->enable_proper_time  = 0u;
    cfg->enable_point_3d     = 0;
    cfg->keep_3d_off_in_titan = 0;

    cfg->target_d_world      = d1;
    cfg->target_cycles       = (d1 >= 512u) ? 4u : 3u;
    cfg->target_mos_experts  = 4u * cfg->lean_experts; /* e.g., 4 -> 16 sparse specialists */
    cfg->target_mos_topk     = 2u;
    cfg->titan_vernier_bits  = 8u;
    cfg->titan_fast_rank     = 16u;

    cfg->total_steps          = steps;
    cfg->batch_size           = 32u;   /* Tuned for NVIDIA CUDA 80GB VRAM */
    cfg->seq_len              = 2048u;
    cfg->lr_e8_phase1         = 0.040f;
    cfg->lr_pole_phase1       = 0.030f;
    cfg->lr_e8_phase2         = 0.020f;
    cfg->lr_pole_phase2       = 0.015f;
    cfg->cosine_lr            = 0u;
    cfg->lr_min_scale         = 0.10f;
    uint32_t three_q_steps = (uint32_t)(((uint64_t)steps * 3ULL) / 4ULL);
    cfg->min_lean_steps       = (steps / 4u >= 4u) ? (steps / 4u) : 2u;
    cfg->max_lean_steps       = (three_q_steps > cfg->min_lean_steps) ? three_q_steps : cfg->min_lean_steps;
    cfg->check_every          = (steps >= 40u) ? 10u : ((steps >= 10u) ? 2u : 1u);
    cfg->voronoi_stall_thresh = 0.0025f;
    cfg->min_live_grad_norm   = 1e-3f;
    cfg->plateau_rel_tol      = 0.010f;
}

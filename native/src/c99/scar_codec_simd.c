/*
 * native/src/c99/scar_codec_simd.c
 *
 * Sovereign Zero-Dependency C99/C11 + Hardware SIMD Kernels (Arm NEON + x86_64 AVX2/FMA + Portable C11):
 *   1. scar_simd_fwht64_batch_f32:
 *      Optional Rademacher sign pre-modulation + 6-stage Sylvester-Walsh-Hadamard butterfly
 *      normalized by 1/8.0f = 1/sqrt(64) (exact orthogonal involution when signs64 == NULL).
 *   2. scar_simd_e8_ternary_gemm_f32:
 *      Zero-materialization Gosset E8 (1.000 bpw + 0x00 Vacuum + H_8 shell) + 2-bit C^1 Ternary Scar GEMM:
 *        x_rot[b*64 .. b*64+63] = (1/8.0f) * FWHT64(x_n[b*64..] * signs_in[b*64..])
 *        y_out[n, o] = (tau_base / sqrt(I)) * sum_g <x_rot[8g..8g+7], lut_e8[codes_u8[o, g]]>
 *                    + (gamma_scar / sqrt(I * max(1, r_s))) * ((x_rot @ A_tern^T) @ B_tern^T)[o]
 *   3. scar_e8_blocks_gather_f32:
 *      True O(1) random 64-float block decode from codes_u8 + block_scales + uint64 zero_masks (Zero-Bleed).
 *   4. scar_scache_biorth_recall_unbounded_f32:
 *      Unbounded SPD Cholesky Gram solver (K K^T + lambda I) alpha = K q in pre-allocated scratch_arena
 *      (zero malloc, zero 256ch/128slot static ceiling).
 *   5. scar_build_harmonic_unit_frame_f32:
 *      Zero-Gaussian Fresnel golden-ratio chirp + two-pass Modified Gram-Schmidt (MGS2) QR (rows <= cols && rows <= 256)
 *      and GF(8) Bent/Kerdock + FWHT-64 rotated block-orthonormal / tight frames (rows > cols or rows > 256),
 *      exact unit rows via 2^E norm.
 *   6. scar_cayley_woodbury_schur_strang_step_f32:
 *      Unrestricted-rank (r = 4, 8, 16, 20, 24, 32, 64+) symplectic Cayley-Woodbury step via Strang tiling (r_tile <= 24)
 *      and exact 2x2 Block Schur Complement, preserving ||y||_2 == ||x||_2 and exact algebraic -dt inverse.
 *   7. Shared C99 Linear Algebra Helpers (Conway-Sloane O(8) E8 encoder, One-Sided Jacobi SVD, SPD Cholesky).
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <float.h>
#include <math.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(SCAR_FORCE_SCALAR_FALLBACK)
#include <arm_neon.h>
#define SCAR_USE_NEON 1
#elif defined(__AVX2__) && !defined(SCAR_FORCE_SCALAR_FALLBACK)
#include <immintrin.h>
#define SCAR_USE_AVX2 1
#ifdef __FMA__
#define SCAR_MM256_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define SCAR_MM_FMADD_PS(a, b, c)    _mm_fmadd_ps((a), (b), (c))
#else
#define SCAR_MM256_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#define SCAR_MM_FMADD_PS(a, b, c)    _mm_add_ps(_mm_mul_ps((a), (b)), (c))
#endif
#endif

/* ============================================================================
 * 1. Canonical Shared LUTs (8 KiB Gosset E8 + 4 KiB 2-Bit Ternary + 4 KiB D4 VQ4)
 * ============================================================================ */

SCAR_ALIGN32 static float g_scar_e8_lut[256][8];
SCAR_ALIGN32 static uint16_t g_scar_e8h_orbits_u16[256];
SCAR_ALIGN32 static uint16_t g_scar_e8h10_orbits_u16[SCAR_E8H10_LUT_LEN];
SCAR_ALIGN32 static float g_scar_tern_lut4[256][4];
SCAR_ALIGN32 static float g_scar_d4_lut256[256][4];
SCAR_ALIGN32 static float g_scar_d4_half_n2[256];
SCAR_ALIGN32 static ScarD4LutSoA g_scar_d4_soa;
SCAR_ALIGN32 static float g_scar_signs64[64];
static int g_scar_luts_state = 0; /* 0 = uninit, 1 = building, 2 = ready */

void scar_ensure_global_luts(void) {
    if (__atomic_load_n(&g_scar_luts_state, __ATOMIC_ACQUIRE) == 2) {
        return;
    }
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_scar_luts_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        scar_build_canonical_e8_lut256(g_scar_e8_lut);
        for (uint32_t oi = 0u; oi < 256u; ++oi) {
            g_scar_e8h_orbits_u16[oi] = (uint16_t)scar_core_e8h_orbit_pack_u16(oi);
        }
        /* Canonical 10-bit S8-isotropic Construction-A E8H orbit table (1019 active orbits in n2<=64,
         * exact 0.000% S8 anisotropy, vacuum=0 & forbidden 1020..1023 -> 0xFFFFu; golden CRC32 0x9EE80AEFu). */
        for (uint32_t i = 0u; i < SCAR_E8H10_LUT_LEN; ++i) g_scar_e8h10_orbits_u16[i] = 0xFFFFu;
        uint32_t e8h10_cur[8];
        for (uint32_t sh = 0u; sh < 8u; ++sh) e8h10_cur[sh] = scar_core_e8h_shell_edge_u32(sh);
        for (uint32_t pk = 0u; pk < 65536u; ++pk) {
            uint32_t c3 = 0u, c5 = 0u, c7 = 0u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t d = (pk >> (k * 2u)) & 3u;
                c3 += (d == 1u); c5 += (d == 2u); c7 += (d == 3u);
            }
            uint32_t sh = c3 + 3u * c5 + 6u * c7;
            if (sh <= 6u || (sh == 7u && (c7 == 1u || c5 == 2u))) {
                g_scar_e8h10_orbits_u16[e8h10_cur[sh]++] = (uint16_t)pk;
            }
        }
        for (int pk = 0; pk < 256; ++pk) {
            for (int k = 0; k < 4; ++k) {
                uint8_t c = (uint8_t)((pk >> (k * 2)) & 3u);
                g_scar_tern_lut4[pk][k] = (c == 1u) ? 1.0f : ((c == 2u) ? -1.0f : 0.0f);
            }
        }
        /* Canonical D4 / F4 24-cell 5-shell VQ4 LUT256 (Index 0 = 0x00 Vacuum) */
        memset(g_scar_d4_lut256, 0, sizeof(g_scar_d4_lut256));
        int idx = 1;
        static const float shells[5] = {0.08f, 0.22f, 0.55f, 1.25f, 2.60f};
        for (int sh = 0; sh < 5 && idx < 256; ++sh) {
            float sc = shells[sh];
            for (int i = 0; i < 4 && idx < 256; ++i) {
                for (int j = i + 1; j < 4 && idx < 256; ++j) {
                    for (int s0 = -1; s0 <= 1 && idx < 256; s0 += 2) {
                        for (int s1 = -1; s1 <= 1 && idx < 256; s1 += 2) {
                            g_scar_d4_lut256[idx][i] = (float)s0 * sc;
                            g_scar_d4_lut256[idx][j] = (float)s1 * sc;
                            ++idx;
                        }
                    }
                }
            }
            for (int m = 0; m < 16 && idx < 256; ++m) {
                for (int d = 0; d < 4; ++d) {
                    g_scar_d4_lut256[idx][d] = ((m >> d) & 1) ? (-0.70710678f * sc) : (0.70710678f * sc);
                }
                ++idx;
            }
            for (int d = 0; d < 4 && idx < 256; ++d) {
                g_scar_d4_lut256[idx][d] = 1.41421356f * sc;
                ++idx;
                if (idx < 256) {
                    g_scar_d4_lut256[idx][d] = -1.41421356f * sc;
                    ++idx;
                }
            }
        }
        while (idx < 256) {
            double ph = SCAR_GOLDEN_PHI_INV_F64 * (double)idx;
            for (int d = 0; d < 4; ++d) {
                g_scar_d4_lut256[idx][d] = (float)cos((2.0 * SCAR_PI_F64) * (ph * (double)(d + 1)));
            }
            ++idx;
        }
        for (int c = 0; c < 256; ++c) {
            double n2 = 0.0;
            for (int d = 0; d < 4; ++d) {
                double u = (double)g_scar_d4_lut256[c][d];
                n2 += u * u;
            }
            g_scar_d4_half_n2[c] = (float)(0.5 * n2);
        }
        scar_pack_d4_lut_soa((const float (*)[4])g_scar_d4_lut256, g_scar_d4_half_n2, &g_scar_d4_soa);
        for (int c = 0; c < 64; ++c) {
            g_scar_signs64[c] = scar_rademacher_sign(0ULL, c & 63);
        }
        __atomic_store_n(&g_scar_luts_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_scar_luts_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}

const float (*scar_get_canonical_e8_lut(void))[8] {
    scar_ensure_global_luts();
    return (const float (*)[8])g_scar_e8_lut;
}

const uint16_t* scar_get_canonical_e8h_orbits_u16(void) {
    scar_ensure_global_luts();
    return g_scar_e8h_orbits_u16;
}

const uint16_t* scar_get_canonical_e8h10_orbits_u16(void) {
    scar_ensure_global_luts();
    return g_scar_e8h10_orbits_u16;
}

const float (*scar_get_d4_lut256(void))[4] {
    scar_ensure_global_luts();
    return (const float (*)[4])g_scar_d4_lut256;
}

const float* scar_get_canonical_signs64(void) {
    scar_ensure_global_luts();
    return g_scar_signs64;
}

int scar_cmp_f64_asc(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

void scar_pack_d4_lut_soa(
    const float d4_lut[256][4],
    const float d4_half_n2_opt[256],
    ScarD4LutSoA* out_soa
) {
    if (out_soa == NULL) return;
    memset(out_soa, 0, sizeof(*out_soa));
    out_soa->min_nz_lut_abs = FLT_MAX;
    if (d4_lut == NULL) return;
    float max_abs = 0.0f;
    float min_nz_abs = FLT_MAX;
    /* Code 0 is exact 0x00 Vacuum (0, 0, 0, 0) */
    for (int c = 1; c < 256; ++c) {
        float u0 = scar_sanitize_f32(d4_lut[c][0]);
        float u1 = scar_sanitize_f32(d4_lut[c][1]);
        float u2 = scar_sanitize_f32(d4_lut[c][2]);
        float u3 = scar_sanitize_f32(d4_lut[c][3]);
        out_soa->lx[c] = u0;
        out_soa->ly[c] = u1;
        out_soa->lz[c] = u2;
        out_soa->lw[c] = u3;
        float a0 = fabsf(u0), a1 = fabsf(u1), a2 = fabsf(u2), a3 = fabsf(u3);
        if (a0 > max_abs) max_abs = a0;
        if (a1 > max_abs) max_abs = a1;
        if (a2 > max_abs) max_abs = a2;
        if (a3 > max_abs) max_abs = a3;
        if (a0 > 0.0f && a0 < min_nz_abs) min_nz_abs = a0;
        if (a1 > 0.0f && a1 < min_nz_abs) min_nz_abs = a1;
        if (a2 > 0.0f && a2 < min_nz_abs) min_nz_abs = a2;
        if (a3 > 0.0f && a3 < min_nz_abs) min_nz_abs = a3;
        if (d4_half_n2_opt != NULL) {
            out_soa->half_n2[c] = scar_sanitize_f32(d4_half_n2_opt[c]);
        } else {
            double d0 = (double)u0, d1 = (double)u1, d2 = (double)u2, d3 = (double)u3;
            out_soa->half_n2[c] = scar_clamp_f64_to_f32(0.5 * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3));
        }
    }
    out_soa->max_lut_abs = max_abs;
    out_soa->min_nz_lut_abs = min_nz_abs;
}

uint8_t scar_encode_d4_vec4_soa(const float x[4], const ScarD4LutSoA* soa) {
    if (x == NULL) {
        return 0u;
    }
    if (soa == NULL) {
        scar_ensure_global_luts();
        soa = &g_scar_d4_soa;
    }

    float xs[4];
    float amax = 0.0f;
    for (int d = 0; d < 4; ++d) {
        xs[d] = scar_sanitize_f32(x[d]);
        float av = fabsf(xs[d]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) {
        return 0u;
    }
    /* Maximize <xs, u_c> - 0.5 * ||u_c||^2 (exact algebraic equivalent to minimizing ||xs - u_c||^2):
     * immune to ||xs||^2 FP32 overflow (>=1.84e19f), absorption collapse to Vacuum 0x00,
     * and extreme or tiny/subnormal custom LUT entries (<1e-12f or >256.0f). */
    if (amax > SCAR_QUANT_D4_AMAX_F64_THRESH_F32 ||
        soa->max_lut_abs > SCAR_QUANT_D4_AMAX_F64_THRESH_F32 ||
        amax < SCAR_QUANT_D4_AMIN_F64_THRESH_F32 ||
        soa->min_nz_lut_abs < SCAR_QUANT_D4_AMIN_F64_THRESH_F32) {
        double xd0 = (double)xs[0], xd1 = (double)xs[1], xd2 = (double)xs[2], xd3 = (double)xs[3];
        double best_score = 0.0;
        uint8_t best_c = 0u;
        for (int c = 1; c < 256; ++c) {
            double u0 = (double)soa->lx[c];
            double u1 = (double)soa->ly[c];
            double u2 = (double)soa->lz[c];
            double u3 = (double)soa->lw[c];
            double score = (xd0 * u0 + xd1 * u1 + xd2 * u2 + xd3 * u3)
                         - 0.5 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3);
            if (score > best_score) {
                best_score = score;
                best_c = (uint8_t)c;
            }
        }
        return best_c;
    }
    float best_score = 0.0f;
    uint8_t best_c = 0u;
#if defined(SCAR_USE_NEON)
    /* 8-wide (2x4) SoA NEON search: 32 branchless iterations, ZERO inner horizontal reductions,
     * exact pairwise tree ((p0+p2)+(p1+p3)) - half_n2, exact ascending-index tie-breaking! */
    float32x4_t vx0 = vdupq_n_f32(xs[0]);
    float32x4_t vx1 = vdupq_n_f32(xs[1]);
    float32x4_t vx2 = vdupq_n_f32(xs[2]);
    float32x4_t vx3 = vdupq_n_f32(xs[3]);
    float32x4_t vbest_s0 = vdupq_n_f32(0.0f);
    float32x4_t vbest_s1 = vdupq_n_f32(0.0f);
    uint32x4_t  vbest_c0 = vdupq_n_u32(0u);
    uint32x4_t  vbest_c1 = vdupq_n_u32(0u);
    static const uint32_t kInit0[4] = {0u, 1u, 2u, 3u};
    static const uint32_t kInit1[4] = {4u, 5u, 6u, 7u};
    uint32x4_t vc0 = vld1q_u32(kInit0);
    uint32x4_t vc1 = vld1q_u32(kInit1);
    uint32x4_t vstep = vdupq_n_u32(8u);
    for (int c = 0; c < 256; c += 8) {
        float32x4_t p0a = vmulq_f32(vx0, vld1q_f32(soa->lx + c));
        float32x4_t p1a = vmulq_f32(vx1, vld1q_f32(soa->ly + c));
        float32x4_t p2a = vmulq_f32(vx2, vld1q_f32(soa->lz + c));
        float32x4_t p3a = vmulq_f32(vx3, vld1q_f32(soa->lw + c));
        float32x4_t sa  = vsubq_f32(vaddq_f32(vaddq_f32(p0a, p2a), vaddq_f32(p1a, p3a)),
                                    vld1q_f32(soa->half_n2 + c));
        uint32x4_t gta = vcgtq_f32(sa, vbest_s0);
        vbest_s0 = vbslq_f32(gta, sa, vbest_s0);
        vbest_c0 = vbslq_u32(gta, vc0, vbest_c0);

        float32x4_t p0b = vmulq_f32(vx0, vld1q_f32(soa->lx + c + 4));
        float32x4_t p1b = vmulq_f32(vx1, vld1q_f32(soa->ly + c + 4));
        float32x4_t p2b = vmulq_f32(vx2, vld1q_f32(soa->lz + c + 4));
        float32x4_t p3b = vmulq_f32(vx3, vld1q_f32(soa->lw + c + 4));
        float32x4_t sb  = vsubq_f32(vaddq_f32(vaddq_f32(p0b, p2b), vaddq_f32(p1b, p3b)),
                                    vld1q_f32(soa->half_n2 + c + 4));
        uint32x4_t gtb = vcgtq_f32(sb, vbest_s1);
        vbest_s1 = vbslq_f32(gtb, sb, vbest_s1);
        vbest_c1 = vbslq_u32(gtb, vc1, vbest_c1);

        vc0 = vaddq_u32(vc0, vstep);
        vc1 = vaddq_u32(vc1, vstep);
    }
    float bs8[8];
    uint32_t bc8[8];
    vst1q_f32(bs8,     vbest_s0);
    vst1q_f32(bs8 + 4, vbest_s1);
    vst1q_u32(bc8,     vbest_c0);
    vst1q_u32(bc8 + 4, vbest_c1);
    for (int k = 0; k < 8; ++k) {
        if (bs8[k] > best_score || (bs8[k] == best_score && bc8[k] < (uint32_t)best_c)) {
            best_score = bs8[k];
            best_c = (uint8_t)bc8[k];
        }
    }
#elif defined(SCAR_USE_AVX2)
    /* 8-wide SoA AVX2 search: 32 branchless iterations, ZERO inner horizontal reductions! */
    __m256 vx0 = _mm256_set1_ps(xs[0]);
    __m256 vx1 = _mm256_set1_ps(xs[1]);
    __m256 vx2 = _mm256_set1_ps(xs[2]);
    __m256 vx3 = _mm256_set1_ps(xs[3]);
    __m256 vbest_s = _mm256_setzero_ps();
    __m256i vbest_c = _mm256_setzero_si256();
    __m256i vc = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i vstep = _mm256_set1_epi32(8);
    for (int c = 0; c < 256; c += 8) {
        __m256 p0 = _mm256_mul_ps(vx0, _mm256_loadu_ps(soa->lx + c));
        __m256 p1 = _mm256_mul_ps(vx1, _mm256_loadu_ps(soa->ly + c));
        __m256 p2 = _mm256_mul_ps(vx2, _mm256_loadu_ps(soa->lz + c));
        __m256 p3 = _mm256_mul_ps(vx3, _mm256_loadu_ps(soa->lw + c));
        __m256 s  = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(p0, p2), _mm256_add_ps(p1, p3)),
                                  _mm256_loadu_ps(soa->half_n2 + c));
        __m256 gt = _mm256_cmp_ps(s, vbest_s, _CMP_GT_OQ);
        vbest_s = _mm256_blendv_ps(vbest_s, s, gt);
        vbest_c = _mm256_blendv_epi8(vbest_c, vc, _mm256_castps_si256(gt));
        vc = _mm256_add_epi32(vc, vstep);
    }
    SCAR_ALIGN32 float bs8[8];
    SCAR_ALIGN32 uint32_t bc8[8];
    _mm256_storeu_ps(bs8, vbest_s);
    _mm256_storeu_si256((__m256i*)bc8, vbest_c);
    for (int k = 0; k < 8; ++k) {
        if (bs8[k] > best_score || (bs8[k] == best_score && bc8[k] < (uint32_t)best_c)) {
            best_score = bs8[k];
            best_c = (uint8_t)bc8[k];
        }
    }
#else
    for (int c = 1; c < 256; ++c) {
        float score = ((xs[0] * soa->lx[c] + xs[2] * soa->lz[c])
                     + (xs[1] * soa->ly[c] + xs[3] * soa->lw[c]))
                     - soa->half_n2[c];
        if (score > best_score) {
            best_score = score;
            best_c = (uint8_t)c;
        }
    }
#endif
    return best_c;
}

uint8_t scar_encode_d4_vec4(const float x[4]) {
    if (x == NULL) {
        return 0u;
    }
    scar_ensure_global_luts();
    return scar_encode_d4_vec4_soa(x, &g_scar_d4_soa);
}

/* Fast O(8) Conway-Sloane encoder delegating 100% DRY to scar_core_conway_sloane_encode_vec8() */
uint8_t scar_conway_sloane_encode_vec8_fast(const float x_raw[8]) {
    if (x_raw == NULL) return 0u;
    scar_ensure_global_luts();
    return scar_core_conway_sloane_encode_vec8(x_raw);
}

/* Fast O(8) Gosset E8-MultiShell 0-ULP encoder delegating 100% DRY to scar_core_conway_sloane_encode_vec8_ms() */
uint8_t scar_conway_sloane_encode_vec8_ms_fast(const float x_raw[8], uint8_t* out_shell2) {
    if (x_raw == NULL || out_shell2 == NULL) {
        if (out_shell2 != NULL) *out_shell2 = 0u;
        return 0u;
    }
    scar_ensure_global_luts();
    return scar_core_conway_sloane_encode_vec8_ms(x_raw, out_shell2);
}

/* ============================================================================
 * 2. Hardware SIMD Dot Products & AXPY Primitives (NEON / AVX2 / Portable C11)
 * ============================================================================ */

float scar_simd_dot_f32(const float* a, const float* b, int n) {
    int i = 0;
#if defined(SCAR_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t va0 = vld1q_f32(a + i);
        float32x4_t vb0 = vld1q_f32(b + i);
        float32x4_t va1 = vld1q_f32(a + i + 4);
        float32x4_t vb1 = vld1q_f32(b + i + 4);
        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float32x2_t pair = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    float sum = vget_lane_f32(vpadd_f32(pair, pair), 0);
#elif defined(SCAR_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = SCAR_MM256_FMADD_PS(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = SCAR_MM256_FMADD_PS(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc = SCAR_MM256_FMADD_PS(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf));
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) {
        sum = fmaf(a[i], b[i], sum);
    }
    return sum;
}

void scar_simd_axpy_f32(float alpha, const float* x, float* y, int n) {
    int i = 0;
#if defined(SCAR_USE_NEON)
    float32x4_t valpha = vdupq_n_f32(alpha);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), valpha));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), vld1q_f32(x + i + 4), valpha));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), valpha));
    }
#elif defined(SCAR_USE_AVX2)
    __m256 valpha = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, SCAR_MM256_FMADD_PS(valpha, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
#endif
    for (; i < n; ++i) {
        y[i] = fmaf(alpha, x[i], y[i]);
    }
}

/* ============================================================================
 * 3. Hardware SIMD FWHT-64 Batch Kernel (Normalized by 1/8 = 1/sqrt(64))
 * ============================================================================ */

static inline void scar_fwht64_block_simd(float* v, const float* signs64) {
    /* Bit-exact IEEE-754 guard for +-FLT_MAX / NaN / +-Inf:
     * 0x7C7FFFFFu == FLT_MAX / 64.0f (5.31691198e36f). If every element has |v_i| <= FLT_MAX/64
     * and |signs64_i| <= 1.0f, all 6 butterfly stages stay <= FLT_MAX with 0-ULP zero overhead.
     * Otherwise, apply exact Sterbenz-Dekker 2^{-6} (0.015625f) pre-scaling + * 8.0f (2^{+3}) post-scaling! */
    int any_hi = 0;
    if (signs64 != NULL) {
        for (int i = 0; i < 64; ++i) {
            if (((scar_f32_to_bits(v[i]) & 0x7FFFFFFFu) > 0x7C7FFFFFu) ||
                ((scar_f32_to_bits(signs64[i]) & 0x7FFFFFFFu) > 0x3F800000u)) {
                any_hi = 1;
                break;
            }
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            if ((scar_f32_to_bits(v[i]) & 0x7FFFFFFFu) > 0x7C7FFFFFu) {
                any_hi = 1;
                break;
            }
        }
    }
    if (any_hi) {
        float buf[64];
        const float kMaxPre8 = SCAR_FWHT64_CLAMP_PRE8_F32; /* FLT_MAX * 0.125f */
        for (int i = 0; i < 64; ++i) {
            double vi = (double)scar_sanitize_f32(v[i]);
            double si = (signs64 != NULL) ? (double)scar_sanitize_f32(signs64[i]) : 1.0;
            double prod = (double)scar_clamp_f64_to_f32(vi * si);
            buf[i] = (float)(prod * (double)SCAR_FWHT64_PRESCALE_DOWN); /* exact 2^{-6} */
        }
        scar_fwht64_inplace(buf);
        for (int i = 0; i < 64; ++i) {
            float b = fminf(fmaxf(buf[i], -kMaxPre8), kMaxPre8);
            v[i] = scar_sanitize_f32(b * SCAR_FWHT64_PRESCALE_UP); /* exact 2^{+3}, net 0.125f */
        }
        return;
    }
#if defined(SCAR_USE_NEON)
    float32x4_t r[16];
    if (signs64 != NULL) {
        for (int k = 0; k < 16; ++k) {
            r[k] = vmulq_f32(vld1q_f32(v + (k << 2)), vld1q_f32(signs64 + (k << 2)));
        }
    } else {
        for (int k = 0; k < 16; ++k) {
            r[k] = vld1q_f32(v + (k << 2));
        }
    }
    /* Stage 0 (stride 1) & Stage 1 (stride 2) inside pairs of 4-lane NEON vectors */
    for (int k = 0; k < 16; k += 2) {
        float32x4x2_t uz = vuzpq_f32(r[k], r[k + 1]);
        float32x4_t s1 = vaddq_f32(uz.val[0], uz.val[1]);
        float32x4_t d1 = vsubq_f32(uz.val[0], uz.val[1]);
        float32x4x2_t zp = vzipq_f32(s1, d1);
        float32x4_t x1 = zp.val[0];
        float32x4_t y1 = zp.val[1];

        float32x4_t lo = vcombine_f32(vget_low_f32(x1), vget_low_f32(y1));
        float32x4_t hi = vcombine_f32(vget_high_f32(x1), vget_high_f32(y1));
        float32x4_t s2 = vaddq_f32(lo, hi);
        float32x4_t d2 = vsubq_f32(lo, hi);
        r[k]     = vcombine_f32(vget_low_f32(s2), vget_low_f32(d2));
        r[k + 1] = vcombine_f32(vget_high_f32(s2), vget_high_f32(d2));
    }
    /* Stage 2 (stride 4 = 1 vector) */
    for (int k = 0; k < 16; k += 2) {
        float32x4_t a = r[k], b = r[k + 1];
        r[k]     = vaddq_f32(a, b);
        r[k + 1] = vsubq_f32(a, b);
    }
    /* Stage 3 (stride 8 = 2 vectors) */
    for (int k = 0; k < 16; k += 4) {
        for (int j = 0; j < 2; ++j) {
            float32x4_t a = r[k + j], b = r[k + j + 2];
            r[k + j]     = vaddq_f32(a, b);
            r[k + j + 2] = vsubq_f32(a, b);
        }
    }
    /* Stage 4 (stride 16 = 4 vectors) */
    for (int k = 0; k < 16; k += 8) {
        for (int j = 0; j < 4; ++j) {
            float32x4_t a = r[k + j], b = r[k + j + 4];
            r[k + j]     = vaddq_f32(a, b);
            r[k + j + 4] = vsubq_f32(a, b);
        }
    }
    /* Stage 5 (stride 32 = 8 vectors) + exact 0.125f = 1/sqrt(64) normalization */
    float32x4_t vscale = vdupq_n_f32(SCAR_FWHT64_NORM_SCALE);
    for (int j = 0; j < 8; ++j) {
        float32x4_t a = r[j], b = r[j + 8];
        vst1q_f32(v + (j << 2), vmulq_f32(vaddq_f32(a, b), vscale));
        vst1q_f32(v + ((j + 8) << 2), vmulq_f32(vsubq_f32(a, b), vscale));
    }
#elif defined(SCAR_USE_AVX2)
    __m256 r[8];
    if (signs64 != NULL) {
        for (int k = 0; k < 8; ++k) {
            r[k] = _mm256_mul_ps(_mm256_loadu_ps(v + (k << 3)), _mm256_loadu_ps(signs64 + (k << 3)));
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            r[k] = _mm256_loadu_ps(v + (k << 3));
        }
    }
    /* Stages 0, 1, 2 (strides 1, 2, 4 inside each 8-lane __m256) */
    for (int k = 0; k < 8; ++k) {
        __m256 x = r[k];
        __m256 ev = _mm256_shuffle_ps(x, x, _MM_SHUFFLE(2, 0, 2, 0));
        __m256 od = _mm256_shuffle_ps(x, x, _MM_SHUFFLE(3, 1, 3, 1));
        x = _mm256_unpacklo_ps(_mm256_add_ps(ev, od), _mm256_sub_ps(ev, od));

        __m256 l2 = _mm256_shuffle_ps(x, x, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 h2 = _mm256_shuffle_ps(x, x, _MM_SHUFFLE(3, 2, 3, 2));
        x = _mm256_shuffle_ps(_mm256_add_ps(l2, h2), _mm256_sub_ps(l2, h2), _MM_SHUFFLE(1, 0, 1, 0));

        __m256 l4 = _mm256_permute2f128_ps(x, x, 0x00);
        __m256 h4 = _mm256_permute2f128_ps(x, x, 0x11);
        r[k] = _mm256_permute2f128_ps(_mm256_add_ps(l4, h4), _mm256_sub_ps(l4, h4), 0x20);
    }
    /* Stage 3 (stride 8 = 1 __m256) */
    for (int k = 0; k < 8; k += 2) {
        __m256 a = r[k], b = r[k + 1];
        r[k]     = _mm256_add_ps(a, b);
        r[k + 1] = _mm256_sub_ps(a, b);
    }
    /* Stage 4 (stride 16 = 2 __m256) */
    for (int k = 0; k < 8; k += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = r[k + j], b = r[k + j + 2];
            r[k + j]     = _mm256_add_ps(a, b);
            r[k + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    /* Stage 5 (stride 32 = 4 __m256) + exact 0.125f = 1/sqrt(64) normalization */
    __m256 vscale = _mm256_set1_ps(SCAR_FWHT64_NORM_SCALE);
    for (int j = 0; j < 4; ++j) {
        __m256 a = r[j], b = r[j + 4];
        _mm256_storeu_ps(v + (j << 3), _mm256_mul_ps(_mm256_add_ps(a, b), vscale));
        _mm256_storeu_ps(v + ((j + 4) << 3), _mm256_mul_ps(_mm256_sub_ps(a, b), vscale));
    }
#else
    if (signs64 != NULL) {
        for (int i = 0; i < 64; ++i) {
            v[i] *= signs64[i];
        }
    }
    scar_fwht64_inplace(v);
    for (int i = 0; i < 64; ++i) {
        v[i] *= SCAR_FWHT64_NORM_SCALE;
    }
#endif
}

void scar_simd_fwht64_batch_f32(float* data, size_t num_blocks64, const float* signs64) {
    if (data == NULL || num_blocks64 == 0) {
        return;
    }
    for (size_t b = 0; b < num_blocks64; ++b) {
        scar_fwht64_block_simd(data + (b << 6), signs64);
    }
}

/* ============================================================================
 * 4. Fused Gosset E8 (1.000 bpw) + 2-Bit Ternary Scar SIMD GEMM
 * ============================================================================ */

void scar_simd_e8_ms_ternary_gemm_f32(
    const float* x,                 /* [N, I] */
    const uint8_t* codes_u8,        /* [O, I/8] (codes <= 240u) */
    const uint16_t* shells_u16,     /* [O, I/64] 8x2-bit shells per Block-64, or NULL (uniform 1.0f) */
    const uint8_t* a_tern_2bit,     /* [r_s, I/4] or NULL */
    const uint8_t* b_tern_2bit,     /* [O, r_s/4] or NULL */
    const float* signs_in,          /* [I] +-1 Rademacher */
    float tau_base,
    float gamma_scar,
    float* y_out,                   /* [N, O] */
    int N, int O, int I, int r_s
) {
    if (x == NULL || codes_u8 == NULL || y_out == NULL || N <= 0 || O <= 0 || I <= 0 || (I & 63) != 0) {
        return;
    }
    scar_ensure_global_luts();

    const float tau_clean = scar_sanitize_f32(tau_base);
    const float gam_clean = scar_sanitize_f32(gamma_scar);
    const int has_scar = (r_s > 0 && a_tern_2bit != NULL && b_tern_2bit != NULL && fabsf(gam_clean) > 0.0f);

    if (tau_clean == 0.0f && !has_scar) {
        memset(y_out, 0, (size_t)N * (size_t)O * sizeof(float));
        return;
    }

    float x_rot_stack[4096];
    float z_tern_stack[512];

    float* x_rot = (I <= 4096) ? x_rot_stack : (float*)malloc((size_t)I * sizeof(float));
    size_t r_alloc = has_scar ? ((size_t)scar_ternary_row_bytes((uint32_t)r_s) << 2) : 4u;
    if (r_alloc > SIZE_MAX / sizeof(float)) {
        if (x_rot && x_rot != x_rot_stack) free(x_rot);
        return;
    }
    float* z_tern = (r_alloc <= 512u) ? z_tern_stack : (float*)malloc(r_alloc * sizeof(float));
    const float* default_signs64 = scar_get_canonical_signs64();

    if (x_rot == NULL || z_tern == NULL) {
        if (x_rot && x_rot != x_rot_stack) free(x_rot);
        if (z_tern && z_tern != z_tern_stack) free(z_tern);
        return;
    }

    const int n_groups8 = I >> 3;
    const int n_a_bytes = I >> 2;
    const size_t n_b_bytes = has_scar ? (size_t)scar_ternary_row_bytes((uint32_t)r_s) : 0u;
    const uint8_t b_tail_mask = has_scar ? scar_ternary_tail_mask((uint32_t)r_s) : 0xFFu;
    const float scale_e8 = tau_clean / sqrtf((float)I);
    const float scale_tern = has_scar
        ? (gam_clean / sqrtf((float)((size_t)I * (size_t)r_s)))
        : 0.0f;
    if (has_scar) {
        for (size_t r = (size_t)r_s; r < r_alloc; ++r) {
            z_tern[r] = 0.0f;
        }
    }

    for (int n = 0; n < N; ++n) {
        const float* x_row = x + (size_t)n * (size_t)I;
        float* y_row = y_out + (size_t)n * (size_t)O;
        float row_amax = 0.0f;
        for (int c = 0; c < I; ++c) {
            float xv = scar_sanitize_f32(x_row[c]);
            x_rot[c] = xv;
            float ax = fabsf(xv);
            if (ax > row_amax) row_amax = ax;
        }
        if (row_amax == 0.0f) {
            memset(y_row, 0, (size_t)O * sizeof(float));
            continue;
        }

        float row_s1 = 1.0f, row_s2 = 1.0f, row_inv_s1 = 1.0f, row_inv_s2 = 1.0f;
        int need_row_2e = (row_amax < 1e-30f || row_amax > 1e30f) ? 1 : 0;
        if (need_row_2e) {
            int e_dum = 0, z_dum = 0;
            scar_pow2_scales_from_amax_2e(row_amax, &row_s1, &row_s2, &row_inv_s1, &row_inv_s2, &e_dum, &z_dum);
            for (int c = 0; c < I; ++c) {
                x_rot[c] = (x_rot[c] * row_s1) * row_s2;
            }
        }

        for (int b = 0; b < I; b += 64) {
            scar_fwht64_block_simd(x_rot + b, (signs_in != NULL) ? (signs_in + b) : default_signs64);
        }

        if (has_scar) {
            for (int r = 0; r < r_s; ++r) {
                const uint8_t* a_row = a_tern_2bit + (size_t)r * (size_t)n_a_bytes;
#if defined(SCAR_USE_NEON)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 2 <= n_a_bytes; k += 2) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(x_rot + ((k    ) << 2)), vld1q_f32(g_scar_tern_lut4[a_row[k]]));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(x_rot + ((k + 1) << 2)), vld1q_f32(g_scar_tern_lut4[a_row[k + 1]]));
                }
                float32x4_t acc = vaddq_f32(acc0, acc1);
                for (; k < n_a_bytes; ++k) {
                    acc = vfmaq_f32(acc, vld1q_f32(x_rot + (k << 2)), vld1q_f32(g_scar_tern_lut4[a_row[k]]));
                }
                float32x2_t p2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
                z_tern[r] = scar_sanitize_f32(vget_lane_f32(vpadd_f32(p2, p2), 0));
#elif defined(SCAR_USE_AVX2)
                __m256 acc = _mm256_setzero_ps();
                int k = 0;
                for (; k + 2 <= n_a_bytes; k += 2) {
                    __m128 t_lo = _mm_loadu_ps(g_scar_tern_lut4[a_row[k]]);
                    __m128 t_hi = _mm_loadu_ps(g_scar_tern_lut4[a_row[k + 1]]);
                    __m256 tv = _mm256_insertf128_ps(_mm256_castps128_ps256(t_lo), t_hi, 1);
                    acc = SCAR_MM256_FMADD_PS(_mm256_loadu_ps(x_rot + (k << 2)), tv, acc);
                }
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                for (; k < n_a_bytes; ++k) {
                    s4 = SCAR_MM_FMADD_PS(_mm_loadu_ps(x_rot + (k << 2)), _mm_loadu_ps(g_scar_tern_lut4[a_row[k]]), s4);
                }
                __m128 sh = _mm_movehdup_ps(s4);
                __m128 s2 = _mm_add_ps(s4, sh);
                sh = _mm_movehl_ps(sh, s2);
                z_tern[r] = scar_sanitize_f32(_mm_cvtss_f32(_mm_add_ss(s2, sh)));
#else
                float acc = 0.0f;
                for (int k = 0; k < n_a_bytes; ++k) {
                    const float* tv = g_scar_tern_lut4[a_row[k]];
                    const float* xv = x_rot + (k << 2);
                    acc = fmaf(xv[0], tv[0], acc);
                    acc = fmaf(xv[1], tv[1], acc);
                    acc = fmaf(xv[2], tv[2], acc);
                    acc = fmaf(xv[3], tv[3], acc);
                }
                z_tern[r] = scar_sanitize_f32(acc);
#endif
            }
        }

        for (int o = 0; o < O; ++o) {
            float val = 0.0f;
            if (tau_clean != 0.0f) {
                const uint8_t* c_row = codes_u8 + (size_t)o * (size_t)n_groups8;
                const uint16_t* sh_row = (shells_u16 != NULL) ? (shells_u16 + (size_t)o * (size_t)(I >> 6)) : NULL;
#if defined(SCAR_USE_NEON)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                for (int g = 0; g < n_groups8; ++g) {
                    uint8_t c = c_row[g];
                    if (c != 0u) {
                        const float* u = g_scar_e8_lut[c];
                        const float* xr = x_rot + (g << 3);
                        if (sh_row != NULL) {
                            float mu = scar_core_e8_ms_shell_mul_f32(
                                scar_core_e8_ms_unpack_octad((uint32_t)sh_row[g >> 3], (uint32_t)(g & 7)));
                            float32x4_t mv = vdupq_n_f32(mu);
                            acc0 = vfmaq_f32(acc0, vld1q_f32(xr), vmulq_f32(vld1q_f32(u), mv));
                            acc1 = vfmaq_f32(acc1, vld1q_f32(xr + 4), vmulq_f32(vld1q_f32(u + 4), mv));
                        } else {
                            acc0 = vfmaq_f32(acc0, vld1q_f32(xr), vld1q_f32(u));
                            acc1 = vfmaq_f32(acc1, vld1q_f32(xr + 4), vld1q_f32(u + 4));
                        }
                    }
                }
                float32x4_t s4 = vaddq_f32(acc0, acc1);
                float32x2_t s2 = vadd_f32(vget_low_f32(s4), vget_high_f32(s4));
                float dot_e8 = vget_lane_f32(vpadd_f32(s2, s2), 0);
#elif defined(SCAR_USE_AVX2)
                __m256 acc = _mm256_setzero_ps();
                for (int g = 0; g < n_groups8; ++g) {
                    uint8_t c = c_row[g];
                    if (c != 0u) {
                        __m256 uv = _mm256_loadu_ps(g_scar_e8_lut[c]);
                        if (sh_row != NULL) {
                            float mu = scar_core_e8_ms_shell_mul_f32(
                                scar_core_e8_ms_unpack_octad((uint32_t)sh_row[g >> 3], (uint32_t)(g & 7)));
                            uv = _mm256_mul_ps(uv, _mm256_set1_ps(mu));
                        }
                        acc = SCAR_MM256_FMADD_PS(_mm256_loadu_ps(x_rot + (g << 3)), uv, acc);
                    }
                }
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                __m128 sh = _mm_movehdup_ps(s4);
                __m128 s2 = _mm_add_ps(s4, sh);
                sh = _mm_movehl_ps(sh, s2);
                float dot_e8 = _mm_cvtss_f32(_mm_add_ss(s2, sh));
#else
                float dot_e8 = 0.0f;
                for (int g = 0; g < n_groups8; ++g) {
                    uint8_t c = c_row[g];
                    if (c != 0u) {
                        const float* u = g_scar_e8_lut[c];
                        const float* xr = x_rot + (g << 3);
                        float mu = (sh_row != NULL)
                            ? scar_core_e8_ms_shell_mul_f32(
                                  scar_core_e8_ms_unpack_octad((uint32_t)sh_row[g >> 3], (uint32_t)(g & 7)))
                            : 1.0f;
                        for (int d = 0; d < 8; ++d) {
                            dot_e8 = fmaf(xr[d], u[d] * mu, dot_e8);
                        }
                    }
                }
#endif
                val = scar_sanitize_f32(scar_sanitize_f32(dot_e8) * scale_e8);
            }
            if (has_scar) {
                const uint8_t* b_row = b_tern_2bit + (size_t)o * (size_t)n_b_bytes;
#if defined(SCAR_USE_NEON)
                float32x4_t bacc = vdupq_n_f32(0.0f);
                for (size_t kb = 0u; kb < n_b_bytes; ++kb) {
                    uint8_t bpk = (kb + 1u == n_b_bytes) ? (uint8_t)(b_row[kb] & b_tail_mask) : b_row[kb];
                    bacc = vfmaq_f32(bacc, vld1q_f32(z_tern + (kb << 2)), vld1q_f32(g_scar_tern_lut4[bpk]));
                }
                float32x2_t bp2 = vadd_f32(vget_low_f32(bacc), vget_high_f32(bacc));
                float dot_b = vget_lane_f32(vpadd_f32(bp2, bp2), 0);
#elif defined(SCAR_USE_AVX2)
                __m128 bacc = _mm_setzero_ps();
                for (size_t kb = 0u; kb < n_b_bytes; ++kb) {
                    uint8_t bpk = (kb + 1u == n_b_bytes) ? (uint8_t)(b_row[kb] & b_tail_mask) : b_row[kb];
                    bacc = SCAR_MM_FMADD_PS(_mm_loadu_ps(z_tern + (kb << 2)), _mm_loadu_ps(g_scar_tern_lut4[bpk]), bacc);
                }
                __m128 bsh = _mm_movehdup_ps(bacc);
                __m128 bs2 = _mm_add_ps(bacc, bsh);
                bsh = _mm_movehl_ps(bsh, bs2);
                float dot_b = _mm_cvtss_f32(_mm_add_ss(bs2, bsh));
#else
                float dot_b = 0.0f;
                for (size_t kb = 0u; kb < n_b_bytes; ++kb) {
                    uint8_t bpk = (kb + 1u == n_b_bytes) ? (uint8_t)(b_row[kb] & b_tail_mask) : b_row[kb];
                    const float* tv = g_scar_tern_lut4[bpk];
                    const float* zv = z_tern + (kb << 2);
                    dot_b = fmaf(zv[0], tv[0], dot_b);
                    dot_b = fmaf(zv[1], tv[1], dot_b);
                    dot_b = fmaf(zv[2], tv[2], dot_b);
                    dot_b = fmaf(zv[3], tv[3], dot_b);
                }
#endif
                val = scar_sanitize_f32(fmaf(scar_sanitize_f32(dot_b), scale_tern, val));
            }
            if (need_row_2e) {
                val = scar_sanitize_f32((val * row_inv_s1) * row_inv_s2);
            }
            y_row[o] = val;
        }
    }

    if (x_rot != x_rot_stack) free(x_rot);
    if (z_tern != z_tern_stack) free(z_tern);
}

void scar_simd_e8_ternary_gemm_f32(
    const float* x,
    const uint8_t* codes_u8,
    const uint8_t* a_tern_2bit,
    const uint8_t* b_tern_2bit,
    const float* signs_in,
    float tau_base,
    float gamma_scar,
    float* y_out,
    int N, int O, int I, int r_s
) {
    scar_simd_e8_ms_ternary_gemm_f32(
        x, codes_u8, NULL, a_tern_2bit, b_tern_2bit, signs_in,
        tau_base, gamma_scar, y_out, N, O, I, r_s
    );
}

/* ============================================================================
 * 5. O(1) Random 64-Float Gosset E8 Block Gather + Zero-Bleed Mask
 * ============================================================================ */

static void scar_blocks_gather_bounded_common_f32(
    const uint8_t* codes_u8,
    const uint16_t* shells16_opt,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    int is_d4,
    float* out_blocks64
) {
    if (out_blocks64 == NULL || num_indices == 0u) {
        return;
    }
    if (codes_u8 == NULL || block_indices == NULL) {
        memset(out_blocks64, 0, num_indices * 64u * sizeof(float));
        return;
    }
    scar_ensure_global_luts();

    for (size_t q = 0u; q < num_indices; ++q) {
        float* dst = out_blocks64 + (q << 6);
        int64_t blk = block_indices[q];
        if (blk < 0 || (uint64_t)blk >= (uint64_t)num_blocks) {
            memset(dst, 0, 64u * sizeof(float));
            continue;
        }
        float sc = (block_scales != NULL) ? scar_sanitize_f32(block_scales[blk]) : 1.0f;
        uint64_t zm = (zero_masks != NULL) ? zero_masks[blk] : 0ULL;
        if (sc == 0.0f || zm == ~0ULL) {
            memset(dst, 0, 64u * sizeof(float));
            continue;
        }

        int post_scale = (fabsf(sc) > SCAR_BSCALE_SPLIT_THRESH_F32) ? 1 : 0;
        float sc_pre = post_scale ? 1.0f : sc;
        int any_nz = 0;
        if (!is_d4) {
            const uint8_t* c8 = codes_u8 + ((size_t)blk << 3);
            const uint32_t sh16 = (shells16_opt != NULL) ? (uint32_t)shells16_opt[blk] : 0u;
            for (int g = 0; g < 8; ++g) {
                uint8_t c = c8[g];
                /* Fail-closed: E8-MultiShell codebooks are strictly [0..240]; forged H_8 codes map to vacuum */
                if (c != 0u && !(shells16_opt != NULL && c > 240u)) {
                    any_nz = 1;
                    const float* u = g_scar_e8_lut[c];
                    float* d8 = dst + (g << 3);
                    if (shells16_opt != NULL) {
                        const float mu = scar_core_e8_ms_shell_mul_f32(scar_core_e8_ms_unpack_octad(sh16, (uint32_t)g));
                        /* Evaluate (u[d] * mu) * sc_pre (matching scar_quantize_block64_e8_ms_f32 bit-for-bit
                         * without subnormal erasure on sc_pre * 0.50f at 2^-149 or near FLT_MIN!) */
#if defined(SCAR_USE_NEON)
                        float32x4_t vmu = vdupq_n_f32(mu);
                        float32x4_t u0  = vmulq_f32(vld1q_f32(u), vmu);
                        float32x4_t u1  = vmulq_f32(vld1q_f32(u + 4), vmu);
                        if (!post_scale) {
                            float32x4_t vsc = vdupq_n_f32(sc_pre);
                            u0 = vmulq_f32(u0, vsc);
                            u1 = vmulq_f32(u1, vsc);
                        }
                        vst1q_f32(d8, u0);
                        vst1q_f32(d8 + 4, u1);
#elif defined(SCAR_USE_AVX2)
                        __m256 vu = _mm256_mul_ps(_mm256_loadu_ps(u), _mm256_set1_ps(mu));
                        if (!post_scale) {
                            vu = _mm256_mul_ps(vu, _mm256_set1_ps(sc_pre));
                        }
                        _mm256_storeu_ps(d8, vu);
#else
                        if (!post_scale) {
                            for (int d = 0; d < 8; ++d) d8[d] = (u[d] * mu) * sc_pre;
                        } else {
                            for (int d = 0; d < 8; ++d) d8[d] = u[d] * mu;
                        }
#endif
                    } else {
#if defined(SCAR_USE_NEON)
                        float32x4_t vsc = vdupq_n_f32(sc_pre);
                        vst1q_f32(d8, vmulq_f32(vld1q_f32(u), vsc));
                        vst1q_f32(d8 + 4, vmulq_f32(vld1q_f32(u + 4), vsc));
#elif defined(SCAR_USE_AVX2)
                        _mm256_storeu_ps(d8, _mm256_mul_ps(_mm256_loadu_ps(u), _mm256_set1_ps(sc_pre)));
#else
                        for (int d = 0; d < 8; ++d) d8[d] = u[d] * sc_pre;
#endif
                    }
                } else {
                    memset(dst + (g << 3), 0, 8u * sizeof(float));
                }
            }
        } else {
            const uint8_t* c16 = codes_u8 + ((size_t)blk << 4);
            for (int g = 0; g < 16; ++g) {
                uint8_t c = c16[g];
                if (c != 0u) {
                    any_nz = 1;
                    const float* u = g_scar_d4_lut256[c];
                    float* d4 = dst + (g << 2);
#if defined(SCAR_USE_NEON)
                    vst1q_f32(d4, vmulq_f32(vld1q_f32(u), vdupq_n_f32(sc_pre)));
#elif defined(SCAR_USE_AVX2)
                    _mm_storeu_ps(d4, _mm_mul_ps(_mm_loadu_ps(u), _mm_set1_ps(sc_pre)));
#else
                    for (int d = 0; d < 4; ++d) d4[d] = u[d] * sc_pre;
#endif
                } else {
                    memset(dst + (g << 2), 0, 4u * sizeof(float));
                }
            }
        }

        if (any_nz) {
            scar_fwht64_block_simd(dst, NULL);
            if (post_scale) {
                for (int i = 0; i < 64; ++i) {
                    dst[i] = scar_core_apply_bscale_split_f32(dst[i], sc);
                }
            }
        }
        if (zm != 0ULL) {
            for (int i = 0; i < 64; ++i) {
                if ((zm >> i) & 1ULL) {
                    dst[i] = 0.0f;
                }
            }
        }
    }
}

void scar_e8_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
) {
    scar_blocks_gather_bounded_common_f32(
        codes_u8, NULL, block_scales, zero_masks, num_blocks, block_indices, num_indices, 0, out_blocks64
    );
}

void scar_e8_ms_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const uint16_t* shells16_u16,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
) {
    if (shells16_u16 == NULL) {
        if (out_blocks64 != NULL && num_indices > 0u) {
            memset(out_blocks64, 0, num_indices * 64u * sizeof(float));
        }
        return;
    }
    scar_blocks_gather_bounded_common_f32(
        codes_u8, shells16_u16, block_scales, zero_masks, num_blocks, block_indices, num_indices, 0, out_blocks64
    );
}

void scar_d4_blocks_gather_bounded_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    size_t num_blocks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
) {
    scar_blocks_gather_bounded_common_f32(
        codes_u8, NULL, block_scales, zero_masks, num_blocks, block_indices, num_indices, 1, out_blocks64
    );
}

/* Single-pass E8 / E8-MultiShell / D4 candidate quantizer returning exact FP64 L2 error on z_rot */
static inline double scar_quant_eval_cand_64(
    const float z_rot[64],
    int use_e8,
    const ScarD4LutSoA* d4_soa,
    float sc_try,
    uint8_t* out_codes,
    uint16_t* out_shells16_opt,
    float out_u_hat[64],
    double* out_sc_eq_d
) {
    float inv_sc = scar_core_quant_safe_inv_scale_f32(sc_try);
    double dot_zu = 0.0, dot_uu = 0.0;
    if (use_e8) {
        uint8_t sh8[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (int g = 0; g < 8; ++g) {
            float v8[8];
            for (int d = 0; d < 8; ++d) {
                v8[d] = z_rot[(g << 3) + d] * inv_sc;
            }
            uint8_t code;
            float mu = 1.0f;
            if (out_shells16_opt != NULL) {
                uint8_t s2 = 0u;
                code = scar_conway_sloane_encode_vec8_ms_fast(v8, &s2);
                sh8[g] = s2;
                mu = scar_core_e8_ms_shell_mul_f32((uint32_t)s2);
            } else {
                code = scar_conway_sloane_encode_vec8_fast(v8);
            }
            out_codes[g] = code;
            const float* lu = g_scar_e8_lut[code];
            for (int d = 0; d < 8; ++d) {
                float u_eff = lu[d] * mu;
                out_u_hat[(g << 3) + d] = u_eff;
                dot_zu += (double)z_rot[(g << 3) + d] * (double)u_eff;
                dot_uu += (double)u_eff * (double)u_eff;
            }
        }
        if (out_shells16_opt != NULL) {
            *out_shells16_opt = (uint16_t)scar_core_e8_ms_pack_blk64(sh8);
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            float v4[4];
            for (int d = 0; d < 4; ++d) {
                v4[d] = z_rot[(g << 2) + d] * inv_sc;
            }
            uint8_t code = scar_encode_d4_vec4_soa(v4, d4_soa);
            out_codes[g] = code;
            const float lu[4] = {
                d4_soa->lx[code], d4_soa->ly[code], d4_soa->lz[code], d4_soa->lw[code]
            };
            for (int d = 0; d < 4; ++d) {
                out_u_hat[(g << 2) + d] = lu[d];
                dot_zu += (double)z_rot[(g << 2) + d] * (double)lu[d];
                dot_uu += (double)lu[d] * (double)lu[d];
            }
        }
    }
    double sc_d = (dot_uu > 0.0 && dot_zu > 0.0) ? (dot_zu / dot_uu) : 0.0;
    *out_sc_eq_d = sc_d;
    double err = 0.0;
    for (int i = 0; i < 64; ++i) {
        double di = (double)z_rot[i] - sc_d * (double)out_u_hat[i];
        err += di * di;
    }
    return err;
}

static void scar_quantize_block64_custom_soa_impl(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    int biorthogonal,
    int post_scale_rec,
    int apply_fwht64,
    const ScarD4LutSoA* d4_soa_opt,
    const float* signs64_opt,
    uint8_t* out_codes,
    uint16_t* out_shells16_opt,
    float* out_scale,
    float out_rec[64]
) {
    if (x_in == NULL || out_codes == NULL || out_scale == NULL) {
        return;
    }
    scar_ensure_global_luts();

    float z_rot[64];
    float max_in = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float xi = scar_sanitize_f32(x_in[i]);
        z_rot[i] = xi;
        float ax = fabsf(xi);
        if (ax > max_in) max_in = ax;
    }
    if (max_in == 0.0f) {
        *out_scale = 0.0f;
        memset(out_codes, 0, use_e8 ? 8u : 16u);
        if (out_shells16_opt != NULL) *out_shells16_opt = 0u;
        if (out_rec != NULL) {
            memset(out_rec, 0, 64u * sizeof(float));
        }
        return;
    }
    /* Exact Sterbenz-Dekker 2^E pre-scaling for subnormal/tiny (<1e-28f) or extreme (>1e28f) blocks:
     * FWHT64 is strictly linear so pre-scaling prevents subnormal erasure & FLT_MAX overflow
     * while staying 0-ULP untouched for normal blocks in [1e-28f, 1e28f]. */
    int be_exp = 0;
    if (max_in < SCAR_QUANT_PRESCALE_LO_F32 || max_in > SCAR_QUANT_PRESCALE_HI_F32) {
        float bs1 = 1.0f, bs2 = 1.0f, binv1 = 1.0f, binv2 = 1.0f;
        int bis_z = 0;
        scar_pow2_scales_from_amax_2e(max_in, &bs1, &bs2, &binv1, &binv2, &be_exp, &bis_z);
        (void)binv1;
        (void)binv2;
        if (bis_z) {
            *out_scale = 0.0f;
            memset(out_codes, 0, use_e8 ? 8u : 16u);
            if (out_shells16_opt != NULL) *out_shells16_opt = 0u;
            if (out_rec != NULL) {
                memset(out_rec, 0, 64u * sizeof(float));
            }
            return;
        }
        for (int i = 0; i < 64; ++i) {
            z_rot[i] = (z_rot[i] * bs1) * bs2;
        }
    }
    if (apply_fwht64) {
        scar_fwht64_block_simd(z_rot, signs64_opt);
    }

    const ScarD4LutSoA* d4_soa = (!use_e8) ? ((d4_soa_opt != NULL) ? d4_soa_opt : &g_scar_d4_soa) : NULL;

    float u_hat[64];
    double sc_eq_d = 0.0;
    const size_t code_bytes = use_e8 ? 8u : 16u;
    uint16_t best_shells16 = 0u;

    double sum_sq = 0.0;
    float max_z = 0.0f;
    for (int i = 0; i < 64; ++i) {
        double zi = (double)z_rot[i];
        sum_sq += zi * zi;
        float az = fabsf(z_rot[i]);
        if (az > max_z) max_z = az;
    }
    float rms = (float)sqrt(sum_sq / 64.0);

    if (biorthogonal != 0) {
        /* Variational multi-scale candidate tournament (strictly <= legacy L2 error):
         * Gosset E8 has RMS == 1.000 (Law 5, no 0.5 inner shell), so evaluating {peak, rms, 0.75*rms}
         * prevents medium-octad vacuum starvation on harmonic blocks while preserving sparse peaks. */
        float cands[3];
        scar_core_quant_build_cands3(use_e8, rms, max_z, cands);
        double best_err = scar_quant_eval_cand_64(z_rot, use_e8, d4_soa,
                                                  cands[0], out_codes,
                                                  (out_shells16_opt != NULL) ? &best_shells16 : NULL,
                                                  u_hat, &sc_eq_d);
        for (int ci = 1; ci < 3; ++ci) {
            if (!(cands[ci] > SCAR_QUANT_SCALE_MIN_F32) || !scar_isfinite_f32(cands[ci])) continue;
            uint8_t codes_t[16];
            uint16_t shells_t = 0u;
            float u_hat_t[64];
            double sc_t = 0.0;
            double err_t = scar_quant_eval_cand_64(z_rot, use_e8, d4_soa,
                                                   cands[ci], codes_t,
                                                   (out_shells16_opt != NULL) ? &shells_t : NULL,
                                                   u_hat_t, &sc_t);
            if (err_t < best_err) {
                best_err = err_t;
                memcpy(out_codes, codes_t, code_bytes);
                best_shells16 = shells_t;
                memcpy(u_hat, u_hat_t, sizeof(u_hat));
                sc_eq_d = sc_t;
            }
        }
        /* Pass-2 coupled dual-LS refinement from best candidate */
        if (sc_eq_d > (double)SCAR_QUANT_SCALE_MIN_F32 && scar_isfinite_f64(sc_eq_d)) {
            float sc2 = scar_clamp_f64_to_f32(sc_eq_d);
            if (sc2 > SCAR_QUANT_SCALE_MIN_F32 && scar_isfinite_f32(sc2)) {
                uint8_t codes2[16];
                uint16_t shells2 = 0u;
                float u_hat2[64];
                double sc_eq_d2 = 0.0;
                double err2 = scar_quant_eval_cand_64(z_rot, use_e8, d4_soa,
                                                      sc2, codes2,
                                                      (out_shells16_opt != NULL) ? &shells2 : NULL,
                                                      u_hat2, &sc_eq_d2);
                if (err2 < best_err) {
                    memcpy(out_codes, codes2, code_bytes);
                    best_shells16 = shells2;
                    memcpy(u_hat, u_hat2, sizeof(u_hat));
                    sc_eq_d = sc_eq_d2;
                }
            }
        }
    } else {
        int use_rms_init = (init_by_rms && (use_e8 || d4_soa != &g_scar_d4_soa)) ? 1 : 0;
        float sc_init = scar_core_quant_init_scale_f32(use_e8, use_rms_init, rms, max_z);
        (void)scar_quant_eval_cand_64(z_rot, use_e8, d4_soa,
                                      sc_init, out_codes,
                                      (out_shells16_opt != NULL) ? &best_shells16 : NULL,
                                      u_hat, &sc_eq_d);
    }

    float sc_opt = (sc_eq_d > 0.0) ? scar_clamp_f64_to_f32(scar_scale_pow2_f64(sc_eq_d, be_exp)) : 0.0f;
    *out_scale = sc_opt;
    /* Reconstruct strictly from stored sc_opt matching scar_{e8,e8_ms,d4}_blocks_gather_bounded_f32 bit-for-bit
     * so lossless (max_rel_err == 0) spike emission never diverges from decode on subnormals or FLT_MAX! */
    if (sc_opt == 0.0f) {
        memset(out_codes, 0, use_e8 ? 8u : 16u);
        if (out_shells16_opt != NULL) *out_shells16_opt = 0u;
        if (out_rec != NULL) {
            memset(out_rec, 0, 64u * sizeof(float));
        }
    } else {
        if (out_shells16_opt != NULL) *out_shells16_opt = best_shells16;
        if (out_rec != NULL) {
            if (!apply_fwht64) {
                for (int i = 0; i < 64; ++i) {
                    out_rec[i] = scar_core_apply_bscale_split_f32(u_hat[i], sc_opt);
                }
            } else if (post_scale_rec != 0 || fabsf(sc_opt) > SCAR_BSCALE_SPLIT_THRESH_F32) {
                float u_amax = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float au = fabsf(u_hat[i]);
                    if (au > u_amax) u_amax = au;
                }
                int e_u_rec = 0;
                if (u_amax > 0.0f && (u_amax < SCAR_QUANT_PRESCALE_LO_F32 || u_amax > SCAR_QUANT_PRESCALE_HI_F32)) {
                    float us1 = 1.0f, us2 = 1.0f, uis1 = 1.0f, uis2 = 1.0f;
                    int u_iz = 0;
                    scar_pow2_scales_from_amax_2e(u_amax, &us1, &us2, &uis1, &uis2, &e_u_rec, &u_iz);
                    (void)uis1; (void)uis2;
                    for (int i = 0; i < 64; ++i) {
                        out_rec[i] = (u_iz == 0) ? ((u_hat[i] * us1) * us2) : 0.0f;
                    }
                } else {
                    memcpy(out_rec, u_hat, 64u * sizeof(float));
                }
                scar_fwht64_block_simd(out_rec, NULL);
                for (int i = 0; i < 64; ++i) {
                    float s_lat = (signs64_opt != NULL)
                        ? scar_sanitize_f32(out_rec[i] * scar_sanitize_f32(signs64_opt[i]))
                        : out_rec[i];
                    out_rec[i] = (e_u_rec != 0)
                        ? scar_clamp_f64_to_f32(scar_scale_pow2_f64((double)s_lat * (double)sc_opt, e_u_rec))
                        : scar_core_apply_bscale_split_f32(s_lat, sc_opt);
                }
            } else {
                for (int i = 0; i < 64; ++i) {
                    out_rec[i] = u_hat[i] * sc_opt;
                }
                scar_fwht64_block_simd(out_rec, NULL);
                if (signs64_opt != NULL) {
                    for (int i = 0; i < 64; ++i) {
                        out_rec[i] = scar_sanitize_f32(out_rec[i] * scar_sanitize_f32(signs64_opt[i]));
                    }
                }
            }
        }
    }
}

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
) {
    scar_quantize_block64_custom_soa_impl(
        x_in, use_e8, init_by_rms, biorthogonal, post_scale_rec, 1,
        d4_soa_opt, signs64_opt, out_codes, NULL, out_scale, out_rec
    );
}

void scar_quantize_block64_e8_ms_f32(
    const float x_in[64],
    int biorthogonal,
    int post_scale_rec,
    const float* signs64_opt,
    uint8_t out_codes8[8],
    uint16_t* out_shells16,
    float* out_scale,
    float out_rec[64]
) {
    if (out_shells16 == NULL) {
        return;
    }
    scar_quantize_block64_custom_soa_impl(
        x_in, 1, 1, biorthogonal, post_scale_rec, 1,
        NULL, signs64_opt, out_codes8, out_shells16, out_scale, out_rec
    );
}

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
) {
    if (use_multishell && (!use_e8 || out_shells16_opt == NULL)) {
        return;
    }
    scar_quantize_block64_custom_soa_impl(
        x_in, use_e8, 1, biorthogonal, 1, 0,
        d4_soa_opt, NULL, out_codes, use_multishell ? out_shells16_opt : NULL, out_scale, out_rec
    );
}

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
) {
    ScarD4LutSoA local_soa;
    const ScarD4LutSoA* soa_ptr = NULL;
    if (!use_e8) {
        scar_ensure_global_luts();
        if ((d4_lut_opt == NULL || d4_lut_opt == (const float (*)[4])g_scar_d4_lut256) &&
            (d4_half_n2_opt == NULL || d4_half_n2_opt == g_scar_d4_half_n2)) {
            soa_ptr = &g_scar_d4_soa;
        } else {
            const float (*lut_src)[4] = (d4_lut_opt != NULL) ? d4_lut_opt : (const float (*)[4])g_scar_d4_lut256;
            scar_pack_d4_lut_soa(lut_src, d4_half_n2_opt, &local_soa);
            soa_ptr = &local_soa;
        }
    }
    scar_quantize_block64_custom_soa_f32(
        x_in, use_e8, init_by_rms, biorthogonal, post_scale_rec,
        soa_ptr, signs64_opt, out_codes, out_scale, out_rec
    );
}

void scar_quantize_block64_f32(
    const float x_in[64],
    int use_e8,
    int init_by_rms,
    uint8_t* out_codes,
    float* out_scale,
    float out_rec[64]
) {
    if (out_rec == NULL) {
        return;
    }
    scar_quantize_block64_custom_f32(
        x_in, use_e8, init_by_rms, 0, 0, NULL, NULL, NULL, out_codes, out_scale, out_rec
    );
}

void scar_unpack_ternary_row_f32(
    const uint8_t* packed,
    uint32_t cols,
    float* out_f32
) {
    if (packed == NULL || out_f32 == NULL || cols == 0u) {
        return;
    }
    scar_ensure_global_luts();
    uint32_t c = 0u;
    const uint32_t c_vec = cols & ~3u;
    for (; c < c_vec; c += 4u) {
        const float* t4 = g_scar_tern_lut4[packed[c >> 2]];
        out_f32[c + 0u] = t4[0];
        out_f32[c + 1u] = t4[1];
        out_f32[c + 2u] = t4[2];
        out_f32[c + 3u] = t4[3];
    }
    if (c < cols) {
        const float* t4 = g_scar_tern_lut4[packed[c >> 2]];
        uint32_t rem = cols - c;
        for (uint32_t r = 0u; r < rem; ++r) {
            out_f32[c + r] = t4[r];
        }
    }
}

void scar_simd_add_scaled_ternary_row_f32(
    float alpha,
    const uint8_t* packed_row,
    uint32_t cols,
    float* acc_f32
) {
    if (packed_row == NULL || acc_f32 == NULL || cols == 0u || alpha == 0.0f) {
        return;
    }
    scar_ensure_global_luts();
    uint32_t c = 0u;
    const uint32_t c_vec = cols & ~3u;
#if defined(SCAR_USE_NEON)
    float32x4_t valpha = vdupq_n_f32(alpha);
    for (; c < c_vec; c += 4u) {
        float32x4_t vt = vld1q_f32(g_scar_tern_lut4[packed_row[c >> 2]]);
        float32x4_t va = vld1q_f32(acc_f32 + c);
        vst1q_f32(acc_f32 + c, vfmaq_f32(va, vt, valpha));
    }
#elif defined(SCAR_USE_AVX2)
    __m128 valpha = _mm_set1_ps(alpha);
    for (; c < c_vec; c += 4u) {
        __m128 vt = _mm_loadu_ps(g_scar_tern_lut4[packed_row[c >> 2]]);
        __m128 va = _mm_loadu_ps(acc_f32 + c);
        _mm_storeu_ps(acc_f32 + c, SCAR_MM_FMADD_PS(valpha, vt, va));
    }
#else
    for (; c < c_vec; c += 4u) {
        const float* t4 = g_scar_tern_lut4[packed_row[c >> 2]];
        acc_f32[c + 0u] += alpha * t4[0];
        acc_f32[c + 1u] += alpha * t4[1];
        acc_f32[c + 2u] += alpha * t4[2];
        acc_f32[c + 3u] += alpha * t4[3];
    }
#endif
    if (c < cols) {
        const float* t4 = g_scar_tern_lut4[packed_row[c >> 2]];
        uint32_t rem = cols - c;
        for (uint32_t r = 0u; r < rem; ++r) {
            acc_f32[c + r] += alpha * t4[r];
        }
    }
}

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
    double* scratch_f64
) {
    if (poles == NULL || duals_out == NULL || dim == 0u) {
        return -1;
    }
    if (m == 0u) {
        return 0;
    }
    if (m > 64u && scratch_f64 == NULL) {
        return -1;
    }
    if (chol_out != NULL) {
        size_t chol_row_b = 0u, chol_tot_b = 0u;
        if (chol_stride < m ||
            scar_checked_mul_sz((size_t)chol_stride, sizeof(float), &chol_row_b) != 0 ||
            scar_checked_mul_sz((size_t)m, chol_row_b, &chol_tot_b) != 0) {
            return -1;
        }
        (void)chol_tot_b;
    }
    size_t dim_row_b = 0u, duals_b = 0u;
    if (scar_checked_mul_sz((size_t)dim, sizeof(float), &dim_row_b) != 0 ||
        scar_checked_mul_sz((size_t)m, dim_row_b, &duals_b) != 0 ||
        m > 65536u ||
        (size_t)m > (SIZE_MAX / sizeof(double) - 2u * (size_t)m) / (size_t)m) {
        return -1;
    }

    memset(duals_out, 0, duals_b);
    if (chol_out != NULL) {
        for (uint32_t i = 0u; i < m; ++i) {
            memset(chol_out + (size_t)i * (size_t)chol_stride, 0, (size_t)chol_stride * sizeof(float));
        }
    }
    if (self_gains_out != NULL) {
        for (uint32_t i = 0u; i < m; ++i) {
            self_gains_out[i] = 0.0f;
        }
    }

    double stack_L[64 * 64];
    double stack_y[64];
    double stack_exp[64];
    double* L = (m <= 64u) ? stack_L : scratch_f64;
    double* y = (m <= 64u) ? stack_y : (scratch_f64 + (size_t)m * (size_t)m);
    double* row_exp_d = (m <= 64u) ? stack_exp : (scratch_f64 + (size_t)m * (size_t)m + (size_t)m);
    memset(L, 0, (size_t)m * (size_t)m * sizeof(double));

    const double lam = (scar_isfinite_f64(lambda_reg) && lambda_reg > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64)
        ? lambda_reg : SCAR_BIORTH_LAMBDA_DEFAULT_F64;
    const double kInactiveExp = (double)SCAR_BIORTH_INACTIVE_EXP;

    /* Per-row Sterbenz-Dekker 2^E norm exponent: exact e_i = 0 for near-unit ||P_i|| in [0.25, 8.0),
     * and exact power-of-2 equilibration ||Q_i|| in [1.0, 2.0) for extreme 1e-42 .. FLT_MAX rows! */
    for (uint32_t i = 0u; i < m; ++i) {
        if (active_mask != NULL && active_mask[i] == 0u) {
            row_exp_d[i] = kInactiveExp;
            continue;
        }
        const float* pi = poles + (size_t)i * (size_t)dim;
        float amax = 0.0f;
        for (uint32_t d = 0u; d < dim; ++d) {
            float av = fabsf(scar_sanitize_f32(pi[d]));
            if (av > amax) amax = av;
        }
        if (amax <= 0.0f) {
            row_exp_d[i] = kInactiveExp;
            continue;
        }
        float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
        int e_amax = 0, is_z = 0;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_amax, &is_z);
        if (is_z) {
            row_exp_d[i] = kInactiveExp;
            continue;
        }
        double n2_sc = 0.0;
        for (uint32_t d = 0u; d < dim; ++d) {
            double vd = (double)((scar_sanitize_f32(pi[d]) * s1) * s2);
            n2_sc += vd * vd;
        }
        if (!(n2_sc > 0.0) || !scar_isfinite_f64(n2_sc)) {
            row_exp_d[i] = kInactiveExp;
            continue;
        }
        int e_ns = 0;
        (void)frexp(sqrt(n2_sc), &e_ns);
        int e_norm = e_amax + e_ns - 1;
        if (e_norm >= -SCAR_BIORTH_UNIT_EXP_BAND && e_norm <= SCAR_BIORTH_UNIT_EXP_BAND) {
            e_norm = 0;
        }
        row_exp_d[i] = (double)e_norm;
    }

    /* Assemble equilibrated Gram G = Q Q^T + lam I in lower-triangle L, then Cholesky factor in FP64 */
    for (uint32_t i = 0u; i < m; ++i) {
        int act_i = (row_exp_d[i] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
        int ei = act_i ? (int)row_exp_d[i] : 0;
        const float* pi = poles + (size_t)i * (size_t)dim;
        for (uint32_t j = 0u; j <= i; ++j) {
            int act_j = (row_exp_d[j] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
            double g_ij = 0.0;
            if (act_i && act_j) {
                int ej = (int)row_exp_d[j];
                const float* pj = poles + (size_t)j * (size_t)dim;
                for (uint32_t d = 0u; d < dim; ++d) {
                    double qi = ldexp((double)scar_sanitize_f32(pi[d]), -ei);
                    double qj = ldexp((double)scar_sanitize_f32(pj[d]), -ej);
                    g_ij += qi * qj;
                }
                if (i == j) g_ij += lam;
            } else if (i == j) {
                g_ij = 1.0;
            }
            L[(size_t)i * (size_t)m + (size_t)j] = g_ij;
        }
    }
    (void)scar_spd_cholesky_factor_f64(L, m, SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64, 1);
    if (chol_out != NULL) {
        for (uint32_t i = 0u; i < m; ++i) {
            int act_i = (row_exp_d[i] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
            int ei = act_i ? (int)row_exp_d[i] : 0;
            for (uint32_t j = 0u; j <= i; ++j) {
                double lv = L[(size_t)i * (size_t)m + (size_t)j];
                if (act_i && ei != 0) {
                    lv = ldexp(lv, ei);
                }
                chol_out[(size_t)i * (size_t)chol_stride + (size_t)j] = scar_clamp_f64_to_f32(lv);
            }
        }
    }

    /* Solve (L L^T) Y = Q across d = 0 .. dim - 1, then scale back P_tilde_i = 2^{-e_i} Y_i */
    for (uint32_t d = 0u; d < dim; ++d) {
        for (uint32_t i = 0u; i < m; ++i) {
            int act_i = (row_exp_d[i] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
            y[i] = act_i
                ? ldexp((double)scar_sanitize_f32(poles[(size_t)i * (size_t)dim + (size_t)d]), -(int)row_exp_d[i])
                : 0.0;
        }
        if (scar_spd_cholesky_solve_from_L_f64(L, y, y, m) != 0) {
            memset(y, 0, (size_t)m * sizeof(double));
        }
        for (uint32_t ui = 0u; ui < m; ++ui) {
            int act_i = (row_exp_d[ui] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
            if (act_i) {
                double yd = ldexp(y[ui], -(int)row_exp_d[ui]);
                duals_out[(size_t)ui * (size_t)dim + (size_t)d] = scar_clamp_f64_to_f32(yd);
            } else {
                duals_out[(size_t)ui * (size_t)dim + (size_t)d] = 0.0f;
            }
        }
    }

    if (self_gains_out != NULL) {
        for (uint32_t i = 0u; i < m; ++i) {
            int act_i = (row_exp_d[i] > (double)SCAR_BIORTH_ACTIVE_EXP_FLOOR) ? 1 : 0;
            if (act_i) {
                int ei = (int)row_exp_d[i];
                const float* pi = poles + (size_t)i * (size_t)dim;
                const float* di = duals_out + (size_t)i * (size_t)dim;
                double sg64 = 0.0;
                for (uint32_t d = 0u; d < dim; ++d) {
                    /* Compute <2^{-ei} P_i, 2^{+ei} P_tilde_i> = <P_i, P_tilde_i> immune to intermediate overflow/underflow */
                    double qi = ldexp((double)scar_sanitize_f32(pi[d]), -ei);
                    double yi = ldexp((double)scar_sanitize_f32(di[d]),  ei);
                    sg64 += qi * yi;
                }
                float sg = scar_clamp_f64_to_f32(sg64);
                self_gains_out[i] = (sg > SCAR_BIORTH_SELF_GAIN_MIN_F32) ? sg : SCAR_BIORTH_SELF_GAIN_MIN_F32;
            } else {
                self_gains_out[i] = 0.0f;
            }
        }
    }
    return 0;
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
void scar_e8_blocks_gather_f32(
    const uint8_t* codes_u8,
    const float* block_scales,
    const uint64_t* zero_masks,
    const int64_t* block_indices,
    size_t num_indices,
    float* out_blocks64
) {
    scar_e8_blocks_gather_bounded_f32(
        codes_u8, block_scales, zero_masks, SIZE_MAX, block_indices, num_indices, out_blocks64
    );
}
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

/* ============================================================================
 * 6. Unbounded Biorthogonal SCache Recall (SPD Cholesky in scratch_arena, 0 malloc)
 *    scratch_arena requirement: >= (M * M + 3 * M + D) floats.
 * ============================================================================ */

static inline double scar_biorth_load_f64_unaligned(const uint8_t* buf, int idx) {
    double v = 0.0;
    memcpy(&v, buf + (size_t)idx * sizeof(double), sizeof(double));
    return v;
}

static inline void scar_biorth_store_f64_unaligned(uint8_t* buf, int idx, double v) {
    memcpy(buf + (size_t)idx * sizeof(double), &v, sizeof(double));
}

static inline int scar_biorth_slot_exp_2e(const float* ks, int D) {
    float amax = 0.0f;
    for (int d = 0; d < D; ++d) {
        float av = fabsf(scar_sanitize_f32(ks[d]));
        if (av > amax) amax = av;
    }
    float s1, s2, inv1, inv2;
    int e_k = 0, iz_k = 1;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_k, &iz_k);
    return iz_k ? 0 : e_k;
}

int scar_scache_biorth_recall_unbounded_f32(
    const float* query,             /* [D] */
    const float* slot_keys,         /* [M, D] (no 256ch/128slot cap!) */
    const float* slot_vals,         /* [M, D_v] */
    const uint8_t* slot_valid,      /* [M] */
    int M, int D, int D_v,
    float lambda_reg,
    float kappa_cap,
    float* out_val,                 /* [D_v] */
    float* scratch_arena            /* Pre-allocated arena: zero malloc! */
) {
    if (out_val != NULL && D_v > 0) {
        memset(out_val, 0, (size_t)D_v * sizeof(float));
    }
    if (query == NULL || slot_keys == NULL || slot_vals == NULL || out_val == NULL || scratch_arena == NULL ||
        M <= 0 || D <= 0 || D_v <= 0) {
        return -1;
    }

    /* Partition scratch_arena (exact M*M + 3*M + D floats, zero malloc, 4B-alignment & 64-bit index safe!) */
    const size_t m_sz     = (size_t)M;
    const size_t d_sz     = (size_t)D;
    float* q_unit         = scratch_arena;                                    /* [D] floats */
    uint8_t* rhs_f64_raw  = (uint8_t*)(void*)(q_unit + d_sz);                 /* 2*M floats == M doubles */
    uint32_t* packed_slot = (uint32_t*)(void*)(q_unit + d_sz + 2ULL * m_sz);  /* [M] uint32_t */
    float* gram           = (float*)(void*)(packed_slot + m_sz);              /* [M * M] floats */

    float max_q_abs = 0.0f;
    for (int d = 0; d < D; ++d) {
        float aq = fabsf(scar_sanitize_f32(query[d]));
        if (aq > max_q_abs) max_q_abs = aq;
    }
    float sq1 = 1.0f, sq2 = 1.0f, iq1 = 1.0f, iq2 = 1.0f;
    int e_q = 0, iz_q = 1;
    scar_pow2_scales_from_amax_2e(max_q_abs, &sq1, &sq2, &iq1, &iq2, &e_q, &iz_q);
    if (iz_q) {
        return 0;
    }
    scar_unit_row_2e_f32(query, q_unit, D, SCAR_UNIT_NORM_EPS_F32);

    const int pack_exp = ((uint32_t)M <= 0x3FFFFFu) ? 1 : 0;
    int k_act = 0;
    float max_cos = SCAR_SCACHE_COS_INIT_F32;
    for (int s = 0; s < M; ++s) {
        if (slot_valid != NULL && slot_valid[s] == 0u) {
            continue;
        }
        const float* ks = slot_keys + (size_t)s * (size_t)D;
        /* Compute per-slot 2^E-equilibrated norm of ks */
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            float av = fabsf(scar_sanitize_f32(ks[d]));
            if (av > amax) amax = av;
        }
        if (amax == 0.0f) {
            continue;
        }
        float s1, s2, inv1, inv2;
        int e_k_slot, iz_k;
        scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_k_slot, &iz_k);
        if (iz_k) continue;

        double sum_sq = 0.0;
        double dot_kq = 0.0;
        for (int d = 0; d < D; ++d) {
            float kv = (scar_sanitize_f32(ks[d]) * s1) * s2;
            sum_sq += (double)kv * (double)kv;
            dot_kq += (double)kv * (double)q_unit[d];
        }
        float kn_s = (float)sqrt(sum_sq);
        if (kn_s <= SCAR_UNIT_NORM_EPS_F32) continue;

        float cos_sim = (float)(dot_kq / (double)kn_s);
        if (cos_sim > max_cos) max_cos = cos_sim;

        int idx = k_act++;
        if (pack_exp) {
            packed_slot[idx] = ((uint32_t)s & 0x3FFFFFu) | ((uint32_t)(e_k_slot + 256) << 22);
        } else {
            packed_slot[idx] = (uint32_t)s;
        }
    }

    if (k_act == 0) {
        return 0;
    }

    float hor_gate = (kappa_cap <= -1.0f)
        ? 1.0f
        : fminf(1.0f, SCAR_BIORTH_HGATE_GAIN_F32 * scar_c1_cap_resonance(max_cos, kappa_cap));
    if (hor_gate <= 0.0f) {
        return 0;
    }

    float eff_lam = (scar_isfinite_f32(lambda_reg) && lambda_reg >= 0.0f) ? lambda_reg : SCAR_BIORTH_LAMBDA_MIN_F32;
    const double q_scale_f64 = scar_pow2_exact_f64(-e_q);
    const size_t ka = (size_t)k_act;

    /* Per-slot 2^E row-equilibrated Gram = K_hat @ K_hat^T and FP64 RHS = K_hat @ (q * 2^{-e_q}) */
    double diag_sum = 0.0;
    for (int i = 0; i < k_act; ++i) {
        int s_i = pack_exp ? (int)(packed_slot[i] & 0x3FFFFFu) : (int)packed_slot[i];
        const float* ki = slot_keys + (size_t)s_i * d_sz;
        int e_ki = pack_exp ? ((int)(packed_slot[i] >> 22) - 256) : scar_biorth_slot_exp_2e(ki, D);
        int neg_ei = -e_ki;
        int ei1 = neg_ei / 2;
        int ei2 = neg_ei - ei1;
        float si1 = scar_pow2_exact_f32(ei1);
        float si2 = scar_pow2_exact_f32(ei2);

        double r_acc = 0.0;
        for (int d = 0; d < D; ++d) {
            float kis = (scar_sanitize_f32(ki[d]) * si1) * si2;
            double qd = (double)scar_sanitize_f32(query[d]) * q_scale_f64;
            r_acc += (double)kis * qd;
        }
        scar_biorth_store_f64_unaligned(rhs_f64_raw, i, r_acc);

        for (int j = 0; j <= i; ++j) {
            int s_j = pack_exp ? (int)(packed_slot[j] & 0x3FFFFFu) : (int)packed_slot[j];
            const float* kj = slot_keys + (size_t)s_j * d_sz;
            int e_kj = pack_exp ? ((int)(packed_slot[j] >> 22) - 256) : scar_biorth_slot_exp_2e(kj, D);
            int neg_ej = -e_kj;
            int ej1 = neg_ej / 2;
            int ej2 = neg_ej - ej1;
            float sj1 = scar_pow2_exact_f32(ej1);
            float sj2 = scar_pow2_exact_f32(ej2);

            double g_acc = 0.0;
            for (int d = 0; d < D; ++d) {
                float kis = (scar_sanitize_f32(ki[d]) * si1) * si2;
                float kjs = (scar_sanitize_f32(kj[d]) * sj1) * sj2;
                g_acc += (double)kis * (double)kjs;
            }
            float g_ij = (float)g_acc;
            gram[(size_t)i * ka + (size_t)j] = g_ij;
            gram[(size_t)j * ka + (size_t)i] = g_ij;
            if (i == j) {
                diag_sum += (g_acc > 0.0) ? g_acc : 0.0;
            }
        }
    }

    float diag_avg = (float)(diag_sum / (double)k_act);
    if (diag_avg < SCAR_UNIT_NORM_EPS_F32) diag_avg = 1.0f;
    for (int i = 0; i < k_act; ++i) {
        float g_ii = gram[(size_t)i * ka + (size_t)i];
        float adaptive_lam = fmaxf(eff_lam * diag_avg, g_ii * SCAR_BIORTH_LAMBDA_MIN_F32);
        gram[(size_t)i * ka + (size_t)i] = g_ii + adaptive_lam;
    }

    /* In-place SPD Cholesky G = L L^T */
    for (int i = 0; i < k_act; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = (double)gram[(size_t)i * ka + (size_t)j];
            for (int p = 0; p < j; ++p) {
                sum -= (double)gram[(size_t)i * ka + (size_t)p] * (double)gram[(size_t)j * ka + (size_t)p];
            }
            if (i == j) {
                gram[(size_t)i * ka + (size_t)i] = (sum > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F64) ? (float)sqrt(sum) : SCAR_BIORTH_CHOL_DIAG_MIN_F32;
            } else {
                gram[(size_t)i * ka + (size_t)j] = (float)(sum / (double)gram[(size_t)j * ka + (size_t)j]);
            }
        }
    }

    /* Forward & backward triangular substitution in FP64 (preserves >400 dB mixed-exponent queries!) */
    for (int i = 0; i < k_act; ++i) {
        double sum = scar_biorth_load_f64_unaligned(rhs_f64_raw, i);
        for (int p = 0; p < i; ++p) {
            sum -= (double)gram[(size_t)i * ka + (size_t)p] * scar_biorth_load_f64_unaligned(rhs_f64_raw, p);
        }
        scar_biorth_store_f64_unaligned(rhs_f64_raw, i, sum / (double)gram[(size_t)i * ka + (size_t)i]);
    }
    for (int i = k_act - 1; i >= 0; --i) {
        double sum = scar_biorth_load_f64_unaligned(rhs_f64_raw, i);
        for (int p = i + 1; p < k_act; ++p) {
            sum -= (double)gram[(size_t)p * ka + (size_t)i] * scar_biorth_load_f64_unaligned(rhs_f64_raw, p);
        }
        scar_biorth_store_f64_unaligned(rhs_f64_raw, i, sum / (double)gram[(size_t)i * ka + (size_t)i]);
    }

    /* Per-slot exact 2^{e_q - e_{k,i}} rescaling via FP64 ldexp & safe accumulation */
    for (int i = 0; i < k_act; ++i) {
        int s_i = pack_exp ? (int)(packed_slot[i] & 0x3FFFFFu) : (int)packed_slot[i];
        int e_ki = pack_exp
            ? ((int)(packed_slot[i] >> 22) - 256)
            : scar_biorth_slot_exp_2e(slot_keys + (size_t)s_i * (size_t)D, D);
        double rhs_i = scar_biorth_load_f64_unaligned(rhs_f64_raw, i);
        if (!(rhs_i == rhs_i)) rhs_i = 0.0;
        double w_d = (double)hor_gate * ldexp(rhs_i, e_q - e_ki);
        if (!scar_isfinite_f64(w_d)) {
            w_d = (w_d < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        }
        if (w_d != 0.0) {
            const float* vs = slot_vals + (size_t)s_i * (size_t)D_v;
            for (int d = 0; d < D_v; ++d) {
                double acc_d = (double)out_val[d] + w_d * (double)scar_sanitize_f32(vs[d]);
                out_val[d] = scar_clamp_f64_to_f32(acc_d);
            }
        }
    }
    return k_act;
}

/* ============================================================================
 * 7. Deterministic Zero-Gaussian Harmonic Unit Frame Builder (Fresnel + MGS2 QR)
 * ============================================================================ */

static void scar_fill_fresnel_chirp_block(float* block, int b_rows, int cols, uint64_t seed) {
    const double two_pi = 2.0 * SCAR_PI_F64;
    const double phi    = SCAR_GOLDEN_PHI_INV_F64;
    const double rt2_m1 = 0.41421356237309504880;
    const double rt3_m1 = 0.73205080756887729353;

    for (int r = 0; r < b_rows; ++r) {
        uint64_t h1 = scar_splitmix64(seed ^ ((uint64_t)(uint32_t)r * 0x9E3779B97F4A7C15ULL));
        uint64_t h2 = scar_splitmix64(h1 ^ 0xBF58476D1CE4E5B9ULL);
        double p1 = (double)(h1 & 0xFFFFFFFFFFFFULL) * (1.0 / (double)(1ULL << 48));
        double p2 = (double)(h2 & 0xFFFFFFFFFFFFULL) * (1.0 / (double)(1ULL << 48));
        float* row = block + (size_t)r * (size_t)cols;

        int64_t r1 = (int64_t)r + 1;
        int64_t r3 = (int64_t)r + 3;
        for (int c = 0; c < cols; ++c) {
            int64_t c1 = (int64_t)c + 1;
            int64_t c2 = (int64_t)c + 2;
            double u1 = phi * (double)(r1 * c1) + rt2_m1 * (double)(c1 * c1) + p1;
            double u2 = rt3_m1 * (double)(r3 * c2) + phi * (double)(r1 * r1) + p2;
            u1 -= floor(u1);
            u2 -= floor(u2);
            row[c] = cosf((float)(two_pi * u1)) + 0.5f * sinf((float)(two_pi * u2));
        }
        scar_unit_row_2e_f32(row, row, cols, SCAR_UNIT_NORM_EPS_F32);
    }

    /* Two-Pass Modified Gram-Schmidt (MGS2) for exact row orthonormality (b_rows <= cols) */
    for (int r = 0; r < b_rows; ++r) {
        float* row_r = block + (size_t)r * (size_t)cols;
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < r; ++j) {
                const float* row_j = block + (size_t)j * (size_t)cols;
                float proj = scar_simd_dot_f32(row_r, row_j, cols);
                scar_simd_axpy_f32(-proj, row_j, row_r, cols);
            }
        }
        float nrm = scar_unit_row_2e_f32(row_r, row_r, cols, SCAR_UNIT_NORM_EPS_F32);
        if (nrm < 1e-5f) {
            /* Deterministic canonical rescue if algebraic cancellation ever occurs */
            for (int cand = 0; cand < cols; ++cand) {
                memset(row_r, 0, (size_t)cols * sizeof(float));
                row_r[(r + cand) % cols] = 1.0f;
                for (int pass = 0; pass < 2; ++pass) {
                    for (int j = 0; j < r; ++j) {
                        const float* row_j = block + (size_t)j * (size_t)cols;
                        float proj = scar_simd_dot_f32(row_r, row_j, cols);
                        scar_simd_axpy_f32(-proj, row_j, row_r, cols);
                    }
                }
                if (scar_unit_row_2e_f32(row_r, row_r, cols, SCAR_UNIT_NORM_EPS_F32) >= 1e-5f) {
                    break;
                }
            }
        }
    }
}

void scar_build_harmonic_unit_frame_f32(float* out_mat, int rows, int cols, uint64_t phase_seed) {
    if (out_mat == NULL || rows <= 0 || cols <= 0) {
        return;
    }
    if (rows <= cols && rows <= 256) {
        scar_fill_fresnel_chirp_block(out_mat, rows, cols, phase_seed);
        return;
    }

    /* Block-orthonormal / overcomplete tight frame (rows > cols or rows > 256):
     * Partition into orthonormal blocks of size <= min(cols, 256), modulated by GF(8) Bent/Kerdock
     * quadratic phases + FWHT-64 Sylvester-Hadamard blocks so intra-block coherence == 0 and
     * inter-block coherence sits near the Welch MUB bound without O(cols^3) blowup at wide dims! */
    int max_blk = (cols <= 256) ? cols : 256;
    int r_off = 0;
    int blk_id = 0;
    while (r_off < rows) {
        int b_rows = rows - r_off;
        if (b_rows > max_blk) b_rows = max_blk;
        float* blk_ptr = out_mat + (size_t)r_off * (size_t)cols;
        uint64_t b_seed = phase_seed ^ ((uint64_t)(uint32_t)blk_id * 0xD1B54A32D192ED03ULL);

        scar_fill_fresnel_chirp_block(blk_ptr, b_rows, cols, b_seed);

        if (blk_id > 0) {
            for (int r = 0; r < b_rows; ++r) {
                float* row = blk_ptr + (size_t)r * (size_t)cols;
                for (int c = 0; c < cols; ++c) {
                    /* GF(8) quadratic Kerdock/Bent sign modulation + Rademacher phase */
                    uint32_t u = (uint32_t)c & 7u;
                    uint32_t m = (uint32_t)blk_id & 7u;
                    uint32_t q = (u * ((u >> 1) ^ m)) ^ (u & m);
                    int parity = ((q & 1u) ^ ((q >> 1) & 1u) ^ ((q >> 2) & 1u)) & 1;
                    float gf_sign = parity ? -1.0f : 1.0f;
                    row[c] *= gf_sign * scar_rademacher_sign(b_seed, c);
                }
                if ((cols & 63) == 0) {
                    scar_simd_fwht64_batch_f32(row, (size_t)(cols >> 6), NULL);
                }
                scar_unit_row_2e_f32(row, row, cols, SCAR_UNIT_NORM_EPS_F32);
            }
        }
        r_off += b_rows;
        ++blk_id;
    }
}

/* ============================================================================
 * 8. Unrestricted-Rank Symplectic Cayley-Woodbury via 2x2 Schur + Strang Tiling
 *
 *    Within each Strang tile of size r <= 16:
 *      Omega = U V^T - V U^T = P Q^T,  P = [U, -V],  Q = [V, U],  alpha = dt_tile / 2
 *      (I_D - alpha P Q^T)(I_D + alpha P Q^T)^{-1} x = x - dt_tile * P z
 *      where (I_{2r} + alpha Q^T P) z = Q^T x:
 *        [ A   B2 ] [ z1 ] = [ V^T x ]
 *        [ C2  D2 ] [ z2 ]   [ U^T x ]
 *        A  = I_r + alpha V^T U,   B2 = -alpha V^T V
 *        C2 = +alpha U^T U,        D2 = I_r - alpha U^T V
 *        S  = D2 - C2 A^{-1} B2    (two r x r solves in FP64!)
 * ============================================================================ */

/* Solves M [X] = [RHS] in FP64 via single-source scar_gauss_jordan_f64_inline() (scar_math_2e.h). */
static double scar_gauss_jordan_f64(int n, int nrhs, double* mat, double* rhs) {
    return scar_gauss_jordan_f64_inline(n, nrhs, mat, rhs);
}

static void scar_cayley_schur_tile_f32(
    float* cur_x,           /* [D] updated in-place */
    const float* u_tile,    /* [r, D] */
    const float* v_tile,    /* [r, D] */
    int D,
    int r,
    double dt_d
) {
    if (r <= 0 || r > SCAR_CAYLEY_R_TILE_MAX || dt_d == 0.0) {
        return;
    }
    const double alpha = 0.5 * dt_d;

    double vtu[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
    double vtv[SCAR_CAYLEY_R_TILE_TRI];
    double utu[SCAR_CAYLEY_R_TILE_TRI];
    double b1[SCAR_CAYLEY_R_TILE_MAX];
    double b2[SCAR_CAYLEY_R_TILE_MAX];

    for (int i = 0; i < r; ++i) {
        const float* ui = u_tile + (size_t)i * (size_t)D;
        const float* vi = v_tile + (size_t)i * (size_t)D;
        double d_vx = 0.0, d_ux = 0.0;
        for (int d = 0; d < D; ++d) {
            double xd  = (double)cur_x[d];
            double uid = (double)scar_sanitize_f32(ui[d]);
            double vid = (double)scar_sanitize_f32(vi[d]);
            d_vx += vid * xd;
            d_ux += uid * xd;
        }
        b1[i] = d_vx;
        b2[i] = d_ux;

        for (int j = 0; j < r; ++j) {
            const float* uj = u_tile + (size_t)j * (size_t)D;
            const float* vj = v_tile + (size_t)j * (size_t)D;
            double vtu_ij = 0.0;
            for (int d = 0; d < D; ++d) {
                vtu_ij += (double)scar_sanitize_f32(vi[d]) * (double)scar_sanitize_f32(uj[d]);
            }
            vtu[i * r + j] = vtu_ij;
            if (j <= i) {
                double vv = 0.0;
                double uu = 0.0;
                for (int d = 0; d < D; ++d) {
                    vv += (double)scar_sanitize_f32(vi[d]) * (double)scar_sanitize_f32(vj[d]);
                    uu += (double)scar_sanitize_f32(ui[d]) * (double)scar_sanitize_f32(uj[d]);
                }
                uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
                vtv[tri] = vv;
                utu[tri] = uu;
            }
        }
    }

    /* Stiffness bypass: when |alpha| * gram_amax > SCAR_CAYLEY_SCHUR_MAX_SCALE_F64, skip Schur complement
     * to avoid O(S_t^2) cancellation and solve the unconditionally nonsingular 2r x 2r system directly. */
    double gram_amax = 0.0;
    for (int i = 0; i < r * r; ++i) {
        double a1 = fabs(vtu[i]);
        if (a1 > gram_amax) gram_amax = a1;
    }
    const int r_tri = (r * (r + 1)) / 2;
    for (int i = 0; i < r_tri; ++i) {
        double a2 = fabs(vtv[i]), a3 = fabs(utu[i]);
        if (a2 > gram_amax) gram_amax = a2;
        if (a3 > gram_amax) gram_amax = a3;
    }

    double z1[SCAR_CAYLEY_R_TILE_MAX];
    double z2[SCAR_CAYLEY_R_TILE_MAX];
    if (fabs(alpha) * gram_amax <= SCAR_CAYLEY_SCHUR_MAX_SCALE_F64) {
        /* Solve #1 (r x r): A * [W_B | w1] = [B2 | b1] where A = I_r + alpha * V^T U, B2 = -alpha * V^T V */
        double A_mat[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
        double aug_rhs1[SCAR_CAYLEY_R_TILE_MAX * (SCAR_CAYLEY_R_TILE_MAX + 1)];
        const int nrhs1 = r + 1;
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < r; ++j) {
                A_mat[i * r + j] = ((i == j) ? 1.0 : 0.0) + alpha * vtu[i * r + j];
                aug_rhs1[i * nrhs1 + j] = -alpha * vtv[scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j)];
            }
            aug_rhs1[i * nrhs1 + r] = b1[i];
        }

        double min_piv_a = scar_gauss_jordan_f64(r, nrhs1, A_mat, aug_rhs1);
        if (min_piv_a > SCAR_CAYLEY_SCHUR_PIV_A_F64) {
            /* Solve #2 (r x r): Schur complement S * z2 = b2 - C2 * w1, S = D2 - C2 * W_B
             * where C2 = +alpha * U^T U and D2 = I_r - alpha * U^T V = I_r - alpha * (V^T U)^T */
            double S_mat[SCAR_CAYLEY_R_TILE_MAX * SCAR_CAYLEY_R_TILE_MAX];
            double rhs2[SCAR_CAYLEY_R_TILE_MAX];
            for (int i = 0; i < r; ++i) {
                double c2_w1 = 0.0;
                for (int k = 0; k < r; ++k) {
                    c2_w1 += (alpha * utu[scar_core_tri_sym_idx((uint32_t)i, (uint32_t)k)]) * aug_rhs1[k * nrhs1 + r];
                }
                rhs2[i] = b2[i] - c2_w1;

                for (int j = 0; j < r; ++j) {
                    double d2_ij = ((i == j) ? 1.0 : 0.0) - alpha * vtu[j * r + i];
                    double c2_wb = 0.0;
                    for (int k = 0; k < r; ++k) {
                        c2_wb += (alpha * utu[scar_core_tri_sym_idx((uint32_t)i, (uint32_t)k)]) * aug_rhs1[k * nrhs1 + j];
                    }
                    S_mat[i * r + j] = d2_ij - c2_wb;
                }
            }
            double min_piv_s = scar_gauss_jordan_f64(r, 1, S_mat, rhs2);
            if (min_piv_s > SCAR_CAYLEY_SCHUR_PIV_S_F64) {
                for (int i = 0; i < r; ++i) {
                    z2[i] = rhs2[i];
                }
                for (int i = 0; i < r; ++i) {
                    double wb_z2 = 0.0;
                    for (int j = 0; j < r; ++j) {
                        wb_z2 += aug_rhs1[i * nrhs1 + j] * z2[j];
                    }
                    z1[i] = aug_rhs1[i * nrhs1 + r] - wb_z2;
                }
                goto apply_update;
            }
        }
    }

    /* Unconditionally nonsingular 2r x 2r partial-pivoting fallback (det(I + alpha Omega) >= 1)
     * reached only when A itself is singular (e.g. adversarial U == -V at alpha == 1). */
    {
        int n2 = 2 * r;
        double M_full[(2 * SCAR_CAYLEY_R_TILE_MAX) * (2 * SCAR_CAYLEY_R_TILE_MAX)];
        double b_full[2 * SCAR_CAYLEY_R_TILE_MAX];
        for (int i = 0; i < r; ++i) {
            b_full[i]     = b1[i];
            b_full[r + i] = b2[i];
            for (int j = 0; j < r; ++j) {
                uint32_t tri = scar_core_tri_sym_idx((uint32_t)i, (uint32_t)j);
                M_full[i * n2 + j]             = ((i == j) ? 1.0 : 0.0) + alpha * vtu[i * r + j];
                M_full[i * n2 + (r + j)]       = -alpha * vtv[tri];
                M_full[(r + i) * n2 + j]       =  alpha * utu[tri];
                M_full[(r + i) * n2 + (r + j)] = ((i == j) ? 1.0 : 0.0) - alpha * vtu[j * r + i];
            }
        }
        if (scar_gauss_jordan_f64(n2, 1, M_full, b_full) < SCAR_CAYLEY_GJ_PIV_F64) {
            return;
        }
        for (int i = 0; i < r; ++i) {
            z1[i] = b_full[i];
            z2[i] = b_full[r + i];
        }
    }

apply_update:
    /* y = x - dt * P z = x - dt * (U z1 - V z2) */
    for (int d = 0; d < D; ++d) {
        double pz = 0.0;
        for (int i = 0; i < r; ++i) {
            double uid = (double)scar_sanitize_f32(u_tile[(size_t)i * (size_t)D + (size_t)d]);
            double vid = (double)scar_sanitize_f32(v_tile[(size_t)i * (size_t)D + (size_t)d]);
            pz += uid * z1[i] - vid * z2[i];
        }
        double yn = (double)cur_x[d] - dt_d * pz;
        cur_x[d] = scar_isfinite_f64(yn) ? scar_clamp_f64_to_f32(yn) : cur_x[d];
    }
}

void scar_cayley_woodbury_schur_strang_step_f32(
    const float* x,         /* [D] unit input */
    const float* u_cols,    /* [r_tot, D] row-major factors U_j */
    const float* v_cols,    /* [r_tot, D] row-major factors V_j */
    int D,
    int r_tot,
    float dt,               /* +dt for forward, -dt for exact O(1) algebraic inverse! */
    int reverse_strang,     /* 0 on forward, 1 on exact inverse */
    float* y_out            /* [D] unit output */
) {
    size_t y_bytes = 0u;
    if (y_out == NULL || x == NULL || D <= 0 ||
        scar_checked_mul_sz((size_t)D, sizeof(float), &y_bytes) != 0) {
        return;
    }
    if (u_cols != NULL && v_cols != NULL && r_tot > 0 && dt != 0.0f && scar_isfinite_f32(dt)) {
        size_t uv_elems = 0u, uv_bytes = 0u;
        if (scar_checked_mul_sz((size_t)r_tot, (size_t)D, &uv_elems) != 0 ||
            scar_checked_mul_sz(uv_elems, sizeof(float), &uv_bytes) != 0 ||
            scar_byte_ranges_overlap(y_out, y_bytes, u_cols, uv_bytes) ||
            scar_byte_ranges_overlap(y_out, y_bytes, v_cols, uv_bytes)) {
            return;
        }
    }
    if (y_out != x) {
        memmove(y_out, x, y_bytes);
    }
    for (int d = 0; d < D; ++d) {
        y_out[d] = scar_sanitize_f32(y_out[d]);
    }
    if (u_cols == NULL || v_cols == NULL || r_tot <= 0 || dt == 0.0f || !scar_isfinite_f32(dt)) {
        return;
    }

    const int r_tile_max = SCAR_CAYLEY_R_TILE_MAX;
    const int num_tiles = (int)(((uint64_t)(uint32_t)r_tot + (uint64_t)(r_tile_max - 1)) / (uint64_t)r_tile_max);
    const int num_substeps = scar_core_cayley_strang_num_substeps(num_tiles, dt);

    for (int step = 0; step < num_substeps; ++step) {
        int t_idx = 0;
        float dt_sub = 0.0f;
        scar_core_cayley_strang_substep(num_tiles, step, reverse_strang, dt, &t_idx, &dt_sub);
        int r0 = t_idx * r_tile_max;
        int r_blk = r_tot - r0;
        if (r_blk > r_tile_max) r_blk = r_tile_max;
        scar_cayley_schur_tile_f32(
            y_out,
            u_cols + (size_t)r0 * (size_t)D,
            v_cols + (size_t)r0 * (size_t)D,
            D,
            r_blk,
            (double)dt_sub
        );
    }
}

/* ============================================================================
 * 9. Shared C99 One-Sided Jacobi SVD (Zero LAPACK, Exact FP64 Rotations)
 *    Decomposes W [rows, cols] (with rows >= cols) into W = U * diag(S) * V^T:
 *      - u_out [rows, cols]: orthonormal columns
 *      - s_out [cols]: singular values sorted descending s_0 >= s_1 >= ... >= 0
 *      - v_out [cols, cols]: orthonormal columns
 * ============================================================================ */

void scar_jacobi_svd_tall_f64(
    int rows,
    int cols,
    const double* w_in,     /* [rows, cols] */
    double* u_out,          /* [rows, cols] */
    double* s_out,          /* [cols] */
    double* v_out           /* [cols, cols] or NULL */
) {
    if (rows <= 0 || cols <= 0 || w_in == NULL || u_out == NULL || s_out == NULL) {
        return;
    }
    size_t total_elems = (size_t)rows * (size_t)cols;
    if (u_out != w_in) {
        memmove(u_out, w_in, total_elems * sizeof(double));
    }
    double amax = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        double v = u_out[i];
        if (!scar_isfinite_f64(v)) {
            if (scar_isnan_f64(v)) v = 0.0;
            else v = (v < 0.0) ? -1e150 : 1e150;
            u_out[i] = v;
        }
        double av = fabs(v);
        if (av > amax) amax = av;
    }
    int e_scale = 0;
    if (amax > 0.0) {
        (void)frexp(amax, &e_scale);
        for (size_t i = 0; i < total_elems; ++i) {
            u_out[i] = ldexp(u_out[i], -e_scale);
        }
    }

    if (v_out != NULL) {
        memset(v_out, 0, (size_t)cols * (size_t)cols * sizeof(double));
        for (int i = 0; i < cols; ++i) {
            v_out[(size_t)i * (size_t)cols + (size_t)i] = 1.0;
        }
    }

    const int max_sweeps = 24;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < cols - 1; ++p) {
            for (int q = p + 1; q < cols; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < rows; ++r) {
                    double up = u_out[(size_t)r * (size_t)cols + (size_t)p];
                    double uq = u_out[(size_t)r * (size_t)cols + (size_t)q];
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                double denom_chk = sqrt(app * aqq);
                if (denom_chk <= 1e-30 || fabs(apq) <= 1e-12 * denom_chk) {
                    continue;
                }
                double rel = fabs(apq) / denom_chk;
                if (rel > max_off) max_off = rel;

                double zeta = (aqq - app) / (2.0 * apq);
                double t = ((zeta >= 0.0) ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                double cs = 1.0 / sqrt(1.0 + t * t);
                double sn = cs * t;

                for (int r = 0; r < rows; ++r) {
                    double up = u_out[(size_t)r * (size_t)cols + (size_t)p];
                    double uq = u_out[(size_t)r * (size_t)cols + (size_t)q];
                    u_out[(size_t)r * (size_t)cols + (size_t)p] = cs * up - sn * uq;
                    u_out[(size_t)r * (size_t)cols + (size_t)q] = sn * up + cs * uq;
                }
                if (v_out != NULL) {
                    for (int r = 0; r < cols; ++r) {
                        double vp = v_out[(size_t)r * (size_t)cols + (size_t)p];
                        double vq = v_out[(size_t)r * (size_t)cols + (size_t)q];
                        v_out[(size_t)r * (size_t)cols + (size_t)p] = cs * vp - sn * vq;
                        v_out[(size_t)r * (size_t)cols + (size_t)q] = sn * vp + cs * vq;
                    }
                }
            }
        }
        if (max_off < 1e-11) {
            break;
        }
    }

    /* Pass 1: Normalize valid singular columns and mark null columns as 0.0 */
    for (int c = 0; c < cols; ++c) {
        double n2 = 0.0;
        for (int r = 0; r < rows; ++r) {
            double v = u_out[(size_t)r * (size_t)cols + (size_t)c];
            n2 += v * v;
        }
        double sig = sqrt(n2);
        if (amax > 0.0 && sig > 1e-15) {
            double s_phys = ldexp(sig, e_scale);
            s_out[c] = scar_isfinite_f64(s_phys) ? s_phys : DBL_MAX;
            double inv_s = 1.0 / sig;
            for (int r = 0; r < rows; ++r) {
                u_out[(size_t)r * (size_t)cols + (size_t)c] *= inv_s;
            }
        } else {
            s_out[c] = 0.0;
            for (int r = 0; r < rows; ++r) {
                u_out[(size_t)r * (size_t)cols + (size_t)c] = 0.0;
            }
        }
    }

    /* Pass 2: Two-pass MGS2 orthonormal completion for zero/null singular columns */
    for (int c = 0; c < cols; ++c) {
        if (s_out[c] > 0.0) continue;
        int completed = 0;
        for (int cand = 0; cand < rows && !completed; ++cand) {
            int idx = (c + cand) % rows;
            for (int r = 0; r < rows; ++r) {
                u_out[(size_t)r * (size_t)cols + (size_t)c] = (r == idx) ? 1.0 : 0.0;
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < cols; ++j) {
                    if (j == c) continue;
                    if (s_out[j] <= 0.0 && j > c) continue;
                    double dot = 0.0;
                    for (int r = 0; r < rows; ++r) {
                        dot += u_out[(size_t)r * (size_t)cols + (size_t)c] *
                               u_out[(size_t)r * (size_t)cols + (size_t)j];
                    }
                    for (int r = 0; r < rows; ++r) {
                        u_out[(size_t)r * (size_t)cols + (size_t)c] -=
                            dot * u_out[(size_t)r * (size_t)cols + (size_t)j];
                    }
                }
            }
            double n2 = 0.0;
            for (int r = 0; r < rows; ++r) {
                double v = u_out[(size_t)r * (size_t)cols + (size_t)c];
                n2 += v * v;
            }
            double nrm = sqrt(n2);
            if (nrm > 1e-6) {
                double inv_nrm = 1.0 / nrm;
                for (int r = 0; r < rows; ++r) {
                    u_out[(size_t)r * (size_t)cols + (size_t)c] *= inv_nrm;
                }
                completed = 1;
            }
        }
        if (!completed) {
            for (int r = 0; r < rows; ++r) {
                u_out[(size_t)r * (size_t)cols + (size_t)c] = 0.0;
            }
        }
    }

    /* Sort singular values descending */
    for (int i = 0; i < cols - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < cols; ++j) {
            if (s_out[j] > s_out[best]) best = j;
        }
        if (best != i) {
            double ts = s_out[i];
            s_out[i] = s_out[best];
            s_out[best] = ts;
            for (int r = 0; r < rows; ++r) {
                double tu = u_out[(size_t)r * (size_t)cols + (size_t)i];
                u_out[(size_t)r * (size_t)cols + (size_t)i] = u_out[(size_t)r * (size_t)cols + (size_t)best];
                u_out[(size_t)r * (size_t)cols + (size_t)best] = tu;
            }
            if (v_out != NULL) {
                for (int r = 0; r < cols; ++r) {
                    double tv = v_out[(size_t)r * (size_t)cols + (size_t)i];
                    v_out[(size_t)r * (size_t)cols + (size_t)i] = v_out[(size_t)r * (size_t)cols + (size_t)best];
                    v_out[(size_t)r * (size_t)cols + (size_t)best] = tv;
                }
            }
        }
    }
}

/* ============================================================================
 * 10. Canonical Zero-Gaussian FP64 Cyclic Jacobi Symmetric Eigensolver
 *     Computes A = V diag(evals) V^T with descending eigenvalues & unit columns,
 *     exact 2^E scale normalization immune to overflow, underflow, and NaN/Inf.
 * ============================================================================ */

void scar_sym_jacobi_eig_f64(
    uint32_t n,
    double* a_in_out,
    double* evals_out,
    double* evecs_out
) {
    if (n == 0u || a_in_out == NULL || evals_out == NULL || evecs_out == NULL) {
        return;
    }
    const size_t ns = (size_t)n;
    if (ns > (SIZE_MAX / sizeof(double)) / ns) {
        return;
    }
    memset(evecs_out, 0, ns * ns * sizeof(double));
    for (size_t i = 0u; i < ns; ++i) {
        evecs_out[i * ns + i] = 1.0;
    }

    /* Sanitize non-finite entries, enforce exact symmetry, and capture amax */
    double amax = 0.0;
    for (size_t i = 0u; i < ns; ++i) {
        double di = a_in_out[i * ns + i];
        if (!scar_isfinite_f64(di)) di = 0.0;
        a_in_out[i * ns + i] = di;
        double ad = fabs(di);
        if (ad > amax) amax = ad;
        for (size_t j = i + 1u; j < ns; ++j) {
            double aij = a_in_out[i * ns + j];
            double aji = a_in_out[j * ns + i];
            if (!scar_isfinite_f64(aij)) aij = 0.0;
            if (!scar_isfinite_f64(aji)) aji = 0.0;
            double sym = 0.5 * aij + 0.5 * aji;
            a_in_out[i * ns + j] = sym;
            a_in_out[j * ns + i] = sym;
            double as = fabs(sym);
            if (as > amax) amax = as;
        }
    }

    if (n == 1u) {
        evals_out[0] = a_in_out[0];
        return;
    }
    if (!(amax > 0.0) || !scar_isfinite_f64(amax)) {
        memset(evals_out, 0, ns * sizeof(double));
        return;
    }

    /* Exact Sterbenz-Dekker 2^E scale normalization: every entry mapped into [-1.0, 1.0] */
    int e_scale = 0;
    (void)frexp(amax, &e_scale);
    if (e_scale != 0) {
        for (size_t idx = 0u; idx < ns * ns; ++idx) {
            a_in_out[idx] = ldexp(a_in_out[idx], -e_scale);
        }
    }

    const int max_sweeps = 64;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0u; p + 1u < ns; ++p) {
            for (size_t q = p + 1u; q < ns; ++q) {
                double apq = a_in_out[p * ns + q];
                double abs_apq = fabs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= 1e-15) continue;

                double app = a_in_out[p * ns + p];
                double aqq = a_in_out[q * ns + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + hypot(1.0, tau)))
                    : (-1.0 / (-tau + hypot(1.0, tau)));
                double cs = 1.0 / hypot(1.0, t);
                double sn = t * cs;

                a_in_out[p * ns + p] = app - t * apq;
                a_in_out[q * ns + q] = aqq + t * apq;
                a_in_out[p * ns + q] = 0.0;
                a_in_out[q * ns + p] = 0.0;

                for (size_t r = 0u; r < ns; ++r) {
                    if (r == p || r == q) continue;
                    double arp = a_in_out[r * ns + p];
                    double arq = a_in_out[r * ns + q];
                    double np = cs * arp - sn * arq;
                    double nq = sn * arp + cs * arq;
                    a_in_out[r * ns + p] = np;
                    a_in_out[p * ns + r] = np;
                    a_in_out[r * ns + q] = nq;
                    a_in_out[q * ns + r] = nq;
                }
                for (size_t r = 0u; r < ns; ++r) {
                    double vp = evecs_out[r * ns + p];
                    double vq = evecs_out[r * ns + q];
                    evecs_out[r * ns + p] = cs * vp - sn * vq;
                    evecs_out[r * ns + q] = sn * vp + cs * vq;
                }
            }
        }
        if (max_off <= 1e-13) {
            break;
        }
    }

    for (size_t i = 0u; i < ns; ++i) {
        double ev = (e_scale != 0) ? ldexp(a_in_out[i * ns + i], e_scale) : a_in_out[i * ns + i];
        if (!scar_isfinite_f64(ev)) {
            ev = (a_in_out[i * ns + i] >= 0.0) ? DBL_MAX : -DBL_MAX;
        }
        evals_out[i] = ev;
        a_in_out[i * ns + i] = ev;
    }

    /* Sort eigenvalues descending and permute eigenvector columns identically */
    for (size_t i = 0u; i + 1u < ns; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < ns; ++j) {
            if (evals_out[j] > evals_out[best]) {
                best = j;
            }
        }
        if (best != i) {
            double te = evals_out[i];
            evals_out[i] = evals_out[best];
            evals_out[best] = te;
            for (size_t r = 0u; r < ns; ++r) {
                double tv = evecs_out[r * ns + i];
                evecs_out[r * ns + i] = evecs_out[r * ns + best];
                evecs_out[r * ns + best] = tv;
            }
        }
    }
}
